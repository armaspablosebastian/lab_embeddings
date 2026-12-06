"""Build sampler feature weights from the distribution of each feature in the data.

The weights in sampler_weights/*.json decide how often each feature is emitted as a token.
Written by hand they are blind to cardinality: in v0.2 `company_size` carries 8 distinct
values and got 0.115 of the work budget, so those 8 tokens ended up with 8.5% of the whole
corpus (~85M occurrences each) and became the nearest neighbour of everything. This script
derives the weights instead, giving each feature a share of the budget proportional to how
much it can actually tell apart.

The measure is the Shannon entropy of the feature's value distribution, in bits, estimated
on a sample of experience files and Miller-Madow corrected for the undercount a sample
causes on high-cardinality features. Entropy answers "how many distinct things does this
feature really distinguish", which is the cardinality question weighted by how skewed the
values are: 8 company sizes cap out at 3 bits no matter how often they appear, while
company_id has ~20. The weight is then entropy ** weights_gamma, normalised per entry type.

Two things the measure does not capture, worth knowing before trusting the third decimal:

  - Sample size. A low-cardinality feature's entropy is pinned down by a handful of files
    (company_size reads 2.77 / 2.78 / 2.78 bits at 6 / 25 / 100 files) while a
    high-cardinality one keeps climbing as new values show up (company_id: 13.58 / 14.95 /
    16.03). The ranking is stable, the magnitudes drift towards the high-cardinality
    features as weights_files grows: company_id went 0.2887 -> 0.3102 over that range.
    Pick a weights_files and keep it; the file records files_scanned and weights_seed, so
    a run is reproducible.
  - Free text. job_title_name, degree and field_of_study are counted on their raw values,
    but the sampler emits an n-gram of the tokenised value, so their real emitted entropy is
    lower than what this measures (and depends on ngram_length_exponent). These three come
    out somewhat over-weighted as a result.

Run it before 07_sample_sentences.py, with no arguments: everything it needs is in the .env
(the weights_* keys, documented in env.example, plus sentences_dir and the sampling settings
it has to agree with). It writes sampler_weights/v{version}_{sentences_dir}.json and uploads
a copy to v{version}/sampler_weights/ in the bucket.

    sentences_dir=sentences_v3          # the directory these weights are for
    python 06b_build_sample_weights.py

Then point the .env at the result and run 07:

    sampler_weights_file=sampler_weights/v0.2_sentences_v3.json
"""
import importlib.util
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime
from multiprocessing import Pool, cpu_count

from dotenv import load_dotenv
from loguru import logger
from tqdm import tqdm

import paths
from build_quantiles import list_experience_files
from sampler import (ALL_FEATURES, EDUCATION, ENTRY_TYPE_KEY, WORK, _with_region_country,
                     validate_feature_weights)

logger.remove()
logger.add(sys.stderr, level='INFO')

load_dotenv()

# parse_sessions() applies include_studies, the min/max session length and the entry-type
# tagging. Imported rather than reimplemented so this script and the sampler can never
# disagree about what an entry is; the leading digit keeps the module out of normal imports.
_spec = importlib.util.spec_from_file_location('sample_sentences', '07_sample_sentences.py')
sample_sentences = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sample_sentences)

def _flag(name, default):
    return os.getenv(name, default).strip().lower() in ('1', 'true', 'yes')


# All configuration comes from the .env, like every other step. See env.example for what each
# one does and its default.
weights_files = int(os.getenv('weights_files', 300))
weights_processes = int(os.getenv('weights_processes', min(16, max(cpu_count() - 2, 1))))
weights_gamma = float(os.getenv('weights_gamma', 1.0))
weights_min_presence = float(os.getenv('weights_min_presence', 0.01))
weights_seed = int(os.getenv('weights_seed', 0))
weights_upload = _flag('weights_upload', 'true')
weights_overwrite = _flag('weights_overwrite', 'false')


# Features an entry type carries but that are deliberately not sampled from it. An education
# entry is joined to its university, so it does have industry/company_size/job_title_name;
# v0.2_sentences_v2.json dropped them so studies would spend their budget on degree and
# field_of_study. Kept as the default of weights_exclusions to preserve that decision - set
# that key to an empty value in the .env to let the data decide those too.
DEFAULT_EXCLUSIONS = f'{EDUCATION}:industry,{EDUCATION}:company_size,{EDUCATION}:job_title_name'
weights_exclusions = os.getenv('weights_exclusions', DEFAULT_EXCLUSIONS)

CLOUD_WEIGHTS_DIR = f'v{os.getenv("version")}/sampler_weights'
LOCAL_WEIGHTS_DIR = 'sampler_weights'


def entry_stream(file_key):
    """Every entry the sampler would see in one experiences part file, tagged by type.

    Applies the same session-level drops as Sampler.sample(): a person whose entries are not
    all dated, or any of whose entries has a null/0 company_id, contributes nothing at all.
    Counting entries the sampler never reaches would weight features on data that is not there.
    """
    data = paths.cloud_storage.download_gzipped(file_key)
    if not data:
        return
    for person in sample_sentences.parse_sessions(data):
        session = person['session']
        if any(e.get('start_date') is None for e in session):
            continue
        if any(e.get('company_id') in (None, 0) for e in session):
            continue
        for entry in session:
            yield _with_region_country(entry)


def scan_file(file_key):
    """(value counts, availability patterns, entry counts) for one file, per entry type.

    The patterns are what _choose_feature() actually draws from: it renormalises the weights
    over the features present in that entry, so a feature's final token share depends on which
    other features it tends to appear next to. Counting the patterns here lets predict_shares()
    work that out exactly, instead of reporting the nominal weight as if it were the share.
    """
    values = defaultdict(Counter)       # (entry_type, feature) -> Counter(value)
    patterns = defaultdict(Counter)     # entry_type -> Counter(frozenset(available features))
    entries = Counter()                 # entry_type -> n
    for entry in entry_stream(file_key):
        entry_type = entry[ENTRY_TYPE_KEY]
        entries[entry_type] += 1
        available = []
        for feature in ALL_FEATURES:
            value = entry.get(feature)
            if value is None:
                continue
            # A list value is one the sampler would pick a random element of (_filter does
            # choice(chosen_value)), so each element is a distinct outcome of this feature.
            if isinstance(value, list):
                values[(entry_type, feature)].update(str(v) for v in value)
            else:
                values[(entry_type, feature)][str(value)] += 1
            available.append(feature)
        patterns[entry_type][frozenset(available)] += 1
    return values, patterns, entries


def merge(into, extra):
    for key, counter in extra.items():
        into[key].update(counter)


def entropy_bits(counter):
    """Shannon entropy of a value distribution, Miller-Madow corrected.

    The plug-in estimate is biased low on a sample, and the bias grows with the number of
    distinct values - exactly where these weights are most sensitive, since company_id has
    millions of them and company_size has 8. The correction adds (K - 1) / (2N ln2), which is
    the first-order term of that bias.
    """
    total = sum(counter.values())
    if total == 0:
        return 0.0
    plugin = -sum((n / total) * math.log2(n / total) for n in counter.values() if n)
    correction = (len(counter) - 1) / (2 * total * math.log(2))
    return plugin + correction


def predict_shares(weights, patterns):
    """Share of emitted tokens each feature would get, per entry type.

    Exact for _choose_feature() - it is the same renormalisation over each entry's available
    features, averaged over how often each availability pattern occurs. It does not model the
    _filter() fallback (a free-text value that tokenises to nothing re-draws another feature)
    or mm_fraction, so the real shares land near these but not on them.
    """
    shares = {}
    for entry_type, pattern_counts in patterns.items():
        total_entries = sum(pattern_counts.values())
        share = Counter()
        for available, count in pattern_counts.items():
            usable = {f: weights[entry_type][f] for f in available if weights[entry_type][f] > 0}
            denominator = sum(usable.values())
            if not denominator:
                continue
            for feature, weight in usable.items():
                share[feature] += count * weight / denominator
        shares[entry_type] = {f: share[f] / total_entries for f in ALL_FEATURES}
    return shares


def build_weights(values, entries, gamma, min_presence, exclusions):
    """entropy ** gamma, normalised per entry type, with the structural zeros applied."""
    weights, stats = {}, {}
    for entry_type in (WORK, EDUCATION):
        raw, type_stats = {}, {}
        for feature in ALL_FEATURES:
            counter = values.get((entry_type, feature), Counter())
            present = sum(counter.values())
            seen = entries.get(entry_type, 0)
            presence = present / seen if seen else 0.0
            bits = entropy_bits(counter)

            if (entry_type, feature) in exclusions:
                reason, weight = 'excluded', 0.0
            elif presence < min_presence:
                # A feature this entry type almost never carries (work entries have no degree)
                # would get a weight that only ever applies to a handful of outliers.
                reason, weight = f'presence {presence:.4f} < {min_presence}', 0.0
            else:
                reason, weight = None, bits ** gamma

            raw[feature] = weight
            type_stats[feature] = {
                'present_in_entries': present,
                'presence_rate': round(presence, 4),
                'distinct_values': len(counter),
                'entropy_bits': round(bits, 3),
                'effective_values': round(2 ** bits, 1),
                'zeroed_because': reason,
            }
        total = sum(raw.values())
        if not total:
            raise RuntimeError(f'every {entry_type} weight came out 0 - nothing to sample from')
        weights[entry_type] = {f: round(w / total, 4) for f, w in raw.items()}
        # Rounding leaves the sum a hair off 1; random.choices() renormalises anyway, but a
        # weights file that does not add up reads like a bug. Put the drift on the largest.
        drift = round(1 - sum(weights[entry_type].values()), 4)
        if drift:
            biggest = max(weights[entry_type], key=weights[entry_type].get)
            weights[entry_type][biggest] = round(weights[entry_type][biggest] + drift, 4)
        stats[entry_type] = type_stats
    return weights, stats


def report(weights, stats, shares, entries):
    for entry_type in (WORK, EDUCATION):
        logger.info(f'--- {entry_type}: {entries.get(entry_type, 0):,} entries ---')
        logger.info(f'    {"feature":22} {"presente":>9} {"distintos":>11} {"bits":>7} '
                    f'{"peso":>7} {"share~":>7}')
        for feature in sorted(ALL_FEATURES, key=lambda f: -weights[entry_type][f]):
            s = stats[entry_type][feature]
            note = f'  ({s["zeroed_because"]})' if s['zeroed_because'] else ''
            logger.info(f'    {feature:22} {s["presence_rate"]:8.1%} {s["distinct_values"]:>11,} '
                        f'{s["entropy_bits"]:7.2f} {weights[entry_type][feature]:7.4f} '
                        f'{shares[entry_type][feature]:6.1%}{note}')


def parse_exclusions(raw):
    """{'work'|'education'}:{feature} pairs from weights_exclusions, as a set of tuples.

    An empty value means no exclusions at all, which is how to let the data decide the
    education-side industry/company_size/job_title_name that v0.2_sentences_v2.json zeroed.
    """
    exclusions = set()
    for item in filter(None, (raw or '').split(',')):
        entry_type, _, feature = item.strip().partition(':')
        if entry_type not in (WORK, EDUCATION) or feature not in ALL_FEATURES:
            raise SystemExit(f'weights_exclusions: expected <work|education>:<feature>, '
                             f'got {item!r}')
        exclusions.add((entry_type, feature))
    return exclusions


def main():
    version = os.getenv('version')
    sentences_dir = os.getenv('sentences_dir')
    out_path = f'{LOCAL_WEIGHTS_DIR}/v{version}_{sentences_dir}.json'
    if os.path.exists(out_path) and not weights_overwrite:
        raise SystemExit(f'{out_path} already exists - set weights_overwrite=true in the .env, '
                         f'or point sentences_dir at the directory these weights are for')

    all_files = list_experience_files()
    random.seed(weights_seed)
    files = random.sample(all_files, min(weights_files, len(all_files)))
    logger.info(f'scanning {len(files)} of {len(all_files):,} experience files from '
                f'{paths.experiences_path} with {weights_processes} processes')

    values, patterns, entries = defaultdict(Counter), defaultdict(Counter), Counter()
    with Pool(weights_processes) as pool:
        for file_values, file_patterns, file_entries in tqdm(
                pool.imap_unordered(scan_file, files), total=len(files)):
            merge(values, file_values)
            merge(patterns, file_patterns)
            entries.update(file_entries)

    if not entries:
        raise SystemExit('no entries survived the session filters - nothing to weigh')

    exclusions = parse_exclusions(weights_exclusions)
    weights, stats = build_weights(values, entries, weights_gamma, weights_min_presence,
                                   exclusions)
    shares = predict_shares(weights, patterns)
    validate_feature_weights(weights, source=out_path)
    report(weights, stats, shares, entries)

    document = {
        'description': (
            f'Weights derived by 06b_build_sample_weights.py from {len(files)} experience '
            f'files ({sum(entries.values()):,} entries). Each feature gets a share of its '
            f'entry type proportional to the Miller-Madow corrected Shannon entropy of its '
            f'values, to the power weights_gamma={weights_gamma}, so a feature is sampled for '
            f'how much it distinguishes rather than by hand. "predicted_token_shares" is what '
            f'_choose_feature() renormalisation turns these weights into, excluding the '
            f'_filter() fallback and mm_fraction.'),
        'sentences_dir': sentences_dir,
        'feature_weights': weights,
        'generated': {
            'at': datetime.now().astimezone().isoformat(timespec='seconds'),
            'version': version,
            'files_scanned': len(files),
            'files_available': len(all_files),
            'weights_seed': weights_seed,
            'entries': dict(entries),
            'weights_gamma': weights_gamma,
            'weights_min_presence': weights_min_presence,
            'weights_exclusions': sorted(f'{t}:{f}' for t, f in exclusions),
            'include_studies': bool(int(os.getenv('include_studies'))),
            'min_len_sampling': int(os.getenv('min_len_sampling')),
            'max_len_sampling': int(os.getenv('max_len_sampling')),
            'predicted_token_shares': {t: {f: round(s, 4) for f, s in v.items()}
                                       for t, v in shares.items()},
            'feature_stats': stats,
        },
    }
    body = json.dumps(document, indent=2, ensure_ascii=False) + '\n'

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(body)
    logger.info(f'wrote {out_path}')

    if weights_upload:
        cloud_path = f'{CLOUD_WEIGHTS_DIR}/{os.path.basename(out_path)}'
        paths.cloud_storage.upload_serialized(cloud_path, body.encode('utf-8'))
        logger.info(f'uploaded {paths.etl_path}/{cloud_path}')

    logger.info(f'point the .env at it:  sampler_weights_file={out_path}')


if __name__ == '__main__':
    main()
