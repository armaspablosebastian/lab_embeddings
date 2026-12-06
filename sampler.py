import os
import json
import paths
from tokenizer import Tokenizer
import tempfile
from datetime import datetime as dt
from random import random, choice, choices
from loguru import logger
from dotenv import load_dotenv

load_dotenv()
mm_fraction = float(os.getenv('mm_fraction'))

# How _sample_ngrams() picks among the n-grams of one value: an n-gram of n words gets weight
# n ** ngram_length_exponent. 0 (the default) gives every n-gram weight 1, i.e. the uniform
# choice this has always done; 1 makes a trigram 3x as likely as a unigram, 2 makes it 9x.
# Raising it fights fragmentation: with uniform choice ~69% of the free-text tokens emitted are
# bare unigrams ('degree', 'science', 'senior'), which compete with the whole value they came
# from. Changing it changes the corpus, so it belongs to a new sentences_dir.
ngram_length_exponent = float(os.getenv('ngram_length_exponent', 0))

# Plain '=': gensim chokes on control bytes, so the separator has to be
# printable. A value can contain '=' too, but that's harmless because the
# feature name never does - parsing splits on the FIRST '=' from the left,
# so everything after it belongs to the value (see TOKEN_RE in
# 08_report_sentences.py).
TOKEN_SEPARATOR = '='

CATEGORIC_FEATURES = [
    'country_name',
    'industry',
    'company_id',
    'company_size',
    'admin_area_1_name',
]

FREE_TEXT_FEATURES = [
    'job_title_name',
    'field_of_study',
    'degree',
]

NUMERIC_FEATURES = []

ALL_FEATURES = CATEGORIC_FEATURES + FREE_TEXT_FEATURES + NUMERIC_FEATURES

# Each session entry is tagged by the caller (07_sample_sentences.parse_sessions) with
# ENTRY_TYPE_KEY = 'work' or 'education', and _choose_feature() uses that type's weights:
# an education entry also carries its university's company_id/industry/size/location, so
# with a single set of weights degree and field_of_study barely got sampled.
#
# The weights live in JSON files under sampler_weights/ (one per sentences version), chosen
# with `sampler_weights_file` in the .env - see load_feature_weights() for the format.
# Every feature in ALL_FEATURES needs an explicit weight for both types (0 = never sampled
# for that type), so a missing or misspelled one fails loudly instead of silently shifting
# the mix. Only ratios matter within a type (random.choices normalizes), and only among the
# features present in the entry.
ENTRY_TYPE_KEY = 'entry_type'
WORK, EDUCATION = 'work', 'education'


def load_feature_weights(path=None):
    """{'work': {feature: weight}, 'education': {...}} from a sampler_weights/*.json file
    (its 'feature_weights' key). `path` defaults to `sampler_weights_file` in the .env."""
    if path is None:
        path = os.getenv('sampler_weights_file')
        if not path:
            raise ValueError('Set sampler_weights_file in the .env (e.g. sampler_weights/v0.2_sentences_v2.json)')
    with open(path, encoding='utf-8') as f:
        weights = json.load(f)['feature_weights']
    validate_feature_weights(weights, source=path)
    return weights


def validate_feature_weights(weights, source='feature_weights'):
    if set(weights) != {WORK, EDUCATION}:
        raise ValueError(f'{source}: must be keyed by {WORK!r} and {EDUCATION!r}, got {sorted(weights)}')
    for entry_type, w in weights.items():
        missing = sorted(set(ALL_FEATURES) - set(w))
        unknown = sorted(set(w) - set(ALL_FEATURES))
        if missing or unknown:
            raise ValueError(f'{source}: {entry_type} weights missing {missing}, unknown {unknown}')
        bad = {f: v for f, v in w.items() if not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0}
        if bad:
            raise ValueError(f'{source}: {entry_type} weights must be numbers >= 0, got {bad}')
        if not any(v > 0 for v in w.values()):
            raise ValueError(f'{source}: every {entry_type} weight is 0')

# admin_area_1_name (state/province of the company HQ) is emitted together with its
# country, because the same region name exists in several countries (Punjab: India and
# Pakistan; San Juan: Argentina and Puerto Rico). '__' separates them since a single '_'
# already replaces spaces: 'New York' + 'United States' -> new_york__united_states, so
# the country can be recovered by splitting on the last '__'. No allow-list: the old
# 99th-percentile filter kept only a few dozen regions and dropped ~76% of mentions.
REGION_COUNTRY_SEPARATOR = '__'

# NUMERIC_FEATURES is empty, so there is nothing left to bucket by quantiles: the stats
# pickle, QUANTILE_LEVELS and the numeric_edges table they fed are all gone. Same for the
# hq_location / admin_area_1_name allow-lists (see sampler_old.py). Restore them if
# numeric features or a region filter come back.

def _with_region_country(exp):
    """Copy of exp whose admin_area_1_name is '<region>__<country>', or None if either is
    missing (a region without its country would be ambiguous). Spaces are turned into '_'
    later by Sampler._filter(), like every other categorical value."""
    exp = dict(exp)
    region, country = exp.get('admin_area_1_name'), exp.get('country_name')
    if region is None or country is None:
        exp['admin_area_1_name'] = None
    else:
        exp['admin_area_1_name'] = region.strip() + REGION_COUNTRY_SEPARATOR + country.strip()
    return exp

def _add_duration(exp):
    """Get duration of experience. None if cant get it. Add it and return same dict

    UNUSED since duration_years was dropped from CATEGORIC_FEATURES: it consistently hurt
    training. The call used to sit in sample()'s repetition loop, running
    len(session)**2 * constant_rep times per person for a value nothing sampled. Kept for
    reference in case the feature comes back - re-add the call before re-adding the feature.
    """
    if exp['end_date'] is not None:
        duration =  (dt.fromisoformat(exp['end_date']) - dt.fromisoformat(exp['start_date']) ).days//365
        if duration < 0:
            # end_date before start_date - upstream data error (the end tends to be
            # YYYY-01-01 of the start year, so a job starting in July yields -181 days,
            # and floor division makes that -1 rather than 0). Treat it as unknown so
            # _choose_feature() drops duration_years from the pool for this experience
            # instead of emitting a meaningless duration_years=-1 token.
            exp['duration_years'] = None
        elif duration < 6:
            exp['duration_years'] = str(duration)
        elif duration < 8:
             exp['duration_years'] = "6-7"
        elif duration < 10:
             exp['duration_years'] = "8-9"
        elif duration < 15:
             exp['duration_years'] = "10-14"
        elif duration < 20:
             exp['duration_years'] = "15-19"
        else:
             exp['duration_years'] = "20+"
    else:
        exp['duration_years'] = None
    return exp

def _sample_ngrams(tokens, length_exponent=None):
    """Sample from list of tokens, that contains tokens, bi-grams, trigrams and tetragrams (delimited with _)

    Weighted by n-gram length when length_exponent (default: the ngram_length_exponent setting)
    is non-zero; at 0 it is the plain uniform choice, down to the single RNG draw it always made.
    """
    exponent = ngram_length_exponent if length_exponent is None else length_exponent
    if not exponent:
        return choice(tokens)
    # An n-gram's word count is its '_' count + 1, the separator Tokenizer joins collocations with.
    weights = [(t.count('_') + 1) ** exponent for t in tokens]
    return choices(tokens, weights=weights)[0]



class Sampler():
    def __init__(self, feature_weights=None, features=None, required_features=None,
                 drop_null_company=True, constant_rep=5):
        # feature_weights: optional {'work': {feature: weight}, 'education': {...}} (see
        # load_feature_weights()), used directly (no transformation) by _choose_feature() via
        # random.choices() with the weights of each entry's type. Defaults to None (uniform,
        # original behavior).
        #
        # features: optional subset of ALL_FEATURES to sample from. Defaults to all of them.
        # Pass e.g. ['job_title_name'] to build a single-feature corpus.
        #
        # required_features: optional list of features that EVERY experience in a session must
        # have. A session with even one experience missing any of them is dropped whole, the
        # same way company_id/start_date are handled in sample().
        #
        # drop_null_company: whether a session is dropped when any experience has a null/0
        # company_id. Worth it for the full corpus (those experiences lose every
        # company-derived feature), pointless for one built from job_title_name alone.
        #
        # constant_rep: sentences per person are len(session) * constant_rep. Repetitions are
        # not copies - _sample_ngrams() picks a different n-gram of the same value each time,
        # so a higher value buys n-gram diversity, not redundancy.
        self.constant_rep = constant_rep
        self.features = features if features is not None else ALL_FEATURES
        self.required_features = required_features or []
        self.drop_null_company = drop_null_company
        self.collocations = self._get_collocations()
        self.mm_fraction = mm_fraction
        self.mm_prob = self.mm_fraction / (1 - self.mm_fraction) if self.mm_fraction > 0 else 0.0
        if feature_weights is not None:
            validate_feature_weights(feature_weights)
        self.feature_weights = feature_weights

    def settings(self):
        """The knobs that change what sample() emits, for the record kept next to the sentences.

        Whatever is in here gets written and checked by 07's record_weights(), so a sampler
        parameter missing from this dict is one that a resumed run can change without anything
        noticing. Add new ones here. The feature weights travel separately (they are the bulk of
        the record) and the session length filters belong to 07, which applies them.
        """
        return {
            'ngram_length_exponent': ngram_length_exponent,
            'mm_fraction': self.mm_fraction,
            'constant_rep': self.constant_rep,
            'features': sorted(self.features),
            'required_features': sorted(self.required_features),
            'drop_null_company': self.drop_null_company,
            # Only the path: a rerun of 03 can replace the models under it without this
            # changing. Record their sizes or ETags here if that ever bites.
            'collocations': paths.collocations_path,
        }

    def _get_collocations(self):
        # Only the free-text features actually being sampled: loading the others would
        # cost hundreds of MB per process for tokenizers nothing ever calls.
        collocations = dict()
        for feature in [f for f in FREE_TEXT_FEATURES if f in self.features]:
            colloc_path = paths.get_collocations_out_path(feature)
            if paths.cloud_storage.cloud_path_exists(colloc_path):
                with tempfile.NamedTemporaryFile(delete=True) as tmp:
                    paths.cloud_storage.fetch_local(colloc_path, tmp.name)
                    colloc = Tokenizer.load(tmp.name)
                    collocations[feature] = colloc
            else:
                logger.info(f"BE CAREFUL! There is no collocation for the feature {feature}.")

        return collocations


    def _choose_feature(self, exp):
        """ Chooses the feature that will sample from"""

        options = [o for o in self.features if exp.get(o) is not None]

        if self.feature_weights is None:
            return choice(options) if options else None

        weights = self.feature_weights[exp[ENTRY_TYPE_KEY]]
        options = [o for o in options if weights[o] > 0]
        if not options:
            return None
        return choices(options, weights=[weights[o] for o in options])[0]

    def _filter(self, chosen_feature, chosen_value, exp):
        if isinstance(chosen_value, list):
            chosen_value = choice(chosen_value)

        if chosen_feature in FREE_TEXT_FEATURES:
            if chosen_value is None:
                tokens = []
            else:
                tokenizer = self.collocations[chosen_feature]
                tokens = [t for t in tokenizer.tokenize(chosen_value) if t.lower() != 'nan']
            if len(tokens)!=0:
                sampling_value = _sample_ngrams(tokens)
            else:
                exp2 = dict(exp)
                exp2[chosen_feature] = None
                chosen_feature2 = self._choose_feature(exp2)
                if chosen_feature2 is None:
                    return None
                chosen_value2 = exp2[chosen_feature2]
                sampling_value = self._filter(chosen_feature2,chosen_value2,exp2)
                if sampling_value is None:
                    return None
                sampling_value = str(sampling_value).strip().replace(" ", "_").strip('_')
                return sampling_value
        
        else:
            if isinstance(chosen_value, float) and chosen_value.is_integer():
                sampling_value = int(chosen_value)
            else:
                sampling_value = chosen_value

        sampling_value = str(sampling_value).strip().replace(" ", "_").strip('_')
        return sampling_value

    def sample(self, persons):
        """INPUT: [[dicts]] a list of sessions. Each element is a session, i.e a list of dictionaries. Each dictionary is one experience. 
           OUTPUT: [strs] where each str is one sentence generated from one session.
        """
        data = []
        n = len(persons)
        for i, person in enumerate(persons):
            person_id = person.get('person_id')
            session = person.get('session')
            # .get(): v0.2 experiences come from Spark's JSON writer, which omits null fields,
            # so a missing date is an absent key rather than an explicit null.
            session = [] if any(exp.get('start_date') is None for exp in session) else session
            # company_id = 0 means null upstream (confirmed with the data team): it's a
            # "search company", and its metadata is never going to exist on our side - there
            # is no COALESCE coming. Those rows fail the li_companies join, so company_name /
            # industry / company_size / country_name all come back null and the experience
            # carries almost no signal. Dropping the whole person costs ~37% of them, which is
            # only worth paying when company-derived features are actually being sampled -
            # hence the opt-out for corpora built from a single non-company feature.
            if self.drop_null_company:
                session = [] if any(exp.get('company_id') in (None, 0) for exp in session) else session

            # Same all-or-nothing rule for any caller-declared required feature: one
            # experience missing it drops the whole person, so every sentence keeps a
            # complete chronological trace instead of one with silent holes.
            if self.required_features:
                session = [] if any(exp.get(f) is None
                                    for exp in session
                                    for f in self.required_features) else session

            if len(session)>0:
                session = sorted(session, key = lambda x : dt.fromisoformat(x['start_date']))

            # Once per person (not per repetition). Done here, not in _choose_feature(), so
            # the value keeps its country even in the mm step's exp_without copy.
            if 'admin_area_1_name' in self.features:
                session = [_with_region_country(exp) for exp in session]

            repetitions = len(session) * self.constant_rep
            for _ in range(repetitions):
                sentence = []
                discard = False
                for exp in session:
                    chosen_feature = self._choose_feature(exp)
                    if chosen_feature is None:
                        discard = True
                        break
                    chosen_value = exp[chosen_feature]
                    sampling_value = self._filter(chosen_feature,chosen_value,exp)
                    if sampling_value is None:
                        discard = True
                        break

                    sentence.append(chosen_feature+TOKEN_SEPARATOR+sampling_value.lower())

                    if self.mm_prob > 0 and random() < self.mm_prob:
                        exp_without = {k: v for k, v in exp.items() if k != chosen_feature}
                        chosen_feature2 = self._choose_feature(exp_without)
                        if chosen_feature2 is not None:
                            chosen_value2 = exp_without[chosen_feature2]
                            sampling_value2 = self._filter(chosen_feature2,chosen_value2,exp_without)
                            if sampling_value2 is not None:
                                sentence.append(chosen_feature2+TOKEN_SEPARATOR+sampling_value2.lower())

                if not discard:
                    data.append(sentence)
        return data
                
