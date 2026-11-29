"""Health report of the sampled sentences, to run before training.

Two parts:
  1. Completeness (all files, listing only - no downloads): every experiences part file
     should have its sentences file; counts missing, extra and empty outputs.
  2. Content (a random sample of files, downloaded and parsed in parallel):
     - malformed lines (not JSON / not a list / empty list)
     - sentence length distribution, sentences shorter than min_len_sampling
     - token format: 'feature=value', known feature, value issues (empty, whitespace or
       control bytes, uppercase, null-like, non-numeric company_id, admin_area_1_name
       without exactly one '__', leading/trailing '_', very long)
     - share of tokens per feature (next to its work/education weights in the sampler)
     - vocabulary per feature, top values, and how much survives a training min_count
     - duplicate sentences within a file (constant_rep repeats each person)
     - random example sentences

Writes data/reports/sentences_report.html, uploads it to v{version}/reports/, and prints
the automatic checks to the console. Exits with code 1 if a blocking check fails.

Env (optional): report_sentences_files (default 300; 0 = all files),
                report_sentences_processes (default: fetching_processes or 8).
"""
import os
import re
import sys
import io
import json
import base64
import random
import multiprocessing
from collections import Counter, defaultdict
from html import escape
from time import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from dotenv import load_dotenv
from loguru import logger
from atpbar import register_reporter, find_reporter, flush, atpbar

import paths
import importlib
from sampler import ALL_FEATURES, TOKEN_SEPARATOR, REGION_COUNTRY_SEPARATOR, WORK, EDUCATION
from build_quantiles import list_experience_files, get_chunks, collect_results
sample_sentences = importlib.import_module('07_sample_sentences')  # read_recorded_weights()

logger.remove()
logger.add(sys.stderr, level="INFO")

load_dotenv()
min_len_sampling = int(os.getenv('min_len_sampling'))
max_len_sampling = int(os.getenv('max_len_sampling'))
SAMPLE_FILES = int(os.getenv('report_sentences_files', 300))
PROCESSES = int(os.getenv('report_sentences_processes', os.getenv('fetching_processes', 8)))

OUTPUT_HTML = 'sentences_report.html'
LOCAL_REPORTS_DIR = os.path.join('data', 'reports')
SEED = 12345

EMPTY_GZIP_MAX_BYTES = 40          # a gzip of b'' is ~20 bytes
N_EXAMPLE_SENTENCES = 30
N_ISSUE_EXAMPLES = 5
N_TOP_VALUES = 20
MIN_COUNTS = [1, 5, 10, 50, 100]
LONG_VALUE_CHARS = 100
NULL_LIKE = {'nan', 'none', 'null', 'n/a', 'na', 'undefined', '-', '0'}

WHITESPACE_OR_CONTROL_RE = re.compile(r'[\s\x00-\x1f\x7f]')

CHART_BG = '#1e1e1e'
CHART_FG = '#e0e0e0'
CHART_ACCENT = '#5b9bd5'
CHART_SECOND = '#ed7d31'


# ---------------------------------------------------------------- completeness

def list_with_sizes(prefix):
    """{basename: size} of every object under `prefix` (one paginated listing)."""
    pcloud_path = paths.cloud_storage.parse_s3_path(prefix)
    paginator = paths.cloud_storage.s3_client.get_paginator('list_objects_v2')
    sizes = {}
    for page in paginator.paginate(Bucket=pcloud_path.bucket, Prefix=pcloud_path.key):
        for obj in page.get('Contents', []):
            sizes[os.path.basename(obj['Key'])] = obj['Size']
    return sizes


def check_completeness():
    inputs = {os.path.basename(f) for f in list_experience_files()}
    # Trailing '/': listing is by prefix, and 'v0.2/sentences' would also match 'sentences_small/'.
    outputs = list_with_sizes(paths.sentences_path + '/')
    missing = sorted(inputs - outputs.keys())
    extra = sorted(k for k in outputs.keys() - inputs if not k.startswith('_'))  # '_x': metadata, e.g. weights
    empty = sorted(k for k, size in outputs.items() if k in inputs and size <= EMPTY_GZIP_MAX_BYTES)
    non_empty = sorted(k for k, size in outputs.items() if k in inputs and size > EMPTY_GZIP_MAX_BYTES)
    return dict(n_inputs=len(inputs), n_outputs=len(outputs), missing=missing, extra=extra, empty=empty,
                non_empty=non_empty, total_bytes=sum(outputs.values()))


# ---------------------------------------------------------------- content

def value_issues(feature, value):
    """Names of the problems found in one token value (empty list if fine)."""
    issues = []
    if value == '':
        return ['empty value']
    if WHITESPACE_OR_CONTROL_RE.search(value):
        issues.append('whitespace/control char')
    if value != value.lower():
        issues.append('uppercase')
    if value in NULL_LIKE:
        issues.append('null-like value')
    if value.startswith('_') or value.endswith('_'):
        issues.append("leading/trailing '_'")
    if len(value) > LONG_VALUE_CHARS:
        issues.append(f'longer than {LONG_VALUE_CHARS} chars')
    if feature == 'company_id' and not value.isdigit():
        issues.append('non-numeric company_id')
    if feature == 'admin_area_1_name':
        parts = value.split(REGION_COUNTRY_SEPARATOR)
        if len(parts) != 2 or not all(p.strip('_') for p in parts):
            issues.append(f"not '<region>{REGION_COUNTRY_SEPARATOR}<country>'")
    return issues


def new_result():
    return dict(files=0, empty_files=0, lines=0, malformed=Counter(), malformed_examples=[],
                sentences=0, tokens=0, length=Counter(), short_sentences=0,
                feature_tokens=Counter(), values=defaultdict(Counter),
                bad_tokens=Counter(), bad_token_examples=defaultdict(list),
                issues=Counter(), issue_examples=defaultdict(list),
                duplicate_sentences=0, examples=[])


def add_example(lst, item, limit=N_ISSUE_EXAMPLES):
    if len(lst) < limit:
        lst.append(item)


def analyze_file(file_key, r, rng):
    r['files'] += 1
    raw = paths.cloud_storage.download_gzipped(file_key)
    if not raw:
        r['empty_files'] += 1
        return
    seen = set()
    # split('\n'), not splitlines(): values may contain U+2028 & co.
    for line in raw.decode().split('\n'):
        if not line.strip():
            continue
        r['lines'] += 1
        try:
            sentence = json.loads(line)
        except json.JSONDecodeError:
            r['malformed']['invalid JSON'] += 1
            add_example(r['malformed_examples'], line[:200])
            continue
        if not isinstance(sentence, list) or not all(isinstance(t, str) for t in sentence):
            r['malformed']['not a list of strings'] += 1
            add_example(r['malformed_examples'], line[:200])
            continue
        if not sentence:
            r['malformed']['empty sentence'] += 1
            continue

        r['sentences'] += 1
        r['tokens'] += len(sentence)
        r['length'][len(sentence)] += 1
        if len(sentence) < min_len_sampling:
            r['short_sentences'] += 1
        key = hash(line)
        if key in seen:
            r['duplicate_sentences'] += 1
        seen.add(key)
        # Reservoir of example sentences (approximate across workers: each keeps its own).
        if len(r['examples']) < N_EXAMPLE_SENTENCES:
            r['examples'].append(sentence)
        elif rng.random() < N_EXAMPLE_SENTENCES / r['sentences']:
            r['examples'][rng.randrange(N_EXAMPLE_SENTENCES)] = sentence

        for token in sentence:
            feature, sep, value = token.partition(TOKEN_SEPARATOR)
            if not sep:
                r['bad_tokens']['no separator'] += 1
                add_example(r['bad_token_examples']['no separator'], token)
                continue
            if feature not in ALL_FEATURES:
                r['bad_tokens']['unknown feature'] += 1
                add_example(r['bad_token_examples']['unknown feature'], token)
                continue
            r['feature_tokens'][feature] += 1
            r['values'][feature][value] += 1
            for issue in value_issues(feature, value):
                r['issues'][(feature, issue)] += 1
                add_example(r['issue_examples'][(feature, issue)], token)


def merge(total, r):
    for k in ('files', 'empty_files', 'lines', 'sentences', 'tokens', 'short_sentences', 'duplicate_sentences'):
        total[k] += r[k]
    for k in ('malformed', 'length', 'feature_tokens', 'bad_tokens', 'issues'):
        total[k].update(r[k])
    for feature, counter in r['values'].items():
        total['values'][feature].update(counter)
    for lst_key in ('malformed_examples', 'examples'):
        for item in r[lst_key]:
            add_example(total[lst_key], item, N_EXAMPLE_SENTENCES)
    for dict_key in ('bad_token_examples', 'issue_examples'):
        for k, items in r[dict_key].items():
            for item in items:
                add_example(total[dict_key][k], item)


def worker(reporter, chunk, name, results_queue, seed):
    register_reporter(reporter)
    rng = random.Random(seed)
    r = new_result()
    for file_key in atpbar(chunk, name=name):
        analyze_file(file_key, r, rng)
    r['values'] = dict(r['values'])
    r['bad_token_examples'] = dict(r['bad_token_examples'])
    r['issue_examples'] = dict(r['issue_examples'])
    results_queue.put(r)


def analyze_sample(file_keys):
    reporter = find_reporter()
    results_queue = multiprocessing.Queue()
    chunks = [c for c in get_chunks(file_keys, PROCESSES) if c]
    procs = [multiprocessing.Process(target=worker, name=f'task {i}',
                                     args=(reporter, chunk, f'task {i}', results_queue, SEED + i))
             for i, chunk in enumerate(chunks)]
    for p in procs:
        p.start()
    total = new_result()
    try:
        for r in collect_results(procs, results_queue, len(chunks)):
            merge(total, r)
    finally:
        flush()
    return total


def min_count_coverage(counter):
    """[(min_count, distinct values kept, % of distinct, % of token mass)] for MIN_COUNTS."""
    n_distinct, mass = len(counter), sum(counter.values())
    rows = []
    for mc in MIN_COUNTS:
        kept = [c for c in counter.values() if c >= mc]
        rows.append((mc, len(kept), 100 * len(kept) / max(n_distinct, 1), 100 * sum(kept) / max(mass, 1)))
    return rows


def length_quantiles(length_counter, qs=(0, 0.01, 0.25, 0.5, 0.75, 0.99, 1)):
    total = sum(length_counter.values())
    out, acc, items = {}, 0, sorted(length_counter.items())
    targets = list(qs)
    for length, count in items:
        acc += count
        while targets and acc >= targets[0] * total:
            out[targets.pop(0)] = length
    return out


# ---------------------------------------------------------------- checks

def automatic_checks(comp, r, recorded):
    """[(level, message)] where level is 'ERROR' (blocks training) or 'WARN'."""
    checks = []
    if comp['missing']:
        checks.append(('ERROR', f"{len(comp['missing']):,} experience files have no sentences file "
                                f"(e.g. {comp['missing'][0]}). Rerun 07_sample_sentences.py: it resumes."))
    if comp['extra']:
        checks.append(('WARN', f"{len(comp['extra']):,} files in {paths.sentences_path}/ have no matching "
                               f"experiences file (e.g. {comp['extra'][0]}): leftovers from another run?"))
    if comp['empty']:
        pct = 100 * len(comp['empty']) / max(comp['n_outputs'], 1)
        checks.append(('WARN', f"{len(comp['empty']):,} sentences files are empty ({pct:.1f}%). Normal only if "
                               f"no person in that experiences file passes the sampler's filters."))
    if r['malformed']:
        checks.append(('ERROR', f"Malformed lines: {dict(r['malformed'])}."))
    if r['bad_tokens']:
        checks.append(('ERROR', f"Tokens without '{TOKEN_SEPARATOR}' or with an unknown feature: "
                                f"{dict(r['bad_tokens'])}."))
    if r['short_sentences']:
        pct = 100 * r['short_sentences'] / max(r['sentences'], 1)
        checks.append(('WARN', f"{r['short_sentences']:,} sentences ({pct:.2f}%) are shorter than "
                               f"min_len_sampling={min_len_sampling}."))
    for (feature, issue), n in sorted(r['issues'].items()):
        level = 'ERROR' if issue in ('empty value', 'whitespace/control char') else 'WARN'
        pct = 100 * n / max(r['feature_tokens'][feature], 1)
        checks.append((level, f"{feature}: {n:,} tokens ({pct:.2f}%) with {issue}, e.g. "
                              f"{r['issue_examples'][(feature, issue)][:3]}"))
    if recorded is None:
        checks.append(('WARN', f"{paths.sentences_path}/_sampler_weights.json not found: unknown weights "
                               f"(sampled before 07 recorded them)."))
        return checks
    weights = recorded['feature_weights']
    for feature in ALL_FEATURES:
        if r['feature_tokens'][feature] == 0 and any(w[feature] > 0 for w in weights.values()):
            checks.append(('ERROR', f"{feature} never appears in the sample although it has a weight."))
    return checks


# ---------------------------------------------------------------- html

def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('ascii')


def style_axes(ax):
    ax.set_facecolor(CHART_BG)
    ax.tick_params(axis='x', colors=CHART_FG)
    ax.tick_params(axis='y', colors=CHART_FG)
    for spine in ax.spines.values():
        spine.set_color(CHART_FG)


def length_chart(length_counter):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    fig.patch.set_facecolor(CHART_BG)
    xs = sorted(length_counter)
    ax.bar(xs, [length_counter[x] for x in xs], color=CHART_ACCENT)
    ax.axvline(min_len_sampling - 0.5, color=CHART_SECOND, linestyle='--', label=f'min_len={min_len_sampling}')
    ax.set_title('Tokens per sentence', color=CHART_FG)
    ax.set_xlabel('tokens', color=CHART_FG)
    ax.set_ylabel('sentences', color=CHART_FG)
    ax.legend(facecolor=CHART_BG, labelcolor=CHART_FG)
    style_axes(ax)
    fig.tight_layout()
    return fig_to_base64(fig)


def share_chart(feature_tokens):
    total = max(sum(feature_tokens.values()), 1)
    feats = ALL_FEATURES
    fig, ax = plt.subplots(figsize=(7, 3.5))
    fig.patch.set_facecolor(CHART_BG)
    ax.bar(range(len(feats)), [100 * feature_tokens[f] / total for f in feats], color=CHART_ACCENT)
    ax.set_xticks(list(range(len(feats))))
    ax.set_xticklabels(feats, rotation=30, ha='right')
    ax.set_ylabel('% of tokens', color=CHART_FG)
    ax.set_title('Token share per feature', color=CHART_FG)
    style_axes(ax)
    fig.tight_layout()
    return fig_to_base64(fig)


def table(headers, rows):
    head = ''.join(f'<th>{escape(str(h))}</th>' for h in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{escape(str(c))}</td>' for c in row) + '</tr>' for row in rows)
    return f'<table><tr>{head}</tr>{body}</table>'


def render_html(comp, r, checks, n_sampled, elapsed, recorded):
    total_tokens = max(sum(r['feature_tokens'].values()), 1)
    lq = length_quantiles(r['length'])

    checks_html = ''.join(f'<li class="{lvl.lower()}"><strong>{lvl}</strong> {escape(msg)}</li>'
                          for lvl, msg in checks) or '<li>Nothing unusual found.</li>'

    summary = table(['', ''], [
        ('experiences files', f"{comp['n_inputs']:,}"),
        ('sentences files', f"{comp['n_outputs']:,} ({comp['total_bytes'] / 1e9:.1f} GB)"),
        ('missing / extra / empty', f"{len(comp['missing']):,} / {len(comp['extra']):,} / {len(comp['empty']):,}"),
        ('weights', recorded.get('sampler_weights_file') if recorded else 'unknown (no _sampler_weights.json)'),
        ('files analysed (sample)', f'{n_sampled:,}'),
        ('sentences in sample', f"{r['sentences']:,}"),
        ('tokens in sample', f"{r['tokens']:,}"),
        ('sentences per file (mean)', f"{r['sentences'] / max(r['files'], 1):,.0f}"),
        ('estimated total sentences', f"{r['sentences'] / max(r['files'], 1) * comp['n_outputs']:,.0f}"),
        ('tokens per sentence p0/p1/p25/p50/p75/p99/p100', ' / '.join(str(lq.get(q, '-')) for q in lq)),
        ('duplicate sentences within a file', f"{r['duplicate_sentences']:,} "
                                              f"({100 * r['duplicate_sentences'] / max(r['sentences'], 1):.1f}%)"),
    ])

    share_rows = [(f, f"{r['feature_tokens'][f]:,}", f"{100 * r['feature_tokens'][f] / total_tokens:.1f}%",
                   recorded['feature_weights'][WORK][f] if recorded else '?',
                   recorded['feature_weights'][EDUCATION][f] if recorded else '?',
                   f"{len(r['values'].get(f, {})):,}")
                  for f in ALL_FEATURES]

    feature_sections = ''
    for f in ALL_FEATURES:
        counter = r['values'].get(f, Counter())
        top = [(v, f'{c:,}', f'{100 * c / max(sum(counter.values()), 1):.2f}%') for v, c in counter.most_common(N_TOP_VALUES)]
        cov = [(mc, f'{k:,}', f'{pd:.1f}%', f'{pm:.1f}%') for mc, k, pd, pm in min_count_coverage(counter)]
        feature_sections += (f'<div class="chart"><h3>{f}</h3>'
                             f'{table(["value", "tokens", "%"], top)}'
                             f'<p class="subtitle">If training used min_count (computed on the sample, so it '
                             f'underestimates what survives on the full corpus):</p>'
                             f'{table(["min_count", "distinct kept", "% distinct", "% of tokens"], cov)}</div>')

    examples = ''.join(f'<li><code>{escape(" ".join(s))}</code></li>' for s in r['examples'])

    return f'''<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Reporte de sentences</title>
<style>
body {{ font-family: -apple-system, Arial, sans-serif; margin: 2rem; background: #121212; color: #e0e0e0; }}
h1, h2, h3 {{ color: #f0f0f0; }}
h1 {{ margin-bottom: 0; }}
.subtitle {{ color: #999; margin-top: 0.25rem; }}
table {{ border-collapse: collapse; margin: 1rem 0; width: 100%; }}
td, th {{ border: 1px solid #3a3a3a; padding: 4px 10px; text-align: left; font-size: 0.85rem; }}
.charts {{ display: flex; flex-wrap: wrap; gap: 1.5rem; }}
.chart {{ flex: 1 1 45%; min-width: 420px; }}
.chart img {{ max-width: 100%; }}
code {{ background: #1f2026; padding: 0.1rem 0.35rem; border-radius: 4px; font-size: 0.8rem; }}
li.error {{ color: #ff6b6b; }}
li.warn {{ color: #f0c674; }}
ul {{ line-height: 1.6; }}
</style>
</head>
<body>
<h1>Reporte de sentences</h1>
<p class="subtitle">{escape(paths.sentences_path)} &middot; completitud sobre todos los archivos, contenido sobre
{n_sampled:,} archivos al azar (seed {SEED}) &middot; {elapsed:.0f}s</p>

<h2>Chequeos automaticos</h2>
<ul>{checks_html}</ul>

<h2>Resumen</h2>
{summary}

<h2>Distribuciones</h2>
<div class="charts">
<div class="chart"><img src="data:image/png;base64,{length_chart(r['length'])}"/></div>
<div class="chart"><img src="data:image/png;base64,{share_chart(r['feature_tokens'])}"/></div>
</div>
{table(['feature', 'tokens', '% of tokens', 'weight (work)', 'weight (education)', 'distinct values'], share_rows)}

<h2>Valores por feature</h2>
<div class="charts">
{feature_sections}
</div>

<h2>Ejemplos de sentences</h2>
<ul>{examples}</ul>
</body>
</html>
'''


# ---------------------------------------------------------------- main

def build_sentences_report():
    start = time()
    logger.info('Checking completeness (listing only)...')
    comp = check_completeness()

    non_empty = [f'{paths.sentences_path}/{k}' for k in comp['non_empty']]
    rng = random.Random(SEED)
    sample = non_empty if SAMPLE_FILES <= 0 or SAMPLE_FILES >= len(non_empty) else rng.sample(non_empty, SAMPLE_FILES)
    logger.info(f'Analysing {len(sample):,} of {len(non_empty):,} non-empty sentences files '
                f'with {PROCESSES} processes...')
    r = analyze_sample(sample)

    recorded = sample_sentences.read_recorded_weights(paths.sentences_path)
    checks = automatic_checks(comp, r, recorded)
    html = render_html(comp, r, checks, len(sample), time() - start, recorded)

    os.makedirs(LOCAL_REPORTS_DIR, exist_ok=True)
    local_path = os.path.join(LOCAL_REPORTS_DIR, OUTPUT_HTML)
    with open(local_path, 'w', encoding='utf-8') as f:
        f.write(html)
    logger.info(f'Reporte generado en {os.path.abspath(local_path)}')
    out_path = f'{paths.reports_path}/{OUTPUT_HTML}'
    paths.cloud_storage.upload_serialized(out_path, html.encode('utf-8'))
    logger.info(f'Reporte subido a {out_path}')

    for level, msg in checks:
        (logger.error if level == 'ERROR' else logger.warning)(msg)
    if not checks:
        logger.info('Chequeos automaticos: nada raro.')
    logger.info(f'Listo en {time() - start:.0f}s')
    return not any(level == 'ERROR' for level, _ in checks)


def main():
    multiprocessing.set_start_method('fork')
    if not build_sentences_report():
        sys.exit(1)


if __name__ == '__main__':
    main()
