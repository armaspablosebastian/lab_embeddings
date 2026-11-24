import os
import re
import sys
import json
import base64
import io
import shutil
import hashlib
import random
import multiprocessing
from collections import Counter
from datetime import datetime, date
from time import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from dotenv import load_dotenv
from loguru import logger
from atpbar import register_reporter, find_reporter, flush, atpbar

import paths
from fetcher import Fetcher

logger.remove()
logger.add(sys.stderr, level="INFO")

load_dotenv()

reporting_processes = int(os.getenv('reporting_processes', os.getenv('fetching_processes', 4)))

OUTPUT_HTML = 'data_report.html'
PARTIALS_DIR = 'report_experiences_partials'
# New pipeline (Databricks/Spark) writes hash-partitioned part files, not one file per person_id range:
#   part-00000-tid-<...>-c000.json.gz  (+ _SUCCESS / _committed_* / _started_* markers)
PART_FILE_RE = re.compile(r'/part-\d+[^/]*\.json\.gz$')
SUCCESS_MARKER = '_SUCCESS'

TODAY = date.today()
OLD_DATE_CUTOFF = date(1950, 1, 1)

DURATION_BINS_DAYS = [0, 30, 90, 180, 365, 730, 1825, 3650, float('inf')]
DURATION_LABELS =    ['<1m', '1-3m', '3-6m', '6-12m', '1-2y', '2-5y', '5-10y', '10y+']

GAP_BINS_DAYS = [float('-inf'), 0, 30, 90, 180, 365, 730, 1825, float('inf')]
GAP_LABELS =    ['overlap', '<1m', '1-3m', '3-6m', '6-12m', '1-2y', '2-5y', '5y+']

FOLLOWERS_BINS = [0, 10, 100, 1000, 10000, 100000, float('inf')]
FOLLOWERS_LABELS = ['0-10', '10-100', '100-1k', '1k-10k', '10k-100k', '100k+']

NULLABLE_EXP_FIELDS = ('job_title_name', 'company_name', 'industry', 'country_name', 'start_date', 'end_date')
EDU_NULLABLE_FIELDS = ('degree', 'company_name', 'industry', 'country_name', 'start_date', 'end_date')

CHART_BG = '#1e1e1e'
CHART_FG = '#e0e0e0'
CHART_ACCENT = '#5b9bd5'

TIMELINE_EVENTS_CAP = 21
TRANSITION_LABELS = ['experience→experience', 'experience→education',
                     'education→experience', 'education→education']

SAMPLE_CAP_PER_FILE = 20
EXAMPLES_SHOWN = 5
DATE_ISSUE_SAMPLE_FIELDS = ('sample_date_start_after_end', 'sample_date_future', 'sample_date_too_old',
                            'sample_edu_date_start_after_end', 'sample_edu_date_future', 'sample_edu_date_too_old')


def get_linkedin_url(row):
    urls = row.get('linkedin_url') or []
    if not urls:
        return None
    path = urls[0]
    return f'https://www.linkedin.com{path}' if path.startswith('/') else path


def make_example(person_id, url, detail):
    return {'person_id': person_id, 'url': url, 'detail': detail}


def reservoir_add(stats, key, entry, sample_seen):
    sample_seen[key] += 1
    reservoir = stats[key]
    if len(reservoir) < SAMPLE_CAP_PER_FILE:
        reservoir.append(entry)
    else:
        j = random.randint(0, sample_seen[key] - 1)
        if j < SAMPLE_CAP_PER_FILE:
            reservoir[j] = entry


def parse_date(value):
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value)).date()
    except ValueError:
        return None


def bucketize(value, bins, labels):
    for i in range(len(bins) - 1):
        if bins[i] <= value < bins[i + 1]:
            return labels[i]
    return labels[-1]


def empty_stats():
    return {
        'n_files': 0,
        'empty_files': 0,
        'n_persons': 0,
        'n_persons_no_experience': 0,
        'n_total_experiences': 0,
        'null_counts': Counter(),
        'date_start_after_end': 0,
        'date_future': 0,
        'date_too_old': 0,
        'n_duplicated_person_ids': 0,
        'n_experiences_per_person': Counter(),
        'experience_duration_hist': Counter(),
        'gap_duration_hist': Counter(),
        'industries': Counter(),
        'countries': Counter(),
        'continents': Counter(),
        'company_sizes': Counter(),
        'followers_hist': Counter(),
        'connections_hist': Counter(),
        'n_persons_no_education': 0,
        'n_total_educations': 0,
        'edu_date_start_after_end': 0,
        'edu_date_future': 0,
        'edu_date_too_old': 0,
        'edu_null_counts': Counter(),
        'n_educations_per_person': Counter(),
        'education_duration_hist': Counter(),
        'edu_gap_duration_hist': Counter(),
        'edu_industries': Counter(),
        'edu_countries': Counter(),
        'edu_company_sizes': Counter(),
        'n_edu_exp_overlap_pairs': 0,
        'n_persons_with_overlap': 0,
        'n_timeline_events_per_person': Counter(),
        'timeline_gap_hist': Counter(),
        'timeline_total_duration_hist': Counter(),
        'timeline_transitions': Counter(),
        'sample_date_start_after_end': [],
        'sample_date_future': [],
        'sample_date_too_old': [],
        'sample_edu_date_start_after_end': [],
        'sample_edu_date_future': [],
        'sample_edu_date_too_old': [],
        'min_person_id_seen': None,
        'max_person_id_seen': None,
    }


_SCALAR_FIELDS = ('n_files', 'empty_files', 'n_persons', 'n_persons_no_experience',
                  'n_total_experiences', 'date_start_after_end', 'date_future', 'date_too_old',
                  'n_duplicated_person_ids', 'n_persons_no_education', 'n_total_educations',
                  'edu_date_start_after_end', 'edu_date_future', 'edu_date_too_old',
                  'n_edu_exp_overlap_pairs', 'n_persons_with_overlap')
_MINMAX_FIELDS = (('min_person_id_seen', min), ('max_person_id_seen', max))
_COUNTER_FIELDS = ('null_counts', 'n_experiences_per_person',
                   'experience_duration_hist', 'gap_duration_hist', 'industries',
                   'countries', 'continents', 'company_sizes', 'followers_hist', 'connections_hist',
                   'edu_null_counts', 'n_educations_per_person', 'education_duration_hist',
                   'edu_gap_duration_hist', 'edu_industries', 'edu_countries', 'edu_company_sizes',
                   'n_timeline_events_per_person', 'timeline_gap_hist',
                   'timeline_total_duration_hist', 'timeline_transitions')


def merge_stats(a, b):
    for k in _SCALAR_FIELDS:
        a[k] += b[k]
    for k in _COUNTER_FIELDS:
        a[k].update(b[k])
    for k in DATE_ISSUE_SAMPLE_FIELDS:
        a[k] = (a[k] + b[k])[:SAMPLE_CAP_PER_FILE * 10]
    for k, fn in _MINMAX_FIELDS:
        vals = [v for v in (a[k], b[k]) if v is not None]
        a[k] = fn(vals) if vals else None
    return a


def partial_path(file_key):
    name = hashlib.md5(file_key.encode()).hexdigest()
    return os.path.join(PARTIALS_DIR, f'{name}.json')


def write_partial(file_key, stats):
    data = {k: stats[k] for k in _SCALAR_FIELDS}
    for k in _COUNTER_FIELDS:
        data[k] = dict(stats[k])
    for k in DATE_ISSUE_SAMPLE_FIELDS:
        data[k] = stats[k]
    for k, _ in _MINMAX_FIELDS:
        data[k] = stats[k]
    with open(partial_path(file_key), 'w', encoding='utf-8') as f:
        json.dump(data, f)


def load_partial(path):
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    stats = empty_stats()
    for k in _SCALAR_FIELDS:
        stats[k] = data[k]
    for k in _COUNTER_FIELDS:
        stats[k] = Counter(data[k])
    stats['n_experiences_per_person'] = Counter(
        {int(k): v for k, v in data['n_experiences_per_person'].items()})
    stats['n_educations_per_person'] = Counter(
        {int(k): v for k, v in data['n_educations_per_person'].items()})
    stats['n_timeline_events_per_person'] = Counter(
        {int(k): v for k, v in data['n_timeline_events_per_person'].items()})
    for k in DATE_ISSUE_SAMPLE_FIELDS:
        stats[k] = data[k]
    for k, _ in _MINMAX_FIELDS:
        stats[k] = data[k]
    return stats


def process_file(file_key):
    stats = empty_stats()
    stats['n_files'] = 1

    raw = paths.cloud_storage.download_gzipped(file_key)
    lines = [l for l in raw.decode('utf-8').split('\n') if l.strip()]
    if not lines:
        stats['empty_files'] = 1
        return stats

    seen_person_ids = set()
    sample_seen = Counter()
    for line in lines:
        row = json.loads(line)
        stats['n_persons'] += 1
        person_url = get_linkedin_url(row)
        person_id = row.get('person_id')
        if person_id in seen_person_ids:
            stats['n_duplicated_person_ids'] += 1
        else:
            seen_person_ids.add(person_id)
        if person_id is not None:
            if stats['min_person_id_seen'] is None or person_id < stats['min_person_id_seen']:
                stats['min_person_id_seen'] = person_id
            if stats['max_person_id_seen'] is None or person_id > stats['max_person_id_seen']:
                stats['max_person_id_seen'] = person_id
        stats['followers_hist'][bucketize(row.get('followers') or 0, FOLLOWERS_BINS, FOLLOWERS_LABELS)] += 1
        stats['connections_hist'][bucketize(row.get('connections') or 0, FOLLOWERS_BINS, FOLLOWERS_LABELS)] += 1

        experiences = row.get('work_experiences') or []
        if not experiences:
            stats['n_persons_no_experience'] += 1
        stats['n_total_experiences'] += len(experiences)
        stats['n_experiences_per_person'][min(len(experiences), 11)] += 1

        exp_events = []
        for exp in experiences:
            for field in NULLABLE_EXP_FIELDS:
                if not exp.get(field):
                    stats['null_counts'][field] += 1

            stats['industries'][exp.get('industry') or 'UNKNOWN'] += 1
            stats['countries'][exp.get('country_name') or 'UNKNOWN'] += 1
            stats['continents'][exp.get('continent_name') or 'UNKNOWN'] += 1
            stats['company_sizes'][exp.get('company_size') or 'UNKNOWN'] += 1

            start = parse_date(exp.get('start_date'))
            end = parse_date(exp.get('end_date'))

            for field_name, d in (('start_date', start), ('end_date', end)):
                if d is None:
                    continue
                if d > TODAY:
                    stats['date_future'] += 1
                    reservoir_add(stats, 'sample_date_future',
                                  make_example(person_id, person_url, f'{field_name}={d.isoformat()}'), sample_seen)
                elif d < OLD_DATE_CUTOFF:
                    stats['date_too_old'] += 1
                    reservoir_add(stats, 'sample_date_too_old',
                                  make_example(person_id, person_url, f'{field_name}={d.isoformat()}'), sample_seen)

            if start and end:
                if start > end:
                    stats['date_start_after_end'] += 1
                    reservoir_add(stats, 'sample_date_start_after_end',
                                  make_example(person_id, person_url,
                                               f'start_date={start.isoformat()}, end_date={end.isoformat()}'),
                                  sample_seen)
                else:
                    duration_days = (end - start).days
                    stats['experience_duration_hist'][bucketize(duration_days, DURATION_BINS_DAYS, DURATION_LABELS)] += 1

            if start:
                exp_events.append((start, end))

        exp_events.sort(key=lambda s: s[0])
        for prev, curr in zip(exp_events, exp_events[1:]):
            if prev[1] is None:
                continue
            gap_days = (curr[0] - prev[1]).days
            stats['gap_duration_hist'][bucketize(gap_days, GAP_BINS_DAYS, GAP_LABELS)] += 1

        educations = row.get('education') or []
        if not educations:
            stats['n_persons_no_education'] += 1
        stats['n_total_educations'] += len(educations)
        stats['n_educations_per_person'][min(len(educations), 11)] += 1

        edu_events = []
        for edu in educations:
            for field in EDU_NULLABLE_FIELDS:
                if not edu.get(field):
                    stats['edu_null_counts'][field] += 1

            stats['edu_industries'][edu.get('industry') or 'UNKNOWN'] += 1
            stats['edu_countries'][edu.get('country_name') or 'UNKNOWN'] += 1
            stats['edu_company_sizes'][edu.get('company_size') or 'UNKNOWN'] += 1

            start = parse_date(edu.get('start_date'))
            end = parse_date(edu.get('end_date'))

            for field_name, d in (('start_date', start), ('end_date', end)):
                if d is None:
                    continue
                if d > TODAY:
                    stats['edu_date_future'] += 1
                    reservoir_add(stats, 'sample_edu_date_future',
                                  make_example(person_id, person_url, f'{field_name}={d.isoformat()}'), sample_seen)
                elif d < OLD_DATE_CUTOFF:
                    stats['edu_date_too_old'] += 1
                    reservoir_add(stats, 'sample_edu_date_too_old',
                                  make_example(person_id, person_url, f'{field_name}={d.isoformat()}'), sample_seen)

            if start and end:
                if start > end:
                    stats['edu_date_start_after_end'] += 1
                    reservoir_add(stats, 'sample_edu_date_start_after_end',
                                  make_example(person_id, person_url,
                                               f'start_date={start.isoformat()}, end_date={end.isoformat()}'),
                                  sample_seen)
                else:
                    duration_days = (end - start).days
                    stats['education_duration_hist'][bucketize(duration_days, DURATION_BINS_DAYS, DURATION_LABELS)] += 1

            if start:
                edu_events.append((start, end))

        edu_events.sort(key=lambda s: s[0])
        for prev, curr in zip(edu_events, edu_events[1:]):
            if prev[1] is None:
                continue
            gap_days = (curr[0] - prev[1]).days
            stats['edu_gap_duration_hist'][bucketize(gap_days, GAP_BINS_DAYS, GAP_LABELS)] += 1

        timeline = sorted(
            [(s, e, 'experience') for s, e in exp_events] + [(s, e, 'education') for s, e in edu_events],
            key=lambda ev: ev[0])
        stats['n_timeline_events_per_person'][min(len(timeline), TIMELINE_EVENTS_CAP)] += 1

        if timeline:
            last_end = max((e for _, e, _ in timeline if e is not None), default=None)
            if last_end is not None:
                total_days = (last_end - timeline[0][0]).days
                if total_days >= 0:
                    stats['timeline_total_duration_hist'][
                        bucketize(total_days, DURATION_BINS_DAYS, DURATION_LABELS)] += 1

        for (s1, e1, t1), (s2, e2, t2) in zip(timeline, timeline[1:]):
            stats['timeline_transitions'][f'{t1}→{t2}'] += 1
            if e1 is not None:
                gap_days = (s2 - e1).days
                stats['timeline_gap_hist'][bucketize(gap_days, GAP_BINS_DAYS, GAP_LABELS)] += 1

        person_has_overlap = False
        for edu_start, edu_end in edu_events:
            edu_eff_end = edu_end or TODAY
            for exp_start, exp_end in exp_events:
                exp_eff_end = exp_end or TODAY
                if edu_start <= exp_eff_end and exp_start <= edu_eff_end:
                    stats['n_edu_exp_overlap_pairs'] += 1
                    person_has_overlap = True
        if person_has_overlap:
            stats['n_persons_with_overlap'] += 1

    return stats


def get_chunks(alist, n):
    for i in range(n):
        yield alist[i::n]


def list_experience_files():
    """Returns (part_file_keys, other_keys, has_success_marker)."""
    all_keys = paths.cloud_storage.list_files_in(paths.experiences_path)
    part_keys = [k for k in all_keys if PART_FILE_RE.search(k)]
    other_keys = [k for k in all_keys if not PART_FILE_RE.search(k)]
    has_success = any(os.path.basename(k) == SUCCESS_MARKER for k in other_keys)
    return part_keys, other_keys, has_success


def worker(reporter, tasks_queue):
    register_reporter(reporter)
    while True:
        args = tasks_queue.get()
        if args is None:
            tasks_queue.task_done()
            break
        chunk, name = args
        for file_key in atpbar(chunk, name=name):
            write_partial(file_key, process_file(file_key))
        tasks_queue.task_done()


def build_stats():
    start = time()

    max_person_id = Fetcher().get_max_id()
    logger.info(f'max_person_id in DB: {max_person_id}')

    found_keys, other_keys, has_success = list_experience_files()
    logger.info(f'Found {len(found_keys)} part files, {len(other_keys)} other objects, '
                f'_SUCCESS marker: {has_success}')
    if not found_keys:
        raise RuntimeError(f'No part-*.json.gz files found under {paths.experiences_path}')
    if not has_success:
        logger.warning('No _SUCCESS marker: the Spark job may not have finished writing')

    chunks = [c for c in get_chunks(found_keys, reporting_processes) if c]

    if os.path.isdir(PARTIALS_DIR):
        shutil.rmtree(PARTIALS_DIR)
    os.makedirs(PARTIALS_DIR)

    reporter = find_reporter()
    tasks_queue = multiprocessing.JoinableQueue()

    procs = [multiprocessing.Process(target=worker, args=(reporter, tasks_queue))
             for _ in range(reporting_processes)]
    for p in procs:
        p.start()

    for i, chunk in enumerate(chunks):
        tasks_queue.put((chunk, f'task {i}'))
    for _ in range(reporting_processes):
        tasks_queue.put(None)

    tasks_queue.join()
    flush()
    for p in procs:
        p.join()

    total_stats = empty_stats()
    for name in os.listdir(PARTIALS_DIR):
        merge_stats(total_stats, load_partial(os.path.join(PARTIALS_DIR, name)))
    shutil.rmtree(PARTIALS_DIR)

    total_stats['max_person_id'] = max_person_id
    total_stats['files_found'] = len(found_keys)
    total_stats['files_other'] = len(other_keys)
    total_stats['has_success_marker'] = has_success

    logger.info(f'Read {len(found_keys)} files in {time() - start:.01f}s')
    return total_stats


def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('ascii')


def bar_chart(labels, values, title, xlabel, ylabel='count'):
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor(CHART_BG)
    ax.set_facecolor(CHART_BG)
    ax.bar(labels, values, color=CHART_ACCENT)
    ax.set_title(title, color=CHART_FG)
    ax.set_xlabel(xlabel, color=CHART_FG)
    ax.set_ylabel(ylabel, color=CHART_FG)
    ax.tick_params(axis='x', rotation=45, colors=CHART_FG)
    ax.tick_params(axis='y', colors=CHART_FG)
    for spine in ax.spines.values():
        spine.set_color(CHART_FG)
    fig.tight_layout()
    return fig_to_base64(fig)


def chart_from_counter_ordered(counter, order, title, xlabel):
    values = [counter.get(label, 0) for label in order]
    return bar_chart(order, values, title, xlabel)


def chart_from_counter_top_n(counter, n, title, xlabel):
    items = counter.most_common(n)
    labels = [str(k) for k, _ in items]
    values = [v for _, v in items]
    return bar_chart(labels, values, title, xlabel)


def pct(part, total):
    return 0.0 if not total else 100.0 * part / total


def examples_html(entries):
    sample = random.sample(entries, min(EXAMPLES_SHOWN, len(entries)))
    if not sample:
        return '—'
    items = []
    for e in sample:
        link = (f'<a href="{e["url"]}" target="_blank" rel="noopener">{e["url"]}</a>'
                if e.get('url') else '(no linkedin_url)')
        items.append(f'<li>person_id={e["person_id"]}, {e["detail"]} — {link}</li>')
    return '<ul style="margin:0; padding-left:1.2rem;">' + ''.join(items) + '</ul>'


def render_html(stats):
    n_persons = stats['n_persons']
    n_experiences = stats['n_total_experiences']
    n_educations = stats['n_total_educations']

    exp_keys_sorted = sorted(stats['n_experiences_per_person'])
    exp_labels = [str(k) if k < 11 else '11+' for k in exp_keys_sorted]
    exp_values = [stats['n_experiences_per_person'][k] for k in exp_keys_sorted]

    edu_keys_sorted = sorted(stats['n_educations_per_person'])
    edu_labels = [str(k) if k < 11 else '11+' for k in edu_keys_sorted]
    edu_values = [stats['n_educations_per_person'][k] for k in edu_keys_sorted]

    timeline_keys_sorted = sorted(stats['n_timeline_events_per_person'])
    timeline_labels = [str(k) if k < TIMELINE_EVENTS_CAP else f'{TIMELINE_EVENTS_CAP}+' for k in timeline_keys_sorted]
    timeline_values = [stats['n_timeline_events_per_person'][k] for k in timeline_keys_sorted]

    charts = {
        'experiences_per_person': bar_chart(exp_labels, exp_values,
                                             'Experiences per person', '# experiences'),
        'experience_duration': chart_from_counter_ordered(stats['experience_duration_hist'], DURATION_LABELS,
                                                           'Experience duration', 'duration'),
        'gap_duration': chart_from_counter_ordered(stats['gap_duration_hist'], GAP_LABELS,
                                                    'Gaps between consecutive experiences', 'gap'),
        'industries': chart_from_counter_top_n(stats['industries'], 20, 'Top 20 industries', 'industry'),
        'countries': chart_from_counter_top_n(stats['countries'], 20, 'Top 20 countries', 'country'),
        'company_sizes': chart_from_counter_top_n(stats['company_sizes'], 20, 'Company size', 'size'),
        'followers': chart_from_counter_ordered(stats['followers_hist'], FOLLOWERS_LABELS,
                                                 'Followers (person)', 'range'),
        'connections': chart_from_counter_ordered(stats['connections_hist'], FOLLOWERS_LABELS,
                                                   'Connections (person)', 'range'),
        'educations_per_person': bar_chart(edu_labels, edu_values,
                                            'Educations per person', '# educations'),
        'education_duration': chart_from_counter_ordered(stats['education_duration_hist'], DURATION_LABELS,
                                                          'Education duration', 'duration'),
        'edu_gap_duration': chart_from_counter_ordered(stats['edu_gap_duration_hist'], GAP_LABELS,
                                                        'Gaps between consecutive educations', 'gap'),
        'edu_industries': chart_from_counter_top_n(stats['edu_industries'], 20, 'Top 20 industries (education)', 'industry'),
        'edu_countries': chart_from_counter_top_n(stats['edu_countries'], 20, 'Top 20 countries (education)', 'country'),
        'edu_company_sizes': chart_from_counter_top_n(stats['edu_company_sizes'], 20, 'Institution size', 'size'),
        'timeline_events_per_person': bar_chart(timeline_labels, timeline_values,
                                                 'Events per person (timeline)', '# events'),
        'timeline_gap': chart_from_counter_ordered(stats['timeline_gap_hist'], GAP_LABELS,
                                                    'Gaps between consecutive events (timeline)', 'gap'),
        'timeline_total_duration': chart_from_counter_ordered(stats['timeline_total_duration_hist'], DURATION_LABELS,
                                                               'Total career span', 'duration'),
        'timeline_transitions': chart_from_counter_ordered(stats['timeline_transitions'], TRANSITION_LABELS,
                                                            'Transitions between events', 'transition'),
    }

    null_rows = ''.join(
        f'<tr><td>{field}</td><td>{stats["null_counts"].get(field, 0):,}</td>'
        f'<td>{pct(stats["null_counts"].get(field, 0), n_experiences):.2f}%</td></tr>'
        for field in NULLABLE_EXP_FIELDS
    )

    edu_null_rows = ''.join(
        f'<tr><td>{field}</td><td>{stats["edu_null_counts"].get(field, 0):,}</td>'
        f'<td>{pct(stats["edu_null_counts"].get(field, 0), n_educations):.2f}%</td></tr>'
        for field in EDU_NULLABLE_FIELDS
    )

    chart_blocks = ''.join(
        f'<div class="chart"><h3>{title}</h3><img src="data:image/png;base64,{img}"/></div>'
        for title, img in [
            ('Experiences per person', charts['experiences_per_person']),
            ('Experience duration', charts['experience_duration']),
            ('Gaps between consecutive experiences', charts['gap_duration']),
            ('Top industries', charts['industries']),
            ('Top countries', charts['countries']),
            ('Company size', charts['company_sizes']),
            ('Followers', charts['followers']),
            ('Connections', charts['connections']),
        ]
    )

    edu_chart_blocks = ''.join(
        f'<div class="chart"><h3>{title}</h3><img src="data:image/png;base64,{img}"/></div>'
        for title, img in [
            ('Educations per person', charts['educations_per_person']),
            ('Education duration', charts['education_duration']),
            ('Gaps between consecutive educations', charts['edu_gap_duration']),
            ('Top industries (education)', charts['edu_industries']),
            ('Top countries (education)', charts['edu_countries']),
            ('Institution size', charts['edu_company_sizes']),
        ]
    )

    timeline_chart_blocks = ''.join(
        f'<div class="chart"><h3>{title}</h3><img src="data:image/png;base64,{img}"/></div>'
        for title, img in [
            ('Events per person (timeline)', charts['timeline_events_per_person']),
            ('Gaps between consecutive events', charts['timeline_gap']),
            ('Total career span', charts['timeline_total_duration']),
            ('Transitions between events', charts['timeline_transitions']),
        ]
    )

    return f'''<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Experiences report</title>
<style>
body {{ font-family: -apple-system, Arial, sans-serif; margin: 2rem; background: #121212; color: #e0e0e0; }}
h1, h2, h3 {{ color: #f0f0f0; }}
h1 {{ margin-bottom: 0; }}
.subtitle {{ color: #999; margin-top: 0.25rem; }}
table {{ border-collapse: collapse; margin: 1rem 0; }}
td, th {{ border: 1px solid #3a3a3a; padding: 4px 10px; text-align: left; }}
.summary td:first-child {{ font-weight: 600; }}
.charts {{ display: flex; flex-wrap: wrap; gap: 1.5rem; }}
.chart {{ flex: 1 1 45%; min-width: 420px; }}
.chart img {{ max-width: 100%; }}
.warn {{ color: #ff6b6b; font-weight: 600; }}
a {{ color: #5b9bd5; }}
</style>
</head>
<body>
<h1>Experiences report</h1>
<p class="subtitle">Generated from the files in {paths.experiences_path} (work experiences + education)</p>

<h2>Coverage</h2>
<table class="summary">
<tr><td>max_person_id (DB)</td><td>{stats['max_person_id']:,}</td></tr>
<tr><td>person_id range in files</td><td class="{'warn' if stats['max_person_id_seen'] != stats['max_person_id'] else ''}">{stats['min_person_id_seen'] or 0:,} – {stats['max_person_id_seen'] or 0:,}</td></tr>
<tr><td>Spark _SUCCESS marker</td><td class="{'' if stats['has_success_marker'] else 'warn'}">{'yes' if stats['has_success_marker'] else 'NO'}</td></tr>
<tr><td>Part files found</td><td>{stats['files_found']:,}</td></tr>
<tr><td>Other objects (markers, etc.)</td><td>{stats['files_other']:,}</td></tr>
<tr><td>Empty files (0 rows)</td><td class="{'warn' if stats['empty_files'] else ''}">{stats['empty_files']:,}</td></tr>
</table>

<h2>Volume</h2>
<table class="summary">
<tr><td>Persons read</td><td>{n_persons:,}</td></tr>
<tr><td>Persons with no experiences</td><td>{stats['n_persons_no_experience']:,} ({pct(stats['n_persons_no_experience'], n_persons):.2f}%)</td></tr>
<tr><td>Total experiences</td><td>{n_experiences:,}</td></tr>
<tr><td>Duplicated person_id (within same file)</td><td class="{'warn' if stats['n_duplicated_person_ids'] else ''}">{stats['n_duplicated_person_ids']:,}</td></tr>
</table>

<h2>Date consistency</h2>
<table class="summary">
<tr><th></th><th>Count</th><th>Examples</th></tr>
<tr><td>start_date &gt; end_date</td><td class="{'warn' if stats['date_start_after_end'] else ''}">{stats['date_start_after_end']:,}</td><td>{examples_html(stats['sample_date_start_after_end'])}</td></tr>
<tr><td>Future dates</td><td class="{'warn' if stats['date_future'] else ''}">{stats['date_future']:,}</td><td>{examples_html(stats['sample_date_future'])}</td></tr>
<tr><td>Dates before 1950</td><td>{stats['date_too_old']:,}</td><td>{examples_html(stats['sample_date_too_old'])}</td></tr>
</table>

<h2>Nulls per field (over experiences)</h2>
<table>
<tr><th>Field</th><th>Nulls</th><th>%</th></tr>
{null_rows}
</table>

<h2>Distributions</h2>
<div class="charts">
{chart_blocks}
</div>

<h2>Education · Volume</h2>
<table class="summary">
<tr><td>Persons with no education</td><td>{stats['n_persons_no_education']:,} ({pct(stats['n_persons_no_education'], n_persons):.2f}%)</td></tr>
<tr><td>Total educations</td><td>{n_educations:,}</td></tr>
</table>

<h2>Education · Date consistency</h2>
<table class="summary">
<tr><th></th><th>Count</th><th>Examples</th></tr>
<tr><td>start_date &gt; end_date</td><td class="{'warn' if stats['edu_date_start_after_end'] else ''}">{stats['edu_date_start_after_end']:,}</td><td>{examples_html(stats['sample_edu_date_start_after_end'])}</td></tr>
<tr><td>Future dates</td><td class="{'warn' if stats['edu_date_future'] else ''}">{stats['edu_date_future']:,}</td><td>{examples_html(stats['sample_edu_date_future'])}</td></tr>
<tr><td>Dates before 1950</td><td>{stats['edu_date_too_old']:,}</td><td>{examples_html(stats['sample_edu_date_too_old'])}</td></tr>
</table>

<h2>Education · Nulls per field</h2>
<table>
<tr><th>Field</th><th>Nulls</th><th>%</th></tr>
{edu_null_rows}
</table>

<h2>Education · Distributions</h2>
<div class="charts">
{edu_chart_blocks}
</div>

<h2>Timeline (experience + education combined, sorted by start_date)</h2>
<table class="summary">
<tr><td>Overlapping experience-education pairs</td><td>{stats['n_edu_exp_overlap_pairs']:,}</td></tr>
<tr><td>Persons with at least one overlap</td><td>{stats['n_persons_with_overlap']:,} ({pct(stats['n_persons_with_overlap'], n_persons):.2f}%)</td></tr>
</table>
<div class="charts">
{timeline_chart_blocks}
</div>

</body>
</html>
'''


def main():
    multiprocessing.set_start_method('fork')
    stats = build_stats()
    html = render_html(stats)
    with open(OUTPUT_HTML, 'w', encoding='utf-8') as f:
        f.write(html)
    logger.info(f'Report generated at {os.path.abspath(OUTPUT_HTML)}')

    out_path = paths.get_data_report_out_path()
    paths.cloud_storage.upload_serialized(out_path, html.encode('utf-8'))
    logger.info(f'Report uploaded to {out_path}')


if __name__ == '__main__':
    main()
