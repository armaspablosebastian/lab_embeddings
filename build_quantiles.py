import os
import re
import sys
import json
import gzip
import random
import pickle
import queue
import multiprocessing
from collections import Counter
from time import time

import pandas as pd
from dotenv import load_dotenv
from loguru import logger
from atpbar import register_reporter, find_reporter, flush, atpbar

import paths

logger.remove()
logger.add(sys.stderr, level="INFO")

load_dotenv()

fetching_processes = int(os.getenv('fetching_processes', os.getenv('reporting_processes', 4)))

# Databricks/Spark writes hash-partitioned part files (same pattern as build_metadata.py):
#   part-00000-tid-<...>-c000.json.gz  (+ _SUCCESS / _committed_* / _started_* markers)
PART_FILE_RE = re.compile(r'/part-\d+[^/]*\.json\.gz$')
LOCAL_QUANTILES_DIR = os.path.join('data', 'quantiles')

RESERVOIR_SIZE = 100_000

QUANTILES = [0, 0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
             0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99, 1]

NUMERIC_FIELDS = [
    'followers', 'connections',
    'company_followers', 'company_employees', 'company_founded',
]

# company_founded values below this look like data errors (e.g. year 1000, 1551),
# not real founding years. Same spirit as OLD_DATE_CUTOFF in 02_report_experiences.py.
MIN_PLAUSIBLE_FOUNDED_YEAR = 1700

HQ_LOCATION_FIELD = 'hq_location'
HQ_LOCATION_SIGNIFICANCE_QUANTILE = 0.99

ADMIN_AREA_1_NAME_FIELD = 'admin_area_1_name'
ADMIN_AREA_1_NAME_SIGNIFICANCE_QUANTILE = 0.99


def list_experience_files():
    part_keys = [f for f in paths.cloud_storage.list_files_in(paths.experiences_path) if PART_FILE_RE.search(f)]
    if not part_keys:
        raise RuntimeError(f'No part-*.json.gz files found under {paths.experiences_path}')
    return part_keys


def get_chunks(alist, n):
    for i in range(n):
        yield alist[i::n]


def abort_workers(procs, reason):
    for p in procs:
        if p.is_alive():
            p.terminate()
    for p in procs:
        p.join()
    raise RuntimeError(reason)


def collect_results(procs, results_queue, n_results):
    """Get `n_results` items from `results_queue`, failing loudly if any worker dies.

    A crashed worker never puts its result (nor calls task_done()), so a plain
    results_queue.get() / tasks_queue.join() would hang forever. Instead we poll
    the queue with a timeout and check the workers' exit codes in between; on the
    first non-zero exit code all workers are terminated and RuntimeError is raised.
    Results are drained before joining: a process that put a large item on a Queue
    does not exit until that item has been read.
    """
    results = []
    while len(results) < n_results:
        try:
            results.append(results_queue.get(timeout=1))
            continue
        except queue.Empty:
            pass
        failed = [p for p in procs if p.exitcode not in (None, 0)]
        if failed:
            abort_workers(procs, f'Worker(s) {[(p.name, p.pid, p.exitcode) for p in failed]} '
                                 f'exited with non-zero code; terminated the rest. See traceback above.')
        if all(p.exitcode == 0 for p in procs):
            # Every worker exited cleanly: whatever they sent is already readable.
            try:
                while len(results) < n_results:
                    results.append(results_queue.get(timeout=5))
            except queue.Empty:
                abort_workers(procs, f'All workers exited but only {len(results)} of '
                                     f'{n_results} results arrived.')

    for p in procs:
        p.join()
    failed = [p for p in procs if p.exitcode != 0]
    if failed:
        raise RuntimeError(f'Worker(s) {[(p.name, p.pid, p.exitcode) for p in failed]} '
                           f'exited with non-zero code after sending results.')
    return results


def reservoir_add(reservoirs, sample_seen, mins, maxs, field, value):
    if value is None:
        return

    if mins[field] is None or value < mins[field]:
        mins[field] = value
    if maxs[field] is None or value > maxs[field]:
        maxs[field] = value

    sample_seen[field] += 1
    reservoir = reservoirs[field]
    if len(reservoir) < RESERVOIR_SIZE:
        reservoir.append(value)
    else:
        j = random.randint(0, sample_seen[field] - 1)
        if j < RESERVOIR_SIZE:
            reservoir[j] = value


def process_file(file_key, reservoirs, sample_seen, mins, maxs):
    raw = paths.cloud_storage.download_gzipped(file_key)
    lines = [l for l in raw.decode('utf-8').split('\n') if l.strip()]

    for line in lines:
        row = json.loads(line)
        reservoir_add(reservoirs, sample_seen, mins, maxs, 'followers', row.get('followers'))
        reservoir_add(reservoirs, sample_seen, mins, maxs, 'connections', row.get('connections'))

        for entry in (row.get('work_experiences') or []) + (row.get('education') or []):
            reservoir_add(reservoirs, sample_seen, mins, maxs, 'company_followers', entry.get('company_followers'))
            reservoir_add(reservoirs, sample_seen, mins, maxs, 'company_employees', entry.get('company_employees'))
            company_founded = entry.get('company_founded')
            if company_founded is not None and company_founded < MIN_PLAUSIBLE_FOUNDED_YEAR:
                company_founded = None
            reservoir_add(reservoirs, sample_seen, mins, maxs, 'company_founded', company_founded)


def worker(reporter, tasks_queue, results_queue):
    register_reporter(reporter)
    while True:
        args = tasks_queue.get()
        if args is None:
            tasks_queue.task_done()
            break
        chunk, name = args
        reservoirs = {field: [] for field in NUMERIC_FIELDS}
        sample_seen = Counter()
        mins = {field: None for field in NUMERIC_FIELDS}
        maxs = {field: None for field in NUMERIC_FIELDS}
        for file_key in atpbar(chunk, name=name):
            process_file(file_key, reservoirs, sample_seen, mins, maxs)
        results_queue.put((reservoirs, mins, maxs))
        tasks_queue.task_done()


def build_quantiles():
    start = time()

    found_keys = list_experience_files()
    logger.info(f'Found {len(found_keys)} experience files in {paths.experiences_path}')

    chunks = [c for c in get_chunks(found_keys, fetching_processes) if c]

    reporter = find_reporter()
    tasks_queue = multiprocessing.JoinableQueue()
    results_queue = multiprocessing.Queue()

    procs = [multiprocessing.Process(target=worker, args=(reporter, tasks_queue, results_queue))
             for _ in range(fetching_processes)]
    for p in procs:
        p.start()

    for i, chunk in enumerate(chunks):
        tasks_queue.put((chunk, f'task {i}'))
    for _ in range(fetching_processes):
        tasks_queue.put(None)

    combined = {field: [] for field in NUMERIC_FIELDS}
    global_mins = {field: None for field in NUMERIC_FIELDS}
    global_maxs = {field: None for field in NUMERIC_FIELDS}
    for partial, mins, maxs in collect_results(procs, results_queue, len(chunks)):
        for field in NUMERIC_FIELDS:
            combined[field].extend(partial[field])
            if mins[field] is not None and (global_mins[field] is None or mins[field] < global_mins[field]):
                global_mins[field] = mins[field]
            if maxs[field] is not None and (global_maxs[field] is None or maxs[field] > global_maxs[field]):
                global_maxs[field] = maxs[field]

    flush()

    logger.info('Computing approximate quantiles from the combined reservoir sample...')
    df = pd.DataFrame({field: pd.Series(values) for field, values in combined.items()})
    stats = df.quantile(QUANTILES)

    logger.info('Overriding p0/p100 rows with exact (streaming) min/max...')
    for field in NUMERIC_FIELDS:
        col = stats.columns.get_loc(field)
        if global_mins[field] is not None:
            stats.iloc[0, col] = global_mins[field]
        if global_maxs[field] is not None:
            stats.iloc[-1, col] = global_maxs[field]

    os.makedirs(LOCAL_QUANTILES_DIR, exist_ok=True)
    local_path = os.path.join(LOCAL_QUANTILES_DIR, 'stats.pickle')
    with open(local_path, 'wb') as f:
        pickle.dump(stats, f)
    logger.info(f'Quantiles saved locally at {os.path.abspath(local_path)}')

    out_path = paths.get_stats_out_path()
    paths.cloud_storage.upload_serialized(out_path, pickle.dumps(stats))
    logger.info(f'Quantiles uploaded to {out_path}')

    logger.info(f'Processed {len(found_keys)} files in {time() - start:.01f}s')
    return stats


def process_file_significant_field(file_key, field, counts):
    raw = paths.cloud_storage.download_gzipped(file_key)
    lines = [l for l in raw.decode('utf-8').split('\n') if l.strip()]

    for line in lines:
        row = json.loads(line)
        for entry in (row.get('work_experiences') or []) + (row.get('education') or []):
            value = entry.get(field)
            if not value:
                continue
            value = value.strip()
            if value:
                counts[value] += 1


def worker_significant_field(reporter, tasks_queue, results_queue, field):
    register_reporter(reporter)
    while True:
        args = tasks_queue.get()
        if args is None:
            tasks_queue.task_done()
            break
        chunk, name = args
        counts = Counter()
        for file_key in atpbar(chunk, name=name):
            process_file_significant_field(file_key, field, counts)
        results_queue.put(counts)
        tasks_queue.task_done()


def build_significant_field_values(field, out_path, quantile):
    """Counts `field` occurrences across all experiences/education, and keeps
    only the values above the `quantile` frequency threshold (same approach as
    stats_legacy.py's get_cities/get_geoarea: filter to the significant tail,
    not a cleaned/collocation-based field).
    """
    start = time()

    found_keys = list_experience_files()
    logger.info(f'Found {len(found_keys)} experience files in {paths.experiences_path}')

    chunks = [c for c in get_chunks(found_keys, fetching_processes) if c]

    reporter = find_reporter()
    tasks_queue = multiprocessing.JoinableQueue()
    results_queue = multiprocessing.Queue()

    procs = [multiprocessing.Process(target=worker_significant_field,
                                      args=(reporter, tasks_queue, results_queue, field))
             for _ in range(fetching_processes)]
    for p in procs:
        p.start()

    for i, chunk in enumerate(chunks):
        tasks_queue.put((chunk, f'task {i}'))
    for _ in range(fetching_processes):
        tasks_queue.put(None)

    combined = Counter()
    for partial in collect_results(procs, results_queue, len(chunks)):
        combined.update(partial)

    flush()

    logger.info(f'Found {len(combined)} distinct {field} values, '
                f'computing significance threshold (q={quantile})...')
    df = pd.DataFrame({field: list(combined.keys()), 'n': list(combined.values())})
    threshold = df['n'].quantile(quantile)
    significant = df[df['n'] > threshold].sort_values(field)
    logger.info(f'{len(significant)} of {len(df)} {field} values are above the '
                f'threshold ({threshold:.1f})')

    os.makedirs(LOCAL_QUANTILES_DIR, exist_ok=True)
    output_local = os.path.join(LOCAL_QUANTILES_DIR, os.path.basename(out_path))
    with gzip.open(output_local, 'wt', encoding='utf-8') as f:
        for _, row in significant.iterrows():
            f.write(json.dumps({field: row[field], 'n': int(row['n'])}))
            f.write('\n')
    logger.info(f'{field} saved locally at {os.path.abspath(output_local)}')

    paths.cloud_storage.upload_file(out_path, output_local)
    logger.info(f'{field} uploaded to {out_path}')

    logger.info(f'Processed {len(found_keys)} files in {time() - start:.01f}s')
    return significant


def build_significant_hq_locations(quantile=HQ_LOCATION_SIGNIFICANCE_QUANTILE):
    return build_significant_field_values(HQ_LOCATION_FIELD, paths.get_hq_locations_out_path(), quantile)


def build_significant_admin_area_1_names(quantile=ADMIN_AREA_1_NAME_SIGNIFICANCE_QUANTILE):
    return build_significant_field_values(ADMIN_AREA_1_NAME_FIELD, paths.get_admin_area_1_names_out_path(), quantile)


def main():
    multiprocessing.set_start_method('fork')
    stats = build_quantiles()
    print(stats)
    #build_significant_hq_locations()
    #build_significant_admin_area_1_names()


if __name__ == '__main__':
    main()
