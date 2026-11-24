import os
import re
import sys
import json
import gzip
import shutil
import hashlib
import heapq
import unicodedata
import multiprocessing
from multiprocessing.connection import wait
from collections import Counter
from time import time

from dotenv import load_dotenv
from loguru import logger
from atpbar import register_reporter, find_reporter, flush, atpbar

import paths

logger.remove()
logger.add(sys.stderr, level="INFO")

load_dotenv()

fetching_processes = int(os.getenv('fetching_processes', os.getenv('reporting_processes', 4)))

# Databricks/Spark writes hash-partitioned part files (same pattern as 02_report_experiences.py):
#   part-00000-tid-<...>-c000.json.gz  (+ _SUCCESS / _committed_* / _started_* markers)
PART_FILE_RE = re.compile(r'/part-\d+[^/]*\.json\.gz$')
SUCCESS_MARKER = '_SUCCESS'
MERGE_FANIN = 500
HEARTBEAT_EVERY = 1_000_000
LOCAL_METADATA_DIR = os.path.join('data', 'metadata')

FIELD_CONFIGS = {
    'job_titles': {'array_attr': 'work_experiences', 'item_key': 'job_title_name', 'is_list': False, 'strip_deleted': True},
    'field_of_study': {'array_attr': 'education', 'item_key': 'field_of_study', 'is_list': False, 'strip_deleted': False},
    'degree': {'array_attr': 'education', 'item_key': 'degree', 'is_list': False, 'strip_deleted': False},
    'company_specialties': {'array_attr': 'work_experiences', 'item_key': 'company_specialties', 'is_list': True, 'strip_deleted': False},
}


DELETED_SUFFIX_RE = re.compile(r'_deleted_\d+$')
LEADING_AMP_RE = re.compile(r'^(?:&\s*)+')  # fragments cut at the source, e.g. '& Social Sciences'
ALLOWED_EXTRA_CHARS = set(" .,-'&/_")


def strip_deleted_suffix(value):
    return DELETED_SUFFIX_RE.sub('', value)


def is_allowed_char(ch):
    if ch in ALLOWED_EXTRA_CHARS:
        return True
    return unicodedata.category(ch)[0] in ('L', 'N')  # letters/numbers, any script


def has_letter(value):
    return any(unicodedata.category(ch)[0] == 'L' for ch in value)


def clean_text(value, strip_deleted=False):
    if not value:
        return None
    if strip_deleted:
        value = strip_deleted_suffix(value)
    if not value:
        return None
    filtered = ''.join(ch for ch in value if is_allowed_char(ch))
    cleaned = ' '.join(filtered.split())
    cleaned = LEADING_AMP_RE.sub('', cleaned)
    if not has_letter(cleaned):  # drops '2', '...', '-', '24/7', and '' (e.g. a bare '&')
        return None
    return cleaned


def clean_list(values, strip_deleted=False):
    assert isinstance(values, list), f'clean_list expects a list, got {type(values).__name__}: {values!r:.200}'
    cleaned = {clean_text(v, strip_deleted=strip_deleted) for v in values}
    cleaned.discard(None)
    return list(cleaned)


def list_experience_files():
    all_keys = paths.cloud_storage.list_files_in(paths.experiences_path)
    part_keys = [k for k in all_keys if PART_FILE_RE.search(k)]
    if not part_keys:
        raise RuntimeError(f'No part-*.json.gz files found under {paths.experiences_path}')
    if not any(os.path.basename(k) == SUCCESS_MARKER for k in all_keys):
        logger.warning('No _SUCCESS marker: the Spark job may not have finished writing')
    return part_keys


def get_chunks(alist, n):
    for i in range(n):
        yield alist[i::n]


def partial_path(partials_dir, file_key):
    name = hashlib.md5(file_key.encode()).hexdigest()
    return os.path.join(partials_dir, f'{name}.jl')


def process_file(file_key, partials_dir, config):
    array_attr = config['array_attr']
    item_key = config['item_key']
    is_list = config['is_list']
    strip_deleted = config['strip_deleted']

    raw = paths.cloud_storage.download_gzipped(file_key)
    lines = [l for l in raw.decode('utf-8').split('\n') if l.strip()]

    counts = Counter()
    for line in lines:
        row = json.loads(line)
        for item in row.get(array_attr) or []:
            value = item.get(item_key)
            if not value:
                continue
            if is_list:
                for v in clean_list(value, strip_deleted=strip_deleted):
                    counts[v] += 1
            else:
                cleaned = clean_text(value, strip_deleted=strip_deleted)
                if cleaned:
                    counts[cleaned] += 1

    with open(partial_path(partials_dir, file_key), 'w', encoding='utf-8') as f:
        for key in sorted(counts):
            f.write(json.dumps({item_key: key, 'n': counts[key]}))
            f.write('\n')


def worker(reporter, tasks_queue, partials_dir, config):
    register_reporter(reporter)
    while True:
        args = tasks_queue.get()
        if args is None:
            tasks_queue.task_done()
            break
        chunk, name = args
        for file_key in atpbar(chunk, name=name):
            process_file(file_key, partials_dir, config)
        tasks_queue.task_done()


def wait_for_workers(procs):
    """Wait for all worker processes; if any exits with a non-zero code, kill the rest and raise.

    Waiting on the processes (not on tasks_queue.join()) is what makes a worker crash
    stop everything: a dead worker never calls task_done(), so join() would hang forever.
    """
    pending = list(procs)
    while pending:
        ready = wait([p.sentinel for p in pending])
        for p in [p for p in pending if p.sentinel in ready]:
            p.join()
            pending.remove(p)
            if p.exitcode != 0:
                for other in pending:
                    other.terminate()
                for other in pending:
                    other.join()
                raise RuntimeError(f'Worker {p.name} (pid {p.pid}) exited with code {p.exitcode}; '
                                   f'terminated the other {len(pending)} worker(s). See its traceback above.')


def iter_values(path, item_key):
    with open(path, encoding='utf-8') as f:
        for line in f:
            doc = json.loads(line)
            yield doc[item_key], doc['n']


def merge_batch_to_file(partial_paths, out_path, item_key, gzipped=False, label='merge'):
    iterators = [iter_values(p, item_key) for p in partial_paths]
    merged = heapq.merge(*iterators, key=lambda item: item[0])

    opener = (lambda p: gzip.open(p, 'wt', encoding='utf-8')) if gzipped else (lambda p: open(p, 'w', encoding='utf-8'))
    with opener(out_path) as out:
        current_key, current_count = None, 0
        lines_in = 0
        keys_out = 0
        for key, count in merged:
            lines_in += 1
            if key != current_key:
                if current_key is not None:
                    out.write(json.dumps({item_key: current_key, 'n': current_count}))
                    out.write('\n')
                    keys_out += 1
                current_key = key
                current_count = 0
            current_count += count
            if lines_in % HEARTBEAT_EVERY == 0:
                logger.info(f'[{label}] merged {lines_in:,} lines so far, {keys_out:,} distinct keys emitted...')
        if current_key is not None:
            out.write(json.dumps({item_key: current_key, 'n': current_count}))
            out.write('\n')
            keys_out += 1
    logger.info(f'[{label}] done: {lines_in:,} lines -> {keys_out:,} distinct keys in {out_path}')


def reduce_partials(partial_paths, local_output, item_key, partials_dir, field):
    round_paths = partial_paths
    round_num = 0
    # Merge in bounded batches so we never open more than MERGE_FANIN files at once,
    # regardless of how many source files there are.
    while len(round_paths) > MERGE_FANIN:
        round_num += 1
        round_dir = os.path.join(partials_dir, f'round_{round_num}')
        os.makedirs(round_dir, exist_ok=True)
        batches = [round_paths[i:i + MERGE_FANIN] for i in range(0, len(round_paths), MERGE_FANIN)]
        next_round = []
        for i, batch in enumerate(atpbar(batches, name=f'{field} merge round {round_num}')):
            out_path = os.path.join(round_dir, f'merged_{i}.jl')
            merge_batch_to_file(batch, out_path, item_key, gzipped=False,
                                 label=f'{field} round {round_num} batch {i + 1}/{len(batches)}')
            next_round.append(out_path)
        flush()
        round_paths = next_round

    logger.info(f'Final merge: reducing {len(round_paths)} files into {local_output}')
    merge_batch_to_file(round_paths, local_output, item_key, gzipped=True, label=f'{field} final merge')


def build_metadata_file(field):
    assert field in FIELD_CONFIGS, f'Unknown field {field!r}, expected one of {list(FIELD_CONFIGS)}'
    config = FIELD_CONFIGS[field]
    item_key = config['item_key']

    start = time()

    partials_dir = f'{field}_partials'
    os.makedirs(LOCAL_METADATA_DIR, exist_ok=True)
    output_local = os.path.join(LOCAL_METADATA_DIR, os.path.basename(paths.get_data_out_path(field)))

    found_keys = list_experience_files()
    logger.info(f'Found {len(found_keys)} experience files in {paths.experiences_path}')

    if os.path.isdir(partials_dir):
        shutil.rmtree(partials_dir)
    os.makedirs(partials_dir)

    chunks = [c for c in get_chunks(found_keys, fetching_processes) if c]

    reporter = find_reporter()
    tasks_queue = multiprocessing.JoinableQueue()

    procs = [multiprocessing.Process(target=worker, args=(reporter, tasks_queue, partials_dir, config))
             for _ in range(fetching_processes)]
    for p in procs:
        p.start()

    for i, chunk in enumerate(chunks):
        tasks_queue.put((chunk, f'{field} task {i}'))
    for _ in range(fetching_processes):
        tasks_queue.put(None)

    wait_for_workers(procs)
    flush()

    logger.info(f'Merging per-file {field} counts (streamed, sorted k-way merge)...')
    partial_paths = [os.path.join(partials_dir, name) for name in os.listdir(partials_dir)]
    reduce_partials(partial_paths, output_local, item_key, partials_dir, field)
    shutil.rmtree(partials_dir)

    logger.info(f'Processed {len(found_keys)} files in {time() - start:.01f}s')
    logger.info(f'{field} generated at {os.path.abspath(output_local)}')

    out_path = paths.get_data_out_path(field)
    paths.cloud_storage.upload_file(out_path, output_local)
    logger.info(f'{field} uploaded to {out_path}')


def main():
    """
    Runs build_metadata_file('job_titles').

    To build the other free-text metadata fields, call build_metadata_file()
    directly with a different field name (no CLI arg support on purpose), e.g.:

        from build_metadata_file import build_metadata_file
        build_metadata_file('field_of_study')
        build_metadata_file('degree')
        build_metadata_file('company_specialties')
    """
    multiprocessing.set_start_method('fork')
    build_metadata_file('job_titles')
    build_metadata_file('field_of_study')
    build_metadata_file('degree')
    build_metadata_file('company_specialties')


if __name__ == '__main__':
    main()
