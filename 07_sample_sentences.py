"""Sample sentences from the v{version} experiences.

Input : v{version}/experiences/part-*.json.gz   (one person per line, written by Spark)
Output: v{version}/{sentences_dir}/<same part name>  (one sentence per line, a JSON list of tokens;
        sentences_dir comes from the .env, default 'sentences')

Resumable: files whose output already exists are skipped, so rerunning after an
interruption picks up where it left off. If the sampler changes (features, weights,
collocations), write to a new `sentences_dir` (or delete the old one) so runs don't mix.

If any worker fails, every worker is terminated and the script exits with an error.
"""
import sys
import os
import json
import gc
import multiprocessing
from time import time
from random import choice

from loguru import logger
from dotenv import load_dotenv
from atpbar import register_reporter, find_reporter, flush, atpbar

import paths
from sampler import Sampler, load_feature_weights, ENTRY_TYPE_KEY, WORK, EDUCATION
from build_quantiles import list_experience_files, get_chunks
from build_metadata import wait_for_workers

logger.remove()
logger.add(sys.stderr, level="INFO")

load_dotenv()
min_len_sampling = int(os.getenv('min_len_sampling'))
max_len_sampling = int(os.getenv('max_len_sampling'))
include_studies = int(os.getenv('include_studies')) > 0
sampling_processses = int(os.getenv('sampling_processses'))


def get_sentences_out_path(file_key):
    # Same name as the input part file, so input and output pair up one to one.
    return f'{paths.sentences_path}/{os.path.basename(file_key)}'


def get_not_processed_files():
    """Experience files with no sentences file yet, from a single bulk listing
    instead of a cloud_path_exists() call per file."""
    all_files = list_experience_files()
    # Trailing '/': list_files_in() matches by prefix, and 'v0.2/sentences' alone
    # would also list everything under 'v0.2/sentences_small/'.
    done = {os.path.basename(f) for f in paths.cloud_storage.list_files_in(paths.sentences_path + '/')}
    pending = [f for f in all_files if os.path.basename(f) not in done]
    logger.info(f'{len(all_files)} experience files, {len(all_files) - len(pending)} already sampled, '
                f'{len(pending)} to process')
    return pending


def parse_sessions(bytes_data):
    """One session per person: their experiences, plus studies if enabled,
    keeping only sessions with min_len_sampling <= length <= max_len_sampling."""
    parsed_data = []
    # split('\n'), not splitlines(): values may contain U+2028 & co., which
    # splitlines() treats as line breaks, cutting a JSON line in half.
    for line in bytes_data.decode().split('\n'):
        if not line.strip():
            continue
        doc = json.loads(line)
        # Tagged so the sampler can use different weights for jobs and studies.
        experiences = [dict(e, **{ENTRY_TYPE_KEY: WORK}) for e in doc.get('work_experiences') or []]
        studies = ([dict(e, **{ENTRY_TYPE_KEY: EDUCATION}) for e in doc.get('education') or []]
                   if include_studies else [])
        session = experiences + studies
        if min_len_sampling <= len(session) <= max_len_sampling:
            parsed_data.append({'person_id': doc.get('person_id'), 'session': session})
    return parsed_data


def sample_file(file_key, s):
    t0 = time()
    sentences = s.sample(parse_sessions(paths.cloud_storage.download_gzipped(file_key)))
    out_path = get_sentences_out_path(file_key)
    # Uploaded even when empty: the file marks this input as processed.
    paths.cloud_storage.upload_gzipped(out_path, b'\n'.join(json.dumps(x).encode() for x in sentences))
    logger.debug(f'{out_path}: {len(sentences)} sentences in {time() - t0:.1f}s')
    gc.collect()


def worker(reporter, chunk, name, s):
    register_reporter(reporter)
    for file_key in atpbar(chunk, name=name):
        sample_file(file_key, s)


WEIGHTS_FILE_NAME = '_sampler_weights.json'


def build_sampler():
    return Sampler(feature_weights=load_feature_weights())


def read_recorded_weights(sentences_path):
    """The weights a sentences directory was sampled with, or None if it has no record."""
    path = f'{sentences_path}/{WEIGHTS_FILE_NAME}'
    if not paths.cloud_storage.cloud_path_exists(path):
        return None
    pcloud_path = paths.cloud_storage.parse_s3_path(path)
    return json.loads(paths.cloud_storage.s3_client.get_object(
        Bucket=pcloud_path.bucket, Key=pcloud_path.key)['Body'].read())


def record_weights(weights):
    """Save the weights next to the sentences, or check they match the ones already there.

    The copy in S3 says how each sentences directory was generated (08 shows it), and the
    check stops a resumed run from mixing sentences sampled with different weights.
    """
    out_path = f'{paths.sentences_path}/{WEIGHTS_FILE_NAME}'
    existing = read_recorded_weights(paths.sentences_path)
    if existing is not None:
        if existing['feature_weights'] != weights:
            raise RuntimeError(f'{out_path} has different weights than {os.getenv("sampler_weights_file")}. '
                               f'Use another sentences_dir, or the weights file this directory was sampled with.')
        logger.info(f'Weights match {out_path}')
        return
    doc = {'sampler_weights_file': os.getenv('sampler_weights_file'), 'feature_weights': weights}
    paths.cloud_storage.upload_serialized(out_path, json.dumps(doc, indent=2).encode('utf-8'))
    logger.info(f'Weights saved to {out_path}')


def sample_with_procs():
    start = time()
    file_list = get_not_processed_files()
    if not file_list:
        logger.info('Nothing to do.')
        return

    logger.info(f'Sampling with {sampling_processses} processes')
    logger.info(f'  experiences : {paths.experiences_path}')
    logger.info(f'  collocations: {paths.collocations_path}')
    logger.info(f'  output      : {paths.sentences_path}')
    logger.info(f'  weights     : {os.getenv("sampler_weights_file")}')
    logger.info(f'  include_studies={include_studies}, session length {min_len_sampling}..{max_len_sampling}')

    # Built before forking so the workers inherit the loaded collocations.
    s = build_sampler()
    record_weights(s.feature_weights)

    reporter = find_reporter()
    chunks = [c for c in get_chunks(file_list, sampling_processses) if c]
    procs = [multiprocessing.Process(target=worker, args=(reporter, chunk, f'task {i}', s), name=f'task {i}')
             for i, chunk in enumerate(chunks)]
    for p in procs:
        p.start()
    try:
        wait_for_workers(procs)
    finally:
        flush()
    logger.info(f'Done in {time() - start:.0f} seconds')


def test(n_print=10):
    """Sample one random file and print a few sentences. Uploads nothing."""
    s = build_sampler()
    file_key = choice(list_experience_files())
    logger.info(f'file      : {file_key}')
    logger.info(f'would go to: {get_sentences_out_path(file_key)}')
    parsed_data = parse_sessions(paths.cloud_storage.download_gzipped(file_key))
    sentences = s.sample(parsed_data)
    logger.info(f'{len(parsed_data)} sessions -> {len(sentences)} sentences')
    for sent in sentences[:n_print]:
        print(sent)


def main():
    multiprocessing.set_start_method('fork')
    sample_with_procs()


if __name__ == '__main__':
    #test()
    main()
