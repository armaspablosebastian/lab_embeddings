import json
import os
import tempfile
import random
import multiprocessing
from loguru import logger
from time import time
from tqdm import tqdm
import gc
import gzip
import heapq
from dotenv import load_dotenv

import paths
from tokenizer import tokenize, Tokenizer
from build_metadata import build_metadata_file


load_dotenv()

fields = ['job_titles', 'field_of_study', 'company_specialties', 'degree']

FIELD_KEYS = {
    'job_titles': 'job_title_name',
    'field_of_study': 'field_of_study',
    'degree': 'degree',
    'company_specialties':'company_specialties',
}

COLLOCATIONS_IN_MEMORY = os.getenv('collocations_in_memory', 'true').strip().lower() in ('1', 'true', 'yes')


def ensure_metadata(field):
    """Return the S3 path of `field`'s metadata, building it first if missing.

    Raises if the file exists but looks empty/truncated.
    """
    assert field in fields
    out_path = paths.get_data_out_path(field)
    if not paths.cloud_storage.cloud_path_exists(out_path):
        logger.info(f'{out_path} not found, building {field} metadata...')
        build_metadata_file(field)

    size = paths.cloud_storage.cloud_path_size(out_path)
    if size <= 1000:
        raise ValueError(f'{out_path} looks empty/truncated ({size} bytes).')
    return out_path


def get_data(field):
    out_path = ensure_metadata(field)
    logger.info(f'{field} already fetched. Loading from bucket...')
    data = paths.cloud_storage.download_gzipped(out_path)
    data = data.decode().split('\n')
    data = [json.loads(x) for x in data if x.strip()]
    return data


def tokenize_parallelized(results, chunk_size=100000):
    with multiprocessing.Pool(max(multiprocessing.cpu_count() - 2, 1)) as pool:
        # imap (not imap_unordered): callers rely on output order matching input order.
        tokenized = list(tqdm(pool.imap(tokenize, results, chunk_size), total=len(results)))
    return tokenized


class ProgressReader:
    def __init__(self, body, pbar):
        self.body = body
        self.pbar = pbar

    def read(self, size=-1):
        chunk = self.body.read(size)
        self.pbar.update(len(chunk))
        return chunk


def iter_docs(field):
    """Stream the metadata docs of `field` from S3, one JSON doc per line.

    Never materializes the file in memory. Builds the metadata first if missing.
    """
    out_path = ensure_metadata(field)
    pcloud_path = paths.cloud_storage.parse_s3_path(out_path)
    obj = paths.cloud_storage.s3_client.get_object(Bucket=pcloud_path.bucket, Key=pcloud_path.key)
    body, total_bytes = obj['Body'], obj['ContentLength']

    with tqdm(total=total_bytes, unit='B', unit_scale=True, desc=field) as pbar:
        with gzip.GzipFile(fileobj=ProgressReader(body, pbar), mode='rb') as gz:
            for raw_line in gz:
                line = raw_line.decode('utf-8').strip()
                if not line:
                    continue
                yield json.loads(line)


class SentenceStream:
    """Re-iterable, streamed source of tokenized sentences for a metadata field.

    Each __iter__ call opens a fresh S3 stream (never materializes the full
    corpus in memory), so this can be passed to Tokenizer.from_sents(), which
    iterates its `sents` argument multiple times (once per bigram/trigram/
    tetragram pass).
    """

    def __init__(self, field):
        assert field in fields
        self.field = field
        self.key = FIELD_KEYS[field]

    def __iter__(self):
        for doc in iter_docs(self.field):
            value = doc[self.key]
            if value is None:
                continue
            tokens = tokenize(value.replace('\x00', ''))
            for _ in range(doc['n']):
                yield tokens


class WeightedSentences:
    """Re-iterable in-memory source that yields each tokenized sentence `n` times.

    Matches SentenceStream's frequency weighting without materializing the
    repetitions: the same token list object is yielded `n` times.
    """

    def __init__(self, sents, counts):
        assert len(sents) == len(counts)
        self.sents = sents
        self.counts = counts

    def __len__(self):
        return sum(self.counts)

    def __iter__(self):
        for tokens, n in zip(self.sents, self.counts):
            for _ in range(n):
                yield tokens


def get_sentences(field, in_memory=COLLOCATIONS_IN_MEMORY):
    assert field in fields

    if not in_memory:
        return SentenceStream(field)

    data = get_data(field)
    logger.info(f'Cleaning {field}...')

    k = FIELD_KEYS[field]
    data = [doc for doc in data if doc[k] is not None]
    texts = [doc[k].replace('\x00', '') for doc in data]
    counts = [doc['n'] for doc in data]
    logger.info('freeing memory...')
    del data
    gc.collect()
    logger.info(f'making sentences from {field}')
    sents = tokenize_parallelized(texts)

    return WeightedSentences(sents, counts)


def build_collocations(field, in_memory=COLLOCATIONS_IN_MEMORY):
    assert field in fields
    sentences = get_sentences(field, in_memory=in_memory)
    logger.info(f'tokenizing {field}...')
    tokenizer = Tokenizer.from_sents(sentences)
    logger.info(f'saving {field} tokenizer...')
    out_path = paths.get_collocations_out_path(FIELD_KEYS[field])
    logger.info(f'uploading tokenizer to ==> {out_path}')
    paths.cloud_storage.upload_serialized(out_path, tokenizer.serialize())
    return tokenizer


def get_collocations(field):
    colloc_path = paths.get_collocations_out_path(FIELD_KEYS[field])
    if paths.cloud_storage.cloud_path_exists(colloc_path):
        size = paths.cloud_storage.cloud_path_size(colloc_path)
        if size <= 1000:
            raise ValueError(f'{colloc_path} looks empty/truncated ({size} bytes). '
                             f'Inspect it and delete it to rebuild the collocations for {field}.')
        logger.info(f'collocations for {field} already exists, we will load them from {colloc_path}')
        with tempfile.NamedTemporaryFile(delete=True) as tmp:
            paths.cloud_storage.fetch_local(colloc_path, tmp.name)
            tokenizer = Tokenizer.load(tmp.name)
    else:
        tokenizer = build_collocations(field)
    return tokenizer


def sample_values(field, n=20):
    """Pick n values of `field` at random with probability proportional to their frequency `n`.

    Streams the whole file once keeping only n items in memory (weighted reservoir
    sampling, Efraimidis-Spirakis: keep the n largest random()**(1/weight)).
    Returns fewer than n values if the file has fewer.
    """
    assert field in fields
    k = FIELD_KEYS[field]
    heap = []  # min-heap of (key, value) holding the n largest keys seen
    for doc in iter_docs(field):
        value = doc[k]
        if value is None:
            continue
        key = random.random() ** (1 / doc['n'])
        if len(heap) < n:
            heapq.heappush(heap, (key, value))
        elif key > heap[0][0]:
            heapq.heapreplace(heap, (key, value))
    return [value.replace('\x00', '') for _, value in heap]


def sample(field, n=20):
    assert field in fields
    samples = sample_values(field, n)
    tokenizer_ = get_collocations(field)
    

    for x in samples:
        unigrams = tokenizer_.simple_tokenize(x)
        bigrams = tokenizer_.bigram_tokenize(x)
        trigrams = tokenizer_.trigram_tokenize(x)
        tetragrams = tokenizer_.tetragram_tokenize(x)
        logger.info(f'{x} unigrams ==> {unigrams}')
        logger.info(f'{x} biigrams ==> {bigrams}')
        logger.info(f'{x} trigrams ==> {trigrams}')
        logger.info(f'{x} tetragrams ==> {tetragrams}')
        

def main():
    start = time()
    #sample('job_titles')
    #sample('field_of_study')
    #sample('degree')
    sample('company_specialties')
    logger.info(f'Whole process elapsed seconds --> {time()-start}')
    print(f'Whole process elapsed seconds --> {time()-start}')


if __name__ == '__main__':
    main()