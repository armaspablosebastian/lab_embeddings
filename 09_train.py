import os
import re
import sys
import glob
import paths
import json
import hashlib
import threading
from time import time
from loguru import logger
from tqdm import tqdm
from dotenv import load_dotenv
from multiprocessing import cpu_count, Pool

from gensim.models.callbacks import CallbackAny2Vec
from gensim.models import Word2Vec

logger.remove()
logger.add(sys.stderr, level="DEBUG")

load_dotenv()

# Sentence part files: '.jl.gz' in the older sentences_small/, '.json.gz' in the sampler's
# output. Matched to name the local .txt copy and to skip non-sentence files in the listing.
SENTENCES_EXT_RE = re.compile(r'\.(jl|json)\.gz$')

# Field/value delimiter in the sentence tokens (e.g. 'job_title_name=ceo').
FIELD_VALUE_SEP = '='

# One frequent, human-readable value per field, for most_similar() diagnostics during training.
DIAGNOSTIC_QUERIES = {
    'job_title_name': 'manager',
    'degree': 'bachelor',
    'field_of_study': 'computer_science',
    'country_name': 'united_states',
    'industry': 'software_development',
    'company_size': '51-200_employees',
    'duration_years': '3',
    'company_id': '1761375',
}

min_frequency_words = int(os.getenv('min_frequency_words'))
embedding_dimension = int(os.getenv('embedding_dimension'))
sliding_window_size = int(os.getenv('sliding_window_size'))
skip_gram = int(os.getenv('skip_gram'))
negative_samples = int(os.getenv('negative_samples'))
hierarchical_softmax = int(os.getenv('hierarchical_softmax'))
unigram_distribution_exponent = float(os.getenv('unigram_distribution_exponent'))
sampling_rate = float(os.getenv('sampling_rate'))
workers = int(os.getenv('workers'))
epochs = int(os.getenv('epochs'))
alpha = float(os.getenv('alpha'))
min_alpha = float(os.getenv('min_alpha'))

version = os.getenv('version')
data_dir_sents = f'{paths.data_dir}/v{version}/sents'
# Vocab and per-epoch checkpoints. 'tmp_dir' in the .env puts them on a different disk than
# the corpus (e.g. the local NVMe) with no symlinks; the version stays in the path either
# way, so runs of different versions never share a directory.
tmp_base = os.getenv('tmp_dir') or paths.data_dir
data_dir_tmp = f'{tmp_base}/v{version}/tmp/'

# Everything also goes to a file: a crash inside tmux takes the pane's scrollback with it, which
# is how the cause of the last two deaths was lost. loguru creates the directory if needed.
logger.add(f'{data_dir_tmp}train_{{time}}.log', level='DEBUG', enqueue=True,
           backtrace=True, diagnose=True)


def _log_uncaught(exc_type, exc, tb):
    # Without this an uncaught exception prints to stderr only, i.e. to the pane that dies with it.
    logger.opt(exception=(exc_type, exc, tb)).error('uncaught exception, process is exiting')


sys.excepthook = _log_uncaught


class MySentences(object):
    def __init__(self, sample=None):
        self.fnames = glob.glob(f'{data_dir_sents}/*/*.txt')
        if sample is not None:
            self.fnames = self.fnames[:sample]

    def __iter__(self):
        for fname in tqdm(self.fnames):
            with open(fname, 'r') as f:
                for line in f:
                    line = line.rstrip('\n')
                    if line:
                        tokens = [tok for tok in line.split(' ') if tok]
                        if tokens:
                            yield tokens


def fetch(fpath):
    fname = SENTENCES_EXT_RE.sub('.txt', fpath.split('/')[-1])
    subdir = hashlib.md5(fname.encode()).hexdigest()[:2]
    out_dir = f'{data_dir_sents}/{subdir}'
    os.makedirs(out_dir, exist_ok=True)
    out_file = f'{out_dir}/{fname}'

    bytes_data = paths.cloud_storage.download_gzipped(fpath)
    if not bytes_data:
        return None
    else:
        json_sentences = [l for l in bytes_data.decode().split('\n') if l.strip()]
        with open(out_file, 'w') as f:
            for json_line in json_sentences:
                f.write(' '.join(json.loads(json_line))+'\n')

def fetch_all():
    # Leftover .txt from an earlier fetch (a different sentences_dir, or a partial run) would be
    # picked up by MySentences together with the new ones, silently mixing two samplings into the
    # same training corpus. The files may be the ones you want, so leave the call to the user.
    existing = glob.glob(f'{data_dir_sents}/*/*.txt')
    if existing:
        logger.warning(
            f'{len(existing):,} .txt sentence files already exist in {data_dir_sents}/. '
            f'They would be read as part of the corpus along with whatever is fetched now, '
            f'mixing samplings if they came from a different source. Delete them '
            f'(rm -rf {data_dir_sents}/) to fetch clean, or skip fetch_all() to train on them '
            f'as they are. Aborting.')
        sys.exit(1)

    os.makedirs(data_dir_sents, exist_ok=True)
    logger.info(f'fetching all sentence files in {paths.etl_path}/{paths.sentences_path}/ ...')
    all_files = paths.cloud_storage.list_files_in(f'{paths.sentences_path}/')
    # The listing also contains sidecars like _sampler_weights.json, which are not gzipped
    # and would blow up download_gzipped() inside the pool.
    list_files = [f for f in all_files if SENTENCES_EXT_RE.search(f)]
    logger.info(f'{len(all_files)} objects listed, {len(list_files)} sentence files to fetch '
                f'-> {data_dir_sents}')
    with Pool(max(cpu_count()-2,1)) as pool:
        list(tqdm(pool.imap_unordered(fetch, list_files), total=len(list_files)))


def build_vocab():
    # gensim's save() writes the model plus sidecar .npy arrays, and creates none of them: without
    # this the whole vocabulary pass is lost at the very end with a FileNotFoundError.
    os.makedirs(data_dir_tmp, exist_ok=True)
    start = time()

    params = {
        'vector_size': embedding_dimension,
        'window': sliding_window_size,
        'sg': skip_gram,
        'hs': hierarchical_softmax,
        'negative': negative_samples,
        'ns_exponent': unigram_distribution_exponent,
        'sample': sampling_rate,
        'workers': workers,
        'epochs': epochs,
        'min_count': min_frequency_words,
        'alpha': alpha,
        'min_alpha': min_alpha,
    }
    logger.info(f'creating model vocabulary with params: {params}')

    model = Word2Vec(
            vector_size=embedding_dimension,
            window=sliding_window_size,
            sg=skip_gram,
            hs=hierarchical_softmax,
            negative=negative_samples,
            ns_exponent=unigram_distribution_exponent,
            sample=sampling_rate,
            workers=workers,
            epochs=epochs,
            compute_loss=True,
            min_count=min_frequency_words,
            alpha=alpha,
            min_alpha=min_alpha,
            cbow_mean=1, #1 if to use mean when using cbow. 0 if to use sum
            sorted_vocab=1, #1 if to sort descending by frecquency. 0 if no sorting
            max_vocab_size=None,# Prunes infrequent words from vocab. Aprox 10M is 1GB RAM. In our case import psutil psutil.virtual_memory().available/1e9 te da memoria available en GB
            shrink_windows=True #Doesn't fix the window size, is uniform between 1 and sliding window size
        )

    logger.info('loadin sentences...')
    sentences = MySentences()
    logger.info('building vocab..')
    model.build_vocab(corpus_iterable=sentences)
    logger.info(f'Vocabulary building completed in {time()-start} seconds. Saving vocab...')
    model.save(f'{data_dir_tmp}vocab_{workers}workers.gensim')


class EpochSaver(CallbackAny2Vec):
    def __init__(self, start_epoch=1):
        self.epoch = start_epoch
        self.time_init = time()
        self.time_end = time()
        self.loss_list = []
        self.diagnostic_queries = {
            field: f'{field}{FIELD_VALUE_SEP}{value}'
            for field, value in DIAGNOSTIC_QUERIES.items()
        }

    def on_epoch_begin(self, model):
        logger.info(f'Epoch #{self.epoch} start')
        self.time_init = time()

    def on_epoch_end(self, model):
        self.time_end = time()
        elapsed_time = self.time_end - self.time_init

        days, remainder = divmod(elapsed_time, 86400)
        hours , remainder = divmod(remainder, 3600)
        minutes, seconds = divmod(remainder, 60)

        logger.info(f'Epoch #{self.epoch} ended in {days} days, {hours} hours, {minutes} mins and {seconds} secs.')

        current_loss = model.get_latest_training_loss()
        self.loss_list.append(current_loss)

        n = model.corpus_count
        logger.info(f'Epoch #{self.epoch} training loss: {current_loss/n}')

        if len(self.loss_list) > 1:
            prev_loss = self.loss_list[-2]
            diff = current_loss - prev_loss
            perc = 100*abs(diff) / prev_loss
            perc = "{:.3f}".format(perc)
            if diff >=0:
                print(f'Epoch #{self.epoch}: loss incremented in {perc}%')
                logger.info(f'Epoch #{self.epoch}: loss incremented in {perc}%')
            else:
                print(f'Epoch #{self.epoch}: loss decresses in {perc}%')
                logger.info(f'Epoch #{self.epoch}: loss decresses in {perc}%')


        logger.info(f'Saving model for epoch #{self.epoch}...')
        model.save(f'{data_dir_tmp}epoch_{self.epoch}.gensim')

        e = model.wv
        logger.info(f'DIAGNOSTICS for epoch #{self.epoch}:')
        for field, token in self.diagnostic_queries.items():
            if token not in e:
                logger.info(f'  {field} ({token!r}): not in vocab (below min_count)')
                continue
            logger.info(f'  {field} ({token!r}): {e.most_similar(positive=[token])[:5]}')

        self.epoch += 1


def train(loss_report_interval=None, resume_from_epoch=None):
    # loss_report_interval: if set (seconds), logs model.get_latest_training_loss() on that
    # cadence from a background thread while training runs, so you can see partial loss within
    # an epoch instead of only at on_epoch_end. Optional: None disables it (default behavior).
    # resume_from_epoch: if set, loads epoch_{N}.gensim (saved by a previous, killed run)
    # and continues from epoch N+1 for the remaining epochs, instead of starting fresh from the
    # base vocab. Optional: None starts fresh (default behavior).
    os.makedirs(data_dir_tmp, exist_ok=True)
    sentences = MySentences()

    if resume_from_epoch is not None:
        saver = EpochSaver(start_epoch=resume_from_epoch + 1)
        vocab_path = f'{data_dir_tmp}epoch_{resume_from_epoch}.gensim'
    else:
        saver = EpochSaver()
        vocab_path = f'{data_dir_tmp}vocab_{workers}workers.gensim'

    logger.info(f'loading vocabulary from {vocab_path}...')
    start = time()
    model = Word2Vec.load(vocab_path)
    logger.info(f'vocabulary loaded in {time()-start} seconds...')
    logger.info(f'corpus total words ==> {model.corpus_total_words}')

    remaining_epochs = model.epochs - resume_from_epoch if resume_from_epoch is not None else model.epochs
    if remaining_epochs <= 0:
        raise ValueError(f'resume_from_epoch={resume_from_epoch} >= model.epochs={model.epochs}, nothing left to train')

    # gensim decays alpha linearly from start_alpha to end_alpha over the epochs passed to this
    # train() call. On a plain resume, that would restart the decay from model.alpha (full
    # strength) instead of continuing from where the original schedule would be at this point,
    # taking bigger gradient steps than the training is actually due for and disrupting relations
    # that already converged. Interpolate to continue the same overall line instead.
    resume_start_alpha = None
    if resume_from_epoch is not None:
        progress = resume_from_epoch / model.epochs
        resume_start_alpha = model.alpha - (model.alpha - model.min_alpha) * progress
        logger.info(f'resuming from epoch {resume_from_epoch}/{model.epochs}: '
                    f'interpolated start_alpha={resume_start_alpha} (progress={progress:.3f})')

    stop_loss_reporter = None
    if loss_report_interval is not None:
        stop_loss_reporter = threading.Event()

        def _report_loss():
            # get_latest_training_loss() is cumulative since train() started, not reset per
            # interval, so log the delta between consecutive reads. Not resetting the underlying
            # accumulator (by design, for now): the delta is accurate early on, but will read as
            # ~0 once running_training_loss (a float32 in gensim's C extension) grows large enough
            # that small per-interval increments get rounded away to nothing - expected, not a bug.
            prev_loss = 0.0
            prev_interval_loss = None
            while not stop_loss_reporter.wait(loss_report_interval):
                current_loss = model.get_latest_training_loss()
                interval_loss = current_loss - prev_loss

                trend = ''
                if prev_interval_loss is not None and prev_interval_loss != 0:
                    diff = interval_loss - prev_interval_loss
                    perc = 100 * abs(diff) / prev_interval_loss
                    trend = f' ({"up" if diff >= 0 else "down"} {perc:.1f}% vs previous interval)'

                logger.info(f'partial training loss (last {loss_report_interval}s): {interval_loss}{trend}')
                prev_loss = current_loss
                prev_interval_loss = interval_loss

        threading.Thread(target=_report_loss, daemon=True).start()

    try:
        model.train(corpus_iterable=sentences,
                    total_examples=model.corpus_count,
                    compute_loss=True,
                    total_words=model.corpus_total_words,
                    epochs=remaining_epochs,
                    report_delay=3600,
                    start_alpha=resume_start_alpha,
                    end_alpha=model.min_alpha if resume_from_epoch is not None else None,
                    callbacks=[saver])
    finally:
        if stop_loss_reporter is not None:
            stop_loss_reporter.set()

    logger.info(f'Whole process elapsed seconds --> {time()-start}')

def test():
    sents = MySentences()
    for i, s in enumerate(sents):
        print(s)
        print('---')
        if i > 9:
            break

if __name__ == '__main__':
    #fetch_all()
    #build_vocab()
    #train()
    train(resume_from_epoch=1)
