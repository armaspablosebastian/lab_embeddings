
import os
import re
from dotenv import load_dotenv
from cloud_storage import BaseCloudStorage

load_dotenv()
version = os.getenv('version')
etl_path = os.getenv('etl_path')

experiences_path = f'v{version}/experiences'
experiences_small_path = f'v{version}/experiences_small'
collocations_path = f'v{version}/collocations'
# Overridable so a resampling (new weights, features...) can go to its own directory.
sentences_dir = os.getenv('sentences_dir', 'sentences')
if not sentences_dir or '/' in sentences_dir:
    raise ValueError(f'sentences_dir must be a plain directory name, got {sentences_dir!r}')
sentences_path = f'v{version}/{sentences_dir}'
sentences_small_path = f'v{version}/sentences_small'
stats_path = f'v{version}/stats'
model_path = f'v{version}/model'
reports_path = f'v{version}/reports'


cloud_storage = BaseCloudStorage(etl_path)

data_dir =  'data'

FILENAME_RE = re.compile(r'work_experiences_(\d+)_(\d+)\.jl\.gz$')

def get_experiences_out_path(start_id, end_id):
    return '{}/work_experiences_{}_{}.jl.gz'.format(experiences_path, start_id, end_id)

def get_experiences_out_path_from_file_key(file_key):
    match = FILENAME_RE.search(file_key)
    start_id, end_id = int(match.group(1)), int(match.group(2))
    return get_experiences_out_path(start_id, end_id)

SMALL_FILENAME_RE = re.compile(r'work_experiences_(\d+)_(\d+)_part(\d+)\.jl\.gz$')

def get_experiences_small_out_path(start_id, end_id, part_index):
    return '{}/work_experiences_{}_{}_part{}.jl.gz'.format(experiences_small_path, start_id, end_id, part_index)

def get_experiences_small_out_path_from_file_key(file_key):
    match = SMALL_FILENAME_RE.search(file_key)
    start_id, end_id, part_index = int(match.group(1)), int(match.group(2)), int(match.group(3))
    return get_experiences_small_out_path(start_id, end_id, part_index)

def get_sentences_out_path(start_id, end_id):
    return '{}/sentences_{}_{}.jl.gz'.format(sentences_path, start_id, end_id)

def get_sentences_out_path_from_file_key(file_key):
    match = FILENAME_RE.search(file_key)
    start_id, end_id = int(match.group(1)), int(match.group(2))
    return get_sentences_out_path(start_id, end_id)

def get_sentences_small_out_path(start_id, end_id, part_index):
    return '{}/sentences_{}_{}_part{}.jl.gz'.format(sentences_small_path, start_id, end_id, part_index)

def get_sentences_small_out_path_from_file_key(file_key):
    match = SMALL_FILENAME_RE.search(file_key)
    start_id, end_id, part_index = int(match.group(1)), int(match.group(2)), int(match.group(3))
    return get_sentences_small_out_path(start_id, end_id, part_index)

def get_data_out_path(field):
    return f'v{version}/metadata/{field}.jl.gz'

def get_collocations_out_path(field):
    return '{}/bigram_trigram_tetragram_{}.gensim'.format(collocations_path, field)


def get_stats_out_path():
    return '{}/stats.pickle'.format(stats_path)

def get_cities_out_path():
    return '{}/cities.pickle'.format(stats_path)

def get_geoarea_out_path():
    return '{}/geoarea.pickle'.format(stats_path)

def get_hq_locations_out_path():
    return '{}/hq_location.jl.gz'.format(stats_path)

def get_admin_area_1_names_out_path():
    return '{}/admin_area_1_name.jl.gz'.format(stats_path)


def get_epoch_out_path(epoch):
    return '{}/epochs/epoch_{}/'.format(model, epoch)

def get_vocab_out_path():
    return '{}/vocab/'.format(model_path)

def get_data_report_out_path():
    return '{}/data_report.html'.format(reports_path)


