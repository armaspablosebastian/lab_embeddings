import os

import boto3
from dotenv import load_dotenv
from tqdm import tqdm

from cloud_storage import parse_s3_path

load_dotenv()

version = os.getenv('version')
etl_path = os.getenv('etl_path')


def copy_prefix(src_path, dst_path):
    src = parse_s3_path(src_path)
    dst = parse_s3_path(dst_path)
    s3 = boto3.client('s3')

    src_prefix = src.key.rstrip('/') + '/'
    dst_prefix = dst.key.rstrip('/') + '/'

    # Listar primero para conocer el total y mostrar progreso real
    paginator = s3.get_paginator('list_objects_v2')
    objects = [
        obj
        for page in paginator.paginate(Bucket=src.bucket, Prefix=src_prefix)
        for obj in page.get('Contents', [])
    ]
    total_bytes = sum(obj['Size'] for obj in objects)

    with tqdm(total=total_bytes, unit='B', unit_scale=True, unit_divisor=1024,
              desc=f'Copiando {len(objects)} archivos') as pbar:
        for obj in objects:
            rel = obj['Key'][len(src_prefix):]
            s3.copy(
                {'Bucket': src.bucket, 'Key': obj['Key']},
                dst.bucket,
                dst_prefix + rel,
                Callback=pbar.update,
            )

    print(f'{len(objects)} archivos copiados: {src_path} -> {dst_path}')


def main():
    dbricks_out_path = "s3://lab-ai-dbricks/embeddings-labs-data/inbound/vprueba/experiences"
    experiences_path = f'{etl_path}/v{version}/experiences'
    copy_prefix(dbricks_out_path, experiences_path)


if __name__ == "__main__":
    main()
