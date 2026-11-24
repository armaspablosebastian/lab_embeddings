import os
import tempfile
from collections import namedtuple
from urllib.parse import urlparse

from io import BytesIO
from gzip import GzipFile
import shutil

import boto3

_S3Path = namedtuple('S3Path', 'bucket key')


class S3Path(_S3Path):
    def __str__(self):
        return f's3://{self.bucket}/{self.key}'


def parse_s3_path(path):
    parsed = urlparse(path, allow_fragments=False)
    return S3Path(bucket=parsed.netloc, key=parsed.path[1:])


class BaseCloudStorage:
    def __init__(self, prefix):
        self.prefix = prefix
        # boto3 clients hold open sockets/connection-pool locks that are not
        # fork-safe: if a client built in the parent gets inherited by a forked
        # child, a lock held by a parent-only thread at fork time can stay
        # locked forever in the child, causing a silent hang. Force each
        # child to rebuild its own client/resource on first use post-fork.
        os.register_at_fork(after_in_child=self._reset_after_fork)

    def _reset_after_fork(self):
        self._s3_client = None
        self._s3_resource = None

    @property
    def s3_client(self):
        if getattr(self, '_s3_client', None) is None:
            self._s3_client = boto3.client('s3')
        return self._s3_client

    @property
    def s3_resource(self):
        if getattr(self, '_s3_resource', None) is None:
            self._s3_resource = boto3.resource('s3')
        return self._s3_resource

    def parse_s3_path(self, cloud_path):
        assert not str(cloud_path).startswith('s3://')
        cloud_path = os.path.join(self.prefix, cloud_path)
        return parse_s3_path(cloud_path)

    def fetch_local(self, cloud_path: str, local_path: str):
        pcloud_path = self.parse_s3_path(cloud_path)
        self.s3_client.download_file(pcloud_path.bucket, pcloud_path.key, local_path)
        return self

    def cloud_path_exists(self, cloud_path):
        pcloud_path = self.parse_s3_path(cloud_path)
        for matching in self.s3_client.list_objects(Bucket=pcloud_path.bucket, Prefix=pcloud_path.key).get('Contents', []):
            if matching['Key'] == pcloud_path.key:
                return True
        return False

    def cloud_path_size(self, cloud_path):
        pcloud_path = self.parse_s3_path(cloud_path)
        bucket_name = pcloud_path.bucket
        key = pcloud_path.key
        resp = self.s3_client.head_object(Bucket=bucket_name, Key=key)
        return resp['ContentLength']
        
    def memory_fetch(self, cloud_path: str):
        with tempfile.NamedTemporaryFile(delete=True) as tmp:
            self.fetch_local(cloud_path, tmp.name)
            with open(tmp.name) as f:
                contents = f.read()
        return contents

    def upload_serialized(self, cloud_path: str, object_bytes: bytes):
        pcloud_path = self.parse_s3_path(cloud_path)
        self.s3_client.put_object(
            Body=object_bytes,
            Bucket=pcloud_path.bucket,
            Key=pcloud_path.key
        )
        return str(pcloud_path)

    def upload_gzipped(self, cloud_path: str, object_bytes: bytes):
        pcloud_path = self.parse_s3_path(cloud_path)
        bucket = self.s3_resource.Bucket(pcloud_path.bucket)
        key = pcloud_path.key

        object_bytes = BytesIO(object_bytes)
        object_bytes.seek(0)

        compressed_fp = BytesIO()
        with GzipFile(fileobj=compressed_fp, mode='wb') as gz:
            shutil.copyfileobj(object_bytes, gz)
        compressed_fp.seek(0)
        bucket.upload_fileobj(
            compressed_fp,
            key,
            {'ContentType': 'text/plain', 'ContentEncoding': 'gzip'})

    def download_gzipped(self, cloud_path: str):
        pcloud_path = self.parse_s3_path(cloud_path)
        bucket = self.s3_resource.Bucket(pcloud_path.bucket)
        key = pcloud_path.key

        compressed_fp = BytesIO()
        bucket.download_fileobj(key, compressed_fp)

        ungzipped = BytesIO()
        compressed_fp.seek(0)
        with GzipFile(fileobj=compressed_fp, mode='rb') as gz:
            shutil.copyfileobj(gz, ungzipped)
        return ungzipped.getvalue()

    def upload_file(self, cloud_path: str, local_path: str):
        pcloud_path = self.parse_s3_path(cloud_path)
        self.s3_client.upload_file(
            Filename=local_path,
            Bucket=pcloud_path.bucket,
            Key=pcloud_path.key
        )
        return str(pcloud_path)
    
    def delete_file(self, cloud_path: str):
        pcloud_path = self.parse_s3_path(cloud_path)
        response = self.s3_client.delete_object(Bucket=pcloud_path.bucket, Key=pcloud_path.key)
        return response
    
    def list_files_in(self,cloud_path):
        pcloud_path = self.parse_s3_path(cloud_path)
        paginator = self.s3_client.get_paginator('list_objects_v2')
        result = paginator.paginate(Bucket=pcloud_path.bucket,Prefix=pcloud_path.key)
        results=[]
        for page in result:
            if "Contents" in page:
                for key in page["Contents"]:
                    results.append(key["Key"])
        return results