import json
import time
import itertools
import asyncio
import os
import sys
from databricks import sql
from loguru import logger
from datetime import timedelta
from dotenv import load_dotenv

from queries import (template_person_data,
                     get_max_id_query,)

load_dotenv()

host = os.getenv("db_host").replace("https://", "")
token = os.getenv("db_token")
warehouse_id = os.getenv("db_warehouse_id")


class Fetcher():
    def __init__(self,
                 sql_template=template_person_data):
        self.sql_template = sql_template
        
        self.conn = self._get_connection(host, warehouse_id, token)
        self.cursor = self._get_cursor()

    def _get_connection(self, server_hostname, warehouse_id, token):
        return sql.connect(server_hostname=server_hostname,
                           http_path=f"/sql/1.0/warehouses/{warehouse_id}",
                           access_token=token,)
   
    def _get_cursor(self):
        return self.conn.cursor()
 

    def _reset_cursor(self):
        self.cursor.close()
        self.cursor = self._get_cursor()

    def _run_query(self, template, start_id=None, end_id=None, reset=True):
        query = template.format(start_person_id=start_id, end_person_id=end_id)
        self.cursor.execute(query)
        rows = self.cursor.fetchall()
        if reset:
            self._reset_cursor()
    
        return rows

    def fetch(self, start_id, end_id):
        start = time.time()
        logger.debug(f'Starting query... Will query data from ID={start_id} to ID={end_id}')

        data = self._run_query(self.sql_template, start_id, end_id)
        if data:
            rows = []
            for row in data:
                if row.work_experiences is not None:
                    rows.append(row.asDict(recursive=True))
        if len(rows)==0:
            logger.warning(f'There is no data between {start_id} and {end_id}.')

        end = time.time()

        logger.debug(f'Query executed.Total persons: {len(rows)}. Finished query process elapsed time: {timedelta(seconds=end-start).total_seconds()}.')

        return rows
    
    def get_max_id(self):
        rows = self._run_query(get_max_id_query)
        return rows[0].max_person_id

    def get_jobtitles(self):
        return self._run_query(get_jobtitles_query)
        



    


    


    
    