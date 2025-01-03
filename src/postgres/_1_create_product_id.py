import sys
import pandas as pd
from sqlalchemy import create_engine
from loguru import logger
import sqlalchemy
from etl_jobs.base import Read, Write, StepNum
from utils import PostgresDataFrameWrite, PostgresDataFrameRead
from datetime import datetime

# Configuration (mimicking postgres/config.py)
# POSTGRES_USER = 'scraperuser'
# POSTGRES_PASSWORD = 'scraperpassword'
# POSTGRES_HOST = 'localhost'
# POSTGRES_PORT = '6432'
# POSTGRES_DATABASE = 'scraperdb'
user = 'scraperuser'
password = 'scraperpassword'
host = 'localhost'
port = '6432'
database = 'scraperdb'

if __name__ == "__main__":
    # Define the view name
    view_name = 'washing_machine.washing_machine'  # Replace with the actual name of your view
    target_schema = 'washing_machine'  # Replace with your desired schema
    target_table = 'product'

    # Instantiate the reader to fetch data from the view
    reader = PostgresDataFrameRead(table=view_name)
    data_from_view = reader.read()

    df_to_insert = data_from_view['step_0'][['id', 'product_url', 'product_name']].copy()
    df_to_insert['datetime_inserted'] = datetime.now()
    df_to_insert['datetime_inserted'] = pd.to_datetime(df_to_insert['datetime_inserted'])
    connection_str = f'postgresql://{user}:{password}@{host}:{port}/{database}'
    engine = create_engine(connection_str)

    df_to_insert.to_sql(
        name=target_table,
        con=connection_str,
        schema=target_schema,
        index=False,
        if_exists='append',
    )