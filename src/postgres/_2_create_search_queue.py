import sys
import pandas as pd
from sqlalchemy import create_engine, text
from loguru import logger
import sqlalchemy
from etl_jobs.base import Read, Write, StepNum
from utils import PostgresDataFrameWrite, PostgresDataFrameRead
from datetime import datetime

# Configuration (mimicking postgres/config.py)
user = 'scraperuser'
password = 'scraperpassword'
host = 'localhost'
port = '6432'
database = 'scraperdb'

if __name__ == "__main__":
    # Define the source view and target table details
    source_view_name = 'washing_machine.washing_machine'
    target_schema = 'washing_machine'
    target_table = 'new_search_queue'

    # Instantiate the reader to fetch data from the view
    reader = PostgresDataFrameRead(table=source_view_name)
    data_from_view = reader.read()

    df_to_insert = data_from_view['step_0'][['id', 'product_name', 'product_url']].copy()

    # Add the new columns with default values
    df_to_insert['cnt_clean_search_query'] = None
    df_to_insert['clean_search_query'] = df_to_insert['product_name']
    df_to_insert['search_query'] = df_to_insert['product_name']
    df_to_insert['searched'] = -1
    df_to_insert['scraped'] = -1
    df_to_insert['discard'] = -1
    df_to_insert['product_details_yandex_link'] = None
    df_to_insert['product_yandex_name'] = None

    # Reorder columns to match the target table schema
    df_to_insert = df_to_insert[['id', 'product_name', 'product_url', 'cnt_clean_search_query',
                                 'clean_search_query', 'search_query', 'searched', 'scraped',
                                 'discard', 'product_details_yandex_link', 'product_yandex_name']]

    connection_str = f'postgresql://{user}:{password}@{host}:{port}/{database}'
    engine = create_engine(connection_str)

    # Define the target table schema in SQLAlchemy
    metadata_obj = sqlalchemy.MetaData()
    target_table_def = sqlalchemy.Table(
        target_table,
        metadata_obj,
        sqlalchemy.Column('id', sqlalchemy.BigInteger, primary_key=True),
        sqlalchemy.Column('product_name', sqlalchemy.Text),
        sqlalchemy.Column('product_url', sqlalchemy.Text),
        sqlalchemy.Column('cnt_clean_search_query', sqlalchemy.Text),
        sqlalchemy.Column('clean_search_query', sqlalchemy.Text),
        sqlalchemy.Column('search_query', sqlalchemy.Text),
        sqlalchemy.Column('searched', sqlalchemy.BigInteger),
        sqlalchemy.Column('scraped', sqlalchemy.BigInteger),
        sqlalchemy.Column('discard', sqlalchemy.BigInteger),
        sqlalchemy.Column('product_details_yandex_link', sqlalchemy.Text),
        sqlalchemy.Column('product_yandex_name', sqlalchemy.Text),
        schema=target_schema
    )

    # Create the table if it doesn't exist
    with engine.connect() as connection:
        if not engine.dialect.has_table(connection, target_table, schema=target_schema):
            metadata_obj.create_all(engine)
            print(f"Table '{target_schema}.{target_table}' created successfully.")
        else:
            print(f"Table '{target_schema}.{target_table}' already exists.")

        # Insert data into the target table
        df_to_insert.to_sql(
            name=target_table,
            con=engine,
            schema=target_schema,
            index=False,
            if_exists='append',  # Append data if the table exists
        )
        print(f"Data inserted into '{target_schema}.{target_table}' successfully.")