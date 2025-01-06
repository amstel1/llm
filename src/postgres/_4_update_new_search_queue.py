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
    # Define source and target table details
    source_table_name = 'washing_machine.item_details_washing_machine'
    target_schema = 'washing_machine'
    target_table = 'washing_machine.new_search_queue'

    # Instantiate readers
    source_reader = PostgresDataFrameRead(table=source_table_name)
    target_reader = PostgresDataFrameRead(table=target_table)

    # Read data from the source table
    source_data = source_reader.read()
    if not source_data or 'step_0' not in source_data:
        print(f"No data found in '{source_table_name}' or incorrect structure.")
        sys.exit()
    df_source = source_data['step_0']
    df_source.rename(columns={'name': 'product_name'}, inplace=True)

    # Read existing product names from the target table
    target_data = target_reader.read()
    existing_product_names = set()
    if target_data and 'step_0' in target_data:
        existing_product_names = set(target_data['step_0']['product_name'])

    # Identify new product names
    new_products_df = df_source[~df_source['product_name'].isin(existing_product_names)].copy()

    if new_products_df.empty:
        print("No new products found to add to the queue.")
        sys.exit()

    # Create engine
    connection_str = f'postgresql://{user}:{password}@{host}:{port}/{database}'
    engine = create_engine(connection_str)

    # Get the maximum existing ID from the target table
    with engine.connect() as connection:
        max_id_query = text(f"SELECT MAX(id) FROM {target_table}")
        result = connection.execute(max_id_query)
        max_existing_id = result.scalar()
    next_id = max_existing_id + 1 if max_existing_id is not None else 1

    new_mapper = dict((v, i + max_existing_id + 1) for i,v in enumerate(new_products_df['product_name'].unique()))

    # Assign new unique IDs
    new_products_df['id'] = new_products_df['product_name'].map(new_mapper)

    # Add the new columns with default values
    new_products_df['cnt_clean_search_query'] = None
    new_products_df['clean_search_query'] = new_products_df['product_name']
    new_products_df['search_query'] = new_products_df['product_name']
    new_products_df['searched'] = -1
    new_products_df['scraped'] = -1
    new_products_df['discard'] = -1
    new_products_df['product_details_yandex_link'] = None
    new_products_df['product_yandex_name'] = None
    new_products_df = new_products_df.drop_duplicates(subset=['id'])

    # Reorder columns to match the target table schema
    df_to_insert = new_products_df[['id', 'product_name','cnt_clean_search_query',
                                 'clean_search_query', 'search_query', 'searched', 'scraped',
                                 'discard', 'product_details_yandex_link', 'product_yandex_name']].copy()

    # # Define the target table schema in SQLAlchemy (for ensuring table exists)
    # metadata_obj = sqlalchemy.MetaData()
    # target_table_def = sqlalchemy.Table(
    #     target_table,
    #     metadata_obj,
    #     sqlalchemy.Column('id', sqlalchemy.BigInteger, primary_key=True),
    #     sqlalchemy.Column('product_name', sqlalchemy.Text),
    #     sqlalchemy.Column('cnt_clean_search_query', sqlalchemy.Text),
    #     sqlalchemy.Column('clean_search_query', sqlalchemy.Text),
    #     sqlalchemy.Column('search_query', sqlalchemy.Text),
    #     sqlalchemy.Column('searched', sqlalchemy.BigInteger),
    #     sqlalchemy.Column('scraped', sqlalchemy.BigInteger),
    #     sqlalchemy.Column('discard', sqlalchemy.BigInteger),
    #     sqlalchemy.Column('product_details_yandex_link', sqlalchemy.Text),
    #     sqlalchemy.Column('product_yandex_name', sqlalchemy.Text),
    #     schema=target_schema
    # )

    # Create the table if it doesn't exist
    with engine.connect() as connection:
        assert engine.dialect.has_table(connection, table_name='new_search_queue', schema=target_schema)

        # Insert data into the target table
        df_to_insert.to_sql(
            name='new_search_queue',
            con=engine,
            schema=target_schema,
            index=False,
            if_exists='append',  # Append data
        )
        print(f"Inserted {len(df_to_insert)} new entries into '{target_schema}.{target_table}' successfully.")