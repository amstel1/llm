# etl_jobs/run_fuzzy_match.py
from etl_jobs.base import Job, ReadChain, Read, Do, Write
from postgres.utils import PostgresDataFrameRead, PostgresDataFrameWrite
from typing import Any, Dict
from etl_jobs.base import StepNum
import pandas as pd
from loguru import logger
from datetime import datetime
import sqlalchemy
from polyfuzz.models import TFIDF

SCHEMA_NAME = 'washing_machine'  # Replace with your actual schema name

class ProductMappingDo(Do):
    def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        main_details_df = data['step_0']['step_0'].rename(columns={'name': 'main_details_product_name'})
        main_items_df = data['step_1']['step_0'].rename(columns={'product_name': 'main_items_product_name'})
        aux_items_df = data['step_2']['step_0'].rename(columns={'product_name': 'aux_items_product_name'})

        if main_details_df is None or main_items_df is None or aux_items_df is None:
            logger.error("Missing input DataFrames")
            return {'product_map': pd.DataFrame()}

        # Filter out rows where product_name is None
        main_details_df = main_details_df.dropna(subset=['main_details_product_name'])
        main_items_df = main_items_df.dropna(subset=['main_items_product_name'])
        aux_items_df = aux_items_df.dropna(subset=['aux_items_product_name'])

        main_details_df = main_details_df.drop_duplicates(subset=['main_details_product_name'])

        # Prepare dictionaries for mapping
        main_details_map = pd.Series(main_details_df['main_details_product_name'].values,
                                     index=main_details_df['product_url']).to_dict()
        main_items_map = pd.Series(main_items_df['main_items_product_name'].values,
                                   index=main_items_df['product_url']).to_dict()

        # Step 1: Prepare sets of product names for matching (aux_items to main_details)
        fill = set(aux_items_df['aux_items_product_name'])
        known = set(main_details_df['main_details_product_name'])

        # Step 2: Exact match
        intersect = fill & known
        fill -= intersect
        known -= intersect

        # Step 3: Approximate match using TF-IDF
        tfidf = TFIDF(n_gram_range=(2, 2), min_similarity=0.7, top_n=1)
        from_mapping = {x: x for x in list(fill)}
        to_mapping = {x: x for x in list(known)}
        temp_tfidf = tfidf.match(from_list=[x for x in list(fill)],
                                 to_list=[x for x in list(known)])

        temp_tfidf['OriginalFrom'] = temp_tfidf['From'].map(from_mapping)
        temp_tfidf['OriginalTo'] = temp_tfidf['To'].map(to_mapping)
        temp_tfidf = temp_tfidf[temp_tfidf.Similarity > 0.71]

        # Step 4: Create the product_map DataFrame
        product_map_data = []

        # Step 5: Populate with exact matches
        for product_name in intersect:
            main_detail_row = main_details_df[main_details_df['main_details_product_name'] == product_name].iloc[0]
            aux_item_row = aux_items_df[aux_items_df['aux_items_product_name'] == product_name].iloc[0]

            # Get main_items_product_name using product_url
            url, name = next(iter(list({k: v for k, v in main_items_map.items() if v == product_name}.items())), (None, None))
            product_map_data.append({
                'main_items_product_name': name,
                'main_details_product_name': product_name,
                'aux_items_product_name': product_name,
                'main_items_product_url': aux_item_row['product_url'],
                'aux_items_product_url': aux_item_row['product_url'],
                'similarity_score': 1.0,
                'datetime_inserted': datetime.now()
            })

        # Step 6: Populate with approximate matches
        for index, row in temp_tfidf.iterrows():
            main_detail_name = row['OriginalTo']
            aux_item_name = row['OriginalFrom']

            main_detail_row = main_details_df[main_details_df['main_details_product_name'] == main_detail_name].iloc[0]
            aux_item_row = aux_items_df[aux_items_df['aux_items_product_name'] == aux_item_name].iloc[0]

            # Get main_items_product_name using product_url
            url_list = list({k: v for k, v in main_details_map.items() if v == main_detail_name}.keys())
            main_item_product_name = main_items_map.get(url_list[0] if url_list else None)

            product_map_data.append({
                'main_items_product_name': main_item_product_name,
                'main_details_product_name': main_detail_name,
                'aux_items_product_name': aux_item_name,
                'main_items_product_url': aux_item_row['product_url'],
                'aux_items_product_url': aux_item_row['product_url'],
                'similarity_score': row['Similarity'],
                'datetime_inserted': datetime.now()
            })

        # Step 7: Populate with products only in main_details
        main_details_only = set(main_details_df['main_details_product_name']) - set(aux_items_df['aux_items_product_name'])

        for product_name in main_details_only:
            main_detail_row = main_details_df[main_details_df['main_details_product_name'] == product_name].iloc[0]

            # Try to find the corresponding entry in main_items based on product_url
            main_item_row = main_items_df[main_items_df['product_url'] == main_detail_row['product_url']]
            main_items_product_name = main_item_row['main_items_product_name'].iloc[0] if not main_item_row.empty else None

            product_map_data.append({
                'main_items_product_name': main_items_product_name,
                'main_details_product_name': product_name,
                'aux_items_product_name': None,  # Indicate it's only in main_details
                'main_items_product_url': main_item_row['product_url'],
                'aux_items_product_url': None,
                'similarity_score': 1.0,  # Or some other indicator like 0 or None
                'datetime_inserted': datetime.now()
            })

        product_map_df = pd.DataFrame(product_map_data)
        return {'product_map': product_map_df}

class ProductMapWrite(Write):
    def __init__(self, schema_name: str):
        self.schema_name = schema_name

    def write(self, data: Dict[str, pd.DataFrame]) -> None:
        product_map_df = data.get('product_map')
        if product_map_df is None or product_map_df.empty:
            logger.info("No product mappings to write.")
            return

        product_map_df['datetime_inserted'] = pd.to_datetime(product_map_df['datetime_inserted'])

        dtypes = {
            'main_items_product_name': sqlalchemy.types.VARCHAR,
            'main_details_product_name': sqlalchemy.types.VARCHAR,
            'aux_items_product_name': sqlalchemy.types.VARCHAR,
            'main_items_product_url': sqlalchemy.types.VARCHAR,
            'aux_items_product_url': sqlalchemy.types.VARCHAR,
            'similarity_score': sqlalchemy.types.FLOAT,
            'datetime_inserted': sqlalchemy.types.DateTime(timezone=True),
        }

        writer = PostgresDataFrameWrite(
            schema_name=self.schema_name,
            table_name='product_map',
            if_exists='append',
            dtypes=dtypes
        )
        writer.write({'step_0': product_map_df})

ProductMappingJob = Job(
    reader=ReadChain(readers=[
        PostgresDataFrameRead(table=f'{SCHEMA_NAME}.main_details', where=''),
        PostgresDataFrameRead(table=f'{SCHEMA_NAME}.main_items', where=''),
        PostgresDataFrameRead(table=f'{SCHEMA_NAME}.aux_items', where=''),
    ]),
    processor=ProductMappingDo(),
    writer=ProductMapWrite(schema_name=SCHEMA_NAME)
)

if __name__ == "__main__":
    ProductMappingJob.run()