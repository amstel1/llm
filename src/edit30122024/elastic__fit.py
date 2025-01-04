# elastic: fit
import sys
sys.path.append('/home/amstel/llm/src')
from elastic__utils import ElasticsearchManager
from sentence_transformers import SentenceTransformer
import numpy as np
import pandas as pd
from rag.attributes_description_insert import DescriptionMaker
from elastic__config import EMBEDDING_MODEL_NAME, ELASTIC_HOST


if __name__ == "__main__":
    schema_name = "washing_machine"
    es_manager = ElasticsearchManager(es_host=ELASTIC_HOST)
    es_manager.load_embedding_model(model_name=EMBEDDING_MODEL_NAME)
    collection_name = "a_q_index"
    assert collection_name in ("postgres_table_attributes", "q_a_index", "a_q_index", "postgres_table_attributes_reverse")

    data_to_index = []
    # CASE 1
    if collection_name == "q_a_index":
        pass
    #     index_name = f"text_to_sql__{schema_name}_{collection_name}"
    #     question_field = "q"
    #     answer_field = "a"
    #     question_dense_vector_field = "q_dense_vector"
    #     question_sparse_vector_field = "q_sparse_vector"
    #
    #     table_mapping = {
    #         "properties": {
    #             question_field: {"type": "text"},
    #             question_dense_vector_field: {
    #                 "type": "dense_vector",
    #                 "dims": 1024,
    #                 "index": True,
    #                 "similarity": "cosine"
    #             },
    #             question_sparse_vector_field: {
    #                 "type": "rank_features"
    #             },
    #             answer_field: {"type": "text"},
    #         }
    #     }
    #
    #     # fill in
    #
    #     # df = pd.read_excel('/home/amstel/llm/src/text2sql/examples.xlsx', sheet_name='washing_machine')  # cols: user, sql
    #     # df['user'] = df['user'].str.lower()
    #     # for i, row in df.iterrows():
    #     #     data_to_index.append({question_field: row['user'], answer_field: row['sql']})

    # CASE 2
    elif collection_name == "postgres_table_attributes":
        pass
    #     index_name = f"text_to_sql__{schema_name}__{collection_name}"
    #     question_field = "attribute_name_rus"
    #     answer_field = "attribute_name_eng"
    #     question_dense_vector_field = "attribute_name_rus_dense_vector"
    #     question_sparse_vector_field = "attribute_name_rus_sparse_vector"
    #
    #     table_mapping = {
    #         "properties": {
    #             question_field: {"type": "text"},
    #             question_dense_vector_field: {
    #                 "type": "dense_vector",
    #                 "dims": 1024,
    #                 "index": True,
    #                 "similarity": "cosine"
    #             },
    #             question_sparse_vector_field: {
    #                 "type": "rank_features"
    #             },
    #             answer_field: {"type": "text"},
    #             "attribute_type": {"type": "text"},  # additional for postgres_table_attributes
    #         }
    #     }

        # fill in

        # eng_2_rus = DescriptionMaker(schema_name=schema_name).make()
        # data_to_index = []
        # for key, vals in eng_2_rus.items():
        #     eng = key
        #     dtype, rus = vals
        #     data_to_index.append({
        #         question_field: rus,
        #         answer_field: eng,
        #         "attribute_type": dtype,
        #     })

    # CASE 3

    elif collection_name == "a_q_index":
        pass
        index_name = f"sql_to_text__{schema_name}__{collection_name}"
        question_field = "a"
        answer_field = "q"
        question_dense_vector_field = "a_dense_vector"
        question_sparse_vector_field = "a_sparse_vector"

        table_mapping = {
            "properties": {
                question_field: {"type": "text"},
                question_dense_vector_field: {
                    "type": "dense_vector",
                    "dims": 1024,
                    "index": True,
                    "similarity": "cosine"
                },
                question_sparse_vector_field: {
                    "type": "rank_features"
                },
                answer_field: {"type": "text"},
            }
        }

        # fill in
        df = pd.read_excel('/home/amstel/llm/src/text2sql/examples.xlsx', sheet_name='washing_machine')  # cols: user, sql
        df['user'] = df['user'].str.lower()
        for i, row in df.iterrows():
            data_to_index.append({question_field: row['sql'], answer_field: row['user']})

        # CASE 4
    elif collection_name == "postgres_table_attributes_reverse":
        pass
        # index_name = f"sql_to_text__{schema_name}__{collection_name}"
        # question_field = "attribute_name_eng"
        # answer_field = "attribute_name_rus"
        # question_dense_vector_field = "attribute_name_eng_dense_vector"
        # question_sparse_vector_field = "attribute_name_eng_sparse_vector"
        #
        # table_mapping = {
        #     "properties": {
        #         question_field: {"type": "text"},
        #         question_dense_vector_field: {
        #             "type": "dense_vector",
        #             "dims": 1024,
        #             "index": True,
        #             "similarity": "cosine"
        #         },
        #         question_sparse_vector_field: {
        #             "type": "rank_features"
        #         },
        #         answer_field: {"type": "text"},
        #         "attribute_type": {"type": "text"},  # additional for postgres_table_attributes
        #     }
        # }
        #
        # # fill in
        # eng_2_rus = DescriptionMaker(schema_name=schema_name).make()
        # data_to_index = []
        # for key, vals in eng_2_rus.items():
        #     eng = key
        #     dtype, rus = vals
        #     data_to_index.append({
        #         question_field: eng,
        #         answer_field: rus,
        #         "attribute_type": dtype,
        #     })



    es_manager.create_table(index_name=index_name, mapping=table_mapping)
    es_manager.populate_table(
        index_name=index_name,
        text_field=question_field,
        dense_vector_field=question_dense_vector_field,
        sparse_vector_field=question_sparse_vector_field,
        data=data_to_index,
    )

    print("\nData population complete.\n")
    es_manager.close_connection()