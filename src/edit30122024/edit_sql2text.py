from elastic__utils import ElasticsearchManager
from elastic__config import ELASTIC_HOST, EMBEDDING_MODEL_NAME
import sql_metadata
import re
from generate_response import complete_chat_sql


def extract_where_attributes(sql_query: str)  -> list[str]:
    """
    :param sql_query: valid sql query
    :return: list of str attributes from WHERE clause
    """
    # Parse the SQL statement
    post_where_list = [x.lower() for x in sql_query[sql_query.lower().find('where'):].split(" ")]
    attributes = sql_metadata.Parser(sql_query).columns_dict.get('where', [])
    # do the same for each keyword that matches an sql column name
    if 'type' in post_where_list and 'type' not in attributes:
        # logger.warning('sql query, where parsing - appending "type"')
        attributes.append('type')
    return attributes

class SqlToText:
    # attribute_name_eng, attribute_type, attribute_rus
    mandatory_fields = [
        ('name', 'text', 'название'),
        ('price', 'real', 'цена'),
        ('rating_value', 'real', 'рейтинг'),
        ('rating_count', 'real', 'количество рейтингов (оценок)'),
        ('review_count', 'real', 'количество отзывов'),
    ]
    mandatory_fields_eng = [x[0] for x in mandatory_fields]
    es = ElasticsearchManager(es_host = ELASTIC_HOST)
    es.load_embedding_model(model_name = EMBEDDING_MODEL_NAME)

    @classmethod
    def replace_equals_with_ilike(cls, query):
        # Regular expression pattern to identify conditions with "="
        # This pattern matches: column_name = 'string_value' or column_name = number
        pattern = re.compile(r"(\b\w+\b)\s*=\s*('[^']*'|\d+)")

        # Function to replace '=' with 'ILIKE' when the value is a string (i.e., enclosed in single quotes)
        def replace_match(match):
            column = match.group(1)
            value = match.group(2)

            if value.startswith("'") and value.endswith("'"):  # Check if it's a string (enclosed in single quotes)
                new_value = value.replace("'","")
                new_value = "'%" + new_value + "%'"
                return f"{column} ILIKE {new_value}"
            else:
                return f"{column} = {value}"  # Keep the original for numbers

        # Replace occurrences based on the pattern and the condition
        result = pattern.sub(replace_match, query)

        return result

    def create_str_description(self, fields: list):
        result = ""
        for field in fields:
            result += f'"{field[0]}" {field[1]}, -- {field[2]}\n'
        return result

    def create_table_description(self, schema_name: str, table_name: str, body: str):
        begin = f"Here is the relevant table info:\ncreate table {schema_name}.{table_name} (\n"
        end = ")\n\n"
        return f"{begin}{body}{end}"

    def create_few_shot_examples(self, qa_pairs: list):
        result = "Here are the examples of correct pairs of Q and SQL :\n"
        for pair in qa_pairs:
            q, a = pair
            result += f"Q: {q.strip()}\nSQL: {a.strip()}\n"
        return result

    def transform(self, user_query: str, schema_name: str, table_name: str,):

        # Step 1. Extract Q&A pairs
        json_examples_retrieved = self.es.search_answers(
            index_name=f'text_to_sql__{schema_name}__q_a_index',
            query_text=user_query.lower(),
            question_text_field='q',
            question_dense_vector_field='q_dense_vector',
            answer_text_field='a',
            search_type="hybrid_rrf",
            k=10,  # IMPORTANT
        )

        assert isinstance(json_examples_retrieved, list)
        examples = []
        answers = []
        for jsn in json_examples_retrieved:
            q = jsn['_source'].get("q")
            a = jsn['_source'].get("a")
            examples.append((q, a))
            answers.append(a)

        where_attributes_few_shots = set()
        for answer in answers:
            extracted_where_attributes = extract_where_attributes(answer)
            where_attributes_few_shots.update(extracted_where_attributes)


        # Step 2. Create table description
        # List[Dict]
        json_attributes_retrieved = self.es.search_answers(
            index_name=f'text_to_sql__{schema_name}__postgres_table_attributes',
            query_text=user_query.lower(),
            question_text_field='attribute_name_rus',
            question_dense_vector_field='attribute_name_rus_dense_vector',
            answer_text_field='attribute_name_eng',
            search_type = "hybrid_rrf",
            k = 100,  # retrieve all
        )

        assert isinstance(json_attributes_retrieved, list)
        fields = []
        for ix, jsn in enumerate(json_attributes_retrieved):
            entity = jsn.get("_source")
            # ix is sequence number of items sorted by relevance
            assert isinstance(entity, dict)
            if entity.get("attribute_name_eng") in SqlToText.mandatory_fields_eng:
                continue
            elif entity.get("attribute_name_eng") in where_attributes_few_shots and \
               entity.get("attribute_name_eng") not in SqlToText.mandatory_fields_eng:
                fields.append((entity.get("attribute_name_eng"), entity.get("attribute_type"), entity.get("attribute_name_rus"), ))
            elif entity.get("attribute_name_eng") not in where_attributes_few_shots and \
               entity.get("attribute_name_eng") not in SqlToText.mandatory_fields_eng and \
               ix <= 3:
                fields.append((entity.get("attribute_name_eng"), entity.get("attribute_type"), entity.get("attribute_name_rus"), ))
        body_mandatory = self.create_str_description(fields=self.mandatory_fields)
        body_nonmandatory = self.create_str_description(fields=fields)
        body = body_mandatory + body_nonmandatory

        table_description = self.create_table_description(schema_name=schema_name, table_name=table_name, body=body)
        few_shots = self.create_few_shot_examples(qa_pairs=examples)

        system_prompt = 'You are a top class business analyst that specializes in translating natural language queries into SQL. Perform the task you are assigned to to the best of your ability. You can use the attributes provided in the table description only. The resulting SQL query must be syntactically valid.'
        user_prompt_pt1 = '\nGiven a Q, create a valid SQL to run. Access only the attributes present in the table definition. Make sure the generated SQL query uses the correct data types.\n\n'
        user_prompt_pt2 = table_description
        user_prompt_pt3 = few_shots
        user_prompt_pt4 = f"\n\nUser query:\nQ: {user_query.strip()}\nSQL:"
        user_prompt = user_prompt_pt1 + user_prompt_pt2 + user_prompt_pt3 + user_prompt_pt4
        assistant_must_start_with = '```sql\n'

        messages_for_completion = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        stop = ['<|eot_id|>', '<|im_end|>', '```', '```\n', ]
        resp = complete_chat_sql(
            message_list=messages_for_completion,
            assistant_prefix=assistant_must_start_with,
            stop=stop,
        )

        return resp

if __name__ == '__main__':
    # user_query = "стиральная машина глубина до 43, загрузка от 6, с рейтингом от 4.8, производитель Korting"
    # user_query = "дешевая стиральная машина"
    # user_query = 'Поможете найти недорогую стиральную машину, которая работает хорошо?'
    # user_query = 'Недорогая стиральная машина с хорошими характеристиками.'
    user_query = "Суть требований пользователя: стиральная машина с хорошим брендом, узкой и вместительной."
    response = SqlToText().transform(schema_name='washing_machine', table_name='washing_machine', user_query=user_query,
                                     # predefined_sql="SELECT * FROM washing_machine.washing_machine WHERE name ILIKE '%%Electrolux%%' and price <= 3000;"
                                     )
    print(response)