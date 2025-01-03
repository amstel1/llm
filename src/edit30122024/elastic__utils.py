# elastic: utils
from elasticsearch import Elasticsearch
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer


class ElasticsearchManager:
    def __init__(self, es_host="http://localhost:9200"):
        self.es_host = es_host
        self.es = Elasticsearch(hosts=[self.es_host])
        self.embedding_model = None

        if not self.es.ping():
            raise ConnectionError(f"Failed to connect to Elasticsearch at {self.es_host}")
        print(f"Successfully connected to Elasticsearch at {self.es_host}")

    def load_embedding_model(self, model_name="all-mpnet-base-v2"):
        """Loads the sentence transformer embedding model."""
        self.embedding_model = SentenceTransformer(model_name)
        print(f"Embedding model '{model_name}' loaded.")

    def create_table(self, index_name, mapping):
        """Creates a table (with specified mapping) within a schema."""
        if not self.es.indices.exists(index=index_name):
            self.es.indices.create(index=index_name, mappings=mapping)
            print(f"Index '{index_name}' created")
        else:
            print(f"Index '{index_name}' already exists.")

    def generate_dense_embedding(self, text: str) -> List[float]:
        """Generates the dense embedding for the given text."""
        text = text.lower()
        if self.embedding_model is None:
            raise ValueError("Embedding model not loaded. Call load_embedding_model() first.")
        return self.embedding_model.encode(text).tolist()

    def generate_sparse_vector(self, text: str) -> Dict[str, int]:
        """
        Generates a simple sparse vector representation (e.g., term frequencies).
        For more sophisticated sparse vectors, consider using libraries like scikit-learn's TfidfVectorizer
        or dedicated sparse embedding techniques.
        """
        text = text.lower()
        words = text.split()
        sparse_vector = {}
        for word in words:
            sparse_vector[word] = sparse_vector.get(word, 0) + 1
        return sparse_vector

    def populate_table(self, index_name: str, text_field: str, dense_vector_field: str, sparse_vector_field: str, data: List[Dict[str, Any]]):
        """Populates the table with data, generating embeddings.

        Args:
            index_name (str): Name of the index (table) to populate.
            text_field (str): Name of the field containing the text to embed.
            dense_vector_field (str): Name of the dense vector field.
            sparse_vector_field (str): Name of the sparse vector field.
            data (list): List of dictionaries, each representing a document.
        """
        if self.embedding_model is None:
            raise ValueError("Embedding model not loaded. Call load_embedding_model() first.")

        for document in data:
            if text_field not in document:
                print(f"Warning: '{text_field}' not found in document: {document}")
                continue

            text_chunk = document[text_field]
            dense_embedding = self.generate_dense_embedding(text_chunk)
            sparse_vector = self.generate_sparse_vector(text_chunk.replace('.',','))  # rating 4.7 -> 4,7

            doc_to_index = document.copy()  # Avoid modifying the original data
            doc_to_index[dense_vector_field] = dense_embedding
            doc_to_index[sparse_vector_field] = sparse_vector

            self.es.index(index=index_name, document=doc_to_index)
            print(f"Document added to '{index_name}' with text from '{text_field}': '{text_chunk[:50]}...'")

    def clear_index_contents(self, index_name):
        """
        Removes all documents from an Elasticsearch index.

        Args:
            index_name (str): The name of the index to clear.

        Returns:
            dict: The response from the Elasticsearch _delete_by_query API.
        """
        try:
            response = self.es.delete_by_query(
                index=index_name,
                body={"query": {"match_all": {}}}
            )
            print(f"Successfully cleared contents of index '{index_name}'.")
            print(response)
            return response
        except Exception as e:
            print(f"Error clearing contents of index '{index_name}': {e}")
            return None

    def dense_search(self, index_name: str, query_vector: List[float], dense_vector_field: str, k: int = 10) -> Dict:
        """Performs approximate nearest neighbor (ANN) search."""
        res = self.es.search(
            index=index_name,
            knn={
                "field": dense_vector_field,
                "query_vector": query_vector,
                "k": k,
                "num_candidates": 100  # Adjust as needed
            }
        )
        return res

    def sparse_search(self, index_name: str, query_text: str, search_fields: List[str], k: int = 10) -> Dict:
        """Performs sparse keyword search using BM25."""
        res = self.es.search(
            index=index_name,
            query={
                "multi_match": {
                    "query": query_text,
                    "fields": search_fields,
                },
            },
            size=k
        )
        return res

    def hybrid_search_rrf(self, index_name: str, query_text: str, query_vector: List[float], text_field: str, dense_vector_field: str, k: int = 10, rrf_rank_constant: int = 60) -> List[Dict]:
        """Performs hybrid search using Reciprocal Rank Fusion (RRF)."""
        dense_results = self.dense_search(index_name, query_vector, dense_vector_field, k=k)['hits']['hits']
        sparse_results = self.sparse_search(index_name, query_text, [text_field], k=k)['hits']['hits']

        ranked_results = {}

        # Rank dense results
        for i, hit in enumerate(dense_results):
            doc_id = hit['_id']
            ranked_results[doc_id] = ranked_results.get(doc_id, 0) + 1 / (rrf_rank_constant + (i + 1))

        # Rank sparse results
        for i, hit in enumerate(sparse_results):
            doc_id = hit['_id']
            ranked_results[doc_id] = ranked_results.get(doc_id, 0) + 1 / (rrf_rank_constant + (i + 1))

        # Sort by combined rank
        sorted_results = sorted(ranked_results.items(), key=lambda item: item[1], reverse=True)

        # Fetch full documents based on sorted IDs

        final_results = []
        for doc_id, _ in sorted_results[:k]:
            res = [x for x in dense_results if x['_id'] == doc_id]
            if not res:
                res = [x for x in sparse_results if x['_id'] == doc_id]
            res[0]['_score'] = ranked_results[doc_id]
            final_results.extend(res)

        return final_results

    def hybrid_search_weighted(
            self,
            index_name: str,
            query_text: str,
            query_vector: List[float],
            text_field: str,
            dense_vector_field: str,
            weight_dense: float = 0.8,
            weight_sparse: float = 0.2,
            k: int = 10) -> List[Dict]:
        """Performs hybrid search with weighted scores by combining results from dense and sparse searches."""
        # Perform dense search
        dense_results_raw = self.dense_search(index_name, query_vector, dense_vector_field, k=k)
        dense_results = {hit['_id']: hit['_score'] for hit in dense_results_raw['hits']['hits']}

        # Perform sparse search
        sparse_results_raw = self.sparse_search(index_name, query_text, [text_field], k=k)
        sparse_results = {hit['_id']: hit['_score'] for hit in sparse_results_raw['hits']['hits']}

        # Combine and weigh scores
        combined_scores = {}
        for doc_id, score in dense_results.items():
            combined_scores[doc_id] = combined_scores.get(doc_id, 0) + weight_dense * score
        for doc_id, score in sparse_results.items():
            combined_scores[doc_id] = combined_scores.get(doc_id, 0) + weight_sparse * score

        # Rank combined results
        ranked_results = sorted(combined_scores.items(), key=lambda item: item[1], reverse=True)

        # Fetch and format top-k results
        final_results = []
        for doc_id, combined_score in ranked_results[:k]:
            # Fetch the full document source (you might optimize this if needed)
            res = self.es.get(index=index_name, id=doc_id)
            if res['found']:
                final_result = res['_source'].copy()
                final_result['_score'] = combined_score
                final_results.append(final_result)

        return final_results

    def search_answers(self, index_name: str, query_text: str, question_text_field: str, question_dense_vector_field: str, answer_text_field: str, search_type: str = "hybrid_rrf", k: int = 10) -> List[Dict]:
        """Performs search to retrieve top-n most similar answers for a given question.

        Args:
            index_name (str): Name of the index containing questions and answers.
            query_text (str): The input question text.
            question_text_field (str): Field name for the question text in the index.
            question_dense_vector_field (str): Field name for the dense vector of the question.
            answer_text_field (str): Field name for the answer text in the index.
            search_type (str): Type of search to perform ('dense', 'sparse', 'hybrid_rrf', 'hybrid_weighted').
            k (int): Number of top answers to retrieve.

        Returns:
            List[Dict]: List of dictionaries, where each dictionary contains the question and answer of the top-n most similar documents.
        """
        query_embedding = self.generate_dense_embedding(query_text)
        results = []

        if search_type == "dense":
            search_results_raw = self.dense_search(index_name, query_embedding, question_dense_vector_field, k=k)['hits']['hits']
            # for hit in search_results:
            #     results.append({
            #         question_text_field: hit['_source'][question_text_field],
            #         answer_text_field: hit['_source'][answer_text_field],
            #         'score': hit['_score'],
            #     })
        elif search_type == "sparse":
            search_results_raw = self.sparse_search(index_name, query_text, [question_text_field])['hits']['hits']
            # for hit in search_results:
            #     results.append({
            #         question_text_field: hit['_source'][question_text_field],
            #         answer_text_field: hit['_source'][answer_text_field],
            #         'score': hit['_score'],
            #     })
        elif search_type == "hybrid_rrf":
            search_results_raw = self.hybrid_search_rrf(index_name, query_text, query_embedding, question_text_field, question_dense_vector_field, k=k,)
            # for doc in search_results_raw:
            #     results.append({
            #         question_text_field: doc['_source'][question_text_field],
            #         answer_text_field: doc['_source'][answer_text_field],
            #         'score': doc['_score'],
            #     })
        elif search_type == "hybrid_weighted":
            search_results_raw = self.hybrid_search_weighted(index_name, query_text, query_embedding, question_text_field, question_dense_vector_field, k=k)
            # for hit in search_results:
            #     results.append({
            #         question_text_field: hit['_source'][question_text_field],
            #         answer_text_field: hit['_source'][answer_text_field],
            #         'score': hit['_score'],
            #     })
        else:
            raise ValueError(f"Invalid search_type: {search_type}. Must be 'dense', 'sparse', 'hybrid_rrf', or 'hybrid_weighted'.")

        return search_results_raw

    def close_connection(self):
        """Closes the Elasticsearch connection."""
        print("Elasticsearch connection managed by the client.")