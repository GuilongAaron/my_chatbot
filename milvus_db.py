# milvus_db.py
from typing import Iterable, Dict, List, Tuple
from langchain.schema import Document
from torch import Tensor
from pymilvus import (
    connections, Collection, FieldSchema, CollectionSchema, DataType, utility,
    IndexType, AnnSearchRequest, RRFRanker, WeightedRanker
)
from pymilvus.exceptions import MilvusException


class MilvusDB:

    class Fields:
        def __init__(self, embedding_dim=1024, max_length=65535):
            self.fields = [
                # Use auto generated id as primary key
                FieldSchema(name="id", dtype=DataType.INT64,
                            is_primary=True, auto_id=True, max_length=100),
                FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),
                FieldSchema(name="dense_vector", dtype=DataType.FLOAT_VECTOR,
                            dim=embedding_dim),
                FieldSchema(name="chunk", dtype=DataType.VARCHAR, max_length=max_length),
                FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=max_length)
            ]
            self.output_fields = ["id", "source", "chunk"]

    class IndexParams:
        def __init__(self, max_number_graphs_per_layer: int = 16):
            self.index_params = dict({
                'M': max_number_graphs_per_layer,
                "efConstruction": max_number_graphs_per_layer * 2})

    def __init__(self, host='localhost', port='19530'):
        self.host = host
        self.port = port
        self.is_connected = False
        self.collection = None
        self.index_params = self.IndexParams()
        self.fields = self.Fields()
        self.connect()

    def connect(self):
        if not self.is_connected:
            try:
                connections.connect(alias="default", host=self.host, port=self.port)
                self.is_connected = True
                print("Successfully connected to Milvus.")
            except MilvusException as e:
                print(f"Failed to connect to Milvus: {e}")
                self.is_connected = False

    def disconnect(self):
        if self.is_connected:
            try:
                connections.disconnect(alias="default")
                self.is_connected = False
                print("Successfully disconnected from Milvus.")
            except MilvusException as e:
                print(f"Failed to disconnect from Milvus: {e}")

    def create_collection(self, collection_name, is_erasing_db=False):
        if not self.is_connected:
            print("Not connected to Milvus.")
            return

        if utility.has_collection(collection_name):
            print(f"Collection '{collection_name}' already exists.")
            if is_erasing_db:
                utility.drop_collection(collection_name)
                print(f"Collection `{collection_name}` successfully dropped.")
            self.collection = Collection(name=collection_name)
            print(f"Connected to existing Collection `{collection_name}`.")
            return

        try:
            schema = CollectionSchema(fields=self.fields.fields, description="Vector collection")
            self.collection = Collection(name=collection_name, schema=schema)
            print(f"Collection '{collection_name}' created successfully.")

        except MilvusException as e:
            print(f"Failed to create collection: {e}")

    def insert_vectors(self, docs_split: List[Document], embeddings: Dict[str, Tensor]):
        """
        :param docs_split: a list of langchain type documents. it should contain doc.page_content.
        :param embeddings: should contain embeddings["sparse"] and embeddings["dense"]
        """

        if not self.is_connected:
            print("Not connected to Milvus.")

        try:
            dict_list = []
            for chunk, sparse, dense in zip(docs_split, embeddings["sparse"], embeddings["dense"]):
                # Assemble embedding vector, original text chunk, metadata.
                chunk_dict = {
                    'chunk': chunk.page_content,
                    'source': chunk.metadata.get('source', ""),
                    'sparse_vector': sparse,
                    'dense_vector': dense
                }
                dict_list.append(chunk_dict)

            self.collection.insert(dict_list)
            self.collection.flush()  # wait 10 seconds timeout.
            print("Data inserted successfully.")

        except MilvusException as e:
            print(f"Failed to insert vectors: {e}")

    def create_index(self):
        if not self.is_connected:
            print("Not connected to Milvus.")

        try:
            sparse_index = {"index_type": "SPARSE_INVERTED_INDEX", "metric_type": "IP"}
            dense_index = {"index_type": "HNSW", "metric_type": "COSINE", "params": self.index_params.index_params}
            self.collection.create_index("sparse_vector", sparse_index)
            self.collection.create_index("dense_vector", dense_index)
            print("Index created successfully.")
        except MilvusException as e:
            print(f"Failed to create index: {e}")

    def search_vectors(self, query_embeddings: Dict[str, Tensor], top_k=3) -> List[Tuple[int, str]]:
        if not self.is_connected:
            print("Not connected to Milvus.")
            return []

        try:
            search_params = dict({
                # Re-use index param for num_candidate_nearest_neighbors.
                "ef": self.index_params.index_params["efConstruction"]
            })
            # Prepare the search requests for both vector fields
            sparse_search_params = {"metric_type": "IP"}
            sparse_req = AnnSearchRequest(
                query_embeddings["sparse"],
                "sparse_vector", sparse_search_params, limit=top_k)

            dense_search_params = {"metric_type": "COSINE"}
            dense_search_params.update(search_params)
            dense_req = AnnSearchRequest(
                query_embeddings["dense"],
                "dense_vector", dense_search_params, limit=top_k)
            # Define output fields to return.

            # self.collection.load()
            results = self.collection.hybrid_search([sparse_req, dense_req], rerank=RRFRanker(), limit=top_k,
                                                    output_fields=self.fields.output_fields)
            print("Search completed successfully.")
            results = results[0]

            metadata_fields = [f for f in self.fields.output_fields if f != 'chunk']

            # Assemble retrieved ids, distances, contexts, sources, and metadata.
            ids = []
            distances = []
            contexts = []
            sources = []
            metas = []
            for i in range(len(results)):
                # print(f"Retrieved result #{results[i].id}")
                ids.append(results[i].id)
                # print(f"distance = {results[i].distance}")
                distances.append(results[i].distance)
                # print(f"Context: {results[i].entity.chunk[:150]}")
                contexts.append(results[i].entity.chunk)
                for j in metadata_fields:
                    if hasattr(results[i].entity, j):
                        meta_dict = {j: getattr(results[i].entity, j)}
                        metas.append(meta_dict)
                        if j == "source":
                            # print(f"{j}: {getattr(results[i].entity, j)}")
                            sources.append(getattr(results[i].entity, j))

            # Keep results in a list of tuples.
            # formatted_results = list(zip(ids, distances, contexts, sources, metas))
            formatted_results = list(zip(ids, contexts))
            return formatted_results

        except MilvusException as e:
            print(f"Failed to search vectors: {e}")
            return []
