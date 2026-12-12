# semantic_embedder.py

import torch
from torch import Tensor
from typing import List, Dict
from typing import Iterable
from langchain.schema import Document
from pymilvus.model.hybrid import BGEM3EmbeddingFunction


class SemanticEmbedder:
    def __init__(self):
        self.device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')
        self.embedding_model = BGEM3EmbeddingFunction(model_name='BAAI/bge-m3', use_fp16=False, device=self.device)
        self.embedding_dim = self.embedding_model.dim['dense']

    def embed_chunks(self, chunks: List[Document]) -> Dict[str, Tensor]:

        list_of_strings = [doc.page_content for doc in chunks if hasattr(doc, 'page_content')]
        embeddings = self.embedding_model(list_of_strings)

        return embeddings

    def embed_query(self, question: List[str]) -> Dict[str, Tensor]:

        query_embeddings = self.embedding_model(question)

        return query_embeddings
