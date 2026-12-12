# vector_writer.py

from langchain_community.document_loaders import UnstructuredWordDocumentLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from semantic_embedder import SemanticEmbedder
from milvus_db import MilvusDB


class VectorWriter:

    class SplittingParams:
        def __init__(self, chunk_size=110, chunk_overlap=10):
            self.splitting_params = {
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "length_function": len,
                "is_separator_regex": False
            }

    def __init__(self, file: str, my_db_manager: MilvusDB, my_embedder: SemanticEmbedder):
        """
        :param file:
        :param my_db_manager:
        :param my_embedder:
        """
        self.file = file
        self.db_manager = my_db_manager
        self.embedder = my_embedder
        self.splitter_params = self.SplittingParams()

    def write_into_db(self):

        # load files and chunking
        loader = UnstructuredWordDocumentLoader(self.file, mode="single", strategy="fast")
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(
            # Set a small chunk size, just to show.
            **self.splitter_params.splitting_params
        )
        docs_split = text_splitter.create_documents([docs[0].page_content])  #

        # use embedder to create vectors.
        embeddings = self.embedder.embed_chunks(docs_split)  # embeddings

        # insert into milvus db
        self.db_manager.insert_vectors(docs_split, embeddings)
        self.db_manager.create_index()
        self.db_manager.collection.load()
