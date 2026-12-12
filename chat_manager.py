# chat_manager.py
from typing import List
from semantic_embedder import SemanticEmbedder
from milvus_db import MilvusDB
import ollama


class ChatManager:

    def __init__(self, my_db_manager: MilvusDB, my_embedder: SemanticEmbedder, query: List[str] = None):
        self.db_manager = my_db_manager
        self.embedder = my_embedder
        self.query = query
        self.context = None
        self.answer = None

    def set_query(self, new_query: List[str] = None):

        self.query = new_query

    def find_context(self):

        # embedding the query
        query_embeddings = self.embedder.embed_query(self.query)

        # search the query in db
        results = self.db_manager.search_vectors(query_embeddings)
        if results:
            contexts_combined = [result[1] + "\n" for result in results]
            self.context = " ".join(contexts_combined)
            print(f"results found in the vector database.")
        else:
            print(f"results not found in the vector database.")

    def get_answer(self):

        # call ollama API to find the answer
        system_prompt = f"""Given the provided context, your task is to 
        understand the content and accurately answer the question based 
        on the information available in the context.  
        Provide a complete, clear, concise, relevant response in fewer
        than 3 sentences. Cite the unique sources if available.
        Context: {self.context}
        """
        print(f"response is generating by LLM.")
        response = ollama.chat(
            messages=[
                {"role": "system", "content": system_prompt, },
                {"role": "user", "content": f"question: {self.query}", }
            ],
            # model='llama3',
            model='qwen:4b',
        )

        print(f"response generated successfully.")
        self.answer = response['message']['content'].replace('\n', ' ')
        return self.answer
