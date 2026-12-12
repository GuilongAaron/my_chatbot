import sys, os
from chat_manager import ChatManager
from vector_writer import VectorWriter
from milvus_db import MilvusDB
from semantic_embedder import SemanticEmbedder

PRJ_PATH = os.getcwd()
FILE = os.path.join(PRJ_PATH, "data", "company_introduction_0603.docx")
USER_QUESTION = [
                 "会社の電話番号は、何ですか。"
                 # , "会社の履歴は、少しご紹介くれない。"
                 ]
is_required_to_write = False  # set True only when adding new info.
COLLECTION_NAME = "Hoso_service"
is_erasing_db = False  # set True only when create a completely new database.


def main():

    # (TO DO in the future)initialize should include
    # - create and keep the status as connected. --> maintain a db_manager in main.
    my_db_manager = MilvusDB()
    my_db_manager.create_collection(COLLECTION_NAME, is_erasing_db=is_erasing_db)
    my_db_manager.collection.load()
    # - load embedding model, for any communication --> maintain a semantic_embedder in main.
    my_embedder = SemanticEmbedder()
    print(f"two models have been loaded.")
    # - load LLM.  --> load LLM into cuda.??. currently not available.

    # when required to write into database.
    if is_required_to_write:
        my_writer = VectorWriter(FILE, my_db_manager, my_embedder)
        my_writer.write_into_db()

    my_chat_manager = ChatManager(my_db_manager, my_embedder)

    # everytime run below.
    my_chat_manager.set_query(USER_QUESTION)
    my_chat_manager.find_context()
    answer = my_chat_manager.get_answer()

    print(f"your question in {USER_QUESTION} has got below answer from chatbot\n{answer}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
