# Chatbot Operations Guide

## Table of Contents
- [Introduction](#introduction)
- [Installing the Milvus Database](#installation)
- [Guide for the Operations Team](#operation)
- [Calling the Backend Functions](#functionmethod)
- [Class Reference](#functiondescription)

<a name="introduction"></a>
## Introduction

This chatbot answers customer questions using your organization's own documents. You provide a knowledge base, the system searches it for the passages relevant to each question, and a language model turns those passages into a readable answer.

A typical use is a customer-service bot on a company website that answers from the company's existing knowledge. Chatbots are an important direction for our services, and the same approach can be extended to many other scenarios.

### How it works

1. **Prepare:** Documents are split into chunks, converted into embeddings (vectors), and stored in a Milvus vector database.
2. **Retrieve:** A user's question is embedded and used to search the database for relevant context.
3. **Answer:** An Ollama language model generates a response from that context and the question.

### What you need

In addition to the program itself, you need a knowledge base suited to your own needs. The chatbot searches these documents and bases its answers on them. See [Guide for the Operations Team](#operation) for the document requirements.

### Who should read this

- **Installers:** [Installing the Milvus Database](#installation)
- **Operations team:** [Guide for the Operations Team](#operation)
- **Developers:** [Calling the Backend Functions](#functionmethod) and [Class Reference](#functiondescription)

<a name="installation"></a>
## Installing the Milvus Database

### System requirements
- Docker must be installed on the system that will run Milvus.
- Milvus requires at least 8 GB of memory.
- The Milvus database must be installed before you run the chatbot.

[Docker installation link (Milvus getting-started article)](https://milvus.io/blog/how-to-get-started-with-milvus.md)

<a name="operation"></a>
## Guide for the Operations Team

The documents in the knowledge base (corpus) must meet these requirements:

- The text must be readable by Microsoft Word.
- The content should be complete, natural-language text, not fragments or heading-like phrases.

Once your files are ready, place them directly in the `Data` folder. The AI can then use them for learning.

<a name="functionmethod"></a>
## Calling the Backend Functions

Instantiate the following classes before calling the backend:

```python
# instantiate an DB manager.
my_db_manager = MilvusDB()
my_db_manager.create_collection(COLLECTION_NAME)  # pass a collection name
my_db_manager.collection.load()

# instantiate an embedder.
my_embedder = SemanticEmbedder()

# instantiate a chat manager.
my_chat_manager = ChatManager(my_db_manager, my_embedder)  # pass the two instances
```

After creating the database, if you need to write data into it, call the following:

```python
if is_required_to_write:
    my_writer = VectorWriter(FILE, my_db_manager, my_embedder)
    my_writer.write_into_db()
```

To answer a user's question, pass it to the chatbot as follows:

```python
# generate answer from user question
my_chat_manager.set_query(USER_QUESTION)
my_chat_manager.find_context()
answer = my_chat_manager.get_answer()
```

<a name="functiondescription"></a>
## Class Reference

### `MilvusDB`

| Method | Description |
|---|---|
| `connect()` | Connects to the database. Called within `__init__()`. On success, `self.is_connected` is set to `True`. |
| `disconnect()` | Closes the connection. |
| `create_collection()` | Takes a `collection_name` for the Milvus vector store. Creates the collection if it does not exist; otherwise connects to the existing one. |
| `insert_vectors()` | Inserts text and embeddings into the database. |
| `search_vector()` | Searches the database using the embedded vector of the user's question. Returns the results as `List[Tuple[int, str]]`. |

### `SemanticEmbedder`

| Method | Description |
|---|---|
| `embed_chunks()` | Takes a list of documents and embeds them. |
| `embed_query()` | Takes the user's question, in list form, and embeds it. |

### `VectorWriter`

| Method | Description |
|---|---|
| `write_into_db()` | Splits the input file into chunks, converts them into vectors with the embedder, and inserts them into the vector database. |

### `ChatManager`

| Method | Description |
|---|---|
| `set_query()` | Sets the user query. |
| `find_context()` | Searches the vector database for the query and returns the results as a list of strings, forming the context. |
| `get_answer()` | Uses an Ollama language model to generate a human-readable answer from the context and the user query. |