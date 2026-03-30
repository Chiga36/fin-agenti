import os
import chromadb
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext, load_index_from_storage

def get_financial_index(storage_path="./storage", collection_name="fin_agentic_index"):
    """
    Utility function to load our Multi-Vector index from local storage.
    Used by agent.py to 'reach into' the brain we built in ingestion.py.
    """
    # 1. Connect to the existing ChromaDB
    db = chromadb.PersistentClient(path=storage_path)
    
    # 2. Grab our specific collection
    chroma_collection = db.get_or_create_collection(collection_name)
    
    # 3. Wrap it in LlamaIndex structures
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(
        vector_store=vector_store,
        persist_dir="./storage" 
    )
    
    # 4. Load the index into memory
    index = load_index_from_storage(storage_context)
    return index

def format_context(nodes):
    """Formats retrieved LlamaIndex nodes into a single string for LangChain."""
    return "\n\n".join([n.node.get_content() for n in nodes])