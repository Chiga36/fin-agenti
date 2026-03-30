import os
from dotenv import load_dotenv

# --- LlamaCloud & Parsing Imports ---
from llama_parse import LlamaParse
from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex, Settings

# --- Node & Strategy Imports ---
# Added 'get_root_nodes' to fix the previous NameError
from llama_index.core.node_parser import (
    HierarchicalNodeParser, 
    get_leaf_nodes, 
    get_root_nodes
)
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

# --- Vector DB (Chroma) ---
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

# 1. Initialize environment variables
load_dotenv()

def run_ingestion():
    # 2. Configure Global Model Settings
    # Using text-embedding-3-small for cost-efficiency with high-dimensional precision
    Settings.llm = OpenAI(model="gpt-4o", temperature=0.1)
    Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")

    print("🚀 Step 1: Initializing LlamaParse (Agentic Mode)...")
    # Updated: Using 'user_prompt' to avoid deprecation warnings
    parser = LlamaParse(
        api_key=os.getenv("LLAMA_CLOUD_API_KEY"),
        result_type="markdown", 
        verbose=True,
        language="en",
        num_workers=4,
        user_prompt=(
            "You are parsing a financial 10-K report. "
            "Extract all tables with high precision. "
            "If you see a chart or image, describe its data and trends in detail."
        )
    )

    print("📄 Step 2: Loading and Parsing PDFs from ./data...")
    file_extractor = {".pdf": parser}
    reader = SimpleDirectoryReader(input_dir="./data", file_extractor=file_extractor)
    documents = reader.load_data()

    print("🧠 Step 3: Creating Hierarchical Multi-Vector Nodes...")
    # HierarchicalNodeParser creates the 'Parent-Child' structure
    node_parser = HierarchicalNodeParser.from_defaults(
        chunk_sizes=[2048, 512, 128] # [Root, Mid, Leaf]
    )
    all_nodes = node_parser.get_nodes_from_documents(documents)
    
    # Identify the specific node types for the Multi-Vector strategy
    leaf_nodes = get_leaf_nodes(all_nodes)  # Small chunks for search (Math)
    base_nodes = get_root_nodes(all_nodes)  # Large chunks for context (The 'base' or 'parent')
    
    print(f"📊 Identified {len(leaf_nodes)} leaf nodes and {len(base_nodes)} root nodes.")

    print(f"💾 Step 4: Configuring Persistent ChromaDB...")
    db = chromadb.PersistentClient(path="./storage")
    
    chroma_collection = db.get_or_create_collection(
        name="fin_agentic_index",
        metadata={
            "hnsw:space": "cosine", 
            "hnsw:construction_ef": 200, 
            "hnsw:M": 16
        }
    )

    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    print("🏗️ Step 5: Building and Storing the Index...")
    
    # 1. Add the PARENT (base) nodes to the docstore (The Catalog/Map)
    # This is critical so the agent can 'up-scale' from a leaf to a full page.
    storage_context.docstore.add_documents(base_nodes)

    # 2. Create the index using only the LEAF nodes (The Searchable vectors)
    index = VectorStoreIndex(
        leaf_nodes, 
        storage_context=storage_context,
        show_progress=True
    )

    # 3. 🔥 CRITICAL: Physically write docstore.json and index_store.json to the storage folder
    # This fixes the 'FileNotFoundError' in your agent.py
    index.storage_context.persist(persist_dir="./storage")
    
    print("✅ Success! Your Multi-Vector Research Brain is now live in ./storage")

if __name__ == "__main__":
    run_ingestion()