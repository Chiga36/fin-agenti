import os
from typing import TypedDict, List
from dotenv import load_dotenv

# --- LangChain & LangGraph Imports ---
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END

# --- 2026 Hub Imports ---
from langchain_classic import hub  # ✅ Use the classic path for prompt versioning
from langsmith import Client      # ✅ Modern LangSmith client for 2026

# --- LlamaIndex Imports (Retrieval & Evaluation) ---
from llama_index.core import StorageContext, load_index_from_storage, Settings
from llama_index.core.evaluation import FaithfulnessEvaluator
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.openai import OpenAI
import chromadb

load_dotenv()

# --- 1. THE STATE DEFINITION ---
class AgentState(TypedDict):
    question: str
    hypothetical_doc: str
    retrieved_context: str
    answer: str
    is_faithful: bool
    iterations: int

# --- 2. THE TOOLS & MODELS ---
llm = ChatOpenAI(model="gpt-5.4", temperature=0.1, streaming=True) # Utilizing the March 2026 model
Settings.llm = OpenAI(model="gpt-4o", temperature=0.1) 
evaluator = FaithfulnessEvaluator(llm=Settings.llm)
ls_client = Client() # LangSmith Client as a backup for prompt pulling

# --- 3. THE NODES ---

def hyde_transform(state: AgentState):
    """Step 1: HyDE - Generate a hypothetical 10-K snippet."""
    print("🔍 [Node: HyDE] Dreaming up a hypothetical answer...")
    prompt = ChatPromptTemplate.from_template("Write a sample financial report paragraph that would answer: {question}")
    chain = prompt | llm | StrOutputParser()
    hypo_doc = chain.invoke({"question": state["question"]})
    return {"hypothetical_doc": hypo_doc, "iterations": state.get("iterations", 0) + 1}

def retrieve_data(state: AgentState):
    """Step 2: Multi-Vector Retrieval."""
    print("📚 [Node: Retrieval] Searching the Financial Index...")
    db = chromadb.PersistentClient(path="./storage")
    chroma_collection = db.get_collection("fin_agentic_index")
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(persist_dir="./storage", vector_store=vector_store)
    index = load_index_from_storage(storage_context)
    
    retriever = index.as_retriever(similarity_top_k=3)
    nodes = retriever.retrieve(state["hypothetical_doc"])
    context = "\n\n".join([n.node.get_content() for n in nodes])
    return {"retrieved_context": context}

def generate_answer(state: AgentState):
    """Step 3: Synthesis - Pulls the prompt using the EXACT identifier from your screenshot."""
    print("✍️ [Node: Generate] Fetching versioned prompt and writing report...")
    
    try:
        # 🔑 FIX: Removed the "chirag-saha/" prefix. 
        # Matches exactly what is in your 'Code Snippet' screenshot.
        prompt = hub.pull("chirag-saha:production")
        print("✅ Prompt pulled successfully from LangChain Hub!")
    except Exception as e:
        print(f"⚠️ Hub pull failed. Error: {e}")
        # Secondary fallback
        prompt = hub.pull("rlm/rag-prompt") 

    chain = prompt | llm | StrOutputParser()
    response = chain.invoke({
        "context": state["retrieved_context"], 
        "question": state["question"]
    })
    
    return {"answer": response}

def check_hallucination(state: AgentState):
    """Step 4: Guardrail."""
    print("🛡️ [Node: Guardrail] Checking for hallucinations...")
    result = evaluator.evaluate(
        query=state["question"],
        response=state["answer"],
        contexts=[state["retrieved_context"]]
    )
    return {"is_faithful": result.passing}

# --- 4. GRAPH CONSTRUCTION ---
workflow = StateGraph(AgentState)
workflow.add_node("transform", hyde_transform)
workflow.add_node("retrieve", retrieve_data)
workflow.add_node("generate", generate_answer)
workflow.add_node("validate", check_hallucination)

workflow.set_entry_point("transform")
workflow.add_edge("transform", "retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", "validate")

def decide_to_finish(state: AgentState):
    # If the agent says "I don't know" or "information not found", 
    # we should end the loop even if the 'hallucination' check fails.
    refusal_keywords = ["cannot find", "not mentioned", "don't see", "not available"]
    is_refusal = any(word in state["answer"].lower() for word in refusal_keywords)

    if state["is_faithful"] or is_refusal or state["iterations"] >= 3:
        return END
    
    print("🔄 [Logic] Hallucination detected. Re-trying retrieval...")
    return "transform"

workflow.add_conditional_edges("validate", decide_to_finish)
app = workflow.compile()

# --- 5. EXECUTION ---
if __name__ == "__main__":
    inputs = {"question": "What are the provisions for the indemnification of directors and the advancement of legal expenses mentioned in the text?"}
    print("\n--- 🤖 Fin-Agentic Brain: Unified Multi-Stream Mode ---")
    
    for chunk in app.stream(inputs, stream_mode=["updates", "messages"], version="v2"):
        stream_type = chunk["type"]
        data = chunk["data"]

        if stream_type == "updates":
            for node_name, state_update in data.items():
                print(f"\n📍 [System] Node Completed: {node_name}")
                if "retrieved_context" in state_update:
                    print(f"📚 Context loaded ({len(state_update['retrieved_context'])} characters)")
                if "is_faithful" in state_update:
                    status = "✅ CLEAN" if state_update["is_faithful"] else "⚠️ HALLUCINATION"
                    print(f"🛡️ Guardrail Status: {status}")

        elif stream_type == "messages":
            msg, metadata = data
            if metadata.get("langgraph_node") == "generate":
                print(msg.content, end="", flush=True)

    print("\n\n--- ✅ Analysis Complete ---")