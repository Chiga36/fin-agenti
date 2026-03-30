import os
import sys
import pandas as pd
from dotenv import load_dotenv
from datasets import Dataset
from openai import OpenAI

# --- 1. Path Handling ---
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# --- 2. Ragas Modern Imports ---
from ragas import evaluate
from ragas.llms import llm_factory
from langchain_openai import OpenAIEmbeddings, ChatOpenAI # Standard LangChain

# Use the pre-initialized instances to keep the evaluate() check happy
from ragas.metrics import (
    faithfulness, 
    answer_relevancy, 
    context_precision, 
    context_recall
)

import utils 

load_dotenv()

def run_evaluation():
    print("\n📊 [Eval] Initializing RAGAS Evaluation Suite...")
    
    # Initialize the Judge LLM
    openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    evaluator_llm = llm_factory("gpt-4o", client=openai_client)
    
    # 🔑 THE FIX: Use standard LangChain embeddings
    # They naturally have 'embed_query', which stops the NaN error.
    evaluator_embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # 🔧 THE METRICS
    metrics = [
        faithfulness, 
        answer_relevancy, 
        context_precision, 
        context_recall
    ]

    try:
        index = utils.get_financial_index()
        query_engine = index.as_query_engine(similarity_top_k=3)
        print("✅ Index loaded successfully from ./storage")
    except Exception as e:
        print(f"❌ Error loading index: {e}")
        return

    # Golden Test Set (Specific to your NVIDIA 10-K focus)
    # Golden Test Set - Aligned with the 'Legal & Indemnification' context in your storage
    test_questions = [
        {
            "user_input": "Explain the purpose of the trust agreements regarding legal expenses for directors.",
            "reference": "The trust agreements are established to ensure the company can provide indemnification and the advancement of legal expenses for its directors and officers during litigation."
        },
        {
            "user_input": "Does the company mention any specific legal proceedings or litigation details in this section?",
            "reference": "Yes, the context includes specific language regarding legal proceedings, litigation details, and the company's obligations toward indemnifying those involved."
        }
    ]

    results = []
    print(f"🧐 Querying {len(test_questions)} test cases...")

    for item in test_questions:
        print(f"   -> Processing: {item['user_input']}")
        response = query_engine.query(item['user_input'])
        
        # 🔑 Mapping to the 2026 Ragas Schema
        results.append({
            "user_input": item["user_input"],
            "response": str(response.response),
            "retrieved_contexts": [n.node.get_content() for n in response.source_nodes],
            "reference": item["reference"]
        })

    dataset = Dataset.from_list(results)

    print("⚖️  Judging performance with GPT-4o...")
    
    # 🚀 RUN EVALUATION: Pass the LLM and Embeddings directly
    score = evaluate(
        dataset,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_embeddings
    )

    # 📊 Final Result Processing
    df = score.to_pandas()
    
    print("\n" + "="*50)
    print("📈 FINAL PERFORMANCE SCORECARD")
    print("="*50)
    
    # Display the scores cleanly
    cols = ['user_input', 'faithfulness', 'answer_relevancy', 'context_precision']
    available = [c for c in cols if c in df.columns]
    print(df[available]) 
    
    if 'faithfulness' in df.columns:
        print(f"\n🏆 Overall Faithfulness Score: {df['faithfulness'].mean():.2f}")
    if 'answer_relevancy' in df.columns:
        print(f"🎯 Overall Answer Relevancy: {df['answer_relevancy'].mean():.2f}")

    df.to_csv("evaluation_report.csv", index=False)
    print("\n✅ Scientific Report saved to: evaluation_report.csv")

if __name__ == "__main__":
    run_evaluation()