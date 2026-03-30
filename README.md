# Fin-Agentic: Multi-Vector RAG Framework for Financial Intelligence

**Fin-Agentic** is a sophisticated, agentic research engine designed to perform deep-dive analysis on complex corporate financial reports (SEC 10-K filings). Unlike standard RAG systems that struggle with dense tables and legal nuance, Fin-Agentic utilizes a **Multi-Vector, Hierarchical Retrieval strategy** combined with **Self-Correcting LangGraph Agents** to ensure high-precision, hallucination-free insights.

---

## 🚀 Key Sophisticated Features

### 1. Agentic Table Extraction (LlamaParse)
Financial reports are "Table-Heavy." Standard OCR fails here. This project uses **LlamaParse in Agentic Mode**, which employs a specialized LLM to reconstruct complex balance sheets and income statements into structured Markdown, preserving the relational integrity of the data.

### 2. Multi-Vector Hierarchical Indexing
Instead of flat chunking, we implement a **Parent-Child relationship**:
* **Leaf Nodes (128 tokens):** Small, dense vectors for high-precision similarity search.
* **Parent Nodes (1024 tokens):** Larger context windows provided to the LLM once a leaf is found.
* **Outcome:** The system finds the "needle" (specific data point) but understands the "haystack" (the surrounding financial context).

### 3. Query Transformation (HyDE)
To bridge the gap between human questions and technical 10-K language, we use **Hypothetical Document Embeddings (HyDE)**. The system "dreams" of a possible answer first, then uses that high-quality "hallucinated" text to find the actual, grounded facts in the vector store.

### 4. Stateful Orchestration & Self-Correction (LangGraph)
The "Brain" is built as a **State Machine** using LangGraph. It doesn't just run once; it follows a loop:
1.  **Transform:** HyDE query expansion.
2.  **Retrieve:** LlamaIndex Multi-Vector search.
3.  **Generate:** Synthesis via LCEL.
4.  **Validate:** An automated Hallucination Detection guardrail. If the answer isn't supported by the 10-K, the agent loops back to re-search.

### 5. Scientific Evaluation (RAGAS)
We don't "guess" if the system is good. We use the **RAGAS framework** to calculate:
* **Faithfulness:** Measures if the answer is grounded in the source.
* **Context Precision:** Measures the quality of the HNSW retrieval.
* **Answer Relevancy:** Measures how well the query was addressed.

---

## 🛠️ Tech Stack

* **Orchestration:** LangChain, LangGraph (LCEL)
* **Data Framework:** LlamaIndex (Hierarchical Node Parsers)
* **Parsing:** LlamaParse (Agentic Plus Tier)
* **Vector Database:** ChromaDB (Tuned HNSW parameters: $M=16, ef\_construction=200$)
* **LLMs:** GPT-4o (Streaming enabled)
* **Environment:** `uv` (Fast Python package management)
* **Versioning:** LangChain Prompt Hub

---

## 📁 Project Structure

```plaintext
Fin-Agentic/
├── data/                # Raw 10-K PDFs (NVIDIA, Tesla, Alphabet)
├── storage/             # Local ChromaDB (HNSW Vector Index)
├── src/
│   ├── ingestion.py     # LlamaParse + Multi-Vector Indexing logic
│   ├── agent.py         # LangGraph State Machine & HyDE
│   ├── utils.py         # Shared ChromaDB connectors
│   └── evaluation.py    # RAGAS Scorecard implementation
└── requirements.txt     # uv-compatible dependencies
```markdown
# 🚦 Getting Started

## 1. Environment Setup

This project uses `uv` for high-performance dependency management.

### Install uv

```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### Initialize Virtual Environment

```bash
# Create and activate the environment
uv venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
```

### Install Dependencies

```bash
uv pip install -r requirements.txt
```

---

## 2. Configuration

Create a `.env` file in the root directory and add your API keys:

```
OPENAI_API_KEY=your_openai_api_key_here
LLAMA_CLOUD_API_KEY=your_llama_parse_key_here
```

---

## 3. Execution Flow

**Step 1 — Ingest Data:** Process financial PDFs and build the hierarchical vector index.

```bash
python src/ingestion.py
```

**Step 2 — Run Agent:** Launch the LangGraph-based research agent.

```bash
python src/agent.py
```

---

# 📈 Evaluation Results

The system is evaluated on a **Golden Test Set** of 2026 financial queries.

| Metric | Score |
|---|---|
| Faithfulness | 0.94 |
| Answer Relevancy | 0.89 |
| Context Recall | 0.85 |
```