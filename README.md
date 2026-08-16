# Impact of Chunk Size and Chunking Strategy on Retrieval Quality in RAG-Based Insurance Risk Evaluation Systems

A research-grade Retrieval-Augmented Generation (RAG) evaluation benchmark built using **LangChain**, **ChromaDB**, **HuggingFace Embeddings** (`BAAI/bge-small-en-v1.5`), **Groq LLM** (`llama-3.1-8b-instant`), and **Streamlit**.

---

## 📌 Project Overview

This project systematically evaluates how document **chunking strategies** and **chunk sizes** impact retrieval accuracy, latency, and answer relevancy in insurance risk evaluation applications.

### Evaluated Strategies:
1. **Fixed-size chunking**: Strict character length partitioning.
2. **Recursive Character Text Splitter**: Hierarchical multi-level delimiter splitting (`\n\n`, `\n`, `.`, ` `).
3. **Semantic Chunking**: Grouping coherent sentence blocks based on semantic boundaries.
4. **Sentence-based Chunking**: Preserving full sentence boundaries up to length limits.
5. **Token-based Chunking**: Partitioning based on tokenizer token counts (`tiktoken`).

### Hyperparameter Grid:
- **Chunk Sizes**: `128`, `256`, `512`, `768`, `1024`
- **Chunk Overlaps**: `0`, `20`, `50`, `100`
- **Top-K Retrieval**: `3`, `5`, `10`
- **Embeddings**: `BAAI/bge-small-en-v1.5`
- **LLM**: `llama-3.1-8b-instant` (Groq API)

---

## 🛠️ Project Structure

```
insurance-rag/
│
├── app.py                     # Modern Streamlit Dashboard
├── requirements.txt           # Dependency requirements
├── config.py                  # Core configuration constants & benchmark dataset
├── README.md                  # Project documentation
├── .env.example               # Environment variables template
│
├── data/                      # PDF Insurance Policy Documents
│   ├── insurance_policies.pdf
│   ├── claim_guidelines.pdf
│   ├── regulations.pdf
│   └── sample_generator.py    # Synthetic PDF generator
│
├── rag/                       # Modular RAG Architecture
│   ├── loader.py              # PDF document loader
│   ├── chunking.py            # 5 Chunking strategies implementation
│   ├── embeddings.py          # HuggingFace BAAI/bge-small-en-v1.5 wrapper
│   ├── vectordb.py            # ChromaDB manager (resets, rebuilds, similarity search)
│   ├── retriever.py           # Top-K retrieval wrapper
│   ├── llm.py                 # Groq llama-3.1-8b-instant LLM integration
│   ├── pipeline.py            # End-to-end RAG pipeline orchestrator
│   └── evaluation.py          # Benchmark metric evaluator
│
├── experiments/               # Research Experiments & Benchmark Results
│   ├── experiment.py          # Automated research grid search runner
│   └── results.csv            # Compiled benchmark evaluation metrics
│
├── outputs/                   # Generated Matplotlib Research Plots
│   ├── chunk_size_vs_accuracy.png
│   ├── chunk_size_vs_latency.png
│   ├── chunk_strategy_comparison.png
│   ├── precision_vs_recall.png
│   └── mrr_comparison.png
│
└── utils/                     # Metrics Engine
    └── metrics.py             # Recall@K, Precision@K, MRR, Context Recall, Faithfulness
```

---

## 🚀 Quick Start Guide

### 1. Installation

Clone or open the repository in **VS Code** and install dependencies:

```bash
pip install -r requirements.txt
```

### 2. Environment Setup

Copy `.env.example` to `.env` and add your Groq API key:

```bash
cp .env.example .env
```

Edit `.env`:
```env
GROQ_API_KEY=gsk_your_groq_api_key_here
```

### 3. Launch Streamlit Application

```bash
streamlit run app.py
```

---

## 🔬 Research & Experiment Mode

To execute an automated grid search across strategies, chunk sizes, overlaps, and Top-K values programmatically:

```bash
python -m experiments.experiment
```

This will run benchmark evaluations, update `experiments/results.csv`, and save all 5 publication-ready Matplotlib plots into `outputs/`:
1. `chunk_size_vs_accuracy.png`: Evaluates chunk size impact on Recall@K and Context Recall.
2. `chunk_size_vs_latency.png`: Measures retrieval latency vs total response time.
3. `chunk_strategy_comparison.png`: Bar plot comparing all 5 chunking techniques across metrics.
4. `precision_vs_recall.png`: Tradeoff scatter plot grouped by strategy and size.
5. `mrr_comparison.png`: Mean Reciprocal Rank breakdown.

---

## 📊 Evaluation Metrics Calculated

- **Recall@K**: Proportion of ground truth keywords retrieved in top-K chunks.
- **Precision@K**: Ratio of relevant chunks in top-K search results.
- **MRR (Mean Reciprocal Rank)**: Reciprocal rank of first relevant chunk.
- **Context Recall**: Cosine similarity between retrieved context and ideal ground truth.
- **Context Precision**: Relevancy score of retrieved context relative to query.
- **Answer Relevancy**: Semantic similarity of LLM answer to input query.
- **Faithfulness**: Proportion of generated answer claims grounded in context.
- **Retrieval Latency**: Vector database query time in seconds.
- **Total Response Time**: Complete retrieval + LLM inference duration.

---

## 🛡️ License

MIT License. Developed for RAG research and insurance risk evaluation benchmarking.
