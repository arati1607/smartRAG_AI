# smartRAG_AI
Smart pdf document summarization and answering user queries using RAG


# Local Hybrid RAG & Automated Evaluation System

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Persistent-orange)
![Ollama](https://img.shields.io/badge/Ollama-Llama_3.2-black)
![RAGAS](https://img.shields.io/badge/Eval-RAGAS_%7C_TruLens-blue)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)

An offline, privacy-safe Retrieval-Augmented Generation (RAG) application for querying internal PDF, DOCX, and TXT documentation without sending sensitive data to external LLM APIs. Built with **Hybrid Search (ChromaDB dense vectors + BM25 sparse keyword search)**, **Reciprocal Rank Fusion (RRF)**, **Cross-Encoder re-ranking**, **metadata-based access filtering**, and automated evaluation using **RAGAS** and **TruLens**.

---

## Why This Project Exists

Standard single-vector RAG demos often fail on enterprise documents for three practical reasons:

1. **Data Privacy:** Proprietary policies and internal reports cannot leave local or private infrastructure via third-party LLM APIs.
2. **Exact-Term Misses:** Dense embeddings alone match concepts well, but frequently miss exact policy IDs, error codes, acronyms, and product numbers.
3. **Noisy Context & Blind Changes:** Without re-ranking and automated evaluation, changing chunk sizes or overlap silently degrades answer accuracy or introduces hallucinations.

This pipeline addresses all three using local **Ollama (`llama3.2:3b`)** inference, hybrid retrieval, two-stage re-ranking, and systematic chunking hyperparameter tuning measured by automated evaluation metrics.

---

## Architecture

```text
Phase 1: Ingestion Pipeline (POST /ingest)
───────────────────────────────────────────────────────────────────────────────
PDF / DOCX / TXT
   │
   ▼
Text & Table Extraction (PyPDFLoader + pdfplumber)
   │
   ▼
Layout-Aware / Recursive Chunking (with Overlap + Header/Role Metadata)
   │
   ├──► Dense Embeddings (all-MiniLM-L6-v2, 384-dim) ──► ChromaDB (HNSW, Persistent)
   │
   └──► Tokenized Chunks ──────────────────────────────► BM25 Keyword Index


Phase 2: Query Pipeline (POST /ask)
───────────────────────────────────────────────────────────────────────────────
User Query + Role/Department Metadata
   │
   ├──► ChromaDB Dense Search (with metadata `where` filter) ──┐
   │                                                            ├──► RRF Merge (Top 15–20)
   └──► BM25 Sparse Keyword Search (filtered candidates) ───────┘
                                                                │
                                                                ▼
                                        Cross-Encoder Re-ranker (ms-marco-MiniLM-L-6-v2)
                                                                │
                                                                ▼
                                        Top-4 Chunks + Strict System Prompt (~1,000–1,400 tokens)
                                                                │
                                                                ▼
                                        Local LLM Inference via Ollama (llama3.2:3b)
                                                                │
                                                                ▼
                                        JSON Response (Answer + Source Metadata)
                                                                │
                                                                ▼
                                        Offline Eval: RAGAS & TruLens
```

### Prompt Payload Budget
Even though Llama 3.2 supports large theoretical context windows, keeping prompts lean improves local inference latency and reduces "lost in the middle" misses:
- **System Prompt:** ~100 tokens
- **Retrieved Context:** Top-4 chunks × ~250 tokens = ~1,000 tokens
- **User Query:** ~20–50 tokens
- **Target Total Payload:** ~1,100–1,400 tokens per call

---

## Key Features

- **100% Local & Privacy-Safe:** Runs embeddings, re-ranking, vector storage, and LLM inference locally with no paid API keys required.
- **Hybrid Search + RRF:** Combines semantic similarity (`all-MiniLM-L6-v2` in ChromaDB) with exact lexical matching (`BM25`) and merges ranked lists via Reciprocal Rank Fusion.
- **Two-Stage Re-Ranking:** Fast Bi-Encoder/BM25 retrieval narrows down the top 15–20 candidates before a Cross-Encoder re-ranks them to the final Top-4 chunks.
- **Layout-Aware Ingestion:** Uses `PyPDFLoader` for narrative text and `pdfplumber` for structured tables, attaching document and section metadata to every chunk.
- **Metadata-Based Access Filtering:** Applies ChromaDB `where` filters at query time so unauthorized chunks are excluded before entering the LLM prompt.
- **Automated RAG Evaluation:** Benchmarks chunk size, chunk overlap, and Top-K settings with **RAGAS** and **TruLens** instead of costly model fine-tuning.
- **Clean REST API & UI:** Exposes asynchronous `/ingest` and `/ask` endpoints via **FastAPI** with **Pydantic** validation, Swagger UI (`/docs`), and a lightweight **Streamlit** interface for testing.
- **Test-Covered & Containerized:** Includes **Pytest** unit/API tests and a **Docker** setup for reproducible local and staging runs.

---

## Tech Stack

| Layer | Technologies | Purpose |
| :--- | :--- | :--- |
| **LLM Inference** | Ollama (`llama3.2:3b`) | Local quantized LLM serving via REST API |
| **Embeddings & Re-ranking** | Hugging Face (`all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L-6-v2`) | 384-dim dense embeddings and cross-encoder scoring |
| **Orchestration** | Python 3.11+, LangChain | Pipeline orchestration and prompt assembly |
| **Document Parsing** | `PyPDFLoader`, `pdfplumber` | Multi-format text and table extraction |
| **Retrieval & Storage** | ChromaDB (persistent HNSW), BM25 (`rank-bm25`) | Hybrid dense + sparse retrieval with metadata filtering |
| **Evaluation** | RAGAS, TruLens | Automated Context Precision, Faithfulness, and Answer Relevance |
| **API & Validation** | FastAPI, Uvicorn, Pydantic | Async `/ingest` and `/ask` endpoints with schema validation |
| **UI & DevOps** | Streamlit, Pytest, Postman/Swagger UI, Docker | Internal QA interface, testing, and containerization |

---

## Project Structure

```text
local-hybrid-rag-eval/
├── app/
│   ├── main.py              # FastAPI app (/ingest, /ask, /health)
│   ├── schemas.py           # Pydantic request/response models
│   ├── ingestion.py         # PyPDFLoader, pdfplumber, chunking, metadata tagging
│   ├── retrieval.py         # ChromaDB + BM25 hybrid search, RRF, Cross-Encoder re-ranking
│   ├── generation.py        # Prompt builder & Ollama inference client
│   ├── config.py            # Environment & hyperparameter settings
│   └── ui.py                # Streamlit interface for upload & Q&A verification
├── eval/
│   ├── eval_dataset.json    # Representative QA evaluation set
│   └── run_eval.py          # RAGAS & TruLens benchmarking script
├── tests/
│   ├── test_ingestion.py    # Chunking and metadata tests
│   └── test_api.py          # FastAPI contract tests using TestClient
├── data/
│   └── chroma_db/           # Local persistent vector store (gitignored)
├── .env.example             # Sample configuration values
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Getting Started

### Prerequisites
- Python **3.10+** (3.11 recommended)
- [Ollama](https://ollama.com/) installed locally
- Optional: Docker Desktop

### 1. Clone the Repository & Set Up Virtual Environment

**Windows (PowerShell):**
```powershell
git clone [https://github.com/arati1607/local-hybrid-rag-eval.git](https://github.com/arati1607/local-hybrid-rag-eval.git)
cd local-hybrid-rag-eval

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Using `uv`: `uv venv` followed by `uv pip install -r requirements.txt`.)*

**macOS / Linux:**
```bash
git clone [https://github.com/arati1607/local-hybrid-rag-eval.git](https://github.com/arati1607/local-hybrid-rag-eval.git)
cd local-hybrid-rag-eval

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Pull the Local Model with Ollama
```bash
ollama pull llama3.2:3b
ollama serve
```

> **Note:** On machines with less than 24 GiB VRAM, Ollama uses a default context window of `4096` tokens, which comfortably fits this pipeline's ~1,100–1,400 token payload. If you need a larger window, set `OLLAMA_CONTEXT_LENGTH=8192` when starting `ollama serve`.

###
