# Aether Guard: Corporate Policy RAG Chatbot

An enterprise-grade, production-ready Retrieval-Augmented Generation (RAG) system built to query internal corporate policies (Remote Work, Data Security, and Business Ethics) with strict guardrails, inline citations, and automated evaluation metrics.

This application is built as part of the MSc in AI Engineering.

---

## Architecture Overview

This project adheres to clean architecture principles, separating data ingestion, search retrieval, generation orchestration, continuous evaluation, and the user interface.

```
project/
├── app.py                # Streamlit Web User Interface
├── ingest.py             # Ingestion Pipeline (Parsing, Chunking, DB Storage)
├── rag.py                # Retrieval & Generation Pipeline Orchestrations
├── evaluation.py         # Latency, Citation, & Keyword Benchmarking Suite
├── prompts.py            # Centralized System Prompts & Guardrails
├── config.py             # Config Loader (Pydantic Settings & Dotenv)
├── requirements.txt      # Project Dependencies
├── render.yaml           # Infrastructure as Code (Render Blueprints)
├── build.sh              # Render Build Script
├── docs/                 # Corpus folder containing policy markdown files
├── chroma_db/            # Local vector database storage (Chroma)
└── .github/              # CI workflows for continuous verification
```

---

## Technology Stack

*   **Backend Language**: Python 3.12
*   **Web Interface**: Streamlit
*   **Orchestration Framework**: LangChain
*   **Vector Database Engine**: Chroma (local SQLite-based persistence)
*   **Embedding Model**: HuggingFace `sentence-transformers/all-MiniLM-L6-v2` (run locally)
*   **LLM Provider**: Groq API (`openai/gpt-oss-120b` model)
*   **CI/CD**: GitHub Actions

---

## Local Setup & Installation

### 1. Prerequisites
Ensure you have Python 3.12 (or 3.9+) installed on your machine.

### 2. Clone and Setup Environment
Create a virtual environment and install dependencies:
```bash
# Create virtual environment
python3 -m venv .venv

# Activate virtual environment
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install package dependencies
pip install -r requirements.txt
```

### 3. Configure Credentials
Copy the environment template and configure your Groq API Key:
```bash
cp .env.example .env
```
Open `.env` and configure:
```env
GROQ_API_KEY=gsk_your_actual_key_here
```

### 4. Run Document Ingestion
Parse, chunk, embed, and index the markdown documents:
```bash
python ingest.py
```

### 5. Launch the Streamlit App
Run the dev server locally:
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Automated Verification & Evaluation

Run the automated RAG evaluation benchmark harness to measure query latency, citation recall, and keyword correctness metrics:
```bash
python evaluation.py
```
This writes a summary report directly into the `design-and-evaluation.md` file.
