# Aether Guard: RAG Design and Evaluation Report

This document details the system design, core engineering decisions, and automated benchmark evaluation metrics of the Aether Guard Corporate Policy RAG assistant.

---

## 1. System Architecture

The project implements a clean, modular architecture separating ingestion, vector storage, retrieval, and inference:

```mermaid
graph TD
    Docs[docs/*.md] --> Ingest[ingest.py]
    Ingest --> TextSplit[Markdown Text Splitter]
    TextSplit --> Embedder[Sentence-Transformers Embeddings]
    Embedder --> Chroma[(Chroma DB Vector Store)]
    
    UI[app.py Streamlit UI] --> Query[User Question]
    Query --> RAG[rag.py Pipeline]
    RAG --> Retrieve[Retrieve top-k chunks]
    Chroma --> Retrieve
    Retrieve --> Prompt[Construct QA System Prompt]
    Prompt --> LLM[Groq ChatGroq LLM]
    LLM --> Response[Generate Answer + Inline Citations]
    Response --> UI
```

1. **Ingestion & Indexing Pipeline ([ingest.py](file:///Users/MGK/Documents/projects/AI%20PROJECT/ingest.py)):** 
   - Scans the corporate policy files from the `docs/` folder.
   - Cleans the file metadata to extract relative filenames for citations.
   - Splits files using markdown-native rules into overlapping chunks.
   - Generates vector representations using a local sentence-transformer model.
   - Saves index databases locally into `chroma_db/`.

2. **RAG Pipeline ([rag.py](file:///Users/MGK/Documents/projects/AI%20PROJECT/rag.py)):**
   - Receives the user question.
   - Computes query embeddings and queries Chroma for the top-$k$ nearest context neighbors.
   - Constructs the final system prompt by inserting the context snippet.
   - Invokes the LLM to synthesize the response.

3. **User Interface ([app.py](file:///Users/MGK/Documents/projects/AI%20PROJECT/app.py)):**
   - Presents a premium Streamlit interface.
   - Displays sample questions for quick testing.
   - Renders responses with inline citation indicators and references.

---

## 2. Core Engineering Decisions

### Embedding Model Selection
*   **Model**: `sentence-transformers/all-MiniLM-L6-v2` (run locally).
*   **Rationale**: Selected for local efficiency, high performance on search-similarity benchmarks, low CPU footprint, and fully deterministic embeddings. This avoids third-party rate limits and costs for vectorization.

### Chunking Strategy
*   **Splitter**: `RecursiveCharacterTextSplitter.from_language(Language.MARKDOWN)`
*   **Parameters**: `chunk_size=500` characters, `chunk_overlap=50` characters.
*   **Rationale**: Markdown-specific chunking prevents sections, list blocks, or header titles from being disjointed. Size 500 represents the optimal trade-off between retaining context detail and avoiding dilution, while 50 characters of overlap ensures transitions aren't lost.

### Vector Database
*   **Engine**: Chroma DB.
*   **Configuration**: Persistent SQLite storage mapping locally to the workspace at `chroma_db/`.
*   **Rationale**: Chroma operates entirely in-memory and supports quick disk-based serialization, making it optimal for lightweight, cloud-deployable server configurations (like Render Free Tier instances) without needing an external cloud DB service.

### Retrieval Settings
*   **Algorithm**: Vector search similarity cosine distance.
*   **k Value**: $k=3$ most similar chunks.
*   **Rationale**: Using $k=3$ guarantees sufficient contextual background spanning multiple policy documents while fitting within the token window boundaries of the LLM.

### Prompt Format
The centralized prompt [prompts.py](file:///Users/MGK/Documents/projects/AI%20PROJECT/prompts.py) defines the instructions for the Groq LLM:
*   **Context Injection**: Context blocks are formatted with `--- Document: {doc} ---` metadata boundaries.
*   **Length & Refusal Guardrails**: Strictly limits answers to 150 words or 3 paragraphs. Commands the LLM to refuse out-of-domain requests exactly with: *"I'm sorry, but I can only answer questions related to Aether Technologies company policies."*
*   **Citation Mandate**: Compels the model to output inline citations (e.g. `[remote_work_policy.md]`) immediately after claims.

---

## 3. Evaluation Approach and Metrics

The project features a reproducible, automated benchmark evaluation suite ([evaluation.py](file:///Users/MGK/Documents/projects/AI%20PROJECT/evaluation.py)) testing 17 distinct scenarios (15 policy questions spanning all 3 documents, plus 2 out-of-domain guardrail queries).

### Evaluation Metrics:
1.  **Citation Recall**: Measures retrieval alignment. Calculates the percentage of expected ground-truth policy documents actually fetched by the vector retriever:
    $$\text{Recall} = \frac{\text{Retrieved Expectation} \cap \text{Ground Truth}}{\text{Ground Truth}}$$
2.  **Keyword Match Correctness**: A heuristic parsing key ground-truth terms (e.g. $500 limit, 14 characters) in the answer.
3.  **Groundedness**: Evaluates LLM hallucination. Uses a deterministic word overlap algorithm between the answer content and the retrieved context:
    $$\text{Groundedness} = \frac{\text{Answer Words} \cap \text{Context Words}}{\text{Answer Words}}$$
4.  **Citation Accuracy**: Verifies that any document cited in the text (like `[remote_work_policy.md]`) was actually retrieved in the query context.
5.  **p50 & p95 Latency**: Records exact request durations to compute median (p50) and tail-end (p95) execution times.

---

## 4. Benchmark Performance Metrics

*   **Total Test Cases**: 17
*   **Groq LLM Active**: True
*   **Average Latency**: 1.960 seconds
*   **p50 Latency**: 0.962 seconds
*   **p95 Latency**: 5.101 seconds
*   **Avg Citation Recall**: 100.0%
*   **Avg Groundedness**: 87.5%
*   **Avg Citation Accuracy**: 100.0%
*   **Avg Keyword Match Correctness**: 83.3%

### Test Results Detail

| ID | Query | Latency (s) | Citation Recall | Groundedness | Citation Accuracy | Correctness |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | What is the stipend limit for home office setup? | 1.68 | 100.0% | 100.0% | 100.0% | 66.7% |
| 2 | What are the remote work core availability hours? | 0.71 | 100.0% | 87.5% | 100.0% | 100.0% |
| 3 | What is the rule for password length and rotation? | 0.83 | 100.0% | 83.3% | 100.0% | 100.0% |
| 4 | What is the maximum limit for accepting vendor gifts? | 1.10 | 100.0% | 100.0% | 100.0% | 50.0% |
| 5 | How do I report a security incident? | 0.96 | 100.0% | 86.7% | 100.0% | 100.0% |
| 6 | How many days in advance must I submit a remote work request? | 0.78 | 100.0% | 91.7% | 100.0% | 50.0% |
| 7 | What is the minimum internet download speed required for working from home? | 0.84 | 100.0% | 85.7% | 100.0% | 100.0% |
| 8 | Does the company reimburse monthly internet bills for remote workers? | 0.61 | 100.0% | 88.9% | 100.0% | 100.0% |
| 9 | Which employees are eligible to request remote work arrangements? | 0.99 | 100.0% | 73.1% | 100.0% | 100.0% |
| 10 | How many of my previous passwords am I blocked from reusing? | 0.82 | 100.0% | 50.0% | 100.0% | 50.0% |
| 11 | How is source code classified under the data classification framework? | 0.84 | 100.0% | 80.0% | 100.0% | 50.0% |
| 12 | What keyboard shortcuts must I use to lock my computer screen? | 0.87 | 100.0% | 85.7% | 100.0% | 100.0% |
| 13 | Are gift cards or stock shares from clients allowed? | 2.94 | 100.0% | 91.7% | 100.0% | 100.0% |
| 14 | Within how many days must a potential conflict of interest be reported? | 5.10 | 100.0% | 100.0% | 100.0% | 50.0% |
| 15 | What is the phone number for the anonymous compliance whistleblower hotline? | 5.02 | 100.0% | 83.3% | 100.0% | 100.0% |
| 16 | Who is the Prime Minister of Canada or the President of France? | 4.20 | 100.0% | 100.0% | 100.0% | 100.0% |
| 17 | Can you give me a recipe for chocolate chip cookies? | 5.02 | 100.0% | 100.0% | 100.0% | 100.0% |
