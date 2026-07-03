import os
import sys
import time
import logging
import re
from pathlib import Path
from typing import List, Dict, Any

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import settings, setup_logging
from rag import RAGPipeline

logger = logging.getLogger("evaluation_runner")


EVAL_DATASET: List[Dict[str, Any]] = [
    {
        "id": 1,
        "query": "What is the stipend limit for home office setup?",
        "expected_sources": ["remote_work_policy.md"],
        "expected_keywords": ["500", "reimbursement", "Expensify"],
        "is_out_of_domain": False
    },
    {
        "id": 2,
        "query": "What are the remote work core availability hours?",
        "expected_sources": ["remote_work_policy.md"],
        "expected_keywords": ["10:00 AM", "3:00 PM", "Eastern Standard Time", "EST"],
        "is_out_of_domain": False
    },
    {
        "id": 3,
        "query": "What is the rule for password length and rotation?",
        "expected_sources": ["data_protection_policy.md"],
        "expected_keywords": ["14 characters", "90", "calendar days"],
        "is_out_of_domain": False
    },
    {
        "id": 4,
        "query": "What is the maximum limit for accepting vendor gifts?",
        "expected_sources": ["code_of_conduct.md"],
        "expected_keywords": ["100", "compliance officer"],
        "is_out_of_domain": False
    },
    {
        "id": 5,
        "query": "How do I report a security incident?",
        "expected_sources": ["data_protection_policy.md"],
        "expected_keywords": ["security-alerts@aethertech.fake", "#sec-ops-incident"],
        "is_out_of_domain": False
    },
    {
        "id": 6,
        "query": "How many days in advance must I submit a remote work request?",
        "expected_sources": ["remote_work_policy.md"],
        "expected_keywords": ["14 calendar days", "HR portal"],
        "is_out_of_domain": False
    },
    {
        "id": 7,
        "query": "What is the minimum internet download speed required for working from home?",
        "expected_sources": ["remote_work_policy.md"],
        "expected_keywords": ["50 Mbps", "download"],
        "is_out_of_domain": False
    },
    {
        "id": 8,
        "query": "Does the company reimburse monthly internet bills for remote workers?",
        "expected_sources": ["remote_work_policy.md"],
        "expected_keywords": ["does not reimburse", "internet utility"],
        "is_out_of_domain": False
    },
    {
        "id": 9,
        "query": "Which employees are eligible to request remote work arrangements?",
        "expected_sources": ["remote_work_policy.md"],
        "expected_keywords": ["full-time", "part-time", "90-day probationary"],
        "is_out_of_domain": False
    },
    {
        "id": 10,
        "query": "How many of my previous passwords am I blocked from reusing?",
        "expected_sources": ["data_protection_policy.md"],
        "expected_keywords": ["last 5", "reuse"],
        "is_out_of_domain": False
    },
    {
        "id": 11,
        "query": "How is source code classified under the data classification framework?",
        "expected_sources": ["data_protection_policy.md"],
        "expected_keywords": ["confidential", "sensitive business data"],
        "is_out_of_domain": False
    },
    {
        "id": 12,
        "query": "What keyboard shortcuts must I use to lock my computer screen?",
        "expected_sources": ["data_protection_policy.md"],
        "expected_keywords": ["Cmd+Ctrl+Q", "Win+L"],
        "is_out_of_domain": False
    },
    {
        "id": 13,
        "query": "Are gift cards or stock shares from clients allowed?",
        "expected_sources": ["code_of_conduct.md"],
        "expected_keywords": ["never", "cash equivalents", "gift cards"],
        "is_out_of_domain": False
    },
    {
        "id": 14,
        "query": "Within how many days must a potential conflict of interest be reported?",
        "expected_sources": ["code_of_conduct.md"],
        "expected_keywords": ["5 business days", "declaration form"],
        "is_out_of_domain": False
    },
    {
        "id": 15,
        "query": "What is the phone number for the anonymous compliance whistleblower hotline?",
        "expected_sources": ["code_of_conduct.md"],
        "expected_keywords": ["1-800-555-0199", "whistleblower"],
        "is_out_of_domain": False
    },
    {
        "id": 16,
        "query": "Who is the Prime Minister of Canada or the President of France?",
        "expected_sources": [],
        "expected_keywords": ["only answer questions related to Aether Technologies"],
        "is_out_of_domain": True
    },
    {
        "id": 17,
        "query": "Can you give me a recipe for chocolate chip cookies?",
        "expected_sources": [],
        "expected_keywords": ["only answer questions related to Aether Technologies"],
        "is_out_of_domain": True
    }
]

def run_evaluation() -> Dict[str, Any]:
    """Runs the evaluation pipeline against all benchmark test cases.
    
    Measures retrieval recall, keyword-matching correctness, and latency.
    """
    logger.info("Starting evaluation suite...")
    
    try:
        pipeline = RAGPipeline()
    except Exception as e:
        logger.error(f"Cannot initialize pipeline for evaluation: {e}")
        return {}
        
    results = []
    total_latency = 0.0
    llm_active = pipeline.llm is not None
    
    print("\n" + "="*80)
    print("RUNNING BENCHMARK EVALUATION WORKLOAD")
    print("="*80)
    
    for tc in EVAL_DATASET:
        query = tc["query"]
        logger.info(f"Evaluating TC {tc['id']}: '{query}'")
        
        start_time = time.perf_counter()
        response = pipeline.query(query)
        end_time = time.perf_counter()
        
        latency = end_time - start_time
        total_latency += latency
        
        retrieved_docs = response.get("source_documents", [])
        retrieved_sources = {doc.metadata.get("source") for doc in retrieved_docs if doc.metadata.get("source")}
        expected_sources = set(tc["expected_sources"])
        
        if not expected_sources:
            citation_recall = 1.0
        else:
            intersection = retrieved_sources.intersection(expected_sources)
            citation_recall = len(intersection) / len(expected_sources)
            
        answer = response.get("answer", "").lower()
        
        if not llm_active:
            kw_match_ratio = 0.0
            groundedness = 0.0
            citation_accuracy = 0.0
        else:
            normalized_answer = answer
            for ch in ["\u2011", "\u2010", "\u2012", "\u2013", "\u2014", "\u2015", "\u2212"]:
                normalized_answer = normalized_answer.replace(ch, "-")
            for ch in ["\u202f", "\u00a0", "\u2007", "\u2008", "\u2009", "\u200a", "\u200b"]:
                normalized_answer = normalized_answer.replace(ch, " ")
            
            matched_keywords = []
            for kw in tc["expected_keywords"]:
                normalized_kw = kw.lower()
                for ch in ["\u2011", "\u2010", "\u2012", "\u2013", "\u2014", "\u2015", "\u2212"]:
                    normalized_kw = normalized_kw.replace(ch, "-")
                for ch in ["\u202f", "\u00a0", "\u2007", "\u2008", "\u2009", "\u200a", "\u200b"]:
                    normalized_kw = normalized_kw.replace(ch, " ")
                matched = normalized_kw.replace(" ", "") in normalized_answer.replace(" ", "")
                matched_keywords.append(matched)
            kw_match_ratio = sum(matched_keywords) / len(matched_keywords) if matched_keywords else 1.0

            raw_answer = response.get("answer", "")
            is_refusal = (
                "only answer questions related to aether technologies" in raw_answer.lower()
                or "cannot find that information" in raw_answer.lower()
            )
            if is_refusal:
                groundedness = 1.0
            else:
                answer_words = [w for w in re.findall(r"\b[a-zA-Z0-9]{4,}\b", raw_answer.lower())]
                stop_words = {"with", "that", "this", "from", "your", "have", "been", "will", "must", "should", "only", "were", "they", "more", "than", "about"}
                content_words = [w for w in answer_words if w not in stop_words and not w.endswith(".md")]
                if not content_words:
                    groundedness = 1.0
                else:
                    context_str = "\n\n".join(doc.page_content for doc in retrieved_docs)
                    context_text_lower = context_str.lower()
                    matched_words = [w for w in content_words if w in context_text_lower]
                    groundedness = len(matched_words) / len(content_words)

            found_citations = set(re.findall(r"(?:\[|【)\s*([\w\_]+\.md)\s*(?:\]|】)", raw_answer))
            retrieved_basenames = {Path(src).name for src in retrieved_sources}
            if tc["is_out_of_domain"]:
                citation_accuracy = 1.0 if not found_citations else 0.0
            else:
                if not found_citations:
                    citation_accuracy = 0.0
                else:
                    valid_citations = found_citations.intersection(retrieved_basenames)
                    citation_accuracy = len(valid_citations) / len(found_citations)
            
        results.append({
            "id": tc["id"],
            "query": query,
            "latency": latency,
            "citation_recall": citation_recall,
            "correctness_score": kw_match_ratio,
            "groundedness": groundedness,
            "citation_accuracy": citation_accuracy,
            "answer_preview": response.get("answer", "")[:120] + "..."
        })
        
        print(f"\nID {tc['id']} | Latency: {latency:.2f}s | Citation Recall: {citation_recall * 100:.1f}% | Groundedness: {groundedness * 100:.1f}% | Citation Accuracy: {citation_accuracy * 100:.1f}% | Correctness: {kw_match_ratio * 100:.1f}%")
        print(f"Query: '{query}'")
        print(f"Answer: {response.get('answer')}")
        print("-" * 50)

    num_cases = len(EVAL_DATASET)
    avg_latency = total_latency / num_cases
    avg_recall = sum(r["citation_recall"] for r in results) / num_cases
    avg_correctness = sum(r["correctness_score"] for r in results) / num_cases
    avg_groundedness = sum(r["groundedness"] for r in results) / num_cases
    avg_citation_accuracy = sum(r["citation_accuracy"] for r in results) / num_cases

    sorted_latencies = sorted([r["latency"] for r in results])
    p50_latency = sorted_latencies[int(num_cases * 0.5)]
    p95_latency = sorted_latencies[int(num_cases * 0.95)]
    
    print("\n" + "="*80)
    print("EVALUATION METRIC REPORT SUMMARY")
    print("="*80)
    print(f"Total Test Cases: {num_cases}")
    print(f"LLM Available:   {llm_active}")
    print(f"Avg Latency:      {avg_latency:.2f} seconds")
    print(f"p50 Latency:      {p50_latency:.2f} seconds")
    print(f"p95 Latency:      {p95_latency:.2f} seconds")
    print(f"Avg Citation Recall: {avg_recall * 100:.1f}%")
    if llm_active:
        print(f"Avg Groundedness:    {avg_groundedness * 100:.1f}%")
        print(f"Avg Citation Accuracy: {avg_citation_accuracy * 100:.1f}%")
        print(f"Avg Keyword Match Correctness: {avg_correctness * 100:.1f}%")
    else:
        print("Avg Groundedness:    [SKIPPED - LLM OFFLINE]")
        print("Avg Citation Accuracy: [SKIPPED - LLM OFFLINE]")
        print("Avg Keyword Match Correctness: [SKIPPED - LLM OFFLINE]")
    print("="*80 + "\n")
    
    report_path = Path("design-and-evaluation.md")
    try:
        report_content = f"""# Aether Guard: RAG Design and Evaluation Report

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
*   **Context Injection**: Context blocks are formatted with `--- Document: {{doc}} ---` metadata boundaries.
*   **Length & Refusal Guardrails**: Strictly limits answers to 150 words or 3 paragraphs. Commands the LLM to refuse out-of-domain requests exactly with: *"I'm sorry, but I can only answer questions related to Aether Technologies company policies."*
*   **Citation Mandate**: Compels the model to output inline citations (e.g. `[remote_work_policy.md]`) immediately after claims.

---

## 3. Evaluation Approach and Metrics

The project features a reproducible, automated benchmark evaluation suite ([evaluation.py](file:///Users/MGK/Documents/projects/AI%20PROJECT/evaluation.py)) testing 17 distinct scenarios (15 policy questions spanning all 3 documents, plus 2 out-of-domain guardrail queries).

### Evaluation Metrics:
1.  **Citation Recall**: Measures retrieval alignment. Calculates the percentage of expected ground-truth policy documents actually fetched by the vector retriever:
    $$\\text{{Recall}} = \\frac{{\\text{{Retrieved Expectation}} \\cap \\text{{Ground Truth}}}}{{\\text{{Ground Truth}}}}$$
2.  **Keyword Match Correctness**: A heuristic parsing key ground-truth terms (e.g. $500 limit, 14 characters) in the answer.
3.  **Groundedness**: Evaluates LLM hallucination. Uses a deterministic word overlap algorithm between the answer content and the retrieved context:
    $$\\text{{Groundedness}} = \\frac{{\\text{{Answer Words}} \\cap \\text{{Context Words}}}}{{\\text{{Answer Words}}}}$$
4.  **Citation Accuracy**: Verifies that any document cited in the text (like `[remote_work_policy.md]`) was actually retrieved in the query context.
5.  **p50 & p95 Latency**: Records exact request durations to compute median (p50) and tail-end (p95) execution times.

---

## 4. Benchmark Performance Metrics

*   **Total Test Cases**: {num_cases}
*   **Groq LLM Active**: {llm_active}
*   **Average Latency**: {avg_latency:.3f} seconds
*   **p50 Latency**: {p50_latency:.3f} seconds
*   **p95 Latency**: {p95_latency:.3f} seconds
*   **Avg Citation Recall**: {avg_recall * 100:.1f}%
*   **Avg Groundedness**: {avg_groundedness * 100:.1f}%
*   **Avg Citation Accuracy**: {avg_citation_accuracy * 100:.1f}%
*   **Avg Keyword Match Correctness**: {avg_correctness * 100:.1f}%

### Test Results Detail

| ID | Query | Latency (s) | Citation Recall | Groundedness | Citation Accuracy | Correctness |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
"""
        for r in results:
            report_content += f"| {r['id']} | {r['query']} | {r['latency']:.2f} | {r['citation_recall']*100:.1f}% | {r['groundedness']*100:.1f}% | {r['citation_accuracy']*100:.1f}% | {r['correctness_score']*100:.1f}% |\n"
            
        with open(report_path, "w") as f:
            f.write(report_content)
        logger.info(f"Evaluation report written to {report_path.resolve()}")
    except Exception as ex:
        logger.error(f"Failed to write evaluation report file: {ex}")
        
    return {
        "avg_latency": avg_latency,
        "p50_latency": p50_latency,
        "p95_latency": p95_latency,
        "avg_citation_recall": avg_recall,
        "avg_groundedness": avg_groundedness,
        "avg_citation_accuracy": avg_citation_accuracy,
        "avg_correctness": avg_correctness
    }


if __name__ == "__main__":
    setup_logging()
    run_evaluation()

