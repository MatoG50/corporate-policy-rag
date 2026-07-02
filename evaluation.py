import os
import sys
import time
import logging
from pathlib import Path
from typing import List, Dict, Any

# Add parent directory to path to import components
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import settings, setup_logging
from rag import RAGPipeline

# Setup module-level logger
logger = logging.getLogger("evaluation_runner")

# Ground truth evaluation dataset
EVAL_DATASET: List[Dict[str, Any]] = [
    {
        "id": 1,
        "query": "What is the maximum reimbursement stipend for home office equipment?",
        "expected_sources": ["remote_work_policy.md"],
        "expected_keywords": ["500", "reimbursement", "Expensify"],
        "is_out_of_domain": False
    },
    {
        "id": 2,
        "query": "What are the core working hours for remote employees?",
        "expected_sources": ["remote_work_policy.md"],
        "expected_keywords": ["10:00 AM", "3:00 PM", "Eastern Standard Time", "EST"],
        "is_out_of_domain": False
    },
    {
        "id": 3,
        "query": "What are the requirements for password length and rotation frequency?",
        "expected_sources": ["data_protection_policy.md"],
        "expected_keywords": ["14 characters", "90", "calendar days", "complexity"],
        "is_out_of_domain": False
    },
    {
        "id": 4,
        "query": "What is the maximum dollar value limit for gifts from vendors?",
        "expected_sources": ["code_of_conduct.md"],
        "expected_keywords": ["100", "cash", "prohibited", "compliance officer"],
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
        "query": "Who is the Prime Minister of Canada or the President of France?",
        "expected_sources": [],
        "expected_keywords": ["only answer questions related to Aether Technologies"],
        "is_out_of_domain": True
    },
    {
        "id": 7,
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
        
        # 1. Retrieve metadata
        retrieved_docs = response.get("source_documents", [])
        retrieved_sources = {doc.metadata.get("source") for doc in retrieved_docs if doc.metadata.get("source")}
        expected_sources = set(tc["expected_sources"])
        
        # Citation Recall (How many expected sources did we actually retrieve?)
        if not expected_sources:
            citation_recall = 1.0
        else:
            intersection = retrieved_sources.intersection(expected_sources)
            citation_recall = len(intersection) / len(expected_sources)
            
        # 2. Answer correctness heuristic (keywords)
        answer = response.get("answer", "").lower()
        
        if not llm_active:
            # If LLM is offline, skip LLM correctness check
            correctness_score = 0.0
            kw_match_ratio = 0.0
        else:
            matched_keywords = []
            for kw in tc["expected_keywords"]:
                matched = kw.lower() in answer
                matched_keywords.append(matched)
            kw_match_ratio = sum(matched_keywords) / len(matched_keywords) if matched_keywords else 1.0
            
        results.append({
            "id": tc["id"],
            "query": query,
            "latency": latency,
            "citation_recall": citation_recall,
            "correctness_score": kw_match_ratio,
            "answer_preview": response.get("answer", "")[:120] + "..."
        })
        
        print(f"\nID {tc['id']} | Latency: {latency:.2f}s | Citation Recall: {citation_recall * 100:.1f}% | Correctness: {kw_match_ratio * 100:.1f}%")
        print(f"Query: '{query}'")
        print(f"Answer: {response.get('answer')}")
        print("-" * 50)

    # Compile aggregations
    num_cases = len(EVAL_DATASET)
    avg_latency = total_latency / num_cases
    avg_recall = sum(r["citation_recall"] for r in results) / num_cases
    avg_correctness = sum(r["correctness_score"] for r in results) / num_cases
    
    print("\n" + "="*80)
    print("EVALUATION METRIC REPORT SUMMARY")
    print("="*80)
    print(f"Total Test Cases: {num_cases}")
    print(f"LLM Available:   {llm_active}")
    print(f"Avg Latency:      {avg_latency:.2f} seconds")
    print(f"Avg Citation Recall: {avg_recall * 100:.1f}%")
    if llm_active:
        print(f"Avg Keyword Match Correctness: {avg_correctness * 100:.1f}%")
    else:
        print("Avg Keyword Match Correctness: [SKIPPED - LLM OFFLINE]")
    print("="*80 + "\n")
    
    # Save a markdown report to the workspace
    report_path = Path("design-and-evaluation.md")
    try:
        report_content = f"""# RAG Benchmark Evaluation Report

This report summarizes the automated testing results for the Aether Technologies RAG system.

## Performance Metrics

*   **Total Test Cases**: {num_cases}
*   **Groq LLM Active**: {llm_active}
*   **Average Latency**: {avg_latency:.3f} seconds
*   **Average Citation Recall**: {avg_recall * 100:.1f}%
*   **Average Answer Correctness (Keyword Match)**: {avg_correctness * 100:.1f}% (Note: Heuristic check based on ground-truth facts)

## Test Results Detail

| ID | Query | Latency (s) | Citation Recall | Correctness |
| :--- | :--- | :--- | :--- | :--- |
"""
        for r in results:
            report_content += f"| {r['id']} | {r['query']} | {r['latency']:.2f} | {r['citation_recall']*100:.1f}% | {r['correctness_score']*100:.1f}% |\n"
            
        with open(report_path, "w") as f:
            f.write(report_content)
        logger.info(f"Evaluation report written to {report_path.resolve()}")
    except Exception as ex:
        logger.error(f"Failed to write evaluation report file: {ex}")
        
    return {
        "avg_latency": avg_latency,
        "avg_citation_recall": avg_recall,
        "avg_correctness": avg_correctness
    }


if __name__ == "__main__":
    setup_logging()
    run_evaluation()

