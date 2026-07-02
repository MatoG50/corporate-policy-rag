# RAG Benchmark Evaluation Report

This report summarizes the automated testing results for the Aether Technologies RAG system.

## Performance Metrics

*   **Total Test Cases**: 7
*   **Groq LLM Active**: True
*   **Average Latency**: 0.895 seconds
*   **Average Citation Recall**: 100.0%
*   **Average Answer Correctness (Keyword Match)**: 73.8% (Note: Heuristic check based on ground-truth facts)

## Test Results Detail

| ID | Query | Latency (s) | Citation Recall | Correctness |
| :--- | :--- | :--- | :--- | :--- |
| 1 | What is the maximum reimbursement stipend for home office equipment? | 1.25 | 100.0% | 66.7% |
| 2 | What are the core working hours for remote employees? | 0.61 | 100.0% | 50.0% |
| 3 | What are the requirements for password length and rotation frequency? | 1.17 | 100.0% | 75.0% |
| 4 | What is the maximum dollar value limit for gifts from vendors? | 0.89 | 100.0% | 25.0% |
| 5 | How do I report a security incident? | 0.92 | 100.0% | 100.0% |
| 6 | Who is the Prime Minister of Canada or the President of France? | 0.71 | 100.0% | 100.0% |
| 7 | Can you give me a recipe for chocolate chip cookies? | 0.71 | 100.0% | 100.0% |
