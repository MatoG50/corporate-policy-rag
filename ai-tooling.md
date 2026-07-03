# AI Tooling

## AI Tools Used

The primary AI development tool used for this project was **Antigravity**, which acted as an AI coding assistant throughout development. I also used ChatGPT to discuss design decisions, clarify assignment requirements, review implementation choices, and refine documentation.

## How AI Was Used

AI was used to accelerate software development rather than replace the engineering process. The workflow included:

* Generating the initial project structure and scaffolding.
* Creating a synthetic company policy corpus for the RAG knowledge base.
* Implementing components of the ingestion pipeline, document chunking, vector storage, retrieval logic, and Streamlit interface.
* Assisting with configuration files such as `requirements.txt`, GitHub Actions workflow, and deployment configuration.
* Reviewing the repository against the project rubric to identify missing requirements and documentation gaps.

All generated code was reviewed, tested, and modified as necessary before being incorporated into the final project.

## What Worked Well

Using AI significantly reduced the time required to build the project. It was particularly effective at:

* Generating boilerplate code and project structure.
* Producing repetitive configuration files.
* Suggesting implementations for LangChain, Chroma, and Groq integrations.
* Identifying missing features by comparing the repository against the assignment requirements.
* Accelerating documentation and evaluation script development.

## Challenges and Limitations

AI-generated code was not always complete or fully aligned with the project specification. In several cases, additional review was required to:

* Verify that generated code worked correctly.
* Ensure implementation matched the assignment rubric.
* Resolve dependency or package version issues.
* Decide between alternative architectural approaches where multiple valid solutions existed.

The repository audit also highlighted missing documentation and evaluation metrics that required manual review before submission.

## Reflection

AI coding tools substantially improved development speed and reduced the effort required for repetitive implementation tasks. However, successful use of these tools still required software engineering judgment to validate outputs, test functionality, interpret assignment requirements, and make final architectural decisions. Rather than replacing the development process, the AI tools served as productivity accelerators while the responsibility for the correctness and quality of the final system remained with the developer.
