import os
import sys
import logging
from pathlib import Path
from typing import List

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import settings, setup_logging
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from ingest import get_embedding_model
from prompts import QA_SYSTEM_PROMPT

# Setup module-level logger
logger = logging.getLogger("rag_pipeline")


class RAGPipeline:
    """Orchestrates the Retrieval-Augmented Generation (RAG) system components."""
    
    def __init__(self) -> None:
        """Initializes the RAG pipeline by loading embeddings, connecting to Chroma, and Groq LLM."""
        logger.info("Initializing RAG Pipeline...")
        
        # Load embedding model
        self.embeddings = get_embedding_model()
        
        # Load Chroma DB
        if not settings.chroma_db_dir.exists():
            raise FileNotFoundError(
                f"Chroma DB directory '{settings.chroma_db_dir}' does not exist. "
                "Please run 'python ingest.py' first to populate the vector database."
            )
            
        logger.info(f"Connecting to Chroma DB at: {settings.chroma_db_dir.resolve()}")
        self.vector_store = Chroma(
            persist_directory=str(settings.chroma_db_dir),
            embedding_function=self.embeddings
        )
        
        # Create retriever
        self.retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3}
        )
        
        # Initialize Groq LLM
        logger.info(f"Initializing Groq LLM with model: {settings.groq_model_name}")
        try:
            # Check key exists before trying to initialize
            settings.validate_api_key()
            
            # Using temperature=0.0 to keep answers strictly factual and minimize variations
            self.llm = ChatGroq(
                groq_api_key=settings.groq_api_key,
                model_name=settings.groq_model_name,
                temperature=0.0
            )
        except ValueError as ve:
            logger.warning(f"Groq API configuration missing/invalid: {ve}")
            logger.warning("LLM generation will be unavailable until GROQ_API_KEY is properly set.")
            self.llm = None
            
        logger.info("RAG Pipeline initialized successfully.")

    def retrieve_context(self, query: str) -> List[Document]:
        """Retrieves relevant document chunks from the vector database for a given query.
        
        Args:
            query: The user prompt or question.
            
        Returns:
            A list of matching Document objects.
        """
        logger.info(f"Retrieving context for query: '{query}'")
        try:
            docs = self.retriever.invoke(query)
            logger.info(f"Retrieved {len(docs)} document chunks.")
            return docs
        except Exception as e:
            logger.error(f"Error during context retrieval: {e}", exc_info=True)
            return []

    def query(self, question: str) -> dict:
        """Executes the full RAG pipeline: retrieves context, prompts LLM, and returns response.
        
        Args:
            question: The user's query.
            
        Returns:
            A dictionary containing the generated 'answer' and the retrieved 'source_documents'.
        """
        logger.info(f"Processing query: '{question}'")
        
        # 1. Retrieve context
        retrieved_docs = self.retrieve_context(question)
        
        # 2. Format context for prompt
        context_str = "\n\n".join(
            f"--- Document: {doc.metadata.get('source')} ---\n{doc.page_content}" 
            for doc in retrieved_docs
        )
        
        # 3. Create prompt
        prompt_text = QA_SYSTEM_PROMPT.format(context=context_str, question=question)
        
        # 4. Generate answer using LLM
        if not self.llm:
            logger.warning("LLM is not initialized. Returning retrieval context only.")
            return {
                "answer": "Groq LLM is not configured. Please set GROQ_API_KEY.",
                "source_documents": retrieved_docs
            }
            
        try:
            logger.info("Sending query to LLM...")
            response = self.llm.invoke(prompt_text)
            answer = str(response.content).strip()
            logger.info("Received LLM response successfully.")
            return {
                "answer": answer,
                "source_documents": retrieved_docs
            }
        except Exception as e:
            logger.error(f"Failed to generate answer from LLM: {e}", exc_info=True)
            return {
                "answer": f"Error during answer generation: {str(e)}",
                "source_documents": retrieved_docs
            }

    def test_llm_connection(self, prompt: str) -> str:
        """Sends a direct prompt to the Groq LLM (no retrieval) to verify API connectivity.
        
        Args:
            prompt: Simple text prompt.
            
        Returns:
            The text response from the model.
        """
        if not self.llm:
            raise ValueError(
                "LLM is not initialized. Please ensure GROQ_API_KEY is configured in your environment or .env file."
            )
        logger.info(f"Testing LLM connection with prompt: '{prompt}'")
        response = self.llm.invoke(prompt)
        return str(response.content)


if __name__ == "__main__":
    setup_logging()
    logger.info("Starting standalone RAG pipeline execution test with guardrails...")
    
    try:
        pipeline = RAGPipeline()
        
        # Test Queries
        test_queries = [
            "What is the reimbursement limit for home office equipment and how do I claim it?",
            "What is the capital of France or how do I bake chocolate cookies?"
        ]
        
        for q in test_queries:
            print("\n========================================")
            print(f"RUNNING RAG PIPELINE QUERY: '{q}'")
            print("========================================")
            
            result = pipeline.query(q)
            
            print(f"\nGenerated Answer:\n{result['answer']}")
            print("\nRetrieved Source Documents:")
            for idx, doc in enumerate(result["source_documents"], 1):
                print(f" {idx}. {doc.metadata.get('source')} (Snippet: {doc.page_content[:60].strip()}...)")
            print("========================================\n")
            
    except Exception as err:
        logger.critical(f"RAG execution script failed: {err}", exc_info=True)

