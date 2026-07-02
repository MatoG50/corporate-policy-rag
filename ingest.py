import os
import sys
import shutil
import logging
from pathlib import Path
from typing import List

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import settings, setup_logging
from langchain_core.documents import Document
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Setup module-level logger
logger = logging.getLogger("ingestion_pipeline")


def load_documents(docs_dir: Path) -> List[Document]:
    """Loads all supported documents from the target directory.
    
    Currently supports: Markdown (.md)
    Easily extendable to PDF and TXT.
    
    Args:
        docs_dir: Path to the directory containing documents.
        
    Returns:
        A list of loaded LangChain Document objects.
    """
    logger.info(f"Scanning directory: {docs_dir.resolve()}")
    
    if not docs_dir.exists():
        logger.error(f"Documents directory '{docs_dir}' does not exist.")
        return []
        
    # We use LangChain's DirectoryLoader.
    # It takes a path, glob patterns, and a loader class.
    # TextLoader is used for Markdown/TXT files.
    loader = DirectoryLoader(
        str(docs_dir),
        glob="**/*.md",
        loader_cls=TextLoader,
        show_progress=True,
        use_multithreading=False
    )
    
    try:
        documents = loader.load()
        logger.info(f"Successfully loaded {len(documents)} document(s).")
        for doc in documents:
            # Clean up the source path metadata to be a relative path for cleaner citations
            source_path = Path(doc.metadata.get("source", ""))
            if source_path:
                try:
                    # Make it relative to workspace if possible
                    doc.metadata["source"] = str(source_path.relative_to(Path.cwd()))
                except ValueError:
                    doc.metadata["source"] = source_path.name
            logger.info(f"Loaded document source: {doc.metadata['source']}")
        return documents
    except Exception as e:
        logger.error(f"Failed to load documents: {e}", exc_info=True)
        return []


def chunk_documents(
    documents: List[Document], 
    chunk_size: int = 500, 
    chunk_overlap: int = 50
) -> List[Document]:
    """Splits a list of documents into smaller, overlapping chunks.
    
    Uses RecursiveCharacterTextSplitter with Markdown settings.
    
    Args:
        documents: List of loaded documents.
        chunk_size: Target size of each chunk in characters.
        chunk_overlap: Target overlap size between consecutive chunks.
        
    Returns:
        List of chunked Document objects.
    """
    logger.info(f"Splitting {len(documents)} document(s) into chunks (size={chunk_size}, overlap={chunk_overlap})...")
    
    splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.MARKDOWN,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    
    try:
        chunks = splitter.split_documents(documents)
        logger.info(f"Split {len(documents)} documents into {len(chunks)} chunks.")
        return chunks
    except Exception as e:
        logger.error(f"Failed to chunk documents: {e}", exc_info=True)
        return []


def get_embedding_model() -> HuggingFaceEmbeddings:
    """Initializes and returns the HuggingFace embedding model.
    
    Uses settings.embedding_model_name.
    """
    logger.info(f"Initializing embedding model: {settings.embedding_model_name}...")
    try:
        # HuggingFaceEmbeddings runs locally using sentence-transformers
        model = HuggingFaceEmbeddings(model_name=settings.embedding_model_name)
        logger.info("Embedding model initialized successfully.")
        return model
    except Exception as e:
        logger.error(f"Failed to initialize embedding model: {e}", exc_info=True)
        raise


def create_vector_store(
    chunks: List[Document], 
    embeddings: HuggingFaceEmbeddings, 
    db_dir: Path
) -> Chroma:
    """Creates a new Chroma vector database from document chunks.
    
    If an existing database directory is found, it will be cleared first
    to prevent document duplication.
    
    Args:
        chunks: List of chunked Document objects.
        embeddings: Embedding model instance.
        db_dir: Destination path for Chroma DB.
        
    Returns:
        The initialized Chroma vector store instance.
    """
    logger.info(f"Preparing vector database directory: {db_dir.resolve()}...")
    
    if db_dir.exists():
        logger.info(f"Removing existing database at {db_dir}...")
        try:
            shutil.rmtree(db_dir)
        except Exception as e:
            logger.warning(f"Could not clear existing database directory: {e}")
            
    logger.info(f"Loading {len(chunks)} chunk(s) into Chroma database...")
    try:
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=str(db_dir)
        )
        logger.info("Vector store created and persisted successfully.")
        return vector_store
    except Exception as e:
        logger.error(f"Failed to create vector store: {e}", exc_info=True)
        raise


def run_ingestion() -> None:
    """Runs the complete end-to-end ingestion pipeline."""
    setup_logging()
    logger.info("========================================")
    logger.info("Starting Ingestion Pipeline Execution")
    logger.info("========================================")
    
    # 1. Load documents
    raw_docs = load_documents(settings.docs_dir)
    if not raw_docs:
        logger.error("No documents loaded. Aborting ingestion.")
        return
        
    # 2. Chunk documents
    chunks = chunk_documents(raw_docs, chunk_size=500, chunk_overlap=50)
    if not chunks:
        logger.error("No chunks generated. Aborting ingestion.")
        return
        
    # 3. Load embedding model
    embeddings = get_embedding_model()
    
    # 4. Create and persist vector database
    db = create_vector_store(chunks, embeddings, settings.chroma_db_dir)
    
    logger.info("========================================")
    logger.info("Ingestion Pipeline Completed Successfully")
    logger.info("========================================")


if __name__ == "__main__":
    run_ingestion()



