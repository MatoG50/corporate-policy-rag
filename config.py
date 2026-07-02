import os
import logging
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

# Disable Chroma DB telemetry logging globally
os.environ["ANONYMIZED_TELEMETRY"] = "False"
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)

# Load env variables from .env if present
load_dotenv()

class Settings(BaseSettings):
    """Application settings, loaded from environment variables or a .env file."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # Configurable variables
    groq_api_key: str = Field(default="", validation_alias="GROQ_API_KEY")
    chroma_db_dir: Path = Field(default=Path("chroma_db"), validation_alias="CHROMA_DB_DIR")
    docs_dir: Path = Field(default=Path("docs"), validation_alias="DOCS_DIR")
    embedding_model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2", 
        validation_alias="EMBEDDING_MODEL_NAME"
    )
    groq_model_name: str = Field(
        default="openai/gpt-oss-120b", 
        validation_alias="GROQ_MODEL_NAME"
    )

    def validate_api_key(self) -> None:
        """Validate that the Groq API key is configured.
        
        Raises:
            ValueError: If GROQ_API_KEY is not set or holds placeholder value.
        """
        if not self.groq_api_key or self.groq_api_key.startswith("your_"):
            raise ValueError(
                "GROQ_API_KEY is not set or contains the default placeholder. "
                "Please configure a valid key in your environment or .env file."
            )

# Create a global settings instance
settings = Settings()

def setup_logging(level: int = logging.INFO) -> None:
    """Sets up a standardized logging configuration for the project."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s - %(filename)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
