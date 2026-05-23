from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import List
import json


class Settings(BaseSettings):
    # App
    APP_NAME   : str  = "Healthcare AI Assistant"
    APP_VERSION: str  = "2.0.0"
    DEBUG      : bool = True
    CORS_ORIGINS: str = '[\"http://localhost:5173\",\"http://localhost:3000\"]'

    # Gemini — MUST be set via .env / environment variable
    GEMINI_API_KEY       : str = ""
    GEMINI_MODEL         : str = "gemini-2.5-flash-lite"
    GEMINI_EMBEDDING_MODEL: str = "models/embedding-001"

    # Database
    DATABASE_URL: str = "postgresql+asyncpg://postgres:password@localhost:5432/healthcare_db"

    # ChromaDB
    CHROMA_PERSIST_DIR: str = "./data/chroma_db"
    CHROMA_COLLECTION : str = "healthcare_knowledge"

    # Knowledge Base
    KNOWLEDGE_BASE_DIR: str = "./data/knowledge_base"

    @property
    def cors_origins_list(self) -> List[str]:
        try:
            return json.loads(self.CORS_ORIGINS)
        except Exception:
            return ["http://localhost:5173", "http://localhost:3000"]

    model_config = SettingsConfigDict(
        env_file         = ".env",
        env_file_encoding= "utf-8",
        case_sensitive   = True,
        extra            = "ignore",
    )


settings = Settings()
