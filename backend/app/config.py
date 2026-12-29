"""
Configuration management for RAG Vector Visualiser backend.
"""

import os
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Application
    APP_NAME: str = "RAG Vector Visualiser"
    APP_VERSION: str = "2.0.0"

    # External local services & CORS
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    CORS_ORIGINS: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]
    
    # Storage paths
    BASE_DIR: str = os.path.dirname(os.path.dirname(__file__))
    STORAGE_DIR: str = os.path.join(BASE_DIR, "..", "storage")
    DOCUMENTS_DIR: str = os.path.join(STORAGE_DIR, "documents")
    METADATA_DIR: str = os.path.join(STORAGE_DIR, "metadata")
    VECTORS_DIR: str = os.path.join(STORAGE_DIR, "vectors")
    CHROMA_DIR: str = os.path.join(STORAGE_DIR, "chroma")
    QDRANT_DIR: str = os.path.join(STORAGE_DIR, "qdrant")
    EXPERIMENTS_DIR: str = os.path.join(STORAGE_DIR, "experiments")
    VECTOR_STORE_BACKEND: str = "numpy"  # "numpy", "chroma", or "qdrant"
    CHROMA_HNSW_SEARCH_EF: int = 100
    CHROMA_HNSW_CONSTRUCTION_EF: int = 100
    CHROMA_HNSW_M: int = 16
    
    # File validation
    MAX_FILE_SIZE_MB: int = 2
    MAX_DOCUMENT_CHARS: int = 100_000
    MAX_CHUNKS_PER_DOCUMENT: int = 500
    ALLOWED_EXTENSIONS: list = ["md", "txt", "html", "htm", "docx", "pdf"]
    
    # Chunking defaults
    MIN_CHUNK_TOKENS: int = 100
    MAX_CHUNK_TOKENS: int = 800
    CHUNK_OVERLAP: int = 120
    
    @property
    def base_dir(self) -> str:
        return self.BASE_DIR
    
    @property
    def storage_dir(self) -> str:
        return self.STORAGE_DIR
    
    @property
    def documents_dir(self) -> str:
        return self.DOCUMENTS_DIR
    
    @property
    def metadata_dir(self) -> str:
        return self.METADATA_DIR
    
    @property
    def vectors_dir(self) -> str:
        return self.VECTORS_DIR

    @property
    def chroma_dir(self) -> str:
        return self.CHROMA_DIR

    @property
    def qdrant_dir(self) -> str:
        return self.QDRANT_DIR

    @property
    def experiments_dir(self) -> str:
        return self.EXPERIMENTS_DIR


settings = Settings()
