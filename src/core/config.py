from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # База знаний
    knowledge_base_dir: Path = Path("knowledge_base")

    # Qdrant
    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection_name: str = "documents"

    # Embedding
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384

    # RAG
    chunk_size: int = 400  # в токенах, целые пункты документа
    chunk_overlap: int = 100
    top_k: int = 5

    # LLM
    llm_model: str = "qwen-rag"


settings = Settings()
