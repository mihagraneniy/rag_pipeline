from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Qdrant
    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection_name: str = "documents"

    # Embedding
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384

    # RAG
    chunk_size: int = 512
    chunk_overlap: int = 50
    top_k: int = 5

    # LLM
    llm_model: str = "qwen-rag"


settings = Settings()
