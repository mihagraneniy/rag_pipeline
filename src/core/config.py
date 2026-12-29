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

    # Weaviate
    weaviate_host: str = "weaviate"
    weaviate_port: int = 8080
    weaviate_grpc_port: int = 50051
    weaviate_collection: str = "DocumentChunk"  # с заглавной буквы: требование Weaviate

    # Embedding
    # После смены модели нужен python -m src.cli index --recreate: старые векторы не подойдут
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_query_prefix: str = "query: "
    embedding_passage_prefix: str = "passage: "

    # RAG
    chunk_size: int = 400  # в токенах, целые пункты документа
    chunk_overlap: int = 100
    top_k: int = 5

    # LLM
    llm_model: str = "qwen-rag"


settings = Settings()
