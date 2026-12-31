from pathlib import Path
from typing import Literal

from pydantic import SecretStr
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
    top_k: int = 8
    search_alpha: float = 0.5  # 1 — только смысл, 0 — только слова (BM25)
    min_relevance: float = 0.8  # ниже — честный отказ без вызова LLM
    max_context_tokens: int = 5500  # фрагменты; ещё нужно место на промпт и ответ
    max_upload_mb: int = 10

    # LLM: local — llama.cpp на этой машине, gigachat — внешний API Сбера
    llm_provider: Literal["local", "gigachat"] = "local"

    local_llm_url: str = "http://llm:8080"
    local_model_file: str = ""  # путь к .gguf внутри MODELS_DIR
    local_max_tokens: int = 1024
    local_timeout: float = 300.0

    gigachat_credentials: SecretStr = SecretStr("")  # ключ авторизации, только в .env
    gigachat_scope: str = "GIGACHAT_API_PERS"
    gigachat_model: str = "GigaChat-2"
    gigachat_ca_bundle_file: str = ""  # корневой сертификат Минцифры
    gigachat_timeout: float = 60.0


settings = Settings()
