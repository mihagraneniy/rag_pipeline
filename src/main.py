from contextlib import asynccontextmanager
from fastapi import FastAPI
from src.api.router import router, hybrid_search
from src.core.logger import logger

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Восстановление BM25 из Qdrant...")
    hybrid_search.restore_bm25()
    logger.info("Восстановление BM25 завершено")

    yield

app = FastAPI(
    title="LLM Service",
    description="Локальная RAG-система на базе Qdrant и Ollama",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router)