from contextlib import asynccontextmanager
from fastapi import FastAPI
from src.api.router import router, hybrid_search
from src.core.logger import logger
from fastapi.openapi.utils import get_openapi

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

def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema

    openapi_schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    
    openapi_schema["openapi"] = "3.0.3"

    for schema in openapi_schema.get("components", {}).get("schemas", {}).values():
        for prop in schema.get("properties", {}).values():
            if prop.get("contentMediaType") == "application/octet-stream":
                del prop["contentMediaType"]
                prop["format"] = "binary"

            items = prop.get("items", {})
            if items.get("contentMediaType") == "application/octet-stream":
                del items["contentMediaType"]
                items["format"] = "binary"

    app.openapi_schema = openapi_schema
    return app.openapi_schema


app.openapi = custom_openapi