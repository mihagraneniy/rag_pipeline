from contextlib import asynccontextmanager
from fastapi import FastAPI
from src.api.router import rag_generator, retriever, router
from src.core.logger import logger
from fastapi.openapi.utils import get_openapi

@asynccontextmanager
async def lifespan(app: FastAPI):
    retriever.open()
    logger.info(f"api.ready chunks={retriever.store.count()}")
    try:
        yield
    finally:
        await rag_generator.llm_service.close()
        retriever.close()

app = FastAPI(
    title="LLM Service",
    description="Локальная RAG-система на базе Weaviate, llama.cpp и GigaChat",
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