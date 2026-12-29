# src/api/router.py (в начале файла)

from fastapi import APIRouter, Depends, HTTPException, Response, UploadFile, File
from pathlib import PurePath
from typing import List
import uuid
import time

from src.api.schemas import (
    DocumentUploadRequest, DocumentUploadResponse,
    AskRequest, AskResponse, SourceInfo,
    BatchUploadResponse, FileUploadResult
)
from src.api.dependencies import get_llm_service
from src.service.llm.errors import LLMError
from src.service.llm.service import LLMService
from src.service.rag.loader import DocumentError, clean_text, parse_document
from src.service.rag.schemas import Document
from src.service.rag.retriever import Retriever
from src.service.rag.generation import RAGGeneration
from src.core.logger import logger

router = APIRouter()

# Один экземпляр на приложение. Weaviate и модель подключаются в lifespan (src/main.py)
retriever = Retriever()
rag_generator = RAGGeneration()


def index_document(document: Document) -> DocumentUploadResponse:
    """Индексирует документ. Документ с тем же document_id заменяется."""
    return DocumentUploadResponse(
        status="success",
        chunks_count=retriever.index_document(document),
        document_id=document.document_id,
    )


async def index_file(file: UploadFile) -> DocumentUploadResponse:
    """Читает загруженный файл и индексирует его. Плохой файл -> DocumentError."""
    # id — имя файла, как и у документов из knowledge_base/: повторная загрузка
    # заменяет документ, а не создаёт дубль
    filename = PurePath(file.filename or "").name
    if not filename:
        raise DocumentError("у файла нет имени")
    document = parse_document(await file.read(), filename, filename)
    return index_document(document)


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(request: DocumentUploadRequest):
    """Загрузка текста: очистка, разбиение на чанки, индексация."""
    text = clean_text(request.text)
    if not text:
        raise HTTPException(status_code=400, detail="в запросе нет текста")

    # Без source id зависит от текста, иначе все безымянные тексты затёрли бы друг друга
    document_id = request.source or str(uuid.uuid5(uuid.NAMESPACE_URL, text))
    try:
        return index_document(
            Document(
                document_id=document_id,
                source_name=request.source or "unknown",
                text=text,
            )
        )
    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to upload document: {str(e)}"
        )


@router.post("/ask", response_model=AskResponse)
async def ask_question(
    request: AskRequest,
    service: LLMService = Depends(get_llm_service)
):
    """
    Задать вопрос RAG-системе.

    Процесс:
    1. Семантический поиск в Weaviate
    2. Извлечение текстов найденных чанков
    3. Генерация ответа через LLM на основе контекста
    """
    start_time = time.perf_counter()

    try:
        logger.info(f"Question: {request.query[:100]}...")

        # 1. Семантический поиск
        search_results = retriever.search(
            query=request.query,
            top_k=request.top_k,
            document_id=request.document_id,
        )

        if not search_results:
            logger.warning("No relevant documents found")
            return AskResponse(
                answer="Не найдено релевантных документов для ответа на ваш вопрос.",
                sources=[],
                model_used="none",
                tokens_used=0,
                processing_time_ms=0
            )

        logger.info(f"Found {len(search_results)} relevant chunks")

        # 2. Извлекаем тексты чанков для контекста
        contexts = [r.text for r in search_results]

        # 3. Генерируем ответ через LLM
        generation_result = await rag_generator.generate(
            query=request.query,
            contexts=contexts,
            provider=request.provider
        )

        # 4. Формируем список источников
        sources = [
            SourceInfo(
                text=r.text,
                score=r.score,
                document_id=r.document_id,
                source_name=r.source_name,
                chunk_id=r.chunk_id,
            )
            for r in search_results
        ]

        processing_time = (time.perf_counter() - start_time) * 1000

        logger.info(f"Answer generated: model={generation_result.get('model')}")

        return AskResponse(
            answer=generation_result["response"],
            sources=sources,
            model_used=generation_result.get("model", "unknown"),
            tokens_used=generation_result.get("tokens_used", 0),
            processing_time_ms=round(processing_time, 2)
        )

    except LLMError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"Ask error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process question: {str(e)}"
        )


@router.post("/upload/file", response_model=DocumentUploadResponse)
async def upload_file(
    file: UploadFile = File(..., description="Файл .txt, .md, .pdf или .docx"),
):
    """Загрузка одного файла в RAG-систему."""
    try:
        return await index_file(file)
    except DocumentError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"File upload error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process file: {str(e)}"
        )


@router.post("/upload/files", response_model=BatchUploadResponse)
async def upload_files(
    files: List[UploadFile] = File(..., description="Файлы .txt, .md, .pdf или .docx"),
):
    """Массовая загрузка: плохой файл не мешает остальным."""
    results = []

    for file in files:
        filename = file.filename or "unknown"
        try:
            response = await index_file(file)
            results.append(FileUploadResult(
                filename=filename,
                status="success",
                chunks_count=response.chunks_count,
                document_id=response.document_id
            ))
        except Exception as e:
            logger.error(f"Batch upload error ({filename!r}): {e}")
            results.append(FileUploadResult(
                filename=filename,
                status="error",
                error=str(e)
            ))

    successful = sum(result.status == "success" for result in results)
    return BatchUploadResponse(
        total_files=len(files),
        successful=successful,
        failed=len(files) - successful,
        results=results
    )


@router.get("/llm/providers")
async def llm_providers():
    """Какие модели можно выбрать в /ask и почему какая-то недоступна."""
    return await rag_generator.llm_service.describe()


@router.get("/rag/health")
def rag_health_check(response: Response):
    """Доступен ли Weaviate и загружена ли модель embeddings. Если нет — код 503."""
    model_ready = retriever.embedding.model is not None
    health = {
        "weaviate": "ok",
        "chunks": None,
        "embedding_model": retriever.embedding.model_name if model_ready else "не загружена",
    }
    try:
        health["chunks"] = retriever.store.count()
    except Exception as e:
        logger.error(f"Health error: {e}")
        health["weaviate"] = "error"

    if health["weaviate"] != "ok" or not model_ready:
        response.status_code = 503
    return health
