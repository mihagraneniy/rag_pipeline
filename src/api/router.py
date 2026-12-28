# src/api/router.py (в начале файла)

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from typing import List
import uuid
import time

from src.api.schemas import (
    DocumentUploadRequest, DocumentUploadResponse,
    AskRequest, AskResponse, SourceInfo,
    BatchUploadResponse, FileUploadResult
)
from src.api.dependencies import get_llm_service
from src.service.llm.service import LLMService
from src.service.rag.chunking import Chunker
from src.service.rag.loader import DocumentError, clean_text, parse_document
from src.service.rag.schemas import Document
from src.service.rag.hybrid_search import HybridSearch
from src.service.rag.generation import RAGGeneration
from src.core.logger import logger

router = APIRouter()

# Инициализируем RAG-компоненты один раз
chunker = Chunker()
hybrid_search = HybridSearch()
rag_generator = RAGGeneration()


def index_document(document: Document) -> DocumentUploadResponse:
    """Режет документ на чанки и сохраняет их в гибридный индекс."""
    chunks = chunker.split_document(document)
    hybrid_search.index_documents(
        [chunk.text for chunk in chunks],
        [
            {
                "source": chunk.source_name,
                "chunk_index": chunk.chunk_id,
                "document_id": chunk.document_id,
            }
            for chunk in chunks
        ],
    )
    return DocumentUploadResponse(
        status="success",
        chunks_count=len(chunks),
        document_id=document.document_id,
    )


async def index_file(file: UploadFile) -> DocumentUploadResponse:
    """Читает загруженный файл и индексирует его. Плохой файл -> DocumentError."""
    # TODO(день 3): постоянный document_id, чтобы повторная загрузка не плодила дубли
    document = parse_document(await file.read(), str(uuid.uuid4()), file.filename or "unknown")
    return index_document(document)


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(request: DocumentUploadRequest):
    """Загрузка текста: очистка, разбиение на чанки, индексация."""
    text = clean_text(request.text)
    if not text:
        raise HTTPException(status_code=400, detail="в запросе нет текста")

    try:
        return index_document(
            Document(
                document_id=str(uuid.uuid4()),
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
    1. Гибридный поиск (Dense + BM25) с объединением через RRF
    2. Извлечение текстов найденных чанков
    3. Генерация ответа через LLM на основе контекста
    """
    start_time = time.perf_counter()

    try:
        logger.info(f"Question: {request.query[:100]}...")

        # 1. Гибридный поиск
        search_results = hybrid_search.search(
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
        contexts = [r["text"] for r in search_results]

        # 3. Генерируем ответ через LLM
        generation_result = await rag_generator.generate(
            query=request.query,
            contexts=contexts,
            provider=request.provider
        )

        # 4. Формируем список источников
        sources = [
            SourceInfo(
                text=r["text"],
                score=r["score"],
                source=r["payload"].get("source"),
                chunk_index=r["payload"].get("chunk_index")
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


@router.get("/rag/health")
async def rag_health_check():
    """
    Проверка работоспособности RAG-компонентов:
    - Qdrant доступен
    - Модель эмбеддинга загружена
    """
    health_status = {
        "qdrant": "ok",
        "embedding_model": "ok",
        "bm25": "ok"
    }

    # Проверяем Qdrant
    try:
        from src.service.rag.qdrant_service import QdrantService
        qdrant = QdrantService()
        collections = qdrant.client.get_collections()
        health_status["qdrant"] = f"ok (collections: {len(collections.collections)})"
    except Exception as e:
        health_status["qdrant"] = f"error: {str(e)}"

    # Проверяем модель эмбеддинга
    try:
        from src.service.rag.embedding import EmbeddingService
        embedding = EmbeddingService()
        test_vector = embedding.encode("test")
        health_status["embedding_model"] = f"ok (dimension: {len(test_vector)})"
    except Exception as e:
        health_status["embedding_model"] = f"error: {str(e)}"

    # Проверяем BM25
    try:
        from src.service.rag.bm25 import BM25Service
        bm25 = BM25Service()
        bm25.fit(["test"])
        bm25.search("test", top_k=1)
        health_status["bm25"] = "ok"
    except Exception as e:
        health_status["bm25"] = f"error: {str(e)}"

    return health_status