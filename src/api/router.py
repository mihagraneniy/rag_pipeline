# src/api/router.py (в начале файла)

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from typing import Optional, List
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
from src.service.rag.hybrid_search import HybridSearch
from src.service.rag.generation import RAGGeneration
from src.core.logger import logger

router = APIRouter()

# Инициализируем RAG-компоненты один раз
chunker = Chunker()
hybrid_search = HybridSearch()
rag_generator = RAGGeneration()

# src/api/router.py

@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(
    request: DocumentUploadRequest,
    service: LLMService = Depends(get_llm_service)
):
    """
    Загрузка документа в RAG-систему.

    Процесс:
    1. Разбиваем текст на чанки
    2. Генерируем эмбеддинги для каждого чанка
    3. Сохраняем в Qdrant (векторы + текст + метаданные)
    4. Индексируем для BM25
    """
    try:
        logger.info(f"Uploading document: source={request.source}")

        # 1. Разбиваем текст на чанки
        chunks = chunker.split_by_tokens(request.text)

        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="Text is too short. Please provide at least 1 sentence."
            )

        logger.info(f"Text split into {len(chunks)} chunks")

        # 2. Создаём метаданные для каждого чанка
        doc_id = str(uuid.uuid4())
        metadata = [
            {
                "source": request.source or "unknown",
                "chunk_index": i,
                "document_id": doc_id
            }
            for i in range(len(chunks))
        ]

        # 3. Индексируем в гибридный поиск (Qdrant + BM25)
        hybrid_search.index_documents(chunks, metadata)

        logger.info(f"Document indexed: doc_id={doc_id}, chunks={len(chunks)}")

        return DocumentUploadResponse(
            status="success",
            chunks_count=len(chunks),
            document_id=doc_id
        )
    except HTTPException:
        raise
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


import tempfile
import os
from pathlib import Path

# Для извлечения текста из разных форматов
# pip install pypdf python-docx

@router.post("/upload/file", response_model=DocumentUploadResponse)
async def upload_file(
    file: UploadFile = File(..., description="Файл для загрузки"),
    service: LLMService = Depends(get_llm_service)
):
    """
    Загрузка файла в RAG-систему.

    Поддерживаемые форматы:
    - .txt — текстовые файлы
    - .pdf — PDF-документы
    - .docx — Word-документы
    """
    try:
        # 1. Проверяем формат файла
        allowed_extensions = ['.txt', '.pdf', '.docx']
        ext = Path(file.filename).suffix.lower()

        if ext not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file format: {ext}. Allowed: {allowed_extensions}"
            )

        # 2. Сохраняем файл во временную папку
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_path = tmp_file.name

        # 3. Извлекаем текст в зависимости от формата
        try:
            if ext == '.txt':
                with open(tmp_path, 'r', encoding='utf-8') as f:
                    text = f.read()

            elif ext == '.pdf':
                from pypdf import PdfReader
                reader = PdfReader(tmp_path)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() or ""

            elif ext == '.docx':
                from docx import Document
                doc = Document(tmp_path)
                text = "\n".join([p.text for p in doc.paragraphs])

            else:
                raise ValueError(f"Unsupported format: {ext}")

        finally:
            # Удаляем временный файл
            os.unlink(tmp_path)

        if not text.strip():
            raise HTTPException(
                status_code=400,
                detail="File is empty or contains no readable text"
            )

        # 4. Отправляем текст на обработку
        upload_request = DocumentUploadRequest(
            text=text,
            source=file.filename
        )

        return await upload_document(upload_request, service)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"File upload error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process file: {str(e)}"
        )

@router.post("/upload/files", response_model=BatchUploadResponse)
async def upload_files(
    files: List[UploadFile] = File(..., description="Список файлов для загрузки"),
    service: LLMService = Depends(get_llm_service)
):
    """Массовая загрузка документов в RAG."""

    results = []
    successful = 0
    failed = 0

    for file in files:
        tmp_path = None

        try:
            allowed_extensions = {".txt", ".pdf", ".docx"}
            ext = Path(file.filename).suffix.lower()

            if ext not in allowed_extensions:
                raise ValueError(f"Неподдерживаемый формат: {ext}")

            content = await file.read()

            if not content:
                raise ValueError("Файл пустой")

            with tempfile.NamedTemporaryFile(
                delete=False, suffix=ext
            ) as tmp_file:
                tmp_file.write(content)
                tmp_path = tmp_file.name

            if ext == ".txt":
                text = content.decode("utf-8-sig")

            elif ext == ".pdf":
                from pypdf import PdfReader
                reader = PdfReader(tmp_path)
                text = "\n".join(
                    page.extract_text() or "" for page in reader.pages
                )

            else:
                from docx import Document
                doc = Document(tmp_path)
                text = "\n".join(p.text for p in doc.paragraphs)

            if not text.strip():
                raise ValueError("Не удалось извлечь текст из файла")

            upload_request = DocumentUploadRequest(
                text=text,
                source=file.filename
            )

            response = await upload_document(upload_request, service)

            results.append(FileUploadResult(
                filename=file.filename,
                status="success",
                chunks_count=response.chunks_count,
                document_id=response.document_id
            ))
            successful += 1

        except Exception as e:
            logger.error(f"Batch upload error ({file.filename}): {e}")

            results.append(FileUploadResult(
                filename=file.filename,
                status="error",
                error=str(e)
            ))
            failed += 1

        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

            await file.close()

    return BatchUploadResponse(
        total_files=len(files),
        successful=successful,
        failed=failed,
        results=results
    )

# src/api/router.py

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
        results = bm25.search("test", top_k=1)
        health_status["bm25"] = "ok"
    except Exception as e:
        health_status["bm25"] = f"error: {str(e)}"

    return health_status