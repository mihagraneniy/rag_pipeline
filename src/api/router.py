"""HTTP API: загрузка документов, вопросы, состояние сервиса."""

import uuid
from pathlib import PurePath

from fastapi import APIRouter, File, HTTPException, Response, UploadFile
from fastapi.concurrency import run_in_threadpool

from src.api.schemas import (
    AskRequest,
    AskResponse,
    BatchUploadResponse,
    DocumentUploadRequest,
    DocumentUploadResponse,
    FileUploadResult,
    SourceInfo,
)
from src.core.config import settings
from src.core.logger import logger
from src.service.llm.errors import LLMError
from src.service.rag.loader import DocumentError, clean_text, parse_document
from src.service.rag.pipeline import RAGPipeline
from src.service.rag.schemas import Document

router = APIRouter()

# Один экземпляр на приложение. Weaviate и модель подключаются в lifespan (src/main.py)
pipeline = RAGPipeline()

INTERNAL_ERROR = "внутренняя ошибка, подробности в логе API"


async def index_document(document: Document) -> DocumentUploadResponse:
    """Индексирует документ. Документ с тем же document_id заменяется."""
    chunks_count = await run_in_threadpool(pipeline.retriever.index_document, document)
    return DocumentUploadResponse(
        status="success", chunks_count=chunks_count, document_id=document.document_id
    )


async def index_file(file: UploadFile) -> DocumentUploadResponse:
    """Читает загруженный файл и индексирует его. Плохой файл -> DocumentError."""
    # id — имя файла, как и у документов из knowledge_base/: повторная загрузка
    # заменяет документ, а не создаёт дубль
    filename = PurePath(file.filename or "").name
    if not filename:
        raise DocumentError("у файла нет имени")
    limit = settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise DocumentError(f"файл больше {settings.max_upload_mb} МБ")
    return await index_document(await run_in_threadpool(parse_document, data, filename, filename))


@router.post("/ask", response_model=AskResponse, tags=["Вопросы"])
async def ask_question(request: AskRequest):
    """Ответ по базе знаний со ссылками на фрагменты документов.

    Если подходящих документов нет, `grounded` = false, и модель ничего не придумывает.
    """
    try:
        result = await pipeline.ask(
            request.query, request.top_k, request.document_id, request.provider
        )
    except LLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("ask.failed")
        raise HTTPException(status_code=500, detail=INTERNAL_ERROR) from exc

    return AskResponse(
        answer=result.answer,
        grounded=result.grounded,
        reason=result.reason,
        best_score=result.best_score,
        sources=[SourceInfo(**source.model_dump()) for source in result.sources],
        model_used=result.model,
        tokens_used=result.tokens,
        processing_time_ms=round(result.ms, 2),
    )


@router.post("/upload", response_model=DocumentUploadResponse, tags=["Документы"])
async def upload_document(request: DocumentUploadRequest):
    """Загрузка текста."""
    text = clean_text(request.text)
    if not text:
        raise HTTPException(status_code=400, detail="в запросе нет текста")

    # Без source id зависит от текста, иначе все безымянные тексты затёрли бы друг друга
    document_id = request.source or str(uuid.uuid5(uuid.NAMESPACE_URL, text))
    document = Document(
        document_id=document_id, source_name=request.source or "без имени", text=text
    )
    try:
        return await index_document(document)
    except Exception as exc:
        logger.exception("upload.failed")
        raise HTTPException(status_code=500, detail=INTERNAL_ERROR) from exc


@router.post("/upload/file", response_model=DocumentUploadResponse, tags=["Документы"])
async def upload_file(file: UploadFile = File(description="Файл .txt, .md, .pdf или .docx")):
    """Загрузка одного файла."""
    try:
        return await index_file(file)
    except DocumentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("upload.failed")
        raise HTTPException(status_code=500, detail=INTERNAL_ERROR) from exc


@router.post("/upload/files", response_model=BatchUploadResponse, tags=["Документы"])
async def upload_files(
    files: list[UploadFile] = File(description="Файлы .txt, .md, .pdf или .docx"),
):
    """Загрузка нескольких файлов: плохой файл не мешает остальным."""
    results = []
    for file in files:
        filename = file.filename or "без имени"
        try:
            done = await index_file(file)
        except DocumentError as exc:
            results.append(FileUploadResult(filename=filename, status="error", error=str(exc)))
        except Exception:
            logger.exception(f"upload.failed file={filename!r}")
            results.append(
                FileUploadResult(filename=filename, status="error", error=INTERNAL_ERROR)
            )
        else:
            results.append(
                FileUploadResult(
                    filename=filename,
                    status="success",
                    chunks_count=done.chunks_count,
                    document_id=done.document_id,
                )
            )

    successful = sum(result.status == "success" for result in results)
    return BatchUploadResponse(
        total_files=len(files),
        successful=successful,
        failed=len(files) - successful,
        results=results,
    )


@router.get("/llm/providers", tags=["Состояние"])
async def llm_providers():
    """Какие модели можно выбрать в /ask и почему какая-то недоступна."""
    return await pipeline.llm.describe()


@router.get("/rag/health", tags=["Состояние"])
def rag_health_check(response: Response):
    """Доступен ли Weaviate и загружена ли модель embeddings. Если нет — код 503."""
    embedding = pipeline.retriever.embedding
    model_ready = embedding.model is not None
    health = {
        "weaviate": "ok",
        "chunks": None,
        "embedding_model": embedding.model_name if model_ready else "не загружена",
    }
    try:
        health["chunks"] = pipeline.retriever.store.count()
    except Exception:
        logger.exception("health.failed")
        health["weaviate"] = "error"

    if health["weaviate"] != "ok" or not model_ready:
        response.status_code = 503
    return health
