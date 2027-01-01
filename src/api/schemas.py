"""Запросы и ответы API."""

from typing import Literal

from pydantic import BaseModel, Field

from src.core.config import settings
from src.service.rag.schemas import Reason


class DocumentUploadRequest(BaseModel):
    text: str = Field(description="Текст документа", min_length=1)
    source: str | None = Field(None, description="Имя документа. Документ с тем же именем заменится")


class DocumentUploadResponse(BaseModel):
    status: str = Field(description="success")
    chunks_count: int = Field(description="Количество созданных чанков")
    document_id: str = Field(description="Идентификатор документа")


class FileUploadResult(BaseModel):
    filename: str
    status: Literal["success", "error"]
    chunks_count: int = 0
    document_id: str | None = None
    error: str | None = None


class BatchUploadResponse(BaseModel):
    total_files: int
    successful: int
    failed: int
    results: list[FileUploadResult]


class AskRequest(BaseModel):
    query: str = Field(description="Вопрос", min_length=1, max_length=2000)
    top_k: int = Field(settings.top_k, ge=1, le=20, description="Сколько чанков искать")
    provider: Literal["local", "gigachat"] | None = Field(
        None, description="Модель: local (llama.cpp) или gigachat (API). Пусто — LLM_PROVIDER"
    )
    document_id: str | None = Field(None, description="Искать только в этом документе")


class SourceInfo(BaseModel):
    number: int = Field(description="Номер фрагмента: на него указывает ссылка [1] в ответе")
    cited: bool = Field(description="Модель сослалась на этот фрагмент")
    score: float = Field(description="Косинусная близость к вопросу, 1 = совпадение")
    document_id: str = Field(description="Идентификатор документа")
    source_name: str = Field(description="Имя документа")
    chunk_id: int = Field(description="Номер чанка в документе, с нуля")
    text: str = Field(description="Текст чанка")


class AskResponse(BaseModel):
    answer: str = Field(description="Ответ со ссылками на фрагменты")
    grounded: bool = Field(description="true — все ссылки ответа ведут на найденные фрагменты")
    reason: Reason | None = Field(
        None,
        description=(
            "Почему grounded = false: weak_context — похожих документов нет, "
            "not_in_documents — во фрагментах нет ответа, no_citations — модель ответила "
            "без ссылок, invalid_citations — сослалась на несуществующий фрагмент"
        ),
    )
    best_score: float | None = Field(None, description="Близость лучшего фрагмента")
    sources: list[SourceInfo] = Field(description="Фрагменты, которые видела модель")
    model_used: str | None = Field(description="Модель. Пусто, если LLM не вызывалась")
    tokens_used: int
    processing_time_ms: float
