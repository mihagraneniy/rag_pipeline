# src/api/schemas.py (добавляем)

from pydantic import BaseModel, Field
from typing import List, Literal, Optional


class DocumentUploadRequest(BaseModel):
    """Запрос на загрузку документа"""
    text: str = Field(..., description="Текст документа", min_length=1)
    source: Optional[str] = Field(None, description="Источник документа (название файла, ссылка и т.д.)")


class DocumentUploadResponse(BaseModel):
    """Ответ на загрузку документа"""
    status: str = Field(..., description="Статус операции: success / error")
    chunks_count: int = Field(..., description="Количество созданных чанков")
    document_id: str = Field(..., description="Уникальный идентификатор документа")


class FileUploadResult(BaseModel):
    """Результат загрузки отдельного файла"""
    filename: str
    status: str
    chunks_count: int = 0
    document_id: Optional[str] = None
    error: Optional[str] = None


class BatchUploadResponse(BaseModel):
    """Результат массовой загрузки"""
    total_files: int
    successful: int
    failed: int
    results: List[FileUploadResult]


class AskRequest(BaseModel):
    """Запрос на вопрос к RAG-системе"""
    query: str = Field(..., description="Вопрос пользователя", min_length=1)
    top_k: int = Field(default=5, ge=1, le=20, description="Количество возвращаемых чанков")
    provider: Optional[Literal["local", "gigachat"]] = Field(
        None, description="Модель: local (llama.cpp) или gigachat (API). Пусто — LLM_PROVIDER"
    )
    document_id: Optional[str] = Field(None, description="Идентификатор документа для ограничения поиска")

class SourceInfo(BaseModel):
    """Информация об источнике (найденном чанке)"""
    text: str = Field(..., description="Текст чанка")
    score: float = Field(..., description="Близость к вопросу, 1 = совпадение")
    document_id: str = Field(..., description="Идентификатор документа")
    source_name: str = Field(..., description="Имя документа")
    chunk_id: int = Field(..., description="Номер чанка в документе, с нуля")


class AskResponse(BaseModel):
    """Ответ RAG-системы"""
    answer: str = Field(..., description="Сгенерированный ответ")
    sources: List[SourceInfo] = Field(..., description="Источники, использованные для ответа")
    model_used: str = Field(..., description="Использованная LLM-модель")
    tokens_used: int = Field(..., description="Количество использованных токенов")
    processing_time_ms: Optional[float] = Field(None, description="Время обработки в миллисекундах")