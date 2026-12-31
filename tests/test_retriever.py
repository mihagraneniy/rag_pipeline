"""Индексация и API на подставных Weaviate и модели: сеть и torch не нужны."""

import asyncio
import io

import pytest
from fastapi import HTTPException, Response, UploadFile

from src.api import router as api
from src.api.schemas import DocumentUploadRequest
from src.core.config import settings
from src.service.rag.retriever import Retriever, embedding_text
from src.service.rag.schemas import Chunk, Document, RetrievedChunk


class FakeEmbedding:
    model = object()
    model_name = "fake"

    def __init__(self):
        self.passages: list[str] = []

    def encode_passages(self, texts):
        self.passages += texts
        return [[1.0, 0.0] for _ in texts]

    def encode_query(self, text):
        return [1.0, 0.0]


class FakeStore:
    def __init__(self):
        self.documents: dict[str, list[Chunk]] = {}

    def replace_document(self, chunks, vectors):
        assert len(chunks) == len(vectors)
        self.documents[chunks[0].document_id] = chunks

    def count(self, document_id=None):
        return sum(len(c) for d, c in self.documents.items() if document_id in (None, d))

    def search(self, query, vector, limit, alpha, document_id=None):
        chunks = [c for d, cs in self.documents.items() if document_id in (None, d) for c in cs]
        return [RetrievedChunk(**c.model_dump(), score=0.9) for c in chunks[:limit]]


@pytest.fixture
def retriever(monkeypatch) -> Retriever:
    fake = Retriever(store=FakeStore(), embedding=FakeEmbedding())
    monkeypatch.setattr(api.pipeline, "retriever", fake)
    return fake


def upload(name: str, data: bytes):
    return asyncio.run(api.upload_file(UploadFile(io.BytesIO(data), filename=name)))


def test_embedding_text_contains_document_name() -> None:
    chunk = Chunk(
        document_id="x", source_name="2026-04-02_ДС-3_к_договору.txt", chunk_id=0, text="Пункт 3.1"
    )
    assert embedding_text(chunk) == "2026-04-02 ДС-3 к договору\nПункт 3.1"


def test_index_document_keeps_original_text(retriever) -> None:
    document = Document(document_id="a.txt", source_name="a.txt", text="Цена 100 руб.")
    assert retriever.index_document(document) == 1
    assert retriever.store.documents["a.txt"][0].text == "Цена 100 руб."
    assert retriever.embedding.passages == ["a\nЦена 100 руб."]


def test_search_on_empty_base_returns_nothing(retriever) -> None:
    assert retriever.search("Какая цена?") == []
    assert retriever.search("   ") == []


def test_same_file_twice_gives_no_duplicates(retriever) -> None:
    first = upload("договор.txt", "Цена 100 руб.".encode())
    second = upload("договор.txt", "Цена 200 руб.".encode("cp1251"))
    assert first.document_id == second.document_id == "договор.txt"
    assert retriever.store.count() == 1
    assert retriever.store.documents["договор.txt"][0].text == "Цена 200 руб."


def test_texts_without_source_do_not_replace_each_other(retriever) -> None:
    for text in ("первый", "второй", "первый"):
        asyncio.run(api.upload_document(DocumentUploadRequest(text=text)))
    assert retriever.store.count() == 2


def test_too_big_file_is_rejected(retriever, monkeypatch) -> None:
    monkeypatch.setattr(settings, "max_upload_mb", 0)
    with pytest.raises(HTTPException) as error:
        upload("договор.txt", b"text")
    assert error.value.status_code == 400
    assert retriever.store.count() == 0


def test_batch_upload_keeps_good_files(retriever) -> None:
    files = [
        UploadFile(io.BytesIO("Цена 100 руб.".encode()), filename="a.txt"),
        UploadFile(io.BytesIO(b"x"), filename="b.exe"),
    ]
    report = asyncio.run(api.upload_files(files))
    assert (report.successful, report.failed) == (1, 1)
    assert "неподдерживаемый формат" in report.results[1].error


def test_health_reports_unavailable_weaviate(retriever, monkeypatch) -> None:
    response = Response()
    assert api.rag_health_check(response)["weaviate"] == "ok"
    assert response.status_code == 200

    def broken(document_id=None):
        raise RuntimeError("нет связи")

    monkeypatch.setattr(retriever.store, "count", broken)
    assert api.rag_health_check(response)["weaviate"] == "error"
    assert response.status_code == 503
