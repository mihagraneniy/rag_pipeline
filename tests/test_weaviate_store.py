"""Проверки на настоящем Weaviate. Включаются переменной WEAVIATE_TESTS=1.

Работают в отдельной коллекции TestChunk, рабочие данные не трогают.
"""

import os

import pytest

from src.service.rag.schemas import Chunk
from src.service.rag.weaviate_store import WeaviateStore

pytestmark = pytest.mark.skipif(
    os.getenv("WEAVIATE_TESTS") != "1", reason="нужен запущенный Weaviate и WEAVIATE_TESTS=1"
)


@pytest.fixture
def store():
    store = WeaviateStore(collection_name="TestChunk")
    store.connect()
    store.drop_collection()
    store.ensure_collection()
    yield store
    store.drop_collection()
    store.close()


def make_chunks(document_id: str, *texts: str) -> list[Chunk]:
    return [
        Chunk(document_id=document_id, source_name=document_id, chunk_id=i, text=text)
        for i, text in enumerate(texts)
    ]


def search(store, vector, query="слово", limit=5, alpha=1.0, document_id=None):
    return store.search(query, vector, limit, alpha, document_id)


def test_ensure_collection_is_repeatable(store) -> None:
    store.ensure_collection()
    assert store.count() == 0
    assert search(store, [1.0, 0.0]) == []


def test_repeated_load_replaces_document(store) -> None:
    vectors = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    store.replace_document(make_chunks("ДС-1.txt", "а", "б", "в"), vectors)
    store.replace_document(make_chunks("ДС-1.txt", "а", "б", "в"), vectors)
    assert store.count() == 3

    # Новая версия короче: лишние чанки удалены, текст обновлён
    store.replace_document(make_chunks("ДС-1.txt", "новый"), [[1.0, 0.0]])
    assert store.count() == 1
    assert search(store, [1.0, 0.0])[0].text == "новый"


def test_shorter_version_does_not_touch_similar_document(store) -> None:
    store.replace_document(make_chunks("ДС-1.txt", "а", "б"), [[1.0, 0.0], [0.0, 1.0]])
    store.replace_document(make_chunks("ДС-1 копия.txt", "а", "б"), [[1.0, 0.0], [0.0, 1.0]])
    store.replace_document(make_chunks("ДС-1.txt", "а"), [[1.0, 0.0]])
    assert store.count("ДС-1.txt") == 1
    assert store.count("ДС-1 копия.txt") == 2


def test_search_returns_score_and_metadata(store) -> None:
    store.replace_document(make_chunks("a.txt", "близко", "далеко"), [[1.0, 0.0], [0.0, 1.0]])
    store.replace_document(make_chunks("b.txt", "другой"), [[1.0, 0.1]])

    best, *rest = search(store, [1.0, 0.0], limit=3)
    assert (best.document_id, best.source_name, best.chunk_id) == ("a.txt", "a.txt", 0)
    assert best.score == pytest.approx(1.0, abs=1e-4)
    assert rest[-1].score == pytest.approx(0.0, abs=1e-4)
    assert {c.document_id for c in search(store, [1.0, 0.0], document_id="b.txt")} == {"b.txt"}


def test_hybrid_search_finds_exact_number(store) -> None:
    chunks = make_chunks("a.txt", "договор 48-П", "договор 17-С")
    store.replace_document(chunks, [[1.0, 0.0], [0.9, 0.1]])

    # По вектору ближе первый чанк, по словам — второй
    assert search(store, [1.0, 0.0], "17-С", alpha=1.0)[0].chunk_id == 0
    found = search(store, [1.0, 0.0], "17-С", alpha=0.0)
    assert found[0].chunk_id == 1
    # score остаётся близостью векторов, а не оценкой гибридного поиска
    assert found[0].score == pytest.approx(0.9939, abs=1e-3)
