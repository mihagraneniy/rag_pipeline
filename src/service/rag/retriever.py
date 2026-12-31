"""Индексация документов и поиск: чанки + embeddings + Weaviate."""

import time
from pathlib import PurePath

from src.core.config import settings
from src.core.logger import logger
from src.service.rag.chunking import Chunker
from src.service.rag.embedding import EmbeddingService
from src.service.rag.schemas import Chunk, Document, RetrievedChunk
from src.service.rag.weaviate_store import WeaviateStore


def embedding_text(chunk: Chunk) -> str:
    """Текст для вектора: имя документа + чанк.

    Допсоглашения похожи друг на друга, а номер и дата есть только в имени файла.
    Без него чанк «Пункт 3.1 изложить в редакции…» не знает, откуда он.
    """
    title = PurePath(chunk.source_name).stem.replace("_", " ")
    return f"{title}\n{chunk.text}"


class Retriever:
    def __init__(self, store=None, embedding=None, chunker=None):
        self.store = store or WeaviateStore()
        self.embedding = embedding or EmbeddingService()
        self.chunker = chunker or Chunker()

    def open(self) -> None:
        """Подключается к Weaviate, создаёт коллекцию и загружает модель."""
        self.store.connect()
        try:
            self.store.ensure_collection()
            self.embedding.load()
        except Exception:
            self.store.close()
            raise

    def close(self) -> None:
        self.store.close()

    def index_document(self, document: Document) -> int:
        """Индексирует документ вместо его прежней версии. Возвращает число чанков."""
        started = time.perf_counter()
        chunks = self.chunker.split_document(document)
        if not chunks:
            raise ValueError("в документе нет текста")
        vectors = self.embedding.encode_passages([embedding_text(chunk) for chunk in chunks])
        self.store.replace_document(chunks, vectors)
        ms = (time.perf_counter() - started) * 1000
        logger.info(
            f"index.done document_id={document.document_id!r} chunks={len(chunks)} ms={ms:.0f}"
        )
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = 8,
        document_id: str | None = None,
        alpha: float | None = None,
    ) -> list[RetrievedChunk]:
        """Гибридный поиск: по смыслу и по словам. На пустой базе — пустой список."""
        if not query.strip():
            return []
        found = self.store.search(
            query,
            self.embedding.encode_query(query),
            top_k,
            settings.search_alpha if alpha is None else alpha,
            document_id,
        )
        best = f"{max(chunk.score for chunk in found):.3f}" if found else "-"
        logger.info(f"retrieve.done top_k={top_k} found={len(found)} best_score={best}")
        return found
