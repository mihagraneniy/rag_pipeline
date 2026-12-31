"""Хранилище чанков в Weaviate: коллекция, запись без дублей, гибридный поиск."""

import math

import weaviate
from weaviate.classes.config import Configure, DataType, Property, Tokenization
from weaviate.classes.data import DataObject
from weaviate.classes.query import Filter, HybridFusion
from weaviate.util import generate_uuid5

from src.core.config import settings
from src.core.logger import logger
from src.service.rag.schemas import Chunk, RetrievedChunk

BATCH_SIZE = 100


def cosine(a: list[float], b: list[float]) -> float:
    return math.sumprod(a, b) / (math.hypot(*a) * math.hypot(*b))


class WeaviateStore:
    def __init__(self, collection_name: str | None = None):
        self.collection_name = collection_name or settings.weaviate_collection
        self.client: weaviate.WeaviateClient | None = None

    def connect(self) -> None:
        self.client = weaviate.connect_to_custom(
            http_host=settings.weaviate_host,
            http_port=settings.weaviate_port,
            http_secure=False,
            grpc_host=settings.weaviate_host,
            grpc_port=settings.weaviate_grpc_port,
            grpc_secure=False,
        )

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None

    def is_ready(self) -> bool:
        return self.client is not None and self.client.is_ready()

    @property
    def collection(self):
        if self.client is None:
            raise RuntimeError("нет подключения к Weaviate: сначала вызовите connect()")
        return self.client.collections.get(self.collection_name)

    def ensure_collection(self) -> None:
        """Создаёт коллекцию, если её ещё нет. Векторы считаем сами."""
        if self.client.collections.exists(self.collection_name):
            return
        self.client.collections.create(
            self.collection_name,
            vector_config=Configure.Vectors.self_provided(),
            properties=[
                # FIELD: id сравнивается целиком, а не по отдельным словам
                Property(
                    name="document_id", data_type=DataType.TEXT, tokenization=Tokenization.FIELD
                ),
                Property(name="source_name", data_type=DataType.TEXT),
                Property(name="chunk_id", data_type=DataType.INT),
                Property(name="text", data_type=DataType.TEXT),
            ],
        )
        logger.info(f"weaviate.collection_created name={self.collection_name}")

    def drop_collection(self) -> None:
        self.client.collections.delete(self.collection_name)

    def replace_document(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Записывает документ целиком вместо его прежней версии.

        UUID зависит только от document_id и chunk_id, поэтому повторная загрузка
        перезаписывает чанки. Если документ стал короче, лишний хвост удаляется.
        Удаляем после записи: при сбое документ не пропадёт из базы.
        """
        document_ids = {chunk.document_id for chunk in chunks}
        if len(document_ids) != 1:
            raise ValueError("нужны чанки ровно одного документа")
        document_id = document_ids.pop()

        objects = [
            DataObject(
                uuid=generate_uuid5(f"{document_id}#{chunk.chunk_id}"),
                properties=chunk.model_dump(),
                vector=vector,
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        collection = self.collection
        for start in range(0, len(objects), BATCH_SIZE):
            result = collection.data.insert_many(objects[start : start + BATCH_SIZE])
            if result.has_errors:
                error = next(iter(result.errors.values()))
                raise RuntimeError(
                    f"Weaviate не принял чанков: {len(result.errors)}, причина: {error.message}"
                )

        last_id = max(chunk.chunk_id for chunk in chunks)
        collection.data.delete_many(
            where=Filter.by_property("document_id").equal(document_id)
            & Filter.by_property("chunk_id").greater_than(last_id)
        )

    def count(self, document_id: str | None = None) -> int:
        """Сколько чанков в базе: всего или у одного документа."""
        result = self.collection.aggregate.over_all(
            total_count=True, filters=self._document_filter(document_id)
        )
        return result.total_count or 0

    def search(
        self,
        query: str,
        vector: list[float],
        limit: int,
        alpha: float,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Гибридный поиск: вектор ловит смысл, BM25 — точные номера вроде «48-П».

        Оценка гибридного поиска относительная: у лучшего чанка она высокая даже
        на вопрос не по теме. Поэтому score считаем отдельно, как косинусную близость.
        """
        response = self.collection.query.hybrid(
            query=query,
            vector=vector,
            alpha=alpha,
            limit=limit,
            filters=self._document_filter(document_id),
            query_properties=["text", "source_name"],
            fusion_type=HybridFusion.RELATIVE_SCORE,
            include_vector=True,
        )
        return [
            RetrievedChunk(**item.properties, score=cosine(vector, item.vector["default"]))
            for item in response.objects
        ]

    @staticmethod
    def _document_filter(document_id: str | None):
        if document_id is None:
            return None
        return Filter.by_property("document_id").equal(document_id)
