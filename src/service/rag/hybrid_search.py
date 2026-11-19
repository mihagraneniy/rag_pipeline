import uuid
from typing import Any, Dict, List

from src.core.logger import logger
from src.service.rag.embedding import EmbeddingService
from src.service.rag.qdrant_service import QdrantService
from src.service.rag.bm25 import BM25Service


class HybridSearch:
    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.qdrant_service = QdrantService()
        self.bm25_service = BM25Service()

        self.documents: List[str] = []
        self.document_ids: List[str | None] = []
        self.document_payloads: Dict[str, Dict[str, Any]] = {}

    def restore_bm25(self) -> None:
        """Восстанавливает BM25-индекс из Qdrant."""

        stored_documents = self.qdrant_service.get_all_documents()

        if not stored_documents:
            logger.warning("В Qdrant нет документов для восстановления BM25")
            return

        documents = [
            item["text"]
            for item in stored_documents
        ]

        document_ids = [
            item["payload"].get("document_id")
            for item in stored_documents
        ]

        self.documents = documents
        self.document_ids = document_ids

        self.document_payloads = {
            item["text"]: item["payload"]
            for item in stored_documents
        }

        self.bm25_service.fit(
            self.documents,
            self.document_ids,
        )

        logger.info(
            f"BM25 восстановлен из Qdrant: {len(documents)} документов"
        )

    def fit_bm25(
        self,
        documents: List[str],
        document_ids: List[str | None] | None = None,
    ) -> None:
        """Добавляет документы и их ID в BM25-индекс."""

        if document_ids is None:
            document_ids = [None] * len(documents)

        if len(document_ids) != len(documents):
            raise ValueError(
                "Количество document_ids должно совпадать с количеством документов"
            )

        self.documents.extend(documents)
        self.document_ids.extend(document_ids)

        self.bm25_service.fit(
            self.documents,
            self.document_ids,
        )
    
    def index_documents(
        self,
        documents: List[str],
        metadata: List[Dict[str, Any]] | None = None,
    ) -> None:
        """Индексирует документы в Qdrant и BM25."""

        if not documents:
            raise ValueError("Список документов не может быть пустым")

        if metadata is None:
            metadata = [{} for _ in documents]

        if len(metadata) != len(documents):
            raise ValueError("Количество metadata должно совпадать с количеством документов")

        vectors = self.embedding_service.encode_batch(documents)

        ids = [
            uuid.uuid4().int % (2**63)
            for _ in documents
        ]

        payloads = [
            {"text": document, **meta}
            for document, meta in zip(documents, metadata)
        ]

        self.document_payloads.update({
            document: payload
            for document, payload in zip(documents, payloads)
        })

        self.qdrant_service.add_points(
            ids=ids,
            vectors=vectors,
            payloads=payloads,
        )

        document_ids = [meta.get("document_id") for meta in metadata]
        self.fit_bm25(documents, document_ids)

        logger.info(f"Successfully indexed {len(documents)} documents")


    def reciprocal_rank_fusion(
        self,
        vector_results: List[Dict[str, Any]],
        bm25_results: List[Dict[str, Any]],
        k: int = 60,
    ) -> List[Dict[str, Any]]:
        """Объединяет результаты Dense и BM25 с помощью RRF."""

        scores = {}
        documents = {}

        for rank, result in enumerate(vector_results):
            payload = result.get("payload") or {}
            document = payload.get("text", "")
            key = document

            scores[key] = scores.get(key, 0) + 1 / (k + rank + 1)
            documents[key] = {
                "text": document,
                "payload": payload,
            }

        for rank, result in enumerate(bm25_results):
            document = result["document"]
            key = document

            scores[key] = scores.get(key, 0) + 1 / (k + rank + 1)

            if key not in documents:
                documents[key] = {
                    "text": document,
                    "payload": self.document_payloads.get(key, {}),
                }

        ranked_results = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        return [
            {
                "text": documents[document]["text"],
                "score": score,
                "payload": documents[document]["payload"],
            }
            for document, score in ranked_results
        ]

    def search(self, query: str, top_k: int = 5, document_id: str | None = None) -> List[Dict[str, Any]]:
        """Выполняет гибридный поиск."""
        if not query or not query.strip():
            return []

        if not self.documents:
            raise ValueError("Сначала необходимо загрузить документы")

        query_vector = self.embedding_service.encode(query)

        vector_results = self.qdrant_service.search(
            query_vector=query_vector,
            limit=top_k,
            document_id=document_id,
        )

        bm25_results = self.bm25_service.search(
            query=query,
            top_k=top_k,
            document_id=document_id,
        )

        results = self.reciprocal_rank_fusion(
            vector_results=vector_results,
            bm25_results=bm25_results,
        )

        logger.info(f"Hybrid search returned {len(results)} results")

        return results[:top_k]
