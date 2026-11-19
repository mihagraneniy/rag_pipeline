from typing import Any, Dict, List, Optional

from qdrant_client.models import PointStruct, Filter, FieldCondition, MatchValue

from src.core.config import settings
from src.core.logger import logger
from src.core.qdrant_client import get_qdrant_client


class QdrantService:
    def __init__(self):
        self.client = get_qdrant_client()
        self.collection_name = settings.qdrant_collection_name

    def add_points(
        self,
        ids: List[int],
        vectors: List[List[float]],
        payloads: List[Dict[str, Any]],
    ) -> None:
        if not (len(ids) == len(vectors) == len(payloads)):
            raise ValueError("Количество IDs, векторов и payloads должно совпадать")

        points = [
            PointStruct(
                id=point_id,
                vector=vector,
                payload=payload,
            )
            for point_id, vector, payload in zip(ids, vectors, payloads)
        ]

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

        logger.info(f"Добавлено или обновлено точек: {len(points)}")

    def search(
        self,
        query_vector: List[float],
        limit: int = 5,
        document_id: str | None = None,
    ) -> List[Dict[str, Any]]:

        query_filter = None

        if document_id is not None:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=document_id),
                    )
                ]
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )

        results = []

        for point in response.points:
            results.append({
                "id": point.id,
                "score": point.score,
                "payload": point.payload,
            })

        return results

    def delete_points(self, ids: List[int]) -> None:
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=ids,
            wait=True,
        )

        logger.info(f"Удалено точек: {len(ids)}")

    def get_all_documents(
        self,
        batch_size: int = 100,
    ) -> List[Dict[str, Any]]:
        """Получает все документы из Qdrant с постраничной загрузкой."""

        documents = []
        offset = None

        while True:
            points, next_page_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            for point in points:
                payload = point.payload or {}
                text = payload.get("text")

                if not text:
                    continue

                documents.append({
                    "id": point.id,
                    "text": text,
                    "payload": payload,
                })

            if next_page_offset is None:
                break

            offset = next_page_offset

        logger.info(f"Получено документов из Qdrant: {len(documents)}")

        return documents
 
    def get_collection_info(self) -> Dict[str, Any]:
        info = self.client.get_collection(self.collection_name)

        return {
            "name": self.collection_name,
            "status": str(info.status),
            "points_count": info.points_count,
        }