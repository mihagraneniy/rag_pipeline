from qdrant_client import QdrantClient

from src.core.config import settings


def get_qdrant_client() -> QdrantClient:
    """Создаёт клиент для подключения к Qdrant."""
    client = QdrantClient(
        url=settings.qdrant_url,
    )
    return client
