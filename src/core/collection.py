from qdrant_client.models import Distance, VectorParams

from src.core.config import settings
from src.core.qdrant_client import get_qdrant_client


def create_collection() -> None:
    client = get_qdrant_client()

    collections = client.get_collections().collections
    collection_names = [collection.name for collection in collections]

    if settings.qdrant_collection_name in collection_names:
        print(f"Коллекция '{settings.qdrant_collection_name}' уже существует.")
        return

    client.create_collection(
        collection_name=settings.qdrant_collection_name,
        vectors_config=VectorParams(
            size=settings.embedding_dimension,
            distance=Distance.COSINE,
        ),
    )

    print(f"Коллекция '{settings.qdrant_collection_name}' успешно создана.")