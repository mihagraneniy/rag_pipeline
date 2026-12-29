"""Embeddings. Модели семейства e5 ждут разные префиксы для вопросов и документов."""

from src.core.config import settings
from src.core.logger import logger


class EmbeddingService:
    def __init__(self):
        self.model_name = settings.embedding_model
        self.model = None

    def load(self) -> None:
        # Импорт здесь: torch тяжёлый и не нужен тестам и командам load/chunks
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(self.model_name)
        logger.info(f"embed.model_loaded name={self.model_name}")

    def encode_query(self, text: str) -> list[float]:
        return self._encode([settings.embedding_query_prefix + text])[0]

    def encode_passages(self, texts: list[str]) -> list[list[float]]:
        return self._encode([settings.embedding_passage_prefix + text for text in texts])

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if self.model is None:
            raise RuntimeError("модель embeddings не загружена: сначала вызовите load()")
        return self.model.encode(texts, normalize_embeddings=True).tolist()
