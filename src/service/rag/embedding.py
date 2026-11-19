from typing import List

from sentence_transformers import SentenceTransformer

from src.core.config import settings
from src.core.logger import logger


class EmbeddingService:
    def __init__(self):
        self.model_name = settings.embedding_model
        self.dimension = settings.embedding_dimension
        self.model = None
        self._load_model()

    def _load_model(self):
        try:
            self.model = SentenceTransformer(self.model_name)
            logger.info(f"Embedding model loaded: {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise

    def encode(self, text: str) -> List[float]:
        if not self.model:
            raise ValueError("Model not loaded")

        embedding = self.model.encode(text)
        return embedding.tolist()

    def encode_batch(self, texts: List[str]) -> List[List[float]]:
        if not self.model:
            raise ValueError("Model not loaded")

        embeddings = self.model.encode(texts)
        return embeddings.tolist()

    def get_dimension(self) -> int:
        return self.dimension