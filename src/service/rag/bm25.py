from typing import List

from rank_bm25 import BM25Okapi

from src.core.logger import logger


class BM25Service:
    def __init__(self):
        self.documents: List[str] = []
        self.document_ids: List[str | None] = []
        self.tokenized_documents: List[List[str]] = []
        self.bm25 = None

    def fit(
        self,
        documents: List[str],
        document_ids: List[str | None] | None = None,
    ) -> None:
        if not documents:
            raise ValueError("Список документов не может быть пустым")

        if document_ids is None:
            document_ids = [None] * len(documents)

        if len(document_ids) != len(documents):
            raise ValueError(
                "Количество document_ids должно совпадать с количеством документов"
            )

        self.documents = documents
        self.document_ids = document_ids

        self.tokenized_documents = [
            document.lower().split()
            for document in documents
        ]

        self.bm25 = BM25Okapi(self.tokenized_documents)

        logger.info(f"BM25 index built with {len(documents)} documents")

    def search(
        self,
        query: str,
        top_k: int = 5,
        document_id: str | None = None,
    ) -> List[dict]:
        if self.bm25 is None:
            raise ValueError("Сначала необходимо построить BM25 индекс")

        if not query or not query.strip():
            return []

        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        results = []

        for index in ranked_indices:
            if document_id is not None and self.document_ids[index] != document_id:
                continue

            results.append({
                "document": self.documents[index],
                "score": float(scores[index]),
                "document_id": self.document_ids[index],
            })

            if len(results) >= top_k:
                break

        return results
