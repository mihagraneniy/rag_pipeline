"""Модели, которые ходят между этапами пайплайна."""

from pydantic import BaseModel


class Document(BaseModel):
    document_id: str
    source_name: str
    text: str

    @property
    def length(self) -> int:
        return len(self.text)


class Chunk(BaseModel):
    document_id: str
    source_name: str
    chunk_id: int  # порядковый номер чанка внутри документа, с нуля
    text: str


class RetrievedChunk(Chunk):
    score: float  # косинусная близость к вопросу, 1 = совпадение
