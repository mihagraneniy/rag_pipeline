"""Модели, которые ходят между этапами пайплайна."""

from typing import Literal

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
    """Найденный чанк. Порядок в выдаче задаёт гибридный поиск, а не score."""

    score: float  # косинусная близость к вопросу, 1 = совпадение


class Source(RetrievedChunk):
    number: int  # номер фрагмента, на него ссылается ответ: [1]
    cited: bool  # модель сослалась на этот фрагмент


# Если причина есть, вместо текста модели возвращается NO_ANSWER
# weak_context      — ничего похожего на вопрос не нашлось, LLM не вызывалась
# not_in_documents  — модель прочитала фрагменты и не нашла в них ответа
# no_citations      — модель ответила без ссылок
# invalid_citations — хотя бы одна ссылка ведёт на несуществующий фрагмент
Reason = Literal["weak_context", "not_in_documents", "no_citations", "invalid_citations"]


class RAGAnswer(BaseModel):
    answer: str
    grounded: bool  # ссылки есть, и все ведут на найденные фрагменты
    reason: Reason | None = None  # почему grounded = false
    best_score: float | None = None
    sources: list[Source] = []
    model: str | None = None
    tokens: int = 0
    ms: float = 0
