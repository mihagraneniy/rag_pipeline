"""Оценка поиска на вопросах с известными документами."""

import json
from pathlib import Path

from pydantic import BaseModel

from src.core.config import settings
from src.service.rag.retriever import Retriever

QUESTIONS_FILE = Path(__file__).with_name("questions.json")


class Question(BaseModel):
    question: str
    expected: str | None  # None — в базе нет ответа
    documents: list[str]  # все эти документы нужны для полного ответа
    note: str | None = None
    off_topic: bool = False  # вопрос не по теме базы: должен отсеяться порогом


class RetrievalReport(BaseModel):
    recall: float  # средняя доля нужных документов в выдаче
    mrr: float  # насколько высоко стоит первый нужный документ, 1 = всегда первый
    lost: list[str]  # вопросы с ответом, которые порог отсёк по ошибке
    passed: list[str]  # вопросы не по теме, которые порог пропустил


def load_questions() -> list[Question]:
    return [Question(**item) for item in json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))]


def evaluate(
    retriever: Retriever,
    questions: list[Question],
    top_k: int | None = None,
    alpha: float | None = None,
    verbose: bool = True,
) -> RetrievalReport:
    recalls, ranks, lost, passed = [], [], [], []
    for item in questions:
        found = retriever.search(item.question, top_k or settings.top_k, alpha=alpha)
        best = max((chunk.score for chunk in found), default=0.0)
        relevant = best >= settings.min_relevance
        names = [chunk.source_name for chunk in found]
        line = f"score={best:.3f} {'  ' if relevant else '< '}"

        if item.documents:
            hits = [name for name in item.documents if name in names]
            recalls.append(len(hits) / len(item.documents))
            positions = [names.index(name) + 1 for name in hits]
            ranks.append(1 / min(positions) if positions else 0.0)
            if not relevant:
                lost.append(item.question)
            line += f"документы {len(hits)}/{len(item.documents)}  {item.question}"
        else:
            if item.off_topic and relevant:
                passed.append(item.question)
            line += f"ответа нет      {item.question}"
        if verbose:
            print(line)

    return RetrievalReport(
        recall=sum(recalls) / len(recalls) if recalls else 0.0,
        mrr=sum(ranks) / len(ranks) if ranks else 0.0,
        lost=lost,
        passed=passed,
    )
