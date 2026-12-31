"""Полный цикл RAG: вопрос -> поиск -> проверка контекста -> ответ LLM -> источники."""

import re
import time

from fastapi.concurrency import run_in_threadpool

from src.core.config import settings
from src.core.logger import logger
from src.service.llm.service import LLMService
from src.service.rag.prompts import (
    NO_ANSWER,
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_NO_CONTEXT,
    build_user_prompt,
)
from src.service.rag.retriever import Retriever
from src.service.rag.schemas import RAGAnswer, RetrievedChunk, Source

# [1], [1, 2], [1][2]
_CITATION = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


def find_citations(answer: str) -> set[int]:
    """Номера фрагментов, на которые сослалась модель."""
    return {int(number) for group in _CITATION.findall(answer) for number in re.split(r"\D+", group)}


def is_refusal(answer: str) -> bool:
    return answer.strip().lower().startswith(NO_ANSWER.rstrip(".").lower())


class RAGPipeline:
    def __init__(self, retriever: Retriever | None = None, llm: LLMService | None = None):
        self.retriever = retriever or Retriever()
        self.llm = llm or LLMService()

    async def ask(
        self,
        question: str,
        top_k: int | None = None,
        document_id: str | None = None,
        provider: str | None = None,
    ) -> RAGAnswer:
        started = time.perf_counter()
        # Поиск считает embeddings на процессоре: в отдельном потоке он не блокирует API
        chunks = await run_in_threadpool(
            self.retriever.search, question, top_k or settings.top_k, document_id
        )
        best_score = max((chunk.score for chunk in chunks), default=None)

        if best_score is None or best_score < settings.min_relevance:
            logger.info(
                f"answer.weak_context best_score={best_score} threshold={settings.min_relevance}"
            )
            return RAGAnswer(
                answer=NO_ANSWER,
                grounded=False,
                reason="weak_context",
                best_score=best_score,
                ms=(time.perf_counter() - started) * 1000,
            )

        chunks = self._fit_context(chunks)
        result = await self.llm.generate(
            build_user_prompt(question, chunks), system=SYSTEM_PROMPT, provider=provider
        )
        answer = result["response"].strip()
        cited = find_citations(answer) & set(range(1, len(chunks) + 1))

        reason = None
        if not answer or is_refusal(answer):
            answer, reason, cited = NO_ANSWER, "not_in_documents", set()
        elif not cited:
            reason = "no_citations"

        ms = (time.perf_counter() - started) * 1000
        logger.info(
            f"answer.done grounded={reason is None} reason={reason} "
            f"sources={len(chunks)} cited={len(cited)} ms={ms:.0f}"
        )
        return RAGAnswer(
            answer=answer,
            grounded=reason is None,
            reason=reason,
            best_score=best_score,
            sources=[
                Source(**chunk.model_dump(), number=number, cited=number in cited)
                for number, chunk in enumerate(chunks, start=1)
            ],
            model=result["model"],
            tokens=result["tokens_used"],
            ms=ms,
        )

    async def ask_without_context(self, question: str, provider: str | None = None) -> str:
        """Ответ той же модели без поиска: показывает, что даёт retrieval."""
        result = await self.llm.generate(
            question, system=SYSTEM_PROMPT_NO_CONTEXT, provider=provider
        )
        return result["response"].strip()

    def _fit_context(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Оставляет столько лучших чанков, сколько помещается в контекст модели."""
        kept, tokens = [], 0
        for chunk in chunks:
            tokens += self.retriever.chunker.count_tokens(chunk.text)
            if kept and tokens > settings.max_context_tokens:
                logger.warning(f"context.trimmed kept={len(kept)} found={len(chunks)}")
                break
            kept.append(chunk)
        return kept
