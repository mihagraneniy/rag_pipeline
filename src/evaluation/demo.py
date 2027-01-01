"""Demo-ответы: прогоняет вопросы через весь пайплайн и собирает отчёт в Markdown."""

from collections.abc import AsyncIterator

from src.core.config import settings
from src.evaluation.retrieval import Question
from src.service.rag.pipeline import RAGPipeline

REASONS = {
    "weak_context": "похожих документов нет, модель не вызывалась",
    "not_in_documents": "модель не нашла ответа во фрагментах",
    "no_citations": "модель ответила без ссылок, ответ не показан",
    "invalid_citations": "модель сослалась на несуществующий фрагмент, ответ не показан",
}


def _quote(text: str) -> str:
    return "\n".join(f"> {line}".rstrip() for line in text.splitlines())


async def demo_report(
    pipeline: RAGPipeline, questions: list[Question], provider: str | None = None
) -> AsyncIterator[str]:
    """Отдаёт отчёт частями: на процессоре каждый ответ занимает заметное время."""
    client = pipeline.llm.providers[provider or settings.llm_provider]
    yield (
        "# Demo-ответы\n\n"
        "Файл создан командой `python -m src.cli demo`, ответы не редактировались.\n\n"
        f"- Модель: `{client.model}`\n"
        f"- Embeddings: `{settings.embedding_model}`\n"
        f"- top_k = {settings.top_k}, alpha = {settings.search_alpha}, "
        f"порог = {settings.min_relevance}\n"
    )
    for number, item in enumerate(questions, start=1):
        result = await pipeline.ask(item.question, provider=provider)
        plain = await pipeline.ask_without_context(item.question, provider=provider)
        status = "да" if result.grounded else f"нет — {REASONS[result.reason]}"
        score = "—" if result.best_score is None else f"{result.best_score:.3f}"
        lines = [
            f"\n## {number}. {item.question}\n",
            f"**Ожидалось:** {item.expected or f'отказ ({item.note})'}\n",
            f"**Ответ RAG:**\n\n{_quote(result.answer)}\n",
            f"Опирается на документы: {status}. Близость: {score}.\n",
        ]
        cited = [source for source in result.sources if source.cited]
        if cited:
            lines.append("Источники:\n")
            lines += [f"- [{s.number}] `{s.source_name}`, чанк {s.chunk_id}" for s in cited]
            lines.append("")
        lines.append(
            "<details><summary>Та же модель без поиска</summary>\n\n"
            f"{_quote(plain)}\n\n</details>\n"
        )
        yield "\n".join(lines)
