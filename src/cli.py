"""Команды для работы с базой знаний. load и chunks не требуют моделей и Weaviate.

python -m src.cli load                           — список документов и их длина
python -m src.cli chunks [--source ДС-3] [-n 3]   — сводка по чанкам и примеры
python -m src.cli index [--recreate]             — загрузить базу знаний в Weaviate
python -m src.cli search "вопрос"                — найденные чанки, без LLM
python -m src.cli ask "вопрос" [--no-context]    — ответ с источниками
python -m src.cli eval [--compare]               — качество поиска на demo-вопросах
python -m src.cli demo [--output файл.md]        — ответы на demo-вопросы
"""

import argparse
import asyncio
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from src.core.config import settings
from src.service.llm.errors import LLMError
from src.service.rag.loader import load_documents


@contextmanager
def open_pipeline() -> Iterator:
    from src.service.rag.pipeline import RAGPipeline

    pipeline = RAGPipeline()
    pipeline.retriever.open()
    try:
        yield pipeline
    finally:
        pipeline.retriever.close()


def cmd_load() -> int:
    documents = load_documents(settings.knowledge_base_dir)
    print(f"{'символов':>9}  документ")
    for document in documents:
        print(f"{document.length:>9}  {document.document_id}")
    print(f"{sum(d.length for d in documents):>9}  Итого, документов: {len(documents)}")
    return 0 if documents else 1


def cmd_chunks(source: str, limit: int) -> int:
    from src.service.rag.chunking import Chunker

    chunker = Chunker()
    documents = [
        document
        for document in load_documents(settings.knowledge_base_dir)
        if source.lower() in document.source_name.lower()
    ]
    chunks = [chunk for document in documents for chunk in chunker.split_document(document)]
    if not chunks:
        print("Чанков нет: проверьте базу знаний и фильтр --source")
        return 1

    sizes = [chunker.count_tokens(chunk.text) for chunk in chunks]
    print(f"chunk_size={chunker.chunk_size} overlap={chunker.chunk_overlap} (в токенах)")
    print(
        f"документов: {len(documents)}, чанков: {len(chunks)}, "
        f"токенов в чанке: мин {min(sizes)}, среднее {sum(sizes) // len(sizes)}, макс {max(sizes)}"
    )
    for chunk, size in list(zip(chunks, sizes))[:limit]:
        print(
            f"\n--- source_name={chunk.source_name} chunk_id={chunk.chunk_id} "
            f"document_id={chunk.document_id} токенов={size}"
        )
        print(chunk.text)
    return 0


def cmd_index(recreate: bool) -> int:
    documents = load_documents(settings.knowledge_base_dir)
    if not documents:
        print("Документов нет: проверьте базу знаний")
        return 1

    with open_pipeline() as pipeline:
        retriever = pipeline.retriever
        if recreate:
            retriever.store.drop_collection()
            retriever.store.ensure_collection()

        failed = 0
        print(f"{'чанков':>7} {'в базе':>7}  документ")
        for document in documents:
            sent = retriever.index_document(document)
            # Спрашиваем саму базу, а не верим ответу на запись
            stored = retriever.store.count(document.document_id)
            failed += sent != stored
            print(f"{sent:>7} {stored:>7}  {document.document_id}")
        print(f"Всего чанков в Weaviate: {retriever.store.count()}")
        if failed:
            print(f"Не совпало число чанков у документов: {failed}")
        return 1 if failed else 0


def cmd_search(question: str, top_k: int, alpha: float) -> int:
    with open_pipeline() as pipeline:
        found = pipeline.retriever.search(question, top_k, alpha=alpha)
    if not found:
        print("Ничего не найдено: проверьте, загружена ли база (команда index)")
        return 1
    for number, chunk in enumerate(found, start=1):
        print(f"\n[{number}] score={chunk.score:.3f} {chunk.source_name}, чанк {chunk.chunk_id}")
        print(chunk.text)
    best = max(chunk.score for chunk in found)
    verdict = "контекст подходит" if best >= settings.min_relevance else "контекст слабый"
    print(f"\nЛучший score {best:.3f}, порог {settings.min_relevance}: {verdict}")
    return 0


def cmd_ask(question: str, provider: str | None, no_context: bool) -> int:
    async def run() -> None:
        try:
            if no_context:
                print(await pipeline.ask_without_context(question, provider))
                return
            result = await pipeline.ask(question, provider=provider)
            print(f"\n{result.answer}\n")
            if not result.grounded:
                print(f"Ответ не опирается на документы: {result.reason}")
            for source in result.sources:
                if source.cited:
                    print(f"[{source.number}] {source.source_name}, чанк {source.chunk_id}")
        finally:
            await pipeline.llm.close()

    with open_pipeline() as pipeline:
        asyncio.run(run())
    return 0


def cmd_eval(compare: bool, min_recall: float) -> int:
    from src.evaluation.retrieval import evaluate, load_questions

    questions = load_questions()
    with open_pipeline() as pipeline:
        report = evaluate(pipeline.retriever, questions)
        print(
            f"\ntop_k={settings.top_k} alpha={settings.search_alpha} "
            f"порог={settings.min_relevance}\n"
            f"Полнота {report.recall:.2f}, MRR {report.mrr:.2f}\n"
            f"Порог отсёк нужные вопросы: {report.lost or 'нет'}\n"
            f"Порог пропустил вопросы не по теме: {report.passed or 'нет'}"
        )
        if compare:
            print("\nalpha  top_k  полнота   MRR")
            for alpha in (0.0, 0.3, 0.5, 0.7, 1.0):
                for top_k in (5, 8):
                    row = evaluate(pipeline.retriever, questions, top_k, alpha, verbose=False)
                    print(f"{alpha:>5}  {top_k:>5}  {row.recall:>7.2f}  {row.mrr:>4.2f}")

    if report.recall < min_recall or report.lost:
        print(f"Поиск хуже ожидаемого: полнота должна быть от {min_recall}, потерь быть не должно")
        return 1
    return 0


def cmd_demo(output: Path | None, provider: str | None) -> int:
    from src.evaluation.demo import demo_report
    from src.evaluation.retrieval import load_questions

    async def run() -> str:
        parts = []
        try:
            async for part in demo_report(pipeline, load_questions(), provider):
                print(part, flush=True)
                parts.append(part)
        finally:
            await pipeline.llm.close()
        return "\n".join(parts)

    with open_pipeline() as pipeline:
        report = asyncio.run(run())
    if output:
        output.write_text(report, encoding="utf-8", newline="\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.cli", description="Работа с базой знаний")
    commands = parser.add_subparsers(dest="command", required=True)
    providers = {"choices": ["local", "gigachat"], "help": "модель, по умолчанию LLM_PROVIDER"}

    commands.add_parser("load", help="список документов и их длина")

    chunks = commands.add_parser("chunks", help="сводка по чанкам и примеры")
    chunks.add_argument("--source", default="", help="часть имени файла")
    chunks.add_argument("-n", type=int, default=3, help="сколько примеров показать")

    index = commands.add_parser("index", help="загрузить базу знаний в Weaviate")
    index.add_argument("--recreate", action="store_true", help="сначала удалить коллекцию")

    search = commands.add_parser("search", help="найденные чанки, без LLM")
    search.add_argument("question")
    search.add_argument("--top-k", type=int, default=settings.top_k)
    search.add_argument(
        "--alpha", type=float, default=settings.search_alpha, help="1 — смысл, 0 — слова"
    )

    ask = commands.add_parser("ask", help="ответ с источниками")
    ask.add_argument("question")
    ask.add_argument("--provider", **providers)
    ask.add_argument("--no-context", action="store_true", help="ответ без поиска, для сравнения")

    evaluation = commands.add_parser("eval", help="качество поиска на demo-вопросах")
    evaluation.add_argument("--compare", action="store_true", help="сравнить alpha и top_k")
    evaluation.add_argument("--min-recall", type=float, default=0.0, help="ниже — код выхода 1")

    demo = commands.add_parser("demo", help="ответы на demo-вопросы")
    demo.add_argument("--output", type=Path, help="сохранить отчёт в файл")
    demo.add_argument("--provider", **providers)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        match args.command:
            case "load":
                return cmd_load()
            case "chunks":
                return cmd_chunks(args.source, args.n)
            case "index":
                return cmd_index(args.recreate)
            case "search":
                return cmd_search(args.question, args.top_k, args.alpha)
            case "ask":
                return cmd_ask(args.question, args.provider, args.no_context)
            case "eval":
                return cmd_eval(args.compare, args.min_recall)
            case _:
                return cmd_demo(args.output, args.provider)
    except LLMError as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
