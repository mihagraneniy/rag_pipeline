"""Команды для проверки базы знаний без запуска API, моделей и векторной БД.

python -m src.cli load                          — список документов и их длина (день 1)
python -m src.cli chunks [--source ДС-3] [-n 3]  — сводка по чанкам и примеры (день 2)
"""

import argparse
import sys

from src.core.config import settings
from src.service.rag.loader import load_documents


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.cli", description="Проверка базы знаний")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("load", help="список документов и их длина")
    chunks = commands.add_parser("chunks", help="сводка по чанкам и примеры")
    chunks.add_argument("--source", default="", help="часть имени файла")
    chunks.add_argument("-n", type=int, default=3, help="сколько примеров показать")
    args = parser.parse_args(argv)

    if args.command == "load":
        return cmd_load()
    return cmd_chunks(args.source, args.n)


if __name__ == "__main__":
    sys.exit(main())
