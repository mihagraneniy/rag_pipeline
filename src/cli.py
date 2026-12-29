"""Команды для работы с базой знаний. load и chunks не требуют моделей и Weaviate.

python -m src.cli load                          — список документов и их длина (день 1)
python -m src.cli chunks [--source ДС-3] [-n 3]  — сводка по чанкам и примеры (день 2)
python -m src.cli index [--recreate]            — загрузить базу знаний в Weaviate (день 3)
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


def cmd_index(recreate: bool) -> int:
    from src.service.rag.retriever import Retriever

    documents = load_documents(settings.knowledge_base_dir)
    if not documents:
        print("Документов нет: проверьте базу знаний")
        return 1

    retriever = Retriever()
    retriever.open()
    try:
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
    finally:
        retriever.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.cli", description="Проверка базы знаний")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("load", help="список документов и их длина")
    chunks = commands.add_parser("chunks", help="сводка по чанкам и примеры")
    chunks.add_argument("--source", default="", help="часть имени файла")
    chunks.add_argument("-n", type=int, default=3, help="сколько примеров показать")
    index = commands.add_parser("index", help="загрузить базу знаний в Weaviate")
    index.add_argument("--recreate", action="store_true", help="сначала удалить коллекцию")
    args = parser.parse_args(argv)

    if args.command == "load":
        return cmd_load()
    if args.command == "index":
        return cmd_index(args.recreate)
    return cmd_chunks(args.source, args.n)


if __name__ == "__main__":
    sys.exit(main())
