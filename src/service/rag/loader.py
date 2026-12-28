"""День 1: загрузка документов и базовая очистка текста.

Путь одного файла: байты -> извлечение текста -> clean_text -> Document.
Он общий для папки knowledge_base/ и для загрузки через API, поэтому правила
приёма документов в обоих случаях одинаковые.
"""

import io
import re
import time
import unicodedata
from pathlib import Path

from src.core.logger import logger
from src.service.rag.schemas import Document

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}

# Служебные файлы, которые не являются документами
SKIP_NAMES = {"readme.md"}

# Порядок важен: cp1251 примет почти любые байты, поэтому UTF-8 проверяем первым.
# utf-8-sig читает и обычный UTF-8, и файлы с BOM из Блокнота.
ENCODINGS = ("utf-8-sig", "cp1251")

# Невидимые символы из Word и PDF: мягкий перенос, пробел нулевой ширины, BOM
_INVISIBLE = re.compile("[\u00ad\u200b\ufeff]")
# Любые пробельные символы, кроме переноса строки: пробелы, табы, неразрывный пробел
_SPACES = re.compile(r"[^\S\n]+")


class DocumentError(ValueError):
    """Документ нельзя принять. Текст ошибки увидит пользователь."""


def decode_bytes(data: bytes) -> str:
    """Превращает байты текстового файла в строку."""
    if b"\x00" in data:
        raise DocumentError("это не текстовый файл")
    for encoding in ENCODINGS:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentError("неизвестная кодировка")


def _extract_pdf(data: bytes) -> str:
    from pypdf import PdfReader

    return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)


def _extract_docx(data: bytes) -> str:
    from docx import Document as DocxDocument
    from docx.table import Table

    lines = []
    # Абзацы и таблицы идём по порядку: в договорах цены и спецификации лежат в таблицах
    for block in DocxDocument(io.BytesIO(data)).iter_inner_content():
        if isinstance(block, Table):
            lines += [" | ".join(cell.text for cell in row.cells) for row in block.rows]
        else:
            lines.append(block.text)
    return "\n".join(lines)


def extract_text(data: bytes, extension: str) -> str:
    """Достаёт текст из файла по его расширению."""
    if extension in {".txt", ".md"}:
        return decode_bytes(data)
    extractor = {".pdf": _extract_pdf, ".docx": _extract_docx}.get(extension)
    if extractor is None:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DocumentError(f"неподдерживаемый формат, принимаются: {allowed}")
    try:
        return extractor(data)
    except Exception as exc:  # битый файл: у pypdf и python-docx много своих ошибок
        raise DocumentError(f"не удалось прочитать файл {extension}") from exc


def clean_text(text: str) -> str:
    """Убирает лишние пробелы и пустые строки, приводит текст к единому виду.

    Переносы между строками сохраняются: в договоре строка — это пункт,
    и на дне 2 документ режется по этим границам.
    """
    # NFC: «й» может прийти двумя символами, тогда слова не совпадут при поиске
    text = unicodedata.normalize("NFC", text)
    text = _INVISIBLE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = (_SPACES.sub(" ", line).strip() for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


def parse_document(data: bytes, document_id: str, source_name: str) -> Document:
    """Собирает Document из содержимого файла или бросает DocumentError."""
    text = clean_text(extract_text(data, Path(source_name).suffix.lower()))
    if not text:
        raise DocumentError("в файле нет текста")
    return Document(document_id=document_id, source_name=source_name, text=text)


def iter_document_paths(directory: Path) -> list[Path]:
    """Пути ко всем документам папки, включая вложенные, в стабильном порядке."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Папка с базой знаний не найдена: {directory}")
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
        and path.name.lower() not in SKIP_NAMES
    )


def load_documents(directory: Path) -> list[Document]:
    """Читает все документы папки. Один плохой файл не останавливает загрузку."""
    started = time.perf_counter()
    documents: list[Document] = []
    skipped = 0

    for path in iter_document_paths(directory):
        # Относительный путь — стабильный ключ: при повторной загрузке он тот же
        document_id = path.relative_to(directory).as_posix()
        try:
            document = parse_document(path.read_bytes(), document_id, path.name)
        except (DocumentError, OSError) as exc:
            skipped += 1
            logger.warning("document.skipped id=%r reason=%s", document_id, exc)
            continue
        documents.append(document)
        logger.debug("document.loaded id=%r chars=%d", document_id, document.length)

    logger.info(
        "load.done docs=%d skipped=%d chars=%d ms=%.0f",
        len(documents),
        skipped,
        sum(document.length for document in documents),
        (time.perf_counter() - started) * 1000,
    )
    return documents
