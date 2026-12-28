import io
import logging

import pytest

from src.service.rag.loader import (
    DocumentError,
    clean_text,
    decode_bytes,
    load_documents,
    parse_document,
)


def test_clean_text_normalizes_spaces_and_lines() -> None:
    assert clean_text("  Цена\u00a0 \tдоговора\r\n\r\n \n100\u200b руб.\r") == "Цена договора\n100 руб."


def test_clean_text_composes_unicode() -> None:
    assert clean_text("и\u0306") == "й"


def test_clean_text_keeps_contract_clause() -> None:
    clause = "3.1. Цена Договора составляет 12 400 000 руб."
    assert clean_text(clause) == clause


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1251"])
def test_decode_bytes_reads_cyrillic(encoding: str) -> None:
    assert decode_bytes("Договор № 48".encode(encoding)) == "Договор № 48"


def test_decode_bytes_rejects_binary() -> None:
    with pytest.raises(DocumentError):
        decode_bytes(b"PK\x03\x04\x00\x00")


@pytest.mark.parametrize(
    ("name", "data"),
    [("a.txt", b" \n "), ("a.xlsx", b"data"), ("a.pdf", b"not a pdf"), ("a.docx", b"not a docx")],
)
def test_parse_document_rejects_bad_files(name: str, data: bytes) -> None:
    with pytest.raises(DocumentError):
        parse_document(data, name, name)


def test_parse_docx_keeps_tables_in_order() -> None:
    from docx import Document as DocxDocument

    docx = DocxDocument()
    docx.add_paragraph("Спецификация")
    row = docx.add_table(rows=1, cols=2).rows[0]
    row.cells[0].text, row.cells[1].text = "Терминал", "45 000"
    docx.add_paragraph("Подписи сторон")
    buffer = io.BytesIO()
    docx.save(buffer)

    document = parse_document(buffer.getvalue(), "s.docx", "s.docx")

    assert document.text == "Спецификация\nТерминал | 45 000\nПодписи сторон"


def test_load_documents_order_ids_and_skips(tmp_path, caplog) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "b.txt").write_text("второй", encoding="utf-8")
    (tmp_path / "sub" / "a.MD").write_text("вложенный", encoding="utf-8")
    (tmp_path / "README.md").write_text("служебный", encoding="utf-8")
    (tmp_path / "photo.png").write_bytes(b"png")
    (tmp_path / "bad.txt").write_bytes(b"\x00\x01")

    with caplog.at_level(logging.INFO):
        documents = load_documents(tmp_path)

    assert [d.document_id for d in documents] == ["b.txt", "sub/a.MD"]
    assert "document.skipped id='bad.txt'" in caplog.text
    assert "load.done docs=2 skipped=1" in caplog.text


def test_load_documents_missing_directory(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "нет")
