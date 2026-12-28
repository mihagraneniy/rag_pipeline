import pytest

from src.service.rag.chunking import Chunker
from src.service.rag.schemas import Document

CLAUSES = [f"{i}.1. Поставщик передаёт партию номер {i} по накладной." for i in range(1, 41)]


def test_chunks_respect_limit_and_keep_whole_clauses() -> None:
    chunker = Chunker(chunk_size=120, chunk_overlap=40)
    chunks = chunker.split_text("\n".join(CLAUSES))

    assert len(chunks) > 1
    assert all(chunker.count_tokens(chunk) <= 120 for chunk in chunks)
    # Ни один пункт не разрезан и не потерян
    lines = [line for chunk in chunks for line in chunk.split("\n")]
    assert set(lines) == set(CLAUSES)


def test_neighbour_chunks_overlap() -> None:
    chunks = Chunker(chunk_size=120, chunk_overlap=40).split_text("\n".join(CLAUSES))
    for previous, current in zip(chunks, chunks[1:]):
        assert current.split("\n")[0] in previous.split("\n")


def test_zero_overlap_has_no_repeats() -> None:
    chunks = Chunker(chunk_size=120, chunk_overlap=0).split_text("\n".join(CLAUSES))
    assert "\n".join(chunks) == "\n".join(CLAUSES)


@pytest.mark.parametrize(
    "line",
    [
        "Стороны согласовали условие. " * 60,
        "слово " * 300,
        "ы" * 2000,
    ],
)
def test_long_line_is_split_without_losing_text(line: str) -> None:
    chunker = Chunker(chunk_size=50, chunk_overlap=0)
    chunks = chunker.split_text(line)
    assert all(chunker.count_tokens(chunk) <= 50 for chunk in chunks)
    assert "".join("".join(chunks).split()) == "".join(line.split())


def test_split_document_sets_metadata() -> None:
    document = Document(document_id="d/1.txt", source_name="1.txt", text="\n".join(CLAUSES))
    chunks = Chunker(chunk_size=120, chunk_overlap=40).split_document(document)
    assert [chunk.chunk_id for chunk in chunks] == list(range(len(chunks)))
    assert {(c.document_id, c.source_name) for c in chunks} == {("d/1.txt", "1.txt")}


def test_empty_and_special_text() -> None:
    chunker = Chunker(chunk_size=50, chunk_overlap=0)
    assert chunker.split_text(" \n ") == []
    assert chunker.split_text("<|endoftext|>") == ["<|endoftext|>"]


def test_overlap_must_be_smaller_than_chunk() -> None:
    with pytest.raises(ValueError):
        Chunker(chunk_size=50, chunk_overlap=50)
