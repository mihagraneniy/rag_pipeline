"""День 2: разбиение документов на чанки с overlap и метаданными.

Режем по строкам: в договоре строка — это пункт, в стенограмме — реплика.
Строки набираются в чанк, пока он не превысит chunk_size. Следующий чанк начинается
с последних строк предыдущего (до chunk_overlap токенов), чтобы не терять контекст.
"""

import re

import tiktoken

from src.core.config import settings
from src.core.logger import logger
from src.service.rag.schemas import Chunk, Document

_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")
_WHITESPACE = re.compile(r"\s+")


class Chunker:
    def __init__(self, chunk_size: int | None = None, chunk_overlap: int | None = None):
        self.chunk_size = settings.chunk_size if chunk_size is None else chunk_size
        self.chunk_overlap = settings.chunk_overlap if chunk_overlap is None else chunk_overlap
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("Нужно 0 <= chunk_overlap < chunk_size")
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        # disallowed_special=(): строка вида <|endoftext|> в документе — обычный текст
        return len(self.encoding.encode(text, disallowed_special=()))

    def split_text(self, text: str) -> list[str]:
        """Делит текст на чанки не длиннее chunk_size токенов."""
        pieces = [
            piece
            for line in text.split("\n")
            if line.strip()
            for piece in self._split_long(line.strip())
        ]

        chunks: list[str] = []
        current: list[str] = []
        for piece in pieces:
            if current and not self._fits([*current, piece]):
                chunks.append("\n".join(current))
                current = self._tail(current)
                # Хвост не должен вытеснить новую строку за лимит
                while current and not self._fits([*current, piece]):
                    current.pop(0)
            current.append(piece)
        if current:
            chunks.append("\n".join(current))
        return chunks

    def split_document(self, document: Document) -> list[Chunk]:
        """Делит документ на чанки с метаданными."""
        chunks = [
            Chunk(
                document_id=document.document_id,
                source_name=document.source_name,
                chunk_id=index,
                text=text,
            )
            for index, text in enumerate(self.split_text(document.text))
        ]
        logger.info(
            "chunk.done document=%r chars=%d chunks=%d",
            document.source_name,
            document.length,
            len(chunks),
        )
        return chunks

    def _fits(self, lines: list[str]) -> bool:
        return self.count_tokens("\n".join(lines)) <= self.chunk_size

    def _tail(self, lines: list[str]) -> list[str]:
        """Последние целые строки, которые помещаются в chunk_overlap."""
        tail: list[str] = []
        for line in reversed(lines):
            if self.count_tokens("\n".join([line, *tail])) > self.chunk_overlap:
                break
            tail.insert(0, line)
        return tail

    def _split_long(self, line: str) -> list[str]:
        """Строку длиннее чанка делит по предложениям, затем по словам, затем пополам."""
        if self._fits([line]):
            return [line]
        for separator in (_SENTENCE_END, _WHITESPACE):
            parts = separator.split(line)
            if len(parts) > 1:
                return self._pack(parts)
        middle = len(line) // 2
        return self._split_long(line[:middle]) + self._split_long(line[middle:])

    def _pack(self, parts: list[str]) -> list[str]:
        """Склеивает соседние части обратно, пока они помещаются в чанк."""
        packed: list[str] = []
        current = ""
        for part in (piece for raw in parts for piece in self._split_long(raw)):
            joined = f"{current} {part}" if current else part
            if current and not self._fits([joined]):
                packed.append(current)
                current = part
            else:
                current = joined
        if current:
            packed.append(current)
        return packed
