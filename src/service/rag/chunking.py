from typing import List

import tiktoken

from src.core.config import settings
from src.core.logger import logger


class Chunker:
    def __init__(self):
        self.chunk_size = settings.chunk_size
        self.chunk_overlap = settings.chunk_overlap
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def split_by_tokens(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []

        tokens = self.encoding.encode(text)
        chunks = []

        start = 0

        while start < len(tokens):
            end = start + self.chunk_size
            chunk_tokens = tokens[start:end]

            chunk = self.encoding.decode(chunk_tokens)
            chunks.append(chunk)

            if end >= len(tokens):
                break

            start = end - self.chunk_overlap

        logger.info(f"Text split into {len(chunks)} chunks")
        return chunks

    def split_by_sentences(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []

        sentences = text.replace("!", ".").replace("?", ".").split(".")
        chunks = []
        current_chunk = []
        current_size = 0

        for sentence in sentences:
            sentence = sentence.strip()

            if not sentence:
                continue

            sentence_tokens = len(self.encoding.encode(sentence))

            if current_size + sentence_tokens > self.chunk_size and current_chunk:
                chunks.append(". ".join(current_chunk) + ".")
                current_chunk = []
                current_size = 0

            current_chunk.append(sentence)
            current_size += sentence_tokens

        if current_chunk:
            chunks.append(". ".join(current_chunk) + ".")

        logger.info(f"Text split into {len(chunks)} sentence chunks")
        return chunks