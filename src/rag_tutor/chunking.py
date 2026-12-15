"""Two deliberately simple chunking strategies for controlled comparison."""

import re
from collections.abc import Iterable

from .models import Chunk


def fixed_window_chunks(
    pages: Iterable[dict[str, str | int]], chunk_size: int = 180, overlap: int = 35
) -> list[Chunk]:
    """Split pages into word windows with overlap; page metadata is retained."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0.")
    chunks: list[Chunk] = []
    step = chunk_size - overlap
    for item in pages:
        words = str(item["text"]).split()
        page = int(item["page"])
        for start in range(0, len(words), step):
            text = " ".join(words[start : start + chunk_size]).strip()
            if text:
                chunks.append(
                    Chunk(f"fixed-p{page}-{start}", text, "OpenStax Statistics", page, "fixed")
                )
    return chunks


def paragraph_chunks(
    pages: Iterable[dict[str, str | int]], max_words: int = 220
) -> list[Chunk]:
    """Keep paragraph boundaries where possible, splitting only oversized paragraphs."""
    if max_words <= 0:
        raise ValueError("max_words must be positive.")
    chunks: list[Chunk] = []
    for item in pages:
        page = int(item["page"])
        paragraphs = [
            paragraph.strip()
            for paragraph in re.split(r"\n\s*\n", str(item["text"]))
            if paragraph.strip()
        ]
        buffer: list[str] = []
        count = 0
        index = 0

        def flush() -> None:
            nonlocal buffer, count, index
            if buffer:
                chunks.append(
                    Chunk(
                        f"paragraph-p{page}-{index}",
                        "\n\n".join(buffer),
                        "OpenStax Statistics",
                        page,
                        "paragraph",
                    )
                )
                index += 1
                buffer, count = [], 0

        for paragraph in paragraphs:
            words = paragraph.split()
            if buffer and count + len(words) > max_words:
                flush()
            if len(words) > max_words:
                flush()
                for start in range(0, len(words), max_words):
                    text = " ".join(words[start : start + max_words])
                    chunks.append(
                        Chunk(
                            f"paragraph-p{page}-{index}",
                            text,
                            "OpenStax Statistics",
                            page,
                            "paragraph",
                        )
                    )
                    index += 1
            else:
                buffer.append(paragraph)
                count += len(words)
        flush()
    return chunks
