"""Small shared data structures used across the pipeline."""

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    source: str
    page: int | None = None
    strategy: str = "fixed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float
    dense_rank: int | None = None
    bm25_rank: int | None = None
