"""Dense + BM25 retrieval, reciprocal-rank fusion, and optional reranking."""

import re
from collections.abc import Sequence

import numpy as np

from .models import Chunk, SearchResult


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms."""
    return re.findall(r"[a-z0-9]+", text.lower())


class SimpleBM25:
    """Small BM25 implementation to keep the demo dependency-light."""

    def __init__(self, documents: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.lengths = np.array([len(doc) for doc in documents], dtype=float)
        self.average_length = float(self.lengths.mean()) if len(documents) else 0.0
        self.term_frequencies: list[dict[str, int]] = []
        self.document_frequency: dict[str, int] = {}
        for document in documents:
            counts: dict[str, int] = {}
            for term in document:
                counts[term] = counts.get(term, 0) + 1
            self.term_frequencies.append(counts)
            for term in counts:
                self.document_frequency[term] = self.document_frequency.get(term, 0) + 1

    def get_scores(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(len(self.documents), dtype=float)
        total_docs = len(self.documents)
        for term in query_tokens:
            frequency_in_corpus = self.document_frequency.get(term, 0)
            if not frequency_in_corpus:
                continue
            inverse_frequency = np.log(
                1 + (total_docs - frequency_in_corpus + 0.5) / (frequency_in_corpus + 0.5)
            )
            for index, frequencies in enumerate(self.term_frequencies):
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                length_norm = 1 - self.b + (
                    self.b * self.lengths[index] / max(self.average_length, 1.0)
                )
                scores[index] += (
                    inverse_frequency
                    * (frequency * (self.k1 + 1))
                    / (frequency + self.k1 * length_norm)
                )
        return scores


class HybridRetriever:
    """In-memory retriever; embedding and reranker models are loaded lazily."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        if not chunks:
            raise ValueError("At least one chunk is required.")
        self.chunks = list(chunks)
        self.embedding_model_name = embedding_model
        self._encoder = None
        self._cross_encoder = None
        self._vectors: np.ndarray | None = None
        self._bm25 = SimpleBM25([tokenize(chunk.text) for chunk in self.chunks])

    def _load_encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(self.embedding_model_name)
        return self._encoder

    def _ensure_vectors(self) -> np.ndarray:
        if self._vectors is None:
            self._vectors = self._load_encoder().encode(
                [chunk.text for chunk in self.chunks],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        return self._vectors

    def dense_search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        vectors = self._ensure_vectors()
        query_vector = self._load_encoder().encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )[0]
        scores = vectors @ query_vector
        indices = np.argsort(scores)[::-1][:top_k]
        return [
            SearchResult(self.chunks[int(index)], float(scores[index]), dense_rank=rank)
            for rank, index in enumerate(indices, start=1)
        ]

    def keyword_search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        scores = self._bm25.get_scores(tokenize(query))
        indices = np.argsort(scores)[::-1][:top_k]
        return [
            SearchResult(self.chunks[int(index)], float(scores[index]), bm25_rank=rank)
            for rank, index in enumerate(indices, start=1)
        ]

    def hybrid_search(
        self, query: str, top_k: int = 5, candidate_k: int = 20, rrf_k: int = 60
    ) -> list[SearchResult]:
        dense = self.dense_search(query, candidate_k)
        keyword = self.keyword_search(query, candidate_k)
        fused: dict[str, dict] = {}
        for results, rank_key in ((dense, "dense_rank"), (keyword, "bm25_rank")):
            for result in results:
                row = fused.setdefault(
                    result.chunk.chunk_id,
                    {
                        "chunk": result.chunk,
                        "score": 0.0,
                        "dense_rank": None,
                        "bm25_rank": None,
                    },
                )
                row["score"] += 1.0 / (rrf_k + getattr(result, rank_key))
                row[rank_key] = getattr(result, rank_key)
        ranked = [SearchResult(**row) for row in fused.values()]
        ranked.sort(key=lambda result: result.score, reverse=True)
        return ranked[:top_k]

    def rerank(
        self, query: str, results: Sequence[SearchResult], top_k: int = 5
    ) -> list[SearchResult]:
        """Re-score retrieved query-passage pairs with a Cross-Encoder model."""
        if not results:
            return []
        if self._cross_encoder is None:
            from sentence_transformers import CrossEncoder

            self._cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        pairs = [(query, result.chunk.text) for result in results]
        scores = self._cross_encoder.predict(pairs)
        reranked = [
            SearchResult(result.chunk, float(score), result.dense_rank, result.bm25_rank)
            for result, score in zip(results, scores)
        ]
        return sorted(reranked, key=lambda result: result.score, reverse=True)[:top_k]
