"""Retrieval metrics for a small manually authored question set."""

import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from .models import Chunk
from .retrieval import tokenize


def load_questions(path: str | Path) -> list[dict]:
    """Load questions and reject malformed or empty evaluation files."""
    with Path(path).open(encoding="utf-8") as file:
        questions = json.load(file)
    if not isinstance(questions, list) or not questions:
        raise ValueError("Evaluation file must contain a non-empty JSON list.")
    required = {"question", "expected_terms"}
    for index, item in enumerate(questions):
        if not required.issubset(item) or not item["question"] or not item["expected_terms"]:
            raise ValueError(f"Evaluation question at index {index} is missing required fields.")
    return questions


def is_relevant(chunk: Chunk, expected_terms: list[str]) -> bool:
    """Lightweight expected-term relevance proxy; validate labels manually for rigorous work."""
    text = set(tokenize(chunk.text))
    terms = set(tokenize(" ".join(expected_terms)))
    return bool(text & terms)


def evaluate_retriever(
    questions: list[dict], search: Callable[[str, int], list], k: int = 5
) -> dict:
    """Compute Hit Rate@k and MRR@k using expected-term relevance labels."""
    if k <= 0:
        raise ValueError("k must be positive.")
    if not questions:
        raise ValueError("questions must not be empty.")
    hits, reciprocal_ranks = [], []
    for item in questions:
        results = search(item["question"], k)
        relevant_positions = [
            position
            for position, result in enumerate(results, start=1)
            if is_relevant(result.chunk, item["expected_terms"])
        ]
        hits.append(1.0 if relevant_positions else 0.0)
        reciprocal_ranks.append(1.0 / relevant_positions[0] if relevant_positions else 0.0)
    return {
        "questions": len(questions),
        f"hit_rate_at_{k}": round(sum(hits) / len(hits), 4),
        f"mrr_at_{k}": round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4),
        "relevance_note": (
            "Expected-term matching is a lightweight proxy; manually review labels before "
            "making quality claims."
        ),
    }


def context_coverage(answer: str, context: str) -> float:
    """Heuristic lexical coverage; not a substitute for human faithfulness review."""
    answer_terms = set(tokenize(answer))
    if not answer_terms:
        return 0.0
    return round(len(answer_terms & set(tokenize(context))) / len(answer_terms), 4)


def token_f1(prediction: str, reference: str) -> float:
    """Lexical token F1 against a reference answer; use as a rough diagnostic only."""
    predicted = tokenize(prediction)
    expected = tokenize(reference)
    if not predicted or not expected:
        return 0.0
    predicted_counts, expected_counts = Counter(predicted), Counter(expected)
    overlap = sum((predicted_counts & expected_counts).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return round(2 * precision * recall / (precision + recall), 4)
