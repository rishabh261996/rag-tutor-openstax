from pathlib import Path

from rag_tutor.evaluation import load_questions


def test_dataset_contains_100_questions():
    path = Path(__file__).parents[1] / "data" / "evaluation_questions.json"
    questions = load_questions(path)
    assert len(questions) == 100
    assert all(item["question"] and item["expected_terms"] for item in questions)
