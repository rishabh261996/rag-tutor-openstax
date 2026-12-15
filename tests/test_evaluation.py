from rag_tutor.evaluation import context_coverage, evaluate_retriever
from rag_tutor.models import Chunk, SearchResult


class FakeRetriever:
    def search(self, question, k):
        chunk = Chunk("c1", "The mean is the arithmetic average of values.", "fixture", 1)
        return [SearchResult(chunk, 1.0)]


def test_retrieval_metrics_are_computed():
    questions = [{"question": "What is mean?", "expected_terms": ["mean", "average"]}]
    result = evaluate_retriever(questions, FakeRetriever().search, k=3)
    assert result["hit_rate_at_3"] == 1.0
    assert result["mrr_at_3"] == 1.0


def test_context_coverage_is_bounded():
    score = context_coverage("mean average unknown", "mean is the average")
    assert 0 < score < 1


def test_bm25_keyword_search_ranks_matching_chunk_first():
    from rag_tutor.retrieval import HybridRetriever

    chunks = [
        Chunk("a", "A p-value is used in hypothesis testing.", "fixture", 1),
        Chunk("b", "The median is a measure of central tendency.", "fixture", 2),
    ]
    retriever = HybridRetriever(chunks)
    results = retriever.keyword_search("p-value hypothesis", top_k=2)
    assert results[0].chunk.chunk_id == "a"


def test_token_f1_rewards_matching_reference():
    from rag_tutor.evaluation import token_f1

    assert token_f1("the mean is an average", "mean is the average") > 0.8
    assert token_f1("unrelated words", "mean and median") == 0.0
