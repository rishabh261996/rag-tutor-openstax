"""Command-line interface for ingesting, asking, and evaluating."""

import argparse
import json
from pathlib import Path

from .chunking import fixed_window_chunks, paragraph_chunks
from .evaluation import context_coverage, evaluate_retriever, load_questions, token_f1
from .generation import OllamaGenerator
from .ingestion import load_pdf
from .models import Chunk
from .retrieval import HybridRetriever

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INDEX = ROOT / "data" / "index" / "chunks.json"
DEFAULT_QUESTIONS = ROOT / "data" / "evaluation_questions.json"


def save_chunks(chunks: list[Chunk], output: Path = DEFAULT_INDEX) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps([chunk.to_dict() for chunk in chunks], indent=2), encoding="utf-8"
    )


def read_chunks(path: Path = DEFAULT_INDEX) -> list[Chunk]:
    if not path.exists():
        raise FileNotFoundError("No index found. Run: rag-tutor ingest data/textbook.pdf")
    return [Chunk(**item) for item in json.loads(path.read_text(encoding="utf-8"))]


def command_ingest(args) -> None:
    pages = load_pdf(args.pdf)
    chunker = fixed_window_chunks if args.strategy == "fixed" else paragraph_chunks
    chunks = chunker(pages)
    save_chunks(chunks, Path(args.output))
    print(f"Indexed {len(pages)} pages into {len(chunks)} {args.strategy} chunks: {args.output}")


def command_ask(args) -> None:
    retriever = HybridRetriever(read_chunks(Path(args.index)))
    candidates = retriever.hybrid_search(
        args.question, top_k=args.candidates, candidate_k=args.candidates * 4
    )
    results = (
        retriever.rerank(args.question, candidates, top_k=args.top_k)
        if args.rerank
        else candidates[: args.top_k]
    )
    answer = OllamaGenerator(args.model).answer(args.question, results)
    print("\nANSWER\n------\n" + answer)
    context_text = " ".join(item.chunk.text for item in results)
    print(f"\nEvidence token coverage (heuristic): {context_coverage(answer, context_text):.2%}")
    print("Note: lexical coverage is a diagnostic, not a validated faithfulness score.")
    print("\nRETRIEVED SOURCES\n-----------------")
    for item in results:
        print(
            f"- Page {item.chunk.page or 'unknown'} | score={item.score:.3f} | "
            f"{item.chunk.text[:180]}..."
        )


def command_evaluate(args) -> None:
    questions = load_questions(args.questions)
    pages = load_pdf(args.pdf)
    chunkers = {
        "fixed": fixed_window_chunks,
        "paragraph": paragraph_chunks,
    }
    for strategy, chunker in chunkers.items():
        chunks = chunker(pages)
        retriever = HybridRetriever(chunks)
        report = evaluate_retriever(
            questions,
            lambda question, k: retriever.hybrid_search(
                question, top_k=k, candidate_k=max(30, k)
            ),
            args.k,
        )
        print(f"\n{strategy.upper()} CHUNKING\n" + json.dumps(report, indent=2))
        if args.with_generation:
            generator = OllamaGenerator(args.model)
            support_scores, reference_scores = [], []
            for item in questions:
                retrieved = retriever.hybrid_search(item["question"], top_k=5, candidate_k=30)
                answer = generator.answer(item["question"], retrieved)
                context = " ".join(result.chunk.text for result in retrieved)
                support_scores.append(context_coverage(answer, context))
                reference_scores.append(token_f1(answer, item.get("reference_answer", "")))
            print(
                json.dumps(
                    {
                        "mean_evidence_token_coverage_heuristic": round(
                            sum(support_scores) / len(support_scores), 4
                        ),
                        "mean_reference_answer_token_f1": round(
                            sum(reference_scores) / len(reference_scores), 4
                        ),
                        "warning": (
                            "Lexical diagnostics are not a validated semantic faithfulness judge; "
                            "manually review outputs."
                        ),
                    },
                    indent=2,
                )
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-tutor",
        description="Ask questions over an OpenStax statistics textbook.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Extract and chunk a textbook PDF")
    ingest.add_argument("pdf", help="Path to the downloaded OpenStax PDF")
    ingest.add_argument("--strategy", choices=["fixed", "paragraph"], default="fixed")
    ingest.add_argument("--output", default=str(DEFAULT_INDEX))
    ingest.set_defaults(func=command_ingest)

    ask = sub.add_parser("ask", help="Ask a question using hybrid retrieval and Ollama")
    ask.add_argument("question")
    ask.add_argument("--index", default=str(DEFAULT_INDEX))
    ask.add_argument("--model", default="llama3.2")
    ask.add_argument("--top-k", type=int, default=5)
    ask.add_argument("--candidates", type=int, default=20)
    ask.add_argument("--rerank", action="store_true", help="Apply Cross-Encoder reranking")
    ask.set_defaults(func=command_ask)

    evaluate = sub.add_parser("evaluate", help="Compare chunking strategies on the 100-question set")
    evaluate.add_argument("pdf", help="Path to the downloaded OpenStax PDF")
    evaluate.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    evaluate.add_argument("--k", type=int, default=5)
    evaluate.add_argument(
        "--with-generation",
        action="store_true",
        help="Also run Ollama on all 100 questions and report lexical diagnostics",
    )
    evaluate.add_argument("--model", default="llama3.2")
    evaluate.set_defaults(func=command_evaluate)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
