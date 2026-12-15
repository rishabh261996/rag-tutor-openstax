# RAG Tutor — OpenStax Statistics

A local-first Retrieval-Augmented Generation (RAG) tutor for openly licensed statistics textbooks. This project compares fixed-window and paragraph-aware chunking, hybrid dense + BM25 retrieval, Reciprocal Rank Fusion (RRF), optional Cross-Encoder reranking, and a local Ollama answer generator.

## What this demonstrates

- PDF ingestion with page-level source metadata.
- Controlled comparison of two chunking strategies.
- Dense retrieval with Sentence Transformers and lexical retrieval with BM25.
- Rank fusion and optional cross-encoder reranking.
- Retrieval evaluation on 100 original questions using Hit Rate@k and MRR@k.
- A CLI that keeps answers grounded in retrieved textbook passages.

> Evaluation note: expected-term matching is a lightweight relevance proxy. Evidence-token coverage and token F1 are lexical diagnostics, not validated semantic faithfulness metrics. Review outputs manually before making quality claims.

## Architecture

```text
OpenStax PDF
   | page-aware extraction
   v
Chunking (fixed-window | paragraph-aware)
   |                         |
   v                         v
Dense embeddings           BM25 keyword search
   |                         |
   +------ Reciprocal Rank Fusion ------+
                         |
                  Cross-Encoder (optional)
                         |
                   Ollama generation
                         |
                Answer + cited page sources
```

## Requirements

- Python 3.10+
- Ollama installed locally: https://ollama.com/
- OpenStax *Introductory Statistics 2e* PDF: https://openstax.org/details/books/introductory-statistics-2e
- Internet access on first run to download Sentence Transformers models.

The textbook PDF is not committed. Download it from OpenStax, check the book's license/attribution notice, and save it as `data/textbook.pdf`.

## Setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
ollama pull llama3.2
```

On macOS/Linux, create and activate a virtual environment with `python -m venv .venv` and `source .venv/bin/activate`.

## Run the project

### 1. Index the textbook

```bash
rag-tutor ingest data/textbook.pdf --strategy fixed
```

Compare the second chunking strategy by writing to a separate index:

```bash
rag-tutor ingest data/textbook.pdf --strategy paragraph --output data/index/paragraph.json
```

### 2. Ask a question

```bash
rag-tutor ask "What is the difference between a population and a sample?" --rerank
```

For the paragraph index, pass `--index data/index/paragraph.json`.

### 3. Evaluate retrieval across 100 questions

```bash
rag-tutor evaluate data/textbook.pdf --k 5
```

This builds each chunking strategy independently and reports Hit Rate@5 and MRR@5. To also generate answers for all questions with Ollama and produce lexical diagnostics (this takes longer):

```bash
rag-tutor evaluate data/textbook.pdf --k 5 --with-generation
```

### 4. Run tests

```bash
pytest -q
```

Unit tests do not require Ollama, the textbook PDF, or model downloads.

## Repository layout

```text
rag-tutor-openstax/
├── data/
│   ├── README.md
│   └── evaluation_questions.json
├── src/rag_tutor/
│   ├── chunking.py       # fixed-window and paragraph chunking
│   ├── cli.py            # ingest, ask, evaluate commands
│   ├── evaluation.py     # Hit Rate@k, MRR, lexical diagnostics
│   ├── generation.py     # local Ollama integration
│   ├── ingestion.py      # page-aware PDF extraction
│   ├── models.py         # shared dataclasses
│   └── retrieval.py      # dense, BM25, RRF, reranking
├── tests/
├── pyproject.toml
└── requirements.txt
```

## Key technical decisions

1. **No heavyweight RAG framework:** the retrieval steps are explicit Python modules, so each stage is understandable and testable.
2. **In-memory vector search:** practical for a single textbook and avoids database setup. Embeddings are computed lazily on first query.
3. **BM25 + dense search:** keyword matching catches exact statistical terms; embeddings help with paraphrases.
4. **RRF:** combines ranked lists without requiring scores from two retrievers to share a scale.
5. **Optional reranking:** improves ordering of a small candidate set at additional latency and model-download cost.
6. **Local generation:** Ollama keeps answer generation local; the model is instructed to answer only from retrieved passages and cite page numbers.

## 3–5 minute interview walkthrough

1. Explain the problem: textbook answers need traceable sources, not just plausible text.
2. Show the ingestion and compare fixed-window against paragraph-aware chunks.
3. Explain dense retrieval + BM25, then RRF and optional reranking.
4. Run one CLI question and inspect page-level source passages.
5. Run the 100-question retrieval benchmark and discuss its proxy-label limitations.

## License and attribution

Project source code is MIT licensed. The OpenStax textbook is not bundled; download it from the official source and comply with its license and attribution terms. The evaluation prompts and reference answers are original project data.
