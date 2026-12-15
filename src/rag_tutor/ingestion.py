"""Extract page-aware text from a local OpenStax PDF."""

from pathlib import Path


def load_pdf(pdf_path: str | Path) -> list[dict[str, str | int]]:
    """Return non-empty pages with their 1-based page number and text."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Textbook not found: {path}. Download the OpenStax PDF and pass its path to ingest."
        )
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "PDF ingestion requires pypdf. Install dependencies with: pip install -e ."
        ) from exc

    reader = PdfReader(str(path))
    pages: list[dict[str, str | int]] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": page_number, "text": text})
    if not pages:
        raise ValueError("No extractable text found. The PDF may be scanned or image-only.")
    return pages
