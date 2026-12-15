"""Grounded answer generation through a locally running Ollama server."""

import requests

from .models import SearchResult


class OllamaGenerator:
    def __init__(
        self, model: str = "llama3.2", base_url: str = "http://localhost:11434"
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")

    def answer(self, question: str, context: list[SearchResult]) -> str:
        if not context:
            return "I could not find relevant textbook passages to answer this question."
        passages = "\n\n".join(
            f"[Source: {item.chunk.source}, page {item.chunk.page or 'unknown'}]\n"
            f"{item.chunk.text}"
            for item in context
        )
        prompt = (
            "You are a careful statistics tutor. Answer only from the supplied textbook passages. "
            "If the passages do not contain the answer, say so. Do not invent facts. Cite page numbers.\n\n"
            f"TEXTBOOK PASSAGES:\n{passages}\n\nQUESTION: {question}\nANSWER:"
        )
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False},
                timeout=180,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Could not reach Ollama at {self.base_url}. Start Ollama and pull '{self.model}'."
            ) from exc
        return response.json().get("response", "").strip()
