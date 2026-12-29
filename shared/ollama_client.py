"""
Ollama client — shared wrapper for all RAG demos.

LLM:        qwen3.5:4b   (via /api/chat, thinking disabled for clean output)
Embeddings: nomic-embed-text:latest  (768 dims, via /api/embed)
"""

from __future__ import annotations
import httpx

OLLAMA_BASE = "http://localhost:11434"
LLM_MODEL = "qwen3.5:4b"
EMBED_MODEL = "nomic-embed-text:latest"

_client = httpx.Client(base_url=OLLAMA_BASE, timeout=120.0)


def chat(
    messages: list[dict],
    system: str | None = None,
    max_tokens: int = 512,
    stream: bool = False,
    _retries: int = 3,
) -> str:
    """
    Call the Ollama chat API and return the assistant reply as a plain string.

    think=false disables qwen3.5's chain-of-thought mode so content is
    returned directly in message.content instead of message.thinking.
    Retries up to _retries times on 5xx errors with a short backoff.
    """
    import time

    payload: dict = {
        "model": LLM_MODEL,
        "messages": messages,
        "stream": stream,
        "think": False,
        "options": {"num_predict": max_tokens},
    }
    if system:
        payload["system"] = system

    for attempt in range(_retries):
        try:
            resp = _client.post("/api/chat", json=payload)
            resp.raise_for_status()
            return resp.json()["message"]["content"].strip()
        except Exception as e:
            if attempt < _retries - 1:
                time.sleep(1 + attempt)
            else:
                raise


def embed(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts. Returns list of 768-dim float vectors."""
    resp = _client.post("/api/embed", json={"model": EMBED_MODEL, "input": texts})
    resp.raise_for_status()
    return resp.json()["embeddings"]


def embed_one(text: str) -> list[float]:
    return embed([text])[0]
