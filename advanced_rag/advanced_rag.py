"""
Advanced RAG — HyDE + parent-child + cross-encoder reranking, via Ollama.

LLM:        qwen3.5:4b   (HyDE hypothesis + final answer)
Embeddings: nomic-embed-text (768 dims)
Reranking:  LLM-based cross-scoring (no sentence-transformers needed)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import re
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from shared.ollama_client import chat
from shared.embeddings import DenseEmbedder
from shared.chunking import hierarchical_chunks, HierarchicalChunk
from shared.vectorstore import InMemoryStore
from shared.sample_data import DOCUMENTS, SAMPLE_QUERIES

console = Console()

SYSTEM_PROMPT = (
    "You are a helpful AI assistant. Answer based only on the provided context. "
    "If context is insufficient, say so."
)


# ---------------------------------------------------------------------------
# HyDE
# ---------------------------------------------------------------------------

def hyde_embed(query: str, embedder: DenseEmbedder) -> list[float]:
    hypothesis = chat(
        messages=[{
            "role": "user",
            "content": (
                f"Write a short factual passage (3-4 sentences) that directly answers:\n{query}\n"
                "Write as if from an authoritative technical document. No preamble."
            ),
        }],
        max_tokens=150,
    )
    console.print(f"  [dim]HyDE: {hypothesis[:90].strip()}...[/dim]")
    return embedder.embed_query(hypothesis)


# ---------------------------------------------------------------------------
# Hierarchical index
# ---------------------------------------------------------------------------

def build_index(embedder: DenseEmbedder, child_store: InMemoryStore, parent_map: dict) -> int:
    all_texts, all_embeddings, all_metadatas = [], [], []
    for doc in DOCUMENTS:
        for hc in hierarchical_chunks(doc["text"], parent_size=1024, child_size=256, overlap=32, source=doc["id"]):
            all_texts.append(hc.child_text)
            all_metadatas.append({"child_id": hc.child_id, "parent_id": hc.parent_id, "title": doc["title"]})
            parent_map[hc.parent_id] = hc.parent_text
    console.print(f"  [dim]Embedding {len(all_texts)} child chunks...[/dim]")
    all_embeddings = embedder.embed_documents(all_texts)
    child_store.add(all_texts, all_embeddings, all_metadatas)
    return len(all_texts)


# ---------------------------------------------------------------------------
# LLM-based reranking (no sentence-transformers required)
# ---------------------------------------------------------------------------

def llm_rerank(query: str, candidates, top_k: int = 5):
    """Score each candidate with the LLM, return top_k by score."""
    scored = []
    for c in candidates:
        raw = chat(
            messages=[{
                "role": "user",
                "content": (
                    f"Query: {query}\n\nPassage: {c.text[:400]}\n\n"
                    "Score how relevant this passage is to the query. "
                    "Reply with ONLY a number 0-10."
                ),
            }],
            max_tokens=10,
        )
        match = re.search(r"\d+(?:\.\d+)?", raw)
        score = float(match.group()) if match else 5.0
        scored.append((score, c))
    scored.sort(key=lambda x: -x[0])
    return [c for _, c in scored[:top_k]]


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def generate(query: str, contexts: list[str]) -> str:
    context = "\n\n---\n\n".join(contexts)
    return chat(
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}],
        max_tokens=512,
    )


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def run_demo():
    console.print(Panel.fit(
        "[bold blue]Advanced RAG[/bold blue]",
        subtitle="HyDE + parent-child + LLM reranking — Ollama",
    ))

    embedder = DenseEmbedder()
    child_store = InMemoryStore()
    parent_map: dict[str, str] = {}

    with console.status("Building hierarchical index..."):
        n = build_index(embedder, child_store, parent_map)
    console.print(f"[green]✓[/green] {n} child chunks, {len(parent_map)} parent chunks")

    for query in SAMPLE_QUERIES[:3]:
        console.print(f"\n[bold yellow]Q:[/bold yellow] {query}")

        console.print("[cyan]1.[/cyan] HyDE expansion")
        with console.status("Generating hypothesis..."):
            q_vec = hyde_embed(query, embedder)

        console.print("[cyan]2.[/cyan] Retrieve top-8 child chunks")
        candidates = child_store.search(q_vec, top_k=8)

        console.print("[cyan]3.[/cyan] LLM reranking → top-5")
        with console.status("Reranking..."):
            reranked = llm_rerank(query, candidates, top_k=5)

        console.print("[cyan]4.[/cyan] Expand to parent chunks")
        seen: set[str] = set()
        parent_contexts: list[str] = []
        t = Table(show_header=True, header_style="bold cyan")
        t.add_column("#", width=3)
        t.add_column("Child (retrieved)", width=52)
        t.add_column("Parent chars", width=12)
        t.add_column("Source", width=22)
        for i, r in enumerate(reranked):
            pid = r.metadata.get("parent_id", "")
            parent_text = parent_map.get(pid, r.text)
            if pid not in seen:
                seen.add(pid)
                parent_contexts.append(parent_text)
            t.add_row(str(i + 1), r.text[:52].replace("\n", " ") + "...", str(len(parent_text)), r.metadata.get("title", "?"))
        console.print(t)

        with console.status("Generating..."):
            answer = generate(query, parent_contexts)
        console.print(Panel(answer, title="[green]Answer[/green]", expand=False))


if __name__ == "__main__":
    run_demo()
