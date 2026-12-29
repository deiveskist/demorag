"""
CRAG — Corrective RAG via Ollama.

LLM:        qwen3.5:4b   (evaluator + refiner + generator)
Embeddings: nomic-embed-text
Pipeline:   retrieve → LLM eval (Good/Ambiguous/Bad) → branch → generate
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import re
from dataclasses import dataclass
from enum import Enum

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from shared.ollama_client import chat
from shared.embeddings import DenseEmbedder
from shared.chunking import fixed_size_chunks
from shared.vectorstore import InMemoryStore, SearchResult
from shared.sample_data import DOCUMENTS, SAMPLE_QUERIES

console = Console()


class Quality(Enum):
    GOOD = "good"
    AMBIGUOUS = "ambiguous"
    BAD = "bad"


@dataclass
class Evaluation:
    scores: list[float]
    avg: float
    quality: Quality


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------

def build_index(embedder: DenseEmbedder, store: InMemoryStore) -> None:
    all_texts, all_embeddings, all_metadatas = [], [], []
    for doc in DOCUMENTS:
        for chunk in fixed_size_chunks(doc["text"], chunk_size=512, overlap=64, source=doc["id"]):
            all_texts.append(chunk.text)
            all_metadatas.append({**chunk.metadata, "title": doc["title"]})
    all_embeddings = embedder.embed_documents(all_texts)
    store.add(all_texts, all_embeddings, all_metadatas)


# ---------------------------------------------------------------------------
# Relevance Evaluator
# ---------------------------------------------------------------------------

def evaluate(query: str, results: list[SearchResult]) -> Evaluation:
    scores: list[float] = []
    for r in results:
        raw = chat(
            messages=[{
                "role": "user",
                "content": (
                    f"Query: {query}\n\nChunk:\n{r.text}\n\n"
                    "Score this chunk's relevance to the query from 0 to 10.\n"
                    "0 = completely irrelevant, 10 = directly answers.\n"
                    "Reply with ONLY: SCORE: <number>"
                ),
            }],
            max_tokens=20,
        )
        m = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)", raw, re.IGNORECASE)
        scores.append(min(10.0, max(0.0, float(m.group(1)))) if m else 5.0)

    avg = sum(scores) / len(scores) if scores else 0.0
    quality = Quality.GOOD if avg >= 7.0 else Quality.BAD if avg <= 3.0 else Quality.AMBIGUOUS
    return Evaluation(scores=scores, avg=avg, quality=quality)


# ---------------------------------------------------------------------------
# Knowledge Refinement
# ---------------------------------------------------------------------------

def refine(query: str, results: list[SearchResult]) -> list[str]:
    refined: list[str] = []
    for r in results:
        text = chat(
            messages=[{
                "role": "user",
                "content": (
                    f"Query: {query}\n\nText:\n{r.text}\n\n"
                    "Remove sentences irrelevant to the query. "
                    "Return only the relevant sentences, no explanation."
                ),
            }],
            max_tokens=300,
        )
        if text.strip():
            refined.append(text.strip())
    return refined


# ---------------------------------------------------------------------------
# Web fallback — real DuckDuckGo search (no API key required)
# ---------------------------------------------------------------------------

def web_fallback(query: str) -> list[str]:
    try:
        from duckduckgo_search import DDGS
        console.print("  [cyan]→ Searching DuckDuckGo...[/cyan]")
        with DDGS() as ddgs:
            hits = list(ddgs.text(query, max_results=3))
        if not hits:
            raise ValueError("no results")
        snippets = [f"[{h['title']}]\n{h['body']}" for h in hits]
        console.print(f"  [green]✓[/green] Got {len(snippets)} web results")
        return snippets
    except Exception as e:
        console.print(f"  [yellow]⚠ Web search unavailable ({e}), using LLM fallback[/yellow]")
        result = chat(
            messages=[{
                "role": "user",
                "content": (
                    f"Answer from your general knowledge as if returning web search results:\n{query}\n"
                    "Return 2-3 short paragraphs from different perspectives."
                ),
            }],
            max_tokens=400,
        )
        return [result]


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def generate(query: str, contexts: list[str], source: str) -> str:
    context = "\n\n---\n\n".join(contexts)
    return chat(
        system="You are a helpful AI assistant. Answer based on the provided context. Be concise and accurate.",
        messages=[{"role": "user", "content": f"[Context from: {source}]\n\n{context}\n\nQuestion: {query}"}],
        max_tokens=512,
    )


# ---------------------------------------------------------------------------
# CRAG Pipeline
# ---------------------------------------------------------------------------

def crag(query: str, embedder: DenseEmbedder, store: InMemoryStore) -> dict:
    q_vec = embedder.embed_query(query)
    results = store.search(q_vec, top_k=3)

    with console.status("Evaluating retrieval quality..."):
        ev = evaluate(query, results)

    color = "green" if ev.quality == Quality.GOOD else "yellow" if ev.quality == Quality.AMBIGUOUS else "red"
    console.print(f"  Quality: [{color}]{ev.quality.value.upper()}[/] (avg {ev.avg:.1f}/10)  scores: {[round(s,1) for s in ev.scores]}")

    if ev.quality == Quality.GOOD:
        console.print("  [green]→ Refine local context[/green]")
        with console.status("Refining..."):
            ctx = refine(query, results)
        source = "local (refined)"

    elif ev.quality == Quality.BAD:
        console.print("  [red]→ Web fallback[/red]")
        ctx = web_fallback(query)
        source = "web fallback"

    else:
        console.print("  [yellow]→ Local + web fallback[/yellow]")
        with console.status("Refining + web..."):
            ctx = refine(query, results) + web_fallback(query)
        source = "local + web"

    answer = generate(query, ctx, source)
    return {"query": query, "quality": ev.quality, "avg": ev.avg, "source": source, "answer": answer}


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def run_demo():
    console.print(Panel.fit(
        "[bold blue]CRAG — Corrective RAG[/bold blue]",
        subtitle="Retrieve → Evaluate → Branch → Generate — Ollama",
    ))

    embedder = DenseEmbedder()
    store = InMemoryStore()

    with console.status("Building index..."):
        build_index(embedder, store)
    console.print(f"[green]✓[/green] {len(store)} chunks indexed")

    queries = [
        SAMPLE_QUERIES[0],
        SAMPLE_QUERIES[3],
        "What are the benchmark results of GPT-5 on MMLU?",
        SAMPLE_QUERIES[7],
    ]

    for query in queries:
        console.print(f"\n[bold yellow]Q:[/bold yellow] {query}")
        result = crag(query, embedder, store)
        console.print(Panel(
            f"[dim]Source: {result['source']} | Quality: {result['quality'].value} ({result['avg']:.1f}/10)[/dim]\n\n{result['answer']}",
            title="[green]Answer[/green]",
            expand=False,
        ))


if __name__ == "__main__":
    run_demo()
