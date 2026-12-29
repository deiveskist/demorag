"""
Naive RAG — baseline pipeline using Ollama.

LLM:        qwen3.5:4b
Embeddings: nomic-embed-text (768 dims)
Pipeline:   fixed-size chunks → embed → cosine search → LLM
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from shared.ollama_client import chat
from shared.embeddings import DenseEmbedder
from shared.chunking import fixed_size_chunks
from shared.vectorstore import InMemoryStore
from shared.sample_data import DOCUMENTS, SAMPLE_QUERIES

console = Console()

SYSTEM_PROMPT = (
    "You are a helpful AI assistant. Answer the user's question using ONLY the provided context. "
    "If the context does not contain enough information, say so explicitly. "
    "Do not use knowledge outside the provided context."
)


def build_index(embedder: DenseEmbedder, store: InMemoryStore) -> int:
    all_texts, all_embeddings, all_metadatas = [], [], []
    for doc in DOCUMENTS:
        for chunk in fixed_size_chunks(doc["text"], chunk_size=512, overlap=64, source=doc["id"]):
            all_texts.append(chunk.text)
            all_metadatas.append({**chunk.metadata, "title": doc["title"]})
    console.print(f"  [dim]Embedding {len(all_texts)} chunks with nomic-embed-text...[/dim]")
    all_embeddings = embedder.embed_documents(all_texts)
    store.add(all_texts, all_embeddings, all_metadatas)
    return len(all_texts)


def retrieve(query: str, embedder: DenseEmbedder, store: InMemoryStore, top_k: int = 3):
    return store.search(embedder.embed_query(query), top_k=top_k)


def generate(query: str, results) -> str:
    context_parts = [
        f"[Source: {r.metadata.get('title', 'Unknown')}]\n{r.text}"
        for r in results
    ]
    context = "\n\n---\n\n".join(context_parts)
    return chat(
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}],
        max_tokens=512,
    )


def run_demo():
    console.print(Panel.fit(
        "[bold blue]Naive RAG[/bold blue]",
        subtitle="nomic-embed-text + qwen3.5:4b via Ollama",
    ))

    embedder = DenseEmbedder()
    store = InMemoryStore()

    with console.status("Building index..."):
        n = build_index(embedder, store)
    console.print(f"[green]✓[/green] {len(DOCUMENTS)} docs → {n} chunks indexed")

    for query in SAMPLE_QUERIES[:4]:
        console.print(f"\n[bold yellow]Q:[/bold yellow] {query}")
        results = retrieve(query, embedder, store, top_k=3)

        t = Table(show_header=True, header_style="bold cyan")
        t.add_column("#", width=3)
        t.add_column("Score", width=6)
        t.add_column("Source", width=22)
        t.add_column("Preview", width=60)
        for i, r in enumerate(results):
            t.add_row(
                str(i + 1),
                f"{r.score:.3f}",
                r.metadata.get("title", "?"),
                r.text[:60].replace("\n", " ") + "...",
            )
        console.print(t)

        with console.status("Generating..."):
            answer = generate(query, results)
        console.print(Panel(answer, title="[green]Answer[/green]", expand=False))


if __name__ == "__main__":
    run_demo()
