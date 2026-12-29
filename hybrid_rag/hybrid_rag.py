"""
Hybrid RAG — dense (nomic-embed-text) + BM25 + RRF + contextual retrieval via Ollama.

LLM:        qwen3.5:4b   (context headers + final answer)
Embeddings: nomic-embed-text (768 dims)
Sparse:     BM25 (rank_bm25)
Fusion:     Reciprocal Rank Fusion (k=60)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from shared.ollama_client import chat
from shared.embeddings import DenseEmbedder, BM25Embedder
from shared.chunking import recursive_chunks
from shared.vectorstore import InMemoryStore, SearchResult
from shared.sample_data import DOCUMENTS, SAMPLE_QUERIES

console = Console()

SYSTEM_PROMPT = (
    "You are a helpful AI assistant. Answer based only on the provided context. "
    "Cite the source title when using specific facts."
)


# ---------------------------------------------------------------------------
# Contextual Retrieval — LLM adds a context header to each chunk
# ---------------------------------------------------------------------------

def add_context_header(full_doc: str, chunk: str, title: str) -> str:
    header = chat(
        messages=[{
            "role": "user",
            "content": (
                f"Document title: {title}\n\n"
                f"Document excerpt (context, do not reproduce):\n{full_doc[:600]}\n\n"
                f"Chunk:\n{chunk}\n\n"
                "Write 1 sentence situating this chunk within the document. "
                "Be specific. No bullets, no preamble."
            ),
        }],
        max_tokens=80,
    )
    return f"[Context: {header.strip()}]\n\n{chunk}"


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------

def build_index(
    embedder: DenseEmbedder,
    bm25: BM25Embedder,
    dense_store: InMemoryStore,
    use_contextual: bool = True,
) -> list[str]:
    all_texts: list[str] = []
    all_metadatas: list[dict] = []

    for doc in DOCUMENTS:
        chunks = recursive_chunks(doc["text"], max_chars=512, overlap=64, source=doc["id"])
        for chunk in chunks:
            if use_contextual:
                with console.status(f"Contextualizing '{doc['title']}'..."):
                    text = add_context_header(doc["text"], chunk.text, doc["title"])
            else:
                text = chunk.text
            all_texts.append(text)
            all_metadatas.append({**chunk.metadata, "title": doc["title"]})

    console.print(f"  [dim]Embedding {len(all_texts)} chunks...[/dim]")
    embeddings = embedder.embed_documents(all_texts)
    dense_store.add(all_texts, embeddings, all_metadatas)
    bm25.fit(all_texts)
    return all_texts


# ---------------------------------------------------------------------------
# Hybrid retrieval with RRF
# ---------------------------------------------------------------------------

def hybrid_retrieve(
    query: str,
    embedder: DenseEmbedder,
    bm25: BM25Embedder,
    dense_store: InMemoryStore,
    all_texts: list[str],
    top_k: int = 5,
    rrf_k: int = 60,
) -> list[tuple[float, SearchResult]]:
    # Dense
    q_vec = embedder.embed_query(query)
    dense_results = dense_store.search(q_vec, top_k=len(dense_store))
    dense_ranks = {r.text: i for i, r in enumerate(dense_results)}
    result_map = {r.text: r for r in dense_results}

    # Sparse
    sparse_ranked_raw = bm25.query(query, top_k=len(all_texts))
    sparse_ranks: dict[str, int] = {}
    for rank, (_, idx) in enumerate(sparse_ranked_raw):
        if idx < len(all_texts):
            sparse_ranks[all_texts[idx]] = rank

    # RRF
    rrf: dict[str, float] = {}
    for text, rank in dense_ranks.items():
        rrf[text] = rrf.get(text, 0.0) + 1.0 / (rrf_k + rank + 1)
    for text, rank in sparse_ranks.items():
        rrf[text] = rrf.get(text, 0.0) + 1.0 / (rrf_k + rank + 1)

    ranked = sorted(rrf.items(), key=lambda x: -x[1])
    return [(score, result_map[text]) for text, score in ranked[:top_k] if text in result_map]


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def generate(query: str, results: list[tuple[float, SearchResult]]) -> str:
    parts = [f"[Source: {r.metadata.get('title', '?')}]\n{r.text}" for _, r in results]
    context = "\n\n---\n\n".join(parts)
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
        "[bold blue]Hybrid RAG[/bold blue]",
        subtitle="Dense + BM25 + RRF + Contextual Retrieval — Ollama",
    ))

    embedder = DenseEmbedder()
    bm25 = BM25Embedder()
    dense_store = InMemoryStore()

    console.print("\n[cyan]Building contextual index...[/cyan]")
    all_texts = build_index(embedder, bm25, dense_store, use_contextual=True)
    console.print(f"[green]✓[/green] {len(all_texts)} chunks (dense + BM25)")

    demo_queries = [
        "What is BERT and how was it pre-trained?",
        "HNSW graph navigable small world ANN",
        "Which researchers at Facebook developed RAG?",
        SAMPLE_QUERIES[7],
    ]

    for query in demo_queries:
        console.print(f"\n[bold yellow]Q:[/bold yellow] {query}")
        results = hybrid_retrieve(query, embedder, bm25, dense_store, all_texts, top_k=5)

        t = Table(show_header=True, header_style="bold cyan")
        t.add_column("#", width=3)
        t.add_column("RRF", width=8)
        t.add_column("Source", width=22)
        t.add_column("Preview", width=55)
        for i, (score, r) in enumerate(results):
            t.add_row(str(i + 1), f"{score:.4f}", r.metadata.get("title", "?"), r.text[:55].replace("\n", " ") + "...")
        console.print(t)

        with console.status("Generating..."):
            answer = generate(query, results)
        console.print(Panel(answer, title="[green]Answer[/green]", expand=False))


if __name__ == "__main__":
    run_demo()
