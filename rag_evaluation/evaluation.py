"""
RAG Evaluation — RAGAS-inspired metrics via Ollama.

LLM:        qwen3.5:4b   (LLM-as-judge for all 4 metrics)
Embeddings: nomic-embed-text (Answer Relevancy cosine similarity)

Metrics:
  Faithfulness      — claims grounded in context
  Answer Relevancy  — answer addresses the question
  Context Precision — retrieved chunks are useful
  Context Recall    — context covers the ground truth
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import re
from dataclasses import dataclass

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from shared.ollama_client import chat
from shared.embeddings import DenseEmbedder
from shared.chunking import fixed_size_chunks
from shared.vectorstore import InMemoryStore, SearchResult
from shared.sample_data import DOCUMENTS

console = Console()


@dataclass
class EvalSample:
    query: str
    ground_truth: str
    retrieved: list[SearchResult]
    answer: str


@dataclass
class Metric:
    name: str
    score: float
    detail: str


# ---------------------------------------------------------------------------
# LLM judge helpers
# ---------------------------------------------------------------------------

def judge_yes_no(prompt: str) -> bool:
    raw = chat(
        messages=[{"role": "user", "content": prompt + "\n\nAnswer YES or NO only."}],
        max_tokens=10,
    )
    return raw.strip().upper().startswith("YES")


def judge_score(prompt: str) -> float:
    raw = chat(
        messages=[{"role": "user", "content": prompt + "\nReply with ONLY a number 0-10."}],
        max_tokens=10,
    )
    m = re.search(r"\d+(?:\.\d+)?", raw)
    return float(m.group()) if m else 5.0


# ---------------------------------------------------------------------------
# Metric: Faithfulness
# ---------------------------------------------------------------------------

def faithfulness(sample: EvalSample) -> Metric:
    # Decompose answer into claims
    raw = chat(
        messages=[{"role": "user", "content": f"Break this into atomic factual claims (one per line, no bullets):\n\n{sample.answer}"}],
        max_tokens=200,
    )
    claims = [c.strip() for c in raw.strip().splitlines() if c.strip()][:6]
    if not claims:
        return Metric("Faithfulness", 0.0, "No claims extracted")

    context = "\n\n".join(r.text for r in sample.retrieved)
    supported = 0
    details: list[str] = []
    for claim in claims:
        ok = judge_yes_no(f"Context:\n{context}\n\nClaim: {claim}\n\nIs this claim fully supported by the context?")
        if ok:
            supported += 1
        details.append(f"{'✓' if ok else '✗'} {claim[:70]}")

    score = supported / len(claims)
    return Metric("Faithfulness", round(score, 3), "\n".join(details))


# ---------------------------------------------------------------------------
# Metric: Answer Relevancy
# ---------------------------------------------------------------------------

def answer_relevancy(sample: EvalSample, embedder: DenseEmbedder) -> Metric:
    # Generate 3 questions from the answer
    raw = chat(
        messages=[{"role": "user", "content": f"Given this answer:\n{sample.answer}\n\nWrite 3 questions this answer addresses. One per line, no numbering."}],
        max_tokens=150,
    )
    gen_questions = [q.strip() for q in raw.strip().splitlines() if q.strip()][:3]
    if not gen_questions:
        return Metric("Answer Relevancy", 0.0, "Could not generate questions")

    orig_vec = np.array(embedder.embed_query(sample.query))
    sims: list[float] = []
    for q in gen_questions:
        gvec = np.array(embedder.embed_query(q))
        denom = np.linalg.norm(orig_vec) * np.linalg.norm(gvec)
        sim = float(np.dot(orig_vec, gvec) / denom) if denom > 0 else 0.0
        sims.append(sim)

    score = float(np.mean(sims))
    detail = "Generated:\n" + "\n".join(f"  - {q}" for q in gen_questions)
    detail += f"\nSims: {[round(s, 3) for s in sims]}"
    return Metric("Answer Relevancy", round(score, 3), detail)


# ---------------------------------------------------------------------------
# Metric: Context Precision
# ---------------------------------------------------------------------------

def context_precision(sample: EvalSample) -> Metric:
    flags: list[bool] = []
    for r in sample.retrieved:
        ok = judge_yes_no(
            f"Query: {sample.query}\n\nChunk: {r.text}\n\n"
            "Is this chunk relevant and useful for answering the query?"
        )
        flags.append(ok)

    # MAP
    n_rel, precisions = 0, []
    for k, is_rel in enumerate(flags, 1):
        if is_rel:
            n_rel += 1
            precisions.append(n_rel / k)

    score = float(np.mean(precisions)) if precisions else 0.0
    flags_str = " ".join("✓" if f else "✗" for f in flags)
    return Metric("Context Precision", round(score, 3), f"Chunks (rank 1→{len(flags)}): {flags_str}")


# ---------------------------------------------------------------------------
# Metric: Context Recall
# ---------------------------------------------------------------------------

def context_recall(sample: EvalSample) -> Metric:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", sample.ground_truth) if s.strip()][:5]
    if not sentences:
        return Metric("Context Recall", 1.0, "No reference sentences")

    context = "\n\n".join(r.text for r in sample.retrieved)
    supported = 0
    details: list[str] = []
    for sent in sentences:
        ok = judge_yes_no(f"Context:\n{context}\n\nStatement: {sent}\n\nIs this statement supported by the context?")
        if ok:
            supported += 1
        details.append(f"{'✓' if ok else '✗'} {sent[:70]}")

    score = supported / len(sentences)
    return Metric("Context Recall", round(score, 3), "\n".join(details))


# ---------------------------------------------------------------------------
# Build RAG
# ---------------------------------------------------------------------------

def build_rag() -> tuple[DenseEmbedder, InMemoryStore]:
    embedder = DenseEmbedder()
    store = InMemoryStore()
    all_texts, all_embs, all_meta = [], [], []
    for doc in DOCUMENTS:
        for chunk in fixed_size_chunks(doc["text"], chunk_size=512, overlap=64, source=doc["id"]):
            all_texts.append(chunk.text)
            all_meta.append({"title": doc["title"]})
    all_embs = embedder.embed_documents(all_texts)
    store.add(all_texts, all_embs, all_meta)
    return embedder, store


def run_rag(query: str, embedder: DenseEmbedder, store: InMemoryStore) -> tuple[list[SearchResult], str]:
    results = store.search(embedder.embed_query(query), top_k=3)
    context = "\n\n".join(r.text for r in results)
    answer = chat(
        system="You are a helpful assistant. Answer based only on the provided context.",
        messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}],
        max_tokens=256,
    )
    return results, answer


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

EVAL_SET = [
    {
        "query": "What is BERT and who developed it?",
        "ground_truth": (
            "BERT (Bidirectional Encoder Representations from Transformers) was developed "
            "by researchers at Google AI Language. It is pre-trained on masked language "
            "modeling and next sentence prediction tasks."
        ),
    },
    {
        "query": "How does RAG reduce hallucinations in language models?",
        "ground_truth": (
            "RAG reduces hallucinations by grounding generation in retrieved evidence. "
            "Instead of relying solely on parametric knowledge, the model is conditioned "
            "on retrieved documents, allowing it to cite specific sources."
        ),
    },
    {
        "query": "What is HNSW and when would you use it?",
        "ground_truth": (
            "HNSW (Hierarchical Navigable Small World) is an approximate nearest neighbor "
            "algorithm that builds a navigable graph at multiple scales. It is used in "
            "vector databases like FAISS, Pinecone, and Qdrant for fast similarity search."
        ),
    },
]


def run_demo():
    console.print(Panel.fit(
        "[bold blue]RAG Evaluation[/bold blue]",
        subtitle="Faithfulness · Answer Relevancy · Context Precision · Context Recall — Ollama",
    ))

    embedder_eval = DenseEmbedder()

    console.print("\n[cyan]Building RAG index...[/cyan]")
    with console.status("Indexing..."):
        embedder, store = build_rag()
    console.print(f"[green]✓[/green] {len(store)} chunks indexed")

    all_results: list[dict] = []

    for item in EVAL_SET:
        query, ground_truth = item["query"], item["ground_truth"]
        console.print(f"\n[bold yellow]Evaluating:[/bold yellow] {query}")

        with console.status("Running RAG..."):
            retrieved, answer = run_rag(query, embedder, store)
        console.print(f"[dim]Answer: {answer[:100].strip()}...[/dim]")

        sample = EvalSample(query=query, ground_truth=ground_truth, retrieved=retrieved, answer=answer)
        metrics: list[Metric] = []

        with console.status("Faithfulness..."):
            metrics.append(faithfulness(sample))
        with console.status("Answer Relevancy..."):
            metrics.append(answer_relevancy(sample, embedder_eval))
        with console.status("Context Precision..."):
            metrics.append(context_precision(sample))
        with console.status("Context Recall..."):
            metrics.append(context_recall(sample))

        all_results.append({"query": query, "metrics": metrics})

        t = Table(show_header=True, header_style="bold cyan")
        t.add_column("Metric", width=22)
        t.add_column("Score", width=8)
        t.add_column("Grade", width=12)
        for m in metrics:
            if m.score >= 0.8:
                grade = "[green]Excellent[/green]"
            elif m.score >= 0.65:
                grade = "[yellow]Good[/yellow]"
            elif m.score >= 0.5:
                grade = "[orange3]Fair[/orange3]"
            else:
                grade = "[red]Poor[/red]"
            t.add_row(m.name, f"{m.score:.3f}", grade)
        console.print(t)

    # Aggregate
    console.print("\n[bold]Aggregate (mean across all queries)[/bold]")
    summary = Table(show_header=True, header_style="bold cyan")
    summary.add_column("Metric", width=22)
    summary.add_column("Mean", width=8)
    summary.add_column("What it measures", width=50)
    descriptions = {
        "Faithfulness": "No hallucination (claims grounded in context)",
        "Answer Relevancy": "Answer addresses the question",
        "Context Precision": "Retrieved chunks are relevant",
        "Context Recall": "Context contains ground-truth information",
    }
    for name, desc in descriptions.items():
        scores = [m.score for r in all_results for m in r["metrics"] if m.name == name]
        mean = float(np.mean(scores)) if scores else 0.0
        c = "green" if mean >= 0.8 else "yellow" if mean >= 0.65 else "red"
        summary.add_row(name, f"[{c}]{mean:.3f}[/{c}]", desc)
    console.print(summary)


if __name__ == "__main__":
    run_demo()
