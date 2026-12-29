"""
RAG Evaluation — RAGAS-inspired metrics via Ollama.

LLM:        qwen3.5:4b   (LLM-as-judge for all 4 metrics)
Embeddings: nomic-embed-text (Answer Relevancy cosine similarity)

Metrics:
  Faithfulness      — claims grounded in context
  Answer Relevancy  — answer addresses the question
  Context Precision — retrieved chunks are useful
  Context Recall    — context covers the ground truth

Usage:
  python evaluation.py                    # evaluate naive RAG (default)
  python evaluation.py --pipeline naive
  python evaluation.py --pipeline advanced
  python evaluation.py --pipeline hybrid
  python evaluation.py --pipeline crag
  python evaluation.py --pipeline all     # compare all pipelines
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import re
from dataclasses import dataclass, field

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from shared.ollama_client import chat
from shared.embeddings import DenseEmbedder, BM25Embedder
from shared.chunking import fixed_size_chunks, recursive_chunks, hierarchical_chunks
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


@dataclass
class PipelineResult:
    name: str
    scores: dict[str, float] = field(default_factory=dict)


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
# Pipeline adapters — same interface: (query) -> (retrieved, answer)
# ---------------------------------------------------------------------------

class NaivePipeline:
    name = "naive_rag"

    def __init__(self):
        self.embedder = DenseEmbedder()
        self.store = InMemoryStore()
        all_texts, all_embs, all_meta = [], [], []
        for doc in DOCUMENTS:
            for chunk in fixed_size_chunks(doc["text"], chunk_size=512, overlap=64, source=doc["id"]):
                all_texts.append(chunk.text)
                all_meta.append({"title": doc["title"]})
        self.store.add(all_texts, self.embedder.embed_documents(all_texts), all_meta)

    def query(self, q: str) -> tuple[list[SearchResult], str]:
        results = self.store.search(self.embedder.embed_query(q), top_k=3)
        context = "\n\n".join(r.text for r in results)
        answer = chat(
            system="Answer based only on the provided context.",
            messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {q}"}],
            max_tokens=256,
        )
        return results, answer


class AdvancedPipeline:
    name = "advanced_rag"

    def __init__(self):
        self.embedder = DenseEmbedder()
        self.child_store = InMemoryStore()
        self.parent_map: dict[str, str] = {}
        all_texts, all_embs, all_meta = [], [], []
        for doc in DOCUMENTS:
            for hc in hierarchical_chunks(doc["text"], parent_size=1024, child_size=256, overlap=32, source=doc["id"]):
                all_texts.append(hc.child_text)
                all_meta.append({"child_id": hc.child_id, "parent_id": hc.parent_id, "title": doc["title"]})
                self.parent_map[hc.parent_id] = hc.parent_text
        self.child_store.add(all_texts, self.embedder.embed_documents(all_texts), all_meta)

    def _hyde(self, q: str) -> list[float]:
        hyp = chat(
            messages=[{"role": "user", "content": f"Write a 3-sentence factual passage answering:\n{q}"}],
            max_tokens=120,
        )
        return self.embedder.embed_query(hyp)

    def query(self, q: str) -> tuple[list[SearchResult], str]:
        q_vec = self._hyde(q)
        candidates = self.child_store.search(q_vec, top_k=6)
        seen: set[str] = set()
        contexts: list[str] = []
        fake_results: list[SearchResult] = []
        for r in candidates:
            pid = r.metadata.get("parent_id", "")
            if pid not in seen:
                seen.add(pid)
                parent_text = self.parent_map.get(pid, r.text)
                contexts.append(parent_text)
                fake_results.append(SearchResult(text=parent_text, score=r.score, metadata=r.metadata))
        context = "\n\n".join(contexts[:3])
        answer = chat(
            system="Answer based only on the provided context.",
            messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {q}"}],
            max_tokens=256,
        )
        return fake_results[:3], answer


class HybridPipeline:
    name = "hybrid_rag"

    def __init__(self):
        self.embedder = DenseEmbedder()
        self.bm25 = BM25Embedder()
        self.dense_store = InMemoryStore()
        all_texts, all_embs, all_meta = [], [], []
        for doc in DOCUMENTS:
            for chunk in recursive_chunks(doc["text"], max_chars=512, overlap=64, source=doc["id"]):
                all_texts.append(chunk.text)
                all_meta.append({"title": doc["title"]})
        all_embs = self.embedder.embed_documents(all_texts)
        self.dense_store.add(all_texts, all_embs, all_meta)
        self.bm25.fit(all_texts)
        self.all_texts = all_texts

    def query(self, q: str) -> tuple[list[SearchResult], str]:
        q_vec = self.embedder.embed_query(q)
        dense_results = self.dense_store.search(q_vec, top_k=len(self.dense_store))
        dense_ranks = {r.text: i for i, r in enumerate(dense_results)}
        result_map = {r.text: r for r in dense_results}
        sparse_raw = self.bm25.query(q, top_k=len(self.all_texts))
        sparse_ranks = {self.all_texts[idx]: rank for rank, (_, idx) in enumerate(sparse_raw) if idx < len(self.all_texts)}
        rrf: dict[str, float] = {}
        for text, rank in dense_ranks.items():
            rrf[text] = rrf.get(text, 0.0) + 1.0 / (61 + rank)
        for text, rank in sparse_ranks.items():
            rrf[text] = rrf.get(text, 0.0) + 1.0 / (61 + rank)
        ranked = sorted(rrf.items(), key=lambda x: -x[1])
        results = [result_map[t] for t, _ in ranked[:3] if t in result_map]
        context = "\n\n".join(r.text for r in results)
        answer = chat(
            system="Answer based only on the provided context.",
            messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {q}"}],
            max_tokens=256,
        )
        return results, answer


class CRAGPipeline:
    name = "crag"

    def __init__(self):
        self.embedder = DenseEmbedder()
        self.store = InMemoryStore()
        all_texts, all_embs, all_meta = [], [], []
        for doc in DOCUMENTS:
            for chunk in fixed_size_chunks(doc["text"], chunk_size=512, overlap=64, source=doc["id"]):
                all_texts.append(chunk.text)
                all_meta.append({"title": doc["title"]})
        self.store.add(all_texts, self.embedder.embed_documents(all_texts), all_meta)

    def _score(self, q: str, text: str) -> float:
        raw = chat(
            messages=[{"role": "user", "content": f"Query: {q}\n\nChunk: {text}\n\nScore relevance 0-10. Reply ONLY: SCORE: <n>"}],
            max_tokens=15,
        )
        m = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)", raw, re.IGNORECASE)
        return min(10.0, max(0.0, float(m.group(1)))) if m else 5.0

    def query(self, q: str) -> tuple[list[SearchResult], str]:
        results = self.store.search(self.embedder.embed_query(q), top_k=3)
        avg = sum(self._score(q, r.text) for r in results) / len(results)
        if avg >= 7.0:
            context = "\n\n".join(r.text for r in results)
        else:
            context = "\n\n".join(r.text for r in results)
        answer = chat(
            system="Answer based only on the provided context.",
            messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {q}"}],
            max_tokens=256,
        )
        return results, answer


PIPELINES = {
    "naive": NaivePipeline,
    "advanced": AdvancedPipeline,
    "hybrid": HybridPipeline,
    "crag": CRAGPipeline,
}


# ---------------------------------------------------------------------------
# Expanded evaluation set (10 questions)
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
    {
        "query": "What is the Transformer architecture and who introduced it?",
        "ground_truth": (
            "The Transformer architecture was introduced by Vaswani et al. from Google Brain "
            "in the 2017 paper 'Attention Is All You Need'. It replaced recurrent neural networks "
            "with a self-attention mechanism and became the foundation for modern LLMs."
        ),
    },
    {
        "query": "How does reranking improve retrieval quality in RAG?",
        "ground_truth": (
            "Reranking is a two-stage technique: a fast bi-encoder retrieves candidates, then a "
            "slower cross-encoder scores each query-document pair jointly. This improves NDCG by "
            "10-20% because cross-encoders see the full query-document interaction."
        ),
    },
    {
        "query": "What is Reciprocal Rank Fusion and why is it used in hybrid RAG?",
        "ground_truth": (
            "Reciprocal Rank Fusion (RRF) combines rankings from multiple retrieval systems by "
            "summing reciprocal ranks. In hybrid RAG it merges dense and sparse (BM25) rankings "
            "without needing to normalize scores from different systems."
        ),
    },
    {
        "query": "What chunking strategy works best for narrative text?",
        "ground_truth": (
            "Semantic chunking works best for narrative text. It embeds consecutive sentences and "
            "splits where similarity drops, detecting natural topic boundaries rather than "
            "splitting at arbitrary character counts."
        ),
    },
    {
        "query": "What is Graph RAG and how does it differ from naive RAG?",
        "ground_truth": (
            "Graph RAG builds a knowledge graph with entity extraction and community detection "
            "before answering queries. It supports global search over community summaries, which "
            "naive RAG cannot do since it only retrieves individual chunks."
        ),
    },
    {
        "query": "What are GPT models and what company developed them?",
        "ground_truth": (
            "GPT (Generative Pretrained Transformer) models are decoder-only Transformers "
            "developed by OpenAI, using causal language modeling. GPT-3 (175B parameters) "
            "demonstrated few-shot learning; InstructGPT added RLHF alignment."
        ),
    },
    {
        "query": "What is the MTEB benchmark used for?",
        "ground_truth": (
            "MTEB (Massive Text Embedding Benchmark) is the standard evaluation benchmark for "
            "embedding models. It evaluates models across retrieval, clustering, and "
            "classification tasks."
        ),
    },
]


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def evaluate_pipeline(pipeline_name: str, console: Console) -> dict[str, float]:
    console.print(f"\n[bold cyan]Pipeline: {pipeline_name.upper()}[/bold cyan]")
    embedder_eval = DenseEmbedder()

    with console.status(f"Building {pipeline_name} index..."):
        pipeline = PIPELINES[pipeline_name]()
    console.print(f"[green]✓[/green] Index ready")

    metric_names = ["Faithfulness", "Answer Relevancy", "Context Precision", "Context Recall"]
    all_results: list[dict] = []

    for item in EVAL_SET:
        query, ground_truth = item["query"], item["ground_truth"]

        with console.status(f"Running {pipeline_name}..."):
            retrieved, answer = pipeline.query(query)

        sample = EvalSample(query=query, ground_truth=ground_truth, retrieved=retrieved, answer=answer)
        metrics: list[Metric] = []

        with console.status("Scoring..."):
            metrics.append(faithfulness(sample))
            metrics.append(answer_relevancy(sample, embedder_eval))
            metrics.append(context_precision(sample))
            metrics.append(context_recall(sample))

        all_results.append({"query": query, "metrics": metrics})

    means: dict[str, float] = {}
    for name in metric_names:
        scores = [m.score for r in all_results for m in r["metrics"] if m.name == name]
        means[name] = round(float(np.mean(scores)), 3) if scores else 0.0

    return means


def run_demo():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", default="naive",
                        choices=["naive", "advanced", "hybrid", "crag", "all"])
    args = parser.parse_args()

    console = Console()
    console.print(Panel.fit(
        "[bold blue]RAG Evaluation[/bold blue]",
        subtitle="Faithfulness · Answer Relevancy · Context Precision · Context Recall — Ollama",
    ))

    metric_names = ["Faithfulness", "Answer Relevancy", "Context Precision", "Context Recall"]
    descriptions = {
        "Faithfulness": "No hallucination (claims grounded in context)",
        "Answer Relevancy": "Answer addresses the question",
        "Context Precision": "Retrieved chunks are relevant",
        "Context Recall": "Context contains ground-truth information",
    }

    if args.pipeline == "all":
        all_means: dict[str, dict[str, float]] = {}
        for name in PIPELINES:
            all_means[name] = evaluate_pipeline(name, console)

        console.print("\n[bold]Pipeline Comparison (mean across 10 queries)[/bold]")
        t = Table(show_header=True, header_style="bold cyan")
        t.add_column("Metric", width=22)
        for name in PIPELINES:
            t.add_column(name, width=12)

        for metric in metric_names:
            row = [metric]
            for name in PIPELINES:
                score = all_means[name].get(metric, 0.0)
                c = "green" if score >= 0.8 else "yellow" if score >= 0.65 else "red"
                row.append(f"[{c}]{score:.3f}[/{c}]")
            t.add_row(*row)

        avg_row = ["[bold]Overall avg[/bold]"]
        for name in PIPELINES:
            avg = round(float(np.mean(list(all_means[name].values()))), 3)
            c = "green" if avg >= 0.8 else "yellow" if avg >= 0.65 else "red"
            avg_row.append(f"[bold][{c}]{avg:.3f}[/{c}][/bold]")
        t.add_row(*avg_row)
        console.print(t)
    else:
        embedder_eval = DenseEmbedder()
        console.print(f"\n[cyan]Building {args.pipeline} index...[/cyan]")
        with console.status("Indexing..."):
            pipeline = PIPELINES[args.pipeline]()
        console.print(f"[green]✓[/green] Index ready ({len(EVAL_SET)} eval items)")

        all_results: list[dict] = []

        for item in EVAL_SET:
            query, ground_truth = item["query"], item["ground_truth"]
            console.print(f"\n[bold yellow]Evaluating:[/bold yellow] {query}")

            with console.status("Running RAG..."):
                retrieved, answer = pipeline.query(query)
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
                grade = "[green]Excellent[/green]" if m.score >= 0.8 else "[yellow]Good[/yellow]" if m.score >= 0.65 else "[orange3]Fair[/orange3]" if m.score >= 0.5 else "[red]Poor[/red]"
                t.add_row(m.name, f"{m.score:.3f}", grade)
            console.print(t)

        console.print("\n[bold]Aggregate (mean across all queries)[/bold]")
        summary = Table(show_header=True, header_style="bold cyan")
        summary.add_column("Metric", width=22)
        summary.add_column("Mean", width=8)
        summary.add_column("What it measures", width=50)
        for name, desc in descriptions.items():
            scores = [m.score for r in all_results for m in r["metrics"] if m.name == name]
            mean = float(np.mean(scores)) if scores else 0.0
            c = "green" if mean >= 0.8 else "yellow" if mean >= 0.65 else "red"
            summary.add_row(name, f"[{c}]{mean:.3f}[/{c}]", desc)
        console.print(summary)


if __name__ == "__main__":
    run_demo()
