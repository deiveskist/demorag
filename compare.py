"""
compare.py — Run all RAG pipelines on the same queries and compare answers side by side.

Usage:
  python compare.py                        # compare all 4 pipelines on 4 sample queries
  python compare.py --query "your question"  # run a custom query across all pipelines
  python compare.py --eval                 # run full evaluation and show metric scores

This is the fastest way to see the difference between RAG architectures.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import argparse
import time

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.columns import Columns

from shared.sample_data import SAMPLE_QUERIES

console = Console()

DEMO_QUERIES = [
    "What is BERT and how was it pre-trained?",
    "How does RAG reduce hallucinations?",
    "What is HNSW and when should I use it?",
    "How does reranking improve retrieval quality?",
]


def build_all_pipelines(console: Console) -> dict:
    from rag_evaluation.evaluation import NaivePipeline, AdvancedPipeline, HybridPipeline, CRAGPipeline

    pipelines = {}
    for name, cls in [
        ("naive_rag", NaivePipeline),
        ("advanced_rag", AdvancedPipeline),
        ("hybrid_rag", HybridPipeline),
        ("crag", CRAGPipeline),
    ]:
        with console.status(f"Building [{name}] index..."):
            pipelines[name] = cls()
        console.print(f"[green]✓[/green] {name}")

    return pipelines


def run_comparison(queries: list[str], pipelines: dict) -> None:
    for query in queries:
        console.print(f"\n[bold yellow]Q: {query}[/bold yellow]")
        console.rule()

        results: dict[str, tuple[str, float]] = {}
        for name, pipeline in pipelines.items():
            t0 = time.time()
            _, answer = pipeline.query(query)
            elapsed = time.time() - t0
            results[name] = (answer, elapsed)

        panels = []
        for name, (answer, elapsed) in results.items():
            panels.append(Panel(
                f"{answer.strip()}\n\n[dim]{elapsed:.1f}s[/dim]",
                title=f"[bold cyan]{name}[/bold cyan]",
                width=60,
                expand=False,
            ))

        console.print(Columns(panels[:2]))
        console.print(Columns(panels[2:]))


def run_eval_comparison() -> None:
    from rag_evaluation.evaluation import (
        EVAL_SET, PIPELINES,
        EvalSample, faithfulness, answer_relevancy, context_precision, context_recall,
    )
    from shared.embeddings import DenseEmbedder

    embedder_eval = DenseEmbedder()
    metric_names = ["Faithfulness", "Answer Relevancy", "Context Precision", "Context Recall"]
    all_means: dict[str, dict[str, float]] = {}

    for pipeline_name, PipelineCls in PIPELINES.items():
        console.print(f"\n[bold]Evaluating {pipeline_name}...[/bold]")
        with console.status("Building index..."):
            pipeline = PipelineCls()

        metric_accum: dict[str, list[float]] = {m: [] for m in metric_names}

        for item in EVAL_SET:
            query, ground_truth = item["query"], item["ground_truth"]
            with console.status(f"{pipeline_name}: {query[:50]}..."):
                retrieved, answer = pipeline.query(query)

            sample = EvalSample(query=query, ground_truth=ground_truth, retrieved=retrieved, answer=answer)
            metric_accum["Faithfulness"].append(faithfulness(sample).score)
            metric_accum["Answer Relevancy"].append(answer_relevancy(sample, embedder_eval).score)
            metric_accum["Context Precision"].append(context_precision(sample).score)
            metric_accum["Context Recall"].append(context_recall(sample).score)

        all_means[pipeline_name] = {k: round(float(np.mean(v)), 3) for k, v in metric_accum.items()}
        console.print(f"[green]✓[/green] {pipeline_name} done: {all_means[pipeline_name]}")

    # Final comparison table
    console.print("\n")
    console.print(Panel.fit("[bold]Pipeline Evaluation Results[/bold] (mean over 10 queries)"))

    t = Table(show_header=True, header_style="bold cyan", show_lines=True)
    t.add_column("Metric", width=22)
    for name in PIPELINES:
        t.add_column(name, width=14, justify="center")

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

    console.print(
        "\n[dim]Higher is better for all metrics.\n"
        "Faithfulness: no hallucinations | Relevancy: answer addresses question\n"
        "Precision: retrieved chunks useful | Recall: context covers ground truth[/dim]"
    )


def main():
    parser = argparse.ArgumentParser(description="Compare RAG pipelines side by side")
    parser.add_argument("--query", "-q", type=str, help="Custom query to run across all pipelines")
    parser.add_argument("--eval", action="store_true", help="Run full evaluation with metric scores")
    args = parser.parse_args()

    console.print(Panel.fit(
        "[bold blue]RAG Pipeline Comparison[/bold blue]",
        subtitle="naive · advanced · hybrid · crag — powered by Ollama",
    ))

    if args.eval:
        run_eval_comparison()
        return

    console.print("\n[cyan]Building all pipeline indexes...[/cyan]")
    pipelines = build_all_pipelines(console)

    queries = [args.query] if args.query else DEMO_QUERIES
    run_comparison(queries, pipelines)


if __name__ == "__main__":
    main()
