"""
Agentic RAG — LLM-driven iterative retrieval via Ollama tool use.

LLM:        qwen3.5:4b   (ReAct loop — decides when/what to retrieve)
Embeddings: nomic-embed-text

Implements tool use manually (parse tool calls from LLM output) since
qwen3.5:4b supports function calling through Ollama's tools API.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import httpx
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from shared.embeddings import DenseEmbedder
from shared.chunking import fixed_size_chunks
from shared.vectorstore import InMemoryStore
from shared.sample_data import DOCUMENTS, SAMPLE_QUERIES, MULTI_HOP_QUERIES

console = Console()

OLLAMA_BASE = "http://localhost:11434"
LLM_MODEL = "qwen3.5:4b"
_client = httpx.Client(base_url=OLLAMA_BASE, timeout=120.0)


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------

def build_index(embedder: DenseEmbedder, store: InMemoryStore) -> None:
    all_texts, all_embs, all_meta = [], [], []
    for doc in DOCUMENTS:
        for chunk in fixed_size_chunks(doc["text"], chunk_size=512, overlap=64, source=doc["id"]):
            all_texts.append(chunk.text)
            all_meta.append({**chunk.metadata, "title": doc["title"]})
    all_embs = embedder.embed_documents(all_texts)
    store.add(all_texts, all_embs, all_meta)


# ---------------------------------------------------------------------------
# Tool definitions (Ollama function-calling format)
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": (
                "Search the knowledge base for documents relevant to a query. "
                "Returns the most relevant text chunks. Use specific queries for precise results."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query"},
                    "top_k": {"type": "integer", "description": "Number of results (default 3)"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "decompose_query",
            "description": (
                "Break a complex question into 2-4 simpler sub-questions "
                "that can each be answered by searching the knowledge base independently."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "original_question": {"type": "string"},
                },
                "required": ["original_question"],
            },
        },
    },
]

SYSTEM_PROMPT = """You are a helpful AI assistant with access to a knowledge base.

To answer questions well:
1. For simple questions: search directly
2. For complex questions: first decompose into sub-questions, then search each
3. After searching, evaluate whether you have enough information
4. If needed, refine and search again
5. When you have sufficient information, provide a comprehensive answer

Always ground your final answer in the retrieved context."""


# ---------------------------------------------------------------------------
# Tool execution
# ---------------------------------------------------------------------------

def execute_search(query: str, embedder: DenseEmbedder, store: InMemoryStore, top_k: int = 3) -> str:
    q_vec = embedder.embed_query(query)
    results = store.search(q_vec, top_k=top_k)
    if not results:
        return "No relevant documents found."
    parts = [
        f"[Result {i+1} | {r.metadata.get('title','?')} | score={r.score:.3f}]\n{r.text}"
        for i, r in enumerate(results)
    ]
    console.print(f"  [cyan]search({query!r})[/cyan] → {len(results)} results")
    return "\n\n".join(parts)


def execute_decompose(question: str) -> str:
    from shared.ollama_client import chat
    response = chat(
        messages=[{
            "role": "user",
            "content": (
                f"Break this complex question into 2-4 simpler sub-questions "
                f"that can each be answered independently:\n\n{question}\n\n"
                "Return ONLY the sub-questions, one per line."
            ),
        }],
        max_tokens=200,
    )
    console.print(f"  [magenta]decompose[/magenta] → {response.strip()[:100]}")
    return f"Decomposed into sub-questions:\n{response.strip()}"


# ---------------------------------------------------------------------------
# Agentic ReAct loop using Ollama's native tool-use API
# ---------------------------------------------------------------------------

def agentic_rag(query: str, embedder: DenseEmbedder, store: InMemoryStore, max_iter: int = 6) -> dict:
    messages = [{"role": "user", "content": query}]
    iterations = 0
    tool_calls_made: list[dict] = []

    while iterations < max_iter:
        iterations += 1

        resp = _client.post("/api/chat", json={
            "model": LLM_MODEL,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + messages,
            "tools": TOOLS,
            "stream": False,
            "think": False,
            "options": {"num_predict": 1024},
        })
        resp.raise_for_status()
        data = resp.json()
        msg = data["message"]

        # No tool call → final answer
        if not msg.get("tool_calls"):
            return {
                "query": query,
                "answer": msg.get("content", "").strip(),
                "iterations": iterations,
                "tool_calls": tool_calls_made,
            }

        # Execute tool calls
        messages.append({"role": "assistant", "content": msg.get("content", ""), "tool_calls": msg["tool_calls"]})

        for tc in msg["tool_calls"]:
            fn = tc["function"]
            name = fn["name"]
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}

            tool_calls_made.append({"tool": name, "input": args})

            if name == "search":
                result = execute_search(args.get("query", query), embedder, store, args.get("top_k", 3))
            elif name == "decompose_query":
                result = execute_decompose(args.get("original_question", query))
            else:
                result = f"Unknown tool: {name}"

            messages.append({"role": "tool", "content": result})

    return {
        "query": query,
        "answer": "Max iterations reached.",
        "iterations": iterations,
        "tool_calls": tool_calls_made,
    }


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def run_demo():
    console.print(Panel.fit(
        "[bold blue]Agentic RAG[/bold blue]",
        subtitle="ReAct loop via Ollama tool use — qwen3.5:4b",
    ))

    embedder = DenseEmbedder()
    store = InMemoryStore()

    with console.status("Building index..."):
        build_index(embedder, store)
    console.print(f"[green]✓[/green] {len(store)} chunks indexed")

    demo_queries = [
        SAMPLE_QUERIES[0],
        SAMPLE_QUERIES[5],
        MULTI_HOP_QUERIES[0],
        MULTI_HOP_QUERIES[2],
    ]

    for query in demo_queries:
        console.print(f"\n[bold yellow]Q:[/bold yellow] {query}")
        console.print("[dim]Agent trace:[/dim]")

        result = agentic_rag(query, embedder, store)

        if result["tool_calls"]:
            t = Table(show_header=True, header_style="bold cyan")
            t.add_column("Step", width=5)
            t.add_column("Tool", width=18)
            t.add_column("Input", width=60)
            for i, call in enumerate(result["tool_calls"]):
                t.add_row(str(i + 1), call["tool"], json.dumps(call["input"])[:60])
            console.print(t)

        console.print(Panel(
            f"[dim]Iterations: {result['iterations']} | Calls: {len(result['tool_calls'])}[/dim]\n\n{result['answer']}",
            title="[green]Answer[/green]",
            expand=False,
        ))


if __name__ == "__main__":
    run_demo()
