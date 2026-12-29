"""
Graph RAG — knowledge graph + community detection via Ollama.

LLM:        qwen3.5:4b   (entity extraction + community summaries + answers)
No embeddings needed for local/global search (pure graph traversal).
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import re
from dataclasses import dataclass, field
from collections import defaultdict

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from shared.ollama_client import chat
from shared.sample_data import DOCUMENTS

console = Console()

try:
    import networkx as nx
    _NX_AVAILABLE = True
except ImportError:
    _NX_AVAILABLE = False
    console.print("[red]pip install networkx[/red]")

try:
    from community import community_louvain
    _LOUVAIN = True
except ImportError:
    _LOUVAIN = False


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class Entity:
    name: str
    entity_type: str
    description: str
    source_doc: str


@dataclass
class Relationship:
    source: str
    target: str
    relation: str
    description: str


@dataclass
class Community:
    community_id: int
    entities: list[str]
    summary: str = ""


@dataclass
class KnowledgeGraph:
    entities: dict[str, Entity] = field(default_factory=dict)
    relationships: list[Relationship] = field(default_factory=list)
    communities: list[Community] = field(default_factory=list)
    graph: object = field(default=None)


# ---------------------------------------------------------------------------
# Entity extraction
# ---------------------------------------------------------------------------

EXTRACT_PROMPT = """Extract the most important entities and relationships from this text.

Entity types: PERSON, ORGANIZATION, MODEL, TECHNIQUE, CONCEPT, BENCHMARK

Respond in this exact JSON (no extra text):
{{
  "entities": [
    {{"name": "...", "type": "...", "description": "one sentence"}},
    ...
  ],
  "relationships": [
    {{"source": "...", "target": "...", "relation": "VERB_PHRASE", "description": "one sentence"}},
    ...
  ]
}}

Extract at most 6 entities and 6 relationships. Focus on the most important.

Text:
{text}"""

def extract(text: str, source: str) -> tuple[list[Entity], list[Relationship]]:
    raw = chat(
        messages=[{"role": "user", "content": EXTRACT_PROMPT.format(text=text)}],
        max_tokens=600,
    )
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return [], []
    try:
        data = json.loads(m.group())
    except json.JSONDecodeError:
        return [], []

    entities = [
        Entity(name=e["name"], entity_type=e.get("type", "CONCEPT"),
               description=e.get("description", ""), source_doc=source)
        for e in data.get("entities", [])
    ]
    relationships = [
        Relationship(source=r["source"], target=r["target"],
                     relation=r.get("relation", "RELATED_TO"), description=r.get("description", ""))
        for r in data.get("relationships", [])
    ]
    return entities, relationships


# ---------------------------------------------------------------------------
# Graph building
# ---------------------------------------------------------------------------

def build_graph(documents: list[dict]) -> KnowledgeGraph:
    if not _NX_AVAILABLE:
        raise RuntimeError("pip install networkx")
    kg = KnowledgeGraph()
    kg.graph = nx.Graph()

    for doc in documents:
        console.print(f"  [dim]Extracting from: {doc['title']}...[/dim]")
        entities, relationships = extract(doc["text"], doc["id"])
        for e in entities:
            kg.entities[e.name] = e
            kg.graph.add_node(e.name, type=e.entity_type, description=e.description)
        for rel in relationships:
            kg.relationships.append(rel)
            if rel.source in kg.entities and rel.target in kg.entities:
                kg.graph.add_edge(rel.source, rel.target, relation=rel.relation)

    console.print(f"  [green]Graph: {kg.graph.number_of_nodes()} nodes, {kg.graph.number_of_edges()} edges[/green]")
    return kg


# ---------------------------------------------------------------------------
# Community detection
# ---------------------------------------------------------------------------

def detect_communities(kg: KnowledgeGraph) -> None:
    if _LOUVAIN:
        partition = community_louvain.best_partition(kg.graph)
    else:
        partition = {node: i for i, comp in enumerate(nx.connected_components(kg.graph)) for node in comp}

    groups: dict[int, list[str]] = defaultdict(list)
    for node, cid in partition.items():
        groups[cid].append(node)
    kg.communities = [Community(community_id=cid, entities=nodes) for cid, nodes in groups.items()]
    console.print(f"  [green]{len(kg.communities)} communities detected[/green]")


# ---------------------------------------------------------------------------
# Community summarization
# ---------------------------------------------------------------------------

def summarize_communities(kg: KnowledgeGraph) -> None:
    for c in kg.communities:
        if not c.entities:
            continue
        descs = [f"- {n}: {kg.entities[n].description}" for n in c.entities[:6] if n in kg.entities]
        rels = [f"- {r.source} → {r.relation} → {r.target}"
                for r in kg.relationships
                if r.source in c.entities and r.target in c.entities][:6]

        c.summary = chat(
            messages=[{
                "role": "user",
                "content": (
                    f"Entities: {', '.join(c.entities[:8])}\n\n"
                    f"Descriptions:\n{chr(10).join(descs) or 'N/A'}\n\n"
                    f"Relationships:\n{chr(10).join(rels) or 'None'}\n\n"
                    "Write 2 sentences summarizing what topic or theme connects these entities."
                ),
            }],
            max_tokens=150,
        ).strip()
        console.print(f"  [dim]Community {c.community_id} ({len(c.entities)} entities): summarized[/dim]")


# ---------------------------------------------------------------------------
# Local Search
# ---------------------------------------------------------------------------

def local_search(query: str, kg: KnowledgeGraph) -> str:
    # Find relevant entities
    entity_list = ", ".join(list(kg.entities.keys())[:30])
    raw = chat(
        messages=[{
            "role": "user",
            "content": (
                f"Query: '{query}'\nEntities: {entity_list}\n\n"
                "List the 3 most relevant entity names, comma-separated. Only entity names, nothing else."
            ),
        }],
        max_tokens=50,
    )
    seeds = [e.strip() for e in raw.strip().split(",") if e.strip() in kg.entities]
    if not seeds:
        seeds = list(kg.entities.keys())[:2]

    # Traverse 2 hops
    relevant: set[str] = set(seeds)
    for s in seeds:
        if s in kg.graph:
            neighbors = list(nx.single_source_shortest_path_length(kg.graph, s, cutoff=2).keys())
            relevant.update(neighbors[:8])

    parts: list[str] = []
    for name in relevant:
        e = kg.entities.get(name)
        if e:
            parts.append(f"Entity: {name} ({e.entity_type})\n{e.description}")
    for rel in kg.relationships:
        if rel.source in relevant and rel.target in relevant:
            parts.append(f"Relationship: {rel.source} → {rel.relation} → {rel.target}: {rel.description}")
    return "\n\n".join(parts[:20])


# ---------------------------------------------------------------------------
# Global Search
# ---------------------------------------------------------------------------

def global_search(kg: KnowledgeGraph) -> str:
    return "\n\n".join(
        f"[Community {c.community_id}: {', '.join(c.entities[:5])}...]\n{c.summary}"
        for c in kg.communities if c.summary
    )


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def generate(query: str, context: str, search_type: str) -> str:
    return chat(
        system="You are a knowledgeable AI assistant. Answer based on the provided knowledge graph context. Cite entity names.",
        messages=[{"role": "user", "content": f"[{search_type}]\n\n{context}\n\nQuestion: {query}"}],
        max_tokens=512,
    )


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def run_demo():
    console.print(Panel.fit(
        "[bold blue]Graph RAG[/bold blue]",
        subtitle="Entity extraction → NetworkX → Communities → Local/Global search — Ollama",
    ))

    console.print("\n[cyan]Phase 1: Extract entities & relationships...[/cyan]")
    kg = build_graph(DOCUMENTS)

    console.print("\n[cyan]Phase 2: Community detection...[/cyan]")
    detect_communities(kg)

    console.print("\n[cyan]Phase 3: Summarize communities...[/cyan]")
    summarize_communities(kg)

    # Stats
    t = Table(title="Knowledge Graph", show_header=True, header_style="bold cyan")
    t.add_column("Metric", width=25)
    t.add_column("Value", width=12)
    t.add_row("Nodes (entities)", str(kg.graph.number_of_nodes()))
    t.add_row("Edges (relationships)", str(kg.graph.number_of_edges()))
    t.add_row("Communities", str(len(kg.communities)))
    console.print(t)

    # Local search
    console.print("\n[bold]Local Search (entity-focused):[/bold]")
    for query in [
        "Who developed BERT and what technique does it use?",
        "What is the connection between RAG and dense retrieval?",
    ]:
        console.print(f"\n[bold yellow]Q:[/bold yellow] {query}")
        ctx = local_search(query, kg)
        with console.status("Generating..."):
            answer = generate(query, ctx, "Local Search")
        console.print(Panel(answer, title="[green]Local[/green]", expand=False))

    # Global search
    console.print("\n[bold]Global Search (thematic):[/bold]")
    query = "What are the main research themes in this corpus?"
    console.print(f"\n[bold yellow]Q:[/bold yellow] {query}")
    ctx = global_search(kg)
    with console.status("Generating..."):
        answer = generate(query, ctx, "Global Search")
    console.print(Panel(answer, title="[green]Global[/green]", expand=False))


if __name__ == "__main__":
    run_demo()
