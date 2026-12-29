# Graph RAG

Builds a knowledge graph from source documents before answering queries. Entities and their relationships are extracted, organized into communities, and summarized at multiple levels. At query time, the system can traverse the graph for local (entity-focused) or global (theme-focused) queries.

## Why Graph RAG?

Standard RAG retrieves text chunks based on similarity. This breaks down for:

- **Global queries**: "What are the main themes in this corpus?" → No single chunk answers this
- **Multi-hop reasoning**: "Which researchers at Google worked on models that influenced RAG?" → Requires traversing entity relationships across documents
- **Relationship queries**: "How is BERT related to sentence embeddings?" → Requires understanding links between entities

Graph RAG provides a **structured representation** of knowledge instead of flat chunks.

## What This Implements

```
Indexing (offline):
  ┌─────────────────────────────────┐
  │  Documents                      │
  │      ↓                         │
  │  Entity extraction (LLM)        │
  │  "BERT", "Google AI", "MLM"    │
  │      ↓                         │
  │  Relationship extraction (LLM)  │
  │  "BERT → developed_by → Google"│
  │      ↓                         │
  │  Build NetworkX graph           │
  │      ↓                         │
  │  Community detection (Louvain)  │
  │  → Community A: BERT, GPT, LLMs │
  │  → Community B: Vector search   │
  │      ↓                         │
  │  Summarize each community (LLM) │
  └─────────────────────────────────┘

Query time:
  Local Search:  find entity → traverse neighbors → answer
  Global Search: query community summaries → synthesize answer
```

## Core Concepts

### Entity and Relationship Extraction

For each document chunk, we ask the LLM to extract:

**Entities:**
```json
[
  {"name": "BERT", "type": "MODEL", "description": "Bidirectional encoder from Google"},
  {"name": "Google AI Language", "type": "ORGANIZATION", "description": "Google research team"},
  {"name": "masked language modeling", "type": "TECHNIQUE", "description": "Pre-training objective"}
]
```

**Relationships:**
```json
[
  {"source": "BERT", "target": "Google AI Language", "relation": "DEVELOPED_BY"},
  {"source": "BERT", "target": "masked language modeling", "relation": "TRAINED_WITH"},
  {"source": "BERT", "target": "sentence embeddings", "relation": "USED_FOR"}
]
```

### Knowledge Graph

Entities become nodes, relationships become edges:

```
BERT ──────────────────── Google AI Language
  │                              │
  ├── TRAINED_WITH ──── MLM      │
  ├── USED_FOR ──── Sentence Embeddings
  └── INFLUENCED ──── SBERT

GPT ──────────── OpenAI
  └── USES ──── Causal LM

RAG ──────────── Facebook AI Research
  └── USES ──── Dense retrieval
  └── USES ──── BERT (for DPR)
```

### Community Detection (Louvain Algorithm)

The Louvain algorithm finds communities (clusters) in the graph — groups of nodes more connected to each other than to the rest of the graph.

```
Community 0: {BERT, GPT, Transformer, Google AI, OpenAI, LLM, MLM, causal LM}
Community 1: {RAG, Dense retrieval, BM25, FAISS, vector search, embeddings}
Community 2: {HNSW, ANN, IVFFlat, Pinecone, Qdrant, vector databases}
```

Each community corresponds to a **topic cluster** in the corpus.

### Community Summaries

For each community, we ask the LLM to generate a summary:

```
Community 0 Summary:
"This community covers the history of large language models, from the Transformer 
architecture (Vaswani et al., 2017) through BERT and GPT families. Key entities 
include Google AI Language (developed BERT), OpenAI (developed GPT), and core 
pre-training techniques (MLM, causal LM). These models form the foundation for 
modern AI applications."
```

### Local vs Global Search

**Local Search:** Entity-focused queries
```
Query: "Tell me about BERT's training approach"
  → Find "BERT" entity in graph
  → Retrieve entity description + relationships
  → Find neighboring entities: "MLM", "NSP", "Google AI Language"
  → Retrieve their descriptions
  → Generate answer from local neighborhood
```

**Global Search:** Theme-focused queries  
```
Query: "What are the main research themes in this corpus?"
  → Load all community summaries
  → Ask LLM to synthesize across all communities
  → Return: "The corpus covers three main areas: (1) LLM architectures..."
```

## Running

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
python graph_rag/graph_rag.py
```

## Limitations and Trade-offs

| Aspect | Graph RAG | Naive RAG |
|--------|-----------|-----------|
| Global queries | ✅ Excellent | ❌ Poor |
| Entity relationship queries | ✅ Excellent | ⚠️ Inconsistent |
| Simple factoid queries | ⚠️ Overkill | ✅ Efficient |
| Index build time | ❌ Slow (many LLM calls) | ✅ Fast |
| Index cost | ❌ High (entity extraction) | ✅ Low |
| Query latency | Medium | Low |

## Real-World Usage

Microsoft's GraphRAG (open-sourced 2024) uses this approach at scale. It's particularly powerful for:
- Analyzing large document collections (news archives, research papers)
- Answering questions that require understanding the "big picture"
- Building knowledge bases from unstructured text

The Microsoft implementation uses the Leiden algorithm (improvement over Louvain) and hierarchical summarization across community levels.
