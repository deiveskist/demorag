# demorag — Professional RAG Reference Implementation

A complete, hands-on exploration of every major RAG (Retrieval-Augmented Generation) architecture, written for AI engineers who want to understand the full landscape from first principles.

---

## Repository Structure

```
demorag/
├── shared/                   # Reusable utilities across all demos
│   ├── embeddings.py         # Embedding model wrappers (dense, sparse, hybrid)
│   ├── chunking.py           # All chunking strategies
│   ├── vectorstore.py        # Chroma + FAISS helpers
│   └── sample_data.py        # Shared corpus for all demos
│
├── naive_rag/                # Baseline: embed → retrieve → generate
├── advanced_rag/             # HyDE, semantic chunking, parent-child, reranking
├── hybrid_rag/               # Dense + BM25 + RRF fusion + contextual retrieval
├── crag/                     # Corrective RAG: evaluate → branch → real web search
├── agentic_rag/              # ReAct loop with multi-query decomposition
├── graph_rag/                # Knowledge graph + community detection
├── rag_evaluation/           # RAGAS-style metrics: faithfulness, relevancy, precision
└── compare.py                # ← Run all pipelines side-by-side on the same queries
```

---

## RAG Architecture Map

```
Naive RAG
  └─► Advanced RAG        (better chunking + reranking)
        └─► Hybrid RAG    (dense + sparse fusion)
              └─► CRAG    (self-correcting retrieval)
                    └─► Agentic RAG  (iterative, multi-step)

Graph RAG  ◄──────────────────────── (parallel track, graph-based)
RAG Evaluation  ◄──────────────────── (applies to all of the above)
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start Ollama (requires nomic-embed-text + qwen3.5:4b pulled)
ollama pull nomic-embed-text
ollama pull qwen3.5:4b

# 3. Run any individual demo
python naive_rag/naive_rag.py
python advanced_rag/advanced_rag.py
python hybrid_rag/hybrid_rag.py
python crag/crag.py
python agentic_rag/agentic_rag.py
python graph_rag/graph_rag.py

# 4. Compare all pipelines on the same queries (the interesting part)
python compare.py                            # side-by-side answers
python compare.py --query "How does BERT work?"  # custom question
python compare.py --eval                     # full metric comparison

# 5. Run the evaluation harness on a specific pipeline
python rag_evaluation/evaluation.py --pipeline naive
python rag_evaluation/evaluation.py --pipeline advanced
python rag_evaluation/evaluation.py --pipeline hybrid
python rag_evaluation/evaluation.py --pipeline all   # comparison table
```

---

## RAG Types Covered

| Type | Key Idea | When to Use |
|------|----------|-------------|
| **Naive RAG** | Fixed chunks → cosine similarity → inject → generate | Baseline, learning, simple Q&A |
| **Advanced RAG** | HyDE + semantic chunks + parent-child + cross-encoder reranker | Most production systems |
| **Hybrid RAG** | Dense + BM25 + RRF fusion + contextual retrieval | Mixed semantic/keyword queries |
| **CRAG** | Retrieval evaluator → Good/Ambiguous/Bad → web fallback | When corpus coverage is uncertain |
| **Agentic RAG** | ReAct loop, iterative retrieval, multi-query | Complex multi-hop reasoning |
| **Graph RAG** | Knowledge graph + community summaries | Entity relationships, global queries |
| **Evaluation** | Faithfulness, relevancy, context precision/recall | Measuring any RAG system |

---

## Embedding Models Reference

| Model | Type | Dims | Notes |
|---|---|---|---|
| `all-MiniLM-L6-v2` | Dense | 384 | Fast, general purpose (default in demos) |
| `bge-large-en-v1.5` | Dense | 1024 | Best open-source for English |
| `e5-mistral-7b-instruct` | Dense | 4096 | Long context, instruction-following |
| `SPLADE` | Sparse | Variable | Learned sparse, great recall |
| BM25 | Sparse | Variable | No neural component, fast |
| ColBERT | Late interaction | Per-token | Highest accuracy, more storage |

---

## Vector Database Decision Guide

| DB | Self-hosted | Hybrid search | Best for |
|---|---|---|---|
| **Chroma** | ✅ | ❌ | Development, demos |
| **FAISS** | ✅ | ❌ | In-process, research |
| **Qdrant** | ✅ | ✅ | Production, Rust performance |
| **Weaviate** | ✅ | ✅ | Built-in BM25, GraphQL |
| **pgvector** | ✅ | With FTS | Already on Postgres |
| **Pinecone** | ❌ | ✅ | Fully managed, easy ops |

---

## Key Papers

- [RAG (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401) — Original paper
- [Self-RAG (Asai et al., 2023)](https://arxiv.org/abs/2310.11511)
- [CRAG (Yan et al., 2024)](https://arxiv.org/abs/2401.15884)
- [Graph RAG (Edge et al., 2024)](https://arxiv.org/abs/2404.16130)
- [RAPTOR (Sarthi et al., 2024)](https://arxiv.org/abs/2401.18059)
- [HyDE (Gao et al., 2022)](https://arxiv.org/abs/2212.10496)
- [Contextual Retrieval (Anthropic, 2024)](https://www.anthropic.com/news/contextual-retrieval)
