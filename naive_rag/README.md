# Naive RAG

The simplest possible RAG pipeline. The purpose is to understand the baseline before learning advanced techniques.

## What This Implements

```
Document corpus
      │
      ▼
  Fixed-size chunking (512 chars, 64 overlap)
      │
      ▼
  Dense embeddings (all-MiniLM-L6-v2, 384 dims)
      │
      ▼
  In-memory vector store (cosine similarity)
      │
      ▼
  Query → embed → top-k retrieval (k=3)
      │
      ▼
  LLM (Claude) with context injection
      │
      ▼
  Response
```

## Core Concepts

### Chunking
Documents are split into fixed-size windows. This is the simplest approach but has real weaknesses:
- A sentence can be cut in half across chunk boundaries
- Related information across a paragraph boundary won't be in the same chunk
- Identical chunk size is rarely optimal for all documents

### Embedding
Each chunk is converted to a dense vector. The model `all-MiniLM-L6-v2`:
- 384 dimensions
- 512 token context window
- Trained on 1 billion+ sentence pairs
- Fast: ~14k sentences/sec on CPU

Similarity is measured by **cosine similarity**: the angle between two vectors in embedding space. Two documents about the same topic should have similar vectors regardless of exact wording.

### Retrieval
At query time:
1. The query is embedded with the **same model** (critical: query and docs must be in the same embedding space)
2. Cosine similarity is computed against all stored chunk vectors
3. Top-k (k=3 by default) chunks are returned

### Context Injection
Retrieved chunks are concatenated into the LLM prompt:
```
You are a helpful assistant. Answer based only on the provided context.

Context:
[Chunk 1 text]
[Chunk 2 text]
[Chunk 3 text]

Question: {query}
Answer:
```

### Why Naive RAG Falls Short

| Problem | Symptom | Solution (see advanced_rag/) |
|---------|---------|------------------------------|
| Poor chunking boundaries | Retrieved chunks miss key sentences | Semantic chunking |
| Query-document vocabulary gap | Query uses different words than the document | HyDE query expansion |
| All chunks treated equally | Noisy/irrelevant chunks degrade answers | Cross-encoder reranking |
| Small chunks = missing context | LLM doesn't have enough context to answer | Parent-child retrieval |
| Dense-only retrieval | Misses exact keyword matches | Hybrid search (BM25 + dense) |

## Running

```bash
cd demorag/
pip install -r requirements.txt
export ANTHROPIC_API_KEY="sk-ant-..."
python naive_rag/naive_rag.py
```

## Key Metrics to Watch
- **Retrieval latency**: time from query to retrieved chunks
- **Faithfulness**: does the answer only use retrieved context?
- **Context relevancy**: are the retrieved chunks actually relevant?
- **Answer correctness**: does the final answer match the ground truth?

## Expected Behavior
The demo indexes 10 AI/ML documents and answers several sample questions. Watch the retrieved chunks — you'll see cases where the top-3 chunks are relevant, and cases where they're not quite right. These failures motivate the advanced techniques.
