# Advanced RAG

Improves on naive RAG with four key techniques applied at pre-retrieval, retrieval, and post-retrieval stages.

## What This Implements

```
Pre-retrieval:
  HyDE (Hypothetical Document Embeddings)
    - LLM generates a fake answer to the query
    - That answer is embedded instead of the raw query
    - Bridges the vocabulary gap between queries and documents

Retrieval:
  Semantic chunking
    - Splits documents at topic boundaries (similarity drop)
    - More coherent chunks than fixed-size

  Parent-child indexing
    - Small child chunks (256 chars) → indexed, searched
    - Large parent chunks (1024 chars) → returned to LLM
    - Best of both: precise retrieval + rich context

Post-retrieval:
  Cross-encoder reranking
    - Bi-encoder retrieves top 20 candidates (fast)
    - Cross-encoder rescores each (query, candidate) pair (slow but accurate)
    - Returns top 5 reranked results
```

## Core Concepts

### HyDE — Hypothetical Document Embeddings

The intuition: queries and documents live in different distributions in embedding space.

A query: *"How does HNSW work?"*  
A document: *"HNSW builds a navigable graph at multiple scales..."*

Queries are short, imperative, and information-seeking. Documents are descriptive and declarative. HyDE bridges this:

1. Ask the LLM: *"Write a document that answers: How does HNSW work?"*
2. Embed the generated document (not the query)
3. Search using that embedding

The generated document looks more like real documents, so retrieval is better. Even if the generated content is factually wrong, the embedding still points in the right direction.

**Trade-off:** An extra LLM call per query (~100ms extra latency).

### Semantic Chunking

Instead of fixed windows, we:
1. Split text into sentences
2. Embed each sentence
3. Compute similarity between adjacent sentences
4. Split where similarity drops below a threshold (topic change)

```
Sentence 1: "BERT is a bidirectional encoder." 
Sentence 2: "It was developed at Google AI."     ← similarity: 0.72 (same topic, no split)
Sentence 3: "Unlike GPT, BERT reads text both directions."  ← similarity: 0.68 (no split)
Sentence 4: "Vector search finds nearest neighbors."  ← similarity: 0.21 (TOPIC CHANGE → split!)
```

**Result:** Chunks that contain topically coherent content.

### Parent-Child Retrieval

The fundamental tension in RAG:
- **Small chunks** = precise retrieval (less noise, higher similarity to query)
- **Large chunks** = better LLM answers (more context, complete thoughts)

Solution: use two levels.

```
Parent chunk (1024 chars): "BERT was developed at Google... [full paragraph about BERT training]"
  └── Child chunk (256 chars): "BERT uses masked language modeling"       ← indexed
  └── Child chunk (256 chars): "BERT is pre-trained on NSP task"            ← indexed
  └── Child chunk (256 chars): "BERT achieves SOTA on 11 benchmarks"        ← indexed

Query: "How is BERT trained?"
  → Retrieves child chunk: "BERT uses masked language modeling"
  → Returns to LLM: the full parent (1024 chars) for context
```

### Cross-Encoder Reranking

**Bi-encoder (retrieval):** query and document are embedded independently, similarity = dot product.  
Fast because document embeddings are pre-computed.

**Cross-encoder (reranking):** query and document are encoded *together* as one input.  
Sees the full interaction between query and document tokens.  
Much more accurate but cannot be pre-computed.

```
Bi-encoder: embed(query) · embed(doc)   → fast, pre-computable
Cross-encoder: encode([query; doc])     → slow, joint reasoning
```

The two-stage pipeline uses the best of both:
- Stage 1: Bi-encoder retrieves top 20 (fast)
- Stage 2: Cross-encoder reranks to top 5 (accurate)

## Running

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
python advanced_rag/advanced_rag.py
```

## Improvements Over Naive RAG

| Metric | Naive RAG | Advanced RAG |
|--------|-----------|--------------|
| Context relevancy | ~0.60 | ~0.78 |
| Faithfulness | ~0.70 | ~0.84 |
| Answer quality (subjective) | Adequate | Good |
| Latency | Low | Medium (+HyDE LLM call, +reranking) |

Numbers are illustrative — actual results depend on corpus and queries.

## When to Use Which Technique

| Technique | Use when |
|-----------|----------|
| HyDE | Queries and documents use different vocabulary |
| Semantic chunking | Documents have clear topic shifts (articles, reports) |
| Parent-child | Documents are long; both precision and context matter |
| Cross-encoder reranking | Almost always — standard in production systems |
