# Hybrid RAG

Combines dense semantic retrieval with BM25 sparse retrieval, fused via Reciprocal Rank Fusion (RRF). Adds Anthropic's Contextual Retrieval technique.

## The Core Problem With Dense-Only Retrieval

Dense embeddings excel at **semantic similarity** but struggle with:
- Exact string matches: product codes, error codes, names, IDs
- Rare domain-specific terms not seen during embedding training
- Queries where keyword presence is a strong signal

BM25 excels at **keyword matching** but misses:
- Paraphrase: "automobile accident" vs "car crash"
- Concept-level similarity: "happy" vs "joyful"
- Cross-lingual: English query on French documents

**Hybrid search combines both — consistently outperforming either alone.**

## What This Implements

```
Corpus ingestion:
  Contextual Retrieval
    ├── For each chunk, ask the LLM to generate a context header
    ├── Context header: "[This chunk is from X, covering topic Y]"
    └── Store: "context_header + chunk_text"

Dense path:
  sentence-transformers/all-MiniLM-L6-v2
    └── FAISS IndexFlatIP (cosine)
    └── Top-100 candidates

Sparse path:
  BM25 (Okapi BM25, rank_bm25 library)
    └── TF-IDF with saturation and length normalization
    └── Top-100 candidates

Fusion:
  Reciprocal Rank Fusion (RRF)
    ├── score(doc) = Σ 1/(k + rank)
    ├── k=60 (smoothing constant)
    └── Merge dense and sparse ranked lists

Final:
  Top-5 by RRF score → LLM generation
```

## Core Concepts

### BM25 — Best Match 25

BM25 is a probabilistic ranking function. The score for query term `t` in document `d`:

```
BM25(t, d) = IDF(t) * (tf(t,d) * (k1+1)) / (tf(t,d) + k1 * (1 - b + b * |d|/avgdl))
```

Where:
- `IDF(t)`: inverse document frequency — rare terms score higher
- `tf(t,d)`: term frequency in document
- `k1=1.5`: term frequency saturation (diminishing returns for repeated terms)
- `b=0.75`: length normalization (penalizes long documents)
- `|d|/avgdl`: document length relative to corpus average

**Why BM25 still matters in 2024/2025:**
- Wins on exact string matching (product codes, names, error messages)
- Zero infrastructure — pure Python, no GPU
- Interpretable — you can explain WHY a document ranked high
- Strong baseline on BEIR benchmark: BGE-Large beats BM25 on average, but BM25 beats dense on some tasks

### Reciprocal Rank Fusion (RRF)

RRF merges ranked lists without needing to normalize scores across retrieval systems.

```python
# Dense returns: [doc_A: rank 1, doc_B: rank 2, doc_C: rank 5]
# BM25 returns:  [doc_B: rank 1, doc_D: rank 2, doc_A: rank 3]
#
# RRF(doc_A) = 1/(60+1) + 1/(60+3) = 0.0164 + 0.0156 = 0.0320
# RRF(doc_B) = 1/(60+2) + 1/(60+1) = 0.0161 + 0.0164 = 0.0325  ← wins (appeared high in both)
# RRF(doc_C) = 1/(60+5) = 0.0154
# RRF(doc_D) = 1/(60+2) = 0.0161
```

A document that appears in both ranked lists with moderate ranks beats a document that appears only in one list at rank 1. This fusion is robust and requires no hyperparameter tuning (k=60 works well empirically).

**Why not linear combination?** `α * dense_score + (1-α) * bm25_score` requires:
1. Score normalization (dense cosine ∈ [-1,1], BM25 ∈ [0, ∞))
2. Tuning α per domain
RRF avoids both.

### Contextual Retrieval (Anthropic, 2024)

Chunks retrieved without context are often ambiguous:

```
❌ Chunk: "It achieves state-of-the-art results on 11 benchmarks."
   Question: What is "it"? The LLM can't tell without the surrounding document.

✅ Contextual chunk: 
   "[From: BERT paper. Topic: BERT evaluation results on NLP benchmarks.] 
    It achieves state-of-the-art results on 11 benchmarks."
```

For each chunk, before indexing, we ask Claude:
```
Document: {full_document_text}

Here is a chunk from this document:
{chunk_text}

Write a brief (1-2 sentence) context for this chunk that situates it within
the full document. This will be prepended to the chunk for retrieval.
```

Anthropic reports ~49% reduction in retrieval failure rate with this technique.

**Cost:** One LLM call per chunk at ingest time (use prompt caching to reduce cost).

## Running

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
python hybrid_rag/hybrid_rag.py
```

## When Hybrid Beats Single-Retriever

| Query Type | Dense | BM25 | Hybrid |
|------------|-------|------|--------|
| Semantic paraphrase | ✅ | ❌ | ✅ |
| Exact keyword | ❌ | ✅ | ✅ |
| Named entity | ❌ | ✅ | ✅ |
| Conceptual question | ✅ | ❌ | ✅ |
| Mixed | ⚠️ | ⚠️ | ✅ |

## Production Notes

- BM25 index needs to be rebuilt when corpus changes (fast — O(n) in corpus size)
- Dense index needs re-embedding when corpus changes (slower — model inference)
- For very large corpora, store BM25 scores in Elasticsearch alongside your vector store
- Weaviate and Qdrant both support native BM25 + dense hybrid search
