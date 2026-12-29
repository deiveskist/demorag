# Corrective RAG (CRAG)

CRAG adds a **retrieval quality evaluator** to the RAG pipeline. Instead of blindly using whatever was retrieved, the system evaluates whether the retrieval is good enough — and takes corrective action if not.

## Motivation

Standard RAG has a silent failure mode: when the retrieved documents don't actually answer the query, the LLM still generates an answer — often hallucinating one.

**CRAG makes retrieval failure explicit and actionable.**

## What This Implements

```
Query
  │
  ▼
Retrieval (top-k from vector store)
  │
  ▼
Relevance Evaluator
  ├── LLM scores each retrieved chunk: Relevant / Irrelevant / Ambiguous
  │   Score: how well does this chunk help answer the query? (0-10)
  │
  ├── GOOD (avg score > 7):
  │     ├── Knowledge refinement: strip irrelevant sentences from chunks
  │     └── Generate answer from refined context
  │
  ├── BAD (avg score < 4):
  │     ├── Web search fallback (DuckDuckGo or Tavily)
  │     └── Generate answer from web results
  │
  └── AMBIGUOUS (4-7):
        ├── Combine refined local context + web search results
        └── Generate answer from combined context
```

## Core Concepts

### Relevance Evaluation

For each retrieved chunk, we ask the LLM to evaluate relevance:

```
Query: "Who invented the Transformer architecture?"

Chunk: "BERT is a bidirectional encoder... it was developed at Google AI..."
Score: 5/10  → Ambiguous (Google AI is relevant, but doesn't directly answer)

Chunk: "The Transformer was introduced in 'Attention Is All You Need' by Vaswani et al..."
Score: 9/10  → Good
```

The evaluation is LLM-based, not rule-based. This gives nuanced scoring rather than binary relevant/irrelevant.

### Knowledge Refinement

When retrieval is GOOD, noisy sentences in the chunk can still degrade answers. Refinement:
1. Split the chunk into sentences
2. Score each sentence for relevance to the query
3. Keep only sentences above a threshold

```
Chunk: "BERT was developed at Google AI Language. BERT uses masked language modeling. 
        BERT achieves SOTA on 11 benchmarks. The original paper has 10,000 citations."
                                                                            ↑ irrelevant

After refinement: "BERT was developed at Google AI Language. BERT uses masked language modeling."
```

### Web Search Fallback

When local knowledge is insufficient, CRAG queries the web. This is powerful because:
- It handles queries about recent events (after the corpus was indexed)
- It handles queries about topics not in the corpus
- It makes the system self-aware of its knowledge limitations

### Combining Local + Web (Ambiguous Case)

When scores are mixed, we have partial local knowledge. We combine:
1. Refined local context (what we have)
2. Web search results (filling the gaps)

The LLM generates an answer grounded in both sources, with citations.

## Running

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
# Optional: export TAVILY_API_KEY="tvly-..." for better web search
python crag/crag.py
```

## State Machine

```
                    ┌─────────────────┐
                    │   User Query    │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
                    │   Retrieval     │
                    └────────┬────────┘
                             │
                    ┌────────▼─────────────┐
                    │  Relevance Evaluator  │
                    └──┬──────┬────────────┘
                       │      │            │
                    Good   Ambiguous      Bad
                       │      │            │
                 ┌─────▼─┐  ┌─▼────────┐ ┌▼──────────┐
                 │Refine │  │Refine +  │ │Web Search │
                 │Local  │  │Web Search│ │Only       │
                 └───┬───┘  └─────┬────┘ └─────┬─────┘
                     │            │             │
                     └─────┬──────┘─────────────┘
                           │
                   ┌───────▼───────┐
                   │  LLM Generate │
                   └───────────────┘
```

## When to Use CRAG

| Scenario | Use CRAG? |
|----------|-----------|
| Static, complete corpus (e.g., full company knowledge base) | Maybe — adds latency |
| Partial corpus, queries may fall outside it | ✅ Yes |
| Recent events queries | ✅ Yes |
| Cost-sensitive production | ⚠️ Adds 1-2 LLM calls per query |
| Highest reliability requirements | ✅ Yes |

## Comparison to Self-RAG

CRAG is an **inference-time technique** applied to any LLM.  
Self-RAG is a **training-time technique** — the model is trained to emit special tokens like `[Retrieve]`, `[IsRel]`, `[IsSup]`. Self-RAG requires a specially fine-tuned model but has lower latency (no extra LLM call for evaluation).
