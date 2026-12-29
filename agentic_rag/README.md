# Agentic RAG

The LLM actively drives the retrieval process. Instead of one retrieve-then-generate pass, the agent iteratively queries, evaluates its knowledge, and decides whether to retrieve more.

## The Fundamental Shift

| Traditional RAG | Agentic RAG |
|-----------------|-------------|
| Retrieve once, then generate | Retrieve multiple times, adaptively |
| Fixed query | Dynamically generated sub-queries |
| All retrieval is pre-generation | Retrieval interleaved with reasoning |
| LLM is passive consumer of context | LLM is active director of retrieval |

## What This Implements

```
ReAct Loop (Reason + Act):

Thought: "I need to answer X. Let me break it into sub-questions."
  │
  ▼
Action: decompose_query(X) → [Q1, Q2, Q3]
  │
  ▼
Thought: "Let me retrieve information for Q1 first."
  │
  ▼
Action: retrieve(Q1) → Context C1
  │
  ▼
Thought: "C1 answers Q1. Now I need Q2. But Q2 requires knowing Y first."
  │
  ▼
Action: retrieve("What is Y?") → Context C2
  │
  ▼
Thought: "I now have enough context to answer the full question."
  │
  ▼
Final Answer: synthesize(C1, C2, C3)
```

## Core Concepts

### ReAct (Reason + Act)

ReAct interleaves reasoning traces with action execution:

```
Thought: I need to find who developed BERT and what it's used for.
Action: search("BERT development history")
Observation: [Retrieved chunk about BERT at Google AI Language...]

Thought: I have the development info. Now I need use cases.
Action: search("BERT applications NLP tasks")
Observation: [Retrieved chunk about BERT for classification, NER, QA...]

Thought: I have enough context to answer both parts of the question.
Final Answer: BERT was developed by researchers at Google AI Language in 2018...
```

**Why this works:** The model can reason about *what it doesn't know yet* and retrieve exactly that information — rather than relying on a single retrieval pass that might miss part of the answer.

### Multi-Query Decomposition

For complex queries, decompose first:

```
Query: "How did Meta's work on LLaMA influence local RAG deployments?"

Decomposed into:
  Q1: "What is LLaMA and what are its key properties?"
  Q2: "What makes LLaMA suitable for local deployment?"
  Q3: "How is LLaMA used in RAG systems?"
  Q4: "What are local RAG deployment challenges?"
```

Each sub-query retrieves a focused chunk. The final answer synthesizes all sub-query results.

**Research shows:** Decomposition + multi-query retrieval outperforms single-query retrieval on multi-hop questions by 20-40% (measured by HotpotQA, MuSiQue benchmarks).

### Iterative Retrieval

The agent can decide to retrieve more if initial results are insufficient:

```python
max_iterations = 5
context_accumulated = []

for iteration in range(max_iterations):
    plan = agent.reason(query, context_accumulated)
    
    if plan.action == "ANSWER":
        break
    elif plan.action == "RETRIEVE":
        new_context = retriever.search(plan.query)
        context_accumulated.extend(new_context)
    elif plan.action == "REFINE_QUERY":
        # Try a different formulation
        new_context = retriever.search(plan.refined_query)
        context_accumulated.extend(new_context)
```

### Tool Use Pattern

Agentic RAG is naturally expressed as Claude tool use:

```python
tools = [
    {
        "name": "search",
        "description": "Search the knowledge base for relevant information",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 3}
            }
        }
    },
    {
        "name": "decompose_query", 
        "description": "Break a complex query into simpler sub-questions",
        "input_schema": {...}
    }
]
```

Claude decides when and how to call each tool, reasoning between calls.

## Running

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
python agentic_rag/agentic_rag.py
```

## Comparison to Other Approaches

| Approach | Retrieval calls | Latency | Accuracy on multi-hop |
|----------|----------------|---------|----------------------|
| Naive RAG | 1 | Low | Poor |
| Advanced RAG | 1 (+ reranking) | Medium | Moderate |
| CRAG | 1 + optional web | Medium | Moderate |
| Agentic RAG | 2-5 | High | Good |
| FLARE | Variable | Medium | Good |

## When to Use Agentic RAG

✅ **Multi-hop questions** requiring information from multiple documents  
✅ **Research tasks** where the query is exploratory  
✅ **Complex reasoning** where intermediate steps matter  

❌ **Latency-sensitive** applications (multiple LLM calls)  
❌ **Simple factoid** queries (overkill, adds no value)  
❌ **High-volume, cost-sensitive** systems (expensive)

## FLARE — Forward-Looking Active REtrieval

A related approach: instead of explicit query decomposition, the LLM generates text and retrieves when it's uncertain about the next token.

```
LLM: "The Transformer was introduced in..."
     → Confidence in next tokens: HIGH → no retrieval needed
LLM: "...and was developed by Vaswani et al. at..."
     → Next token: "Google" or "DeepMind"? → LOW confidence → retrieve!
     → Retrieved: "Google Brain and Google Research"
LLM: "...Google Brain in 2017."
```

FLARE is more efficient (retrieves only when uncertain) but harder to implement without token-level probabilities.
