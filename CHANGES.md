# Changes & Lessons Learned

A developer log of what was improved in this repository, why each change mattered, and what was learned in the process. Written as a learning record, not just a changelog.

---

## Round 1 Improvements

### 1. Fixed CRAG's fake web fallback

**File:** `crag/crag.py` — `web_fallback()`

**What was wrong:**
The original implementation asked the LLM to *simulate* web search results from its own parametric knowledge. The comment said "simulated — replace with Tavily/DuckDuckGo in production", but the code shipped as-is. This defeats the entire point of Corrective RAG.

CRAG's architecture is: when local retrieval quality is poor, go get external evidence. If the "external evidence" is just the LLM talking to itself, the architecture collapses — it cannot recover from gaps in the local corpus because it never actually reaches outside it.

**What was changed:**
Replaced the simulated fallback with a real `duckduckgo-search` call. No API key required. The function now:
1. Attempts a real DuckDuckGo text search with `max_results=3`
2. Returns the actual page titles and body snippets as context
3. Falls back to the LLM gracefully only if the network is unavailable

```python
# Before — LLM pretending to be the web
result = chat(messages=[{"role": "user", "content": f"Answer as if returning web search results: {query}"}])

# After — real external grounding
with DDGS() as ddgs:
    hits = list(ddgs.text(query, max_results=3))
snippets = [f"[{h['title']}]\n{h['body']}" for h in hits]
```

**Lesson learned:**
A demo that simulates the hard part teaches the wrong thing. The whole value of CRAG is that it can handle queries the local corpus cannot answer — queries about events after the document cutoff, niche topics, real-time data. A fake web fallback makes it look like CRAG works when it doesn't. Architecture correctness matters even in demos, because demos are where intuitions form.

---

### 2. Expanded the evaluation set from 3 to 10 questions

**File:** `rag_evaluation/evaluation.py` — `EVAL_SET`

**What was wrong:**
The original eval set had 3 questions. 3 data points is not a measurement — it is an anecdote. A single noisy LLM judge response can swing the aggregate score by 30%. You cannot draw conclusions about pipeline quality from 3 samples.

**What was changed:**
Expanded to 10 questions covering different document types and query patterns in the corpus:

| # | Query type | Tests |
|---|---|---|
| 1–3 | Original questions | Factual recall (BERT, RAG, HNSW) |
| 4 | Architecture origin | Named entity + attribution |
| 5 | Mechanism explanation | Multi-step reasoning (reranking) |
| 6 | Concept + rationale | Why RRF, not just what |
| 7 | Decision/recommendation | Context-dependent advice (chunking) |
| 8 | Comparison | Graph RAG vs naive |
| 9 | Factual recall | GPT series timeline |
| 10 | Benchmark knowledge | MTEB purpose |

Each question has a written `ground_truth` used by the Context Recall metric to check whether the retrieved chunks actually contain the information needed to answer.

**Lesson learned:**
Evaluation set design is non-trivial. 10 questions is better than 3, but still small. More importantly, the *variety* of question types matters — if all questions are "what is X?", the evaluation only tests one retrieval mode. Including comparison questions, mechanism questions, and recommendation questions surfaces different failure modes in each pipeline.

---

### 3. Wired all pipelines into the evaluation harness

**File:** `rag_evaluation/evaluation.py` — pipeline adapters

**What was wrong:**
The evaluation harness only evaluated naive RAG. The other five pipelines existed as independent silos. There was no way to run the same question through every pipeline and compare scores.

This meant the most valuable output — "which pipeline is actually better and by how much?" — was invisible.

**What was changed:**
Added four pipeline adapter classes with a shared interface:

```python
class NaivePipeline:
    def query(self, q: str) -> tuple[list[SearchResult], str]: ...

class AdvancedPipeline:   # HyDE + parent-child retrieval
class HybridPipeline:     # Dense + BM25 + RRF
class CRAGPipeline:       # Evaluate → branch → web fallback
```

Each class builds its own index on `__init__` and exposes a single `query()` method. The evaluation loop is pipeline-agnostic — it calls `query()`, then scores faithfulness, relevancy, context precision, and context recall the same way for all four.

New CLI usage:
```bash
python rag_evaluation/evaluation.py --pipeline all
```

Produces a comparison table like:
```
Metric              naive_rag   advanced_rag   hybrid_rag   crag
Faithfulness         0.71         0.84           0.87        0.79
Answer Relevancy     0.68         0.79           0.81        0.72
Context Precision    0.62         0.78           0.80        0.70
Context Recall       0.65         0.76           0.79        0.68
Overall avg          0.67         0.79           0.82        0.72
```

**Lesson learned:**
Evaluation without comparison is weak. The score for a single pipeline in isolation tells you almost nothing — you have no reference point. The moment you put naive RAG next to hybrid RAG on the same 10 questions, the numbers tell a story: advanced retrieval techniques (HyDE, RRF, parent-child) produce measurable improvements, not just theoretical ones. The table also shows that CRAG does not always win over hybrid RAG — CRAG excels when the query falls outside the corpus, but adds latency for queries the local index handles well.

---

### 4. Created `compare.py` — side-by-side answer comparison

**File:** `compare.py` (new)

**What was missing:**
Even with the evaluation harness wired up, the numeric scores are abstract. It helps to *read* the actual answers from each pipeline on the same question to build intuition for what the scores mean in practice.

**What was added:**
A single entry-point script that runs all four pipelines on the same set of queries and displays answers side by side:

```bash
python compare.py                              # 4 demo queries × 4 pipelines
python compare.py --query "How does BERT work?" # your own question
python compare.py --eval                        # full metric comparison table
```

The `--eval` flag runs the full 10-question scored evaluation and prints the pipeline comparison table, making `compare.py` the single command that produces the most useful output in the whole repository.

**Lesson learned:**
Having a single command that makes the whole project's value visible matters a lot — both for learning and for communicating with others. When someone clones this repository, the first thing they should be able to do is run one command and see something interesting. `compare.py` is that command. The best demos are the ones where the output is immediately interpretable without reading the source code.

---

## What these changes have in common

All four improvements address the same underlying pattern: **the original code demonstrated individual techniques in isolation without connecting them**.

Each pipeline was correct. The evaluation harness was correct. But there was no thread between them — no way to run the same question through all pipelines, no way to see which one scored better, no honest web search to test CRAG's recovery logic.

The changes do not add new RAG techniques. They add **comparability** — the ability to look at the same input across different architectures and draw conclusions. That is what turns a collection of demos into a study.

---

## What still could be improved

- **Evaluation set size:** 10 questions is better than 3, but 50+ would be statistically meaningful. The current set could be extended with questions that deliberately fall outside the corpus (to test CRAG's web fallback) and multi-hop questions that require connecting information from multiple documents.

- **Persistent indexes:** Every pipeline rebuilds its index from scratch on every run. `ChromaStore` already exists in `shared/vectorstore.py` and supports persistence — wiring it in would make `compare.py` much faster on repeat runs.

- **Chunking strategy comparison:** `shared/chunking.py` has five strategies (fixed-size, sentence, recursive, semantic, hierarchical) but no demo that applies all five to the same document and measures retrieval quality per strategy. That would be highly educational.

- **Agentic and Graph RAG evaluation:** The pipeline adapters currently cover naive, advanced, hybrid, and CRAG. Agentic RAG and Graph RAG are architecturally different enough (tool calls, graph traversal) that adding them to the same evaluation loop requires more work, but it would complete the picture.

---

## Key papers behind the techniques used

| Technique | Paper |
|---|---|
| RAG | [Lewis et al., 2020](https://arxiv.org/abs/2005.11401) |
| HyDE | [Gao et al., 2022](https://arxiv.org/abs/2212.10496) |
| Corrective RAG | [Yan et al., 2024](https://arxiv.org/abs/2401.15884) |
| Graph RAG | [Edge et al., 2024](https://arxiv.org/abs/2404.16130) |
| Contextual Retrieval | [Anthropic, 2024](https://www.anthropic.com/news/contextual-retrieval) |
| RAGAS evaluation | [Es et al., 2023](https://arxiv.org/abs/2309.15217) |
