# RAG Evaluation

You cannot improve what you cannot measure. This module implements automated RAG evaluation metrics — inspired by RAGAS — that assess every component of the RAG pipeline without requiring human annotations.

## Why Automated Evaluation?

Manual evaluation is expensive, slow, and doesn't scale. With a dataset of 100 Q&A pairs, running a human evaluation takes days and thousands of dollars. Automated LLM-based evaluation takes minutes.

**Caveat:** LLM-based metrics have their own biases (verbosity bias, self-preference). Always validate automated metrics against a human-labeled sample before trusting them in production.

## The Evaluation Triad

```
         ┌──────────────────────────────────────────────┐
         │                 RAG Pipeline                  │
         │                                               │
         │  Query → Retrieve → Context → LLM → Answer   │
         │            │                           │      │
         └────────────┼───────────────────────────┼──────┘
                      │                           │
           ┌──────────▼──────────┐   ┌────────────▼──────────┐
           │  Context Quality    │   │   Answer Quality       │
           │                     │   │                        │
           │ Context Precision:  │   │ Faithfulness:          │
           │   Are retrieved     │   │   Is answer grounded   │
           │   chunks relevant?  │   │   in the context?      │
           │                     │   │                        │
           │ Context Recall:     │   │ Answer Relevancy:      │
           │   Did we find all   │   │   Does answer address  │
           │   needed context?   │   │   the question?        │
           └─────────────────────┘   └────────────────────────┘
```

## Metrics in Detail

### Faithfulness

**Question:** Does every claim in the answer appear in the retrieved context?

```
Answer: "BERT was developed at Google Brain in 2017 and uses MLM."
         ↑ TRUE (in context)         ↑ FALSE (wrong year)  ↑ TRUE

Faithfulness = TRUE claims / total claims = 2/3 = 0.67
```

**Algorithm:**
1. Decompose the answer into atomic claims
2. For each claim, ask the LLM: "Is this claim supported by the context? Answer YES or NO."
3. `faithfulness = supported_claims / total_claims`

A score of 1.0 means every claim is grounded. < 0.7 suggests hallucination.

### Answer Relevancy

**Question:** Does the answer actually address the question?

An answer can be faithful (grounded in context) but still irrelevant (doesn't address the question).

**Algorithm:**
1. Take the generated answer
2. Ask the LLM to generate N questions that the answer would answer
3. Embed the generated questions and the original question
4. `relevancy = mean(cosine_similarity(original_question, generated_question_i))`

A high score means the answer is tightly focused on the question. Low scores indicate tangential or evasive answers.

### Context Precision

**Question:** Of the chunks we retrieved, how many were actually useful?

```
Retrieved 5 chunks: [✅ relevant, ✅ relevant, ❌ irrelevant, ✅ relevant, ❌ irrelevant]
                     Rank 1        Rank 2        Rank 3          Rank 4        Rank 5

Context Precision@K uses rank-aware scoring (relevant chunks at higher ranks matter more).
```

**Algorithm:**
1. For each retrieved chunk, ask the LLM: "Is this chunk relevant to answering the query?"
2. Compute precision at each rank position
3. `context_precision = mean_average_precision` (MAP)

### Context Recall

**Question:** Did we retrieve all the information needed to answer the question?

This requires a ground-truth answer or a reference document.

**Algorithm:**
1. Break the reference answer into sentences
2. For each sentence, ask: "Is this sentence supported by the retrieved context?"
3. `context_recall = supported_sentences / total_sentences`

## Running

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
python rag_evaluation/evaluation.py
```

The evaluation script:
1. Loads the sample corpus
2. Runs naive RAG and advanced RAG on a set of queries
3. Computes all 4 metrics for each
4. Prints a comparison table

## Interpreting Results

| Score Range | Interpretation |
|-------------|----------------|
| > 0.85 | Excellent |
| 0.70 - 0.85 | Good — production-ready |
| 0.55 - 0.70 | Fair — needs improvement |
| < 0.55 | Poor — systemic issues |

## Common Failure Patterns

| Low Metric | Likely Cause | Fix |
|------------|--------------|-----|
| Low Faithfulness | LLM hallucinating beyond context | Stronger system prompt; reduce temperature |
| Low Answer Relevancy | Context is relevant but answer is unfocused | Better prompt; check context injection |
| Low Context Precision | Poor chunking or embedding | Semantic chunking; better embedding model |
| Low Context Recall | Missing documents; too few k | Increase k; check corpus coverage |

## Beyond RAGAS

Other evaluation frameworks:
- **TruLens**: similar triad + UI for visualization
- **ARES**: fine-tunes a small judge model for domain-specific evaluation
- **LlamaIndex Evaluators**: faithfulness + relevancy built into the framework
- **DeepEval**: comprehensive suite including hallucination, toxicity, bias

For production systems, combine automated evaluation with:
- **Human evaluation** on a sample (100-200 Q&A pairs)
- **A/B testing** on real user queries (implicit feedback)
- **Failure analysis**: manually inspect low-scoring examples
