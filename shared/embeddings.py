"""
Embedding model wrappers — dense (nomic-embed-text via Ollama), sparse (BM25), hybrid.

All demos use these instead of sentence-transformers.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

try:
    from rank_bm25 import BM25Okapi
    _BM25_AVAILABLE = True
except ImportError:
    _BM25_AVAILABLE = False


# ---------------------------------------------------------------------------
# Dense embedder — nomic-embed-text via Ollama (768 dims)
# ---------------------------------------------------------------------------

class DenseEmbedder:
    """
    Uses Ollama's nomic-embed-text:latest model (768-dimensional, 8K context).

    nomic-embed-text is an open-source embedding model that matches or exceeds
    OpenAI's text-embedding-ada-002 on MTEB benchmarks, with 8K token context.
    """

    def __init__(self, model_name: str = "nomic-embed-text:latest"):
        try:
            from shared.ollama_client import embed, embed_one
        except ImportError:
            from ollama_client import embed, embed_one
        self._embed = embed
        self._embed_one = embed_one
        self.model_name = model_name
        self.dimension = 768

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # Batch in groups of 32 to avoid overloading Ollama
        results: list[list[float]] = []
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            results.extend(self._embed(batch))
        return results

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


# ---------------------------------------------------------------------------
# Sparse embedder — BM25
# ---------------------------------------------------------------------------

class BM25Embedder:
    """
    BM25 sparse retriever (Okapi BM25) — no neural component, pure TF-IDF variant.

    Why BM25?
      - Exact keyword matching, no semantic drift
      - Handles rare/domain-specific terms better than dense
      - Extremely fast, no GPU needed
      - Combining BM25 + dense consistently outperforms either alone on BEIR
    """

    def __init__(self):
        if not _BM25_AVAILABLE:
            raise ImportError("pip install rank-bm25")
        self._bm25: BM25Okapi | None = None
        self._corpus: list[str] = []

    def fit(self, documents: list[str]) -> "BM25Embedder":
        self._corpus = documents
        tokenized = [doc.lower().split() for doc in documents]
        self._bm25 = BM25Okapi(tokenized)
        return self

    def query(self, text: str, top_k: int = 10) -> list[tuple[float, int]]:
        if self._bm25 is None:
            raise RuntimeError("Call .fit(documents) first")
        tokens = text.lower().split()
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: -x[1])
        return [(score, idx) for idx, score in ranked[:top_k]]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.fit(texts)
        return [[0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.0]


# ---------------------------------------------------------------------------
# Hybrid embedder — dense + BM25 via RRF
# ---------------------------------------------------------------------------

@dataclass
class HybridEmbedder:
    """
    Combines nomic-embed-text dense search with BM25 sparse search
    using Reciprocal Rank Fusion (RRF).

    RRF score(d) = Σ 1 / (k + rank(d)), k=60
    """

    rrf_k: int = 60
    _dense: DenseEmbedder = field(init=False)
    _sparse: BM25Embedder = field(init=False)
    _doc_vecs: np.ndarray | None = field(init=False, default=None)
    _corpus: list[str] = field(init=False, default_factory=list)

    def __post_init__(self):
        self._dense = DenseEmbedder()
        self._sparse = BM25Embedder()

    def fit(self, documents: list[str]) -> "HybridEmbedder":
        self._corpus = documents
        self._doc_vecs = np.array(self._dense.embed_documents(documents))
        self._sparse.fit(documents)
        return self

    def retrieve(self, query: str, top_k: int = 10) -> list[tuple[float, int]]:
        if self._doc_vecs is None:
            raise RuntimeError("Call .fit(documents) first")

        q_vec = np.array(self._dense.embed_query(query))
        cosine_scores = self._doc_vecs @ q_vec
        dense_ranked = sorted(range(len(cosine_scores)), key=lambda i: -cosine_scores[i])

        sparse_results = self._sparse.query(query, top_k=len(self._corpus))
        sparse_ranked = [idx for _, idx in sparse_results]

        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(dense_ranked):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        for rank, idx in enumerate(sparse_ranked):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rank + 1)

        ranked = sorted(rrf_scores.items(), key=lambda x: -x[1])
        return [(score, idx) for idx, score in ranked[:top_k]]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._dense.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._dense.embed_query(text)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def cosine_similarity(a: list[float], b: list[float]) -> float:
    va, vb = np.array(a), np.array(b)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    return float(np.dot(va, vb) / denom) if denom > 0 else 0.0


def cosine_similarity_matrix(query_vec: list[float], doc_vecs: list[list[float]]) -> list[float]:
    q = np.array(query_vec)
    D = np.array(doc_vecs)
    norms = np.linalg.norm(D, axis=1) * np.linalg.norm(q)
    norms = np.where(norms == 0, 1e-10, norms)
    return (D @ q / norms).tolist()
