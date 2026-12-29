"""
Vector store helpers — in-memory FAISS and persistent Chroma wrappers.

Both expose the same interface:
    store.add(texts, embeddings, metadatas)
    store.search(query_embedding, top_k) -> list[SearchResult]
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np


@dataclass
class SearchResult:
    text: str
    score: float
    metadata: dict
    index: int


# ---------------------------------------------------------------------------
# In-memory FAISS vector store
# ---------------------------------------------------------------------------

class FAISSStore:
    """
    Thin wrapper over FAISS flat index (exact search, L2).

    Why FAISS?
      - In-process, no server
      - Exact nearest-neighbor (IndexFlatL2 / IndexFlatIP)
      - Or approximate (IndexIVFFlat) for scale

    Use for demos, research, single-process apps.
    For production multi-process use Chroma, Qdrant, etc.
    """

    def __init__(self, dimension: int, metric: str = "cosine"):
        try:
            import faiss
        except ImportError:
            raise ImportError("pip install faiss-cpu")

        self.dimension = dimension
        self.metric = metric
        if metric == "cosine":
            self._index = faiss.IndexFlatIP(dimension)  # inner product on L2-normalized vecs = cosine
        else:
            self._index = faiss.IndexFlatL2(dimension)

        self._texts: list[str] = []
        self._metadatas: list[dict] = []

    def add(self, texts: list[str], embeddings: list[list[float]], metadatas: list[dict] | None = None) -> None:
        if not texts:
            return
        vecs = np.array(embeddings, dtype=np.float32)
        if self.metric == "cosine":
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1e-10, norms)
            vecs = vecs / norms
        self._index.add(vecs)
        self._texts.extend(texts)
        self._metadatas.extend(metadatas or [{} for _ in texts])

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[SearchResult]:
        if not self._texts:
            return []
        q = np.array([query_embedding], dtype=np.float32)
        if self.metric == "cosine":
            q = q / (np.linalg.norm(q) + 1e-10)
        scores, indices = self._index.search(q, min(top_k, len(self._texts)))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append(SearchResult(
                    text=self._texts[idx],
                    score=float(score),
                    metadata=self._metadatas[idx],
                    index=int(idx),
                ))
        return results

    def __len__(self) -> int:
        return len(self._texts)


# ---------------------------------------------------------------------------
# Chroma vector store (persistent, good for demos)
# ---------------------------------------------------------------------------

class ChromaStore:
    """
    Persistent Chroma vector store.

    Why Chroma?
      - Persistent on disk (survives restarts)
      - Simple Python API
      - Supports metadata filtering
      - Good for demos and dev; not for multi-node production

    Usage:
        store = ChromaStore(collection_name="my_docs")
        store.add(texts, embeddings, metadatas)
        results = store.search(query_vec, top_k=5)
    """

    def __init__(
        self,
        collection_name: str = "rag_docs",
        persist_directory: str = ".chroma_db",
    ):
        try:
            import chromadb
        except ImportError:
            raise ImportError("pip install chromadb")

        self._client = chromadb.PersistentClient(path=persist_directory)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(
        self,
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict] | None = None,
        ids: list[str] | None = None,
    ) -> None:
        if not texts:
            return
        _ids = ids or [f"doc_{i}_{hash(t) % 1_000_000}" for i, t in enumerate(texts)]
        _metas = metadatas or [{} for _ in texts]
        self._collection.add(
            ids=_ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=_metas,
        )

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        where: dict | None = None,
    ) -> list[SearchResult]:
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
            "include": ["documents", "distances", "metadatas"],
        }
        if where:
            kwargs["where"] = where

        raw = self._collection.query(**kwargs)

        results = []
        for text, dist, meta in zip(
            raw["documents"][0],
            raw["distances"][0],
            raw["metadatas"][0],
        ):
            results.append(SearchResult(
                text=text,
                score=1.0 - dist,  # Chroma returns distance; convert to similarity
                metadata=meta or {},
                index=-1,
            ))
        return results

    def delete_collection(self) -> None:
        self._client.delete_collection(self._collection.name)

    def __len__(self) -> int:
        return self._collection.count()


# ---------------------------------------------------------------------------
# Simple in-memory store (no dependencies, for unit tests / quick demos)
# ---------------------------------------------------------------------------

class InMemoryStore:
    """
    Pure-Python vector store. No dependencies.

    Uses brute-force cosine similarity. O(n) per query.
    Fine for corpora up to ~10k documents.
    """

    def __init__(self):
        self._texts: list[str] = []
        self._embeddings: list[np.ndarray] = []
        self._metadatas: list[dict] = []

    def add(
        self,
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict] | None = None,
    ) -> None:
        self._texts.extend(texts)
        self._embeddings.extend(np.array(e) for e in embeddings)
        self._metadatas.extend(metadatas or [{} for _ in texts])

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[SearchResult]:
        if not self._embeddings:
            return []
        q = np.array(query_embedding)
        q_norm = np.linalg.norm(q)
        scores = []
        for i, vec in enumerate(self._embeddings):
            norm = np.linalg.norm(vec) * q_norm
            score = float(np.dot(q, vec) / norm) if norm > 0 else 0.0
            scores.append((score, i))
        scores.sort(key=lambda x: -x[0])
        return [
            SearchResult(
                text=self._texts[idx],
                score=score,
                metadata=self._metadatas[idx],
                index=idx,
            )
            for score, idx in scores[:top_k]
        ]

    def __len__(self) -> int:
        return len(self._texts)
