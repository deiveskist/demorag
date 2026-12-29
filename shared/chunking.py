"""
Chunking strategies — from naive fixed-size to semantic and hierarchical.

Each strategy returns a list of Chunk objects with text and metadata.
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.text)

    def __repr__(self) -> str:
        preview = self.text[:60].replace("\n", " ")
        return f"Chunk({len(self.text)} chars: '{preview}...')"


# ---------------------------------------------------------------------------
# Fixed-size chunking
# ---------------------------------------------------------------------------

def fixed_size_chunks(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
    source: str = "",
) -> list[Chunk]:
    """
    Split text into fixed-size windows with overlap.

    Pros: simple, predictable, fast.
    Cons: splits mid-sentence, loses context at boundaries.

    When to use: quick prototypes, structured data (tables, CSVs).
    """
    chunks = []
    step = max(1, chunk_size - overlap)
    for i, start in enumerate(range(0, len(text), step)):
        end = start + chunk_size
        chunk_text = text[start:end]
        if not chunk_text.strip():
            continue
        chunks.append(Chunk(
            text=chunk_text,
            metadata={"source": source, "chunk_index": i, "strategy": "fixed_size"},
        ))
    return chunks


# ---------------------------------------------------------------------------
# Sentence-aware chunking
# ---------------------------------------------------------------------------

def sentence_chunks(
    text: str,
    max_chars: int = 512,
    source: str = "",
) -> list[Chunk]:
    """
    Split at sentence boundaries, respecting a max character limit.

    Pros: no mid-sentence splits, coherent units.
    Cons: variable chunk size, long sentences can exceed max_chars.

    When to use: narrative text, articles, books.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks = []
    current: list[str] = []
    current_len = 0

    for sent in sentences:
        if current_len + len(sent) > max_chars and current:
            chunks.append(Chunk(
                text=" ".join(current),
                metadata={"source": source, "strategy": "sentence"},
            ))
            current = []
            current_len = 0
        current.append(sent)
        current_len += len(sent) + 1

    if current:
        chunks.append(Chunk(
            text=" ".join(current),
            metadata={"source": source, "strategy": "sentence"},
        ))
    return chunks


# ---------------------------------------------------------------------------
# Recursive / structural chunking
# ---------------------------------------------------------------------------

def recursive_chunks(
    text: str,
    max_chars: int = 512,
    overlap: int = 64,
    separators: list[str] | None = None,
    source: str = "",
) -> list[Chunk]:
    """
    Recursively split on progressively smaller separators.
    Tries: paragraphs → sentences → words → characters.

    This is LangChain's RecursiveCharacterTextSplitter approach.

    Pros: respects natural document structure.
    Cons: slightly more complex than fixed-size.

    When to use: most general-purpose RAG pipelines.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    def _split(text: str, seps: list[str]) -> list[str]:
        if not seps or len(text) <= max_chars:
            return [text]
        sep = seps[0]
        parts = text.split(sep) if sep else list(text)
        result: list[str] = []
        current = ""
        for part in parts:
            candidate = current + (sep if current else "") + part
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    result.append(current)
                if len(part) > max_chars:
                    result.extend(_split(part, seps[1:]))
                    current = ""
                else:
                    current = part
        if current:
            result.append(current)
        return result

    raw_chunks = _split(text, separators)

    # Apply overlap: carry tail of previous chunk into next
    chunks = []
    for i, chunk_text in enumerate(raw_chunks):
        if i > 0 and overlap > 0:
            prev = raw_chunks[i - 1]
            suffix = prev[-overlap:] if len(prev) > overlap else prev
            chunk_text = suffix + " " + chunk_text
        chunks.append(Chunk(
            text=chunk_text.strip(),
            metadata={"source": source, "chunk_index": i, "strategy": "recursive"},
        ))
    return [c for c in chunks if c.text]


# ---------------------------------------------------------------------------
# Semantic chunking
# ---------------------------------------------------------------------------

def semantic_chunks(
    text: str,
    max_chars: int = 512,
    breakpoint_threshold: float = 0.3,
    source: str = "",
) -> list[Chunk]:
    """
    Split where semantic similarity between consecutive sentences drops sharply.

    Algorithm:
      1. Split into sentences
      2. Embed each sentence
      3. Compute cosine similarity between adjacent sentences
      4. Split where similarity < threshold (topic change)

    Pros: topic-aware, coherent chunks.
    Cons: requires embedding model, slower at ingest.

    When to use: documents with clear topic shifts (reports, textbooks).
    """
    try:
        from shared.embeddings import DenseEmbedder, cosine_similarity
    except ImportError:
        from embeddings import DenseEmbedder, cosine_similarity

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    if len(sentences) <= 2:
        return [Chunk(text=text, metadata={"source": source, "strategy": "semantic"})]

    embedder = DenseEmbedder()
    vecs = embedder.embed_documents(sentences)

    # Find breakpoints
    breakpoints = []
    for i in range(len(sentences) - 1):
        sim = cosine_similarity(vecs[i], vecs[i + 1])
        if sim < (1.0 - breakpoint_threshold):
            breakpoints.append(i + 1)

    # Build chunks at breakpoints, respecting max_chars
    segments: list[list[str]] = []
    current_segment: list[str] = []
    for i, sent in enumerate(sentences):
        if i in breakpoints and current_segment:
            segments.append(current_segment)
            current_segment = []
        current_segment.append(sent)
    if current_segment:
        segments.append(current_segment)

    # Further split any segment exceeding max_chars
    chunks = []
    for seg in segments:
        seg_text = " ".join(seg)
        if len(seg_text) <= max_chars:
            chunks.append(Chunk(
                text=seg_text,
                metadata={"source": source, "strategy": "semantic"},
            ))
        else:
            chunks.extend(sentence_chunks(seg_text, max_chars=max_chars, source=source))
    return chunks


# ---------------------------------------------------------------------------
# Parent-child (hierarchical) chunking
# ---------------------------------------------------------------------------

@dataclass
class HierarchicalChunk:
    """A child chunk that knows its parent's full context."""
    child_text: str
    parent_text: str
    child_id: str
    parent_id: str
    metadata: dict = field(default_factory=dict)


def hierarchical_chunks(
    text: str,
    parent_size: int = 1024,
    child_size: int = 256,
    overlap: int = 32,
    source: str = "",
) -> list[HierarchicalChunk]:
    """
    Two-level hierarchy: large parent chunks contain small child chunks.

    Retrieval strategy:
      - Index and search child chunks (more precise matches)
      - Return parent chunk as context to the LLM (more context)

    Why this matters:
      Small chunks = better retrieval precision (less noise)
      Large chunks = better answer quality (more context for the LLM)

    When to use: long documents where both precision and context matter.
    """
    parents = fixed_size_chunks(text, chunk_size=parent_size, overlap=0, source=source)
    result: list[HierarchicalChunk] = []

    for p_idx, parent in enumerate(parents):
        parent_id = f"{source}::parent::{p_idx}"
        children = fixed_size_chunks(
            parent.text, chunk_size=child_size, overlap=overlap, source=source
        )
        for c_idx, child in enumerate(children):
            result.append(HierarchicalChunk(
                child_text=child.text,
                parent_text=parent.text,
                child_id=f"{parent_id}::child::{c_idx}",
                parent_id=parent_id,
                metadata={"source": source, "strategy": "hierarchical"},
            ))
    return result


# ---------------------------------------------------------------------------
# Proposition chunking
# ---------------------------------------------------------------------------

def proposition_chunks(
    text: str,
    source: str = "",
    llm_fn=None,
) -> list[Chunk]:
    """
    Convert text into atomic factual propositions.

    Each proposition is a single, self-contained claim that can be
    independently verified or retrieved.

    Example:
      Input:  "Einstein was born in 1879 and developed relativity."
      Output: ["Einstein was born in 1879.", "Einstein developed the theory of relativity."]

    Why this matters:
      - Retrieval is more precise (each chunk answers exactly one fact)
      - Better faithfulness scores in RAGAS evaluation
      - Avoids retrieving tangential context

    Requires an LLM. Pass llm_fn(text) -> str to use your own.
    Falls back to sentence chunking if no LLM is available.
    """
    if llm_fn is None:
        return sentence_chunks(text, source=source)

    prompt = (
        "Convert the following passage into a list of atomic factual propositions. "
        "Each proposition must be a complete, self-contained sentence. "
        "Output one proposition per line, no bullets or numbers.\n\n"
        f"Passage:\n{text}"
    )
    raw = llm_fn(prompt)
    propositions = [line.strip() for line in raw.strip().splitlines() if line.strip()]
    return [
        Chunk(text=p, metadata={"source": source, "strategy": "proposition"})
        for p in propositions
    ]
