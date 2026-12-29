"""
Shared sample corpus used by all demos.

A small but realistic set of AI/ML documents that allow meaningful
RAG demonstrations — entities, relationships, facts, and multi-hop queries.
"""

DOCUMENTS = [
    {
        "id": "attention",
        "title": "Attention Is All You Need",
        "text": (
            "The Transformer architecture was introduced in the 2017 paper 'Attention Is All You Need' "
            "by Vaswani et al. from Google Brain. It replaced recurrent neural networks with a "
            "self-attention mechanism, enabling parallelization during training. The encoder-decoder "
            "architecture uses multi-head attention to process sequences. Each attention head learns "
            "different aspects of the input relationships. The model achieved state-of-the-art results "
            "on machine translation tasks and became the foundation for modern LLMs."
        ),
    },
    {
        "id": "bert",
        "title": "BERT",
        "text": (
            "BERT (Bidirectional Encoder Representations from Transformers) was developed by researchers "
            "at Google AI Language and published in 2018. BERT is pre-trained on two tasks: Masked Language "
            "Modeling (MLM) and Next Sentence Prediction (NSP). Unlike GPT, BERT reads text bidirectionally, "
            "making it better at understanding context. BERT achieved state-of-the-art results on 11 NLP "
            "benchmarks when it was released. It is widely used for embedding generation, classification, "
            "named entity recognition, and question answering."
        ),
    },
    {
        "id": "gpt",
        "title": "GPT Models",
        "text": (
            "The GPT (Generative Pretrained Transformer) series was developed by OpenAI. GPT-1 was published "
            "in 2018, GPT-2 in 2019, GPT-3 in 2020 with 175 billion parameters, and GPT-4 in 2023. GPT models "
            "use decoder-only Transformers and are pre-trained with causal language modeling (predict the next "
            "token). GPT-3 demonstrated few-shot learning capabilities, performing tasks from just examples in "
            "the prompt. InstructGPT added RLHF (Reinforcement Learning from Human Feedback) to align GPT-3 "
            "with human preferences, leading to ChatGPT."
        ),
    },
    {
        "id": "rag_original",
        "title": "Retrieval-Augmented Generation",
        "text": (
            "Retrieval-Augmented Generation (RAG) was proposed by Lewis et al. from Facebook AI Research in "
            "2020. RAG combines a dense retrieval component (DPR) with a seq2seq generator (BART). The model "
            "retrieves relevant documents from Wikipedia and conditions generation on both the query and "
            "retrieved documents. RAG addresses the limitation of static parametric knowledge in LLMs by "
            "grounding generation in retrieved evidence. This reduces hallucinations and enables the model to "
            "cite specific documents. RAG has two variants: RAG-Sequence (one document per generation) and "
            "RAG-Token (different documents per token)."
        ),
    },
    {
        "id": "vector_search",
        "title": "Vector Similarity Search",
        "text": (
            "Vector similarity search finds documents whose embeddings are closest to a query embedding. "
            "Common metrics include cosine similarity, dot product, and Euclidean distance. Approximate "
            "Nearest Neighbor (ANN) algorithms like HNSW (Hierarchical Navigable Small World) and IVFFlat "
            "trade exact results for speed. HNSW builds a graph of vectors at multiple scales; queries "
            "navigate the graph greedily. FAISS (Facebook AI Similarity Search) is a widely used library "
            "implementing IVFFlat, HNSW, and product quantization. Modern vector databases like Pinecone, "
            "Qdrant, Weaviate, and Chroma build on these algorithms."
        ),
    },
    {
        "id": "embeddings",
        "title": "Sentence Embeddings",
        "text": (
            "Sentence embeddings map text to fixed-dimensional dense vectors in a semantic space. "
            "SBERT (Sentence-BERT) by Reimers and Gurevych fine-tuned BERT with siamese networks on NLI "
            "data to produce semantic embeddings. Modern models include BGE (BAAI General Embedding), "
            "E5 from Microsoft, and OpenAI's text-embedding-3 series. Matryoshka Representation Learning "
            "(MRL) trains a single model to work at multiple dimensionalities — the same model can produce "
            "384, 768, or 1536-dimensional embeddings. The MTEB benchmark (Massive Text Embedding Benchmark) "
            "is the standard evaluation for embedding models across retrieval, clustering, and classification."
        ),
    },
    {
        "id": "llama",
        "title": "LLaMA",
        "text": (
            "LLaMA (Large Language Model Meta AI) is an open-weight language model family released by Meta. "
            "LLaMA-1 (2023) ranged from 7B to 65B parameters and was trained on 1.4 trillion tokens from "
            "public datasets. LLaMA-2 (2023) added supervised fine-tuning and RLHF, and was released for "
            "commercial use. LLaMA-3 (2024) improved on instruction following and multilingual capabilities. "
            "The open-weight nature of LLaMA enabled a large ecosystem of fine-tuned models including Alpaca, "
            "Vicuna, and Mistral. LLaMA models are commonly used for local RAG deployments."
        ),
    },
    {
        "id": "graph_rag_paper",
        "title": "Graph RAG",
        "text": (
            "Graph RAG, introduced by Edge et al. from Microsoft in 2024, builds a knowledge graph from "
            "source documents before answering queries. The pipeline extracts entities and relationships, "
            "detects communities using the Leiden algorithm, and generates summaries for each community. "
            "At query time, Global Search traverses community summaries to answer broad questions about "
            "the entire corpus. Local Search focuses on specific entities and their relationships. Graph "
            "RAG outperforms naive RAG on global summarization queries ('What are the main themes?') but "
            "is more expensive to build due to the entity extraction and community detection steps."
        ),
    },
    {
        "id": "chunking_strategies",
        "title": "Chunking Strategies",
        "text": (
            "Chunking is the process of splitting documents into smaller units for indexing and retrieval. "
            "Fixed-size chunking splits at a fixed character count with optional overlap. Sentence chunking "
            "splits at sentence boundaries. Recursive chunking tries multiple separators in order: paragraph, "
            "sentence, word. Semantic chunking embeds consecutive sentences and splits where similarity drops, "
            "detecting topic changes. Parent-child chunking indexes small chunks but returns larger parent "
            "chunks to the LLM. Proposition chunking converts text into atomic facts. The optimal strategy "
            "depends on document structure: use semantic chunking for narrative text, fixed-size for structured "
            "data, and parent-child when both precision and context matter."
        ),
    },
    {
        "id": "reranking",
        "title": "Reranking in RAG",
        "text": (
            "Reranking is a two-stage retrieval technique. First, a fast bi-encoder retrieves a large candidate "
            "set (top 50-100 documents). Second, a slower cross-encoder scores each (query, document) pair "
            "jointly and reranks them. Cross-encoders are more accurate because they see the full query-document "
            "interaction, but cannot be pre-computed like bi-encoder embeddings. ColBERT is a late-interaction "
            "model that stores per-token embeddings and uses MaxSim scoring, balancing accuracy and efficiency. "
            "Popular reranking models include cross-encoder/ms-marco-MiniLM and BGE-Reranker. Cohere's Rerank "
            "API provides reranking as a service. Reranking typically improves NDCG by 10-20%."
        ),
    },
]

SAMPLE_QUERIES = [
    "What is the Transformer architecture and who developed it?",
    "How does RAG reduce hallucinations in language models?",
    "What is the difference between BERT and GPT models?",
    "How does HNSW work for vector similarity search?",
    "What chunking strategy should I use for narrative text?",
    "How does Graph RAG differ from naive RAG?",
    "What is Matryoshka Representation Learning?",
    "How does reranking improve retrieval quality?",
]

MULTI_HOP_QUERIES = [
    "Which Google researchers worked on models that influenced modern RAG systems?",
    "What connection exists between BERT and sentence embeddings used in RAG?",
    "How did Meta's LLaMA enable local RAG deployments, and what benchmark evaluates the embeddings used?",
]

def get_texts() -> list[str]:
    return [doc["text"] for doc in DOCUMENTS]

def get_titles() -> list[str]:
    return [doc["title"] for doc in DOCUMENTS]

def get_metadatas() -> list[dict]:
    return [{"id": doc["id"], "title": doc["title"]} for doc in DOCUMENTS]
