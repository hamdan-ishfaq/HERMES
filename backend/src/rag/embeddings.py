"""
Dense embedding providers — Ollama nomic-embed-text (default) or local BGE-m3.
"""

from __future__ import annotations

import os

from qdrant_client.models import SparseVector

_embed_model = None
_sparse_model = None

OLLAMA_MODEL = "nomic-embed-text"
BGE_MODEL = "BAAI/bge-m3"

DIMENSIONS = {
    "ollama": 768,
    "nomic": 768,
    "bge-m3": 1024,
    "bge_m3": 1024,
}


def embed_model_name() -> str:
    return os.getenv("EMBED_MODEL", "ollama").strip().lower()


def vector_dimension() -> int:
    name = embed_model_name()
    if name in DIMENSIONS:
        return DIMENSIONS[name]
    return int(os.getenv("VECTOR_DIM", "768"))


def _use_bge() -> bool:
    return embed_model_name() in ("bge-m3", "bge_m3", "bge")


def _get_bge_model():
    global _embed_model
    if _embed_model is None:
        from sentence_transformers import SentenceTransformer

        device = os.getenv("EMBED_DEVICE", "cuda" if os.getenv("CUDA_VISIBLE_DEVICES") else "cpu")
        try:
            _embed_model = SentenceTransformer(BGE_MODEL, device=device)
        except Exception:
            _embed_model = SentenceTransformer(BGE_MODEL, device="cpu")
        print(f"BGE-m3 loaded on {_embed_model.device}")
    return _embed_model


def dense_embed(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    if _use_bge():
        model = _get_bge_model()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=int(os.getenv("EMBED_BATCH_SIZE", "32")),
        )
        return [v.tolist() for v in vectors]

    import httpx

    base = os.getenv("OLLAMA_API_BASE", "http://localhost:11434")
    model = os.getenv("OLLAMA_EMBED_MODEL", OLLAMA_MODEL)
    vectors = []
    for text in texts:
        resp = httpx.post(
            f"{base}/api/embed",
            json={"model": model, "input": text},
            timeout=float(os.getenv("OLLAMA_EMBED_TIMEOUT", "120")),
        )
        resp.raise_for_status()
        vectors.append(resp.json()["embeddings"][0])
    return vectors


def _get_sparse_model():
    global _sparse_model
    if _sparse_model is None:
        from fastembed import SparseTextEmbedding

        _sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
    return _sparse_model


def _to_sparse_vector(embedding) -> SparseVector:
    return SparseVector(
        indices=embedding.indices.tolist(),
        values=embedding.values.tolist(),
    )


def sparse_embed(texts: list[str]) -> list[SparseVector]:
    """BM25 term-frequency weights, for stored documents."""
    if not texts:
        return []
    return [_to_sparse_vector(e) for e in _get_sparse_model().embed(texts)]


def sparse_query_embed(text: str) -> SparseVector:
    """
    BM25 query vector: every distinct term with weight 1.

    How rare a term is (IDF) is applied by Qdrant, which the collection asks
    for with ``Modifier.IDF``.
    """
    return _to_sparse_vector(next(iter(_get_sparse_model().query_embed(text))))
