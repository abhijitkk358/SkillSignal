"""Embedding generation (OpenAI, sentence-transformers, or local hashing fallback)."""

from __future__ import annotations

import hashlib
import math
import re
from functools import lru_cache

import numpy as np

from app.config import get_settings


@lru_cache(maxsize=1)
def _get_st_model(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def _local_embed(text: str, dim: int) -> list[float]:
    """Deterministic L2-normalized token + char-trigram hashing embedding."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9\+\#\.]{2,}", text.lower())
    if not tokens:
        vec[0] = 1.0
        return vec.tolist()

    # Unigrams + bigrams + character trigrams for robust lexical/semantic matching offline
    features: list[tuple[str, float]] = []
    for tok in tokens:
        features.append((f"w:{tok}", 2.0))
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                features.append((f"c:{tok[i:i+3]}", 0.5))
    for i in range(len(tokens) - 1):
        features.append((f"b:{tokens[i]}_{tokens[i+1]}", 1.25))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    else:
        vec[0] = 1.0
    return vec.tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts into vectors of dimension `settings.embedding_dim`."""
    if not texts:
        return []

    settings = get_settings()
    cleaned = [t.strip() or "empty" for t in texts]

    if settings.embedding_provider == "openai" and settings.llm_api_key:
        from openai import OpenAI

        client = OpenAI(api_key=settings.llm_api_key)
        all_vectors: list[list[float]] = []
        batch_size = 64
        for i in range(0, len(cleaned), batch_size):
            batch = [item[:8000] for item in cleaned[i : i + batch_size]]
            resp = client.embeddings.create(model=settings.embedding_model, input=batch)
            all_vectors.extend([item.embedding for item in resp.data])
        return all_vectors

    if settings.embedding_provider == "sentence_transformers":
        model = _get_st_model(settings.embedding_model)
        arr = model.encode(cleaned, normalize_embeddings=True)
        return [row.tolist() for row in arr]

    return [_local_embed(t, settings.embedding_dim) for t in cleaned]


def embed_text(text: str) -> list[float]:
    """Embed a single text string."""
    return embed_texts([text])[0]


def cosine_similarity(a: list[float] | None, b: list[float] | None) -> float:
    """Compute cosine similarity in [-1, 1] between two float vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)
