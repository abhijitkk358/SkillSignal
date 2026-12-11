"""Embedding generation (OpenAI, sentence-transformers, or local hashing fallback)."""

from __future__ import annotations

import hashlib
import math
import re
import time
from functools import lru_cache

from typing import Any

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


def _extract_retry_seconds(exc: Exception, default_wait: float) -> float:
    match = re.search(r"retry in\s+(\d+(?:\.\d+)?)s", str(exc), re.I)
    if match:
        return min(max(default_wait, math.ceil(float(match.group(1))) + 1.0), 35.0)
    return default_wait


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts into vectors of dimension `settings.embedding_dim`."""
    if not texts:
        return []

    settings = get_settings()
    cleaned = [t.strip() or "empty" for t in texts]

    if settings.embedding_provider in ("openai", "openai_compatible"):
        api_key = settings.embedding_api_key or settings.llm_api_key
        if not api_key:
            raise RuntimeError(
                f"EMBEDDING_PROVIDER='{settings.embedding_provider}' requires EMBEDDING_API_KEY or LLM_API_KEY."
            )
        from openai import OpenAI

        client_kwargs: dict[str, Any] = {"api_key": api_key}
        base_url = settings.embedding_base_url or (
            settings.llm_base_url if settings.embedding_provider == "openai_compatible" else ""
        )
        if base_url:
            client_kwargs["base_url"] = base_url
        client = OpenAI(**client_kwargs)
        all_vectors: list[list[float]] = []
        batch_size = 40
        pass_dimensions = settings.embedding_model.startswith("gemini-embedding")
        for i in range(0, len(cleaned), batch_size):
            batch = [item[:8000] for item in cleaned[i : i + batch_size]]
            create_kwargs: dict[str, Any] = {"model": settings.embedding_model, "input": batch}
            if pass_dimensions:
                create_kwargs["dimensions"] = settings.embedding_dim
            resp = None
            for attempt in range(4):
                try:
                    resp = client.embeddings.create(**create_kwargs)
                    break
                except Exception as exc:
                    status = getattr(exc, "status_code", None)
                    if status == 429 and attempt < 3:
                        wait_s = _extract_retry_seconds(exc, 2.0 * (attempt + 1))
                        time.sleep(wait_s)
                        continue
                    raise
            assert resp is not None
            for item in resp.data:
                vec = list(item.embedding)
                if len(vec) != settings.embedding_dim:
                    raise ValueError(
                        f"Embedding dimension mismatch: configured EMBEDDING_DIM={settings.embedding_dim}, "
                        f"but provider '{settings.embedding_provider}' model '{settings.embedding_model}' "
                        f"returned {len(vec)} dimensions."
                    )
                if pass_dimensions:
                    arr = np.asarray(vec, dtype=np.float32)
                    norm = float(np.linalg.norm(arr))
                    if norm > 0:
                        vec = (arr / norm).tolist()
                all_vectors.append(vec)
        return all_vectors

    if settings.embedding_provider == "sentence_transformers":
        model = _get_st_model(settings.embedding_model)
        arr = model.encode(cleaned, normalize_embeddings=True)
        vectors = [row.tolist() for row in arr]
        if vectors and len(vectors[0]) != settings.embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch: configured EMBEDDING_DIM={settings.embedding_dim}, "
                f"but sentence-transformers model '{settings.embedding_model}' returned {len(vectors[0])} dimensions."
            )
        return vectors

    return [_local_embed(t, settings.embedding_dim) for t in cleaned]


def validate_embedding_dimension() -> int:
    """Verify configured EMBEDDING_DIM matches actual vector length returned by active embedding provider."""
    settings = get_settings()
    if settings.embedding_provider == "local":
        return settings.embedding_dim
    probe = embed_text("dimension validation probe")
    if len(probe) != settings.embedding_dim:
        raise ValueError(
            f"Embedding dimension mismatch: configured EMBEDDING_DIM={settings.embedding_dim}, "
            f"but provider '{settings.embedding_provider}' model '{settings.embedding_model}' "
            f"returned {len(probe)} dimensions."
        )
    return len(probe)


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
