"""Local embedding helpers (Sentence Transformers / E5)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

PrefixKind = Literal["query", "passage"]

_MODEL: SentenceTransformer | None = None
_MODEL_NAME: str | None = None
_DEVICE: str | None = None
_LOCAL_FILES_ONLY: bool | None = None


def resolve_device(device: str = "auto") -> str:
    """Resolve config device string to a concrete torch device name."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def apply_e5_prefix(text: str, kind: PrefixKind) -> str:
    """Apply the E5 input prefix."""
    cleaned = text.strip()
    prefix = "query: " if kind == "query" else "passage: "
    if cleaned.lower().startswith(("query:", "passage:")):
        return cleaned
    return f"{prefix}{cleaned}"


def get_embedding_model(
    model_name: str = "intfloat/multilingual-e5-base",
    device: str = "auto",
    *,
    local_files_only: bool = False,
) -> SentenceTransformer:
    """Load and cache the embedding model."""
    global _MODEL, _MODEL_NAME, _DEVICE, _LOCAL_FILES_ONLY
    import os

    offline_env = (
        os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    )
    local_files_only = bool(local_files_only or offline_env)
    resolved = resolve_device(device)
    if (
        _MODEL is not None
        and _MODEL_NAME == model_name
        and _DEVICE == resolved
        and (_LOCAL_FILES_ONLY or not local_files_only)
    ):
        return _MODEL

    unload_embedding_model()
    _MODEL = SentenceTransformer(
        model_name,
        device=resolved,
        local_files_only=local_files_only,
    )
    _MODEL_NAME = model_name
    _DEVICE = resolved
    _LOCAL_FILES_ONLY = local_files_only
    return _MODEL


def unload_embedding_model() -> None:
    """Free embedding model GPU/CPU memory."""
    global _MODEL, _MODEL_NAME, _DEVICE, _LOCAL_FILES_ONLY
    _MODEL = None
    _MODEL_NAME = None
    _DEVICE = None
    _LOCAL_FILES_ONLY = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def embed_texts(
    texts: Sequence[str],
    *,
    kind: PrefixKind,
    model_name: str = "intfloat/multilingual-e5-base",
    device: str = "auto",
    batch_size: int = 32,
    normalize: bool = True,
    local_files_only: bool = False,
) -> np.ndarray:
    """Encode texts with E5 prefixes. Returns shape (n, dim) float32 array."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)

    model = get_embedding_model(
        model_name=model_name,
        device=device,
        local_files_only=local_files_only,
    )
    prefixed = [apply_e5_prefix(text, kind) for text in texts]
    vectors = model.encode(
        prefixed,
        batch_size=batch_size,
        normalize_embeddings=normalize,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    array = np.asarray(vectors, dtype=np.float32)
    if not np.isfinite(array).all():
        raise RuntimeError("Embedding output contains non-finite values")
    return array


def smoke_embed(
    model_name: str = "intfloat/multilingual-e5-base",
    device: str = "auto",
    *,
    local_files_only: bool = False,
) -> dict[str, object]:
    """Minimal embedding smoke check."""
    query = "query: Welche Untersuchung wird beim Zervixkarzinom-Screening empfohlen?"
    vector = embed_texts(
        [query],
        kind="query",
        model_name=model_name,
        device=device,
        batch_size=1,
        normalize=True,
        local_files_only=local_files_only,
    )[0]
    return {
        "model_name": model_name,
        "device": resolve_device(device),
        "dim": int(vector.shape[0]),
        "finite": bool(np.isfinite(vector).all()),
        "l2_norm": float(np.linalg.norm(vector)),
        "local_files_only": local_files_only,
    }
