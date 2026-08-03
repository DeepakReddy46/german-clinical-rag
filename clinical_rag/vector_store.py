"""Qdrant local-mode vector store with fingerprinting."""

from __future__ import annotations

import gc
import json
import logging
import shutil
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from clinical_rag.models import Chunk, RetrievedChunk

logger = logging.getLogger(__name__)

DEFAULT_FINGERPRINT_NAME = "index_fingerprint.json"


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"clinical-rag:{chunk_id}"))


def fingerprint_path(store_path: str | Path) -> Path:
    return Path(store_path) / DEFAULT_FINGERPRINT_NAME


def load_fingerprint(store_path: str | Path) -> dict[str, Any] | None:
    path = fingerprint_path(store_path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_fingerprint(store_path: str | Path, fingerprint: dict[str, Any]) -> Path:
    path = fingerprint_path(store_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fingerprint, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def open_client(store_path: str | Path) -> QdrantClient:
    """Open a persistent local-mode Qdrant client."""
    path = Path(store_path)
    path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(path))


def reset_local_store(store_path: str | Path) -> None:
    """
    Fully reset a local-mode Qdrant directory.

    On Windows, sqlite locks often survive ``delete_collection`` / ``rmtree``.
    Renaming the directory out of the way reliably detaches the locked files.
    """
    path = Path(store_path)
    gc.collect()
    time.sleep(0.05)
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)
        return

    trash = path.with_name(f"{path.name}.trash-{uuid.uuid4().hex[:8]}")
    last_error: Exception | None = None
    for attempt in range(8):
        try:
            path.rename(trash)
            last_error = None
            break
        except OSError as exc:
            last_error = exc
            gc.collect()
            time.sleep(0.15 * (attempt + 1))
    if last_error is not None:
        raise RuntimeError(
            f"Failed to reset local Qdrant store at {path}: {last_error}"
        ) from last_error

    path.mkdir(parents=True, exist_ok=True)
    try:
        shutil.rmtree(trash, ignore_errors=True)
    except Exception as exc:  # pragma: no cover - best-effort cleanup
        logger.warning("Left behind Qdrant trash dir %s (%s)", trash, exc)


def ensure_collection(
    client: QdrantClient,
    *,
    collection_name: str,
    vector_size: int,
    recreate: bool = False,
) -> None:
    """Create the dense cosine collection, optionally recreating it."""
    existing = {item.name for item in client.get_collections().collections}
    if collection_name in existing and recreate:
        logger.info("Deleting Qdrant collection %s before recreate", collection_name)
        client.delete_collection(collection_name)
        existing = {item.name for item in client.get_collections().collections}
        if collection_name in existing:
            raise RuntimeError(
                f"Failed to delete Qdrant collection {collection_name} before recreate"
            )

    if collection_name not in existing:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=qmodels.VectorParams(
                size=vector_size,
                distance=qmodels.Distance.COSINE,
            ),
        )
        logger.info(
            "Created Qdrant collection %s (dim=%d, cosine)",
            collection_name,
            vector_size,
        )


def chunk_to_payload(chunk: Chunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "source_title": chunk.source_title,
        "source_url": chunk.source_url,
        "section_title": chunk.section_title,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "text": chunk.text,
        "token_count": chunk.token_count,
    }


def payload_to_chunk(payload: dict[str, Any]) -> Chunk:
    return Chunk(
        chunk_id=str(payload["chunk_id"]),
        document_id=str(payload["document_id"]),
        source_title=str(payload["source_title"]),
        source_url=str(payload.get("source_url") or ""),
        section_title=payload.get("section_title"),
        page_start=int(payload["page_start"]),
        page_end=int(payload["page_end"]),
        text=str(payload["text"]),
        token_count=int(payload.get("token_count") or 0),
    )


def upsert_chunks(
    client: QdrantClient,
    *,
    collection_name: str,
    chunks: Sequence[Chunk],
    vectors: np.ndarray,
    batch_size: int = 64,
) -> int:
    """Upsert chunk vectors and payloads. Returns number of points written."""
    if len(chunks) != len(vectors):
        raise ValueError(
            f"Chunk/vector count mismatch: {len(chunks)} chunks vs {len(vectors)} vectors"
        )
    if len(chunks) == 0:
        return 0
    if vectors.ndim != 2:
        raise ValueError(f"Expected 2D vectors, got shape {vectors.shape}")
    if not np.isfinite(vectors).all():
        raise RuntimeError("Refusing to index non-finite embedding vectors")

    total = 0
    for start in range(0, len(chunks), batch_size):
        batch_chunks = chunks[start : start + batch_size]
        batch_vectors = vectors[start : start + batch_size]
        points = [
            qmodels.PointStruct(
                id=_point_id(chunk.chunk_id),
                vector=vector.astype(np.float32).tolist(),
                payload=chunk_to_payload(chunk),
            )
            for chunk, vector in zip(batch_chunks, batch_vectors, strict=True)
        ]
        client.upsert(collection_name=collection_name, points=points, wait=True)
        total += len(points)
    return total


def build_index(
    chunks: Sequence[Chunk],
    vectors: np.ndarray,
    *,
    store_path: str | Path,
    collection_name: str,
    fingerprint: dict[str, Any],
    recreate: bool = True,
) -> dict[str, Any]:
    """
    Build or refresh the local Qdrant index and persist a fingerprint.

    Returns the saved fingerprint with point_count filled in.
    """
    if len(chunks) == 0:
        raise RuntimeError("Cannot build index: zero chunks")
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise ValueError("Vector matrix must have shape (n_chunks, dim)")

    vector_size = int(vectors.shape[1])
    path = Path(store_path)

    # Local-mode Qdrant on Windows can retain orphaned sqlite points across
    # delete_collection / recreate_collection. Reset the store directory fully.
    if recreate:
        reset_local_store(path)

    client = open_client(path)
    try:
        ensure_collection(
            client,
            collection_name=collection_name,
            vector_size=vector_size,
            recreate=False,
        )
        point_count = upsert_chunks(
            client,
            collection_name=collection_name,
            chunks=chunks,
            vectors=vectors,
        )
        count_result = client.count(collection_name=collection_name, exact=True)
        exact_count = int(count_result.count)
        if exact_count != len(chunks):
            raise RuntimeError(
                f"Qdrant point count mismatch after index build: "
                f"upserted={point_count} exact={exact_count} chunks={len(chunks)}"
            )
        fingerprint_out = dict(fingerprint)
        fingerprint_out.update(
            {
                "collection": collection_name,
                "vector_size": vector_size,
                "chunk_count": len(chunks),
                "point_count": exact_count,
                "store_path": str(path).replace("\\", "/"),
            }
        )
        save_fingerprint(store_path, fingerprint_out)
        logger.info(
            "Indexed %d points into %s (fingerprint saved)",
            point_count,
            collection_name,
        )
        return fingerprint_out
    finally:
        client.close()


def search(
    query_vector: np.ndarray,
    *,
    store_path: str | Path,
    collection_name: str,
    limit: int = 5,
    expected_fingerprint: dict[str, Any] | None = None,
    enforce_fingerprint: bool = True,
) -> list[RetrievedChunk]:
    """Dense cosine search against the local collection.

    By default, requires a fingerprint on disk. When ``expected_fingerprint``
    is provided, identity keys must match before any query runs.
    """
    vector = np.asarray(query_vector, dtype=np.float32).reshape(-1)
    if not np.isfinite(vector).all():
        raise RuntimeError("Query vector contains non-finite values")

    if enforce_fingerprint:
        current = load_fingerprint(store_path)
        if current is None:
            raise RuntimeError(
                f"Missing index fingerprint under {store_path}. "
                "Rebuild with: python -m clinical_rag.cli index"
            )
        if expected_fingerprint is not None:
            assert_fingerprint_matches(store_path, expected_fingerprint)

    client = open_client(store_path)
    try:
        response = client.query_points(
            collection_name=collection_name,
            query=vector.tolist(),
            limit=limit,
            with_payload=True,
        )
        retrieved: list[RetrievedChunk] = []
        for rank, hit in enumerate(response.points, start=1):
            payload = hit.payload or {}
            retrieved.append(
                RetrievedChunk(
                    chunk=payload_to_chunk(payload),
                    rank=rank,
                    dense_score=float(hit.score) if hit.score is not None else None,
                )
            )
        return retrieved
    finally:
        client.close()


def assert_fingerprint_matches(
    store_path: str | Path,
    expected: dict[str, Any],
    *,
    keys: Sequence[str] | None = None,
) -> None:
    """Raise if the on-disk fingerprint does not match expected index identity keys."""
    current = load_fingerprint(store_path)
    if current is None:
        raise RuntimeError(f"Missing index fingerprint under {store_path}")
    compare_keys = list(
        keys
        or [
            "corpus_sha256",
            "extraction_version",
            "normalization_version",
            "chunking_version",
            "chunking",
            "embedding_model",
            "embedding_revision",
            "collection",
            "vector_size",
        ]
    )
    for key in compare_keys:
        if current.get(key) != expected.get(key):
            raise RuntimeError(
                f"Index fingerprint mismatch for '{key}': "
                f"index={current.get(key)!r} expected={expected.get(key)!r}. "
                "Rebuild with: python -m clinical_rag.cli index --config configs/default.yaml"
            )
