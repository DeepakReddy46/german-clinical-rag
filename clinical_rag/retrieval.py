"""Retrieval orchestration (dense baseline + optional dense+BM25 RRF hybrid)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from clinical_rag.config import AppConfig, load_config
from clinical_rag.embeddings import embed_texts, unload_embedding_model
from clinical_rag.fusion import fuse_retrieved_lists
from clinical_rag.lexical import get_bm25_index
from clinical_rag.models import RetrievedChunk
from clinical_rag.pipeline import apply_offline_env, expected_fingerprint_from_config
from clinical_rag.vector_store import search

DEFAULT_CHUNKS_PATH = Path("artifacts/extraction/chunks.jsonl")


def _default_chunks_path(config: AppConfig) -> Path:
    configured = config.evaluation.get("chunks_path")
    if configured:
        return Path(str(configured))
    return DEFAULT_CHUNKS_PATH


def _renumber(hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
    renumbered: list[RetrievedChunk] = []
    for index, hit in enumerate(hits, start=1):
        renumbered.append(
            RetrievedChunk(
                chunk=hit.chunk,
                rank=index,
                dense_score=hit.dense_score,
                lexical_score=hit.lexical_score,
                fusion_score=hit.fusion_score,
                rerank_score=hit.rerank_score,
            )
        )
    return renumbered


def retrieve_dense(
    query: str,
    config: AppConfig,
    *,
    offline: bool,
    candidate_count: int,
    unload_model: bool,
) -> list[RetrievedChunk]:
    local_files_only = bool(offline)
    expected = expected_fingerprint_from_config(
        config,
        local_files_only=local_files_only,
    )
    query_vector = embed_texts(
        [query],
        kind="query",
        model_name=config.embedding["model_name"],
        device=config.embedding.get("device", "auto"),
        batch_size=1,
        normalize=bool(config.embedding.get("normalize", True)),
        local_files_only=local_files_only,
    )[0]
    hits = search(
        query_vector,
        store_path=config.vector_store["path"],
        collection_name=config.vector_store["collection"],
        limit=candidate_count,
        expected_fingerprint=expected,
        enforce_fingerprint=True,
    )
    if unload_model:
        unload_embedding_model()
    return hits


def retrieve_hybrid(
    query: str,
    config: AppConfig,
    *,
    offline: bool,
    dense_candidates: int,
    lexical_candidates: int,
    final_top_k: int,
    rrf_k: int,
    unload_model: bool,
) -> list[RetrievedChunk]:
    dense_hits = retrieve_dense(
        query,
        config,
        offline=offline,
        candidate_count=dense_candidates,
        unload_model=unload_model,
    )
    bm25 = get_bm25_index(_default_chunks_path(config))
    lexical_hits = bm25.search(query, limit=lexical_candidates)
    return fuse_retrieved_lists(
        dense_hits,
        lexical_hits,
        k=rrf_k,
        limit=final_top_k,
    )


def retrieve(
    query: str,
    config: AppConfig | str = "configs/default.yaml",
    *,
    offline: bool | None = None,
    final_top_k: int | None = None,
    candidate_count: int | None = None,
    unload_model: bool = True,
) -> list[RetrievedChunk]:
    """
    Retrieve a candidate pool, optionally fuse dense+BM25 with RRF, return top-k.

    The same ranked final list is used for Recall@k and generation.
    """
    if not isinstance(config, AppConfig):
        config = load_config(config)

    if offline is None:
        offline = bool(config.project.get("offline", False))
    apply_offline_env(bool(offline))

    retrieval_cfg = config.retrieval
    method = str(retrieval_cfg.get("method", "dense")).strip().lower()
    dense_candidates = int(candidate_count or retrieval_cfg.get("dense_candidates", 20))
    lexical_candidates = int(retrieval_cfg.get("lexical_candidates", 20))
    top_k = int(final_top_k or retrieval_cfg.get("final_top_k", 5))
    rrf_k = int(retrieval_cfg.get("rrf_k", 60))
    if top_k < 1:
        raise ValueError("final_top_k must be >= 1")
    dense_candidates = max(dense_candidates, top_k)
    lexical_candidates = max(lexical_candidates, top_k)

    if method in {"hybrid", "dense_bm25_rrf", "bm25_rrf"}:
        hits = retrieve_hybrid(
            query,
            config,
            offline=bool(offline),
            dense_candidates=dense_candidates,
            lexical_candidates=lexical_candidates,
            final_top_k=top_k,
            rrf_k=rrf_k,
            unload_model=unload_model,
        )
        return _renumber(hits)

    if method != "dense":
        raise ValueError(f"Unsupported retrieval.method={method!r}; expected 'dense' or 'hybrid'")

    hits = retrieve_dense(
        query,
        config,
        offline=bool(offline),
        candidate_count=dense_candidates,
        unload_model=unload_model,
    )
    return _renumber(hits[:top_k])


def retrieval_debug_record(
    *,
    question_id: int | None,
    question: str,
    hits: list[RetrievedChunk],
    method: str = "dense",
) -> dict[str, Any]:
    """Serialize a retrieval result for debug dumps."""
    return {
        "question_id": question_id,
        "question": question,
        "retrieval_method": method,
        "hits": [
            {
                "rank": hit.rank,
                "chunk_id": hit.chunk.chunk_id,
                "dense_score": hit.dense_score,
                "lexical_score": hit.lexical_score,
                "fusion_score": hit.fusion_score,
                "page_start": hit.chunk.page_start,
                "page_end": hit.chunk.page_end,
                "section_title": hit.chunk.section_title,
                "text_preview": hit.chunk.text[:320].replace("\n", " "),
            }
            for hit in hits
        ],
    }
