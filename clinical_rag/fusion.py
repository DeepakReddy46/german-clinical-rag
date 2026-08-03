"""Reciprocal Rank Fusion helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from clinical_rag.models import Chunk, RetrievedChunk


def reciprocal_rank_fusion(
    ranked_id_lists: Sequence[Sequence[str]],
    *,
    k: int = 60,
) -> list[tuple[str, float]]:
    """
    Fuse multiple ranked ID lists with Reciprocal Rank Fusion.

    score(d) = sum_i 1 / (k + rank_i(d))
    Ties break lexicographically on chunk_id for stability.
    """
    if k < 1:
        raise ValueError("rrf k must be >= 1")
    scores: dict[str, float] = {}
    for ranked in ranked_id_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            if not doc_id:
                continue
            scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (k + rank))
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def fuse_retrieved_lists(
    *hit_lists: Sequence[RetrievedChunk],
    k: int = 60,
    limit: int = 5,
) -> list[RetrievedChunk]:
    """
    Fuse RetrievedChunk lists by chunk_id, preserving per-channel scores.

    Dense scores, lexical scores, and fused RRF scores are merged onto one
    RetrievedChunk per unique chunk_id.
    """
    if limit < 1:
        raise ValueError("limit must be >= 1")

    by_id: dict[str, Chunk] = {}
    dense_scores: dict[str, float] = {}
    lexical_scores: dict[str, float] = {}
    ranked_ids: list[list[str]] = []

    for hits in hit_lists:
        ordered: list[str] = []
        for hit in hits:
            chunk_id = hit.chunk.chunk_id
            by_id.setdefault(chunk_id, hit.chunk)
            ordered.append(chunk_id)
            if hit.dense_score is not None and hit.dense_score == hit.dense_score:
                previous = dense_scores.get(chunk_id)
                if previous is None or hit.dense_score > previous:
                    dense_scores[chunk_id] = float(hit.dense_score)
            if hit.lexical_score is not None and hit.lexical_score == hit.lexical_score:
                previous = lexical_scores.get(chunk_id)
                if previous is None or hit.lexical_score > previous:
                    lexical_scores[chunk_id] = float(hit.lexical_score)
        ranked_ids.append(ordered)

    fused = reciprocal_rank_fusion(ranked_ids, k=k)
    results: list[RetrievedChunk] = []
    for rank, (chunk_id, fusion_score) in enumerate(fused[:limit], start=1):
        results.append(
            RetrievedChunk(
                chunk=by_id[chunk_id],
                rank=rank,
                dense_score=dense_scores.get(chunk_id),
                lexical_score=lexical_scores.get(chunk_id),
                fusion_score=float(fusion_score),
            )
        )
    return results


def rrf_score_map(fused: Sequence[RetrievedChunk]) -> Mapping[str, float]:
    return {
        hit.chunk.chunk_id: float(hit.fusion_score) for hit in fused if hit.fusion_score is not None
    }
