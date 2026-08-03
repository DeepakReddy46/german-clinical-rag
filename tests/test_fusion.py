"""RRF fusion tests."""

from __future__ import annotations

from clinical_rag.fusion import fuse_retrieved_lists, reciprocal_rank_fusion
from clinical_rag.models import Chunk, RetrievedChunk


def _hit(
    chunk_id: str, *, dense: float | None = None, lexical: float | None = None
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=chunk_id,
            document_id="d",
            source_title="t",
            source_url="u",
            section_title="s",
            page_start=1,
            page_end=1,
            text=f"text-{chunk_id}",
            token_count=3,
        ),
        rank=1,
        dense_score=dense,
        lexical_score=lexical,
    )


def test_reciprocal_rank_fusion_prefers_multi_list_agreement():
    fused = reciprocal_rank_fusion(
        [
            ["a", "b", "c"],
            ["b", "c", "d"],
        ],
        k=60,
    )
    # b is rank-2 and rank-1; a is only rank-1 once → b wins.
    assert fused[0][0] == "b"
    assert fused[0][1] > fused[1][1]


def test_fuse_retrieved_lists_merges_channel_scores():
    dense = [_hit("a", dense=0.9), _hit("b", dense=0.8)]
    lexical = [_hit("b", lexical=4.0), _hit("c", lexical=3.5)]
    fused = fuse_retrieved_lists(dense, lexical, k=60, limit=3)
    assert next(hit.chunk.chunk_id for hit in fused) == "b"
    by_id = {hit.chunk.chunk_id: hit for hit in fused}
    assert by_id["b"].dense_score == 0.8
    assert by_id["b"].lexical_score == 4.0
    assert by_id["b"].fusion_score is not None
    assert by_id["a"].lexical_score is None
    assert by_id["c"].dense_score is None
