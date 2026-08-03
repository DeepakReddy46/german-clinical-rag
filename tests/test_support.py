"""Support-gate unit tests."""

from __future__ import annotations

from clinical_rag.models import Chunk, RetrievedChunk
from clinical_rag.support import (
    compute_layer_a_signals,
    parse_verifier_output,
)


def _hit(chunk_id: str, score: float, text: str = "text") -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=chunk_id,
            document_id="awmf-015-027ol",
            source_title="S3-Leitlinie",
            source_url="https://example.test/guideline.pdf",
            section_title="Screening",
            page_start=1,
            page_end=1,
            text=text,
            token_count=4,
        ),
        rank=1,
        dense_score=score,
    )


def test_layer_a_passes_without_threshold_when_hits_exist():
    signals = compute_layer_a_signals(
        [_hit("a", 0.91), _hit("b", 0.80)],
        top_score_threshold=None,
    )
    assert signals.retrieval_confidence_pass is True
    assert signals.top_score == 0.91
    assert abs((signals.score_margin or 0) - 0.11) < 1e-9


def test_layer_a_enforces_threshold_when_configured():
    signals = compute_layer_a_signals(
        [_hit("a", 0.84), _hit("b", 0.80)],
        top_score_threshold=0.88,
        minimum_supported_chunks=1,
    )
    assert signals.retrieval_confidence_pass is False
    assert signals.chunks_above_threshold == 0


def test_layer_a_uses_max_dense_score_when_hits_unsorted():
    # Hybrid/RRF order may put a weaker dense neighbor first.
    signals = compute_layer_a_signals(
        [_hit("weak", 0.80), _hit("strong", 0.91)],
        top_score_threshold=0.88,
    )
    assert signals.top_score == 0.91
    assert signals.retrieval_confidence_pass is True
    assert abs((signals.score_margin or 0) - 0.11) < 1e-9


def test_parse_verifier_output_filters_unknown_ids():
    result = parse_verifier_output(
        '{"supported": true, "supporting_chunk_ids": ["real", "hallucinated"], "reason": "ok"}',
        allowed_chunk_ids={"real"},
    )
    assert result.parse_ok is True
    assert result.supported is True
    assert result.supporting_chunk_ids == ("real",)


def test_parse_verifier_output_accepts_markdown_fenced_json():
    result = parse_verifier_output(
        '```json\n{"supported": true, "supporting_chunk_ids": ["real"], "reason": "ok"}\n```',
        allowed_chunk_ids={"real"},
    )
    assert result.parse_ok is True
    assert result.supported is True
    assert result.supporting_chunk_ids == ("real",)


def test_parse_verifier_output_requires_ids_for_supported():
    result = parse_verifier_output(
        '{"supported": true, "supporting_chunk_ids": [], "reason": "empty"}',
        allowed_chunk_ids={"real"},
    )
    assert result.supported is False
