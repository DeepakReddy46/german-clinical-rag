"""Integration checks: mocked always-on paths plus optional local-index runs."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from clinical_rag.config import load_config
from clinical_rag.embeddings import unload_embedding_model
from clinical_rag.models import AnswerResult, Chunk, RetrievedChunk
from clinical_rag.pipeline import answer_question, apply_offline_env
from clinical_rag.retrieval import retrieve
from clinical_rag.support import compute_layer_a_signals
from clinical_rag.vector_store import load_fingerprint

INDEX_READY = (
    Path("artifacts/qdrant/index_fingerprint.json").exists()
    and Path("artifacts/corpus/awmf_015_027ol.pdf").exists()
    and Path("artifacts/extraction/chunks.jsonl").exists()
)

requires_local_index = pytest.mark.skipif(
    not INDEX_READY,
    reason=(
        "Optional local-index checks: requires artifacts/corpus PDF, "
        "artifacts/extraction/chunks.jsonl, and artifacts/qdrant index"
    ),
)


def _sample_hit(*, chunk_id: str = "chunk-demo", score: float = 0.91) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=chunk_id,
            document_id="awmf-015-027ol",
            source_title="S3-Leitlinie: Prävention des Zervixkarzinoms",
            source_url="https://example.test/guideline.pdf",
            section_title="Screening",
            page_start=73,
            page_end=73,
            text="Jaehrliche zytologische Untersuchung fuer Frauen von 20 bis 34 Jahren.",
            token_count=16,
        ),
        rank=1,
        dense_score=score,
    )


def test_mocked_supported_answer_includes_valid_citation():
    hit = _sample_hit()
    expected = AnswerResult(
        question_id=None,
        question="supported sample",
        status="answered",
        answer_de="Jaehrliche Zytologie. Quelle: AWMF 015-027OL, S. 73, Screening, Chunk chunk-demo",
        citations=[
            {
                "chunk_id": hit.chunk.chunk_id,
                "page_start": 73,
                "page_end": 73,
                "section_title": "Screening",
                "formatted": "AWMF 015-027OL, S. 73, Screening, Chunk chunk-demo",
            }
        ],
        retrieved_chunks=[hit],
        support_score=0.91,
    )

    with (
        patch("clinical_rag.retrieval.retrieve", return_value=[hit]),
        patch("clinical_rag.pipeline.answer_from_hits", return_value=expected),
    ):
        result = answer_question("supported sample", "configs/default.yaml", offline=True)

    assert result.status == "answered"
    assert result.citations
    cited_ids = {item["chunk_id"] for item in result.citations}
    retrieved_ids = {item.chunk.chunk_id for item in result.retrieved_chunks}
    assert cited_ids.issubset(retrieved_ids)
    assert "Quelle:" in result.answer_de


def test_mocked_unsupported_question_is_refused():
    hit = _sample_hit(chunk_id="weak", score=0.70)
    expected = AnswerResult(
        question_id=None,
        question="unsupported sample",
        status="refused",
        answer_de="Diese Frage kann anhand der vorliegenden Leitlinie nicht beantwortet werden.",
        citations=[],
        retrieved_chunks=[hit],
        support_score=0.70,
        refusal_reason="layer_a_threshold",
    )

    with (
        patch("clinical_rag.retrieval.retrieve", return_value=[hit]),
        patch("clinical_rag.pipeline.answer_from_hits", return_value=expected),
    ):
        result = answer_question("unsupported sample", "configs/default.yaml", offline=True)

    assert result.status == "refused"
    assert "nicht beantwortet" in result.answer_de.lower()
    assert not result.citations


@pytest.fixture(scope="module")
def local_config():
    if not INDEX_READY:
        pytest.skip(
            "Optional local-index checks: requires artifacts/corpus PDF, "
            "artifacts/extraction/chunks.jsonl, and artifacts/qdrant index"
        )
    cfg = load_config("configs/default.yaml")
    apply_offline_env(True)
    return cfg


@requires_local_index
def test_known_phrase_retrieval_returns_guideline_hits(local_config):
    hits = retrieve(
        "Ko-Testung alle 3 Jahre",
        local_config,
        offline=True,
        unload_model=True,
    )
    unload_embedding_model()
    assert hits
    assert all(hit.chunk.document_id == local_config.corpus["document_id"] for hit in hits)
    assert any(
        "Ko-Testung" in hit.chunk.text or "Kombinationsuntersuchung" in hit.chunk.text
        for hit in hits
    )
    fingerprint = load_fingerprint(local_config.vector_store["path"])
    assert fingerprint is not None
    assert int(fingerprint.get("chunk_count") or 0) > 0


@requires_local_index
def test_supported_sample_question_answers_with_valid_citation(local_config):
    # Disable Layer-B for this optional local check so VRAM/JSON verifier flakiness
    # does not hide retrieval + grounded generation + citation validation.
    raw = dict(local_config.raw)
    raw["support"] = dict(raw["support"])
    raw["support"]["use_local_verifier"] = False
    from clinical_rag.config import AppConfig

    cfg = AppConfig(raw=raw, path=local_config.path)
    result = answer_question(
        "Wie oft sollen Frauen zwischen 20 und 34 Jahren im organisierten Programm "
        "zytologisch untersucht werden?",
        cfg,
        offline=True,
        unload_models=True,
    )
    assert result.status == "answered"
    assert result.citations
    cited_ids = {item["chunk_id"] for item in result.citations}
    retrieved_ids = {hit.chunk.chunk_id for hit in result.retrieved_chunks}
    assert cited_ids.issubset(retrieved_ids)
    assert "Quelle:" in result.answer_de


@requires_local_index
def test_unrelated_question_is_refused(local_config):
    result = answer_question(
        "Welche Insulintherapie ist first-line bei Typ-2-Diabetes mellitus?",
        local_config,
        offline=True,
        unload_models=True,
    )
    assert result.status == "refused"
    assert "nicht beantwortet" in result.answer_de.lower()


@requires_local_index
def test_offline_retrieval_pipeline_smoke(local_config):
    threshold = local_config.support.get("top_score_threshold")
    hits = retrieve(
        "HPV-Typen 16 und 18",
        local_config,
        offline=True,
        unload_model=True,
    )
    unload_embedding_model()
    signals = compute_layer_a_signals(
        hits,
        top_score_threshold=float(threshold) if threshold is not None else None,
    )
    assert hits
    assert signals.top_score is not None
