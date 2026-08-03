"""Retrieval unit tests."""

from __future__ import annotations

from clinical_rag.models import Chunk, RetrievedChunk
from clinical_rag.retrieval import retrieval_debug_record


def test_retrieval_debug_record_shape():
    chunk = Chunk(
        chunk_id="abc",
        document_id="awmf-015-027ol",
        source_title="S3-Leitlinie",
        source_url="https://example.test/guideline.pdf",
        section_title="8.1 Screeningbeginn",
        page_start=77,
        page_end=77,
        text="Das organisierte Zervixkarzinomscreening kann bei Frauen ab 25 Jahren beginnen.",
        token_count=12,
    )
    hits = [
        RetrievedChunk(
            chunk=chunk,
            rank=1,
            dense_score=0.9,
            lexical_score=2.5,
            fusion_score=0.031,
        )
    ]
    record = retrieval_debug_record(
        question_id=4,
        question="Ab welchem Alter beginnt das Screening?",
        hits=hits,
        method="hybrid",
    )
    assert record["question_id"] == 4
    assert record["retrieval_method"] == "hybrid"
    assert record["hits"][0]["chunk_id"] == "abc"
    assert record["hits"][0]["page_start"] == 77
    assert record["hits"][0]["lexical_score"] == 2.5
    assert record["hits"][0]["fusion_score"] == 0.031
