"""Evaluation helper tests (retrieval recall + answer/refusal metrics)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from clinical_rag.evaluation import (
    GoldEvidenceItem,
    GoldQuestion,
    _archive_existing_baseline,
    apply_manual_judgments_to_summary,
    chunk_matches_evidence,
    compute_answer_accuracy,
    compute_recall,
    compute_refusal_correctness,
    is_retrieval_hit,
    load_gold_evidence,
    load_questions,
    normalize_match_text,
)
from clinical_rag.models import Chunk, RetrievedChunk


def test_load_questions_has_twelve_exact_ids():
    questions = load_questions("evaluation/questions.yaml")
    assert [q.question_id for q in questions] == list(range(1, 13))
    assert questions[0].text.startswith("Welche Untersuchung")


def test_load_gold_evidence_covers_q1_to_q9():
    gold = load_gold_evidence("evaluation/gold_evidence.yaml")
    assert set(gold) == set(range(1, 10))
    assert all(item.answerable for item in gold.values())
    assert all(item.evidence for item in gold.values())


def test_chunk_matches_evidence_requires_excerpt_and_page_overlap():
    evidence = GoldEvidenceItem(
        page_start=28,
        page_end=28,
        section="3.2 Virologie",
        excerpt="HPV-Typen 16 und 18 sind alleine bereits für 70% aller Zervixkarzinome verantwortlich",
    )
    text = "HPV-Typen 16 und 18 sind alleine bereits für 70% aller Zervixkarzinome verantwortlich [11]."
    assert chunk_matches_evidence(text, page_start=28, page_end=28, evidence=evidence)
    assert not chunk_matches_evidence(text, page_start=100, page_end=100, evidence=evidence)


def test_is_retrieval_hit_uses_top_k_only():
    gold = GoldQuestion(
        question_id=6,
        answerable=True,
        reference_answer_de="HPV 16/18 ~70%",
        evidence=(
            GoldEvidenceItem(
                page_start=28,
                page_end=28,
                section="3.2",
                excerpt="HPV-Typen 16 und 18 sind alleine bereits für 70% aller Zervixkarzinome verantwortlich",
            ),
        ),
    )
    miss = Chunk(
        chunk_id="m1",
        document_id="d",
        source_title="t",
        source_url="u",
        section_title="x",
        page_start=1,
        page_end=1,
        text="Unrelated screening text about intervals.",
        token_count=8,
    )
    hit = Chunk(
        chunk_id="h1",
        document_id="d",
        source_title="t",
        source_url="u",
        section_title="3.2",
        page_start=28,
        page_end=28,
        text="HPV-Typen 16 und 18 sind alleine bereits für 70% aller Zervixkarzinome verantwortlich.",
        token_count=20,
    )
    hits = [
        RetrievedChunk(chunk=miss, rank=1, dense_score=0.9),
        RetrievedChunk(chunk=miss, rank=2, dense_score=0.8),
        RetrievedChunk(chunk=miss, rank=3, dense_score=0.7),
        RetrievedChunk(chunk=hit, rank=4, dense_score=0.6),
    ]
    assert is_retrieval_hit(hits, gold, k=3) is False
    assert is_retrieval_hit(hits, gold, k=5) is True


def test_compute_recall_averages_over_questions():
    metrics = compute_recall(
        {
            1: {"top_3_hit": True, "top_5_hit": True},
            2: {"top_3_hit": False, "top_5_hit": True},
            3: {"top_3_hit": False, "top_5_hit": False},
        }
    )
    assert metrics["retrieval_recall_at_3"] == 0.3333
    assert metrics["retrieval_recall_at_5"] == 0.6667


def test_normalize_match_text_collapses_whitespace():
    assert normalize_match_text("A   B\nC") == "a b c"


def test_compute_answer_accuracy_requires_all_nine_judgments():
    rows = [
        {
            "question_id": i,
            "system_status": "answered",
            "citation_valid": True,
            "manual_answer_correct": True if i < 8 else None,
            "manual_grounded": True if i < 8 else None,
        }
        for i in range(1, 10)
    ]
    assert compute_answer_accuracy(rows) is None
    for row in rows:
        row["manual_answer_correct"] = True
        row["manual_grounded"] = True
    rows[0]["manual_answer_correct"] = False
    assert compute_answer_accuracy(rows) == 0.8889


def test_compute_refusal_correctness_over_traps():
    rows = [
        {"question_id": 10, "refusal_correct": True},
        {"question_id": 11, "refusal_correct": True},
        {"question_id": 12, "refusal_correct": False},
    ]
    assert compute_refusal_correctness(rows) == 0.6667


def test_apply_manual_judgments_updates_metrics(tmp_path: Path):
    summary = {
        "metrics": {
            "retrieval_recall_at_3": 0.5,
            "retrieval_recall_at_5": 0.5,
            "answer_accuracy": None,
            "refusal_correctness": 1.0,
        },
        "evaluation_method": {"stage": "baseline", "answer_judgment": "pending_manual"},
        "per_question": [
            {
                "question_id": i,
                "manual_answer_correct": None,
                "manual_grounded": None,
                "refusal_correct": None if i <= 9 else True,
                "system_status": "answered" if i <= 9 else "refused",
                "citation_valid": True if i <= 9 else None,
            }
            for i in range(1, 13)
        ],
    }
    (tmp_path / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False), encoding="utf-8"
    )
    judgments = {
        "judgments": [
            {
                "question_id": i,
                "manual_answer_correct": i != 3,
                "manual_grounded": i != 3,
                "review_notes": "ok" if i != 3 else "missed discordant management",
            }
            for i in range(1, 10)
        ]
    }
    judgments_path = tmp_path / "judgments.yaml"
    judgments_path.write_text(yaml.safe_dump(judgments, allow_unicode=True), encoding="utf-8")

    updated = apply_manual_judgments_to_summary(tmp_path, judgments_path)
    assert updated["metrics"]["answer_accuracy"] == 0.8889
    assert updated["metrics"]["refusal_correctness"] == 1.0
    assert updated["evaluation_method"]["answer_judgment"] == "manual"
    assert updated["per_question"][2]["manual_answer_correct"] is False


def test_compute_answer_accuracy_requires_answered_grounded_citations():
    rows = [
        {
            "question_id": i,
            "system_status": "answered",
            "citation_valid": True,
            "manual_answer_correct": True,
            "manual_grounded": True,
        }
        for i in range(1, 10)
    ]
    rows[0]["citation_valid"] = False
    rows[1]["system_status"] = "refused"
    rows[1]["citation_valid"] = None
    rows[1]["manual_answer_correct"] = False
    rows[1]["manual_grounded"] = False
    assert compute_answer_accuracy(rows) == 0.7778


def test_archive_refuses_overwrite_of_baseline(tmp_path: Path):
    out = tmp_path / "dense_baseline"
    out.mkdir()
    (out / "summary.json").write_text(
        json.dumps({"evaluation_method": {"stage": "baseline"}}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Refusing to overwrite"):
        _archive_existing_baseline(out)
