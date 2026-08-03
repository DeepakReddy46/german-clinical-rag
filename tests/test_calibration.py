"""Calibration helper unit tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from clinical_rag.calibration import (
    CalibrationItem,
    CalibrationObservation,
    choose_threshold,
    ensure_calibration_disjoint_from_evaluation,
    evaluate_threshold,
    load_calibration_questions,
)


def test_load_calibration_questions_excludes_empty_and_has_both_classes():
    items = load_calibration_questions("evaluation/calibration_questions.yaml")
    assert len(items) >= 10
    assert any(item.expected == "answerable" for item in items)
    assert any(item.expected == "unsupported" for item in items)
    assert all(item.text.strip() for item in items)
    ensure_calibration_disjoint_from_evaluation(items, "evaluation/questions.yaml")


def test_ensure_calibration_disjoint_rejects_evaluation_overlap():
    questions_path = Path("evaluation/questions.yaml")
    data = yaml.safe_load(questions_path.read_text(encoding="utf-8"))
    eval_question = str(data["questions"][0]["text"])
    items = [
        CalibrationItem(
            item_id="overlap",
            text=eval_question,
            expected="answerable",
        )
    ]
    with pytest.raises(RuntimeError, match="overlaps the evaluation suite"):
        ensure_calibration_disjoint_from_evaluation(items, questions_path)


def _obs(
    item_id: str,
    expected: str,
    top_score: float,
    *,
    verifier_supported: bool,
    top_scores: tuple[float, ...] | None = None,
) -> CalibrationObservation:
    scores = top_scores or (top_score,)
    return CalibrationObservation(
        item_id=item_id,
        expected=expected,  # type: ignore[arg-type]
        group="test",
        question=item_id,
        top_score=top_score,
        score_margin=0.01,
        top_scores=scores,
        layer_a_pass_null=True,
        verifier_supported=verifier_supported,
        verifier_reason="test",
        top_chunk_ids=("x",),
    )


def test_evaluate_threshold_separates_classes_with_verifier():
    observations = [
        _obs("a1", "answerable", 0.90, verifier_supported=True),
        _obs("a2", "answerable", 0.88, verifier_supported=True),
        _obs("u1", "unsupported", 0.87, verifier_supported=False),
        _obs("u2", "unsupported", 0.70, verifier_supported=False),
    ]
    metrics = evaluate_threshold(
        observations,
        threshold=0.85,
        use_verifier=True,
    )
    assert metrics["answerable_rate"] == 1.0
    assert metrics["unsupported_refusal_rate"] == 1.0


def test_choose_threshold_prefers_conservative_eligible_value():
    observations = [
        _obs("a1", "answerable", 0.90, verifier_supported=True),
        _obs("a2", "answerable", 0.86, verifier_supported=True),
        _obs("u1", "unsupported", 0.84, verifier_supported=False),
        _obs("u2", "unsupported", 0.83, verifier_supported=False),
    ]
    result = choose_threshold(observations, use_verifier=True, min_answerable_rate=0.8)
    # Threshold above unsupported top scores but at/under answerable mins.
    assert result["selected"]["threshold"] >= 0.85
    assert result["selected"]["answerable_rate"] >= 0.8
    assert result["selected"]["unsupported_refusal_rate"] == 1.0
