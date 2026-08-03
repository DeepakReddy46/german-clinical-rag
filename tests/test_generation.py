"""Generation helper tests for grounded JSON parsing."""

from __future__ import annotations

from clinical_rag.generation import parse_generated_answer


def test_parse_generated_answer_keeps_only_allowed_citations():
    parsed = parse_generated_answer(
        (
            '{"status":"answered","answer_de":"Jaehrlich Zytologie.",'
            '"cited_chunk_ids":["ok1","halluc"],"reason":"aus Passage"}'
        ),
        allowed_chunk_ids={"ok1"},
    )
    assert parsed.parse_ok is True
    assert parsed.status == "answered"
    assert parsed.cited_chunk_ids == ("ok1",)


def test_parse_generated_answer_refuses_answered_without_citations():
    parsed = parse_generated_answer(
        '{"status":"answered","answer_de":"Etwas.","cited_chunk_ids":[],"reason":"x"}',
        allowed_chunk_ids={"ok1"},
    )
    assert parsed.status == "refused"
    assert "Leitlinie nicht beantwortet" in parsed.answer_de


def test_parse_generated_answer_handles_invalid_json():
    parsed = parse_generated_answer("keine json antwort", allowed_chunk_ids={"ok1"})
    assert parsed.parse_ok is False
    assert parsed.status == "error"
