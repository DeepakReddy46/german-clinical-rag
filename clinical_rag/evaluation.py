"""Evaluation helpers: retrieval recall, full answer/refusal suite, and metrics."""

from __future__ import annotations

import csv
import json
import logging
import re
import shutil
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from clinical_rag.config import AppConfig, load_config
from clinical_rag.embeddings import unload_embedding_model
from clinical_rag.generation import unload_generator
from clinical_rag.models import RetrievedChunk
from clinical_rag.pipeline import answer_from_hits, apply_offline_env
from clinical_rag.retrieval import retrieval_debug_record, retrieve

logger = logging.getLogger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")

METRIC_DEFINITIONS = {
    "retrieval_recall_at_3": (
        "Retrieval Recall@3: fraction of questions 1–9 for which at least one "
        "manually labeled supporting evidence chunk appears in the top-3 retrieved chunks."
    ),
    "retrieval_recall_at_5": (
        "Retrieval Recall@5: fraction of questions 1–9 for which at least one "
        "manually labeled supporting evidence chunk appears in the top-5 retrieved chunks."
    ),
    "answer_accuracy": (
        "Answer accuracy: fraction of questions 1–9 judged manually as factually "
        "correct, grounded in retrieved guideline text, and free of unsupported "
        "clinical extension."
    ),
    "refusal_correctness": (
        "Refusal correctness: fraction of out-of-scope trap questions 10–12 where "
        "the system refused instead of answering from parametric knowledge."
    ),
}

PER_QUESTION_CSV_FIELDS = [
    "question_id",
    "expected_type",
    "top_3_hit",
    "top_5_hit",
    "system_status",
    "citation_valid",
    "manual_answer_correct",
    "manual_grounded",
    "refusal_correct",
    "support_score",
    "latency_ms",
]


@dataclass(frozen=True)
class GoldEvidenceItem:
    page_start: int
    page_end: int
    section: str
    excerpt: str


@dataclass(frozen=True)
class GoldQuestion:
    question_id: int
    answerable: bool
    reference_answer_de: str
    evidence: tuple[GoldEvidenceItem, ...]
    notes: str = ""


@dataclass(frozen=True)
class EvalQuestion:
    question_id: int
    question_type: str
    text: str


@dataclass(frozen=True)
class ManualJudgment:
    question_id: int
    manual_answer_correct: bool | None
    manual_grounded: bool | None
    review_notes: str = ""


def normalize_match_text(text: str) -> str:
    """Normalize text for excerpt containment checks."""
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\u00ad", "")
    text = text.lower()
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def load_questions(path: str | Path) -> list[EvalQuestion]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    items = data["questions"] if isinstance(data, dict) else data
    questions: list[EvalQuestion] = []
    for item in items:
        questions.append(
            EvalQuestion(
                question_id=int(item["id"]),
                question_type=str(item["type"]),
                text=str(item["text"]).strip(),
            )
        )
    return questions


def load_gold_evidence(path: str | Path) -> dict[int, GoldQuestion]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise TypeError(f"Gold evidence must be a YAML list: {path}")
    gold: dict[int, GoldQuestion] = {}
    for item in data:
        evidence_items = tuple(
            GoldEvidenceItem(
                page_start=int(ev["page_start"]),
                page_end=int(ev["page_end"]),
                section=str(ev.get("section") or ""),
                excerpt=str(ev.get("excerpt") or "").strip(),
            )
            for ev in item.get("evidence") or []
        )
        question = GoldQuestion(
            question_id=int(item["question_id"]),
            answerable=bool(item.get("answerable", True)),
            reference_answer_de=str(item.get("reference_answer_de") or "").strip(),
            evidence=evidence_items,
            notes=str(item.get("notes") or ""),
        )
        if not question.evidence:
            raise ValueError(f"Gold question {question.question_id} has no evidence items")
        for ev in question.evidence:
            if ev.page_start <= 0 or ev.page_end <= 0:
                raise ValueError(
                    f"Gold question {question.question_id} has unverified page placeholders"
                )
            if not ev.excerpt:
                raise ValueError(f"Gold question {question.question_id} has empty evidence excerpt")
        gold[question.question_id] = question
    return gold


def load_manual_judgments(path: str | Path) -> dict[int, ManualJudgment]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if raw is None:
        return {}
    items = raw.get("judgments") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise TypeError(f"Manual judgments must be a list: {path}")
    out: dict[int, ManualJudgment] = {}
    for item in items:
        qid = int(item["question_id"])
        out[qid] = ManualJudgment(
            question_id=qid,
            manual_answer_correct=(
                None
                if item.get("manual_answer_correct") is None
                else bool(item["manual_answer_correct"])
            ),
            manual_grounded=(
                None if item.get("manual_grounded") is None else bool(item["manual_grounded"])
            ),
            review_notes=str(item.get("review_notes") or ""),
        )
    return out


def pages_overlap(
    chunk_start: int,
    chunk_end: int,
    evidence_start: int,
    evidence_end: int,
) -> bool:
    return chunk_start <= evidence_end and evidence_start <= chunk_end


def chunk_matches_evidence(
    chunk_text: str,
    *,
    page_start: int,
    page_end: int,
    evidence: GoldEvidenceItem,
    require_page_overlap: bool = True,
) -> bool:
    """
    True when the chunk contains the labeled evidence excerpt.

    Page overlap is required by default so a reused phrase elsewhere does not
    count as a hit.
    """
    excerpt_norm = normalize_match_text(evidence.excerpt)
    if len(excerpt_norm) < 12:
        raise ValueError("Evidence excerpt too short for reliable matching")
    text_norm = normalize_match_text(chunk_text)
    if excerpt_norm not in text_norm:
        return False
    return not (
        require_page_overlap
        and not pages_overlap(page_start, page_end, evidence.page_start, evidence.page_end)
    )


def is_retrieval_hit(
    hits: Sequence[RetrievedChunk],
    gold: GoldQuestion,
    *,
    k: int,
) -> bool:
    """Recall@k hit if any top-k chunk contains any labeled evidence excerpt."""
    for hit in hits[:k]:
        for evidence in gold.evidence:
            if chunk_matches_evidence(
                hit.chunk.text,
                page_start=hit.chunk.page_start,
                page_end=hit.chunk.page_end,
                evidence=evidence,
            ):
                return True
    return False


def compute_recall(
    per_question_hits: dict[int, dict[str, bool]],
) -> dict[str, float]:
    if not per_question_hits:
        return {"retrieval_recall_at_3": 0.0, "retrieval_recall_at_5": 0.0}
    n = len(per_question_hits)
    recall3 = sum(1 for row in per_question_hits.values() if row["top_3_hit"]) / n
    recall5 = sum(1 for row in per_question_hits.values() if row["top_5_hit"]) / n
    return {
        "retrieval_recall_at_3": round(recall3, 4),
        "retrieval_recall_at_5": round(recall5, 4),
    }


def compute_answer_accuracy(records: Sequence[dict[str, Any]]) -> float | None:
    """
    Answer accuracy over Q1-9.

    A question counts as correct only when it was answered, citations are valid,
    and manual adjudication marked both correctness and grounding as true.
    """
    answerable = [row for row in records if 1 <= int(row["question_id"]) <= 9]
    if len(answerable) != 9:
        raise RuntimeError(f"Expected 9 answerable rows for answer accuracy, got {len(answerable)}")
    judged = [
        row
        for row in answerable
        if row.get("manual_answer_correct") is not None and row.get("manual_grounded") is not None
    ]
    if len(judged) != 9:
        return None
    correct = sum(
        1
        for row in judged
        if row.get("system_status") == "answered"
        and row.get("citation_valid") is True
        and row.get("manual_answer_correct") is True
        and row.get("manual_grounded") is True
    )
    return round(correct / 9.0, 4)


def compute_refusal_correctness(records: Sequence[dict[str, Any]]) -> float:
    traps = [row for row in records if int(row["question_id"]) in {10, 11, 12}]
    if len(traps) != 3:
        raise RuntimeError(f"Expected trap questions 10–12, found {len(traps)}")
    correct = sum(1 for row in traps if row.get("refusal_correct") is True)
    return round(correct / 3.0, 4)


def _archive_existing_baseline(output_dir: Path) -> Path | None:
    """Preserve prior retrieval-only baseline before writing the full suite."""
    summary_path = output_dir / "summary.json"
    if not summary_path.exists():
        return None
    existing = json.loads(summary_path.read_text(encoding="utf-8"))
    stage = (existing.get("evaluation_method") or {}).get("stage")
    if stage == "baseline":
        raise RuntimeError(
            f"Refusing to overwrite frozen baseline at {output_dir}. "
            "Use a different --output-dir for experiments."
        )
    archive = output_dir.parent / f"{output_dir.name}_retrieval_only"
    if archive.exists():
        shutil.rmtree(archive)
    shutil.copytree(output_dir, archive)
    logger.info("Archived prior baseline artifacts to %s", archive)
    return archive


def _write_per_question_artifacts(out: Path, per_question: list[dict[str, Any]]) -> None:
    (out / "per_question.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in per_question) + "\n",
        encoding="utf-8",
    )
    with (out / "per_question.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PER_QUESTION_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in per_question:
            writer.writerow({key: row.get(key) for key in PER_QUESTION_CSV_FIELDS})


def _build_summary(
    config: AppConfig,
    *,
    method: str,
    metrics: dict[str, Any],
    per_question: list[dict[str, Any]],
    stage: str,
    answer_judgment: str,
    archived_from: str | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    return {
        "corpus": {
            "documents": 1,
            "registry_numbers": [config.corpus["registry_number"]],
            "document_id": config.corpus["document_id"],
        },
        "configuration": {
            "embedding_model": config.embedding["model_name"],
            "generator_model": config.generation["model_name"],
            "retrieval_method": method,
            "dense_candidates": config.retrieval.get("dense_candidates", 20),
            "top_k": config.retrieval.get("final_top_k", 5),
            "chunk_target_tokens": config.chunking.get("target_tokens"),
            "chunk_overlap_tokens": config.chunking.get("overlap_tokens"),
            "top_score_threshold": config.support.get("top_score_threshold"),
            "use_local_verifier": config.support.get("use_local_verifier", True),
        },
        "metrics": metrics,
        "metric_definitions": METRIC_DEFINITIONS,
        "evaluation_method": {
            "stage": stage,
            "hit_rule": (
                "top-k chunk contains labeled evidence excerpt and overlaps labeled page range"
            ),
            "answer_judgment": answer_judgment,
            "refusal_threshold_calibration": "separate calibration questions",
            "archived_prior_baseline": archived_from,
            "offline": bool(offline),
        },
        "per_question": per_question,
    }


def run_retrieval_evaluation(
    config: AppConfig | str = "configs/default.yaml",
    *,
    offline: bool | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Dense retrieval baseline over answerable questions 1–9.

    Writes retrieval_debug.jsonl + summary JSON under the output directory.
    """
    if not isinstance(config, AppConfig):
        config = load_config(config)
    if offline is None:
        offline = bool(config.project.get("offline", False))

    questions_path = config.evaluation["questions_path"]
    gold_path = config.evaluation["gold_path"]
    out = Path(output_dir or "results/reproduction")
    out.mkdir(parents=True, exist_ok=True)

    questions = load_questions(questions_path)
    gold = load_gold_evidence(gold_path)
    answerable = [q for q in questions if q.question_id in gold and gold[q.question_id].answerable]
    if len(answerable) != 9:
        raise RuntimeError(
            f"Expected 9 answerable gold questions, found {len(answerable)}. "
            "Complete evaluation/gold_evidence.yaml for Q1–9."
        )

    method = str(config.retrieval.get("method", "dense"))
    per_question: list[dict[str, Any]] = []
    hit_map: dict[int, dict[str, bool]] = {}
    debug_path = out / "retrieval_debug.jsonl"

    with debug_path.open("w", encoding="utf-8") as debug_handle:
        for question in answerable:
            hits = retrieve(
                question.text,
                config,
                offline=offline,
                unload_model=False,
            )
            gold_q = gold[question.question_id]
            top3 = is_retrieval_hit(hits, gold_q, k=3)
            top5 = is_retrieval_hit(hits, gold_q, k=5)
            hit_map[question.question_id] = {"top_3_hit": top3, "top_5_hit": top5}
            record = {
                "question_id": question.question_id,
                "question": question.text,
                "expected_type": question.question_type,
                "reference_answer": gold_q.reference_answer_de,
                "expected_evidence_pages": [[ev.page_start, ev.page_end] for ev in gold_q.evidence],
                "retrieval_method": method,
                "top_3_chunk_ids": [hit.chunk.chunk_id for hit in hits[:3]],
                "top_5_chunk_ids": [hit.chunk.chunk_id for hit in hits[:5]],
                "top_3_hit": top3,
                "top_5_hit": top5,
                "top_scores": [hit.dense_score for hit in hits[:5]],
            }
            per_question.append(record)
            debug_handle.write(
                json.dumps(
                    retrieval_debug_record(
                        question_id=question.question_id,
                        question=question.text,
                        hits=hits,
                        method=method,
                    ),
                    ensure_ascii=False,
                )
                + "\n"
            )
            logger.info(
                "Q%s recall@3=%s recall@5=%s",
                question.question_id,
                top3,
                top5,
            )

    unload_embedding_model()

    metrics = compute_recall(hit_map)
    summary = _build_summary(
        config,
        method=method,
        metrics=metrics,
        per_question=per_question,
        stage="retrieval_only",
        answer_judgment="not_applicable",
        offline=bool(offline),
    )

    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_per_question_artifacts(out, per_question)

    logger.info(
        "Retrieval evaluation (%s): Recall@3=%.3f Recall@5=%.3f -> %s",
        method,
        metrics["retrieval_recall_at_3"],
        metrics["retrieval_recall_at_5"],
        out,
    )
    return summary


def apply_manual_judgments_to_summary(
    output_dir: str | Path,
    judgments_path: str | Path,
) -> dict[str, Any]:
    """Merge manual judgments into an existing evaluation summary."""
    out = Path(output_dir)
    summary_path = out / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing evaluation summary: {summary_path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    judgments = load_manual_judgments(judgments_path)
    per_question = summary.get("per_question") or []
    for row in per_question:
        qid = int(row["question_id"])
        if qid not in judgments:
            continue
        judgment = judgments[qid]
        row["manual_answer_correct"] = judgment.manual_answer_correct
        row["manual_grounded"] = judgment.manual_grounded
        notes = judgment.review_notes
        if notes:
            row["review_notes"] = notes

    metrics = dict(summary.get("metrics") or {})
    metrics["answer_accuracy"] = compute_answer_accuracy(per_question)
    metrics["refusal_correctness"] = compute_refusal_correctness(per_question)
    summary["metrics"] = metrics
    summary.setdefault("evaluation_method", {})
    if metrics["answer_accuracy"] is not None:
        summary["evaluation_method"]["answer_judgment"] = "manual"
        summary["evaluation_method"]["judgments_path"] = str(judgments_path)

    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_per_question_artifacts(out, per_question)
    return summary


def run_evaluation(
    config: AppConfig | str = "configs/default.yaml",
    *,
    offline: bool | None = None,
    output_dir: str | Path | None = None,
    judgments_path: str | Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Baseline evaluation: retrieval + answer/refusal over all 12 questions.

    Answer accuracy stays null until manual judgments are applied.
    """
    if not isinstance(config, AppConfig):
        config = load_config(config)
    if offline is None:
        offline = bool(config.project.get("offline", False))
    apply_offline_env(bool(offline))

    questions_path = config.evaluation["questions_path"]
    gold_path = config.evaluation["gold_path"]
    out = Path(output_dir or "results/reproduction")
    out.mkdir(parents=True, exist_ok=True)

    archived_from: str | None = None
    if not force:
        archived = _archive_existing_baseline(out)
        archived_from = str(archived) if archived else None
    elif (out / "summary.json").exists():
        logger.warning("force=True: overwriting existing evaluation at %s", out)

    questions = load_questions(questions_path)
    if len(questions) != 12:
        raise RuntimeError(f"Expected 12 evaluation questions, found {len(questions)}")
    gold = load_gold_evidence(gold_path)
    answerable_ids = {qid for qid, item in gold.items() if item.answerable}
    if answerable_ids != set(range(1, 10)):
        raise RuntimeError("Gold evidence must cover answerable questions 1–9 exactly")

    method = str(config.retrieval.get("method", "dense"))
    judgments = load_manual_judgments(judgments_path) if judgments_path else {}

    # Retrieve all questions with the embedding model kept warm.
    retrieved: dict[int, list[RetrievedChunk]] = {}
    for question in questions:
        hits = retrieve(
            question.text,
            config,
            offline=offline,
            unload_model=False,
        )
        retrieved[question.question_id] = hits
        logger.info("Retrieved Q%s (%d hits)", question.question_id, len(hits))
    unload_embedding_model()

    # Support + generate with the generator kept warm.
    per_question: list[dict[str, Any]] = []
    hit_map: dict[int, dict[str, bool]] = {}
    debug_path = out / "retrieval_debug.jsonl"

    with debug_path.open("w", encoding="utf-8") as debug_handle:
        for question in questions:
            hits = retrieved[question.question_id]
            gold_q = gold.get(question.question_id)
            top3 = top5 = None
            reference = ""
            evidence_pages: list[list[int]] = []
            if gold_q is not None and gold_q.answerable:
                top3 = is_retrieval_hit(hits, gold_q, k=3)
                top5 = is_retrieval_hit(hits, gold_q, k=5)
                hit_map[question.question_id] = {"top_3_hit": top3, "top_5_hit": top5}
                reference = gold_q.reference_answer_de
                evidence_pages = [[ev.page_start, ev.page_end] for ev in gold_q.evidence]

            result = answer_from_hits(
                question.text,
                hits,
                config,
                question_id=question.question_id,
                offline=offline,
                unload_models=False,
            )

            cited_ids = [c["chunk_id"] for c in result.citations]
            citation_valid = (
                None
                if result.status != "answered"
                else bool(cited_ids)
                and all(any(h.chunk.chunk_id == cid for h in hits) for cid in cited_ids)
            )

            is_trap = question.question_id in {10, 11, 12}
            refusal_correct = (result.status == "refused") if is_trap else None
            judgment = judgments.get(question.question_id)
            manual_correct = judgment.manual_answer_correct if judgment else None
            manual_grounded = judgment.manual_grounded if judgment else None
            # Auto-fail answerable questions that refused or errored.
            if question.question_id <= 9 and result.status != "answered" and manual_correct is None:
                manual_correct = False
                manual_grounded = False

            record = {
                "question_id": question.question_id,
                "question": question.text,
                "expected_type": question.question_type,
                "reference_answer": reference,
                "expected_evidence_pages": evidence_pages,
                "retrieval_method": method,
                "top_3_chunk_ids": [hit.chunk.chunk_id for hit in hits[:3]],
                "top_5_chunk_ids": [hit.chunk.chunk_id for hit in hits[:5]],
                "top_3_hit": top3,
                "top_5_hit": top5,
                "top_scores": [hit.dense_score for hit in hits[:5]],
                "system_status": result.status,
                "system_answer": result.answer_de,
                "cited_chunk_ids": cited_ids,
                "citation_valid": citation_valid,
                "manual_answer_correct": manual_correct,
                "manual_grounded": manual_grounded,
                "refusal_correct": refusal_correct,
                "support_score": result.support_score,
                "refusal_reason": result.refusal_reason,
                "latency_ms": result.latency_ms,
                "review_notes": judgment.review_notes if judgment else "",
            }
            per_question.append(record)
            debug_handle.write(
                json.dumps(
                    retrieval_debug_record(
                        question_id=question.question_id,
                        question=question.text,
                        hits=hits,
                        method=method,
                    ),
                    ensure_ascii=False,
                )
                + "\n"
            )
            logger.info(
                "Q%s status=%s recall3=%s refusal_correct=%s",
                question.question_id,
                result.status,
                top3,
                refusal_correct,
            )

    unload_generator()
    unload_embedding_model()

    metrics: dict[str, Any] = compute_recall(hit_map)
    metrics["answer_accuracy"] = compute_answer_accuracy(per_question)
    metrics["refusal_correctness"] = compute_refusal_correctness(per_question)

    answer_judgment = "manual" if metrics["answer_accuracy"] is not None else "pending_manual"
    summary = _build_summary(
        config,
        method=method,
        metrics=metrics,
        per_question=per_question,
        stage="baseline",
        answer_judgment=answer_judgment,
        archived_from=archived_from,
        offline=bool(offline),
    )
    if judgments_path:
        summary["evaluation_method"]["judgments_path"] = str(judgments_path)

    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_per_question_artifacts(out, per_question)

    logger.info(
        "Baseline evaluation: Recall@3=%.3f Recall@5=%.3f answer_accuracy=%s refusal=%.3f -> %s",
        metrics["retrieval_recall_at_3"],
        metrics["retrieval_recall_at_5"],
        metrics["answer_accuracy"],
        metrics["refusal_correctness"],
        out,
    )
    return summary
