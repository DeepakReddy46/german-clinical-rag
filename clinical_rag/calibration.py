"""Refusal-threshold calibration on a dedicated calibration set."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from clinical_rag.config import AppConfig, load_config
from clinical_rag.embeddings import unload_embedding_model
from clinical_rag.generation import unload_generator
from clinical_rag.pipeline import apply_offline_env
from clinical_rag.retrieval import retrieve
from clinical_rag.support import compute_layer_a_signals, run_local_verifier

logger = logging.getLogger(__name__)

ExpectedBehavior = Literal["answerable", "unsupported"]
_WHITESPACE_RE = re.compile(r"\s+")


def _normalize_question_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text.casefold()).strip()


def _load_evaluation_question_texts(questions_path: str | Path) -> list[str]:
    data = yaml.safe_load(Path(questions_path).read_text(encoding="utf-8"))
    items = data["questions"] if isinstance(data, dict) else data
    return [_normalize_question_text(str(item["text"])) for item in items]


def ensure_calibration_disjoint_from_evaluation(
    items: Sequence[CalibrationItem],
    questions_path: str | Path,
) -> None:
    """Reject calibration items that duplicate or contain evaluation-suite wording."""
    eval_texts = _load_evaluation_question_texts(questions_path)
    for item in items:
        cal = _normalize_question_text(item.text)
        if not cal:
            raise ValueError(f"Calibration item {item.item_id} has empty text")
        for ev in eval_texts:
            if cal == ev or cal in ev or ev in cal:
                raise RuntimeError(
                    f"Calibration item {item.item_id} overlaps the evaluation suite "
                    f"({questions_path}); keep calibration and evaluation datasets disjoint."
                )


@dataclass(frozen=True)
class CalibrationItem:
    item_id: str
    text: str
    expected: ExpectedBehavior
    notes: str = ""
    group: str = ""


@dataclass(frozen=True)
class CalibrationObservation:
    item_id: str
    expected: ExpectedBehavior
    group: str
    question: str
    top_score: float | None
    score_margin: float | None
    top_scores: tuple[float, ...]
    layer_a_pass_null: bool
    verifier_supported: bool | None
    verifier_reason: str | None
    top_chunk_ids: tuple[str, ...]


def load_calibration_questions(path: str | Path) -> list[CalibrationItem]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Calibration file must be a mapping: {path}")

    items: list[CalibrationItem] = []
    for group_name, expected in (
        ("answerable", "answerable"),
        ("unsupported", "unsupported"),
        ("near_domain_unsupported", "unsupported"),
    ):
        for raw in data.get(group_name) or []:
            text = str(raw.get("text") or "").strip()
            item_id = str(raw.get("id") or "").strip()
            if not text or not item_id:
                raise ValueError(f"Calibration item missing id/text in group {group_name}")
            items.append(
                CalibrationItem(
                    item_id=item_id,
                    text=text,
                    expected=expected,  # type: ignore[arg-type]
                    notes=str(raw.get("notes") or ""),
                    group=group_name,
                )
            )
    if not items:
        raise ValueError(f"No calibration items found in {path}")
    return items


def collect_calibration_observations(
    config: AppConfig,
    items: list[CalibrationItem],
    *,
    offline: bool = True,
    run_verifier: bool = True,
) -> list[CalibrationObservation]:
    """Retrieve (and optionally verify) each calibration question once."""
    apply_offline_env(offline)
    observations: list[CalibrationObservation] = []

    for item in items:
        hits = retrieve(
            item.text,
            config,
            offline=offline,
            unload_model=False,
        )
        signals = compute_layer_a_signals(hits, top_score_threshold=None)
        top_scores = tuple(
            float(hit.dense_score)
            for hit in hits
            if hit.dense_score is not None and hit.dense_score == hit.dense_score
        )
        verifier_supported: bool | None = None
        verifier_reason: str | None = None
        if run_verifier:
            # Free E5 before first verifier call; keep Qwen warm afterwards.
            unload_embedding_model()
            verifier = run_local_verifier(
                item.text,
                hits,
                model_name=config.generation["model_name"],
                device=config.generation.get("device", "auto"),
                local_files_only=offline,
            )
            verifier_supported = verifier.supported
            verifier_reason = verifier.reason

        observations.append(
            CalibrationObservation(
                item_id=item.item_id,
                expected=item.expected,
                group=item.group,
                question=item.text,
                top_score=signals.top_score,
                score_margin=signals.score_margin,
                top_scores=top_scores,
                layer_a_pass_null=signals.retrieval_confidence_pass,
                verifier_supported=verifier_supported,
                verifier_reason=verifier_reason,
                top_chunk_ids=tuple(hit.chunk.chunk_id for hit in hits[:5]),
            )
        )
        logger.info(
            "%s expected=%s top_score=%.4f verifier=%s",
            item.item_id,
            item.expected,
            signals.top_score or -1.0,
            verifier_supported,
        )

    unload_embedding_model()
    unload_generator()
    return observations


def _gate_prediction(
    obs: CalibrationObservation,
    *,
    threshold: float,
    minimum_supported_chunks: int,
    use_verifier: bool,
) -> bool:
    """Return True if the gate would allow answering."""
    if obs.top_score is None or obs.top_score < threshold:
        return False
    above = sum(1 for score in obs.top_scores if score >= threshold)
    if above < max(1, int(minimum_supported_chunks)):
        return False
    if use_verifier:
        if obs.verifier_supported is None:
            return False
        return bool(obs.verifier_supported)
    return True


def evaluate_threshold(
    observations: list[CalibrationObservation],
    *,
    threshold: float,
    minimum_supported_chunks: int = 1,
    use_verifier: bool = True,
) -> dict[str, Any]:
    """Score a candidate threshold on the calibration set."""
    answerable = [o for o in observations if o.expected == "answerable"]
    unsupported = [o for o in observations if o.expected == "unsupported"]

    answerable_correct = sum(
        1
        for obs in answerable
        if _gate_prediction(
            obs,
            threshold=threshold,
            minimum_supported_chunks=minimum_supported_chunks,
            use_verifier=use_verifier,
        )
    )
    unsupported_correct = sum(
        1
        for obs in unsupported
        if not _gate_prediction(
            obs,
            threshold=threshold,
            minimum_supported_chunks=minimum_supported_chunks,
            use_verifier=use_verifier,
        )
    )

    n_a = len(answerable) or 1
    n_u = len(unsupported) or 1
    answerable_rate = answerable_correct / n_a
    unsupported_rate = unsupported_correct / n_u
    # Prefer no false answers on unsupported; keep answerable usable.
    objective = (2.0 * unsupported_rate) + answerable_rate
    return {
        "threshold": threshold,
        "minimum_supported_chunks": minimum_supported_chunks,
        "use_verifier": use_verifier,
        "answerable_correct": answerable_correct,
        "answerable_total": len(answerable),
        "answerable_rate": round(answerable_rate, 4),
        "unsupported_correct": unsupported_correct,
        "unsupported_total": len(unsupported),
        "unsupported_refusal_rate": round(unsupported_rate, 4),
        "objective": round(objective, 4),
    }


def suggest_threshold_candidates(observations: list[CalibrationObservation]) -> list[float]:
    """Build a compact sweep grid from observed top scores."""
    scores = sorted(
        {round(float(obs.top_score), 4) for obs in observations if obs.top_score is not None}
    )
    if not scores:
        return [0.75, 0.80, 0.85, 0.88, 0.90]
    lo = max(0.50, min(scores) - 0.02)
    hi = min(0.99, max(scores) + 0.01)
    grid = {round(x, 3) for x in scores}
    step = 0.01
    value = round(lo, 3)
    while value <= hi + 1e-9:
        grid.add(round(value, 3))
        value += step
    # Always include a few round defaults.
    grid.update({0.80, 0.82, 0.84, 0.85, 0.86, 0.88, 0.90})
    return sorted(grid)


def choose_threshold(
    observations: list[CalibrationObservation],
    *,
    use_verifier: bool = True,
    minimum_supported_chunks: int = 1,
    min_answerable_rate: float = 0.8,
) -> dict[str, Any]:
    """
    Choose the best Layer-A threshold on the calibration set.

    Preference order:
    1. Maximize unsupported refusal rate (weighted)
    2. Keep answerable rate >= min_answerable_rate when possible
    3. Prefer higher thresholds when objective ties (more conservative Layer A)
    """
    candidates = suggest_threshold_candidates(observations)
    scored = [
        evaluate_threshold(
            observations,
            threshold=threshold,
            minimum_supported_chunks=minimum_supported_chunks,
            use_verifier=use_verifier,
        )
        for threshold in candidates
    ]

    eligible = [row for row in scored if row["answerable_rate"] >= min_answerable_rate]
    pool = eligible or scored
    best = max(
        pool,
        key=lambda row: (
            row["objective"],
            row["unsupported_refusal_rate"],
            row["answerable_rate"],
            row["threshold"],
        ),
    )
    return {
        "selected": best,
        "candidates_evaluated": len(scored),
        "eligible_for_min_answerable": len(eligible),
        "all_scores": scored,
    }


def run_calibration(
    config: AppConfig | str = "configs/default.yaml",
    *,
    offline: bool = True,
    run_verifier: bool = True,
    output_dir: str | Path = "results/calibration",
) -> dict[str, Any]:
    """Run refusal-threshold calibration and write artifacts."""
    if not isinstance(config, AppConfig):
        config = load_config(config)

    cal_path = config.evaluation["calibration_path"]
    items = load_calibration_questions(cal_path)
    questions_path = config.evaluation["questions_path"]
    ensure_calibration_disjoint_from_evaluation(items, questions_path)

    observations = collect_calibration_observations(
        config,
        items,
        offline=offline,
        run_verifier=run_verifier,
    )
    choice = choose_threshold(
        observations,
        use_verifier=run_verifier,
        minimum_supported_chunks=int(config.support.get("minimum_supported_chunks", 1)),
        min_answerable_rate=0.8,
    )
    layer_a_only = choose_threshold(
        observations,
        use_verifier=False,
        minimum_supported_chunks=int(config.support.get("minimum_supported_chunks", 1)),
        min_answerable_rate=0.8,
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "calibration_path": str(cal_path),
        "item_count": len(items),
        "answerable_count": sum(1 for i in items if i.expected == "answerable"),
        "unsupported_count": sum(1 for i in items if i.expected == "unsupported"),
        "run_verifier": run_verifier,
        "selected_threshold": choice["selected"]["threshold"],
        "selected_metrics": choice["selected"],
        "layer_a_only_selected": layer_a_only["selected"],
        "score_summary": {
            "answerable_top_scores": [
                o.top_score for o in observations if o.expected == "answerable"
            ],
            "unsupported_top_scores": [
                o.top_score for o in observations if o.expected == "unsupported"
            ],
        },
        "observations": [asdict(o) for o in observations],
        "notes": (
            "Calibration used a dedicated set disjoint from the evaluation suite. "
            "Threshold freezes Layer A; Layer B verifier remains required when "
            "use_local_verifier=true."
        ),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out / "observations.jsonl").write_text(
        "\n".join(json.dumps(asdict(o), ensure_ascii=False) for o in observations) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "Selected top_score_threshold=%.3f (answerable_rate=%.2f unsupported_refusal=%.2f)",
        summary["selected_threshold"],
        choice["selected"]["answerable_rate"],
        choice["selected"]["unsupported_refusal_rate"],
    )
    return summary
