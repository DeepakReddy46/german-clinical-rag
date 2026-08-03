"""Evidence-support gate and refusal decisions."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from clinical_rag.models import RetrievedChunk

logger = logging.getLogger(__name__)

DEFAULT_REFUSAL_TEXT = (
    "Diese Frage kann anhand der vorliegenden Leitlinie nicht beantwortet werden."
)

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


@dataclass(frozen=True)
class SupportSignals:
    """Layer A retrieval-confidence signals."""

    top_score: float | None
    score_margin: float | None
    chunks_above_threshold: int
    threshold: float | None
    retrieval_confidence_pass: bool
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VerifierResult:
    """Layer B local evidence-verifier output."""

    supported: bool
    supporting_chunk_ids: tuple[str, ...]
    reason: str
    raw_text: str = ""
    parse_ok: bool = True


@dataclass(frozen=True)
class SupportDecision:
    """Final support-gate decision."""

    supported: bool
    refusal_text: str
    signals: SupportSignals
    verifier: VerifierResult | None
    reason: str


def compute_layer_a_signals(
    hits: Sequence[RetrievedChunk],
    *,
    top_score_threshold: float | None,
    minimum_supported_chunks: int = 1,
) -> SupportSignals:
    """
    Compute retrieval-confidence signals.

    When ``top_score_threshold`` is None (pre-calibration), Layer A only requires
    a non-empty finite-scored hit list. After calibration, the threshold and
    minimum count are enforced.
    """
    # Sort descending so hybrid/RRF hit order does not distort Layer-A signals.
    scores = sorted(
        (
            float(hit.dense_score)
            for hit in hits
            if hit.dense_score is not None and hit.dense_score == hit.dense_score
        ),
        reverse=True,
    )
    top_score = scores[0] if scores else None
    score_margin = None
    if len(scores) >= 2:
        score_margin = scores[0] - scores[1]

    if top_score_threshold is None:
        above = len(scores)
        confidence_pass = bool(hits) and top_score is not None
    else:
        above = sum(1 for score in scores if score >= float(top_score_threshold))
        confidence_pass = (
            top_score is not None
            and top_score >= float(top_score_threshold)
            and above >= max(1, int(minimum_supported_chunks))
        )

    return SupportSignals(
        top_score=top_score,
        score_margin=score_margin,
        chunks_above_threshold=above,
        threshold=top_score_threshold,
        retrieval_confidence_pass=confidence_pass,
        details={
            "hit_count": len(hits),
            "scored_hit_count": len(scores),
            "minimum_supported_chunks": int(minimum_supported_chunks),
        },
    )


def format_passages_for_prompt(hits: Sequence[RetrievedChunk]) -> str:
    """Render retrieved passages for verifier/generator prompts."""
    blocks: list[str] = []
    for hit in hits:
        chunk = hit.chunk
        page = (
            str(chunk.page_start)
            if chunk.page_start == chunk.page_end
            else f"{chunk.page_start}-{chunk.page_end}"
        )
        section = chunk.section_title or "Unbekannt"
        blocks.append(
            f"[CHUNK {chunk.chunk_id} | Seite {page} | Abschnitt {section}]\n{chunk.text}"
        )
    return "\n\n".join(blocks)


def build_verifier_messages(
    question: str,
    hits: Sequence[RetrievedChunk],
) -> list[dict[str, str]]:
    allowed_ids = ", ".join(hit.chunk.chunk_id for hit in hits) or "(keine)"
    system = (
        "Du bist ein strenger Evidenz-Prüfer für eine deutsche medizinische Leitlinie.\n"
        "Entscheide ausschließlich anhand der bereitgestellten Passagen, ob die Frage "
        "explizit beantwortet werden kann.\n"
        "Regeln:\n"
        "1. Kein externes Wissen.\n"
        "2. Nur Chunk-IDs aus der erlaubten Liste verwenden.\n"
        "3. Antworte nur mit einem JSON-Objekt."
    )
    user = (
        f"Frage:\n{question}\n\n"
        f"Erlaubte Chunk-IDs: {allowed_ids}\n\n"
        f"Leitlinienpassagen:\n{format_passages_for_prompt(hits)}\n\n"
        "Gib genau dieses JSON zurück:\n"
        "{\n"
        '  "supported": true|false,\n'
        '  "supporting_chunk_ids": ["..."],\n'
        '  "reason": "..."\n'
        "}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None
    # Strip common markdown fences before parsing.
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    match = _JSON_OBJECT_RE.search(text)
    if not match:
        return None
    candidate = match.group(0)
    # Repair lightly truncated trailing quotes/braces when possible.
    for attempt in (candidate, candidate + "}", candidate + '"}', candidate + '"]}'):
        try:
            data = json.loads(attempt)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    return None


def parse_verifier_output(
    text: str,
    *,
    allowed_chunk_ids: set[str],
) -> VerifierResult:
    """Parse and sanitize Layer-B verifier JSON."""
    data = _extract_json_object(text)
    if data is None:
        return VerifierResult(
            supported=False,
            supporting_chunk_ids=(),
            reason="Verifier-Ausgabe war kein gültiges JSON.",
            raw_text=text,
            parse_ok=False,
        )

    raw_ids = data.get("supporting_chunk_ids") or []
    if not isinstance(raw_ids, list):
        raw_ids = []
    cleaned_ids = tuple(str(chunk_id) for chunk_id in raw_ids if str(chunk_id) in allowed_chunk_ids)
    supported = bool(data.get("supported")) and bool(cleaned_ids)
    reason = str(data.get("reason") or "").strip() or (
        "Die Passagen behandeln die angefragte Information nicht."
        if not supported
        else "Die Passagen stützen die Frage."
    )
    return VerifierResult(
        supported=supported,
        supporting_chunk_ids=cleaned_ids,
        reason=reason,
        raw_text=text,
        parse_ok=True,
    )


def run_local_verifier(
    question: str,
    hits: Sequence[RetrievedChunk],
    *,
    model_name: str,
    device: str = "auto",
    local_files_only: bool = False,
    max_new_tokens: int = 192,
) -> VerifierResult:
    """Ask the local instruct model whether retrieved passages support the question."""
    from clinical_rag.generation import chat_generate

    if not hits:
        return VerifierResult(
            supported=False,
            supporting_chunk_ids=(),
            reason="Keine Passagen abgerufen.",
            parse_ok=True,
        )

    allowed = {hit.chunk.chunk_id for hit in hits}
    messages = build_verifier_messages(question, hits)
    text = chat_generate(
        messages,
        model_name=model_name,
        device=device,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=0.0,
        local_files_only=local_files_only,
    )
    result = parse_verifier_output(text, allowed_chunk_ids=allowed)
    if result.parse_ok:
        return result

    # One correction retry on malformed JSON.
    retry_messages = messages + [
        {"role": "assistant", "content": text},
        {
            "role": "user",
            "content": (
                "Die vorherige Antwort war kein gültiges JSON. "
                "Antworte erneut nur mit dem geforderten JSON-Objekt."
            ),
        },
    ]
    retry_text = chat_generate(
        retry_messages,
        model_name=model_name,
        device=device,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=0.0,
        local_files_only=local_files_only,
    )
    return parse_verifier_output(retry_text, allowed_chunk_ids=allowed)


def assess_support(
    question: str,
    hits: Sequence[RetrievedChunk],
    *,
    top_score_threshold: float | None = None,
    minimum_supported_chunks: int = 1,
    use_local_verifier: bool = True,
    refusal_text: str = DEFAULT_REFUSAL_TEXT,
    verifier_model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    verifier_device: str = "auto",
    local_files_only: bool = False,
) -> SupportDecision:
    """
    Two-layer support gate.

    Answer only when Layer A confidence passes AND (if enabled) Layer B
    verifier reports supported=true. Never special-cases question IDs/strings.
    """
    signals = compute_layer_a_signals(
        hits,
        top_score_threshold=top_score_threshold,
        minimum_supported_chunks=minimum_supported_chunks,
    )
    verifier: VerifierResult | None = None

    if not signals.retrieval_confidence_pass:
        return SupportDecision(
            supported=False,
            refusal_text=refusal_text,
            signals=signals,
            verifier=None,
            reason="Layer-A Retrieval-Konfidenz nicht ausreichend.",
        )

    if use_local_verifier:
        verifier = run_local_verifier(
            question,
            hits,
            model_name=verifier_model_name,
            device=verifier_device,
            local_files_only=local_files_only,
        )
        if not verifier.supported:
            return SupportDecision(
                supported=False,
                refusal_text=refusal_text,
                signals=signals,
                verifier=verifier,
                reason=verifier.reason or "Layer-B Verifier: nicht gestützt.",
            )
        if len(verifier.supporting_chunk_ids) < max(1, int(minimum_supported_chunks)):
            return SupportDecision(
                supported=False,
                refusal_text=refusal_text,
                signals=signals,
                verifier=verifier,
                reason="Zu wenige unterstützende Chunks laut Verifier.",
            )

    return SupportDecision(
        supported=True,
        refusal_text=refusal_text,
        signals=signals,
        verifier=verifier,
        reason="Layer A und Layer B stützen eine Antwort.",
    )
