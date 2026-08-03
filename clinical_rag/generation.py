"""Local grounded answer generation."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from clinical_rag.embeddings import resolve_device
from clinical_rag.models import RetrievedChunk
from clinical_rag.support import DEFAULT_REFUSAL_TEXT, format_passages_for_prompt

logger = logging.getLogger(__name__)

_TOKENIZER: Any = None
_MODEL: Any = None
_MODEL_NAME: str | None = None
_DEVICE: str | None = None
_LOCAL_FILES_ONLY: bool | None = None

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

GROUNDED_SYSTEM_PROMPT = (
    "Du beantwortest Fragen ausschließlich anhand der bereitgestellten "
    "Leitlinienpassagen.\n\n"
    "Regeln:\n"
    "1. Verwende kein externes Wissen.\n"
    "2. Erfinde keine medizinischen Aussagen.\n"
    "3. Wenn die Passagen die Frage nicht ausreichend beantworten, antworte:\n"
    f'   "{DEFAULT_REFUSAL_TEXT}"\n'
    "4. Nenne nur die Chunk-IDs, die in den bereitgestellten Passagen vorkommen.\n"
    "5. Antworte kurz, präzise und auf Deutsch.\n"
    "6. Gib nur ein JSON-Objekt zurück."
)


@dataclass(frozen=True)
class GeneratedAnswer:
    status: str  # answered | refused | error
    answer_de: str
    cited_chunk_ids: tuple[str, ...]
    reason: str
    raw_text: str
    parse_ok: bool


def get_generator(
    model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    device: str = "auto",
    *,
    local_files_only: bool = False,
) -> tuple[Any, Any, str]:
    """Load and cache the local instruct model + tokenizer."""
    global _TOKENIZER, _MODEL, _MODEL_NAME, _DEVICE, _LOCAL_FILES_ONLY
    import os

    offline_env = (
        os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    )
    local_files_only = bool(local_files_only or offline_env)
    resolved = resolve_device(device)
    if (
        _MODEL is not None
        and _TOKENIZER is not None
        and _MODEL_NAME == model_name
        and _DEVICE == resolved
        and (_LOCAL_FILES_ONLY or not local_files_only)
    ):
        return _TOKENIZER, _MODEL, resolved

    unload_generator()
    dtype = torch.float16 if resolved == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    model.to(resolved)
    model.eval()
    _TOKENIZER = tokenizer
    _MODEL = model
    _MODEL_NAME = model_name
    _DEVICE = resolved
    _LOCAL_FILES_ONLY = local_files_only
    return tokenizer, model, resolved


def unload_generator() -> None:
    """Free generator GPU/CPU memory."""
    global _TOKENIZER, _MODEL, _MODEL_NAME, _DEVICE, _LOCAL_FILES_ONLY
    _TOKENIZER = None
    _MODEL = None
    _MODEL_NAME = None
    _DEVICE = None
    _LOCAL_FILES_ONLY = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def chat_generate(
    messages: Sequence[dict[str, str]],
    *,
    model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    device: str = "auto",
    max_new_tokens: int = 256,
    do_sample: bool = False,
    temperature: float = 0.0,
    local_files_only: bool = False,
) -> str:
    """Chat-template generation for verifier and grounded answers."""
    tokenizer, model, resolved = get_generator(
        model_name=model_name,
        device=device,
        local_files_only=local_files_only,
    )
    encoded = tokenizer.apply_chat_template(
        list(messages),
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
    )
    if torch.is_tensor(encoded):
        input_ids = encoded
    else:
        input_ids = encoded["input_ids"]
    input_ids = input_ids.to(resolved)

    generate_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        generate_kwargs["temperature"] = temperature

    with torch.inference_mode():
        output_ids = model.generate(input_ids, **generate_kwargs)

    generated = output_ids[0, input_ids.shape[-1] :]
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    if not text:
        raise RuntimeError("Generator returned an empty string")
    return text


def generate_text(
    prompt: str,
    *,
    model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    device: str = "auto",
    max_new_tokens: int = 64,
    do_sample: bool = False,
    temperature: float = 0.0,
    local_files_only: bool = False,
) -> str:
    """Deterministic local text generation for smoke tests and grounded answering."""
    messages = [
        {
            "role": "system",
            "content": "Du antwortest kurz und präzise auf Deutsch.",
        },
        {"role": "user", "content": prompt},
    ]
    return chat_generate(
        messages,
        model_name=model_name,
        device=device,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
        local_files_only=local_files_only,
    )


def smoke_generate(
    model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    device: str = "auto",
    *,
    local_files_only: bool = False,
) -> dict[str, object]:
    """Minimal generation smoke check."""
    text = generate_text(
        "Antworte mit genau einem kurzen deutschen Satz: Was ist Prävention?",
        model_name=model_name,
        device=device,
        max_new_tokens=48,
        do_sample=False,
        temperature=0.0,
        local_files_only=local_files_only,
    )
    return {
        "model_name": model_name,
        "device": resolve_device(device),
        "text": text,
        "non_empty": bool(text.strip()),
        "local_files_only": local_files_only,
    }


def build_answer_messages(
    question: str,
    hits: Sequence[RetrievedChunk],
) -> list[dict[str, str]]:
    allowed_ids = ", ".join(hit.chunk.chunk_id for hit in hits) or "(keine)"
    user = (
        f"Frage:\n{question}\n\n"
        f"Erlaubte Chunk-IDs: {allowed_ids}\n\n"
        f"Leitlinienpassagen:\n{format_passages_for_prompt(hits)}\n\n"
        "Gib ein strukturiertes Ergebnis zurück als JSON:\n"
        "{\n"
        '  "status": "answered" | "refused",\n'
        '  "answer_de": "...",\n'
        '  "cited_chunk_ids": ["..."],\n'
        '  "reason": "..."\n'
        "}"
    )
    return [
        {"role": "system", "content": GROUNDED_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def _extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    match = _JSON_OBJECT_RE.search(text)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def parse_generated_answer(
    text: str,
    *,
    allowed_chunk_ids: set[str],
    refusal_text: str = DEFAULT_REFUSAL_TEXT,
) -> GeneratedAnswer:
    """Parse structured generator JSON and sanitize cited IDs."""
    data = _extract_json_object(text)
    if data is None:
        return GeneratedAnswer(
            status="error",
            answer_de=refusal_text,
            cited_chunk_ids=(),
            reason="Generator-Ausgabe war kein gültiges JSON.",
            raw_text=text,
            parse_ok=False,
        )

    status = str(data.get("status") or "").strip().lower()
    if status not in {"answered", "refused"}:
        status = "refused"

    raw_ids = data.get("cited_chunk_ids") or []
    if not isinstance(raw_ids, list):
        raw_ids = []
    cited = tuple(str(chunk_id) for chunk_id in raw_ids if str(chunk_id) in allowed_chunk_ids)

    answer_de = str(data.get("answer_de") or "").strip()
    reason = str(data.get("reason") or "").strip()

    if status == "answered":
        if not answer_de or not cited:
            return GeneratedAnswer(
                status="refused",
                answer_de=refusal_text,
                cited_chunk_ids=(),
                reason=reason or "Antwort ohne gültige Belege.",
                raw_text=text,
                parse_ok=True,
            )
        return GeneratedAnswer(
            status="answered",
            answer_de=answer_de,
            cited_chunk_ids=cited,
            reason=reason or "Aus Passagen abgeleitet.",
            raw_text=text,
            parse_ok=True,
        )

    return GeneratedAnswer(
        status="refused",
        answer_de=refusal_text,
        cited_chunk_ids=(),
        reason=reason or "Passagen stützen die Frage nicht ausreichend.",
        raw_text=text,
        parse_ok=True,
    )


def generate_answer(
    question: str,
    hits: Sequence[RetrievedChunk],
    *,
    model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    device: str = "auto",
    max_new_tokens: int = 256,
    do_sample: bool = False,
    temperature: float = 0.0,
    local_files_only: bool = False,
    refusal_text: str = DEFAULT_REFUSAL_TEXT,
) -> GeneratedAnswer:
    """Generate a German answer from retrieved passages only."""
    if not hits:
        return GeneratedAnswer(
            status="refused",
            answer_de=refusal_text,
            cited_chunk_ids=(),
            reason="Keine Passagen für die Generierung bereitgestellt.",
            raw_text="",
            parse_ok=True,
        )

    allowed = {hit.chunk.chunk_id for hit in hits}
    messages = build_answer_messages(question, hits)
    text = chat_generate(
        messages,
        model_name=model_name,
        device=device,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
        local_files_only=local_files_only,
    )
    parsed = parse_generated_answer(
        text,
        allowed_chunk_ids=allowed,
        refusal_text=refusal_text,
    )
    if parsed.parse_ok:
        return parsed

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
    retried = parse_generated_answer(
        retry_text,
        allowed_chunk_ids=allowed,
        refusal_text=refusal_text,
    )
    if retried.parse_ok:
        return retried
    return GeneratedAnswer(
        status="refused",
        answer_de=refusal_text,
        cited_chunk_ids=(),
        reason="Generator lieferte erneut ungültiges JSON; konservative Verweigerung.",
        raw_text=retry_text,
        parse_ok=False,
    )
