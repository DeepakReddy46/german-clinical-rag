"""End-to-end ingest and answer pipeline orchestration."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from clinical_rag.chunking import (
    CHUNKING_VERSION,
    build_chunks,
    chunk_stats,
    format_passage_for_embedding,
    get_token_counter,
)
from clinical_rag.config import AppConfig, load_config
from clinical_rag.corpus import ensure_corpus_assets, load_manifest
from clinical_rag.embeddings import embed_texts, get_embedding_model, unload_embedding_model
from clinical_rag.models import AnswerResult, Chunk, NormalizedPage, RetrievedChunk
from clinical_rag.normalization import NORMALIZATION_VERSION, normalize_pages
from clinical_rag.pdf_extraction import (
    EXTRACTION_VERSION,
    extract_pages,
    extraction_quality_report,
)
from clinical_rag.vector_store import build_index, load_fingerprint, search

logger = logging.getLogger(__name__)


def apply_offline_env(offline: bool) -> None:
    """Propagate offline mode into Hugging Face hub/transformers env vars."""
    if not offline:
        return
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"


def resolve_embedding_revision(
    model_name: str,
    *,
    device: str = "auto",
    local_files_only: bool = False,
) -> str:
    """Resolve an immutable-ish embedding identity (prefer local snapshot SHA)."""
    try:
        from huggingface_hub import hf_hub_download

        config_path = Path(
            hf_hub_download(
                repo_id=model_name,
                filename="config.json",
                local_files_only=local_files_only,
            )
        )
        parts = config_path.parts
        if "snapshots" in parts:
            sha = parts[parts.index("snapshots") + 1]
            return f"{model_name}@{sha}"
    except Exception as exc:  # pragma: no cover - defensive fingerprint fallback
        logger.warning("Could not resolve embedding snapshot SHA: %s", exc)

    try:
        model = get_embedding_model(
            model_name=model_name,
            device=device,
            local_files_only=local_files_only,
        )
        for attr in ("revision", "model_name_or_path"):
            value = getattr(model, attr, None)
            if value:
                return str(value)
    except Exception as exc:  # pragma: no cover - defensive fingerprint fallback
        logger.warning("Could not resolve embedding revision from model: %s", exc)
    return model_name


def build_index_fingerprint(
    config: AppConfig,
    *,
    corpus_sha256: str,
    chunk_count: int,
    vector_size: int,
    embedding_revision: str,
) -> dict[str, Any]:
    return {
        "corpus_sha256": corpus_sha256,
        "extraction_version": EXTRACTION_VERSION,
        "normalization_version": NORMALIZATION_VERSION,
        "chunking_version": CHUNKING_VERSION,
        "chunking": {
            "target_tokens": config.chunking["target_tokens"],
            "overlap_tokens": config.chunking["overlap_tokens"],
            "min_tokens": config.chunking["min_tokens"],
            "max_tokens": config.chunking["max_tokens"],
            "model_max_tokens": config.chunking.get("model_max_tokens", 512),
            "include_section_in_embedding": config.chunking.get(
                "include_section_in_embedding", True
            ),
        },
        "embedding_model": config.embedding["model_name"],
        "embedding_revision": embedding_revision,
        "collection": config.vector_store["collection"],
        "vector_size": vector_size,
        "chunk_count": chunk_count,
    }


def write_extraction_artifacts(
    *,
    artifacts_dir: str | Path,
    pages: list[NormalizedPage],
    chunks: list[Chunk],
    quality: dict[str, Any],
    config: AppConfig,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Write the single canonical extraction artifact set (pages/chunks/summary)."""
    out = Path(artifacts_dir)
    out.mkdir(parents=True, exist_ok=True)
    embedding_model = model_name or config.embedding["model_name"]
    stats = chunk_stats(chunks, model_name=embedding_model)

    quality_path = out / "quality_report.json"
    pages_path = out / "pages.jsonl"
    chunks_path = out / "chunks.jsonl"
    summary_path = out / "summary.json"

    quality_path.write_text(
        json.dumps(quality, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with pages_path.open("w", encoding="utf-8") as handle:
        for page in pages:
            handle.write(json.dumps(asdict(page), ensure_ascii=False) + "\n")
    with chunks_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

    summary = {
        "document_id": config.corpus["document_id"],
        "registry_number": config.corpus["registry_number"],
        "extraction_version": EXTRACTION_VERSION,
        "normalization_version": NORMALIZATION_VERSION,
        "chunking_version": CHUNKING_VERSION,
        "quality": quality,
        "chunk_stats": stats,
        "chunk_count": len(chunks),
        "sample_chunks": [asdict(chunk) for chunk in chunks[:3]],
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def prepare_chunks(
    config: AppConfig,
    *,
    write_artifacts: bool = True,
    artifacts_dir: str | Path = "artifacts/extraction",
    local_files_only: bool = False,
) -> tuple[list[Chunk], dict[str, Any]]:
    """Extract, normalize, and chunk the configured corpus PDF."""
    # Ensure the E5 tokenizer respects offline mode when counting tokens.
    get_token_counter(
        config.embedding["model_name"],
        local_files_only=local_files_only,
    )
    pages = extract_pages(config)
    quality = extraction_quality_report(pages)
    normalized = normalize_pages(pages)
    chunks = build_chunks(normalized, config)

    if write_artifacts:
        summary = write_extraction_artifacts(
            artifacts_dir=artifacts_dir,
            pages=normalized,
            chunks=chunks,
            quality=quality,
            config=config,
            model_name=config.embedding["model_name"],
        )
    else:
        summary = {
            "document_id": config.corpus["document_id"],
            "registry_number": config.corpus["registry_number"],
            "extraction_version": EXTRACTION_VERSION,
            "normalization_version": NORMALIZATION_VERSION,
            "chunking_version": CHUNKING_VERSION,
            "quality": quality,
            "chunk_count": len(chunks),
            "chunk_stats": chunk_stats(chunks, model_name=config.embedding["model_name"]),
        }
    return chunks, summary


def embed_chunks(chunks: list[Chunk], config: AppConfig, *, local_files_only: bool = False):
    """Embed contextualized passages with E5 prefixes."""
    include_section = bool(config.chunking.get("include_section_in_embedding", True))
    passages = [
        format_passage_for_embedding(chunk, include_section=include_section) for chunk in chunks
    ]
    vectors = embed_texts(
        passages,
        kind="passage",
        model_name=config.embedding["model_name"],
        device=config.embedding.get("device", "auto"),
        batch_size=int(config.embedding.get("batch_size", 32)),
        normalize=bool(config.embedding.get("normalize", True)),
        local_files_only=local_files_only,
    )
    if vectors.shape[0] != len(chunks):
        raise RuntimeError("Embedding count does not match chunk count")
    return vectors


def expected_fingerprint_from_config(
    config: AppConfig,
    *,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Build the fingerprint expected for the current config + corpus manifest."""
    manifest = load_manifest()
    embedding_revision = resolve_embedding_revision(
        config.embedding["model_name"],
        device=config.embedding.get("device", "auto"),
        local_files_only=local_files_only,
    )
    current = load_fingerprint(config.vector_store["path"])
    vector_size = int(current["vector_size"]) if current and "vector_size" in current else 768
    chunk_count = int(current["chunk_count"]) if current and "chunk_count" in current else -1
    return build_index_fingerprint(
        config,
        corpus_sha256=str(manifest["sha256"]),
        chunk_count=chunk_count,
        vector_size=vector_size,
        embedding_revision=embedding_revision,
    )


def run_index_pipeline(
    config: AppConfig | str | Path = "configs/default.yaml",
    *,
    prepare: bool = False,
    offline: bool = False,
    force_reindex: bool = True,
) -> dict[str, Any]:
    """Download (optional) → extract/chunk → embed → Qdrant local index.

    CLI semantics:
    - ``--prepare`` may download the public PDF unless ``--offline`` is set.
    - ``project.offline`` only affects local model loading defaults, not PDF download.
    - ``--offline`` blocks all network access (PDF + models).
    """
    if not isinstance(config, AppConfig):
        config = load_config(config)

    cli_offline = bool(offline)
    models_offline = bool(cli_offline or config.project.get("offline", False))
    apply_offline_env(models_offline)
    local_files_only = models_offline

    # Corpus download is gated only by the explicit CLI --offline flag.
    corpus_offline = cli_offline or (not prepare)
    ensure_corpus_assets(config, force=False, offline=corpus_offline)

    manifest = load_manifest()
    chunks, extraction_summary = prepare_chunks(
        config,
        local_files_only=local_files_only,
    )
    logger.info("Prepared %d chunks for indexing", len(chunks))

    embedding_revision = resolve_embedding_revision(
        config.embedding["model_name"],
        device=config.embedding.get("device", "auto"),
        local_files_only=local_files_only,
    )
    vectors = embed_chunks(chunks, config, local_files_only=local_files_only)
    fingerprint = build_index_fingerprint(
        config,
        corpus_sha256=str(manifest["sha256"]),
        chunk_count=len(chunks),
        vector_size=int(vectors.shape[1]),
        embedding_revision=embedding_revision,
    )
    saved = build_index(
        chunks,
        vectors,
        store_path=config.vector_store["path"],
        collection_name=config.vector_store["collection"],
        fingerprint=fingerprint,
        recreate=force_reindex,
    )

    # Free VRAM before later retrieval/generation steps in the same process.
    unload_embedding_model()

    return {
        "fingerprint": saved,
        "extraction_summary": extraction_summary,
        "manifest": {
            "document_id": manifest.get("document_id"),
            "registry_number": manifest.get("registry_number"),
            "sha256": manifest.get("sha256"),
            "page_count": manifest.get("page_count"),
        },
    }


def probe_search(
    query: str,
    config: AppConfig | str | Path = "configs/default.yaml",
    *,
    limit: int = 5,
    offline: bool | None = None,
) -> list[dict[str, Any]]:
    """Convenience probe for post-index retrieval sanity checks."""
    if not isinstance(config, AppConfig):
        config = load_config(config)
    if offline is None:
        offline = bool(config.project.get("offline", False))
    apply_offline_env(bool(offline))
    local_files_only = bool(offline)

    expected = expected_fingerprint_from_config(
        config,
        local_files_only=local_files_only,
    )
    query_vector = embed_texts(
        [query],
        kind="query",
        model_name=config.embedding["model_name"],
        device=config.embedding.get("device", "auto"),
        batch_size=1,
        normalize=bool(config.embedding.get("normalize", True)),
        local_files_only=local_files_only,
    )[0]
    hits = search(
        query_vector,
        store_path=config.vector_store["path"],
        collection_name=config.vector_store["collection"],
        limit=limit,
        expected_fingerprint=expected,
        enforce_fingerprint=True,
    )
    unload_embedding_model()
    return [
        {
            "rank": hit.rank,
            "score": hit.dense_score,
            "chunk_id": hit.chunk.chunk_id,
            "page_start": hit.chunk.page_start,
            "page_end": hit.chunk.page_end,
            "section_title": hit.chunk.section_title,
            "text_preview": hit.chunk.text[:240].replace("\n", " "),
        }
        for hit in hits
    ]


def answer_from_hits(
    question: str,
    hits: Sequence[RetrievedChunk],
    config: AppConfig | str | Path = "configs/default.yaml",
    *,
    question_id: int | None = None,
    offline: bool | None = None,
    unload_models: bool = True,
    started_at: float | None = None,
) -> AnswerResult:
    """
    Support gate → grounded generate → cite using precomputed retrieval hits.

    Used by single-question answering and by the batch evaluator so the
    generator can stay warm across questions on limited VRAM.
    """
    import time

    from clinical_rag.citations import validate_citations
    from clinical_rag.embeddings import unload_embedding_model
    from clinical_rag.generation import generate_answer, unload_generator
    from clinical_rag.support import DEFAULT_REFUSAL_TEXT, assess_support

    if not isinstance(config, AppConfig):
        config = load_config(config)
    if offline is None:
        offline = bool(config.project.get("offline", False))
    apply_offline_env(bool(offline))
    local_files_only = bool(offline)

    started = started_at if started_at is not None else time.perf_counter()
    refusal_text = str(config.support.get("refusal_text") or DEFAULT_REFUSAL_TEXT)
    registry_number = str(config.corpus.get("registry_number") or "015-027OL")

    try:
        threshold = config.support.get("top_score_threshold")
        if threshold is not None:
            threshold = float(threshold)

        decision = assess_support(
            question,
            hits,
            top_score_threshold=threshold,
            minimum_supported_chunks=int(config.support.get("minimum_supported_chunks", 1)),
            use_local_verifier=bool(config.support.get("use_local_verifier", True)),
            refusal_text=refusal_text,
            verifier_model_name=config.generation["model_name"],
            verifier_device=config.generation.get("device", "auto"),
            local_files_only=local_files_only,
        )

        latency_ms = int((time.perf_counter() - started) * 1000)
        if not decision.supported:
            return AnswerResult(
                question_id=question_id,
                question=question,
                status="refused",
                answer_de=refusal_text,
                citations=[],
                retrieved_chunks=list(hits),
                support_score=decision.signals.top_score,
                refusal_reason=decision.reason,
                latency_ms=latency_ms,
            )

        # Prefer verifier-selected passages so generation never invents from weak neighbors.
        generation_hits = list(hits)
        if decision.verifier and decision.verifier.supporting_chunk_ids:
            allowed = set(decision.verifier.supporting_chunk_ids)
            filtered = [hit for hit in hits if hit.chunk.chunk_id in allowed]
            if filtered:
                generation_hits = filtered

        generated = generate_answer(
            question,
            generation_hits,
            model_name=config.generation["model_name"],
            device=config.generation.get("device", "auto"),
            max_new_tokens=int(config.generation.get("max_new_tokens", 256)),
            do_sample=bool(config.generation.get("do_sample", False)),
            temperature=float(config.generation.get("temperature", 0.0)),
            local_files_only=local_files_only,
            refusal_text=refusal_text,
        )

        if generated.status != "answered":
            latency_ms = int((time.perf_counter() - started) * 1000)
            return AnswerResult(
                question_id=question_id,
                question=question,
                status="refused",
                answer_de=refusal_text,
                citations=[],
                retrieved_chunks=list(hits),
                support_score=decision.signals.top_score,
                refusal_reason=generated.reason or decision.reason,
                latency_ms=latency_ms,
            )

        citation_check = validate_citations(
            generated.cited_chunk_ids,
            hits,
            registry_number=registry_number,
            require_at_least_one=True,
        )
        latency_ms = int((time.perf_counter() - started) * 1000)
        if not citation_check.valid:
            return AnswerResult(
                question_id=question_id,
                question=question,
                status="refused",
                answer_de=refusal_text,
                citations=[],
                retrieved_chunks=list(hits),
                support_score=decision.signals.top_score,
                refusal_reason=citation_check.reason,
                latency_ms=latency_ms,
            )

        citations = [
            {
                "chunk_id": citation.chunk_id,
                "page_start": citation.page_start,
                "page_end": citation.page_end,
                "section_title": citation.section_title,
                "formatted": citation.formatted,
            }
            for citation in citation_check.citations
        ]
        answer_with_sources = generated.answer_de
        if citations:
            answer_with_sources = f"{generated.answer_de}\n\n" + "\n".join(
                item["formatted"] for item in citations
            )

        return AnswerResult(
            question_id=question_id,
            question=question,
            status="answered",
            answer_de=answer_with_sources,
            citations=citations,
            retrieved_chunks=list(hits),
            support_score=decision.signals.top_score,
            refusal_reason=None,
            latency_ms=latency_ms,
        )
    except Exception as exc:
        logger.exception("answer_from_hits failed")
        latency_ms = int((time.perf_counter() - started) * 1000)
        return AnswerResult(
            question_id=question_id,
            question=question,
            status="error",
            answer_de=refusal_text,
            citations=[],
            retrieved_chunks=list(hits),
            support_score=None,
            refusal_reason=str(exc),
            latency_ms=latency_ms,
        )
    finally:
        if unload_models:
            unload_embedding_model()
            unload_generator()


def answer_question(
    question: str,
    config: AppConfig | str | Path = "configs/default.yaml",
    *,
    question_id: int | None = None,
    offline: bool | None = None,
    unload_models: bool = True,
) -> AnswerResult:
    """
    Retrieve → support gate → grounded generate → cite.

    The generator only ever sees retrieved passages. Refusal never special-cases
    question IDs or question strings.
    """
    import time

    from clinical_rag.embeddings import unload_embedding_model
    from clinical_rag.retrieval import retrieve

    if not isinstance(config, AppConfig):
        config = load_config(config)
    if offline is None:
        offline = bool(config.project.get("offline", False))
    apply_offline_env(bool(offline))

    started = time.perf_counter()
    hits = retrieve(
        question,
        config,
        offline=offline,
        unload_model=True,
    )
    # Free embedding VRAM before loading the generator/verifier.
    unload_embedding_model()
    return answer_from_hits(
        question,
        hits,
        config,
        question_id=question_id,
        offline=offline,
        unload_models=unload_models,
        started_at=started,
    )
