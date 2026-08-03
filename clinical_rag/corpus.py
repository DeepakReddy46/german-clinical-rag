"""Corpus download and provenance helpers."""

from __future__ import annotations

import hashlib
import json
import logging
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import fitz

from clinical_rag.config import AppConfig, load_config

logger = logging.getLogger(__name__)

DEFAULT_MANIFEST_PATH = Path("artifacts/manifests/corpus.json")
USER_AGENT = "german-clinical-rag/0.1 (+local evaluation; public guideline download)"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA256 hex digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def pdf_page_count(path: Path) -> int:
    """Return the number of pages in a local PDF."""
    with fitz.open(path) as document:
        return int(document.page_count)


def _download_pdf(url: str, destination: Path, timeout_s: int = 120) -> None:
    """Download a PDF to destination, writing via a temporary file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_suffix(destination.suffix + ".partial")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            status = getattr(response, "status", None) or response.getcode()
            if int(status) != 200:
                raise RuntimeError(f"Unexpected HTTP status {status} for {url}")
            content_type = (response.headers.get("Content-Type") or "").lower()
            if content_type and "pdf" not in content_type and "octet-stream" not in content_type:
                logger.warning("Unexpected Content-Type for PDF download: %s", content_type)
            with temp_path.open("wb") as handle:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
    except urllib.error.HTTPError as exc:
        if temp_path.exists():
            temp_path.unlink()
        raise RuntimeError(f"HTTP {exc.code} downloading {url}") from exc
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise

    if temp_path.stat().st_size <= 0:
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded empty file from {url}")

    temp_path.replace(destination)


def build_manifest(
    *,
    config: AppConfig,
    pdf_path: Path,
    downloaded_at_utc: str | None = None,
) -> dict[str, Any]:
    """Build the provenance manifest for the local PDF."""
    corpus = config.corpus
    return {
        "document_id": corpus["document_id"],
        "title": corpus["title"],
        "registry_number": corpus["registry_number"],
        "source_url": corpus["source_url"],
        "local_path": str(pdf_path).replace("\\", "/"),
        "sha256": sha256_file(pdf_path),
        "byte_size": pdf_path.stat().st_size,
        "page_count": pdf_page_count(pdf_path),
        "downloaded_at_utc": downloaded_at_utc
        or datetime.now(UTC).replace(microsecond=0).isoformat(),
    }


def write_manifest(manifest: dict[str, Any], path: Path = DEFAULT_MANIFEST_PATH) -> Path:
    """Persist manifest JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load_manifest(path: Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    """Load an existing corpus manifest."""
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"Manifest must be a JSON object: {path}")
    return data


def ensure_corpus_assets(
    config: AppConfig | str | Path = "configs/default.yaml",
    *,
    force: bool = False,
    offline: bool = False,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> dict[str, Any]:
    """
    Ensure the guideline PDF and provenance manifest exist.

    Downloads only when the PDF is missing or ``force`` is True.
    In offline mode, never downloads; raises if the PDF is absent.
    """
    if not isinstance(config, AppConfig):
        config = load_config(config)

    pdf_path = Path(config.corpus["local_path"])
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    downloaded = False
    if force or not pdf_path.exists():
        if offline:
            raise FileNotFoundError(
                f"Offline mode: required PDF missing at {pdf_path}. "
                "Run without --offline after downloading assets."
            )
        logger.info("Downloading corpus PDF from %s", config.corpus["source_url"])
        _download_pdf(config.corpus["source_url"], pdf_path)
        downloaded = True
    else:
        logger.info("Using existing corpus PDF at %s", pdf_path)

    downloaded_at: str | None = None
    if not downloaded and manifest_path.exists():
        try:
            existing = load_manifest(manifest_path)
            downloaded_at = existing.get("downloaded_at_utc")
        except (OSError, json.JSONDecodeError, ValueError):
            downloaded_at = None

    if downloaded or downloaded_at is None:
        downloaded_at = datetime.now(UTC).replace(microsecond=0).isoformat()

    manifest = build_manifest(
        config=config,
        pdf_path=pdf_path,
        downloaded_at_utc=downloaded_at,
    )
    if manifest["page_count"] <= 0:
        raise RuntimeError(f"PDF reports zero pages: {pdf_path}")

    write_manifest(manifest, manifest_path)
    logger.info(
        "Corpus ready: registry=%s pages=%s sha256=%s",
        manifest["registry_number"],
        manifest["page_count"],
        manifest["sha256"][:12],
    )
    return manifest
