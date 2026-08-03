"""Corpus download and provenance unit tests."""

from __future__ import annotations

import json
from pathlib import Path

import fitz
import pytest

from clinical_rag.config import load_config
from clinical_rag.corpus import build_manifest, ensure_corpus_assets, sha256_file, write_manifest


def _write_tiny_pdf(path: Path, pages: int = 2) -> None:
    doc = fitz.open()
    for index in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"Testseite {index + 1}")
    doc.save(path)
    doc.close()


def test_sha256_file_is_stable(tmp_path: Path):
    path = tmp_path / "sample.bin"
    path.write_bytes(b"clinical-rag-provenance")
    assert sha256_file(path) == sha256_file(path)
    assert len(sha256_file(path)) == 64


def test_ensure_corpus_assets_offline_uses_existing_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    root = Path.cwd()
    config = load_config(root / "configs" / "default.yaml")

    pdf_path = tmp_path / "awmf_015_027ol.pdf"
    manifest_path = tmp_path / "corpus.json"
    _write_tiny_pdf(pdf_path, pages=3)

    # Use a temp PDF path without mutating the shared AppConfig instance.
    raw = dict(config.raw)
    raw["corpus"] = dict(raw["corpus"])
    raw["corpus"]["local_path"] = str(pdf_path)
    from clinical_rag.config import AppConfig

    temp_config = AppConfig(raw=raw, path=config.path)

    def _fail_download(*_args, **_kwargs):
        raise AssertionError("download must not be called in offline mode")

    monkeypatch.setattr("clinical_rag.corpus._download_pdf", _fail_download)

    manifest = ensure_corpus_assets(
        temp_config,
        force=False,
        offline=True,
        manifest_path=manifest_path,
    )
    assert manifest["page_count"] == 3
    assert manifest["registry_number"] == "015-027OL"
    assert manifest_path.exists()
    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert saved["sha256"] == sha256_file(pdf_path)


def test_build_and_write_manifest_roundtrip(tmp_path: Path):
    config = load_config("configs/default.yaml")
    pdf_path = tmp_path / "doc.pdf"
    _write_tiny_pdf(pdf_path, pages=1)
    manifest = build_manifest(
        config=config, pdf_path=pdf_path, downloaded_at_utc="2026-01-01T00:00:00+00:00"
    )
    out = write_manifest(manifest, tmp_path / "corpus.json")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["document_id"] == "awmf-015-027ol"
    assert loaded["page_count"] == 1
    assert loaded["byte_size"] > 0
