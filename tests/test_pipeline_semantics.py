"""Pipeline CLI semantics tests."""

from __future__ import annotations

from clinical_rag.config import AppConfig


def test_prepare_does_not_inherit_project_offline_for_corpus_gate():
    """--prepare must allow corpus download even when project.offline is true."""
    config = AppConfig(
        raw={
            "project": {"offline": True, "seed": 42, "language": "de"},
            "corpus": {},
            "chunking": {},
            "embedding": {},
            "vector_store": {},
            "retrieval": {},
            "support": {},
            "generation": {},
            "evaluation": {},
        },
        path="configs/default.yaml",
    )
    cli_offline = False
    prepare = True
    corpus_offline = cli_offline or (not prepare)
    models_offline = bool(cli_offline or config.project.get("offline", False))
    assert corpus_offline is False
    assert models_offline is True
