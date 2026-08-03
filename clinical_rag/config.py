"""Configuration loading for clinical_rag."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class AppConfig:
    """Typed wrapper around configs/default.yaml."""

    raw: dict[str, Any]
    path: Path

    @property
    def project(self) -> dict[str, Any]:
        return self.raw["project"]

    @property
    def corpus(self) -> dict[str, Any]:
        return self.raw["corpus"]

    @property
    def chunking(self) -> dict[str, Any]:
        return self.raw["chunking"]

    @property
    def embedding(self) -> dict[str, Any]:
        return self.raw["embedding"]

    @property
    def vector_store(self) -> dict[str, Any]:
        return self.raw["vector_store"]

    @property
    def retrieval(self) -> dict[str, Any]:
        return self.raw["retrieval"]

    @property
    def support(self) -> dict[str, Any]:
        return self.raw["support"]

    @property
    def generation(self) -> dict[str, Any]:
        return self.raw["generation"]

    @property
    def evaluation(self) -> dict[str, Any]:
        return self.raw["evaluation"]


def load_config(path: str | Path) -> AppConfig:
    """Load YAML configuration from disk."""
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"Config must be a mapping: {config_path}")
    return AppConfig(raw=data, path=config_path)
