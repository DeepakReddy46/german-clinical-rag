"""Smoke checks: one supported and one unsupported sample query."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clinical_rag.pipeline import answer_question

# Paraphrases / OOD samples — not copies of the fixed evaluation-suite wording.
SUPPORTED_SAMPLE = (
    "Wie oft sollen Frauen zwischen 20 und 34 Jahren im organisierten Programm "
    "zytologisch untersucht werden?"
)
UNSUPPORTED_SAMPLE = "Welche Insulintherapie ist first-line bei Typ-2-Diabetes mellitus?"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Support/generation smoke checks")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    supported = answer_question(SUPPORTED_SAMPLE, args.config, offline=args.offline)
    unsupported = answer_question(UNSUPPORTED_SAMPLE, args.config, offline=args.offline)

    report = {
        "supported_sample": {
            "status": supported.status,
            "has_citations": bool(supported.citations),
            "answer_preview": supported.answer_de[:240],
            "latency_ms": supported.latency_ms,
        },
        "unsupported_sample": {
            "status": unsupported.status,
            "answer_preview": unsupported.answer_de[:240],
            "refusal_reason": unsupported.refusal_reason,
            "latency_ms": unsupported.latency_ms,
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))

    ok_supported = supported.status == "answered" and bool(supported.citations)
    ok_unsupported = unsupported.status == "refused" and (
        "nicht beantwortet" in unsupported.answer_de
    )
    if not ok_supported:
        print(
            "FAIL: supported sample query was not answered with citations",
            file=sys.stderr,
        )
    if not ok_unsupported:
        print("FAIL: unsupported sample query was not refused", file=sys.stderr)
    return 0 if ok_supported and ok_unsupported else 1


if __name__ == "__main__":
    sys.exit(main())
