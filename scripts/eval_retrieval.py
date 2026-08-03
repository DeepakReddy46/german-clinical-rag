"""Dense retrieval baseline Recall@3 / Recall@5 over Q1–9."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clinical_rag.config import load_config
from clinical_rag.evaluation import run_retrieval_evaluation
from clinical_rag.pipeline import apply_offline_env


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dense retrieval baseline evaluation")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--output-dir",
        default="results/dense_baseline",
        help="Directory for summary/debug artifacts (preserved baseline folder)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force offline HF / corpus mode",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    config = load_config(args.config)
    offline = bool(args.offline or config.project.get("offline", False))
    apply_offline_env(offline)
    summary = run_retrieval_evaluation(
        config,
        offline=offline,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary["metrics"], indent=2, ensure_ascii=False))
    print(f"Wrote {Path(args.output_dir) / 'summary.json'}")
    print(f"Wrote {Path(args.output_dir) / 'retrieval_debug.jsonl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
