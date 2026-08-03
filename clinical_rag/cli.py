"""Command-line entrypoint for indexing, answering, and evaluation."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict


def _add_config_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to YAML config (default: configs/default.yaml)",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinical_rag",
        description="Local German clinical-guideline RAG CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    index_parser = sub.add_parser("index", help="Build or refresh the local vector index")
    _add_config_arg(index_parser)
    index_parser.add_argument(
        "--prepare",
        action="store_true",
        help="Download corpus assets if missing before indexing",
    )
    index_parser.add_argument(
        "--offline",
        action="store_true",
        help="Require local PDF/manifest; do not download",
    )
    index_parser.add_argument(
        "--probe",
        default="Ko-Testung alle 3 Jahre",
        help="Optional German probe query after indexing (empty string to skip)",
    )

    answer_parser = sub.add_parser(
        "answer", help="Answer one German question with citations/refusal"
    )
    _add_config_arg(answer_parser)
    answer_parser.add_argument("question", help="German question text")
    answer_parser.add_argument(
        "--offline",
        action="store_true",
        help="Load models from local cache only",
    )

    eval_parser = sub.add_parser("evaluate", help="Run evaluation (full suite or retrieval-only)")
    _add_config_arg(eval_parser)
    eval_parser.add_argument(
        "--prepare",
        action="store_true",
        help="Download assets and build/validate the index before evaluation",
    )
    eval_parser.add_argument(
        "--offline",
        action="store_true",
        help="Fail if any required local asset is missing (no network downloads)",
    )
    eval_parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Run dense retrieval Recall@3/5 baseline only",
    )
    eval_parser.add_argument(
        "--output-dir",
        default="results/reproduction",
        help="Output directory for evaluation artifacts (default: results/reproduction)",
    )
    eval_parser.add_argument(
        "--judgments",
        default=None,
        help="Optional YAML with manual answer judgments for Q1–9",
    )
    eval_parser.add_argument(
        "--apply-judgments-only",
        action="store_true",
        help="Only merge judgments into an existing summary (no model run)",
    )
    eval_parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting a frozen baseline evaluation (dangerous)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    if args.command == "index":
        from clinical_rag.pipeline import probe_search, run_index_pipeline

        result = run_index_pipeline(
            args.config,
            prepare=args.prepare,
            offline=args.offline,
            force_reindex=True,
        )
        print(json.dumps(result["fingerprint"], indent=2, ensure_ascii=False))
        if args.probe:
            hits = probe_search(
                args.probe,
                args.config,
                limit=5,
                offline=args.offline,
            )
            print(json.dumps({"probe": args.probe, "hits": hits}, indent=2, ensure_ascii=False))
        return 0

    if args.command == "answer":
        from clinical_rag.pipeline import answer_question

        result = answer_question(
            args.question,
            args.config,
            offline=args.offline,
        )
        payload = asdict(result)
        # Retrieved chunk texts can be large; keep a compact CLI view.
        payload["retrieved_chunks"] = [
            {
                "rank": hit.rank,
                "chunk_id": hit.chunk.chunk_id,
                "dense_score": hit.dense_score,
                "page_start": hit.chunk.page_start,
                "page_end": hit.chunk.page_end,
                "section_title": hit.chunk.section_title,
            }
            for hit in result.retrieved_chunks
        ]
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0 if result.status != "error" else 1

    if args.command == "evaluate":
        from clinical_rag.evaluation import (
            apply_manual_judgments_to_summary,
            run_evaluation,
            run_retrieval_evaluation,
        )

        if args.apply_judgments_only:
            if not args.judgments:
                parser.error("--apply-judgments-only requires --judgments")
            summary = apply_manual_judgments_to_summary(args.output_dir, args.judgments)
            print(json.dumps(summary["metrics"], indent=2, ensure_ascii=False))
            return 0

        if args.prepare:
            from clinical_rag.pipeline import run_index_pipeline

            run_index_pipeline(
                args.config,
                prepare=True,
                offline=args.offline,
                force_reindex=False,
            )

        if args.retrieval_only:
            summary = run_retrieval_evaluation(
                args.config,
                offline=args.offline,
                output_dir=args.output_dir,
            )
        else:
            summary = run_evaluation(
                args.config,
                offline=args.offline,
                output_dir=args.output_dir,
                judgments_path=args.judgments,
                force=args.force,
            )
        print(json.dumps(summary["metrics"], indent=2, ensure_ascii=False))
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
