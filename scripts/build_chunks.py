"""Extract → normalize → chunk, and write inspection artifacts."""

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
from clinical_rag.pipeline import apply_offline_env, prepare_chunks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract, normalize, and chunk the corpus PDF")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--output-dir",
        default="artifacts/extraction",
        help="Directory for pages/chunks/quality JSON artifacts",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Load tokenizers from local cache only",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)
    offline = bool(args.offline or config.project.get("offline", False))
    apply_offline_env(offline)

    chunks, summary = prepare_chunks(
        config,
        write_artifacts=True,
        artifacts_dir=args.output_dir,
        local_files_only=offline,
    )
    stats = summary.get("chunk_stats", {})
    print(
        json.dumps(
            {
                "quality": summary.get("quality"),
                "chunk_stats": stats,
                "chunk_count": len(chunks),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    output_dir = Path(args.output_dir)
    print(f"Wrote {output_dir / 'pages.jsonl'}")
    print(f"Wrote {output_dir / 'chunks.jsonl'}")
    print(f"Wrote {output_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
