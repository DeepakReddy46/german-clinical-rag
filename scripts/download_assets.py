"""Download the public AWMF guideline PDF and write a provenance manifest."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clinical_rag.corpus import ensure_corpus_assets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download public corpus assets")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the local PDF already exists",
    )
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to YAML config",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Do not download; only validate an existing local PDF/manifest",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        manifest = ensure_corpus_assets(
            args.config,
            force=args.force,
            offline=args.offline,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
