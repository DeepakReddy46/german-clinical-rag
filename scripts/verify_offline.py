"""Verify that evaluation can run without network access."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


REQUIRED_PATHS = [
    Path("artifacts/corpus/awmf_015_027ol.pdf"),
    Path("artifacts/manifests/corpus.json"),
    Path("configs/default.yaml"),
    Path("evaluation/questions.yaml"),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify offline readiness")
    parser.parse_args(argv)

    missing = [str(path) for path in REQUIRED_PATHS if not path.exists()]
    if missing:
        print("Offline verification incomplete. Missing:")
        for path in missing:
            print(f"  - {path}")
        print("Prepare the corpus and manifests, then re-run offline verification.")
        return 1

    manifest = json.loads(Path("artifacts/manifests/corpus.json").read_text(encoding="utf-8"))
    pdf_path = Path("artifacts/corpus/awmf_015_027ol.pdf")
    digest = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    if digest != manifest.get("sha256"):
        print("ERROR: PDF SHA256 does not match artifacts/manifests/corpus.json")
        return 1
    if int(manifest.get("page_count") or 0) <= 0:
        print("ERROR: manifest page_count must be > 0")
        return 1

    print("Required offline corpus paths present and SHA256 matches manifest.")
    print(
        f"registry={manifest.get('registry_number')} "
        f"pages={manifest.get('page_count')} "
        f"sha256={digest[:12]}..."
    )
    print("Models must already be cached locally for full offline evaluation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
