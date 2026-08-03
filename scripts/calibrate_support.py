"""Calibrate support.top_score_threshold on the calibration set."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clinical_rag.calibration import run_calibration
from clinical_rag.config import load_config
from clinical_rag.pipeline import apply_offline_env


def _update_config_threshold(config_path: Path, threshold: float) -> None:
    text = config_path.read_text(encoding="utf-8")
    needle = "top_score_threshold:"
    if needle not in text:
        raise RuntimeError(f"Could not find {needle} in {config_path}")
    lines = text.splitlines(keepends=True)
    updated: list[str] = []
    replaced = False
    for line in lines:
        if (not replaced) and line.lstrip().startswith("top_score_threshold:"):
            indent = line[: len(line) - len(line.lstrip())]
            updated.append(f"{indent}top_score_threshold: {threshold:.3f}  # calibrated\n")
            replaced = True
        else:
            updated.append(line)
    if not replaced:
        raise RuntimeError(f"Failed to replace top_score_threshold in {config_path}")
    config_path.write_text("".join(updated), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate refusal Layer-A threshold")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--skip-verifier",
        action="store_true",
        help="Sweep Layer A only (faster; less faithful to final gate)",
    )
    parser.add_argument(
        "--output-dir",
        default="results/calibration",
        help="Where to write calibration summary/observations",
    )
    parser.add_argument(
        "--write-config",
        action="store_true",
        help="Freeze selected threshold into configs/default.yaml",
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

    summary = run_calibration(
        config,
        offline=offline,
        run_verifier=not args.skip_verifier,
        output_dir=args.output_dir,
    )
    selected = float(summary["selected_threshold"])
    print(
        json.dumps(
            {
                "selected_threshold": selected,
                "selected_metrics": summary["selected_metrics"],
                "layer_a_only_selected": summary["layer_a_only_selected"],
                "output_dir": args.output_dir,
            },
            indent=2,
            ensure_ascii=False,
        )
    )

    if args.write_config:
        _update_config_threshold(Path(args.config), selected)
        print(f"Froze support.top_score_threshold={selected:.3f} into {args.config}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
