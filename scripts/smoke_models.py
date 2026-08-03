"""Local model smoke test: embeddings then generator."""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clinical_rag.config import load_config
from clinical_rag.embeddings import smoke_embed, unload_embedding_model
from clinical_rag.generation import smoke_generate, unload_generator

FALLBACK_GENERATOR = "Qwen/Qwen2.5-1.5B-Instruct"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke-test local embedding and generator models")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    embed_cfg = config.embedding
    gen_cfg = config.generation

    print("=== Model smoke test ===")
    print(f"torch={torch.__version__} cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"gpu={torch.cuda.get_device_name(0)}")

    print("\n[1/2] Embedding smoke...")
    embed_result = smoke_embed(
        model_name=embed_cfg["model_name"],
        device=embed_cfg.get("device", "auto"),
    )
    print(embed_result)
    if not embed_result["finite"] or int(embed_result["dim"]) <= 0:
        print("FAIL: embedding smoke check")
        return 1
    unload_embedding_model()

    print("\n[2/2] Generator smoke...")
    model_name = gen_cfg["model_name"]
    try:
        gen_result = smoke_generate(
            model_name=model_name,
            device=gen_cfg.get("device", "auto"),
        )
        print(gen_result)
    except torch.cuda.OutOfMemoryError:
        print(f"OOM on {model_name}; falling back to {FALLBACK_GENERATOR}")
        unload_generator()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gen_result = smoke_generate(
            model_name=FALLBACK_GENERATOR,
            device=gen_cfg.get("device", "auto"),
        )
        print(gen_result)
        print(
            f"ACTION REQUIRED: set generation.model_name to {FALLBACK_GENERATOR} "
            "in configs/default.yaml"
        )
        model_name = FALLBACK_GENERATOR
    except Exception:
        traceback.print_exc()
        unload_generator()
        return 1

    unload_generator()

    print("\nPASS: model smoke checks succeeded")
    print(f"embedding_model={embed_cfg['model_name']}")
    print(f"generator_model={model_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
