"""
Stage a single-format models directory for the Docker image.

    python -m scripts.stage_models --src ../models --dst ./models

The downloaded model folders carry several copies of the same weights (pytorch_model.bin, ONNX variants, OpenVINO,
Flax) plus .cache metadata. The offline backend loads ONLY model.safetensors, so only that file and the files needed
to build the model and tokenizer are copied. The result is verified with the same check the backend uses at start-up.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from common.model_registry import EMBEDDERS, NLI_NAME, RERANKER_NAME, require_model_dir

MODELS = (*EMBEDDERS, RERANKER_NAME, NLI_NAME)
# Config + tokenizer files that exist in some of the folders; weights are ONLY model.safetensors.
KEEP_FILES = (
    "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "vocab.txt", "added_tokens.json", "spm.model", "LICENSE", "README.md",
)


def _size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def stage(src: Path, dst: Path) -> list[tuple[str, int, int]]:
    rows = []
    for name in MODELS:
        s, d = src / name, dst / name
        require_model_dir(src, name)  # the source must at least contain safetensors + config
        d.mkdir(parents=True, exist_ok=True)
        for fname in KEEP_FILES:
            if (s / fname).is_file():
                shutil.copy2(s / fname, d / fname)
        require_model_dir(dst, name)
        rows.append((name, _size(s), _size(d)))
    return rows


def main(argv: list[str] | None = None) -> int:
    repo_models = Path(__file__).resolve().parent.parent.parent / "models"
    ap = argparse.ArgumentParser(description="Copy one weight format per model into a Docker-ready models directory.")
    ap.add_argument("--src", type=Path, default=repo_models, help=f"downloaded models (default: {repo_models})")
    ap.add_argument("--dst", type=Path, default=Path(__file__).resolve().parent.parent / "models")
    args = ap.parse_args(argv)
    rows = stage(args.src, args.dst)
    mb = lambda n: f"{n / 1e6:8.1f} MB"  # noqa: E731
    print(f"{'model':30s} {'downloaded':>11s} {'staged':>11s}")
    for name, before, after in rows:
        print(f"{name:30s} {mb(before)} {mb(after)}")
    tb, ta = sum(r[1] for r in rows), sum(r[2] for r in rows)
    print(f"{'TOTAL':30s} {mb(tb)} {mb(ta)}   (saved {mb(tb - ta).strip()})  ->  {args.dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
