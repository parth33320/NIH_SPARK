"""
Download the four open-weight models (build-time only; the runtime image is offline) and record their provenance.
    python -m scripts.fetch_models --dst $SPARK_DATA_ROOT/models_raw
    python -m scripts.stage_models --src $SPARK_DATA_ROOT/models_raw --dst ./models     # one weight format per model

Each repo is pinned to the commit SHA that was current at download time (`revision=<sha>`), skipping duplicate weight
formats (ONNX, OpenVINO, PyTorch .bin, TF, Flax). Writes `<dst>/MODEL_PROVENANCE.json` with repo id, commit SHA, license
(from the Hub metadata) and the SHA-256 of every file kept, which `SUBMISSION_DOCS.md` copies into its license table.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

# local folder name (as used by common/model_registry.py)  ->  Hugging Face repo id
MODELS: dict[str, str] = {
    "bge-small-en-v1.5": "BAAI/bge-small-en-v1.5",
    "pubmedbert-base-embeddings": "NeuML/pubmedbert-base-embeddings",
    "ms-marco-MiniLM-L6-v2": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "nli-deberta-v3-xsmall": "cross-encoder/nli-deberta-v3-xsmall",
}
IGNORE = ["onnx/*", "openvino/*", "*.onnx", "*.bin", "*.h5", "*.msgpack", "*.ot", "*.tflite", "*.mlmodel", "coreml/*", "*.gguf"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--dst", type=Path, required=True)
    args = ap.parse_args(argv)
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    args.dst.mkdir(parents=True, exist_ok=True)
    prov: dict[str, dict] = {}
    for local, repo in MODELS.items():
        info = api.model_info(repo)
        sha = info.sha
        license_tag = next((t.split(":", 1)[1] for t in (info.tags or []) if t.startswith("license:")), None)
        out = args.dst / local
        print(f"[models] {repo} @ {sha} (license {license_tag}) -> {out}", flush=True)
        t0 = time.time()
        snapshot_download(repo_id=repo, revision=sha, local_dir=out, ignore_patterns=IGNORE)
        shutil_cache = out / ".cache"
        if shutil_cache.exists():  # hub bookkeeping, not part of the model
            import shutil
            shutil.rmtree(shutil_cache, ignore_errors=True)
        files = {str(p.relative_to(out)).replace("\\", "/"): {"bytes": p.stat().st_size, "sha256": sha256(p)}
                 for p in sorted(out.rglob("*")) if p.is_file()}
        if "model.safetensors" not in files:
            print(f"[models] !! {repo} has no model.safetensors", file=sys.stderr)
            return 2
        prov[local] = {"repo_id": repo, "commit_sha": sha, "license": license_tag, "last_modified": str(info.last_modified),
                       "files": files, "seconds": round(time.time() - t0, 1)}
    (args.dst / "MODEL_PROVENANCE.json").write_text(json.dumps(prov, indent=1), encoding="utf-8")
    for local, p in prov.items():
        print(f"[models] {local:28s} {p['repo_id']:42s} {p['commit_sha']}  {p['license']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
