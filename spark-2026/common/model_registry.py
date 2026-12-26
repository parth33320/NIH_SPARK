"""
Model registry: names, pooling, query prefixes. Pure data, no heavy imports and no environment side effects, so config
resolution and unit tests can use it without torch / transformers.

Models (all Apache-2.0 or MIT), each in its own folder under $SPARK_MODELS_DIR:
  bge-small-en-v1.5           MIT         CLS pooling, query prefix on QUERIES only
  pubmedbert-base-embeddings  Apache-2.0  mean pooling, no prefix
  ms-marco-MiniLM-L6-v2       Apache-2.0  cross-encoder (one relevance logit)
  nli-deberta-v3-xsmall       Apache-2.0  NLI; label order is read from config.json id2label
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EmbedderSpec:
    name: str
    pooling: str  # "cls" | "mean"
    query_prefix: str  # applied to queries only, never to documents
    license: str
    max_length: int = 512


EMBEDDERS: dict[str, EmbedderSpec] = {
    "bge-small-en-v1.5": EmbedderSpec(
        "bge-small-en-v1.5", "cls", "Represent this sentence for searching relevant passages: ", "MIT"
    ),
    "pubmedbert-base-embeddings": EmbedderSpec("pubmedbert-base-embeddings", "mean", "", "Apache-2.0"),
}
DEFAULT_EMBEDDER = "bge-small-en-v1.5"
RERANKER_NAME = "ms-marco-MiniLM-L6-v2"
NLI_NAME = "nli-deberta-v3-xsmall"
NLI_LABELS = ("contradiction", "entailment", "neutral")

# Accepted spellings: hub ids used by the older configs map onto the local folder names.
_ALIASES = {
    "baai/bge-small-en-v1.5": "bge-small-en-v1.5",
    "cross-encoder/ms-marco-minilm-l-6-v2": RERANKER_NAME.lower(),
    "ms-marco-minilm-l-6-v2": RERANKER_NAME.lower(),
    "cross-encoder/ms-marco-minilm-l6-v2": RERANKER_NAME.lower(),
    "cross-encoder/nli-deberta-v3-xsmall": NLI_NAME,
}


def _canonical(name: str) -> str:
    key = str(name).strip().lower()
    key = _ALIASES.get(key, key)
    return key.rsplit("/", 1)[-1]


def get_embedder_spec(name: str | None) -> EmbedderSpec:
    """Registry lookup; an unknown embedder is an error, never a silent default."""
    key = _canonical(name or DEFAULT_EMBEDDER)
    for spec in EMBEDDERS.values():
        if spec.name.lower() == key:
            return spec
    raise ValueError(f"Unknown embedder {name!r}. Choose one of: {sorted(EMBEDDERS)}")


def canonical_model_name(name: str, expected: str) -> str:
    if _canonical(name) != expected.lower():
        raise ValueError(f"Model {name!r} is not supported here; expected {expected!r}")
    return expected


def require_model_dir(models_dir: str | Path, name: str) -> Path:
    """Folder `<models_dir>/<name>` with config.json and model.safetensors, else a FileNotFoundError that says how to fix it."""
    path = Path(models_dir) / name
    problems = [f for f in ("config.json", "model.safetensors") if not (path / f).is_file()]
    if not path.is_dir() or problems:
        raise FileNotFoundError(
            f"Model {name!r} is not usable at {path}: missing {problems or 'directory'}. Weights are loaded only from "
            f"$SPARK_MODELS_DIR (offline); only model.safetensors is accepted, pytorch_model.bin is never loaded. "
            f"Run scripts/stage_models.py to prepare a single-format models directory."
        )
    return path
