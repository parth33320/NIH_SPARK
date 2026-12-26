"""
Offline local-model backend (bi-encoder embeddings, cross-encoder reranking, NLI), CPU only.

Strict rules, all enforced here and covered by tests:
  * weights are loaded ONLY from ``$SPARK_MODELS_DIR/<model-name>/`` (no hub lookup, no cache dir, no network);
    HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1 are set before `transformers` is imported and every
    ``from_pretrained`` call passes ``local_files_only=True``
  * ``use_safetensors=True``: a folder that only has ``pytorch_model.bin`` is refused (no pickle loading, and only one
    weight format has to ship in the Docker image; see scripts/stage_models.py)
  * the model registry below fixes pooling / query prefix per model, so they cannot drift between call sites

Model names, pooling and query prefixes live in common/model_registry.py.
"""
from __future__ import annotations

import math
import os
from typing import Any, Sequence



def force_offline() -> None:
    """Idempotent. Runs at import (before `transformers` / `huggingface_hub` are imported anywhere) and again whenever a
    suite is built or a model is loaded, so a later change to os.environ cannot silently re-enable hub access."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


force_offline()

from common.local_llm import ModelConfig, OfflineModelSuite  # noqa: E402
from common.logging_utils import get_logger  # noqa: E402
from common.model_registry import (  # noqa: E402
    NLI_LABELS,
    NLI_NAME,
    RERANKER_NAME,
    canonical_model_name,
    get_embedder_spec,
    require_model_dir,
)

logger = get_logger("common.model_backend")


class LocalModelSuite(OfflineModelSuite):
    """Real offline suite behind the OfflineModelSuite interface, so the pipelines are backend-agnostic. Models load lazily."""

    DOC_CACHE_MAX = 20000

    def __init__(self, cfg: ModelConfig) -> None:
        force_offline()
        self.cfg = cfg
        self.embedder = get_embedder_spec(cfg.embedder_id)
        self.reranker_name = canonical_model_name(cfg.reranker_id, RERANKER_NAME)
        self.nli_name = canonical_model_name(cfg.nli_id, NLI_NAME)
        # Fail fast, before a long run starts: every model this suite can use must be present (weights load lazily).
        for name in (self.embedder.name, self.reranker_name, self.nli_name):
            require_model_dir(cfg.models_dir, name)
        self._models: dict[str, tuple[Any, Any]] = {}
        self._doc_cache: dict[tuple[str, str], list[float]] = {}
        self._nli_order: list[str] | None = None

    # ---- loading ---------------------------------------------------------------------------
    def _load(self, name: str, kind: str) -> tuple[Any, Any]:
        if name not in self._models:
            force_offline()
            import torch
            from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

            from transformers.utils import logging as hf_logging

            hf_logging.disable_progress_bar()
            hf_logging.set_verbosity_error()
            path = require_model_dir(self.cfg.models_dir, name)
            torch.set_num_threads(max(1, int(self.cfg.n_threads)))
            logger.info("Loading %s from %s (safetensors, local files only)", name, path)
            tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
            cls = AutoModel if kind == "embedder" else AutoModelForSequenceClassification
            model = cls.from_pretrained(str(path), local_files_only=True, use_safetensors=True).eval()
            self._models[name] = (tokenizer, model)
        return self._models[name]

    # ---- embeddings ------------------------------------------------------------------------
    def _encode(self, texts: Sequence[str], batch_size: int = 16) -> list[list[float]]:
        """Pooled (CLS or mean, per registry) and L2-normalised vectors, in input order."""
        import torch

        tokenizer, model = self._load(self.embedder.name, "embedder")
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths per batch = less padding
        out: list[list[float] | None] = [None] * len(texts)
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            enc = tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                            max_length=self.embedder.max_length, return_tensors="pt")
            with torch.inference_mode():
                hidden = model(**enc).last_hidden_state
                if self.embedder.pooling == "cls":
                    pooled = hidden[:, 0]
                else:
                    mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            for row, i in zip(pooled.tolist(), idx):
                out[i] = row
        return [v for v in out if v is not None]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Documents / candidates: never prefixed. Vectors are cached per (embedder, text)."""
        keys = [(self.embedder.name, t) for t in texts]
        missing = [t for k, t in zip(keys, texts) if k not in self._doc_cache]
        if missing:
            if len(self._doc_cache) + len(missing) > self.DOC_CACHE_MAX:
                self._doc_cache.clear()
            for t, v in zip(missing, self._encode(missing)):
                self._doc_cache[(self.embedder.name, t)] = v
        return [self._doc_cache[k] for k in keys]

    def embed_query(self, texts: Sequence[str]) -> list[list[float]]:
        """Queries: the registry's query prefix (bge only) is applied here and nowhere else."""
        if not texts:
            return []
        prefix = self.embedder.query_prefix
        return self._encode([f"{prefix}{t}" for t in texts])

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return self.embed_documents(texts) if texts else []

    # ---- cross-encoder reranker ------------------------------------------------------------
    def rerank_logits(self, query: str, passages: Sequence[str], batch_size: int = 16) -> list[float]:
        import torch

        if not passages:
            return []
        tokenizer, model = self._load(self.reranker_name, "reranker")
        out: list[float] = []
        for start in range(0, len(passages), batch_size):
            chunk = list(passages[start:start + batch_size])
            enc = tokenizer([query] * len(chunk), chunk, padding=True, truncation="only_second", max_length=512, return_tensors="pt")
            with torch.inference_mode():
                logits = model(**enc).logits
            out.extend(float(x) for x in logits.reshape(len(chunk), -1)[:, 0])
        return out

    def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        """Relevance in (0, 1): sigmoid of the cross-encoder logit (rank-preserving)."""
        return [1.0 / (1.0 + math.exp(-x)) for x in self.rerank_logits(query, passages)]

    # ---- NLI -------------------------------------------------------------------------------
    def nli_probs_batch(self, pairs: Sequence[tuple[str, str]], batch_size: int = 16) -> list[dict[str, float]]:
        """[{'contradiction': p, 'entailment': p, 'neutral': p}] for (premise, hypothesis) pairs. Label order comes from config.json."""
        import torch

        if not pairs:
            return []
        tokenizer, model = self._load(self.nli_name, "nli")
        if self._nli_order is None:
            id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
            order = [id2label[i] for i in range(len(id2label))]
            if sorted(order) != sorted(NLI_LABELS):
                raise ValueError(f"Unexpected NLI labels {order}; expected {list(NLI_LABELS)}")
            self._nli_order = order
        results: list[dict[str, float]] = []
        for start in range(0, len(pairs), batch_size):
            chunk = list(pairs[start:start + batch_size])
            enc = tokenizer([p for p, _ in chunk], [h for _, h in chunk], padding=True, truncation=True, max_length=512, return_tensors="pt")
            with torch.inference_mode():
                probs = torch.softmax(model(**enc).logits, dim=-1)
            for row in probs.tolist():
                results.append(dict(zip(self._nli_order, row)))
        return results

    def nli_probs(self, premise: str, hypothesis: str) -> dict[str, float]:
        return self.nli_probs_batch([(premise, hypothesis)])[0]

    def verify_entailment(self, premise: str, hypothesis: str) -> float:
        hypothesis = hypothesis.strip()
        return 1.0 if not hypothesis else self.nli_probs(premise, hypothesis)["entailment"]

    def generate_json(self, prompt: str, schema_hint: str = "", seed: int = 42) -> dict[str, Any]:
        """No generative model ships with this backend; callers get the deterministic fallback."""
        if schema_hint == "provenance_expansion":
            return {"expanded_query": ""}
        return {"raw": prompt[:200], "seed": seed}
