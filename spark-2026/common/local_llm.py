"""
Model-suite interface, the deterministic mock, config resolution and the backend factory.

  SPARK_MODEL_BACKEND = mock | real     (default mock: fast unit tests, no weights, no torch)
  SPARK_MODELS_DIR    = directory holding the model folders (real backend; weights are loaded from nowhere else)
  SPARK_EMBEDDER      = bge-small-en-v1.5 | pubmedbert-base-embeddings   (the embedder toggle)

The real backend lives in common/model_backend.py and is imported only when it is selected.
"""
from __future__ import annotations

import abc
import math
import os
import re
import zlib
from dataclasses import dataclass
from typing import Any, Sequence

from common.logging_utils import get_logger
from common.model_registry import DEFAULT_EMBEDDER, NLI_NAME, RERANKER_NAME, get_embedder_spec

logger = get_logger("common.local_llm")


@dataclass(frozen=True)
class ModelConfig:
    backend: str = "mock"  # "mock" | "real"
    models_dir: str = "/models"
    embedder_id: str = DEFAULT_EMBEDDER
    reranker_id: str = RERANKER_NAME
    nli_id: str = NLI_NAME
    n_threads: int = 2
    seed: int = 42


def resolve_model_config(overrides: dict[str, Any] | None = None) -> ModelConfig:
    """
    Resolve config from YAML-style overrides + environment variables (env wins).
    The embedder is validated against the registry: an unknown name fails here, not deep inside a run.
    """
    ov = overrides or {}
    backend = os.environ.get("SPARK_MODEL_BACKEND", str(ov.get("backend", "mock"))).strip().lower()
    embedder = os.environ.get("SPARK_EMBEDDER") or str(ov.get("embedder_id") or ov.get("embedder") or DEFAULT_EMBEDDER)
    return ModelConfig(
        backend=backend if backend in {"mock", "real"} else "mock",
        models_dir=os.environ.get("SPARK_MODELS_DIR", str(ov.get("models_dir", "/models"))).strip(),
        embedder_id=get_embedder_spec(embedder).name,
        reranker_id=str(ov.get("reranker_id", RERANKER_NAME)),
        nli_id=str(ov.get("nli_id", NLI_NAME)),
        n_threads=int(os.environ.get("SPARK_N_THREADS", ov.get("n_threads", 2))),
        seed=int(ov.get("seed", 42)),
    )


class OfflineModelSuite(abc.ABC):
    """Unified interface for embeddings, cross-encoder reranking and NLI."""

    @abc.abstractmethod
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Passages / candidates (never carries a query prefix)."""
        return self.embed(texts)

    def embed_query(self, texts: Sequence[str]) -> list[list[float]]:
        """Search queries (the real backend applies the embedder's query prefix here, e.g. bge)."""
        return self.embed(texts)

    @abc.abstractmethod
    def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        """Returns relevance scores aligned with `passages`."""
        raise NotImplementedError

    @abc.abstractmethod
    def verify_entailment(self, premise: str, hypothesis: str) -> float:
        """Returns entailment probability in [0.0, 1.0]."""
        raise NotImplementedError

    def nli_probs(self, premise: str, hypothesis: str) -> dict[str, float]:
        """{'contradiction', 'entailment', 'neutral'} probabilities."""
        e = self.verify_entailment(premise, hypothesis)
        return {"contradiction": 0.0, "entailment": e, "neutral": 1.0 - e}

    def nli_probs_batch(self, pairs: Sequence[tuple[str, str]]) -> list[dict[str, float]]:
        return [self.nli_probs(p, h) for p, h in pairs]

    @abc.abstractmethod
    def generate_json(self, prompt: str, schema_hint: str = "", seed: int = 42) -> dict[str, Any]:
        raise NotImplementedError

    @staticmethod
    def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        na = math.sqrt(sum(a * a for a in vec_a))
        nb = math.sqrt(sum(b * b for b in vec_b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return dot / (na * nb)


# Backward-compatible alias for Phase 1/2 imports
OfflineLLMBackend = OfflineModelSuite

_NEGATION_RE = re.compile(r"\b(?:no|not|never|without|none|neither|nor|cannot|fail(?:s|ed)?)\b|n't")


class DeterministicMockSuite(OfflineModelSuite):
    """Fast, zero-weight deterministic suite. Used ONLY for unit tests and lightweight CI, never for a real run."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        # 64-dim hashed bag-of-tokens L2-normalized vector
        dim = 64
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * dim
            for tok in re.findall(r"[a-z0-9]+", text.lower()):
                idx = zlib.crc32(tok.encode("utf-8")) % dim  # stable across processes (hash() is salted per run)
                vec[idx] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out

    def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        q_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
        scores: list[float] = []
        for p in passages:
            p_tokens = set(re.findall(r"[a-z0-9]+", p.lower()))
            scores.append((len(q_tokens & p_tokens) / len(q_tokens)) if q_tokens else 0.0)
        return scores

    def verify_entailment(self, premise: str, hypothesis: str) -> float:
        # Strip bracketed citation tags like [PMC1001] before checking lexical grounding
        clean_hyp = re.sub(r"\[PMC\d+\]", "", hypothesis, flags=re.IGNORECASE)
        p_tokens = set(re.findall(r"[a-z0-9]+", premise.lower()))
        h_tokens = set(re.findall(r"[a-z0-9]+", clean_hyp.lower()))
        if not h_tokens:
            return 1.0
        return len(p_tokens & h_tokens) / len(h_tokens)

    def nli_probs(self, premise: str, hypothesis: str) -> dict[str, float]:
        """Lexical stand-in: similar wording with opposite negation counts as a contradiction."""
        p_tokens = set(re.findall(r"[a-z0-9]+", premise.lower()))
        h_tokens = set(re.findall(r"[a-z0-9]+", hypothesis.lower()))
        jaccard = len(p_tokens & h_tokens) / len(p_tokens | h_tokens) if (p_tokens | h_tokens) else 0.0
        if bool(_NEGATION_RE.search(premise.lower())) != bool(_NEGATION_RE.search(hypothesis.lower())) and jaccard >= 0.35:
            return {"contradiction": 0.9, "entailment": 0.05, "neutral": 0.05}
        e = self.verify_entailment(premise, hypothesis)
        return {"contradiction": 0.0, "entailment": e, "neutral": 1.0 - e}

    def generate_json(self, prompt: str, schema_hint: str = "", seed: int = 42) -> dict[str, Any]:
        if schema_hint == "provenance_expansion":
            return {"expanded_query": ""}
        return {"raw": prompt[:200], "seed": seed}


_CACHED_SUITES: dict[tuple[str, str, str, str, str], OfflineModelSuite] = {}


def load_offline_llm(config_overrides: dict[str, Any] | None = None) -> OfflineModelSuite:
    """Factory: DeterministicMockSuite (default, tests) or the real offline LocalModelSuite (SPARK_MODEL_BACKEND=real)."""
    cfg = resolve_model_config(config_overrides)
    cache_key = (cfg.backend, cfg.models_dir, cfg.embedder_id, cfg.reranker_id, cfg.nli_id)
    if cache_key not in _CACHED_SUITES:
        if cfg.backend == "real":
            from common.model_backend import LocalModelSuite  # heavy deps (torch, transformers) only when selected

            _CACHED_SUITES[cache_key] = LocalModelSuite(cfg)
        else:
            _CACHED_SUITES[cache_key] = DeterministicMockSuite()
    return _CACHED_SUITES[cache_key]
