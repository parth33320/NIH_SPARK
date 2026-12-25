from __future__ import annotations

import abc
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from common.logging_utils import get_logger

logger = get_logger("common.local_llm")


@dataclass(frozen=True)
class ModelConfig:
    backend: str = "mock"  # "mock" | "real"
    models_dir: str = "/models"
    embedder_id: str = "BAAI/bge-small-en-v1.5"
    reranker_id: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    nli_id: str = "cross-encoder/nli-deberta-v3-xsmall"
    gguf_filename: str = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
    n_ctx: int = 2048
    n_threads: int = 2
    seed: int = 42


def resolve_model_config(overrides: dict[str, Any] | None = None) -> ModelConfig:
    """Resolve config from YAML overrides + environment variables (env wins)."""
    ov = overrides or {}
    backend = os.environ.get("SPARK_MODEL_BACKEND", str(ov.get("backend", "mock"))).strip().lower()
    models_dir = os.environ.get("SPARK_MODELS_DIR", str(ov.get("models_dir", "/models"))).strip()
    return ModelConfig(
        backend=backend if backend in {"mock", "real"} else "mock",
        models_dir=models_dir,
        embedder_id=str(ov.get("embedder_id", "BAAI/bge-small-en-v1.5")),
        reranker_id=str(ov.get("reranker_id", "cross-encoder/ms-marco-MiniLM-L-6-v2")),
        nli_id=str(ov.get("nli_id", "cross-encoder/nli-deberta-v3-xsmall")),
        gguf_filename=os.environ.get("SPARK_GGUF_FILE", str(ov.get("gguf_filename", "qwen2.5-1.5b-instruct-q4_k_m.gguf"))),
        n_ctx=int(ov.get("n_ctx", 2048)),
        n_threads=int(os.environ.get("SPARK_N_THREADS", ov.get("n_threads", 2))),
        seed=int(ov.get("seed", 42)),
    )


def _local_repo_path(models_dir: str, repo_id: str) -> Path:
    return Path(models_dir) / repo_id.replace("/", "__")


class OfflineModelSuite(abc.ABC):
    """Unified interface for embeddings, cross-encoder reranking, NLI entailment, and local LLM."""

    @abc.abstractmethod
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raise NotImplementedError

    @abc.abstractmethod
    def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        """Returns relevance scores aligned with `passages`."""
        raise NotImplementedError

    @abc.abstractmethod
    def verify_entailment(self, premise: str, hypothesis: str) -> float:
        """Returns entailment probability in [0.0, 1.0]."""
        raise NotImplementedError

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


class DeterministicMockSuite(OfflineModelSuite):
    """Fast, zero-weight deterministic suite for unit tests and lightweight CI."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        # 64-dim hashed bag-of-tokens L2-normalized vector
        dim = 64
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * dim
            for tok in re.findall(r"[a-z0-9]+", text.lower()):
                idx = hash(tok) % dim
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

    def generate_json(self, prompt: str, schema_hint: str = "", seed: int = 42) -> dict[str, Any]:
        if schema_hint == "cohort_constraints":
            return self._parse_cohort_constraints(prompt)
        if schema_hint == "provenance_expansion":
            return {"expanded_query": ""}
        return {"raw": prompt[:200], "seed": seed}

    @staticmethod
    def _parse_cohort_constraints(query: str) -> dict[str, Any]:
        q_lower = query.lower()
        predicates: list[dict[str, Any]] = []

        between = re.search(r"aged?\s*(?:between|from)?\s*(\d{1,3})\s*(?:to|and|-)\s*(\d{1,3})", q_lower)
        if between:
            predicates.append({
                "type": "age",
                "min": float(between.group(1)),
                "max": float(between.group(2)),
                "raw": between.group(0),
            })
        else:
            ge = re.search(r"age\s*(?:>=|>|over|at least|older than)\s*(\d{1,3})", q_lower)
            le = re.search(r"age\s*(?:<=|<|under|at most|younger than)\s*(\d{1,3})", q_lower)
            if ge:
                predicates.append({"type": "age", "min": float(ge.group(1)), "max": None, "raw": ge.group(0)})
            if le:
                predicates.append({"type": "age", "min": None, "max": float(le.group(1)), "raw": le.group(0)})
            if not ge and not le and re.search(r"\badults?\b", q_lower):
                predicates.append({"type": "age", "min": 18.0, "max": None, "raw": "adults"})

        for pattern, mod in (
            (r"\bwgs\b|whole genome sequenc", "WGS"),
            (r"\bwxs\b|\bwes\b|whole exome sequenc", "WXS"),
            (r"\bgwas\b|genotyping array|snp array", "GWAS"),
            (r"\brna-?seq\b|transcriptom", "RNA-SEQ"),
        ):
            if re.search(pattern, q_lower):
                predicates.append({"type": "modality", "value": mod, "raw": mod})

        if "general research use" in q_lower or re.search(r"\bgru\b", q_lower):
            predicates.append({"type": "consent", "value": "GRU", "raw": "GRU"})
        elif "health/medical/biomedical" in q_lower or re.search(r"\bhmb\b", q_lower):
            predicates.append({"type": "consent", "value": "HMB", "raw": "HMB"})

        cond_matches = re.findall(
            r"(?:diagnosed with|patients with|subjects with|with|having)\s+([a-z0-9\-\s]{3,40}?)(?=\s+(?:and|or|aged|age|with|who|undergoing|having|in)\b|[,.?;]|$)",
            q_lower,
        )
        stop_phrases = {"wgs", "wxs", "wes", "gwas", "rna-seq", "rnaseq", "age", "consent", "gru", "hmb"}
        for cand in cond_matches:
            cleaned = cand.strip()
            if cleaned and cleaned not in stop_phrases and not cleaned.startswith("age"):
                predicates.append({"type": "condition", "value": cleaned, "raw": cleaned})

        return {"predicates": predicates}


class RealCPUOfflineSuite(OfflineModelSuite):
    """
    100% offline CPU model suite loading pre-cached weights from /models:
      - Embedder: BAAI/bge-small-en-v1.5
      - Reranker: cross-encoder/ms-marco-MiniLM-L-6-v2
      - NLI:      cross-encoder/nli-deberta-v3-xsmall
      - LLM:      optional local Q4_K_M GGUF via llama-cpp-python (falls back to deterministic parser if GGUF absent)
    """

    def __init__(self, cfg: ModelConfig) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        self.cfg = cfg
        self._rule_fallback = DeterministicMockSuite()
        self._embedder: Any = None
        self._reranker: Any = None
        self._nli: Any = None
        self._llm: Any = None
        self._llm_checked = False

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer  # type: ignore

            local_dir = _local_repo_path(self.cfg.models_dir, self.cfg.embedder_id)
            if not local_dir.exists():
                raise FileNotFoundError(f"Offline embedder weights missing at {local_dir}")
            logger.info("Loading local embedder from %s", local_dir)
            self._embedder = SentenceTransformer(str(local_dir), device="cpu", local_files_only=True)
        return self._embedder

    def _get_reranker(self) -> Any:
        if self._reranker is None:
            from sentence_transformers import CrossEncoder  # type: ignore

            local_dir = _local_repo_path(self.cfg.models_dir, self.cfg.reranker_id)
            if not local_dir.exists():
                raise FileNotFoundError(f"Offline reranker weights missing at {local_dir}")
            logger.info("Loading local cross-encoder reranker from %s", local_dir)
            self._reranker = CrossEncoder(str(local_dir), device="cpu", local_files_only=True)
        return self._reranker

    def _get_nli(self) -> Any:
        if self._nli is None:
            from sentence_transformers import CrossEncoder  # type: ignore

            local_dir = _local_repo_path(self.cfg.models_dir, self.cfg.nli_id)
            if not local_dir.exists():
                raise FileNotFoundError(f"Offline NLI weights missing at {local_dir}")
            logger.info("Loading local NLI model from %s", local_dir)
            self._nli = CrossEncoder(str(local_dir), device="cpu", local_files_only=True)
        return self._nli

    def _get_gguf_llm(self) -> Any:
        if not self._llm_checked:
            self._llm_checked = True
            gguf_path = Path(self.cfg.models_dir) / self.cfg.gguf_filename
            if gguf_path.exists():
                try:
                    from llama_cpp import Llama  # type: ignore

                    logger.info("Loading local GGUF model from %s", gguf_path)
                    self._llm = Llama(
                        model_path=str(gguf_path),
                        n_ctx=self.cfg.n_ctx,
                        n_threads=self.cfg.n_threads,
                        seed=self.cfg.seed,
                        verbose=False,
                    )
                except Exception as exc:
                    logger.warning("GGUF load skipped (%s); using deterministic rule parser", exc)
        return self._llm

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_embedder()
        vecs = model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)
        return [row.tolist() for row in vecs]

    def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        model = self._get_reranker()
        pairs = [(query, p) for p in passages]
        raw_scores = model.predict(pairs)
        # Sigmoid normalize logits into (0, 1)
        return [float(1.0 / (1.0 + math.exp(-float(s)))) for s in raw_scores]

    def verify_entailment(self, premise: str, hypothesis: str) -> float:
        clean_hyp = re.sub(r"\[PMC\d+\]", "", hypothesis, flags=re.IGNORECASE).strip()
        if not clean_hyp:
            return 1.0
        model = self._get_nli()
        # cross-encoder/nli-deberta-v3-* outputs logits in order: [contradiction, entailment, neutral]
        logits = model.predict([(premise, clean_hyp)])[0]
        exp_vals = [math.exp(float(x)) for x in logits]
        probs = [v / sum(exp_vals) for v in exp_vals]
        entailment_prob = probs[1]
        return float(entailment_prob)

    def generate_json(self, prompt: str, schema_hint: str = "", seed: int = 42) -> dict[str, Any]:
        llm = self._get_gguf_llm()
        if llm is None:
            return self._rule_fallback.generate_json(prompt, schema_hint=schema_hint, seed=seed)
        out = llm(
            f"Respond with compact valid JSON only.\n{prompt}\nJSON:",
            max_tokens=256,
            temperature=0.0,
            seed=seed,
            stop=["\n\n"],
        )
        text = out["choices"][0]["text"].strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return self._rule_fallback.generate_json(prompt, schema_hint=schema_hint, seed=seed)


_CACHED_SUITES: dict[tuple[str, str, str], OfflineModelSuite] = {}


def load_offline_llm(
    model_path: str | None = None,
    config_overrides: dict[str, Any] | None = None,
) -> OfflineModelSuite:
    """Factory returning either DeterministicMockSuite or RealCPUOfflineSuite."""
    ov = dict(config_overrides or {})
    if model_path:
        ov["gguf_filename"] = Path(model_path).name
        ov["models_dir"] = str(Path(model_path).parent)
    cfg = resolve_model_config(ov)
    cache_key = (cfg.backend, cfg.models_dir, cfg.gguf_filename)
    if cache_key not in _CACHED_SUITES:
        if cfg.backend == "real":
            _CACHED_SUITES[cache_key] = RealCPUOfflineSuite(cfg)
        else:
            _CACHED_SUITES[cache_key] = DeterministicMockSuite()
    return _CACHED_SUITES[cache_key]
