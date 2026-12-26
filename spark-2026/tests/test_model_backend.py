"""
Unit tests for the offline model backend. Fast and weight-free: the registry, config toggle, strict-loading rules, pooling
and NLI label handling are tested with fakes; the pipelines are tested on the deterministic mock. The real models are
exercised by scripts/smoke_test_models.py.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ["SPARK_MODEL_BACKEND"] = "mock"  # unit tests never load real weights, whatever the shell has set

from common.io_adapters import write_records  # noqa: E402
from common.local_llm import DeterministicMockSuite, ModelConfig, load_offline_llm, resolve_model_config  # noqa: E402
from common.model_registry import (  # noqa: E402
    EMBEDDERS,
    NLI_NAME,
    RERANKER_NAME,
    canonical_model_name,
    get_embedder_spec,
    require_model_dir,
)

REPO = Path(__file__).resolve().parent.parent
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


def _fake_models_dir(root: Path, embedder: str = "bge-small-en-v1.5") -> Path:
    for name in (embedder, RERANKER_NAME, NLI_NAME):
        (root / name).mkdir(parents=True, exist_ok=True)
        (root / name / "config.json").write_text("{}", encoding="utf-8")
        (root / name / "model.safetensors").write_bytes(b"")
    return root


class TestRegistryAndToggle(unittest.TestCase):
    def test_embedder_specs_follow_the_model_cards(self) -> None:
        bge, pub = get_embedder_spec("bge-small-en-v1.5"), get_embedder_spec("pubmedbert-base-embeddings")
        self.assertEqual((bge.pooling, bge.query_prefix, bge.license), ("cls", "Represent this sentence for searching relevant passages: ", "MIT"))
        self.assertEqual((pub.pooling, pub.query_prefix, pub.license), ("mean", "", "Apache-2.0"))
        self.assertEqual(set(EMBEDDERS), {"bge-small-en-v1.5", "pubmedbert-base-embeddings"})

    def test_old_hub_ids_resolve_and_unknown_names_fail_loudly(self) -> None:
        self.assertEqual(get_embedder_spec("BAAI/bge-small-en-v1.5").name, "bge-small-en-v1.5")
        self.assertEqual(canonical_model_name("cross-encoder/ms-marco-MiniLM-L-6-v2", RERANKER_NAME), RERANKER_NAME)
        self.assertEqual(canonical_model_name("cross-encoder/nli-deberta-v3-xsmall", NLI_NAME), NLI_NAME)
        with self.assertRaises(ValueError) as ctx:
            get_embedder_spec("all-MiniLM-L6-v2")
        self.assertIn("bge-small-en-v1.5", str(ctx.exception))
        with self.assertRaises(ValueError):
            canonical_model_name("nli-deberta-v3-xsmall", RERANKER_NAME)

    def test_embedder_toggle_via_env_and_config(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SPARK_EMBEDDER", None)
            self.assertEqual(resolve_model_config().embedder_id, "bge-small-en-v1.5")  # default
            self.assertEqual(resolve_model_config({"embedder_id": "pubmedbert-base-embeddings"}).embedder_id, "pubmedbert-base-embeddings")
            self.assertEqual(resolve_model_config({"embedder": "pubmedbert-base-embeddings"}).embedder_id, "pubmedbert-base-embeddings")
            os.environ["SPARK_EMBEDDER"] = "pubmedbert-base-embeddings"
            self.assertEqual(resolve_model_config({"embedder_id": "bge-small-en-v1.5"}).embedder_id, "pubmedbert-base-embeddings")  # env wins
            os.environ["SPARK_EMBEDDER"] = "not-a-model"
            with self.assertRaises(ValueError):
                resolve_model_config()

    def test_every_yaml_model_block_resolves_to_registered_models(self) -> None:
        try:
            import yaml
        except ImportError:
            self.skipTest("pyyaml not installed")
        with mock.patch.dict(os.environ, {}, clear=False):
            for var in ("SPARK_EMBEDDER", "SPARK_MODEL_BACKEND", "SPARK_MODELS_DIR"):
                os.environ.pop(var, None)
            for path in sorted((REPO / "configs").glob("task*.yaml")):
                block = yaml.safe_load(path.read_text(encoding="utf-8"))["model"]
                cfg = resolve_model_config(block)  # raises on an unknown embedder
                self.assertEqual(cfg.embedder_id, "bge-small-en-v1.5", path.name)
                self.assertEqual(cfg.reranker_id, RERANKER_NAME)
                self.assertEqual(cfg.nli_id, NLI_NAME)
                self.assertEqual(cfg.models_dir, "/models")

    def test_mock_is_the_default_and_the_real_backend_is_opt_in(self) -> None:
        with mock.patch.dict(os.environ, {"SPARK_MODEL_BACKEND": "mock"}):
            self.assertIsInstance(load_offline_llm(), DeterministicMockSuite)
        with mock.patch.dict(os.environ, {"SPARK_MODEL_BACKEND": "real", "SPARK_MODELS_DIR": "/nonexistent-models"}):
            with self.assertRaises(FileNotFoundError) as ctx:  # fails fast at construction, before any long run
                load_offline_llm()
            self.assertIn("stage_models", str(ctx.exception))


class TestStrictLoading(unittest.TestCase):
    def test_only_safetensors_counts_as_a_model(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            m = Path(d) / "bge-small-en-v1.5"
            m.mkdir()
            (m / "config.json").write_text("{}")
            (m / "pytorch_model.bin").write_bytes(b"pickle")
            with self.assertRaises(FileNotFoundError) as ctx:
                require_model_dir(d, "bge-small-en-v1.5")
            self.assertIn("model.safetensors", str(ctx.exception))
            self.assertIn("never loaded", str(ctx.exception))
            (m / "model.safetensors").write_bytes(b"")
            self.assertEqual(require_model_dir(d, "bge-small-en-v1.5"), m)

    def test_offline_flags_are_asserted_whenever_a_suite_is_built(self) -> None:
        from common.model_backend import LocalModelSuite

        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}):
            LocalModelSuite(ModelConfig(backend="real", models_dir=str(_fake_models_dir(Path(d)))))
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")

    @unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "torch/transformers not installed")
    def test_from_pretrained_is_local_only_and_safetensors_only(self) -> None:
        from common.model_backend import LocalModelSuite

        with tempfile.TemporaryDirectory() as d:
            suite = LocalModelSuite(ModelConfig(backend="real", models_dir=str(_fake_models_dir(Path(d)))))
            with mock.patch("transformers.AutoTokenizer.from_pretrained") as tok, \
                    mock.patch("transformers.AutoModel.from_pretrained") as mdl, \
                    mock.patch("transformers.AutoModelForSequenceClassification.from_pretrained") as clf:
                suite._load("bge-small-en-v1.5", "embedder")
                suite._load(RERANKER_NAME, "reranker")
                suite._load(NLI_NAME, "nli")
            for call in (tok.call_args_list + mdl.call_args_list + clf.call_args_list):
                self.assertTrue(call.kwargs.get("local_files_only"), call)
                self.assertTrue(str(call.args[0]).startswith(d), "weights must come from SPARK_MODELS_DIR only")
            for call in (mdl.call_args_list + clf.call_args_list):
                self.assertIs(call.kwargs.get("use_safetensors"), True)

    def test_query_prefix_goes_on_queries_only_and_documents_are_cached(self) -> None:
        from common.model_backend import LocalModelSuite

        for embedder, prefix in (("bge-small-en-v1.5", EMBEDDERS["bge-small-en-v1.5"].query_prefix), ("pubmedbert-base-embeddings", "")):
            with tempfile.TemporaryDirectory() as d:
                cfg = ModelConfig(backend="real", models_dir=str(_fake_models_dir(Path(d), embedder)), embedder_id=embedder)
                suite = LocalModelSuite(cfg)
                seen: list[list[str]] = []
                suite._encode = lambda texts, batch_size=16: (seen.append(list(texts)) or [[1.0, 0.0] for _ in texts])  # type: ignore[method-assign]
                suite.embed_query(["what lowers glucose?"])
                suite.embed_documents(["metformin lowers glucose."])
                suite.embed_documents(["metformin lowers glucose."])  # cached: no third encode
                self.assertEqual(seen, [[prefix + "what lowers glucose?"], ["metformin lowers glucose."]], embedder)

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_pooling_cls_vs_mean_with_attention_mask(self) -> None:
        import torch

        from common.model_backend import LocalModelSuite

        hidden = torch.tensor([[[0.0, 2.0], [2.0, 0.0], [9.0, 9.0]]])  # the third position is padding
        mask = torch.tensor([[1, 1, 0]])

        class FakeTok:
            def __call__(self, texts, **kw):
                return {"input_ids": torch.zeros(1, 3, dtype=torch.long), "attention_mask": mask}

        class FakeModel:
            def __call__(self, **enc):
                return type("Out", (), {"last_hidden_state": hidden})()

        for embedder, expected in (("bge-small-en-v1.5", [0.0, 1.0]), ("pubmedbert-base-embeddings", [2 ** -0.5, 2 ** -0.5])):
            with tempfile.TemporaryDirectory() as d:
                suite = LocalModelSuite(ModelConfig(backend="real", models_dir=str(_fake_models_dir(Path(d), embedder)), embedder_id=embedder))
                suite._models[embedder] = (FakeTok(), FakeModel())
                vec = suite._encode(["x"])[0]
                for got, want in zip(vec, expected):
                    self.assertAlmostEqual(got, want, places=5, msg=embedder)  # CLS = first token; mean ignores padding; both L2-normalised

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_nli_label_order_comes_from_the_model_config(self) -> None:
        import torch

        from common.model_backend import LocalModelSuite

        class FakeTok:
            def __call__(self, a, b, **kw):
                return {"input_ids": torch.zeros(len(a), 2, dtype=torch.long)}

        def fake(id2label: dict[int, str]):
            class M:
                config = type("C", (), {"id2label": id2label})()

                def __call__(self, **enc):
                    return type("Out", (), {"logits": torch.tensor([[10.0, 0.0, 0.0]])})()  # strongly class 0

            return M()

        with tempfile.TemporaryDirectory() as d:
            for id2label, top in (({0: "contradiction", 1: "entailment", 2: "neutral"}, "contradiction"),
                                  ({0: "entailment", 1: "neutral", 2: "contradiction"}, "entailment")):
                suite = LocalModelSuite(ModelConfig(backend="real", models_dir=str(_fake_models_dir(Path(d)))))
                suite._models[NLI_NAME] = (FakeTok(), fake(id2label))
                probs = suite.nli_probs("p", "h")
                self.assertEqual(max(probs, key=probs.get), top)  # type: ignore[arg-type]
                self.assertAlmostEqual(sum(probs.values()), 1.0, places=5)
            suite._nli_order = None
            suite._models[NLI_NAME] = (FakeTok(), fake({0: "yes", 1: "no", 2: "maybe"}))
            with self.assertRaises(ValueError):
                suite.nli_probs("p", "h")


class TestStageModels(unittest.TestCase):
    def test_only_one_weight_format_is_staged(self) -> None:
        from scripts.stage_models import stage

        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "src", Path(d) / "dst"
            _fake_models_dir(src)
            for name in (EMBEDDERS["bge-small-en-v1.5"].name, RERANKER_NAME, NLI_NAME, "pubmedbert-base-embeddings"):
                (src / name).mkdir(exist_ok=True)
                for f in ("config.json", "model.safetensors", "tokenizer.json", "vocab.txt", "pytorch_model.bin", "flax_model.msgpack"):
                    (src / name / f).write_bytes(b"x" * 10)
                (src / name / "onnx").mkdir(exist_ok=True)
                (src / name / "onnx" / "model.onnx").write_bytes(b"x" * 10)
                (src / name / ".cache").mkdir(exist_ok=True)
            stage(src, dst)
            for name in (RERANKER_NAME, NLI_NAME, "bge-small-en-v1.5", "pubmedbert-base-embeddings"):
                files = {p.name for p in (dst / name).rglob("*") if p.is_file()}
                self.assertIn("model.safetensors", files)
                self.assertTrue({"pytorch_model.bin", "flax_model.msgpack", "model.onnx"}.isdisjoint(files), files)
                self.assertFalse((dst / name / "onnx").exists() or (dst / name / ".cache").exists())


class TestSmokeScriptCli(unittest.TestCase):
    def test_help_runs_without_loading_anything(self) -> None:
        out = subprocess.run([sys.executable, "-m", "scripts.smoke_test_models", "--help"], cwd=REPO, capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("--models-dir", out.stdout)
        self.assertIn("OFFLINE", out.stdout)


# --------------------------------------------------------------------------- #
# Pipelines on the mock
# --------------------------------------------------------------------------- #
def _build_db(root: Path, articles: list[dict]) -> Path:
    from pubmed.ingest import build_pubmed_index

    (root / "snap").mkdir(exist_ok=True)
    write_records(root / "snap" / "a.jsonl", articles)
    (root / "ids.txt").write_text("\n".join(a["pmcid"] for a in articles) + "\n", encoding="utf-8")
    build_pubmed_index(root / "snap", root / "ids.txt", root / "p.sqlite")
    return root / "p.sqlite"


def _article(pmcid: str, pmid: str, title: str, abstract: str, pub_type: str = "Journal Article") -> dict:
    return {"pmcid": pmcid, "pmid": pmid, "pub_year": 2020, "pub_month": 1, "pub_type": pub_type, "journal": "J", "title": title, "abstract": abstract}


class _PrefersB(DeterministicMockSuite):
    """Dense and cross-encoder scores both favour the document whose title contains 'cardiac'."""

    def embed_query(self, texts):  # noqa: ANN001
        return [[1.0, 0.0] for _ in texts]

    def embed_documents(self, texts):  # noqa: ANN001
        return [[1.0, 0.0] if "cardiac" in t.lower() else [0.0, 1.0] for t in texts]

    def rerank(self, query, passages):  # noqa: ANN001
        return [1.0 if "cardiac" in p.lower() else 0.0 for p in passages]


class TestNeuralStages(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _conn(self, articles: list[dict]):
        import sqlite3

        conn = sqlite3.connect(_build_db(self.root, articles))
        conn.row_factory = sqlite3.Row
        self.addCleanup(conn.close)
        return conn

    def test_t166_fuses_dense_and_cross_encoder_rankings_with_the_lexical_one(self) -> None:
        from pubmed.task166_provenance import retrieve_provenance_candidates

        conn = self._conn([
            _article("PMC1", "1", "Dapagliflozin heart failure", "Dapagliflozin heart failure dapagliflozin heart failure outcomes."),
            _article("PMC2", "2", "Cardiac outcomes", "Cardiac outcomes with dapagliflozin in heart failure."),
        ])
        q = "dapagliflozin heart failure"
        lexical = retrieve_provenance_candidates(conn, q, llm=_PrefersB(), neural=False)
        fused = retrieve_provenance_candidates(conn, q, llm=_PrefersB(), neural=True)
        self.assertEqual(lexical[0]["pmcid"], "PMC1")  # BM25 prefers the title match
        self.assertEqual(fused[0]["pmcid"], "PMC2")  # two neural rankings outvote one lexical ranking
        self.assertIn("dense_score", fused[0])
        with mock.patch.dict(os.environ, {"SPARK_NEURAL_RETRIEVAL": "0"}):
            self.assertEqual(retrieve_provenance_candidates(conn, q, llm=_PrefersB())[0]["pmcid"], "PMC1")

    def test_t199_finds_the_conflicting_source_and_applies_the_relevance_floor(self) -> None:
        from pubmed.task199_synthesis import synthesize_grounded_response

        conn = self._conn([
            _article("PMC1", "11", "Aspirin and adenoma recurrence",
                     "Daily aspirin significantly reduced the recurrence of colorectal adenomas in trial participants. "
                     "Quarterly newsletters were mailed to every participant household.", "Randomized Controlled Trial"),
            _article("PMC2", "22", "Aspirin adenoma second trial",
                     "Daily aspirin did not reduce the recurrence of colorectal adenomas in trial participants.", "Randomized Controlled Trial"),
        ])
        syn = synthesize_grounded_response(conn, "Does aspirin reduce the recurrence of colorectal adenomas?", llm=DeterministicMockSuite())
        ids = {r["record_id"] for r in syn["references"]}
        self.assertEqual(ids, {"PMID: 11", "PMID: 22"})  # both sides of the disagreement are cited (abstract text -> PMID)
        self.assertEqual(len(syn["conflicts"]), 1)
        self.assertGreaterEqual(syn["conflicts"][0]["p_contradiction"], 0.7)
        self.assertFalse(any("newsletters" in s["text"] for s in syn["sentences"]))  # irrelevant sentence never selected

    def test_t199_entailment_premise_never_includes_the_following_sentence(self) -> None:
        from pubmed.task199_synthesis import _window

        sents = ["First sentence here.", "Second sentence here.", "Third sentence here."]
        self.assertEqual(_window(sents, 0), "First sentence here.")
        self.assertEqual(_window(sents, 1), "First sentence here. Second sentence here.")  # previous + current, not next

    def test_t67_embeds_variables_as_queries_and_candidates_as_documents(self) -> None:
        from dbgap.task67_normalize import DEFAULT_VOCAB_INDEX, normalize_variable

        calls: list[str] = []

        class Spy(DeterministicMockSuite):
            def embed_query(self, texts):  # noqa: ANN001
                calls.append("query")
                return super().embed_query(texts)

            def embed_documents(self, texts):  # noqa: ANN001
                calls.append("documents")
                return super().embed_documents(texts)

        row = {"phv": "phv1", "name": "FBG", "description": "Fasting blood glucose", "units": "mg/dL"}
        normalize_variable(row, DEFAULT_VOCAB_INDEX, suite=Spy())
        self.assertEqual(calls, ["query", "documents"])


if __name__ == "__main__":
    unittest.main()
