"""
Smoke test: run all four real models OFFLINE on small biomedical examples and print their scores / labels.

    python -m scripts.smoke_test_models [--models-dir DIR] [--embedder bge-small-en-v1.5|pubmedbert-base-embeddings|both]
                                         [--no-pipeline]

Offline is enforced, not assumed: HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE are set, weights come only from --models-dir
(default $SPARK_MODELS_DIR, else ./models, else ../models) and any attempt to open a network connection raises.
Exit code 0 only if every expectation below holds.
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
import tempfile
import time
from pathlib import Path

os.environ["SPARK_MODEL_BACKEND"] = "real"
HERE = Path(__file__).resolve().parent.parent


def _default_models_dir() -> str:
    for cand in (os.environ.get("SPARK_MODELS_DIR"), HERE / "models", HERE.parent / "models"):
        if cand and Path(cand).is_dir():
            return str(cand)
    return str(HERE / "models")


def _block_network() -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise RuntimeError("network access attempted during the offline smoke test")

    socket.socket.connect = refuse  # type: ignore[method-assign,assignment]
    socket.create_connection = refuse  # type: ignore[assignment]


class Report:
    def __init__(self) -> None:
        self.failures: list[str] = []

    def check(self, ok: bool, label: str) -> None:
        print(f"    [{'PASS' if ok else 'FAIL'}] {label}")
        if not ok:
            self.failures.append(label)


# ---- biomedical examples ---------------------------------------------------------------------------------------
QUERY = "Which drug lowers blood glucose in patients with type 2 diabetes?"
PASSAGES = [
    ("relevant   ", "Metformin significantly reduced fasting plasma glucose and HbA1c in adults with type 2 diabetes."),
    ("related    ", "Dapagliflozin reduced worsening heart failure or cardiovascular death in patients with reduced ejection fraction."),
    ("irrelevant ", "CRISPR-Cas9 introduces double-strand breaks at genomic loci specified by a guide RNA."),
]
# Task 199: a source passage, the claim an answer sentence would make, and what the NLI model should say
PREMISE = "Metformin significantly reduced HbA1c by 1.2% compared with placebo (p<0.001) in adults with type 2 diabetes."
NLI_CASES = [
    ("entailment", "Metformin lowers HbA1c compared with placebo."),
    ("contradiction", "Metformin did not change HbA1c compared with placebo."),
    ("neutral", "The participants were recruited from three university hospitals."),
]
# Task 199 conflict check: two sources that disagree
CONFLICT_A = "Daily low-dose aspirin significantly reduced the recurrence of colorectal adenomas."
CONFLICT_B = "Daily low-dose aspirin did not reduce the recurrence of colorectal adenomas."


def run_embedders(names: list[str], models_dir: str, rep: Report) -> None:
    from common.local_llm import load_offline_llm
    from common.model_registry import get_embedder_spec

    print("\n[1] Embeddings: query vs 3 passages (cosine)")
    for name in names:
        os.environ["SPARK_EMBEDDER"] = name
        suite = load_offline_llm()
        spec = get_embedder_spec(name)
        t0 = time.time()
        qv = suite.embed_query([QUERY])[0]
        dv = suite.embed_documents([p for _, p in PASSAGES])
        scores = [suite.cosine_similarity(qv, d) for d in dv]
        norm = sum(x * x for x in qv) ** 0.5
        print(f"  {name} ({spec.license}) pooling={spec.pooling} query_prefix={'yes' if spec.query_prefix else 'no'} "
              f"dim={len(qv)} |q|={norm:.3f}  [{time.time() - t0:.1f}s incl. load]")
        for (tag, text), s in zip(PASSAGES, scores):
            print(f"    {s:6.3f}  {tag} {text[:78]}")
        rep.check(scores.index(max(scores)) == 0, f"{name}: the relevant passage ranks first")
        rep.check(scores[0] > scores[2], f"{name}: relevant scores above irrelevant")
        if spec.query_prefix:  # prove the prefix goes on queries only
            cos = suite.cosine_similarity
            plain_q = suite._encode([QUERY])[0]  # type: ignore[attr-defined]
            plain_d = suite._encode([PASSAGES[0][1]])[0]  # type: ignore[attr-defined]
            prefixed_d = suite._encode([spec.query_prefix + PASSAGES[0][1]])[0]  # type: ignore[attr-defined]
            rep.check(cos(plain_q, qv) < 0.9999, f"{name}: query prefix changes the query vector (cos to unprefixed = {cos(plain_q, qv):.4f})")
            rep.check(cos(plain_d, dv[0]) > 0.9999 > cos(prefixed_d, dv[0]),
                      f"{name}: documents are embedded without the prefix (cos to unprefixed {cos(plain_d, dv[0]):.4f}, to prefixed {cos(prefixed_d, dv[0]):.4f})")


def run_reranker(rep: Report) -> None:
    from common.local_llm import load_offline_llm

    suite = load_offline_llm()
    print("\n[2] Cross-encoder reranker ms-marco-MiniLM-L6-v2: (query, passage) relevance")
    texts = [p for _, p in PASSAGES]
    logits, probs = suite.rerank_logits(QUERY, texts), suite.rerank(QUERY, texts)  # type: ignore[attr-defined]
    for (tag, text), lg, pr in zip(PASSAGES, logits, probs):
        print(f"    logit={lg:7.2f}  sigmoid={pr:6.3f}  {tag} {text[:70]}")
    rep.check(probs.index(max(probs)) == 0, "reranker: the relevant passage ranks first")
    rep.check(probs[0] > 0.5 > probs[2], "reranker: relevant > 0.5 > irrelevant")


def run_nli(rep: Report) -> None:
    from common.local_llm import load_offline_llm

    suite = load_offline_llm()
    print("\n[3] NLI nli-deberta-v3-xsmall (Task 199 entailment gate): premise = source passage")
    print(f"    premise: {PREMISE}")
    for expected, hyp in NLI_CASES:
        probs = suite.nli_probs(PREMISE, hyp)
        label = max(probs, key=probs.get)  # type: ignore[arg-type]
        print(f"    expected={expected:13s} predicted={label:13s} "
              f"contradiction={probs['contradiction']:.3f} entailment={probs['entailment']:.3f} neutral={probs['neutral']:.3f}  <- {hyp}")
        rep.check(label == expected, f"nli: '{hyp[:48]}...' -> {expected}")
    print("\n[4] NLI conflict check (Task 199): two sources that disagree")
    ab, ba = suite.nli_probs(CONFLICT_A, CONFLICT_B), suite.nli_probs(CONFLICT_B, CONFLICT_A)
    print(f"    A: {CONFLICT_A}\n    B: {CONFLICT_B}")
    print(f"    P(contradiction) A->B={ab['contradiction']:.3f}  B->A={ba['contradiction']:.3f}  (stage threshold 0.7)")
    rep.check(max(ab["contradiction"], ba["contradiction"]) >= 0.7, "nli: disagreeing sources are flagged as a conflict")
    agree = suite.nli_probs(CONFLICT_A, "Aspirin reduced adenoma recurrence.")
    rep.check(agree["contradiction"] < 0.1 and agree["entailment"] > 0.5, "nli: agreeing statements are not flagged")


def run_pipeline(rep: Report) -> None:
    """The same models inside the real Task 166 / Task 199 code paths, on a three-article synthetic index."""
    from common.io_adapters import write_records
    from common.local_llm import load_offline_llm
    from pubmed.ingest import build_pubmed_index
    from pubmed.task166_provenance import retrieve_provenance_candidates
    from pubmed.task199_synthesis import synthesize_grounded_response

    print("\n[5] Pipeline: Task 166 retrieval (BM25 + dense + cross-encoder, RRF) and Task 199 (rerank + NLI + conflicts)")
    articles = [
        {"pmcid": "PMC9001", "pmid": "91000001", "pub_year": 2018, "pub_month": 3, "pub_type": "Randomized Controlled Trial",
         "title": "Aspirin and colorectal adenoma recurrence: a randomized trial",
         "abstract": "In this randomized trial, daily low-dose aspirin significantly reduced the recurrence of colorectal adenomas. "
                     "The benefit was largest in participants without prior polyps."},
        {"pmcid": "PMC9002", "pmid": "92000002", "pub_year": 2020, "pub_month": 6, "pub_type": "Randomized Controlled Trial",
         "title": "Aspirin for prevention of adenomas in a second randomized trial",
         "abstract": "In this multicenter trial, daily low-dose aspirin did not reduce the recurrence of colorectal adenomas. "
                     "Bleeding events were more frequent with aspirin."},
        {"pmcid": "PMC9003", "pmid": "93000003", "pub_year": 2019, "pub_month": 1, "pub_type": "Journal Article",
         "title": "Guide RNA design for CRISPR-Cas9 editing",
         "abstract": "CRISPR-Cas9 introduces double-strand breaks at genomic loci specified by a guide RNA."},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "snap").mkdir()
        write_records(root / "snap" / "a.jsonl", articles)
        (root / "ids.txt").write_text("PMC9001\nPMC9002\nPMC9003\n", encoding="utf-8")
        db = root / "pubmed.sqlite"
        build_pubmed_index(root / "snap", root / "ids.txt", db)
        import sqlite3

        conn = sqlite3.connect(db)
        conn.row_factory = sqlite3.Row
        suite = load_offline_llm()
        query = "Does aspirin reduce colorectal adenoma recurrence?"
        ranked = retrieve_provenance_candidates(conn, query, llm=suite)
        print(f"  Task 166 ranking for: {query}")
        for r in ranked:
            print(f"    {r['pmcid']}  fused={r['score']:.4f}  dense={r.get('dense_score')}  cross-encoder={r.get('rerank_score')}  {r['title'][:50]}")
        rep.check({r["pmcid"] for r in ranked[:2]} == {"PMC9001", "PMC9002"} and "PMC9003" not in {r["pmcid"] for r in ranked[:2]},
                  "pipeline: the two aspirin trials are the top 2 (the CRISPR article shares no terms with the query, so BM25 never retrieves it)")
        syn = synthesize_grounded_response(conn, query, llm=suite)
        conn.close()
        print("  Task 199 selected evidence:")
        for s, ref in zip(syn["sentences"], syn["references"]):
            print(f"    [{ref['reference_id']}] {ref['record_id']:16s} {s['text'][:88]}")
        print(f"  conflicts reported by NLI: {syn['conflicts']}")
        rep.check({r["record_id"] for r in syn["references"]} >= {"PMID: 91000001", "PMID: 92000002"},
                  "pipeline: evidence from both disagreeing trials is cited (abstract text -> PMID)")
        rep.check(bool(syn["conflicts"]), "pipeline: the disagreement between the trials is detected")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", default=None)
    ap.add_argument("--embedder", default="both", help="bge-small-en-v1.5 | pubmedbert-base-embeddings | both")
    ap.add_argument("--no-pipeline", action="store_true", help="skip the Task 166 / 199 pipeline check")
    args = ap.parse_args(argv)

    models_dir = args.models_dir or _default_models_dir()
    os.environ["SPARK_MODELS_DIR"] = models_dir
    _block_network()
    import torch
    import transformers

    from common.model_registry import EMBEDDERS

    from common import model_backend  # noqa: F401  (sets the offline environment before any model is loaded)

    names = list(EMBEDDERS) if args.embedder == "both" else [args.embedder]
    print(f"models dir : {models_dir}")
    print(f"offline    : HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE', '0')} TRANSFORMERS_OFFLINE={os.environ.get('TRANSFORMERS_OFFLINE', '0')} "
          f"local_files_only=True, safetensors only; sockets blocked")
    print(f"runtime    : python {sys.version.split()[0]}, torch {torch.__version__}, transformers {transformers.__version__}, threads={torch.get_num_threads()}")

    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1"
    rep = Report()
    t0 = time.time()
    run_embedders(names, models_dir, rep)
    run_reranker(rep)
    run_nli(rep)
    if not args.no_pipeline:
        run_pipeline(rep)
    print(f"\n{'ALL CHECKS PASSED' if not rep.failures else f'{len(rep.failures)} CHECK(S) FAILED'}  ({time.time() - t0:.1f}s)")
    for f in rep.failures:
        print("  FAILED:", f)
    return 1 if rep.failures else 0


if __name__ == "__main__":
    sys.exit(main())
