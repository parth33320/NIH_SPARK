"""
Score Task 100 against the OFFICIAL sample answers on a real index, and explain every miss.

    python -m scripts.eval_task100_sample --db index/dbgap.sqlite --sample <dbGaP_Task2_sample_submission.jsonl.txt> [--strict-age]

The sample lists are partial ("some may omit relevant studies"), so precision here is a lower bound; recall of the official
studies and the reason each one was missed are the useful numbers. Binary-relevance NDCG uses the full returned list (the FAQ
sets no cutoff).
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path

os.environ.setdefault("SPARK_MODEL_BACKEND", "mock")

from common.metrics import compute_ndcg  # noqa: E402
from dbgap.task100_feasibility import evaluate_cohort_query, verify_study_against_predicates  # noqa: E402

DEFAULT_SAMPLE = Path.home() / "Downloads" / "nih_spark_data" / "dbGaP_Task2_sample_submission.jsonl.txt"


def evaluate(db: Path, sample: Path, strict_age: bool = False, show_misses: int = 4, min_partial_fraction: float | None = None) -> dict[str, dict]:
    rows = [json.loads(line) for line in sample.read_text(encoding="utf-8").splitlines() if line.strip()]
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    in_index = {r["accession"] for r in conn.execute("SELECT accession FROM studies")}
    out: dict[str, dict] = {}
    rankings: dict[str, list[str]] = {}
    qrels: dict[str, dict[str, float]] = {}
    for row in rows:
        qid, text = row["metadata"]["info_need_id"], row["metadata"]["info_need"]
        truth = [a for a in row["results"] if a in in_index]
        res = evaluate_cohort_query(db, {"info_need_id": qid, "info_need": text}, strict_age=strict_age, min_partial_fraction=min_partial_fraction)
        ours = [s["accession"] for s in res["studies"]]
        hit = set(ours) & set(truth)
        rankings[qid] = ours
        qrels[qid] = {a: 1.0 for a in truth}
        misses = []
        for acc in [a for a in truth if a not in set(ours)][:show_misses]:
            st = conn.execute("SELECT * FROM studies WHERE accession = ?", (acc,)).fetchone()
            failed = [p.get("raw") or p["type"] for p in res["predicates"] if not verify_study_against_predicates(conn, st, [p], strict_age=strict_age)[0]]
            misses.append((acc, failed))
        out[qid] = {
            "predicates": [f"{p['type']}:{p.get('value') or (p.get('min'), p.get('max'))}" for p in res["predicates"]],
            "returned": len(ours), "official": len(truth), "hits": len(hit),
            "full": sum(1 for s in res["studies"] if s.get("matched") == s.get("total")),
            "ndcg": compute_ndcg({qid: ours}, {qid: qrels[qid]}), "ndcg10": compute_ndcg({qid: ours}, {qid: qrels[qid]}, k=10),
            "recall": len(hit) / len(truth) if truth else None,
            "precision_lower_bound": len(hit) / len(ours) if ours else None,
            "misses": misses,
            "unverifiable": res.get("unverifiable", []),
        }
    out["_ndcg"] = {"ndcg": compute_ndcg(rankings, qrels), "ndcg10": compute_ndcg(rankings, qrels, k=10)}  # type: ignore[dict-item]
    conn.close()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Path(__file__).resolve().parent.parent / "index" / "dbgap.sqlite")
    ap.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    ap.add_argument("--strict-age", action="store_true")
    ap.add_argument("--min-partial-fraction", type=float, default=None, help="1.0 = full matches only (filter); default: the module setting")
    a = ap.parse_args(argv)
    res = evaluate(a.db, a.sample, a.strict_age, min_partial_fraction=a.min_partial_fraction)
    agg = res.pop("_ndcg")  # type: ignore[arg-type]
    for qid, r in res.items():
        rec = "n/a" if r["recall"] is None else f"{r['recall']:.2f}"
        prec = "n/a" if r["precision_lower_bound"] is None else f"{r['precision_lower_bound']:.2f}"
        print(f"{qid}: returned={r['returned']:4d} full={r['full']:4d} official={r['official']:3d} hits={r['hits']:3d} recall={rec} precision>={prec} ndcg={r['ndcg']:.3f} ndcg@10={r['ndcg10']:.3f}")
        print(f"      predicates: {r['predicates']}")
        if r["unverifiable"]:
            print(f"      unverifiable (kept, reported): {r['unverifiable']}")
        for acc, failed in r["misses"]:
            print(f"      MISSED {acc}: fails {failed}")
    recalls = [r["recall"] for r in res.values() if r["recall"] is not None]
    print(f"mean over the {len(res)} sample queries: NDCG={agg['ndcg']:.3f} NDCG@10={agg['ndcg10']:.3f} recall={sum(recalls) / len(recalls):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
