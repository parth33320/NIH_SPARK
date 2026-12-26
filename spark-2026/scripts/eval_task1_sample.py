"""
Score Task 67 against the OFFICIAL sample rows using a real vocab.sqlite (run after scripts/build_vocab_index.py).
    python -m scripts.eval_task1_sample [--index-dir DIR] [--sample FILE]

Per row: is the official code the top candidate (exact-set match, which is what scoring rewards), is it anywhere in the
retrieved candidates (recall of the lexical stage), and what we would submit. Use it to calibrate EXACT_THRESHOLD /
RELATED_THRESHOLD / MULTI_MARGIN in dbgap/task67_vocab.py. The sample is 13 rows: a sanity check, not a benchmark.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from common.index_paths import VOCAB_DB_NAME, resolve_index_dir
from common.local_llm import load_offline_llm
from common.vocab_index import VocabIndex
from dbgap.task67_vocab import CANDIDATES_PER_VOCAB, PREFERRED, normalize_variable_indexed

DEFAULT_SAMPLE = Path.home() / "Downloads" / "nih_spark_data" / "dbGaP_task1_sample_submission.jsonl.txt"
_KEYS = {"SNOMED_CT": "SNOMED_CT_targets", "LOINC": "LOINC_targets", "RxNorm": "RxNorm_targets", "UMLS": "UMLS_targets"}


def _codes(targets: dict) -> dict[str, set[str]]:
    return {v: {t.split("|")[0].strip() for t in targets.get(k, [])} for v, k in _KEYS.items() if targets.get(k)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", type=Path, default=None)
    ap.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    args = ap.parse_args(argv)
    db = (args.index_dir or Path(os.environ.get("SPARK_INDEX_DIR") or Path(__file__).resolve().parent.parent / "index")) / VOCAB_DB_NAME
    vocab = VocabIndex(db)
    suite = load_offline_llm()
    rows = [json.loads(x) for x in args.sample.read_text(encoding="utf-8").splitlines() if x.strip()]
    exact = retrieved = 0
    for r in rows:
        sv, gold = r["source_variable"], _codes(r["mapping_targets"])
        var = {"phv": sv["variable_accession"], "name": sv["variable_name"], "description": sv["variable_description"]}
        got = normalize_variable_indexed(var, vocab, suite)
        mine = {v: {t.split("|")[0].strip() for t in ts} for v, ts in got["targets"].items()}
        pool = {v: {c.code for c in vocab.search(f"{var['name']} {var['description']}", v, CANDIDATES_PER_VOCAB)} for v in (*PREFERRED, "UMLS")}
        in_pool = all(codes <= pool.get(v, set()) for v, codes in gold.items()) if gold else True
        ok = mine == gold
        exact += ok
        retrieved += in_pool
        print(f"{'OK  ' if ok else 'MISS'} {sv['variable_name']:<14} gold={gold or 'ONT_NONE'} ours={mine or 'ONT_NONE'} "
              f"type={got['mapping_type'] or '-'} conf={got['confidence']} in_candidates={in_pool}")
    n = len(rows)
    print(f"\nexact-set match {exact}/{n}; gold inside the lexical candidates {retrieved}/{n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
