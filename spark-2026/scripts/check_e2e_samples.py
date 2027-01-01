"""
End-to-end schema check of all four tasks against the OFFICIAL sample files (run with the real models, offline).
    python -m scripts.check_e2e_samples --data-dir $SPARK_DATA_ROOT [--dbgap-index DIR] [--pubmed-index DIR] [--vocab-index DIR]

1. The four official sample submissions must pass our strict validators unchanged (our schema == their schema).
2. Each task is run through its production entry point (the same functions run.sh calls) on the information needs / variables
   of the official samples, and every output line is re-validated. Extra checks per task:
     67   ONT_NONE is exactly {"ONT_NONE": []} and only appears with the flag; accessions are echoed verbatim; mapping_type is allowed
     100  `results` is [] or versioned phs accessions, none of them a study whose accession is NULL in the index
     166  at most 5 identifiers, PMID:/PMCID: prefixes, no duplicates
     199  "Unanswerable" or the full structure; body <= 100 words; every citation id resolves; abstract excerpts cite PMID:,
          full-text excerpts cite PMCID:
Exit code 0 only when every check passes. Prints a compact table; details go to stdout.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from common.index_paths import DBGAP_DB_NAME, PUBMED_DB_NAME, VOCAB_DB_NAME  # noqa: E402
from common.submission_schema import (  # noqa: E402
    SchemaValidationError, validate_task100, validate_task166, validate_task199, validate_task67,
)

SAMPLES = {
    67: "dbGaP_task1_sample_submission.jsonl.txt",
    100: "dbGaP_Task2_sample_submission.jsonl.txt",
    166: "PM_PMC_Task1_Sample_Submission.jsonl.txt",
    199: "PM_PMC_Task2_Sample_Submission.jsonl.txt",
}
VALIDATE = {67: lambda r: validate_task67(r, emit_ont_none=True), 100: validate_task100, 166: validate_task166, 199: validate_task199}
ALLOWED_TYPES = {"exact", "related", "related/compound", ""}
# Places where NLM's own sample files disagree with NLM's written spec (checked against the Task descriptions and the SOP).
# Our output follows the written spec; the input reader tolerates the sample's spelling. Anything else is a real failure.
KNOWN_SAMPLE_DEVIATIONS = {
    166: ("unexpected=['request']",),  # sample line 5 spells the question key `request`; the spec says `info_need`
    # Task 199: NLM's three documents disagree about `references`. The sample FILE uses the key `record_id` with demo values like
    # "PMID: x, PMCID: y." and bibliographic lines in the References section; the Task 2 DESCRIPTION names the key `citation`;
    # the SOP shows "[1] PMID: x. Abstract excerpt: ...". We emit `record_id` (sample file) with the SOP's section layout.
    # Open question for NLM / the official validator (see SUBMISSION_DOCS.md).
    199: ("record_id must be 'PMID: <id>' or 'PMCID: PMC<id>'", "missing from the References section"),
}
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' :: ' + detail) if detail else ''}", flush=True)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def validate_all(task: int, rows: list[dict], label: str) -> bool:
    bad = []
    for i, r in enumerate(rows, start=1):
        try:
            VALIDATE[task](r)
        except SchemaValidationError as exc:
            bad.append(f"line {i}: {exc}")
    check(f"task {task}: {label} ({len(rows)} records) pass the strict validator", not bad, "; ".join(bad[:2]))
    return not bad


def need_only(rows: list[dict]) -> list[dict]:
    return [{"metadata": r["metadata"]} for r in rows]


def words(text: str) -> int:
    return len(text.split())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--data-dir", type=Path, default=Path(os.environ.get("SPARK_DATA_ROOT", ".")))
    ap.add_argument("--dbgap-index", type=Path, default=Path("index"))
    ap.add_argument("--pubmed-index", type=Path, default=None, help="folder holding pubmed.sqlite (default: --dbgap-index)")
    ap.add_argument("--vocab-index", type=Path, default=None, help="folder holding vocab.sqlite (default: --dbgap-index)")
    ap.add_argument("--only", type=int, nargs="*", default=[67, 100, 166, 199])
    a = ap.parse_args(argv)
    pub_dir, voc_dir = a.pubmed_index or a.dbgap_index, a.vocab_index or a.dbgap_index
    samples = {t: read_jsonl(a.data_dir / n) for t, n in SAMPLES.items()}

    print("== 1. official sample files against our validators")
    for t, rows in samples.items():
        errors = []
        for i, r in enumerate(rows, start=1):
            try:
                VALIDATE[t](r)
            except SchemaValidationError as exc:
                errors.append((i, str(exc)))
        known = [(i, e) for i, e in errors if any(pat in e for pat in KNOWN_SAMPLE_DEVIATIONS.get(t, ()))]
        unknown = [(i, e) for i, e in errors if (i, e) not in known]
        check(f"task {t}: official sample rows ({len(rows)}) pass the strict validator"
              + (f" except {len(known)} documented deviation(s) in the sample itself" if known else ""), not unknown,
              "; ".join(f"line {i}: {e}" for i, e in unknown[:2]))
        for i, e in known:
            print(f"     WARN official sample line {i}: {e}")

    work = Path(tempfile.mkdtemp(prefix="spark_e2e_"))
    from common.local_llm import load_offline_llm

    suite = load_offline_llm()
    print(f"== model backend: {type(suite).__name__} (SPARK_MODEL_BACKEND={os.environ.get('SPARK_MODEL_BACKEND', '(unset)')})")

    if 67 in a.only:
        print("== 2a. Task 67 (variables of the official sample; vocabularies in the index: see below)")
        from dbgap.task67_normalize import run_task67

        vocab_db = voc_dir / VOCAB_DB_NAME
        inp = work / "variables.jsonl"
        write_jsonl(inp, [{"metadata": r["metadata"], "source_variable": r["source_variable"]} for r in samples[67]])
        for flag in (False, True):
            out = work / f"t67_{flag}.jsonl"
            run_task67(a.dbgap_index / DBGAP_DB_NAME, inp, out, vocab_db=vocab_db, emit_ont_none=flag)
            rows = read_jsonl(out)
            validate_all_ok = True
            try:
                for r in rows:
                    validate_task67(r, emit_ont_none=flag)
            except SchemaValidationError as exc:
                validate_all_ok = False
                check(f"task 67: output (emit_ont_none={flag}) validates", False, str(exc))
            if validate_all_ok:
                check(f"task 67: output (emit_ont_none={flag}) validates ({len(rows)} rows)", True)
            echoed = all(o["source_variable"] == {k: s["source_variable"][k] for k in o["source_variable"]} for o, s in zip(rows, samples[67]))
            check(f"task 67: accessions/names echoed verbatim (emit_ont_none={flag})", echoed and len(rows) == len(samples[67]))
            none_rows = [r for r in rows if "ONT_NONE" in r["mapping_targets"]]
            shape_ok = all(r["mapping_targets"] == {"ONT_NONE": []} for r in none_rows)
            if flag:
                check("task 67: ONT_NONE rows are exactly {'ONT_NONE': []} (FAQ B3.7 shorthand, valid JSON)", shape_ok, f"{len(none_rows)} rows")
            else:
                check("task 67: no ONT_NONE row without the flag; unmapped rows use mapping_type ''", not none_rows and all(
                    r["mapping_targets"]["mapping_type"] in ALLOWED_TYPES for r in rows))

    if 100 in a.only:
        print("== 2b. Task 100 (the 6 official information needs, real dbGaP index)")
        from dbgap.task100_feasibility import run_task100

        db = a.dbgap_index / DBGAP_DB_NAME
        inp, out = work / "q100.jsonl", work / "t100.jsonl"
        write_jsonl(inp, need_only(samples[100]))
        run_task100(db, inp, out)
        rows = read_jsonl(out)
        validate_all(100, rows, "pipeline output")
        conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
        null_acc = {r[0] for r in conn.execute("SELECT phs FROM studies WHERE accession IS NULL")}
        valid_acc = {r[0] for r in conn.execute("SELECT accession FROM studies WHERE accession IS NOT NULL")}
        conn.close()
        returned = {x for r in rows for x in r["results"]}
        check("task 100: every returned accession exists in the index and is versioned", returned <= valid_acc, f"{len(returned)} distinct")
        check(f"task 100: studies with accession NULL ({len(null_acc)} in this index) never returned", not (returned & null_acc))
        check("task 100: one output row per information need, same ids in order",
              [r["metadata"]["info_need_id"] for r in rows] == [r["metadata"]["info_need_id"] for r in samples[100]])
        unmet = work / "q100_empty.jsonl"
        write_jsonl(unmet, [{"metadata": {**samples[100][0]["metadata"], "info_need_id": "x", "info_need": "Find hello there studies"}}])
        run_task100(db, unmet, work / "t100e.jsonl")
        check("task 100: an unsatisfiable/unparseable need gives results == []", read_jsonl(work / "t100e.jsonl")[0]["results"] == [])

    pub_db = pub_dir / PUBMED_DB_NAME
    if (166 in a.only or 199 in a.only) and not pub_db.is_file():
        check("tasks 166/199: pubmed.sqlite present", False, f"missing {pub_db}")
    else:
        if 166 in a.only:
            print(f"== 2c. Task 166 (official PubMed/PMC Task 1 queries; index {pub_db})")
            from pubmed.task166_provenance import run_task166

            inp, out = work / "q166.jsonl", work / "t166.jsonl"
            write_jsonl(inp, need_only(samples[166]))
            run_task166(pub_db, inp, out, top_k=5)
            rows = read_jsonl(out)
            validate_all(166, rows, "pipeline output")
            check("task 166: at most 5 ranked identifiers per need", all(len(r["response"]) <= 5 for r in rows),
                  f"sizes={[len(r['response']) for r in rows]}")
        if 199 in a.only:
            print(f"== 2d. Task 199 (official PubMed/PMC Task 2 queries; index {pub_db})")
            from pubmed.task199_synthesis import run_task199

            inp, out = work / "q199.jsonl", work / "t199.jsonl"
            write_jsonl(inp, need_only(samples[199]))
            run_task199(pub_db, inp, out)
            rows = read_jsonl(out)
            validate_all(199, rows, "pipeline output")
            marker = "\nReferences\n"
            body_ok = cite_ok = True
            for r in rows:
                if r["response_str"] == "Unanswerable":
                    continue
                body = r["response_str"].split(marker)[0]
                body_ok &= words(body) <= 100
                for ref in r["references"]:
                    cite_ok &= ref["record_id"].startswith(("PMID: ", "PMCID: PMC"))
            check("task 199: body <= 100 words", body_ok)
            check("task 199: every reference is cited as 'PMID: <id>' or 'PMCID: PMC<id>'", cite_ok)
            print("  answers:", [("Unanswerable" if r["response_str"] == "Unanswerable" else f"{len(r['sentences'])} sentences") for r in rows])

    failed = [n for n, ok, _ in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed" + (f"; FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
