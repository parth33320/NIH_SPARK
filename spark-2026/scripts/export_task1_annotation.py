"""
Export real dbGaP variables for hand annotation (Task 1 / Task 67 gold codes), as a CSV with blank answer columns.
    python -m scripts.export_task1_annotation [--n 50] [--seed 2027] [--db index/dbgap.sqlite] [--out annotation/...csv]

Selection (deterministic for a given seed, no model needed):
  * the official Task 1 sample rows are excluded (by variable accession, and by study + variable name);
  * identifier / bookkeeping variables are excluded (subject or sample IDs, consent group, dates): they have no concept;
  * the description must have some content (at least 2 words);
  * at most one variable per study, and no two with the same description, so the set spans many studies;
  * quotas per routed domain (lab_test / medication / demographic / condition) so it is not all one kind of variable.
Within those rules variables are picked in the order of sha1(seed + accession), i.e. a seeded random sample.

Fill in, per row: the `*_targets` columns as "code | preferred term", several separated by " ; ", `mapping_type`
(exact / related / related/compound / blank for none) and any `notes`. Leave every target blank for ONT_NONE.

The CSV holds real dbGaP metadata for local evaluation only: the default folder (spark-2026/annotation/) is git-ignored,
and the script refuses to write to a path git would track. It is written as UTF-8 with a BOM so Excel opens it correctly.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

from dbgap.task67_normalize import route_semantic_type
from dbgap.task67_query import clean_variable_query

SPARK_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLE = Path.home() / "Downloads" / "nih_spark_data" / "dbGaP_task1_sample_submission.jsonl.txt"
DEFAULT_OUT = SPARK_DIR / "annotation" / "task1_annotation_50.csv"
QUOTA_SHARE = {"lab_test": 0.30, "condition": 0.30, "medication": 0.20, "demographic": 0.20}
_BOOKKEEPING_NAME = re.compile(
    r"(?i)(?:^|[_\s])(?:id|ids|subjid|sampid|dbgap|consent|guid|uid|date|dt|filename|batch|plate|well)(?:$|[_\s\d])"
)
_BOOKKEEPING_DESC = re.compile(r"(?i)\bidentifier\b|\bID\b|\bconsent group\b|\bsample name\b|\bde-?identified\b")
COLUMNS = [
    "row", "study_accession", "variable_accession", "variable_name", "variable_description", "units", "value_labels",
    "routed_domain", "cleaned_query",
    "SNOMED_CT_targets", "LOINC_targets", "RxNorm_targets", "UMLS_targets", "mapping_type", "notes",
]


def _base(acc: str) -> str:
    return str(acc or "").split(".")[0].lower()


def _official_exclusions(sample: Path) -> tuple[set[str], set[tuple[str, str]]]:
    phvs: set[str] = set()
    pairs: set[tuple[str, str]] = set()
    if not sample.is_file():
        print(f"WARNING: official sample {sample} not found; its rows cannot be excluded", file=sys.stderr)
        return phvs, pairs
    for line in sample.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sv = json.loads(line)["source_variable"]
        if sv.get("variable_accession"):
            phvs.add(_base(sv["variable_accession"]))
        pairs.add((_base(sv.get("study_accession", "")), str(sv.get("variable_name", "")).lower()))
    return phvs, pairs


def _labels(value_codes: str | None, limit: int = 6) -> str:
    try:
        codes = json.loads(value_codes or "{}")
    except json.JSONDecodeError:
        return ""
    if not isinstance(codes, dict) or not codes:
        return ""
    items = [f"{k}={v}" for k, v in list(codes.items())[:limit]]
    return "; ".join(items) + (f"; ... ({len(codes)} codes)" if len(codes) > limit else "")


def _is_git_tracked_path(path: Path) -> bool:
    """True when git would track `path` (inside the repo and not ignored)."""
    try:
        inside = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=path.parent, capture_output=True, text=True)
    except (FileNotFoundError, NotADirectoryError):
        return False
    if inside.returncode != 0:
        return False  # not in a git checkout
    ignored = subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=path.parent)
    return ignored.returncode != 0


def select_variables(db: Path, n: int, seed: int, sample: Path) -> list[dict[str, str]]:
    skip_phv, skip_pairs = _official_exclusions(sample)
    conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    study_acc = {r["phs"]: r["accession"] or r["phs"] for r in conn.execute("SELECT phs, accession FROM studies")}
    quotas = {d: round(n * s) for d, s in QUOTA_SHARE.items()}
    quotas["condition"] += n - sum(quotas.values())
    pools: dict[str, list[tuple[str, dict[str, str]]]] = {d: [] for d in quotas}
    for v in conn.execute("SELECT phv, phs, accession, name, description, units, value_codes FROM variables"):
        name, desc = str(v["name"] or ""), " ".join(str(v["description"] or "").split())
        if _base(v["phv"]) in skip_phv or (_base(v["phs"]), name.lower()) in skip_pairs:
            continue
        if len(desc.split()) < 2 or _BOOKKEEPING_NAME.search(name) or _BOOKKEEPING_DESC.search(desc):
            continue
        domain = route_semantic_type({"name": name, "description": desc, "units": v["units"], "value_codes": v["value_codes"]})
        key = hashlib.sha1(f"{seed}:{v['accession'] or v['phv']}".encode()).hexdigest()
        pools[domain].append((key, {
            "study_accession": study_acc.get(v["phs"], v["phs"]),
            "variable_accession": v["accession"] or v["phv"],
            "variable_name": name,
            "variable_description": desc,
            "units": str(v["units"] or ""),
            "value_labels": _labels(v["value_codes"]),
            "routed_domain": domain,
            "cleaned_query": clean_variable_query(name, desc),
            "_phs": v["phs"],
        }))
    conn.close()
    used_studies: set[str] = set()
    used_descs: set[str] = set()  # "Medication RxNorm Code" in three studies is one annotation, not three
    picked: list[dict[str, str]] = []
    for domain in ("lab_test", "medication", "demographic", "condition"):  # scarce domains first: they claim studies first
        got = 0
        for _, rec in sorted(pools[domain], key=lambda kv: kv[0]):
            if got >= quotas[domain]:
                break
            desc_key = rec["variable_description"].lower()
            if rec["_phs"] in used_studies or desc_key in used_descs:
                continue
            used_studies.add(rec["_phs"])
            used_descs.add(desc_key)
            picked.append(rec)
            got += 1
        if got < quotas[domain]:
            print(f"WARNING: only {got}/{quotas[domain]} {domain} variables available", file=sys.stderr)
    return picked


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--db", type=Path, default=SPARK_DIR / "index" / "dbgap.sqlite")
    ap.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE, help="official Task 1 sample (its rows are excluded)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args(argv)
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if _is_git_tracked_path(out):
        print(f"Refusing to write {out}: git would track it. Use the git-ignored spark-2026/annotation/ folder.", file=sys.stderr)
        return 2
    rows = select_variables(args.db, args.n, args.seed, args.sample)
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for i, rec in enumerate(rows, start=1):
            w.writerow({**rec, "row": i, **{c: "" for c in COLUMNS[9:]}})
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["routed_domain"]] = counts.get(r["routed_domain"], 0) + 1
    print(f"wrote {len(rows)} variables from {len({r['_phs'] for r in rows})} studies to {out}")
    print(f"by routed domain: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
