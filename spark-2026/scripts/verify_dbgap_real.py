"""
Verification run against the REAL dbgap.tar.gz (never builds the full index).

    python -m scripts.verify_dbgap_real --archive <dbgap.tar.gz> --max-studies 200 \
        [--extra-study-dir <dir holding an extracted phs001954.v2.p1/>]

Builds a throw-away index from the first N studies (plus optional extracted study directories),
then reports: which file type carries numeric stats, how many studies have numeric age bounds,
unit coverage, and the Task 100 result for the official lung adenocarcinoma query.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sqlite3
import tempfile
from pathlib import Path

os.environ.setdefault("SPARK_MODEL_BACKEND", "mock")

from common.io_adapters import read_records, write_records  # noqa: E402
from dbgap.ingest import build_dbgap_index  # noqa: E402
from dbgap.task100_feasibility import run_task100  # noqa: E402

OFFICIAL_QUERY = (
    "Find dbGaP studies involving adult participants with lung adenocarcinoma as the primary disease, where "
    "participant-level data include a history of smoking or smoking exposure and whole genomic sequences."
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--max-studies", type=int, default=200)
    ap.add_argument("--extra-study-dir", type=Path, action="append", default=[])
    ap.add_argument("--keep", type=Path, default=None, help="write the verification index here instead of a temp dir")
    args = ap.parse_args()

    workdir = Path(tempfile.mkdtemp()) if args.keep is None else args.keep
    workdir.mkdir(parents=True, exist_ok=True)
    db = workdir / "verify.sqlite"
    db.unlink(missing_ok=True)

    counts = build_dbgap_index(args.archive, db, max_studies=args.max_studies)
    conn = sqlite3.connect(db)
    subset_with_age = conn.execute(
        "SELECT COUNT(DISTINCT phs) FROM variables WHERE age_min_years IS NOT NULL OR age_max_years IS NOT NULL"
    ).fetchone()[0]
    subset_studies = conn.execute("SELECT COUNT(*) FROM studies").fetchone()[0]
    conn.close()
    for extra in args.extra_study_dir:
        build_dbgap_index(extra, db)  # appends into the same index (INSERT OR REPLACE)

    conn = sqlite3.connect(db)
    q = lambda sql: conn.execute(sql).fetchall()  # noqa: E731
    report = {
        "subset_studies": subset_studies,
        "subset_studies_with_numeric_age_bounds": subset_with_age,
        "index_studies_total": q("SELECT COUNT(*) FROM studies")[0][0],
        "variables_total": q("SELECT COUNT(*) FROM variables")[0][0],
        "variables_with_numeric_min_max": q("SELECT COUNT(*) FROM variables WHERE min_val IS NOT NULL")[0][0],
        "variable_stats_rows": q("SELECT COUNT(*) FROM variable_stats")[0][0],
        "age_variables_with_bounds": q("SELECT COUNT(*) FROM variables WHERE age_min_years IS NOT NULL")[0][0],
        "age_unit_basis": dict(q("SELECT age_unit_basis, COUNT(*) FROM variables WHERE age_min_years IS NOT NULL GROUP BY 1")),
        "age_reported_units": dict(q("SELECT units, COUNT(*) FROM variables WHERE age_min_years IS NOT NULL GROUP BY 1")),
        "age_variables_unusable": counts["age_units_unrecognized"],
        "studies_unversioned_flagged": counts["flagged"],
    }
    modalities = collections.Counter(m for (j,) in q("SELECT modalities FROM studies") for m in json.loads(j))
    designs = collections.Counter(m for (j,) in q("SELECT design_terms FROM studies") for m in json.loads(j))
    report["assay_terms"] = dict(modalities.most_common(10))
    report["design_terms"] = dict(designs.most_common(8))
    for phs in ("phs001954",):
        row = conn.execute(
            "SELECT name, units, min_val, max_val, age_min_years, age_max_years, age_unit_basis FROM variables "
            "WHERE phs = ? AND is_age = 1", (phs,)
        ).fetchall()
        report[f"{phs}_age_variables"] = [tuple(r) for r in row]
    conn.close()

    qpath, opath = workdir / "q.jsonl", workdir / "o.jsonl"
    meta = {"team_id": "verify", "submission_id": "verify"}
    write_records(qpath, [
        {"metadata": {**meta, "info_need_id": "official_lung_adeno", "info_need": OFFICIAL_QUERY}},
        {"metadata": {**meta, "info_need_id": "pediatric_check", "info_need": "Find WGS studies of patients with lung adenocarcinoma aged 1 to 5."}},
    ])
    run_task100(db, qpath, opath)
    report["task100"] = {r["metadata"]["info_need_id"]: r["results"] for r in read_records(opath)}
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
