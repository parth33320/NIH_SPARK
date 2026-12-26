from __future__ import annotations

import io
import json
import os
import tarfile
import tempfile
from pathlib import Path

os.environ.setdefault("SPARK_MODEL_BACKEND", "mock")

from common.io_adapters import read_records, write_records
from dbgap.ingest import build_dbgap_index
from dbgap.task67_normalize import run_task67
from dbgap.task100_feasibility import run_task100
from pubmed.ingest import build_pubmed_index
from pubmed.task166_provenance import run_task166
from pubmed.task199_synthesis import run_task199


def _add_json(tf: tarfile.TarFile, name: str, obj: dict) -> None:
    raw = json.dumps(obj).encode("utf-8")
    info = tarfile.TarInfo(name=name)
    info.size = len(raw)
    tf.addfile(info, io.BytesIO(raw))


def run_all_dry_runs() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        in_dir = root / "in"
        out_dir = root / "out"
        in_dir.mkdir()
        out_dir.mkdir()

        # Build synthetic dbGaP tar.gz
        tar_path = in_dir / "dbgap.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            _add_json(tf, "phs000001/phs000001.json", {
                "record_type": "phs",
                "phs": "phs000001",
                "title": "Adult Diabetes WGS Cohort",
                "description": "Whole genome sequencing of adults with type 2 diabetes.",
                "consent_codes": ["GRU"],
                "modalities": ["WGS"],
                "study_version": 1,  # real records carry a version; Task 100 never invents one
                "study_pset_number": 1,
            })
            _add_json(tf, "phs000001/phv000001.json", {
                "record_type": "phv",
                "phv": "phv000001",
                "pht": "pht000001",
                "phs": "phs000001",
                "name": "GLUCOSE",
                "description": "Fasting blood glucose",
                "units": "mg/dL",
            })
            _add_json(tf, "phs000001/phv000002.json", {
                "record_type": "phv",
                "phv": "phv000002",
                "pht": "pht000001",
                "phs": "phs000001",
                "name": "AGE",
                "description": "Age at enrollment",
                "units": "years",
                "min": 20.0,
                "max": 80.0,
            })

        dbgap_db = root / "dbgap.sqlite"
        build_dbgap_index(tar_path, dbgap_db)

        meta = {"team_id": "dry_team", "submission_id": "dry_sub"}

        def need(qid: str, text: str) -> dict:
            return {"metadata": {**meta, "info_need_id": qid, "info_need": text}}

        # Task 67 dry run (official nested input: metadata + source_variable)
        vars_in = in_dir / "variables.jsonl"
        write_records(vars_in, [
            {
                "metadata": {**meta, "mapping_id": "dbT1_001"},
                "source_variable": {
                    "study_accession": "phs000001.v1.p1",
                    "variable_accession": "phv000001.v1.p1",
                    "variable_name": "GLUCOSE",
                    "variable_description": "Fasting blood glucose",
                },
            },
        ])
        out67 = out_dir / "task67.jsonl"
        run_task67(dbgap_db, vars_in, out67, allow_builtin_vocab=True)
        rows67 = list(read_records(out67))
        assert rows67[0]["mapping_targets"]["LOINC_targets"] == ["2339-0 | Glucose [Mass/volume] in Blood"], f"Unexpected Task 67 row: {rows67}"
        assert set(rows67[0]) == {"metadata", "source_variable", "mapping_targets"}

        # Task 100 dry run (valid match + calibrated [] abstention)
        q100 = in_dir / "queries_100.jsonl"
        write_records(q100, [
            need("q1", "Find WGS studies of adults with type 2 diabetes and GRU consent."),
            need("q2", "Find RNA-seq studies of pediatric patients aged 3 to 7."),
        ])
        out100 = out_dir / "task100.jsonl"
        run_task100(dbgap_db, q100, out100)
        rows100 = {r["metadata"]["info_need_id"]: r for r in read_records(out100)}
        assert len(rows100["q1"]["results"]) == 1
        assert rows100["q2"]["results"] == [], "Task 100 must allow calibrated empty list []"
        # PubMed synthetic fixture
        pmcids = in_dir / "Challenge_PMCIDs.txt"
        pmcids.write_text("PMC3001\n", encoding="utf-8")
        snap = in_dir / "pubmed_snapshot"
        snap.mkdir()
        write_records(snap / "docs.jsonl", [
            {
                "pmcid": "PMC3001",
                "pmid": "51000001",
                "pub_year": 2023,
                "pub_month": 5,
                "pub_type": "Randomized Controlled Trial",
                "journal": "NEJM",
                "title": "Metformin Trial in Type 2 Diabetes",
                "abstract": "Metformin significantly reduced fasting glucose in type 2 diabetes patients.",
                "results": "Metformin reduced HbA1c by 1.2% compared with placebo (p<0.001).",
            }
        ])
        pubmed_db = root / "pubmed.sqlite"
        build_pubmed_index(snap, pmcids, pubmed_db)

        # Task 166 dry run
        q166 = in_dir / "queries_166.jsonl"
        write_records(q166, [need("q166", "Which randomized trial evaluated metformin in type 2 diabetes?")])
        out166 = out_dir / "task166.jsonl"
        run_task166(pubmed_db, q166, out166)
        rows166 = list(read_records(out166))
        assert rows166[0]["response"] == ["PMID: 51000001"], rows166

        # Task 199 dry run (official keys: metadata, response_str, sentences, references)
        q199 = in_dir / "queries_199.jsonl"
        write_records(q199, [need("q199", "What is the effect of metformin in type 2 diabetes?")])
        out199 = out_dir / "task199.jsonl"
        run_task199(pubmed_db, q199, out199)
        rows199 = list(read_records(out199))
        assert set(rows199[0]) == {"metadata", "response_str", "sentences", "references"}, f"Bad keys: {rows199[0].keys()}"
        assert {r["record_id"] for r in rows199[0]["references"]} <= {"PMID: 51000001", "PMCID: PMC3001"}
        print("ALL 4 TASK SCHEMA DRY-RUNS PASSED:", {
            "task67": rows67[0],
            "task100_abstain": rows100["q2"],
            "task166": rows166[0],
            "task199": rows199[0],
        })

if __name__ == "__main__":
    run_all_dry_runs()
