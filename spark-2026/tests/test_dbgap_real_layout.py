from __future__ import annotations

import io
import json
import os
import re
import sqlite3
import tarfile
import tempfile
import unittest
from pathlib import Path

from common.index_paths import require_prebuilt_index
from common.io_adapters import read_records, write_records
from dbgap.ingest import build_dbgap_index
from dbgap.task100_feasibility import run_task100

REPO = Path(__file__).resolve().parent.parent
REAL_ARCHIVE = Path(os.environ.get("SPARK_DBGAP_ARCHIVE", Path.home() / "Downloads" / "nih_spark_data" / "dbgap.tar.gz"))
VERSIONED = re.compile(r"^phs\d{6}\.v\d+\.p\d+$")


def _obj(gapobj_type: str, accession: str, study_acc: str, **fields: object) -> dict:
    return {
        "_meta": {"gapobj_type": gapobj_type, "accession": accession, "study_acc": study_acc, "source_group": "x"},
        "fields": {"accession": accession, **fields},
    }


def _add(tf: tarfile.TarFile, name: str, payload: dict | bytes) -> None:
    raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
    info = tarfile.TarInfo(name=name)
    info.size = len(raw)
    tf.addfile(info, io.BytesIO(raw))


class TestRealLayoutIngest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _archive(self) -> Path:
        path = self.root / "dbgap.tar.gz"
        s1, s2, s3 = "phs000111.v2.p1", "phs000222.v1.p1", "phs000333.v4.p2"
        with tarfile.open(path, "w:gz") as tf:
            _add(tf, "dbgap/README.txt", b"readme")
            for acc, name, desc, sample_use in (
                (s1, "Adult T2D WGS", "Whole genome  sequencing &amp; adults with type 2 diabetes.", "WGS"),
                (s2, "Pediatric WXS", "Exome of children.", ["WXS"]),
                (s3, "Third", "Third study.", "RNA-Seq"),
            ):
                _add(tf, f"dbgap/studies/{acc}/{acc}.json", _obj(
                    "study", acc, acc, name=name, description=desc, consent_abbrev=["GRU"],
                    sample_use=sample_use, study_type=["Case Set"], study_version=acc.split(".v")[1][0], study_pset_number="1",
                ))
                _add(tf, f"dbgap/studies/{acc}/{acc}.html.gz", b"\x1f\x8b not json")
            _add(tf, f"dbgap/studies/{s1}/pheno_datasets/pht000222.v1.p1.json",
                 _obj("dataset", "pht000222.v1.p1", s1, name="Labs", description="Lab table"))
            _add(tf, f"dbgap/studies/{s1}/pheno_datasets/pht000222.v1.p1.data_dict.xml", b"<xml/>")
            _add(tf, f"dbgap/studies/{s1}/variables/phv00000333.v1.p1.json", _obj(
                "variable", "phv00000333.v1.p1", s1, name="FBG", description="Fasting blood glucose",
                variable_units="mg/dL", variable_data_type="decimal", dataset_accession="pht000222.v1.p1"))
            _add(tf, f"dbgap/studies/{s1}/variables/phv00000334.v1.p1.json", _obj(
                "variable", "phv00000334.v1.p1", s1, name="ID", description="Subject ID",
                variable_units="Not Provided", dataset_accession="pht000222.v1.p1"))
            _add(tf, f"dbgap/studies/{s1}/analyses/pha000001.1.json", _obj("analysis", "pha000001.1", s1, name="A", description="B"))
            # Collection host duplicates a study with different fields: must not overwrite it
            _add(tf, f"dbgap/collections/{s1}.json", _obj("study", s1, s1, name="COLLECTION HOST", description="x"))
            _add(tf, "dbgap/collections.json", {"collections": []})
        return path

    def test_parses_versioned_accessions_from_meta(self) -> None:
        db = self.root / "i.sqlite"
        counts = build_dbgap_index(self._archive(), db)
        self.assertEqual((counts["studies"], counts["tables"], counts["variables"], counts["documents"]), (3, 1, 2, 1))
        self.assertEqual(counts["flagged"], 0)
        conn = sqlite3.connect(db)
        conn.row_factory = sqlite3.Row
        study = conn.execute("SELECT * FROM studies WHERE phs = 'phs000111'").fetchone()
        self.assertEqual(study["accession"], "phs000111.v2.p1")
        self.assertEqual(study["title"], "Adult T2D WGS")  # collections/ copy did not overwrite it
        self.assertEqual(study["description"], "Whole genome sequencing & adults with type 2 diabetes.")
        # assay terms and design terms are kept apart
        self.assertEqual(json.loads(study["modalities"]), ["WGS"])
        self.assertEqual(json.loads(study["design_terms"]), ["Case Set"])
        self.assertEqual(json.loads(conn.execute("SELECT modalities FROM studies WHERE phs='phs000222'").fetchone()[0]), ["WXS"])
        var = conn.execute("SELECT * FROM variables WHERE phv = 'phv00000333'").fetchone()
        self.assertEqual((var["accession"], var["pht"], var["phs"], var["units"]), ("phv00000333.v1.p1", "pht000222", "phs000111", "mg/dL"))
        self.assertEqual(conn.execute("SELECT units FROM variables WHERE phv = 'phv00000334'").fetchone()[0], "")  # "Not Provided"
        conn.close()

    def test_max_studies_limits_streaming(self) -> None:
        counts = build_dbgap_index(self._archive(), self.root / "i.sqlite", max_studies=2)
        self.assertEqual(counts["studies"], 2)

    def test_unversioned_study_is_flagged_and_never_given_a_version(self) -> None:
        path = self.root / "legacy.tar.gz"
        with tarfile.open(path, "w:gz") as tf:
            _add(tf, "phs000900/phs000900.json", {"record_type": "phs", "phs": "phs000900", "title": "No version",
                                                  "description": "WGS adults with type 2 diabetes", "consent_codes": ["GRU"], "modalities": ["WGS"]})
        db = self.root / "legacy.sqlite"
        counts = build_dbgap_index(path, db)
        self.assertEqual(counts["flagged"], 1)
        conn = sqlite3.connect(db)
        self.assertIsNone(conn.execute("SELECT accession FROM studies").fetchone()[0])
        self.assertEqual(conn.execute("SELECT kind, accession FROM ingest_flags").fetchall(), [("study", "phs000900")])
        conn.close()

        q = self.root / "q.jsonl"
        write_records(q, [{"metadata": {"team_id": "t", "submission_id": "s", "info_need_id": "q1",
                                        "info_need": "Find WGS studies of patients with type 2 diabetes and GRU consent."}}])
        out, report = self.root / "o.jsonl", self.root / "skipped.json"
        run_task100(db, q, out, flag_report_path=report)
        self.assertEqual(next(iter(read_records(out)))["results"], [])  # skipped, not reported as .v1.p1
        self.assertEqual(json.loads(report.read_text()), {"q1": ["phs000900"]})


class TestPrebuiltIndexOnly(unittest.TestCase):
    def test_run_sh_never_builds_indexes(self) -> None:
        text = (REPO / "run.sh").read_text(encoding="utf-8")
        for forbidden in ("build_dbgap_index", "build_pubmed_index", "dbgap.tar.gz", "pubmed_snapshot"):
            self.assertNotIn(forbidden, text)
        self.assertIn("require_prebuilt_index", text)
        self.assertNotIn("\r", text)  # LF line endings for bash

    def test_missing_index_raises_with_instructions(self) -> None:
        with tempfile.TemporaryDirectory() as d, self.assertRaises(FileNotFoundError) as ctx:
            require_prebuilt_index("dbgap.sqlite", d)
        self.assertIn("scripts.build_indexes", str(ctx.exception))

    def test_runtime_modules_do_not_import_index_builders(self) -> None:
        for rel in ("dbgap/task67_normalize.py", "dbgap/task100_feasibility.py",
                    "pubmed/task166_provenance.py", "pubmed/task199_synthesis.py"):
            src = (REPO / rel).read_text(encoding="utf-8")
            self.assertNotIn("build_dbgap_index", src, rel)
            self.assertNotIn("build_pubmed_index", src, rel)


@unittest.skipUnless(REAL_ARCHIVE.exists(), f"real archive not found at {REAL_ARCHIVE}")
class TestRealArchiveSubset(unittest.TestCase):
    def test_first_studies_of_real_archive(self) -> None:
        n = 10
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "real.sqlite"
            counts = build_dbgap_index(REAL_ARCHIVE, db, max_studies=n)
            conn = sqlite3.connect(db)
            rows = conn.execute("SELECT phs, accession, title FROM studies").fetchall()
            self.assertEqual(counts["studies"], n)
            self.assertEqual(len(rows), n)
            self.assertEqual(counts["flagged"], 0)
            for phs, accession, title in rows:
                self.assertRegex(accession, VERSIONED)
                self.assertTrue(accession.startswith(phs + "."))
                self.assertTrue(title)
            self.assertGreater(counts["variables"], 0)
            var_acc = conn.execute("SELECT accession FROM variables WHERE accession IS NOT NULL LIMIT 1").fetchone()[0]
            self.assertRegex(var_acc, r"^phv\d{8}\.v\d+\.p\d+$")
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM variables WHERE phs NOT IN (SELECT phs FROM studies)").fetchone()[0], 0)
            conn.close()


if __name__ == "__main__":
    unittest.main()
