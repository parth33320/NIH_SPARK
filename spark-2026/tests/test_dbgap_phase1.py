from __future__ import annotations

import os

os.environ["SPARK_MODEL_BACKEND"] = "mock"  # unit tests never load real weights, whatever the shell has set

import io
import json
import socket
import tarfile
import tempfile
import unittest
from pathlib import Path

from common.io_adapters import read_records, write_records
from common.metrics import compute_maa, compute_mrr, compute_ndcg
from dbgap.ingest import build_dbgap_index
from dbgap.task67_normalize import run_task67
from dbgap.task100_feasibility import run_task100


def _add_json_to_tar(tf: tarfile.TarFile, arcname: str, payload: dict) -> None:
    raw = json.dumps(payload).encode("utf-8")
    info = tarfile.TarInfo(name=arcname)
    info.size = len(raw)
    tf.addfile(info, io.BytesIO(raw))


class TestPhase1OfflineSuite(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_socket = socket.socket

        def _blocked_socket(*args, **kwargs):
            raise RuntimeError("Network access attempted during offline test!")

        socket.socket = _blocked_socket  # type: ignore[misc]
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.tar_path = self.root / "dbgap.tar.gz"
        self.db_path = self.root / "dbgap.sqlite"
        self._build_synthetic_archive()

    def tearDown(self) -> None:
        socket.socket = self._orig_socket  # type: ignore[misc]
        self.tmpdir.cleanup()

    def _build_synthetic_archive(self) -> None:
        with tarfile.open(self.tar_path, "w:gz") as tf:
            _add_json_to_tar(
                tf,
                "phs000111/phs000111.json",
                {
                    "record_type": "phs",
                    "phs": "phs000111",
                    "title": "Genetics of Type 2 Diabetes Cohort",
                    "description": "Whole genome sequencing of adult subjects with type 2 diabetes.",
                    "consent_codes": ["GRU"],
                    "modalities": ["WGS"],
                    "version": 2,
                    "participant_set": 1,
                },
            )
            _add_json_to_tar(
                tf,
                "phs000111/pht000222.json",
                {
                    "record_type": "pht",
                    "pht": "pht000222",
                    "phs": "phs000111",
                    "name": "Lab_Biomarkers",
                    "description": "Fasting serum glucose and lipid measurements",
                },
            )
            _add_json_to_tar(
                tf,
                "phs000111/phv000333.json",
                {
                    "record_type": "phv",
                    "phv": "phv000333",
                    "pht": "pht000222",
                    "phs": "phs000111",
                    "name": "FBG_VAL",
                    "description": "Fasting blood glucose measurement",
                    "units": "mg/dL",
                    "min": 65.0,
                    "max": 340.0,
                },
            )
            _add_json_to_tar(
                tf,
                "phs000111/phv000334.json",
                {
                    "record_type": "phv",
                    "phv": "phv000334",
                    "pht": "pht000222",
                    "phs": "phs000111",
                    "name": "AGE_ENROLL",
                    "description": "Subject age at enrollment",
                    "units": "years",
                    "min": 21.0,
                    "max": 82.0,
                },
            )
            _add_json_to_tar(
                tf,
                "phs000111/phv000335.json",
                {
                    "record_type": "phv",
                    "phv": "phv000335",
                    "pht": "pht000222",
                    "phs": "phs000111",
                    "name": "GLUCOSE_BAD_UNIT",
                    "description": "Fasting blood glucose",
                    "units": "kg",
                },
            )

            _add_json_to_tar(
                tf,
                "phs000999/phs000999.json",
                {
                    "record_type": "phs",
                    "phs": "phs000999",
                    "title": "Pediatric Hypertension Exome Study",
                    "description": "Whole exome sequencing of pediatric hypertension patients.",
                    "consent_codes": ["HMB"],
                    "modalities": ["WXS"],
                },
            )
            _add_json_to_tar(
                tf,
                "phs000999/phv000991.json",
                {
                    "record_type": "phv",
                    "phv": "phv000991",
                    "pht": "pht000990",
                    "phs": "phs000999",
                    "name": "AGE_YR",
                    "description": "Age in years",
                    "units": "years",
                    "min": 4.0,
                    "max": 16.0,
                },
            )

    def test_streaming_ingest_and_task67_routing_and_units(self) -> None:
        counts = build_dbgap_index(self.tar_path, self.db_path)
        self.assertEqual(counts["studies"], 2)
        self.assertEqual(counts["variables"], 4)

        out_path = self.root / "task67.jsonl"
        in_path = self.root / "variables.jsonl"
        write_records(in_path, [
            {"metadata": {"team_id": "tm", "submission_id": "sb", "mapping_id": f"dbT1_{i:03d}"},
             "source_variable": {"study_accession": "phs000111.v2.p1", "variable_accession": phv, "variable_name": name,
                                 "variable_description": desc}}
            for i, (phv, name, desc) in enumerate([
                ("phv000333", "FBG_VAL", "Fasting blood glucose measurement"),
                ("phv000334", "AGE_ENROLL", "Subject age at enrollment"),
                ("phv000335", "GLUCOSE_BAD_UNIT", "Fasting blood glucose"),
            ], start=1)
        ])
        run_task67(db_path=self.db_path, input_path=in_path, output_path=out_path, team_id="tm", submission_id="sb", allow_builtin_vocab=True)
        rows = {r["source_variable"]["variable_accession"]: r for r in read_records(out_path)}

        glucose = rows["phv000333"]
        self.assertEqual(glucose["metadata"]["team_id"], "tm")
        self.assertEqual(glucose["source_variable"]["study_accession"], "phs000111.v2.p1")
        self.assertEqual(glucose["mapping_targets"]["LOINC_targets"], ["2339-0 | Glucose [Mass/volume] in Blood"])
        self.assertEqual(glucose["mapping_targets"]["mapping_type"], "exact")

        # Multi-vocab exact target: one concept reported in two vocabularies
        age = rows["phv000334"]["mapping_targets"]
        self.assertEqual(age["UMLS_targets"], ["C0001779 | Age"])
        self.assertEqual(age["SNOMED_CT_targets"], ["424144002 | Current chronological age"])

        # Unit mismatch leaves the variable unmapped; ONT_NONE stays off without the flag
        unmapped = rows["phv000335"]["mapping_targets"]
        self.assertEqual(unmapped["mapping_type"], "")
        self.assertEqual(unmapped["LOINC_targets"], [])

    def test_task67_missing_input_is_an_error_not_a_whole_index_run(self) -> None:
        build_dbgap_index(self.tar_path, self.db_path)
        out_path = self.root / "t67.jsonl"
        for missing in (None, self.root / "no_such_variables.jsonl"):
            with self.assertRaises(FileNotFoundError) as ctx:
                run_task67(self.db_path, missing, out_path, allow_builtin_vocab=True)
            self.assertIn("input variables file not found", str(ctx.exception))
        self.assertFalse(out_path.exists())  # nothing written

    def test_task67_official_input_echoes_accessions_and_ont_none_flag(self) -> None:
        build_dbgap_index(self.tar_path, self.db_path)
        in_path = self.root / "variables.jsonl"
        meta = {"team_id": "tm", "submission_id": "sb"}
        write_records(
            in_path,
            [
                {
                    "metadata": {**meta, "mapping_id": "dbT1_001"},
                    "source_variable": {
                        "study_accession": "phs000111.v2.p1",
                        "variable_accession": "phv000333.v1.p1",
                        "variable_name": "FBG_VAL",
                        "variable_description": "Fasting blood glucose measurement",
                    },
                },
                {
                    "metadata": {**meta, "mapping_id": "dbT1_002"},
                    "source_variable": {
                        "study_accession": "phs000111.v2.p1",
                        "variable_accession": "phv000335",
                        "variable_name": "GLUCOSE_BAD_UNIT",
                        "variable_description": "Fasting blood glucose",
                    },
                },
            ],
        )
        out_path = self.root / "t67.jsonl"
        run_task67(self.db_path, in_path, out_path, allow_builtin_vocab=True)
        first, second = list(read_records(out_path))
        self.assertEqual(first["metadata"]["mapping_id"], "dbT1_001")
        self.assertEqual(first["source_variable"]["variable_accession"], "phv000333.v1.p1")  # echoed verbatim
        self.assertEqual(first["mapping_targets"]["LOINC_targets"], ["2339-0 | Glucose [Mass/volume] in Blood"])
        self.assertEqual(second["mapping_targets"]["mapping_type"], "")  # kg is incompatible with every LOINC glucose entry

        run_task67(self.db_path, in_path, out_path, emit_ont_none=True, allow_builtin_vocab=True)
        flagged = list(read_records(out_path))
        self.assertEqual(flagged[1]["mapping_targets"], {"ONT_NONE": []})
        self.assertEqual(flagged[0]["mapping_targets"]["mapping_type"], "exact")

    def test_task100_hard_constraints_and_calibrated_abstention(self) -> None:
        build_dbgap_index(self.tar_path, self.db_path)
        queries_path = self.root / "queries.jsonl"
        out_path = self.root / "task100.jsonl"

        def _q(qid: str, text: str) -> dict:
            return {"metadata": {"team_id": "tm", "submission_id": "sb", "info_need_id": qid, "info_need": text}}

        write_records(
            queries_path,
            [
                _q("q_match_adult_t2d", "Find WGS studies of adults with type 2 diabetes and GRU consent."),
                _q("q_fail_pediatric_wgs", "Find WGS studies of patients with type 2 diabetes aged 5 to 12."),
                _q("q_abstain_impossible", "Find RNA-seq studies of patients with Alzheimer disease aged 60 to 80."),
            ],
        )

        run_task100(db_path=self.db_path, queries_path=queries_path, output_path=out_path)
        results = {r["metadata"]["info_need_id"]: r for r in read_records(out_path)}

        self.assertEqual(results["q_match_adult_t2d"]["results"], ["phs000111.v2.p1"])  # versioned accession
        self.assertEqual(results["q_match_adult_t2d"]["metadata"]["team_id"], "tm")
        self.assertEqual(results["q_fail_pediatric_wgs"]["results"], [])
        self.assertEqual(results["q_abstain_impossible"]["results"], [])

    def test_io_schema_swap_and_metrics(self) -> None:
        csv_path = self.root / "sample.csv"
        write_records(csv_path, [{"id": "v1", "code": "LOINC:2339-0"}])
        loaded = list(read_records(csv_path))
        self.assertEqual(loaded, [{"id": "v1", "code": "LOINC:2339-0"}])

        self.assertAlmostEqual(
            compute_maa({"v1": "LOINC:2339-0", "v2": None}, {"v1": "LOINC:2339-0", "v2": "UMLS:C0001779"}),
            0.5,
        )
        self.assertAlmostEqual(
            compute_mrr({"q1": ["d2", "d1", "d3"]}, {"q1": {"d1"}}, k=5),
            0.5,
        )
        self.assertAlmostEqual(
            compute_ndcg({"q_empty": []}, {"q_empty": {}}, k=10),
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
