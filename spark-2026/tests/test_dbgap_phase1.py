from __future__ import annotations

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
        run_task67(db_path=self.db_path, input_path=None, output_path=out_path)
        rows = {r["phv"]: r for r in read_records(out_path)}

        self.assertEqual(rows["phv000333"]["semantic_domain"], "lab_test")
        self.assertEqual(rows["phv000333"]["mapped_code"], "LOINC:2339-0")

        self.assertEqual(rows["phv000334"]["semantic_domain"], "demographic")
        self.assertEqual(rows["phv000334"]["mapped_code"], "UMLS:C0001779")

        self.assertIsNone(rows["phv000335"]["mapped_code"])

    def test_task100_hard_constraints_and_calibrated_abstention(self) -> None:
        build_dbgap_index(self.tar_path, self.db_path)
        queries_path = self.root / "queries.jsonl"
        out_path = self.root / "task100.jsonl"

        write_records(
            queries_path,
            [
                {
                    "query_id": "q_match_adult_t2d",
                    "query": "Find WGS studies of adults with type 2 diabetes and GRU consent.",
                },
                {
                    "query_id": "q_fail_pediatric_wgs",
                    "query": "Find WGS studies of patients with type 2 diabetes aged 5 to 12.",
                },
                {
                    "query_id": "q_abstain_impossible",
                    "query": "Find RNA-seq studies of patients with Alzheimer disease aged 60 to 80.",
                },
            ],
        )

        run_task100(db_path=self.db_path, queries_path=queries_path, output_path=out_path)
        results = {r["query_id"]: r for r in read_records(out_path)}

        matched_ids = [s["phs"] for s in results["q_match_adult_t2d"]["studies"]]
        self.assertEqual(matched_ids, ["phs000111"])

        self.assertEqual(results["q_fail_pediatric_wgs"]["studies"], [])

        self.assertEqual(results["q_abstain_impossible"]["studies"], [])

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
