from __future__ import annotations

import socket
import tempfile
import unittest
from pathlib import Path

from common.io_adapters import read_records, write_records
from common.metrics import compute_mrr, compute_task2_quality_stub
from pubmed.ingest import build_pubmed_index
from pubmed.task166_provenance import run_task166
from pubmed.task199_synthesis import run_task199


class TestPubMedPhase2Offline(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_socket = socket.socket

        def _blocked_socket(*args, **kwargs):
            raise RuntimeError("Network access attempted during offline PubMed test!")

        socket.socket = _blocked_socket  # type: ignore[misc]
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.snapshot_dir = self.root / "pubmed_snapshot"
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.pmcids_path = self.root / "Challenge_PMCIDs.txt"
        self.db_path = self.root / "pubmed.sqlite"
        self._build_synthetic_pubmed_fixture()

    def tearDown(self) -> None:
        socket.socket = self._orig_socket  # type: ignore[misc]
        self.tmpdir.cleanup()

    def _build_synthetic_pubmed_fixture(self) -> None:
        self.pmcids_path.write_text("PMC1001\nPMC1002\nPMC1003\n", encoding="utf-8")

        articles = [
            {
                "pmcid": "PMC1001",
                "pmid": "31000001",
                "pub_year": 2021,
                "pub_month": 5,
                "pub_type": "Randomized Controlled Trial",
                "journal": "New England Journal of Medicine",
                "title": "Dapagliflozin in Patients with Heart Failure and Reduced Ejection Fraction",
                "abstract": "In this phase 3 randomized trial, dapagliflozin significantly reduced worsening heart failure or cardiovascular death.",
                "methods": "We randomly assigned 4744 patients with heart failure to receive dapagliflozin or placebo.",
                "results": "Dapagliflozin significantly reduced the primary composite outcome with HR=0.74 and p<0.001.",
            },
            {
                "pmcid": "PMC1002",
                "pmid": "35000002",
                "pub_year": 2024,
                "pub_month": 2,
                "pub_type": "Review",
                "journal": "Cardiology Reviews",
                "title": "A Narrative Review of Dapagliflozin After FDA Approval for Heart Failure",
                "abstract": "Following FDA approval for heart failure, dapagliflozin has been widely adopted in clinical guidelines.",
                "methods": "Narrative literature overview.",
                "results": "Guidelines recommend SGLT2 inhibitors for heart failure.",
            },
            {
                "pmcid": "PMC1003",
                "pmid": "36000003",
                "pub_year": 2025,
                "pub_month": 6,
                "pub_type": "Clinical Trial",
                "journal": "Journal of Cardiac Trials",
                "title": "Dapagliflozin in Acute Decompensated Heart Failure Outcomes",
                "abstract": "In acute hospitalized heart failure, early dapagliflozin initiation showed no significant difference in 30-day readmission.",
                "methods": "Multicenter trial of 600 hospitalized patients.",
                "results": "Early dapagliflozin did not improve 30-day readmission rates with HR=0.96 and p=0.68.",
            },
            {
                "pmcid": "PMC9999",
                "pmid": "39999999",
                "pub_year": 2023,
                "pub_month": 4,
                "pub_type": "Journal Article",
                "journal": "Closed Access Journal",
                "title": "Dapagliflozin Restricted Non-CC-BY Study",
                "abstract": "This article is not in Challenge_PMCIDs.txt and must never be indexed.",
                "results": "Restricted result.",
            },
            {
                "pmcid": "PMC1001",
                "pmid": "38888888",
                "pub_year": 2025,
                "pub_month": 1,
                "pub_type": "Preprint",
                "journal": "medRxiv",
                "title": "Preprint version of Dapagliflozin trial",
                "abstract": "Preprint text.",
            },
            {
                "pmcid": "PMC1001",
                "pmid": "37777777",
                "pub_year": 2026,
                "pub_month": 9,
                "pub_type": "Journal Article",
                "journal": "Future Medicine",
                "title": "September 2026 Dapagliflozin Follow-up",
                "abstract": "Outside frozen July 2026 window.",
            },
        ]
        write_records(self.snapshot_dir / "batch_001.jsonl", articles)

    def test_ingest_filtering_and_task166_provenance_mrr(self) -> None:
        counts = build_pubmed_index(
            snapshot_path=self.snapshot_dir,
            pmcids_path=self.pmcids_path,
            db_path=self.db_path,
        )
        self.assertEqual(counts["indexed"], 3)
        self.assertEqual(counts["skipped"], 3)

        queries_path = self.root / "queries_166.jsonl"
        out_path = self.root / "task166.jsonl"
        write_records(
            queries_path,
            [
                {
                    "query_id": "q_prov_1",
                    "query": "Which pivotal trial led to FDA approval of dapagliflozin for heart failure?",
                }
            ],
        )

        run_task166(db_path=self.db_path, queries_path=queries_path, output_path=out_path, top_k=5)
        preds = list(read_records(out_path))
        self.assertEqual(len(preds), 1)
        ranked = preds[0]["ranked_pmcids"]

        self.assertEqual(ranked[0], "PMC1001")
        self.assertNotIn("PMC9999", ranked)
        self.assertAlmostEqual(compute_mrr({"q_prov_1": ranked}, {"q_prov_1": {"PMC1001"}}, k=5), 1.0)

    def test_task199_grounded_synthesis_schema_and_entailment(self) -> None:
        build_pubmed_index(
            snapshot_path=self.snapshot_dir,
            pmcids_path=self.pmcids_path,
            db_path=self.db_path,
        )
        queries_path = self.root / "queries_199.jsonl"
        out_path = self.root / "task199.jsonl"
        write_records(
            queries_path,
            [
                {
                    "query_id": "q_syn_1",
                    "query": "What is the clinical evidence for dapagliflozin in heart failure outcomes?",
                }
            ],
        )

        run_task199(db_path=self.db_path, queries_path=queries_path, output_path=out_path)
        preds = list(read_records(out_path))
        self.assertEqual(len(preds), 1)
        row = preds[0]

        for key in ("response_str", "sentences", "references"):
            self.assertIn(key, row)

        self.assertTrue(len(row["sentences"]) >= 1)
        self.assertIn("PMC1001", row["references"])
        self.assertNotIn("PMC9999", row["references"])
        self.assertEqual(row["response_str"], " ".join(row["sentences"]))

        scores = compute_task2_quality_stub(
            predictions=[{"id": "q_syn_1", **row}],
            references=[{"id": "q_syn_1", "references": ["PMC1001", "PMC1003"]}],
        )
        self.assertGreater(scores["gnp"], 0.0)


if __name__ == "__main__":
    unittest.main()
