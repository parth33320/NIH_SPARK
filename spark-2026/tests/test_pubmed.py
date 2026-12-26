from __future__ import annotations

import os

os.environ["SPARK_MODEL_BACKEND"] = "mock"  # unit tests never load real weights, whatever the shell has set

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
                # `request` inside metadata is the official fallback for `info_need`
                {
                    "metadata": {
                        "team_id": "tm",
                        "submission_id": "sb",
                        "info_need_id": "q_prov_1",
                        "request": "Which pivotal trial led to FDA approval of dapagliflozin for heart failure?",
                    }
                }
            ],
        )

        run_task166(db_path=self.db_path, queries_path=queries_path, output_path=out_path, top_k=5)
        preds = list(read_records(out_path))
        self.assertEqual(len(preds), 1)
        self.assertEqual(list(preds[0]), ["metadata", "response"])
        self.assertEqual(preds[0]["metadata"]["info_need_id"], "q_prov_1")
        self.assertTrue(preds[0]["metadata"]["info_need"].startswith("Which pivotal trial"))
        ranked = preds[0]["response"]
        self.assertLessEqual(len(ranked), 5)
        self.assertEqual(ranked[0], "PMID: 31000001")  # PMC1001, reported as its PMID
        self.assertFalse(any("39999999" in r or "PMC9999" in r for r in ranked))
        self.assertAlmostEqual(compute_mrr({"q_prov_1": ranked}, {"q_prov_1": {"PMID: 31000001"}}, k=5), 1.0)

    def _source_texts(self) -> dict[str, list[str]]:
        """record_id -> indexed source texts (abstract under PMID, full-text results under PMCID)."""
        texts: dict[str, list[str]] = {}
        for art in read_records(self.snapshot_dir / "batch_001.jsonl"):
            if art.get("abstract"):
                texts.setdefault(f"PMID: {art['pmid']}", []).append(art["abstract"])
            for field in ("methods", "results"):  # both are PMC full-text sections
                if art.get(field):
                    texts.setdefault(f"PMCID: {art['pmcid']}", []).append(art[field])
        return texts

    def test_task199_grounded_synthesis_schema_and_entailment(self) -> None:
        build_pubmed_index(
            snapshot_path=self.snapshot_dir,
            pmcids_path=self.pmcids_path,
            db_path=self.db_path,
        )
        queries_path = self.root / "queries_199.jsonl"
        out_path = self.root / "task199.jsonl"
        meta = {"team_id": "tm", "submission_id": "sb"}
        write_records(
            queries_path,
            [
                {
                    "metadata": {
                        **meta,
                        "info_need_id": "q_syn_1",
                        "info_need": "What is the clinical evidence for dapagliflozin in heart failure outcomes?",
                    }
                },
                {"metadata": {**meta, "info_need_id": "q_none", "info_need": "zzzz qqqq wwww"}},
            ],
        )

        run_task199(db_path=self.db_path, queries_path=queries_path, output_path=out_path)
        preds = list(read_records(out_path))
        self.assertEqual(len(preds), 2)
        row = preds[0]
        self.assertEqual(list(row), ["metadata", "response_str", "sentences", "references"])
        self.assertTrue(len(row["sentences"]) >= 1)

        refs = row["references"]
        self.assertEqual(len({r["reference_id"] for r in refs}), len(refs))  # one reference id per passage
        record_ids = {r["record_id"] for r in refs}
        self.assertIn("PMID: 31000001", record_ids)  # PMC1001 abstract excerpt -> PMID
        self.assertIn("PMCID: PMC1001", record_ids)  # PMC1001 results (full-text) excerpt -> PMCID
        self.assertFalse(any("9999" in rid for rid in record_ids))
        sources = self._source_texts()
        for r in refs:
            self.assertTrue(any(r["ref_excerpt"] in src for src in sources[r["record_id"]]), r)  # verbatim

        body, _section = row["response_str"].split("\nReferences\n")
        for i, entry in enumerate(row["sentences"], start=1):
            inner = entry[f"sentence{i}"]
            self.assertNotIn("[", inner["text"])
            for cid in inner["supported_citations"]:
                self.assertIn(f"[{cid}]", body)

        # No evidence -> SOP "Unanswerable" row
        self.assertEqual(preds[1]["response_str"], "Unanswerable")
        self.assertEqual(list(preds[1]), ["metadata", "response_str"])

        scores = compute_task2_quality_stub(
            predictions=[{"id": "q_syn_1", "sentences": row["sentences"], "references": sorted(record_ids)}],
            references=[{"id": "q_syn_1", "references": ["PMID: 31000001", "PMCID: PMC1001"]}],
        )
        self.assertGreater(scores["gnp"], 0.0)


if __name__ == "__main__":
    unittest.main()
