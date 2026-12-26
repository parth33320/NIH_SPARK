"""Small synthetic fixtures in the REAL file formats (PubMed baseline XML, PMC JATS + JSON + TXT). Nothing is downloaded."""
from __future__ import annotations

import os

os.environ["SPARK_MODEL_BACKEND"] = "mock"  # unit tests never load real weights, whatever the shell has set

import gzip
import json
import socket
import sqlite3
import tempfile
import unittest
from pathlib import Path

from common.io_adapters import read_records, write_records
from pubmed.ingest import build_pubmed_index, date_in_window, parse_pubmed_article, parse_pmc_plain_text
from pubmed.task166_provenance import run_task166
from pubmed.task199_synthesis import run_task199


def _pubmed_article(pmid: str, title: str, abstract: list[tuple[str, str]], year: str = "2021", month: str = "May",
                    pub_types: tuple[tuple[str, str], ...] = (("D016428", "Journal Article"),), pmc: str = "",
                    medline_date: str = "") -> str:
    ab = "".join(f'<AbstractText Label="{lab}">{txt}</AbstractText>' if lab else f"<AbstractText>{txt}</AbstractText>" for lab, txt in abstract)
    pts = "".join(f'<PublicationType UI="{ui}">{name}</PublicationType>' for ui, name in pub_types)
    date = f"<MedlineDate>{medline_date}</MedlineDate>" if medline_date else f"<Year>{year}</Year><Month>{month}</Month>"
    ids = f'<ArticleId IdType="pubmed">{pmid}</ArticleId>' + (f'<ArticleId IdType="pmc">{pmc}</ArticleId>' if pmc else "")
    return (
        f'<PubmedArticle><MedlineCitation Status="MEDLINE"><PMID Version="1">{pmid}</PMID><Article PubModel="Print">'
        f"<Journal><Title>Journal of Tests</Title><JournalIssue><PubDate>{date}</PubDate></JournalIssue></Journal>"
        f"<ArticleTitle>{title}</ArticleTitle><Abstract>{ab}</Abstract><PublicationTypeList>{pts}</PublicationTypeList></Article>"
        f'<MeshHeadingList><MeshHeading><DescriptorName UI="D000001">Heart Failure</DescriptorName></MeshHeading></MeshHeadingList>'
        f"</MedlineCitation><PubmedData><ArticleIdList>{ids}</ArticleIdList></PubmedData></PubmedArticle>"
    )


def _pubmed_file(path: Path, articles: list[str]) -> None:
    xml = '<?xml version="1.0" encoding="UTF-8"?><PubmedArticleSet>' + "".join(articles) + "</PubmedArticleSet>"
    with gzip.open(path, "wb") as f:
        f.write(xml.encode("utf-8"))


JATS = """<?xml version="1.0" encoding="UTF-8"?>
<article article-type="research-article" xmlns:xlink="http://www.w3.org/1999/xlink">
<front><journal-meta><journal-title-group><journal-title>Journal of Tests</journal-title></journal-title-group></journal-meta>
<article-meta>
 <article-id pub-id-type="pmcid">{pmcid}</article-id><article-id pub-id-type="pmid">{pmid}</article-id>
 <title-group><article-title>Dapagliflozin in <italic>heart failure</italic></article-title></title-group>
 <pub-date pub-type="epub"><day>3</day><month>5</month><year>2021</year></pub-date>
 <permissions><license license-type="open-access" xlink:href="https://creativecommons.org/licenses/by/4.0/"><license-p>CC BY</license-p></license></permissions>
 <abstract><sec><title>Background</title><p>Heart failure outcomes remain poor.</p></sec>
           <sec><title>Results</title><p>Dapagliflozin reduced worsening heart failure.</p></sec></abstract>
</article-meta></front>
<body>
 <sec><title>Introduction</title><p>Heart failure is common [<xref ref-type="bibr" rid="b1">1</xref>].</p></sec>
 <sec><title>Methods</title><p>We randomly assigned 4744 patients with heart failure to dapagliflozin or placebo.</p>
   <sec><title>Statistical analysis</title><p>We used a Cox model with HR and 95% CI.</p></sec></sec>
 <sec><title>Results</title><p>Dapagliflozin significantly reduced the primary outcome with HR=0.74 and p&lt;0.001.</p>
   <table-wrap><caption><p>Table 1 baseline characteristics should never be a passage.</p></caption></table-wrap>
   <p>Adverse events were similar between groups.</p></sec>
</body>
<back><ref-list><ref><mixed-citation>Reference text never a passage.</mixed-citation></ref></ref-list></back>
</article>"""


class TestPubMedRealFormats(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_socket = socket.socket
        socket.socket = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("network access attempted"))  # type: ignore[misc,assignment]
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)  # registered first, so it runs after the connections are closed
        self.root = Path(self.tmp.name)
        self.snap = self.root / "snapshot"
        (self.snap / "pmc" / "PMC1001.1").mkdir(parents=True)
        self.pmcids = self.root / "Challenge_PMCIDs.txt"
        self.pmcids.write_text("PMC1001\nPMC1003\n", encoding="utf-8")
        self.db = self.root / "pubmed.sqlite"

    def tearDown(self) -> None:
        socket.socket = self._orig_socket  # type: ignore[misc]

    def _build(self) -> dict[str, int]:
        _pubmed_file(self.snap / "pubmed26n0001.xml.gz", [
            _pubmed_article("31000001", "Dapagliflozin in heart failure",
                            [("BACKGROUND", "Heart failure outcomes remain poor."), ("RESULTS", "Dapagliflozin reduced worsening heart failure."),
                             ("", "Unlabelled closing statement about dapagliflozin.")], pmc="PMC1001"),
            _pubmed_article("32000002", "Animal-only abstract, no PMC", [("", "Metformin lowered glucose in mice with diabetes.")]),
            _pubmed_article("33000003", "A preprint", [("", "Preprint text about heart failure.")], pub_types=(("D000076942", "Preprint"),)),
            _pubmed_article("34000004", "Before the window", [("", "Old abstract.")], year="1958", month="Dec"),
            _pubmed_article("35000005", "After the window", [("", "Future abstract.")], year="2026", month="Aug"),
            _pubmed_article("36000006", "Boundary July 2026", [("", "Boundary abstract about heart failure.")], year="2026", month="Jul"),
            _pubmed_article("37000007", "Medline date range", [("", "Range abstract.")], medline_date="1998 Dec-1999 Jan"),
            _pubmed_article("38000008", "PMC not in list", [("", "Linked to a PMC article outside the corpus.")], pmc="PMC9999"),
        ])
        d = self.snap / "pmc" / "PMC1001.1"
        (d / "PMC1001.1.xml").write_text(JATS.format(pmcid="PMC1001", pmid="31000001"), encoding="utf-8")
        (d / "PMC1001.1.json").write_text(json.dumps({
            "pmcid": "PMC1001", "version": 1, "pmid": 31000001, "doi": None, "mid": None, "title": "Dapagliflozin in heart failure",
            "citation": "J Test. 2021;1:1.", "is_pmc_openaccess": True, "is_manuscript": False, "is_historical_ocr": False,
            "is_retracted": False, "license_code": "CC BY", "pdf_url": "s3://pmc-oa-opendata/PMC1001.1/PMC1001.1.pdf?md5=0",
            "text_url": "s3://pmc-oa-opendata/PMC1001.1/PMC1001.1.txt?md5=0", "xml_url": "s3://pmc-oa-opendata/PMC1001.1/PMC1001.1.xml?md5=0",
            "media_urls": []}), encoding="utf-8")
        (d / "PMC1001.1.txt").write_text("ignored because the JATS XML exists", encoding="utf-8")
        (self.snap / "pmc" / "PMC9999.1").mkdir()
        (self.snap / "pmc" / "PMC9999.1" / "PMC9999.1.xml").write_text(JATS.format(pmcid="PMC9999", pmid="38000008"), encoding="utf-8")
        (self.snap / "pmc" / "PMC1003.1").mkdir()
        (self.snap / "pmc" / "PMC1003.1" / "PMC1003.1.txt").write_text(
            "Early dapagliflozin in acute heart failure\n\nAbstract\n\nEarly initiation showed no difference.\n\n"
            "Methods\n\nWe enrolled 600 hospitalized patients.\n\nResults\n\nReadmission rates did not differ with HR=0.96.\n",
            encoding="utf-8")
        (self.snap / "pmc" / "PMC1003.1" / "PMC1003.1.json").write_text(
            json.dumps({"pmcid": "PMC1003", "version": 1, "pmid": 39000009, "doi": None, "mid": None, "title": None, "citation": None,
                        "is_pmc_openaccess": True, "is_manuscript": False, "is_historical_ocr": False, "is_retracted": False,
                        "license_code": "CC0", "text_url": "s3://pmc-oa-opendata/PMC1003.1/PMC1003.1.txt?md5=0", "xml_url": None}),
            encoding="utf-8")
        _pubmed_file(self.snap / "pubmed26n0002.xml.gz", [
            _pubmed_article("39000009", "Early dapagliflozin in acute heart failure", [("", "Early initiation showed no difference.")], pmc="PMC1003")])
        return build_pubmed_index(self.snap, self.pmcids, self.db)

    def test_pubmed_baseline_filters_and_pmc_allowlist(self) -> None:
        counts = self._build()
        conn = sqlite3.connect(self.db)
        self.addCleanup(conn.close)
        conn.row_factory = sqlite3.Row
        pmids = {r["pmid"] for r in conn.execute("SELECT pmid FROM articles")}
        # kept: 31 (PMC1001), 32, 36 (2026-07 boundary), 37 (MedlineDate), 38, 39. Dropped: preprint 33, 1958-12 34, 2026-08 35
        self.assertEqual(pmids, {"31000001", "32000002", "36000006", "37000007", "38000008", "39000009"})
        self.assertEqual((counts["skipped_preprint"], counts["skipped_out_of_window"]), (1, 2))
        self.assertEqual(counts["skipped_not_in_challenge"], 1)  # PMC9999 JATS skipped by file name, before parsing
        # a PMCID outside Challenge_PMCIDs.txt is never stored, even when the PubMed record links to it
        self.assertIsNone(conn.execute("SELECT pmcid FROM articles WHERE pmid = '38000008'").fetchone()[0])
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM articles WHERE pmcid = 'PMC9999'").fetchone()[0], 0)
        # PubMed citations that have no PMC article are still searchable (the allowlist applies to PMC only)
        self.assertEqual(conn.execute("SELECT has_fulltext FROM articles WHERE pmid = '32000002'").fetchone()[0], 0)
        self.assertEqual(conn.execute("SELECT pub_month FROM articles WHERE pmid = '37000007'").fetchone()[0], 12)

    def test_passages_are_tagged_abstract_pmid_vs_fulltext_pmcid(self) -> None:
        self._build()
        conn = sqlite3.connect(self.db)
        self.addCleanup(conn.close)
        conn.row_factory = sqlite3.Row
        doc = conn.execute("SELECT * FROM articles WHERE pmid = '31000001'").fetchone()
        self.assertEqual((doc["pmcid"], doc["has_fulltext"], doc["license_code"], doc["article_version"]), ("PMC1001", 1, "CC BY", 1))
        self.assertEqual(doc["license"], "open-access")  # license text from the JATS, kept apart from the sidecar's license_code
        rows = conn.execute("SELECT source, origin, section, record_id, text FROM passages WHERE doc_id = ? ORDER BY source, ord", (doc["doc_id"],)).fetchall()
        abstract = [r for r in rows if r["source"] == "abstract"]
        full = [r for r in rows if r["source"] == "fulltext"]
        self.assertEqual({r["record_id"] for r in abstract}, {"PMID: 31000001"})
        self.assertEqual({r["record_id"] for r in full}, {"PMCID: PMC1001"})
        # PubMed abstract (with its structured-abstract labels) wins over the JATS abstract
        self.assertEqual([(r["origin"], r["section"]) for r in abstract], [("pubmed", "BACKGROUND"), ("pubmed", "RESULTS"), ("pubmed", "Abstract")])
        # JATS sections keep their boundaries: one passage per paragraph, nested section paths, no tables / references
        expected = [
            ("Introduction", "Heart failure is common [1]."),
            ("Methods", "We randomly assigned 4744 patients"),
            ("Methods > Statistical analysis", "We used a Cox model"),
            ("Results", "Dapagliflozin significantly reduced"),
            ("Results", "Adverse events were similar"),
        ]
        self.assertEqual(len(full), len(expected))
        for r, (section, prefix) in zip(full, expected):
            self.assertEqual(r["section"], section)
            self.assertTrue(r["text"].startswith(prefix), (r["text"], prefix))
        self.assertFalse(any("Table 1" in r["text"] or "Reference text" in r["text"] for r in full))
        self.assertIn("randomly assigned", doc["methods"])
        self.assertIn("HR=0.74 and p<0.001", doc["results"])

    def test_plain_text_pmc_with_json_metadata_and_late_pubmed_record(self) -> None:
        self._build()
        conn = sqlite3.connect(self.db)
        self.addCleanup(conn.close)
        conn.row_factory = sqlite3.Row
        doc = conn.execute("SELECT * FROM articles WHERE pmcid = 'PMC1003'").fetchone()
        self.assertEqual(doc["pmid"], "39000009")  # PMC .txt/.json record merged with the PubMed citation, one document
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM articles WHERE pmid = '39000009'").fetchone()[0], 1)
        sections = [(r["source"], r["section"], r["record_id"]) for r in conn.execute("SELECT * FROM passages WHERE doc_id = ? ORDER BY source, ord", (doc["doc_id"],))]
        self.assertIn(("abstract", "Abstract", "PMID: 39000009"), sections)
        self.assertIn(("fulltext", "Methods", "PMCID: PMC1003"), sections)
        self.assertIn(("fulltext", "Results", "PMCID: PMC1003"), sections)

    def test_build_script_requires_explicit_pubmed_source(self) -> None:
        from scripts.build_indexes import build_all

        data = self.root / "data"
        data.mkdir()
        (data / "Challenge_PMCIDs.txt").write_text("PMC1001\n", encoding="utf-8")
        (data / "dbgap.tar.gz").write_bytes(b"not a pubmed file; must never be scanned as one")
        with self.assertRaises(FileNotFoundError) as ctx:
            build_all(data, self.root / "idx", only="pubmed")
        self.assertIn("--pubmed-source", str(ctx.exception))
        _pubmed_file(self.snap / "pubmed26n0001.xml.gz", [_pubmed_article("1", "T", [("", "Abstract text here.")])])
        report = build_all(data, self.root / "idx", only="pubmed", pubmed_sources=[self.snap])
        self.assertEqual(report["pubmed"]["counts"]["pubmed_citations"], 1)
        self.assertTrue((self.root / "idx" / "pubmed.sqlite").is_file())
        # the shipped index opens from a read-only mount: rollback-journal mode, no WAL side files
        conn = sqlite3.connect(self.root / "idx" / "pubmed.sqlite")
        self.addCleanup(conn.close)
        self.assertEqual(conn.execute("PRAGMA journal_mode").fetchone()[0], "delete")

    def test_tasks_166_and_199_use_passage_tags(self) -> None:
        self._build()
        meta = {"team_id": "t", "submission_id": "s"}
        q = self.root / "q.jsonl"
        write_records(q, [{"metadata": {**meta, "info_need_id": "k1", "info_need": "Which trial showed dapagliflozin reduced worsening heart failure?"}}])
        run_task166(self.db, q, self.root / "o166.jsonl", top_k=5)
        resp = next(iter(read_records(self.root / "o166.jsonl")))["response"]
        self.assertEqual(resp[0], "PMID: 31000001")
        self.assertTrue(all(r.startswith(("PMID: ", "PMCID: ")) for r in resp))
        self.assertFalse(any("PMC9999" in r for r in resp))
        run_task199(self.db, q, self.root / "o199.jsonl")
        row = next(iter(read_records(self.root / "o199.jsonl")))
        by_id = {r["record_id"] for r in row["references"]}
        conn = sqlite3.connect(self.db)
        self.addCleanup(conn.close)
        known = {r[0] for r in conn.execute("SELECT DISTINCT record_id FROM passages")}
        self.assertTrue(by_id and by_id <= known, by_id)  # only citations that exist in the index
        self.assertFalse(any("9999" in r for r in by_id))
        for ref in row["references"]:  # each excerpt is a verbatim substring of a passage carrying that exact citation
            hit = conn.execute("SELECT 1 FROM passages WHERE record_id = ? AND instr(text, ?) > 0", (ref["record_id"], ref["ref_excerpt"])).fetchone()
            self.assertIsNotNone(hit, ref)


class TestParsersAndDates(unittest.TestCase):
    def test_date_window_boundaries(self) -> None:
        self.assertTrue(date_in_window(1959, 1, 1))
        self.assertFalse(date_in_window(1958, 12, 31))
        self.assertTrue(date_in_window(2026, 7, 31))
        self.assertFalse(date_in_window(2026, 8, 1))
        self.assertTrue(date_in_window(2026))  # year-only 2026 overlaps the window
        self.assertFalse(date_in_window(None))

    def test_pubmed_article_parser_keeps_structured_labels_and_inline_markup(self) -> None:
        import xml.etree.ElementTree as ET

        xml = _pubmed_article("1", "Title with <i>italic</i> text", [("METHODS", "Used <i>in vitro</i> assays."), ("CONCLUSIONS", "It worked.")])
        rec = parse_pubmed_article(ET.fromstring(xml))
        assert rec is not None
        self.assertEqual(rec["title"], "Title with italic text")
        self.assertEqual(rec["abstract_passages"], [("METHODS", "Used in vitro assays."), ("CONCLUSIONS", "It worked.")])
        self.assertEqual(rec["pub_types"], [("D016428", "Journal Article")])
        self.assertEqual(rec["mesh"], ["Heart Failure"])

    def test_plain_text_headings(self) -> None:
        rec = parse_pmc_plain_text("My title\n\nAbstract\n\nA short abstract.\n\nMethods\n\nWe did things.", {"pmcid": "PMC5"})
        self.assertEqual(rec["abstract_passages"], [("Abstract", "A short abstract.")])
        self.assertEqual(rec["fulltext_passages"], [("Methods", "We did things.")])


if __name__ == "__main__":
    unittest.main()
