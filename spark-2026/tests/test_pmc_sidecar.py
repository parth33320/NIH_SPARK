"""
PMC Open Access S3 `.json` sidecars: <PMCID>.<ver>.json next to <PMCID>.<ver>.txt or .xml.

The first fixture reproduces PMC176545.1.json with its exact key types: numeric `pmid`, `mid: null`, `version` as an int,
URLs carrying `?md5=...`. The sidecar holds metadata only (no abstract, no body); the text lives in the sibling file.
The second fixture is a retracted article that only exists at version .2 and has `pmid: null`.
"""
from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

os.environ["SPARK_MODEL_BACKEND"] = "mock"  # unit tests never load real weights, whatever the shell has set

from pubmed.ingest import _sibling_body, build_pubmed_index, read_pmc_metadata  # noqa: E402

TITLE_VERBATIM = "The Transcriptome of the Intraerythrocytic Developmental Cycleof Plasmodium falciparum"  # sic: "Cycleof"
MD5 = "?md5=d41d8cd98f00b204e9800998ecf8427e"

SIDECAR_176545 = {
    "pmcid": "PMC176545",
    "version": 1,
    "pmid": 12929205,  # numeric in the real file
    "doi": "10.1371/journal.pbio.0000005",
    "mid": None,
    "title": TITLE_VERBATIM,
    "citation": "PLoS Biol. 2003 Aug 18;1(1):e5. doi: 10.1371/journal.pbio.0000005",
    "is_pmc_openaccess": True,
    "is_manuscript": False,
    "is_historical_ocr": False,
    "is_retracted": False,
    "license_code": "CC BY",
    "pdf_url": f"s3://pmc-oa-opendata/PMC176545.1/PMC176545.1.pdf{MD5}",
    "text_url": f"s3://pmc-oa-opendata/PMC176545.1/PMC176545.1.txt{MD5}",
    "xml_url": f"s3://pmc-oa-opendata/PMC176545.1/PMC176545.1.xml{MD5}",
    "media_urls": ["s3://pmc-oa-opendata/PMC176545.1/PMC176545.1.f1.jpg"],
}
BODY_176545 = (
    f"{TITLE_VERBATIM}\n\n"
    "Abstract\n\n"
    "Plasmodium falciparum causes the most severe form of human malaria. We measured mRNA abundance across the 48-hour "
    "intraerythrocytic developmental cycle.\n\n"
    "Introduction\n\n"
    "Malaria kills more than a million people each year.\n\n"
    "Results\n\n"
    "Most genes were transcribed in a tightly regulated cascade, with peak expression just once per cycle.\n"
)

SIDECAR_RETRACTED = {
    "pmcid": "PMC999001",
    "version": 2,  # this article only exists at .2
    "pmid": None,
    "doi": None,
    "mid": "NIHMS12345",
    "title": "A retracted study of aspirin",
    "citation": "J Test. 2020;1:1.",
    "is_pmc_openaccess": True,
    "is_manuscript": True,
    "is_historical_ocr": False,
    "is_retracted": True,
    "license_code": "CC BY-NC",
    "pdf_url": f"s3://pmc-oa-opendata/PMC999001.2/PMC999001.2.pdf{MD5}",
    "text_url": f"s3://pmc-oa-opendata/PMC999001.2/PMC999001.2.txt{MD5}",
    "xml_url": f"s3://pmc-oa-opendata/PMC999001.2/PMC999001.2.xml{MD5}",
    "media_urls": [],
}
JATS_RETRACTED = """<?xml version="1.0"?>
<article article-type="research-article"><front><journal-meta><journal-title-group><journal-title>J Test</journal-title></journal-title-group></journal-meta>
<article-meta><article-id pub-id-type="pmcid">PMC999001</article-id><title-group><article-title>JATS title that the sidecar overrides</article-title></title-group>
<pub-date pub-type="epub"><year>2020</year></pub-date>
<abstract><p>Aspirin appeared to reduce events in this trial.</p></abstract></article-meta></front>
<body><sec><title>Results</title><p>Aspirin reduced events by 20 percent in the treated group.</p></sec></body></article>"""


def write_article(root: Path, pmcid: str, version: int, sidecar: dict | None, body_name: str | None, body: str = "") -> Path:
    d = root / f"{pmcid}.{version}"
    d.mkdir(parents=True, exist_ok=True)
    if sidecar is not None:
        (d / f"{pmcid}.{version}.json").write_text(json.dumps(sidecar), encoding="utf-8")
    if body_name:
        (d / body_name).write_text(body, encoding="utf-8")
    return d


class TestSidecarReader(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _read(self, payload: object) -> dict:
        p = self.root / "PMC1.1.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        return read_pmc_metadata(p)

    def test_real_schema_types_are_parsed_exactly(self) -> None:
        m = self._read(SIDECAR_176545)
        self.assertEqual((m["pmcid"], m["version"], m["pmid"]), ("PMC176545", 1, "12929205"))
        self.assertIsInstance(m["version"], int)
        self.assertIsInstance(m["pmid"], str)  # numeric pmid cast to str
        self.assertIsNone(m["mid"])
        self.assertEqual(m["doi"], "10.1371/journal.pbio.0000005")
        self.assertEqual(m["title"], TITLE_VERBATIM)  # verbatim, including the "Cycleof" typo
        self.assertEqual(m["citation"], SIDECAR_176545["citation"])
        self.assertEqual(m["license_code"], "CC BY")
        for flag in ("is_pmc_openaccess", "is_manuscript", "is_historical_ocr", "is_retracted"):
            self.assertIsInstance(m[flag], bool, flag)
        self.assertEqual((m["is_pmc_openaccess"], m["is_retracted"]), (True, False))

    def test_nulls_are_safe_and_retraction_is_recorded(self) -> None:
        m = self._read(SIDECAR_RETRACTED)
        self.assertIsNone(m["pmid"])  # null stays null: never the string "None" or ""
        self.assertIsNone(m["doi"])
        self.assertEqual((m["mid"], m["version"], m["is_retracted"], m["is_manuscript"]), ("NIHMS12345", 2, True, True))

    def test_title_is_not_normalised(self) -> None:
        odd = "  Two  spaces,\ttab and trailing space "
        self.assertEqual(self._read({**SIDECAR_176545, "title": odd})["title"], odd)

    def test_loose_types_and_garbage_do_not_raise(self) -> None:
        m = self._read({"pmcid": "PMC5", "version": "3", "pmid": "777", "is_retracted": "yes", "license_code": ""})
        self.assertEqual((m["version"], m["pmid"]), (3, "777"))  # digit strings accepted
        self.assertIsNone(m["is_retracted"])  # not a bool: unknown, not guessed
        self.assertIsNone(m["license_code"])
        self.assertEqual(self._read(["not", "a", "dict"]), {})
        self.assertEqual(read_pmc_metadata(self.root / "missing.json"), {})
        (self.root / "bad.json").write_text("{not json", encoding="utf-8")
        self.assertEqual(read_pmc_metadata(self.root / "bad.json"), {})

    def test_sidecar_never_supplies_body_text(self) -> None:
        self.assertFalse({"abstract", "body", "text", "abstract_passages", "fulltext_passages"} & set(self._read(SIDECAR_176545)))


class TestSiblingPairing(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_url_query_is_stripped_and_the_sibling_is_found_at_any_version(self) -> None:
        d = write_article(self.root, "PMC176545", 1, SIDECAR_176545, "PMC176545.1.txt", BODY_176545)
        self.assertEqual(_sibling_body(d / "PMC176545.1.json", read_pmc_metadata(d / "PMC176545.1.json")), d / "PMC176545.1.txt")
        d2 = write_article(self.root, "PMC999001", 2, SIDECAR_RETRACTED, "PMC999001.2.xml", JATS_RETRACTED)
        self.assertEqual(_sibling_body(d2 / "PMC999001.2.json", read_pmc_metadata(d2 / "PMC999001.2.json")), d2 / "PMC999001.2.xml")

    def test_xml_wins_over_txt_and_a_missing_body_gives_none(self) -> None:
        d = write_article(self.root, "PMC999001", 2, SIDECAR_RETRACTED, "PMC999001.2.xml", JATS_RETRACTED)
        (d / "PMC999001.2.txt").write_text("plain text copy", encoding="utf-8")
        self.assertEqual(_sibling_body(d / "PMC999001.2.json", read_pmc_metadata(d / "PMC999001.2.json")).name, "PMC999001.2.xml")
        orphan = write_article(self.root, "PMC777", 1, {**SIDECAR_176545, "pmcid": "PMC777"}, None)
        self.assertIsNone(_sibling_body(orphan / "PMC777.1.json", read_pmc_metadata(orphan / "PMC777.1.json")))

    def test_urls_pointing_at_a_different_version_fall_back_to_the_files_next_to_the_json(self) -> None:
        """The sidecar says .1 but only the .2 files were downloaded: pair by the sidecar's own file stem."""
        d = write_article(self.root, "PMC555", 2, {**SIDECAR_176545, "pmcid": "PMC555", "version": 2}, "PMC555.2.txt", "x")
        self.assertEqual(_sibling_body(d / "PMC555.2.json", read_pmc_metadata(d / "PMC555.2.json")), d / "PMC555.2.txt")


class TestSidecarIngest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.snap = self.root / "snap"
        write_article(self.snap, "PMC176545", 1, SIDECAR_176545, "PMC176545.1.txt", BODY_176545)
        write_article(self.snap, "PMC999001", 2, SIDECAR_RETRACTED, "PMC999001.2.xml", JATS_RETRACTED)
        # not in Challenge_PMCIDs.txt: skipped by name, sidecar and body alike
        write_article(self.snap, "PMC424242", 1, {**SIDECAR_176545, "pmcid": "PMC424242"}, "PMC424242.1.txt", BODY_176545)
        # allow-listed but its body file is missing: the sidecar alone must not create a document
        write_article(self.snap, "PMC888001", 1, {**SIDECAR_176545, "pmcid": "PMC888001", "pmid": 5}, None)
        (self.root / "ids.txt").write_text("PMC176545\nPMC999001\nPMC888001\n", encoding="utf-8")
        self.db = self.root / "p.sqlite"
        self.counts = build_pubmed_index(self.snap, self.root / "ids.txt", self.db)
        self.conn = sqlite3.connect(self.db)
        self.conn.row_factory = sqlite3.Row
        self.addCleanup(self.conn.close)

    def test_real_sidecar_fields_are_persisted(self) -> None:
        r = self.conn.execute("SELECT * FROM articles WHERE pmcid = 'PMC176545'").fetchone()
        self.assertEqual((r["pmid"], r["article_version"], r["doi"], r["mid"]), ("12929205", 1, "10.1371/journal.pbio.0000005", None))
        self.assertIsInstance(r["article_version"], int)
        self.assertEqual(r["title"], TITLE_VERBATIM)
        self.assertEqual(r["citation"], SIDECAR_176545["citation"])
        self.assertEqual(r["license_code"], "CC BY")
        self.assertEqual((r["is_pmc_openaccess"], r["is_manuscript"], r["is_historical_ocr"], r["is_retracted"]), (1, 0, 0, 0))
        self.assertEqual(r["has_fulltext"], 1)

    def test_retracted_article_with_null_pmid_is_recorded_cleanly(self) -> None:
        r = self.conn.execute("SELECT * FROM articles WHERE pmcid = 'PMC999001'").fetchone()
        self.assertEqual((r["article_version"], r["is_retracted"], r["is_manuscript"], r["mid"], r["license_code"]), (2, 1, 1, "NIHMS12345", "CC BY-NC"))
        self.assertIsNone(r["pmid"])  # SQL NULL, not 'None' / ''
        self.assertIsNone(r["doi"])
        self.assertEqual(r["doc_id"], "pmc:PMC999001")  # no PMID, so the document is keyed by PMCID
        self.assertEqual(r["title"], "A retracted study of aspirin")  # the sidecar's title, not the JATS one
        self.assertEqual(self.counts["pmc_retracted"], 1)  # recorded and counted; not silently dropped

    def test_pmid_abstract_vs_pmcid_fulltext_tagging_is_intact(self) -> None:
        def tags(pmcid: str) -> set[tuple[str, str]]:
            return {(p["source"], p["record_id"]) for p in self.conn.execute(
                "SELECT source, record_id FROM passages WHERE doc_id = (SELECT doc_id FROM articles WHERE pmcid = ?)", (pmcid,))}

        self.assertEqual(tags("PMC176545"), {("abstract", "PMID: 12929205"), ("fulltext", "PMCID: PMC176545")})  # PMID came from the sidecar
        self.assertEqual(tags("PMC999001"), {("abstract", "PMCID: PMC999001"), ("fulltext", "PMCID: PMC999001")})  # null pmid: PMCID fallback
        texts = " ".join(p["text"] for p in self.conn.execute("SELECT text FROM passages"))
        self.assertNotIn("Cycleof", texts.replace(TITLE_VERBATIM, ""))  # the title line of the .txt is not a passage
        self.assertNotIn("PLoS Biol", texts)  # sidecar metadata never becomes passage text

    def test_challenge_filter_and_orphan_sidecars(self) -> None:
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM articles WHERE pmcid IN ('PMC424242')").fetchone()[0], 0)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM articles WHERE pmcid = 'PMC888001' OR pmid = '5'").fetchone()[0], 0)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0], 2)
        self.assertEqual(self.counts["skipped_not_in_challenge"], 1)  # PMC424242: one article = one skip (its sidecar travels with the body)
        self.assertEqual(self.counts["skipped_no_body"], 1)  # PMC888001: sidecar without a .txt / .xml

    def test_fts_is_filled_in_bulk_and_matches_the_documents(self) -> None:
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM fts_articles").fetchone()[0], 2)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM fts_articles WHERE fts_articles MATCH 'aspirin'").fetchone()[0], 1)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM fts_articles WHERE fts_articles MATCH 'malaria'").fetchone()[0], 1)


if __name__ == "__main__":
    unittest.main()
