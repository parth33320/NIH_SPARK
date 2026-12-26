"""
Regression tests for the build-speed bug: a per-row DELETE on an FTS5 table (with UNINDEXED key columns) is a full scan, so
ingesting N variables cost O(N^2). The structural guard is the SQL itself: no per-row FTS statements, one bulk fill at the end.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import sqlite3
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ["SPARK_MODEL_BACKEND"] = "mock"  # unit tests never load real weights, whatever the shell has set

import dbgap.ingest as dbgap_ingest  # noqa: E402
import pubmed.ingest as pubmed_ingest  # noqa: E402
from common.io_adapters import write_records  # noqa: E402
from scripts.build_indexes import SPARK_DIR, build_all, default_index_dir  # noqa: E402


def _obj(kind: str, acc: str, study: str, **fields: object) -> dict:
    return {"_meta": {"gapobj_type": kind, "accession": acc, "study_acc": study}, "fields": {"accession": acc, **fields}}


def _add(tf: tarfile.TarFile, name: str, payload: dict | bytes) -> None:
    raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
    info = tarfile.TarInfo(name=name)
    info.size = len(raw)
    tf.addfile(info, io.BytesIO(raw))


def make_archive(path: Path, n_studies: int = 7, vars_per_study: int = 3, shared_variable: bool = False) -> Path:
    with tarfile.open(path, "w:gz") as tf:
        for s in range(1, n_studies + 1):
            acc = f"phs{s:06d}.v1.p1"
            _add(tf, f"dbgap/studies/{acc}/{acc}.json", _obj(
                "study", acc, acc, name=f"Study {s} glucose cohort", description="Fasting glucose study.", main_disease="Diabetes",
                sample_use="WGS", consent_abbrev="GRU", study_version="1", study_pset_number="1"))
            _add(tf, f"dbgap/studies/{acc}/pheno_datasets/pht{s:06d}.v1.p1.json", _obj("dataset", f"pht{s:06d}.v1.p1", acc, name="Labs"))
            _add(tf, f"dbgap/studies/{acc}/analyses/pha{s:06d}.1.json", _obj("analysis", f"pha{s:06d}.1", acc, name="An", description="Analysis text"))
            for v in range(1, vars_per_study + 1):
                phv = "phv99999999" if shared_variable and v == 1 else f"phv{s:04d}{v:04d}"
                _add(tf, f"dbgap/studies/{acc}/variables/{phv}.v1.p1.json", _obj(
                    "variable", f"{phv}.v1.p1", acc, name=f"GLUCOSE_{v}", description="Fasting blood glucose",
                    variable_units="mg/dL", dataset_accession=f"pht{s:06d}.v1.p1"))
    return path


def traced(module, init_name: str, statements: list[str]):
    """Patch `module.init_name` so every connection it returns records the SQL it executes."""
    real = getattr(module, init_name)

    def wrapper(*args, **kwargs):
        conn = real(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    return mock.patch.object(module, init_name, wrapper)


class TestDbgapBuild(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _build(self, archive: Path, db: Path, **kw):
        statements: list[str] = []
        lines: list[str] = []
        with traced(dbgap_ingest, "init_dbgap_sqlite", statements):
            counts = dbgap_ingest.build_dbgap_index(archive, db, on_progress=lines.append, **kw)
        return counts, statements, lines

    def test_no_per_row_fts_statements_only_one_bulk_fill(self) -> None:
        _, stmts, _ = self._build(make_archive(self.root / "a.tar.gz", n_studies=6), self.root / "i.sqlite")
        per_row = [s for s in stmts if re.match(r"\s*DELETE FROM fts_\w+ WHERE", s, re.I) or re.match(r"\s*INSERT INTO fts_\w+ \([^)]*\) VALUES", s, re.I)]
        self.assertEqual(per_row, [], "per-row FTS statements are O(N^2) on FTS5 tables")
        bulk = [s for s in stmts if re.match(r"\s*INSERT INTO fts_\w+ .*SELECT", s, re.I | re.S)]
        self.assertEqual(len(bulk), 3)  # studies, documents, variables: one statement each, regardless of N
        self.assertEqual(len([s for s in stmts if re.match(r"\s*DELETE FROM fts_\w+\s*$", s, re.I)]), 2)  # clear once, then fill

    def test_fts_matches_the_base_tables_and_is_searchable(self) -> None:
        counts, _, _ = self._build(make_archive(self.root / "a.tar.gz", n_studies=5, vars_per_study=4), self.root / "i.sqlite")
        conn = sqlite3.connect(self.root / "i.sqlite")
        self.addCleanup(conn.close)
        q = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
        self.assertEqual((counts["studies"], counts["variables"]), (5, 20))
        self.assertEqual(q("SELECT COUNT(*) FROM fts_variables"), q("SELECT COUNT(*) FROM variables"))
        self.assertEqual(q("SELECT COUNT(*) FROM fts_studies"), q("SELECT COUNT(*) FROM studies") + q("SELECT COUNT(*) FROM documents WHERE phs <> ''"))
        self.assertEqual(q("SELECT COUNT(*) FROM fts_variables WHERE fts_variables MATCH 'glucose'"), 20)
        self.assertEqual(q("SELECT COUNT(*) FROM fts_studies WHERE fts_studies MATCH 'diabetes'"), 5)

    def test_duplicate_ids_are_deduplicated_by_primary_key_and_rebuilds_are_idempotent(self) -> None:
        archive = make_archive(self.root / "a.tar.gz", n_studies=4, vars_per_study=2, shared_variable=True)  # one phv in all 4 studies
        db = self.root / "i.sqlite"
        counts, _, _ = self._build(archive, db)
        self.assertEqual(counts["variables"], 8)  # seen 8 times ...
        conn = sqlite3.connect(db)
        self.addCleanup(conn.close)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM variables").fetchone()[0], 5)  # ... stored 5 times (4 unique + 1 shared)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM fts_variables").fetchone()[0], 5)
        before = conn.execute("SELECT COUNT(*) FROM fts_studies").fetchone()[0]
        self._build(archive, db)  # same database again, as scripts/verify_dbgap_real.py does when appending studies
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM fts_variables").fetchone()[0], 5)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM fts_studies").fetchone()[0], before)

    def test_progress_lines_batched_commits_and_heartbeat(self) -> None:
        counts, stmts, lines = self._build(make_archive(self.root / "a.tar.gz", n_studies=7), self.root / "i.sqlite",
                                           progress_every=3, heartbeat_s=0.0)
        progress = [l for l in lines if "progress:" in l]
        self.assertEqual(len(progress), 2)  # after study 3 and study 6
        self.assertRegex(progress[0], r"\[dbgap\] progress: studies=3 variables=\d+ members=\d+ elapsed=\d+s")
        self.assertIn("studies=6", progress[1])
        self.assertTrue(any("heartbeat" in l for l in lines))  # heartbeat_s=0 -> a line for every record
        self.assertTrue(any("stream finished" in l for l in lines) and any("filled the search indexes" in l for l in lines))
        commits = [s for s in stmts if s.strip().upper() in {"COMMIT", "END"}]
        self.assertGreaterEqual(len(commits), 3)  # 2 batched + the final one: not one giant transaction
        self.assertEqual(counts["studies"], 7)


class TestPubmedBuild(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)  # registered first, so it runs after the connections opened by the tests are closed
        self.tmp_path = self._tmp.name

    def test_pubmed_has_no_per_row_fts_statements_and_dedupes(self) -> None:
        with contextlib.nullcontext(self.tmp_path) as d:
            root = Path(d)
            (root / "snap").mkdir()
            arts = [{"pmcid": f"PMC{i}", "pmid": str(1000 + i), "pub_year": 2020, "pub_month": 1, "pub_type": "Journal Article",
                     "journal": "J", "title": f"Aspirin study {i}", "abstract": "Aspirin reduced events in this trial."} for i in range(1, 9)]
            arts.append(dict(arts[0], title="Aspirin study 1 (updated)"))  # same PMID again: replaces, never duplicates
            write_records(root / "snap" / "a.jsonl", arts)
            (root / "ids.txt").write_text("\n".join(a["pmcid"] for a in arts) + "\n", encoding="utf-8")
            stmts: list[str] = []
            lines: list[str] = []
            with traced(pubmed_ingest, "init_pubmed_sqlite", stmts):
                pubmed_ingest.build_pubmed_index(root / "snap", root / "ids.txt", root / "p.sqlite", on_progress=lines.append, progress_every=4)
            self.assertEqual([s for s in stmts if re.match(r"\s*DELETE FROM fts_\w+ WHERE", s, re.I)], [])
            self.assertEqual([s for s in stmts if re.match(r"\s*INSERT INTO fts_\w+ \([^)]*\) VALUES", s, re.I)], [])
            self.assertEqual(len([s for s in stmts if re.match(r"\s*INSERT INTO fts_articles .*SELECT", s, re.I | re.S)]), 1)
            conn = sqlite3.connect(root / "p.sqlite")
            self.addCleanup(conn.close)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0], 8)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM fts_articles").fetchone()[0], 8)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM fts_articles WHERE fts_articles MATCH 'aspirin'").fetchone()[0], 8)
            self.assertTrue(any("[pubmed] progress:" in l for l in lines) and any("filled the search index" in l for l in lines))

    def test_a_pubmed_update_file_replaces_the_baseline_citation_in_the_search_index(self) -> None:
        import gzip

        def xml(pmid: str, title: str) -> bytes:
            return (f'<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>{pmid}</PMID><Article><Journal><JournalIssue><PubDate>'
                    f"<Year>2020</Year></PubDate></JournalIssue></Journal><ArticleTitle>{title}</ArticleTitle><Abstract><AbstractText>"
                    f"Aspirin text.</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>").encode()

        with contextlib.nullcontext(self.tmp_path) as d:
            root = Path(d)
            (root / "snap").mkdir()
            (root / "ids.txt").write_text("PMC1\n", encoding="utf-8")
            for name, title in (("pubmed26n0001.xml.gz", "Original title"), ("pubmed26n0002.xml.gz", "Corrected title")):  # sorted: update last
                with gzip.open(root / "snap" / name, "wb") as f:
                    f.write(xml("1001", title))
            pubmed_ingest.build_pubmed_index(root / "snap", root / "ids.txt", root / "p.sqlite")
            conn = sqlite3.connect(root / "p.sqlite")
            self.addCleanup(conn.close)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM fts_articles").fetchone()[0], 1)
            self.assertEqual(conn.execute("SELECT title FROM fts_articles WHERE pmid = '1001'").fetchone()[0], "Corrected title")


class TestBuildScript(unittest.TestCase):
    def test_default_index_dir_is_inside_the_repo_not_the_docker_path(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SPARK_INDEX_DIR", None)
            self.assertEqual(default_index_dir(), SPARK_DIR / "index")
            self.assertEqual(default_index_dir().name, "index")
            self.assertNotEqual(default_index_dir().resolve(), Path("/index").resolve())
            os.environ["SPARK_INDEX_DIR"] = "/somewhere/else"
            self.assertEqual(default_index_dir(), Path("/somewhere/else"))

    def test_output_folder_is_created_and_announced_before_the_archive_is_read(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data = root / "data"
            data.mkdir()
            make_archive(data / "dbgap.tar.gz", n_studies=4)
            idx = root / "new" / "nested" / "index"  # does not exist yet
            seen: list[tuple[str, bool]] = []

            def say(line: str) -> None:
                seen.append((line, idx.is_dir()))

            report = build_all(data, idx, only="dbgap", say=say)
            first_line, dir_existed_then = seen[0]
            self.assertIn(str(idx.resolve()), first_line)  # line 1 is the resolved output folder ...
            self.assertIn("created", first_line)
            self.assertTrue(dir_existed_then)  # ... and the folder already exists at that moment
            text = "\n".join(l for l, _ in seen)
            self.assertRegex(text, r"\[dbgap\] stream finished: studies=4")
            self.assertTrue((idx / "dbgap.sqlite").is_file() and not (idx / "dbgap.sqlite.building").exists())
            self.assertTrue((idx / "build_report.json").is_file())
            self.assertEqual(report["dbgap"]["counts"]["studies"], 4)

    def test_missing_archive_is_a_clear_error_not_a_scan_of_the_input_dir(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError) as ctx:
                build_all(Path(d), Path(d) / "idx", only="dbgap", say=lambda s: None)
            self.assertIn("dbgap.tar.gz", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
