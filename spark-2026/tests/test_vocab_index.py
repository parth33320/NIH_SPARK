"""Vocabulary pipeline on tiny synthetic files in the real SNOMED RF2 / Loinc.csv / RXNCONSO / MRCONSO formats (no licensed data)."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

os.environ["SPARK_MODEL_BACKEND"] = "mock"

from common.local_llm import load_offline_llm
from common.vocab_index import VocabIndex
from common.vocab_sources import LOINC, RXNORM, SNOMED, UMLS
from dbgap.task67_normalize import run_task67
from dbgap.task67_vocab import normalize_variable_indexed
from scripts.build_vocab_index import build_vocab_index

REPO = Path(__file__).resolve().parent.parent.parent
FSN, SYN, PREF, US = "900000000000003001", "900000000000013009", "900000000000548007", "900000000000509007"


def _w(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def _desc(i: str, active: str, concept: str, type_id: str, term: str) -> str:
    return "\t".join([i, "20200101", active, "9", concept, "en", type_id, term, "900000000000448009"])


def _lang(i: str, desc_id: str) -> str:
    return "\t".join([f"r{i}", "20200101", "1", "9", US, desc_id, PREF])


def _mrconso(cui: str, ts: str, stt: str, ispref: str, sab: str, tty: str, code: str, text: str, suppress: str = "N") -> str:
    return "|".join([cui, "ENG", ts, "L1", stt, "S1", ispref, "A1", "", "", "", sab, tty, code, text, "0", suppress, ""]) + "|"


def _rxn(rxcui: str, tty: str, text: str, sab: str = "RXNORM", suppress: str = "N") -> str:
    return "|".join([rxcui, "ENG", "P", "L1", "PF", "S1", "Y", "A1", "", "", "", sab, tty, rxcui, text, "0", suppress, ""]) + "|"


class VocabFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        snomed, loinc, rx, umls = root / "snomed", root / "loinc", root / "rxnorm", root / "umls"
        rf2 = snomed / "Snapshot" / "Terminology"
        _w(rf2 / "sct2_Concept_Snapshot_US1000124_20200301.txt", [
            "id\teffectiveTime\tactive\tmoduleId\tdefinitionStatusId",
            "44054006\t20200101\t1\t9\t900000000000074008",
            "38341003\t20200101\t1\t9\t900000000000074008",
            "99999999\t20200101\t0\t9\t900000000000074008",  # inactive: must not be indexed
        ])
        _w(rf2 / "sct2_Description_Snapshot-en_US1000124_20200301.txt", [
            "id\teffectiveTime\tactive\tmoduleId\tconceptId\tlanguageCode\ttypeId\tterm\tcaseSignificanceId",
            _desc("d1", "1", "44054006", FSN, "Diabetes mellitus type 2 (disorder)"),
            _desc("d2", "1", "44054006", SYN, "Type 2 diabetes mellitus"),
            _desc("d3", "1", "44054006", SYN, "T2DM"),
            _desc("d4", "1", "38341003", FSN, "Hypertensive disorder, systemic arterial (disorder)"),
            _desc("d5", "1", "38341003", SYN, "Hypertension"),
            _desc("d6", "1", "99999999", SYN, "Retired thing"),
        ])
        _w(rf2 / "der2_cRefset_LanguageSnapshot-en_US1000124_20200301.txt", [
            "id\teffectiveTime\tactive\tmoduleId\trefsetId\treferencedComponentId\tacceptabilityId",
            _lang("1", "d2"), _lang("2", "d5"),
        ])
        _w(loinc / "Loinc.csv", [
            "LOINC_NUM,COMPONENT,CLASS,STATUS,SHORTNAME,LONG_COMMON_NAME,RELATEDNAMES2,EXAMPLE_UCUM_UNITS",
            '2339-0,Glucose,CHEM,ACTIVE,Glucose Bld-mCnc,Glucose [Mass/volume] in Blood,Blood sugar; FBG,mg/dL',
            '2093-3,Cholesterol,CHEM,ACTIVE,Cholest SerPl-mCnc,Cholesterol [Mass/volume] in Serum or Plasma,Total cholesterol,mg/dL',
            '0000-0,Old,CHEM,DEPRECATED,Old,Old deprecated test,,',
        ])
        _w(rx / "rrf" / "RXNCONSO.RRF", [
            _rxn("6809", "IN", "Metformin"), _rxn("6809", "SY", "Glucophage"),
            _rxn("83367", "IN", "Atorvastatin"), _rxn("1", "IN", "Ignored", sab="MSH"), _rxn("2", "IN", "Hidden", suppress="O"),
        ])
        _w(umls / "META" / "MRCONSO.RRF", [
            _mrconso("C0001779", "P", "PF", "Y", "SNOMEDCT_US", "PT", "397669002", "Age"),
            _mrconso("C0001779", "S", "VO", "N", "MSH", "SY", "D000367", "Ages"),
            _mrconso("C0036864", "P", "PF", "Y", "MSH", "MH", "D012723", "Sex"),
            _mrconso("C0000000", "P", "PF", "Y", "MSH", "MH", "X", "Suppressed concept", suppress="O"),
        ])
        cls.index_dir = root / "index"
        cls.sources = {SNOMED: snomed, LOINC: loinc, RXNORM: rx, UMLS: umls}
        cls.db = build_vocab_index(cls.sources, cls.index_dir, say=lambda s: None)
        cls.vocab = VocabIndex(cls.db)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.vocab.close()
        cls._tmp.cleanup()


class TestParsersAndBuilder(VocabFixture):
    def test_all_four_vocabularies_are_built(self) -> None:
        self.assertEqual(set(self.vocab.available()), {SNOMED, LOINC, RXNORM, UMLS})
        self.assertEqual(self.db.name, "vocab.sqlite")
        self.assertFalse((self.index_dir / "vocab.sqlite.building").exists())

    def test_snomed_preferred_term_not_fsn_and_inactive_dropped(self) -> None:
        c = self.vocab.concept(SNOMED, "44054006")
        self.assertEqual((c.name, c.tag), ("Type 2 diabetes mellitus", "disorder"))
        self.assertIsNone(self.vocab.concept(SNOMED, "99999999"))
        self.assertEqual(self.vocab.search("T2DM", SNOMED)[0].code, "44054006")  # synonym is searchable

    def test_loinc_long_name_and_deprecated_dropped(self) -> None:
        self.assertEqual(self.vocab.concept(LOINC, "2339-0").name, "Glucose [Mass/volume] in Blood")
        self.assertIsNone(self.vocab.concept(LOINC, "0000-0"))
        self.assertEqual(self.vocab.search("fasting blood sugar", LOINC)[0].code, "2339-0")

    def test_rxnorm_only_rxnorm_source_and_unsuppressed(self) -> None:
        self.assertEqual(self.vocab.concept(RXNORM, "6809").name, "Metformin")
        self.assertIsNone(self.vocab.concept(RXNORM, "1"))
        self.assertIsNone(self.vocab.concept(RXNORM, "2"))
        self.assertEqual(self.vocab.search("glucophage", RXNORM)[0].code, "6809")

    def test_umls_preferred_atom_and_suppressed_dropped(self) -> None:
        self.assertEqual(self.vocab.concept(UMLS, "C0001779").name, "Age")
        self.assertIsNone(self.vocab.concept(UMLS, "C0000000"))

    def test_search_stays_inside_one_vocabulary(self) -> None:
        self.assertEqual(self.vocab.search("metformin", LOINC), [])

    def test_index_is_read_only(self) -> None:
        import sqlite3

        with self.assertRaises(sqlite3.OperationalError):
            self.vocab.conn.execute("DELETE FROM concepts")


class TestTask67AgainstIndex(VocabFixture):
    def test_maps_to_preferred_vocab_and_term(self) -> None:
        suite = load_offline_llm()
        glucose = normalize_variable_indexed({"phv": "phv1", "name": "FBG", "description": "Fasting blood glucose [Mass/volume] in Blood", "units": "mg/dL"}, self.vocab, suite)
        self.assertIn("LOINC", glucose["targets"])
        self.assertTrue(glucose["targets"]["LOINC"][0].startswith("2339-0 | "))
        self.assertTrue(all("|" in t for ts in glucose["targets"].values() for t in ts))  # "<code> | <preferred term>"

    def test_gibberish_maps_to_nothing(self) -> None:
        r = normalize_variable_indexed({"phv": "phv2", "name": "ZZQX", "description": "qqqxxx zzzyyy"}, self.vocab, load_offline_llm())
        self.assertEqual((r["targets"], r["mapping_type"]), ({}, ""))

    def test_run_task67_requires_a_vocab_unless_builtin_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                run_task67(db_path=Path(d) / "x.sqlite", input_path=None, output_path=Path(d) / "o.jsonl", vocab_db=Path(d) / "missing.sqlite")


class TestLoincPrefersTheMainTable(unittest.TestCase):
    def test_loinc_table_folder_wins_over_accessory_copy(self) -> None:
        from common.vocab_sources import SourceTree, iter_loinc

        header = "LOINC_NUM,COMPONENT,CLASS,STATUS,SHORTNAME,LONG_COMMON_NAME,RELATEDNAMES2,EXAMPLE_UCUM_UNITS\n"
        with tempfile.TemporaryDirectory() as d:
            main, extra = Path(d) / "LoincTable", Path(d) / "AccessoryFiles" / "PanelsAndForms"
            main.mkdir(parents=True)
            extra.mkdir(parents=True)
            (main / "Loinc.csv").write_text(header + "1-1,Glucose,CHEM,ACTIVE,G,Glucose in Blood,,mg/dL\n", encoding="utf-8")
            (extra / "Loinc.csv").write_text(header + "9-9,Decoy,CHEM,ACTIVE,D,Decoy panel row,,\n", encoding="utf-8")
            self.assertEqual([r.code for r in iter_loinc(SourceTree(Path(d)))], ["1-1"])


class TestEvalTask1Script(VocabFixture):
    def test_prints_backend_and_explains_a_row(self) -> None:
        import contextlib
        import io
        import json

        from scripts import eval_task1_sample

        with tempfile.TemporaryDirectory() as d:
            sample = Path(d) / "sample.jsonl"
            row = {"metadata": {"mapping_id": "dbT1_001"},
                   "source_variable": {"study_accession": "phs1", "variable_accession": "phv1", "variable_name": "FBG",
                                       "variable_description": "Fasting blood sugar"},
                   "mapping_targets": {"mapping_type": "exact", "LOINC_targets": ["2339-0 | Glucose [Mass/volume] in Blood"],
                                       "SNOMED_CT_targets": [], "RxNorm_targets": [], "UMLS_targets": []}}
            sample.write_text(json.dumps(row) + "\n", encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                eval_task1_sample.main(["--index-dir", str(self.index_dir), "--sample", str(sample), "--explain", "FBG", "--top", "3"])
        text = out.getvalue()
        self.assertTrue(text.startswith("backend=mock (DeterministicMockSuite)"))
        self.assertIn("NOT the real models", text)
        self.assertIn("=== FBG (dbT1_001) ===", text)
        self.assertIn("official LOINC 2339-0:", text)
        self.assertIn("OR stage:", text)


class TestLicensedFilesNeverCommitted(unittest.TestCase):
    def test_gitignore_covers_licensed_sources_and_the_built_index(self) -> None:
        if shutil.which("git") is None or not (REPO / ".git").exists():
            self.skipTest("git checkout not available")
        paths = [
            "spark-2026/vocab_src/snomed/x.txt", "sct2_Concept_Snapshot_US1000124_20200301.txt", "Loinc.csv", "RXNCONSO.RRF",
            "MRCONSO.RRF", "SnomedCT_USEditionRF2_PRODUCTION_20200301T120000Z/x", "umls-2024AB-full.zip", "spark-2026/index/vocab.sqlite",
        ]
        for p in paths:
            r = subprocess.run(["git", "check-ignore", "-q", p], cwd=REPO)
            self.assertEqual(r.returncode, 0, f"{p} is not git-ignored")


if __name__ == "__main__":
    unittest.main()
