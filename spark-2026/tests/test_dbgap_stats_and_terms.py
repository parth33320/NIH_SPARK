from __future__ import annotations

import io
import json
import sqlite3
import tarfile
import tempfile
import unittest
from pathlib import Path

from common.dbgap_terms import (
    canonical_assay,
    classify_terms,
    extract_assay_terms,
    is_age_variable,
    normalize_age_range,
    unit_to_years_factor,
)
from common.io_adapters import read_records, write_records
from dbgap.ingest import build_dbgap_index, parse_var_summary
from dbgap.task100_feasibility import evaluate_cohort_query, run_task100

FIXTURES = Path(__file__).parent / "fixtures"
OFFICIAL_QUERY = (
    "Find dbGaP studies involving adult participants with lung adenocarcinoma as the primary disease, where "
    "participant-level data include a history of smoking or smoking exposure and whole genomic sequences."
)


def _obj(kind: str, acc: str, study: str, **fields: object) -> dict:
    return {"_meta": {"gapobj_type": kind, "accession": acc, "study_acc": study}, "fields": {"accession": acc, **fields}}


def _add(tf: tarfile.TarFile, name: str, payload: dict | bytes) -> None:
    raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
    info = tarfile.TarInfo(name=name)
    info.size = len(raw)
    tf.addfile(info, io.BytesIO(raw))


def _summary(study: str, pht: str, variables: str) -> bytes:
    return (
        f'<?xml-stylesheet type="text/xsl" href="varreports_v3.xsl"?><data_table name="T" dataset_id="{pht}.v1" '
        f'study_id="{study}" participant_set="1" date_created="2025/01/01"><description>d</description>{variables}</data_table>'
    ).encode("utf-8")


def _var(vid: str, name: str, ctype: str, units: str, stat: str, desc: str = "d", extra: str = "") -> str:
    u = f' units="{units}"' if units else ""
    return (f'<variable id="{vid}" var_name="{name}" calculated_type="{ctype}"{u} reported_type="numeric">'
            f"<description>{desc}</description><total><stats>{stat}{extra}</stats></total></variable>")


class TestTerms(unittest.TestCase):
    def test_assay_synonyms_map_to_canonical_terms(self) -> None:
        for text in ("whole genomic sequences", "Whole Genome Sequencing", "whole-genome sequencing", "WGS", "WGS_markerset_grc37"):
            self.assertEqual(canonical_assay(text), "WGS", text)
        for text in ("Exome Sequencing", "whole exome sequencing", "WXS", "WES_markerset_grc38"):
            self.assertEqual(canonical_assay(text), "WXS", text)
        for text in ("RNA Sequencing", "RNA-Seq", "Transcriptome Sequencing", "Full Transcriptome Sequencing", "Seq_RNA_Expression"):
            self.assertEqual(canonical_assay(text), "RNA-Seq", text)
        for text in ("Array_SNP", "Seq_DNA_SNP_CNV", "Imputation_SNP", "GWAS", "genotyping array"):
            self.assertIn("SNP", extract_assay_terms(text), text)
        self.assertEqual(extract_assay_terms("Seq_RNA_Expression_SC"), ["RNA-Seq", "scRNA-Seq"])

    def test_assay_terms_are_separated_from_design_terms(self) -> None:
        assay, design, other = classify_terms(
            ["WGS", "Interventional", "Randomized Controlled Clinical Trial", "Whole Genome Sequencing", "Case-Control",
             "Longitudinal Cohort", "Tumor vs. Matched-Normal", "Not Provided", "OTHER", "Seq_DNA_SNP_CNV", "Phase III"]
        )
        self.assertEqual(assay, ["WGS", "SNP", "CNV"])
        self.assertEqual(design, ["Interventional", "Randomized", "Case-Control", "Cohort", "Longitudinal"])
        self.assertEqual(other, ["Tumor vs. Matched-Normal"])
        for d in design:
            self.assertNotIn(d, assay)

    def test_free_text_only_adds_core_assays(self) -> None:
        assay, _, _ = classify_terms([], free_text="Whole-exome sequencing of AML; ATAC-seq also run")
        self.assertEqual(assay, ["WXS"])


class TestAgeNormalisation(unittest.TestCase):
    def test_unit_factors(self) -> None:
        self.assertEqual(unit_to_years_factor("years"), 1.0)
        self.assertAlmostEqual(unit_to_years_factor("months"), 1 / 12)
        self.assertAlmostEqual(unit_to_years_factor("days"), 1 / 365.25)
        self.assertIsNone(unit_to_years_factor("lbs"))

    def test_sixty_months_is_five_years_not_adult(self) -> None:
        lo, hi, basis = normalize_age_range(12, 60, "months", "AGE_MO", "Age in months")  # type: ignore[misc]
        self.assertEqual((lo, hi, basis), (1.0, 5.0, "reported"))
        self.assertLess(hi, 18)
        # months named only in the description, no unit column
        self.assertEqual(normalize_age_range(12, 60, "", "AGE", "Age in months")[:2], (1.0, 5.0))  # type: ignore[index]
        # no unit at all and plausible values: assumed years, and labelled as such
        self.assertEqual(normalize_age_range(32, 85, "", "AGE", "Age"), (32.0, 85.0, "assumed_years"))
        # a unit named in the description is "inferred", not assumed
        self.assertEqual(normalize_age_range(0, 86, "", "AGE", "Age of subject in years"), (0.0, 86.0, "inferred"))
        # negative values (z-scores) are never ages
        self.assertIsNone(normalize_age_range(-2.43, 2.85, "", "AGE_Z", "Age z"))
        # non-time units and impossible values are rejected rather than guessed
        self.assertIsNone(normalize_age_range(1, 5, "in", "AGE_IN", "Age"))
        self.assertIsNone(normalize_age_range(200, 900, "years", "AGE", "Age"))

    def test_age_variable_detection_uses_whole_words(self) -> None:
        for name, desc in (("AGE", "Age"), ("COLLECTION_AGE", "Age sample was collected"), ("AgeAtVisit", ""), ("X", "Age in years")):
            self.assertTrue(is_age_variable(name, desc), name)
        for name, desc in (("AGE_R", "Age (years)"), ("AGE", "Age of subject in years")):
            self.assertTrue(is_age_variable(name, desc), name)
        # real false positives found in the 200-study subset: derived scores that merely mention age
        for name, desc in (("STAGE", "Tumor stage of sample"), ("IMAGE_ID", "Image"), ("AGE_ONSET", "Disease onset age"),
                           ("PCT", "Percentage"), ("MOTHER_AGE", "Age of mother"),
                           ("BMIZ", "Age and sex standardized body mass index (BMI) z score"),
                           ("FIB4_SCORE", "Calculation estimating liver fibrosis based on age, AST, ALT, and platelets"),
                           ("DOSAGE", "Dosage given at this age")):
            self.assertFalse(is_age_variable(name, desc), name)


class TestVarSummaryParsing(unittest.TestCase):
    def test_real_phs001954_summary_has_age_32_to_85(self) -> None:
        rows = {r["phv"]: r for r in parse_var_summary((FIXTURES / "phs001954.v2.p1.pht009798.var_summary.xml").read_bytes())}
        age = rows["phv00424242"]
        self.assertEqual((age["min"], age["max"], age["units"], age["mean"]), (32.0, 85.0, "years", 62.86))
        self.assertEqual(age["accession"], "phv00424242.v2.p1")
        smoking = rows["phv00534362"]
        self.assertIsNone(smoking["min"])  # string variable: no numeric range
        self.assertEqual(smoking["distribution"]["never-smoker"], 161)
        self.assertIsNone(rows["phv00424243"]["min"])  # enum_integer exposes min_count/max_count, not min/max

    def test_consent_group_rows_merge_only_when_total_missing(self) -> None:
        both = _summary("phs1.v1", "pht1", _var("phv00000001.v1.p1.c1", "AGE", "integer", "years", '<stat n="5" min="40" max="50"/>')
                        + _var("phv00000001.v1.p1", "AGE", "integer", "years", '<stat n="9" min="30" max="60"/>')
                        + _var("phv00000001.v1.p1.c2", "AGE", "integer", "years", '<stat n="4" min="35" max="70"/>'))
        self.assertEqual([(r["min"], r["max"]) for r in parse_var_summary(both)], [(30.0, 60.0)])
        groups = _summary("phs1.v1", "pht1", _var("phv00000002.v1.p1.c1", "AGE", "integer", "years", '<stat n="5" min="40" max="50"/>')
                          + _var("phv00000002.v1.p1.c2", "AGE", "integer", "years", '<stat n="4" min="35" max="70"/>'))
        row = parse_var_summary(groups)[0]
        self.assertEqual((row["min"], row["max"], row["n"], row["mean"]), (35.0, 70.0, 9.0, None))


class TestIngestStatsAndT100(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _archive(self) -> Path:
        path = self.root / "dbgap.tar.gz"
        lung, kids, adults = "phs001954.v2.p1", "phs000500.v1.p1", "phs000600.v1.p1"
        with tarfile.open(path, "w:gz") as tf:
            _add(tf, f"dbgap/studies/{lung}/{lung}.json", _obj(
                "study", lung, lung, name="ICPC: Proteogenomics of Early Stage Lung Adenocarcinoma in Taiwan",
                description="Lung cancer in East Asia ...", main_disease="Adenocarcinoma of Lung", study_type="Case Set",
                study_design="Case Set", sample_use=["RNA-Seq", "WGS", "WXS"], consent_abbrev="GRU-NPU",
                study_version="2", study_pset_number="1"))
            # the real file comes BEFORE the variable JSONs in the archive: the post-pass must still join them
            _add(tf, f"dbgap/studies/{lung}/pheno_datasets/pht009798.v2.p1.var_summary.xml",
                 (FIXTURES / "phs001954.v2.p1.pht009798.var_summary.xml").read_bytes())
            for acc, name, desc, units in (
                ("phv00424242.v2.p1", "AGE", "Age", "years"),
                ("phv00534361.v1.p1", "STAGE", "Tumor stage of sample", "Not Provided"),
                ("phv00534362.v1.p1", "SMOKING", "Smoking status of subject", "Not Provided"),
            ):
                _add(tf, f"dbgap/studies/{lung}/variables/{acc}.json", _obj(
                    "variable", acc, lung, name=name, description=desc, variable_units=units, dataset_accession="pht009798.v2.p1"))
            # pediatric study: AGE reported in MONTHS, 12-60 -> 1-5 years
            _add(tf, f"dbgap/studies/{kids}/{kids}.json", _obj(
                "study", kids, kids, name="Pediatric lung adenocarcinoma WGS", description="x", main_disease="Adenocarcinoma of Lung",
                sample_use="WGS", consent_abbrev="GRU", study_version="1", study_pset_number="1"))
            _add(tf, f"dbgap/studies/{kids}/pheno_datasets/pht000001.v1.p1.var_summary.xml", _summary(kids, "pht000001", _var(
                "phv00050001.v1.p1", "AGE_MO", "integer", "months", '<stat n="30" min="12" max="60"/>', desc="Age in months")
                + _var("phv00050002.v1.p1", "SMOKING", "string", "", '<stat n="30" nulls="0"/>', desc="Smoking status")))
            for acc, name, desc, units in (("phv00050001.v1.p1", "AGE_MO", "Age in months", "months"),
                                           ("phv00050002.v1.p1", "SMOKING", "Smoking status", "")):
                _add(tf, f"dbgap/studies/{kids}/variables/{acc}.json", _obj(
                    "variable", acc, kids, name=name, description=desc, variable_units=units, dataset_accession="pht000001.v1.p1"))
            # adult study with no numeric age statistics at all
            _add(tf, f"dbgap/studies/{adults}/{adults}.json", _obj(
                "study", adults, adults, name="Lung adenocarcinoma smokers WGS", description="x", main_disease="Adenocarcinoma of Lung",
                sample_use="WGS", consent_abbrev="GRU", study_version="1", study_pset_number="1"))
            _add(tf, f"dbgap/studies/{adults}/variables/phv00060001.v1.p1.json", _obj(
                "variable", "phv00060001.v1.p1", adults, name="AGE", description="Age", variable_units="years", dataset_accession="pht000002.v1.p1"))
        return path

    def test_stats_join_and_age_normalisation_in_index(self) -> None:
        db = self.root / "i.sqlite"
        counts = build_dbgap_index(self._archive(), db)
        self.assertEqual(counts["variable_stats"], 6 + 2)  # 6 variables in the real pht009798 file + 2 pediatric
        self.assertEqual(counts["age_variables"], 2)
        self.assertEqual(counts["studies_with_age_bounds"], 2)
        conn = sqlite3.connect(db)
        conn.row_factory = sqlite3.Row
        age = conn.execute("SELECT * FROM variables WHERE phv = 'phv00424242'").fetchone()
        self.assertEqual((age["min_val"], age["max_val"], age["units"]), (32.0, 85.0, "years"))
        self.assertEqual((age["is_age"], age["age_min_years"], age["age_max_years"], age["age_unit_basis"]), (1, 32.0, 85.0, "reported"))
        self.assertEqual(json.loads(age["stats_json"])["mean"], 62.86)
        self.assertEqual(conn.execute("SELECT is_age FROM variables WHERE phv = 'phv00534361'").fetchone()[0], 0)  # STAGE
        smoking = json.loads(conn.execute("SELECT stats_json FROM variables WHERE phv = 'phv00534362'").fetchone()[0])
        self.assertEqual(smoking["distribution"]["former-smoker"], 33)
        months = conn.execute("SELECT * FROM variables WHERE phv = 'phv00050001'").fetchone()
        self.assertEqual((months["min_val"], months["max_val"], months["units"]), (12.0, 60.0, "months"))
        self.assertEqual((months["age_min_years"], months["age_max_years"]), (1.0, 5.0))
        none_stats = conn.execute("SELECT age_min_years FROM variables WHERE phv = 'phv00060001'").fetchone()[0]
        self.assertIsNone(none_stats)
        conn.close()

    def test_official_lung_adenocarcinoma_query_returns_only_the_real_study(self) -> None:
        db = self.root / "i.sqlite"
        build_dbgap_index(self._archive(), db)
        q = self.root / "q.jsonl"
        write_records(q, [{"metadata": {"team_id": "t", "submission_id": "s", "info_need_id": "dbT2_001", "info_need": OFFICIAL_QUERY}},
                          {"metadata": {"team_id": "t", "submission_id": "s", "info_need_id": "adult_only", "info_need": "Find WGS studies of adults with lung adenocarcinoma."}},
                          {"metadata": {"team_id": "t", "submission_id": "s", "info_need_id": "age_20_30", "info_need": "Find WGS studies of patients with lung adenocarcinoma aged 20 to 30."}}])
        out = self.root / "o.jsonl"
        run_task100(db, q, out, min_partial_fraction=1.0)  # full matches: what each need strictly asks for
        rows = {r["metadata"]["info_need_id"]: r["results"] for r in read_records(out)}
        # months-only pediatric study (1-5 yrs) and the study with no numeric age bounds are both excluded
        self.assertEqual(rows["dbT2_001"], ["phs001954.v2.p1"])
        # phs000600 has no numeric age data and nothing pediatric in its text: admitted as an INFERRED adult study and ranked
        # after the numerically verified phs001954. The months-only pediatric study (1-5 years) stays excluded.
        self.assertEqual(rows["adult_only"], ["phs001954.v2.p1", "phs000600.v1.p1"])
        strict = evaluate_cohort_query(db, {"info_need_id": "s", "info_need": "Find WGS studies of adults with lung adenocarcinoma."}, strict_age=True, min_partial_fraction=1.0)
        self.assertEqual([s["accession"] for s in strict["studies"]], ["phs001954.v2.p1"])
        self.assertEqual(rows["age_20_30"], [])  # real range is 32-85


if __name__ == "__main__":
    unittest.main()
