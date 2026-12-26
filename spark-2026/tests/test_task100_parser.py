from __future__ import annotations

import io
import json
import socket
import tarfile
import tempfile
import unittest
from pathlib import Path

import dbgap.task100_feasibility as t100
from common.io_adapters import read_records, write_records
from dbgap.ingest import build_dbgap_index
from dbgap.task100_requirements import parse_requirements, uncovered_tokens
from dbgap.task100_feasibility import evaluate_cohort_query, parse_cohort_query, run_task100


def _by_type(query: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for p in parse_cohort_query(query):
        out.setdefault(p["type"], []).append(p)
    return out


def _values(query: str, ptype: str) -> list[str]:
    return [p["value"] for p in _by_type(query).get(ptype, [])]


class TestParser(unittest.TestCase):
    def test_official_sample_information_needs(self) -> None:
        q1 = ("Find dbGaP studies involving adult participants with lung adenocarcinoma as the primary disease, where participant-level "
              "data include a history of smoking or smoking exposure and whole genomic sequences.")
        p = _by_type(q1)
        self.assertEqual((p["age"][0]["min"], p["age"][0]["max"]), (18.0, None))
        self.assertEqual(_values(q1, "modality"), ["WGS"])  # "whole genomic sequences"
        self.assertEqual(_values(q1, "condition"), ["lung adenocarcinoma", "smoking"])  # primary disease + history of X

        q2 = ("Which dbGaP studies are focused on participants with system lupus erythematosus (SLE) and also have information about "
              "serum antinuclear antibody (ANA) titers?")
        c = _by_type(q2)["condition"][0]
        self.assertEqual((c["value"], c["aliases"]), ("system lupus erythematosus", ["sle"]))

        q3 = "Find dbGaP studies involving adult participants with cancer who received pembrolizumab."
        self.assertEqual((_values(q3, "condition"), _values(q3, "medication")), (["cancer"], ["pembrolizumab"]))

        q4 = ("Find dbGaP studies involving adult participants with cancer who received pembrolizumab (Keytruda), with treatment response, "
              "genomic data, and information on adverse events.")
        m = _by_type(q4)["medication"][0]
        self.assertEqual((m["value"], m["aliases"]), ("pembrolizumab", ["keytruda"]))
        self.assertEqual(_values(q4, "condition"), ["cancer"])  # "treatment response", "genomic data" are not diseases

        q5 = "Which dbGaP studies are related to Alzheimer disease and are African American cohort studies ?"
        self.assertEqual((_values(q5, "condition"), _values(q5, "design")), (["alzheimer disease"], ["Cohort"]))

        q6 = ("Show dbGaP case-control studies in which heart failure is a related or secondary condition rather than the main disease, "
              "and for which an Affymetrix genotype marker set is available.")
        self.assertEqual((_values(q6, "condition"), _values(q6, "design")), (["heart failure"], ["Case-Control"]))

    def test_unseen_queries(self) -> None:
        q = "Find pediatric asthma studies with RNA-Seq data."
        p = _by_type(q)
        self.assertEqual((p["age"][0]["min"], p["age"][0]["max"]), (None, 17.99))
        self.assertEqual((_values(q, "modality"), _values(q, "condition")), (["RNA-Seq"], ["asthma"]))
        self.assertNotIn("medication", p)

    def test_age_bounds(self) -> None:
        def age(q: str) -> tuple:
            a = _by_type(q)["age"][0]
            return a["min"], a["max"]

        self.assertEqual(age("Find WGS studies of patients with type 2 diabetes aged 5 to 12."), (5.0, 12.0))
        self.assertEqual(age("studies of subjects aged between 20 and 40 years"), (20.0, 40.0))
        self.assertEqual(age("participants between 6 and 24 months old"), (round(6 / 12, 4), 2.0))  # months -> years
        self.assertEqual(age("patients over 65 with hypertension"), (65.0, None))
        self.assertEqual(age("adults over 65 with hypertension"), (65.0, None))  # explicit bound beats the "adults" keyword
        self.assertEqual(age("children under 5 with asthma"), (None, 5.0))
        self.assertEqual(age("older adults with dementia"), (65.0, None))
        self.assertEqual(age("infants with RSV"), (None, 2.0))
        self.assertEqual(age("adolescent obesity cohort"), (12.0, 17.99))
        self.assertNotIn("age", _by_type("studies with over 50 participants and diabetes"))  # a count is not an age
        self.assertNotIn("age", _by_type("adult-onset diabetes studies"))  # "adult-onset" is a disease name

    def test_legacy_phrasings_still_parse(self) -> None:
        q = "Find WGS studies of adults with type 2 diabetes and GRU consent."
        self.assertEqual((_values(q, "modality"), _values(q, "condition"), _values(q, "consent")), (["WGS"], ["type 2 diabetes"], ["GRU"]))
        q = "Find RNA-seq studies of patients with Alzheimer disease aged 60 to 80."
        self.assertEqual((_values(q, "modality"), _values(q, "condition")), (["RNA-Seq"], ["alzheimer disease"]))
        self.assertEqual(_values("studies with health/medical/biomedical consent and WES data", "consent"), ["HMB"])
        self.assertEqual(_values("studies using whole-exome sequencing", "modality"), ["WXS"])

    def test_assay_and_design_words_are_never_diseases(self) -> None:
        for q in ("Find studies with RNA-Seq data", "Find randomized studies with GWAS data", "Find case-control studies with WGS"):
            self.assertEqual(_values(q, "condition"), [], q)

    def test_unparseable_need_returns_nothing_not_everything(self) -> None:
        self.assertEqual(parse_cohort_query("hello there"), [])
        self.assertEqual(parse_cohort_query(""), [])

    def test_no_llm_or_model_is_involved(self) -> None:
        self.assertFalse(hasattr(t100, "load_offline_llm"))
        self.assertFalse(hasattr(t100, "OfflineLLMBackend"))


# --------------------------------------------------------------------------- #
# End to end on a fixture in the real archive layout
# --------------------------------------------------------------------------- #
def _obj(kind: str, acc: str, study: str, **fields: object) -> dict:
    return {"_meta": {"gapobj_type": kind, "accession": acc, "study_acc": study}, "fields": {"accession": acc, **fields}}


def _add(tf: tarfile.TarFile, name: str, payload: dict | bytes) -> None:
    raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
    info = tarfile.TarInfo(name=name)
    info.size = len(raw)
    tf.addfile(info, io.BytesIO(raw))


def _summary(study: str, variables: str) -> bytes:
    return (f'<data_table name="T" dataset_id="pht000001.v1" study_id="{study}" participant_set="1"><description>d</description>'
            f"{variables}</data_table>").encode("utf-8")


def _age_var(vid: str, units: str, lo: str, hi: str) -> str:
    return (f'<variable id="{vid}" var_name="AGE" calculated_type="integer" units="{units}" reported_type="numeric"><description>Age</description>'
            f'<total><stats><stat n="9" min="{lo}" max="{hi}"/></stats></total></variable>')


class TestEndToEndOffline(unittest.TestCase):
    STUDIES = {
        # acc: (title, main_disease, sample_use, age units, lo, hi, extra description / drug variable)
        "phs100001.v1.p1": ("Pembrolizumab in advanced melanoma", "Melanoma", "WES", "years", "30", "80", ""),
        "phs100002.v1.p1": ("Melanoma observational cohort", "Melanoma", "WGS", "years", "20", "70", ""),
        "phs100003.v1.p1": ("Pembrolizumab in childhood leukemia", "Leukemia", "WES", "months", "24", "120", ""),
        "phs100004.v1.p1": ("Pediatric asthma airway expression", "Asthma", "RNA-Seq", "years", "3", "15", ""),
        "phs100005.v1.p1": ("Adult asthma airway expression", "Asthma", "RNA-Seq", "years", "20", "60", ""),
        "phs100006.v1.p1": ("Pediatric asthma genomes", "Asthma", "WGS", "years", "4", "12", ""),
        "phs100007.v1.p1": ("Immunotherapy response in carcinoma", "Carcinoma", "RNA-Seq", "years", "35", "85", "drug"),
        # units=None -> the study has NO numeric age data (the common case in the real archive)
        "phs100008.v1.p1": ("Pembrolizumab in melanoma", "Melanoma", "WES", None, "", "", ""),
        "phs100009.v1.p1": ("Children with asthma airway expression", "Asthma", "RNA-Seq", None, "", "", ""),
        "phs100010.v1.p1": ("Asthma airway expression", "Asthma", "RNA-Seq", None, "", "", ""),
        "phs100011.v1.p1": ("Human Epidemiology and Response to SARS-CoV-2", "COVID-19", "RNA-Seq", "years", "0", "80", ""),
        "phs100012.v1.p1": ("Asthma in young adults", "Asthma", "RNA-Seq", "years", "23", "33", ""),
    }
    DESCRIPTIONS = {"phs100011.v1.p1": "Participants include people with asthma and other conditions."}

    def setUp(self) -> None:
        self._orig_socket = socket.socket
        socket.socket = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("network access attempted"))  # type: ignore[misc,assignment]
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        path = self.root / "dbgap.tar.gz"
        with tarfile.open(path, "w:gz") as tf:
            for acc, (title, disease, sample_use, units, lo, hi, extra) in self.STUDIES.items():
                _add(tf, f"dbgap/studies/{acc}/{acc}.json", _obj(
                    "study", acc, acc, name=title, description=self.DESCRIPTIONS.get(acc, "A study."), main_disease=disease,
                    sample_use=sample_use, consent_abbrev="GRU", study_version="1", study_pset_number="1"))
                var = acc.replace("phs", "phv").split(".")[0] + "01.v1.p1"
                if units:
                    _add(tf, f"dbgap/studies/{acc}/pheno_datasets/pht000001.v1.p1.var_summary.xml", _summary(acc, _age_var(var, units, lo, hi)))
                    _add(tf, f"dbgap/studies/{acc}/variables/{var}.json", _obj(
                        "variable", var, acc, name="AGE", description="Age", variable_units=units, dataset_accession="pht000001.v1.p1"))
                if extra == "drug":
                    _add(tf, f"dbgap/studies/{acc}/variables/phv99900001.v1.p1.json", _obj(
                        "variable", "phv99900001.v1.p1", acc, name="TX_DRUG", description="Received pembrolizumab (Keytruda) infusion",
                        dataset_accession="pht000001.v1.p1"))
        self.db = self.root / "i.sqlite"
        build_dbgap_index(path, self.db)

    def tearDown(self) -> None:
        socket.socket = self._orig_socket  # type: ignore[misc]

    def _ask(self, text: str) -> list[str]:
        """Full matches only (min_partial_fraction=1.0): the studies that meet every requirement, in rank order."""
        res = evaluate_cohort_query(self.db, {"info_need_id": "q", "info_need": text}, min_partial_fraction=1.0)
        return [s["accession"] for s in res["studies"]]

    def test_adult_cancer_pembrolizumab(self) -> None:
        res = evaluate_cohort_query(self.db, {"info_need_id": "q", "info_need": "Find dbGaP studies involving adult participants with cancer who received pembrolizumab."}, min_partial_fraction=1.0)
        got = [s["accession"] for s in res["studies"]]
        # 100001 melanoma+pembrolizumab, numeric ages 30-80; 100007 carcinoma, drug only in a variable description;
        # 100008 same topic but NO numeric age data -> admitted on inference, ranked last. Excluded: 100003 (childhood leukemia,
        # 24-120 MONTHS = 2-10 years contradicts "adult"), 100002 (melanoma, no pembrolizumab).
        self.assertEqual(got, ["phs100001.v1.p1", "phs100007.v1.p1", "phs100008.v1.p1"])
        spans = {s["accession"]: " | ".join(p["span"] for p in s["provenance"]) for s in res["studies"]}
        self.assertNotIn("inferred", spans["phs100001.v1.p1"])
        self.assertIn("inferred from study text", spans["phs100008.v1.p1"])
        scores = {s["accession"]: s["score"] for s in res["studies"]}
        self.assertGreater(scores["phs100001.v1.p1"], scores["phs100007.v1.p1"])  # verified evidence outranks weaker evidence

    def test_strict_age_disables_the_text_inference(self) -> None:
        q = {"info_need_id": "q", "info_need": "Find dbGaP studies involving adult participants with cancer who received pembrolizumab."}
        self.assertEqual([s["accession"] for s in evaluate_cohort_query(self.db, q, strict_age=True, min_partial_fraction=1.0)["studies"]], ["phs100001.v1.p1", "phs100007.v1.p1"])

    def test_pediatric_asthma_rna_seq(self) -> None:
        got = self._ask("Find pediatric asthma studies with RNA-Seq data.")
        # 100004 numeric 3-15 y. 100009 has no age data but its title says children. Excluded: 100005 (numeric 20-60), 100006 (WGS only),
        # 100010 (no age data and nothing says pediatric: pediatric needs positive evidence), 100012 (numeric 23-33 contradicts),
        # 100011 (a COVID-19 study that only MENTIONS asthma: the subject of "asthma studies" must be in the title / main disease).
        self.assertEqual(got, ["phs100004.v1.p1", "phs100009.v1.p1"])

    def test_alias_and_age_range_and_empty_result(self) -> None:
        self.assertIn("phs100007.v1.p1", self._ask("Find adult cancer studies where patients received Keytruda."))
        self.assertEqual(self._ask("Find WGS studies of patients with asthma aged 4 to 12."), ["phs100006.v1.p1"])  # explicit range needs numbers
        self.assertEqual(self._ask("Find pediatric diabetes studies with RNA-Seq data."), [])
        self.assertEqual(self._ask("hello there"), [])

    def test_run_task100_without_any_model(self) -> None:
        q = self.root / "q.jsonl"
        meta = {"team_id": "t", "submission_id": "s"}
        write_records(q, [{"metadata": {**meta, "info_need_id": "n1", "info_need": "Find pediatric asthma studies with RNA-Seq data."}},
                          {"metadata": {**meta, "info_need_id": "n2", "info_need": "Find pediatric diabetes studies with RNA-Seq data."}}])
        out = self.root / "o.jsonl"
        run_task100(self.db, q, out)
        rows = {r["metadata"]["info_need_id"]: r["results"] for r in read_records(out)}
        # ranked output: the two full matches first, then partial matches; n2 has no full match, so [] (FAQ no-result case)
        self.assertEqual(rows["n1"][:2], ["phs100004.v1.p1", "phs100009.v1.p1"])
        self.assertGreater(len(rows["n1"]), 2)
        self.assertEqual(rows["n2"], [])
        run_task100(self.db, q, out, strict_age=True, min_partial_fraction=1.0)
        self.assertEqual({r["metadata"]["info_need_id"]: r["results"] for r in read_records(out)}["n1"], ["phs100004.v1.p1"])

    def test_no_result_cap(self) -> None:
        # the FAQ sets no maximum list length: every qualifying study is returned. A non-primary condition may be a passing
        # mention (100011), which is allowed here but ranks last.
        res = evaluate_cohort_query(self.db, {"info_need_id": "q", "info_need": "Find studies of patients with asthma and GRU consent."}, min_partial_fraction=1.0)
        self.assertEqual([s["accession"] for s in res["studies"]], [
            "phs100004.v1.p1", "phs100005.v1.p1", "phs100006.v1.p1", "phs100009.v1.p1", "phs100010.v1.p1", "phs100012.v1.p1", "phs100011.v1.p1"])
        capped = evaluate_cohort_query(self.db, {"info_need_id": "q", "info_need": "Find studies of patients with asthma."}, top_k=2)
        self.assertEqual(len(capped["studies"]), 2)


    def test_every_requirement_is_kept_or_reported(self) -> None:
        res = evaluate_cohort_query(self.db, {"info_need_id": "q", "info_need": "Find adult studies of melanoma with immunotherapy response data prior to treatment."})
        self.assertEqual(uncovered_tokens(parse_requirements(res["info_need"])), [])
        self.assertTrue(any("prior to treatment" in u["text"] for u in res["unverifiable"]))  # temporal clause reported, not dropped
        self.assertIn("topic", {p["type"] for p in res["predicates"]})
    def test_ranks_full_matches_first_then_partials_by_requirements_met(self) -> None:
        q = {"info_need_id": "q", "info_need": "Find pediatric asthma studies with RNA-Seq data."}  # 3 requirements
        studies = evaluate_cohort_query(self.db, q)["studies"]
        acc = [s["accession"] for s in studies]
        self.assertEqual(acc[:2], ["phs100004.v1.p1", "phs100009.v1.p1"])  # the full matches, unchanged
        matched = [s["matched"] for s in studies]
        self.assertEqual(matched, sorted(matched, reverse=True))  # never a weaker match above a stronger one
        self.assertTrue(all(s["total"] == 3 for s in studies))
        self.assertTrue(all(s["matched"] >= 2 for s in studies))  # default cutoff: at least half of the requirements
        by = {s["accession"]: s for s in studies}
        # 100006: pediatric asthma but WGS, not RNA-Seq -> partial, and the unmet requirement is named
        self.assertEqual((by["phs100006.v1.p1"]["matched"], by["phs100006.v1.p1"]["unmet"]), (2, ["RNA-Seq"]))
        self.assertEqual([s["unmet"] for s in studies[:2]], [[], []])
        self.assertNotIn("phs100001.v1.p1", by)  # melanoma, adult, WES: meets 0 of 3

    def test_partial_cutoff_and_filter_mode(self) -> None:
        q = {"info_need_id": "q", "info_need": "Find pediatric asthma studies with RNA-Seq data."}
        self.assertEqual([s["accession"] for s in evaluate_cohort_query(self.db, q, min_partial_fraction=1.0)["studies"]],
                         ["phs100004.v1.p1", "phs100009.v1.p1"])
        loose = evaluate_cohort_query(self.db, q, min_partial_fraction=0.0)["studies"]
        self.assertTrue(all(s["matched"] >= 1 for s in loose))  # a study meeting nothing is never returned
        self.assertGreater(len(loose), len(evaluate_cohort_query(self.db, q)["studies"]))

    def test_no_full_match_returns_empty_even_with_partials(self) -> None:
        # pediatric + RNA-Seq studies exist (2 of 3), but none is about diabetes: FAQ no-result answer is []
        self.assertEqual(evaluate_cohort_query(self.db, {"info_need_id": "q", "info_need": "Find pediatric diabetes studies with RNA-Seq data."})["studies"], [])

    def test_secondary_condition_excludes_studies_where_it_is_the_main_disease(self) -> None:
        # every other asthma study has main_disease=Asthma; only the COVID-19 study mentions asthma as a related condition
        got = self._ask("Find studies in which asthma is a related or secondary condition rather than the main disease.")
        self.assertEqual(got, ["phs100011.v1.p1"])

    def test_vendor_topic_matches_its_product_names(self) -> None:
        from dbgap.task100_requirements import topic_evidence

        class View:
            modalities: set[str] = set()
            search = "genotype platform axiom gw lat"
            variable_blobs: list = []

        self.assertIsNotNone(topic_evidence({"value": "affymetrix"}, View()))
        self.assertIsNone(topic_evidence({"value": "illumina"}, View()))

    def test_topic_is_required_and_unsatisfiable_topic_is_relaxed(self) -> None:
        # "airway" is evidenced by some asthma studies, so it filters; "zzqx" is evidenced by none, so it is relaxed and reported
        res = evaluate_cohort_query(self.db, {"info_need_id": "q", "info_need": "Find adult patients with asthma and zzqx titers."})
        self.assertEqual(res["relaxed"], ["zzqx titers"])
        self.assertTrue(res["studies"])
        res = evaluate_cohort_query(self.db, {"info_need_id": "q", "info_need": "Find patients with asthma and airway expression."})
        self.assertEqual(res["relaxed"], [])


class TestRequirementParsing(unittest.TestCase):
    OFFICIAL = [
        "Find dbGaP studies involving adult participants with lung adenocarcinoma as the primary disease, where participant-level data include a history of smoking or smoking exposure and whole genomic sequences.",
        "Which dbGaP studies are focused on participants with system lupus erythematosus (SLE) and also have information about serum antinuclear antibody (ANA) titers?",
    ]

    def test_no_official_query_leaves_uncovered_words(self) -> None:
        for q in self.OFFICIAL:
            self.assertEqual(uncovered_tokens(parse_requirements(q)), [], q)

    def test_extra_requirements_become_topics(self) -> None:
        topics = [p["value"] for p in parse_requirements(self.OFFICIAL[1]).predicates if p["type"] == "topic"]
        self.assertIn("serum antinuclear antibody titers", topics)

    def test_age_group_word_beside_numbers_is_not_a_topic(self) -> None:
        r = parse_requirements("Find RNA-seq studies of pediatric patients aged 3 to 7.")
        self.assertEqual([p["type"] for p in r.predicates], ["age", "modality"])
        self.assertEqual(uncovered_tokens(r), [])

    def test_apostrophe_and_childbearing(self) -> None:
        from common.dbgap_terms import norm_text
        self.assertEqual(norm_text("Alzheimer's disease"), norm_text("Alzheimer disease"))
        self.assertFalse(any(p["type"] == "age" for p in parse_cohort_query("Find studies of women of child-bearing potential with asthma.")))

if __name__ == "__main__":
    unittest.main()
