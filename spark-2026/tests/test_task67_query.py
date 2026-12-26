"""Task 67 query cleaning on made-up variables (none of them is an official sample row)."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

os.environ["SPARK_MODEL_BACKEND"] = "mock"

from dbgap.task67_query import clean_description, clean_variable_query


class TestVariableCodes(unittest.TestCase):
    def test_code_like_name_is_dropped_when_the_description_says_it(self) -> None:
        self.assertEqual(clean_variable_query("DIAS07", "Standing diastolic blood pressure"), "Standing diastolic blood pressure")
        self.assertEqual(clean_variable_query("HGT_CM2", "Height in centimeters"), "Height in centimeters")

    def test_description_echo_of_the_code_is_dropped(self) -> None:
        self.assertEqual(clean_variable_query("ALC12Q", "Alcohol drinks per week (ALC12Q)"), "Alcohol drinks per week")
        self.assertEqual(clean_variable_query("BMI_V3", "BMI_V3 body mass index"), "body mass index")

    def test_a_plain_word_name_is_not_deleted_from_the_description(self) -> None:
        # only code-like names (with a digit or underscore) are echoes; a real word in the description is content
        self.assertEqual(clean_variable_query("WEIGHT", "Body weight at enrollment"), "Body weight at enrollment")
        self.assertEqual(clean_variable_query("Eosinophils", "Hematology. Eosinophils count"), "Hematology. Eosinophils count")
        self.assertEqual(clean_variable_query("cotinine", "Cotinine level in saliva"), "Cotinine level in saliva")

    def test_name_is_used_when_the_description_is_empty_or_thin(self) -> None:
        self.assertEqual(clean_variable_query("SmokingStatus", ""), "Smoking Status")
        self.assertEqual(clean_variable_query("waist_circ_2", "cm"), "waist circ cm")  # digit tokens dropped

    def test_never_empty(self) -> None:
        self.assertEqual(clean_variable_query("X123", ""), "X123")


class TestVisitNumbers(unittest.TestCase):
    def test_visit_year_exam_numbers_are_dropped(self) -> None:
        for raw, want in [
            ("FASTING GLUCOSE AT VISIT 3", "FASTING GLUCOSE"),
            ("Resting heart rate, exam 5", "Resting heart rate"),
            ("Serum creatinine year 10", "Serum creatinine"),
            ("Waist circumference at the 2nd visit", "Waist circumference"),
            ("Total cholesterol at baseline visit", "Total cholesterol"),
            ("Grip strength follow-up 2", "Grip strength"),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(clean_description(raw), want)

    def test_measurement_numbers_are_kept(self) -> None:
        self.assertEqual(clean_description("Number of cigarettes per day"), "Number of cigarettes per day")  # no number after "day"
        self.assertEqual(clean_description("HbA1c percent"), "HbA1c percent")
        self.assertEqual(clean_description("CD4 count in 12 months"), "CD4 count in 12 months")  # duration, not a visit label


class TestPopulationQualifiers(unittest.TestCase):
    def test_population_parentheses_and_clauses_are_dropped(self) -> None:
        self.assertEqual(clean_description("KNEELING PULSE RATE AT YEAR 2 (PARTICIPANTS WITH A DNA SAMPLE)"), "KNEELING PULSE RATE")
        self.assertEqual(clean_description("Serum ferritin (Hispanic participants)"), "Serum ferritin")
        self.assertEqual(clean_description("Fasting insulin (ALL SUBJECTS)"), "Fasting insulin")
        self.assertEqual(clean_description("Lung function measured for participants with asthma"), "Lung function measured")

    def test_meaningful_words_stay(self) -> None:
        self.assertEqual(clean_description("Sitting heart rate"), "Sitting heart rate")
        self.assertEqual(clean_description("Supine systolic pressure, fasting"), "Supine systolic pressure, fasting")
        # sample type matters for LOINC (serum vs plasma): never treated as a population qualifier
        self.assertEqual(clean_description("Ferritin (Sample type: EDTA plasma)"), "Ferritin (Sample type: EDTA plasma)")

    def test_form_labels_keep_their_meaning(self) -> None:
        self.assertEqual(clean_description("Smoking status [Lifestyle Questionnaire Form]"), "Smoking status Lifestyle")
        self.assertEqual(clean_description("Mother had diabetes [Family History Interview]"), "Mother had diabetes Family History")
        self.assertEqual(clean_description("Insulin dose (2)"), "Insulin dose")
        self.assertEqual(clean_description("Ever had migraine[s]?"), "Ever had migraine[s]?")  # inline plural, not a label


class TestCommonWordsVsAbbreviations(unittest.TestCase):
    def test_ordinary_all_is_dropped(self) -> None:
        self.assertEqual(clean_description("Sum of lean mass for all measured limbs."), "Sum of lean mass for measured limbs")
        self.assertEqual(clean_description("ALL SITES COMBINED BONE AREA"), "SITES COMBINED BONE AREA")  # all-caps text: no signal
        self.assertEqual(clean_description("Any other medication this week"), "medication week")

    def test_capitalised_abbreviation_in_mixed_case_is_kept(self) -> None:
        self.assertEqual(clean_description("Relapse of ALL after induction"), "Relapse of ALL after induction")
        self.assertEqual(clean_description("Diagnosed with T-ALL"), "Diagnosed with T-ALL")

    def test_negations_are_not_common_words(self) -> None:
        self.assertEqual(clean_description("Not of Hispanic origin"), "Not of Hispanic origin")


class TestAllNeverMatchesTheLeukemiaAbbreviation(unittest.TestCase):
    """End to end on a synthetic LOINC index: the ordinary word 'all' must not retrieve the ALL (leukemia) concept."""

    def test_retrieval(self) -> None:
        from common.vocab_index import VocabIndex
        from scripts.build_vocab_index import build_vocab_index

        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "loinc"
            src.mkdir()
            (src / "Loinc.csv").write_text(
                "LOINC_NUM,COMPONENT,CLASS,STATUS,SHORTNAME,LONG_COMMON_NAME,RELATEDNAMES2,EXAMPLE_UCUM_UNITS\n"
                "90001-1,Leukemia fusion,MOLPATH,ACTIVE,Fusion Bld,Leukemia fusion transcript in Blood,ALL; Acute lymphoblastic leukemia,\n"
                "90002-9,Lean mass,BDYCOMP,ACTIVE,Lean mass,Lean mass of limbs by DXA,Lean body mass,g\n",
                encoding="utf-8",
            )
            db = build_vocab_index({"LOINC": src}, Path(d) / "index", say=lambda s: None)
            vocab = VocabIndex(db)
            try:
                raw = "Sum of lean mass for all measured limbs."
                self.assertIn("90001-1", [c.code for c in vocab.search(raw, "LOINC")])  # the old behaviour: "all" hits ALL
                cleaned = [c.code for c in vocab.search(clean_variable_query("LEAN_ALL", raw), "LOINC")]
                self.assertEqual(cleaned, ["90002-9"])
                self.assertIn("90001-1", [c.code for c in vocab.search(clean_variable_query("RELAPSE", "Relapse of ALL"), "LOINC")])
            finally:
                vocab.close()


if __name__ == "__main__":
    unittest.main()
