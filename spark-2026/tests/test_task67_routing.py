"""route_semantic_type matches whole words of the variable itself, never substrings or the study title."""
from __future__ import annotations

import os
import unittest

os.environ["SPARK_MODEL_BACKEND"] = "mock"

from dbgap.task67_normalize import route_semantic_type, synthesize_variable_context


def _route(name: str, description: str = "", units: str = "", study: str = "", value_codes: dict | None = None) -> str:
    var = {"name": name, "description": description, "units": units, "value_codes": value_codes or {}}
    return route_semantic_type(var, synthesize_variable_context(var, study_meta={"title": study} if study else None))


class TestSubstringsAreNotWords(unittest.TestCase):
    def test_words_containing_age_are_not_demographic(self) -> None:
        for name, desc in [
            ("STAGE", "Tumor stage at diagnosis"),
            ("LANG", "Primary language spoken at home"),
            ("DOSAGE", "Dosage of study drug"),
            ("PASSAGE", "Cell passage number"),
            ("DRAINAGE", "Chest tube drainage volume"),
            ("MESSAGE", "Message reminder received"),
            ("IMAGE_Q", "Image quality grade"),
        ]:
            with self.subTest(name=name):
                self.assertNotEqual(_route(name, desc), "demographic")

    def test_other_substring_traps(self) -> None:
        self.assertNotEqual(_route("TRACE", "Trace element level"), "demographic")  # "race"
        self.assertNotEqual(_route("ESSEX", "Lives in Essex county"), "demographic")  # "sex"
        self.assertNotEqual(_route("COLLAB", "Collaborating site"), "lab_test")  # "lab"
        self.assertNotEqual(_route("PRAXIS", "Praxis score"), "medication")  # "rx"

    def test_dosage_is_a_medication(self) -> None:
        self.assertEqual(_route("DOSAGE", "Dosage of study drug"), "medication")


class TestRealWords(unittest.TestCase):
    def test_demographics(self) -> None:
        self.assertEqual(_route("AGE", "Age at enrollment", "years"), "demographic")
        self.assertEqual(_route("AGE_YRS", ""), "demographic")  # snake_case
        self.assertEqual(_route("ageAtVisit", ""), "demographic")  # camelCase
        self.assertEqual(_route("SEX", "Biological sex"), "demographic")
        self.assertEqual(_route("RACE", "Self-reported race"), "demographic")
        self.assertEqual(_route("DOB", "Date of birth"), "demographic")

    def test_age_related_condition_is_not_demographic(self) -> None:
        self.assertEqual(_route("AMD", "Age-related macular degeneration status"), "condition")
        self.assertEqual(_route("AGE_DX", "Age at diagnosis of age-related macular degeneration"), "demographic")  # a real age

    def test_study_title_does_not_route_the_variable(self) -> None:
        self.assertEqual(_route("CATARACT", "Cataract present", study="NEI Age-Related Eye Disease Study (AREDS)"), "condition")

    def test_labs_and_medications(self) -> None:
        self.assertEqual(_route("FBG", "Fasting blood glucose", "mg/dL"), "lab_test")
        self.assertEqual(_route("SBP", "Systolic blood pressure", "mmHg"), "lab_test")
        self.assertEqual(_route("STATIN", "Currently taking a statin"), "medication")

    def test_value_labels_are_words_too(self) -> None:
        self.assertEqual(_route("Q12", "Question 12", value_codes={"1": "Male", "2": "Female", "3": "Other sex"}), "demographic")


if __name__ == "__main__":
    unittest.main()
