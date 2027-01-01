from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

try:
    import yaml  # optional: only the config-parity test needs it
except ImportError:  # pragma: no cover
    yaml = None

from common.io_adapters import (
    TASK_SCHEMA_SPECS,
    SchemaValidationError,
    build_output_serializer,
    read_records,
    with_ont_none,
    write_records,
)
from common.submission_schema import (
    ONT_NONE_MAPPING_TARGETS,
    build_task67_record,
    build_task100_record,
    build_task166_record,
    build_task199_record,
    format_target,
    validate_task67,
    validate_task100,
    validate_task166,
    validate_task199,
)

# Rows copied from the official sample submissions (Dec 2026 package).
OFFICIAL_T67_ROWS = [
    '{"metadata":{"team_id":"my_team_id","submission_id":"my_submission_3","mapping_id":"dbT1_003"},"source_variable":{"study_accession":"phs000521.v2.p1","variable_accession":"phv00323753.v1.p1","variable_name":"MaritalStatus","variable_description":"Marital status [EA Demographics Form]"},"mapping_targets":{"mapping_type":"exact","UMLS_targets":[],"RxNorm_targets":[],"SNOMED_CT_targets":["125680007 | Marital Status"],"LOINC_targets":["45404-1 | Marital Status"]}}',
    '{"metadata":{"team_id":"my_team_id","submission_id":"my_submission_3","mapping_id":"dbT1_008"},"source_variable":{"study_accession":"phs002203.v2.p1","variable_accession":"phv00501378","variable_name":"WBTOT_BMC","variable_description":"Total BMC for all included regions."},"mapping_targets":{"mapping_type":"","UMLS_targets":[],"RxNorm_targets":[],"SNOMED_CT_targets":[],"LOINC_targets":["38269-7 | Study report Skeletal system DXA"]}}',
    '{"metadata":{"team_id":"my_team_id","submission_id":"my_submission_3","mapping_id":"dbT1_012"},"source_variable":{"study_accession":"phs003684.v1.p1","variable_accession":"","variable_name":"canudsxet_1","variable_description":"cannabis use disorder symptoms count"},"mapping_targets":{"mapping_type":"related","UMLS_targets":[],"RxNorm_targets":[],"SNOMED_CT_targets":["1336200007 | Cannabis use disorder (disorder)"],"LOINC_targets":[]}}',
    '{"metadata":{"team_id":"my_team_id","submission_id":"my_submission_3","mapping_id":"dbT1_013"},"source_variable":{"study_accession":"phs000122.v1.p1","variable_accession":"phv00066332.v1.p1","variable_name":"ImmunologicDisorder","variable_description":"SLE criteria"},"mapping_targets":{"mapping_type":"related/compound","UMLS_targets":["C0236117 | L.E. cells present","C5539409 | Anti-dsDNA antibody positivity"],"RxNorm_targets":[],"SNOMED_CT_targets":[],"LOINC_targets":[]}}',
]
OFFICIAL_T100_ROW = '{"metadata":{"team_id":"TEAM_ID","submission_id":"SUBMISSION_ID","info_need_id":"dbT2_001","info_need":"Find dbGaP studies involving adult participants with lung adenocarcinoma."},"results":["phs001954.v2.p1"]}'
OFFICIAL_T166_ROW = '{"metadata":{"team_id":"team-id","submission_id":"team-id-submission1","info_need_id":"PMT1_2","info_need":"Which publication first introduced AlphaFold for protein structure prediction?"},"response":["PMID: 31116374"]}'
OFFICIAL_T166_REQUEST_ROW = '{"metadata":{"team_id":"team-id","submission_id":"team-id-submission1","info_need_id":"PMT1_5","request":"Which paper reported the results of a clinical trial that led the FDA to approve aducanumab?"},"response":["PMID: 35542991"]}'

# `sentences` of official sample row PMT2_1 (ASCII-only sentences kept verbatim).
OFFICIAL_T199_SENTENCES = '[{"sentence1":{"text":"Ibrutinib inhibits a number of protein tyrosine kinases.","supported_citations":["1"]}},{"sentence2":{"text":"Using targeted and whole-exome sequencing and clonal evolution analysis, mutations in the BTK, PLCG2, and ITPKB genes were associated with clonal expansion in different patients with relapsing disease, suggesting the acquisition of treatment resistance.","supported_citations":["2"]}}]'


def _t199_inputs():
    sentences = [
        {"text": "Metformin reduced HbA1c in type 2 diabetes.", "reference_ids": ["1"]},
        {"text": "The reduction held versus placebo.", "reference_ids": ["2"]},
    ]
    references = [
        {"reference_id": "1", "ref_excerpt": "Metformin reduced HbA1c by 1.2%.", "record_id": "PMID: 51000001"},
        {"reference_id": "2", "ref_excerpt": "The effect held versus placebo (p<0.001).", "record_id": "PMCID: PMC3001"},
    ]
    return sentences, references


class TestInputFileDiscovery(unittest.TestCase):
    def test_official_sample_naming_is_read_as_jsonl(self) -> None:
        from common.io_adapters import detect_format, find_input_file, read_records

        self.assertEqual(detect_format(Path("PM_PMC_Task1_Sample_Submission.jsonl.txt")), "jsonl")
        self.assertEqual(detect_format(Path("x.JSONL.TXT")), "jsonl")
        with self.assertRaises(ValueError):
            detect_format(Path("notes.txt"))  # a plain .txt is still not a records file
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rec = {"metadata": {"team_id": "t", "submission_id": "s", "info_need_id": "q1", "info_need": "a question"}}
            (d / "queries.jsonl.txt").write_text(json.dumps(rec) + "\n", encoding="utf-8")
            found = find_input_file(d, "queries")
            self.assertEqual(found.name, "queries.jsonl.txt")
            self.assertEqual(list(read_records(found, task_id=100))[0]["info_need_id"], "q1")

    def test_preferred_name_wins_then_single_file_fallback_then_named_error(self) -> None:
        from common.io_adapters import find_input_file

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.assertEqual(find_input_file(d, "queries"), d / "queries.jsonl")  # nothing there: caller reports this name
            (d / "eval_needs_2027.jsonl").write_text("{}\n", encoding="utf-8")
            self.assertEqual(find_input_file(d, "queries").name, "eval_needs_2027.jsonl")  # the only candidate
            (d / "other.jsonl").write_text("{}\n", encoding="utf-8")
            self.assertEqual(find_input_file(d, "queries"), d / "queries.jsonl")  # ambiguous: never guess
            (d / "queries.jsonl").write_text("{}\n", encoding="utf-8")
            self.assertEqual(find_input_file(d, "queries").name, "queries.jsonl")  # preferred name wins


class TestSchemaAdapters(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    # ---- Task 67 ----------------------------------------------------------------------------
    def test_task67_accepts_official_sample_rows_and_roundtrips(self) -> None:
        rows = [json.loads(r) for r in OFFICIAL_T67_ROWS]
        out = self.root / "t67.jsonl"
        self.assertEqual(write_records(out, rows, task_id=67), len(rows))
        self.assertEqual(list(read_records(out)), rows)

    def test_task67_multi_vocab_exact_targets_and_format(self) -> None:
        rec = build_task67_record(
            "t", "s", "dbT1_001",
            {"study_accession": "phs000001.v1.p1", "variable_accession": "", "variable_name": "AGE", "variable_description": "Age"},
            mapping_type="exact",
            targets_by_vocab={
                "UMLS": [format_target("UMLS:C0001779", "Age")],
                "SNOMED_CT": [format_target("SNOMED:424144002", "Current chronological age")],
            },
        )
        validate_task67(rec)
        mt = rec["mapping_targets"]
        self.assertEqual(mt["UMLS_targets"], ["C0001779 | Age"])
        self.assertEqual(mt["SNOMED_CT_targets"], ["424144002 | Current chronological age"])
        self.assertEqual(mt["RxNorm_targets"], [])
        self.assertEqual(list(rec), ["metadata", "source_variable", "mapping_targets"])

    def test_task67_unmapped_defaults_to_empty_type_and_arrays(self) -> None:
        rec = build_task67_record("t", "s", "m1", {"study_accession": "phs1.v1.p1", "variable_name": "X"})
        self.assertEqual(
            rec["mapping_targets"],
            {"mapping_type": "", "UMLS_targets": [], "RxNorm_targets": [], "SNOMED_CT_targets": [], "LOINC_targets": []},
        )
        validate_task67(rec)

    def test_task67_ont_none_only_when_flag_set(self) -> None:
        sv = {"study_accession": "phs000001.v1.p1", "variable_name": "X"}
        flagged = build_task67_record("t", "s", "m1", sv, emit_ont_none=True)
        self.assertEqual(flagged["mapping_targets"], ONT_NONE_MAPPING_TARGETS)
        off = build_output_serializer(TASK_SCHEMA_SPECS[67])
        on = build_output_serializer(with_ont_none(TASK_SCHEMA_SPECS[67], True))
        with self.assertRaises(SchemaValidationError):
            off(flagged)
        self.assertEqual(on(flagged)["mapping_targets"], ONT_NONE_MAPPING_TARGETS)
        # Flag off never produces ONT_NONE, even for unmapped variables
        self.assertNotIn("ONT_NONE", build_task67_record("t", "s", "m1", sv)["mapping_targets"])

    def test_task67_rejects_bad_rows(self) -> None:
        good = json.loads(OFFICIAL_T67_ROWS[0])
        bad_type = json.loads(OFFICIAL_T67_ROWS[0])
        bad_type["mapping_targets"]["mapping_type"] = "partial"
        bad_target = json.loads(OFFICIAL_T67_ROWS[0])
        bad_target["mapping_targets"]["LOINC_targets"] = ["45404-1"]
        flat_meta = {"team_id": "t", **{k: good[k] for k in good if k != "metadata"}}
        extra = {**good, "confidence": 0.9}
        for bad in (bad_type, bad_target, flat_meta, extra):
            with self.assertRaises(SchemaValidationError):
                validate_task67(bad)

    def test_task67_input_reader_flattens_official_nesting(self) -> None:
        path = self.root / "in67.jsonl"
        path.write_text(OFFICIAL_T67_ROWS[2].replace('"mapping_targets"', '"ignored"') + "\n", encoding="utf-8")
        row = next(iter(read_records(path, task_id=67)))
        self.assertEqual((row["phs"], row["phv"], row["name"]), ("phs003684.v1.p1", "", "canudsxet_1"))
        self.assertEqual(row["mapping_id"], "dbT1_012")

    # ---- Task 100 ---------------------------------------------------------------------------
    def test_task100_official_row_and_calibrated_empty_list(self) -> None:
        out = self.root / "t100.jsonl"
        empty = build_task100_record("t", "s", "q_empty", "no match", [])
        write_records(out, [json.loads(OFFICIAL_T100_ROW), empty], task_id=100)
        rows = list(read_records(out))
        self.assertEqual(rows[1]["results"], [])
        self.assertEqual(list(rows[1]), ["metadata", "results"])

    def test_task100_rejects_unversioned_and_extra_keys(self) -> None:
        for results in (["phs001954"], ["phs1954.v1.p1"], ["phs001954.v2.p1", "phs001954.v2.p1"]):
            with self.assertRaises(SchemaValidationError):
                validate_task100(build_task100_record("t", "s", "q", "n", []) | {"results": results})
        with self.assertRaises(SchemaValidationError):
            write_records(self.root / "x.jsonl", [{**json.loads(OFFICIAL_T100_ROW), "debug": 1}], task_id=100)

    # ---- Task 166 ---------------------------------------------------------------------------
    def test_task166_official_row_and_request_fallback(self) -> None:
        validate_task166(json.loads(OFFICIAL_T166_ROW))
        in_path = self.root / "in166.jsonl"
        in_path.write_text(OFFICIAL_T166_REQUEST_ROW + "\n", encoding="utf-8")
        row = next(iter(read_records(in_path, task_id=166)))
        self.assertTrue(row["info_need"].startswith("Which paper reported"))
        self.assertEqual(row["info_need_id"], "PMT1_5")

    def test_task166_builder_prefers_pmid_caps_at_five_and_allows_empty(self) -> None:
        cands = [{"pmid": str(i), "pmcid": f"PMC{i}"} for i in range(1, 9)]
        cands[0] = {"pmid": "", "pmcid": "PMC77"}
        rec = build_task166_record("t", "s", "q", "n", cands)
        self.assertEqual(rec["response"], ["PMCID: PMC77", "PMID: 2", "PMID: 3", "PMID: 4", "PMID: 5"])
        validate_task166(rec)
        validate_task166(build_task166_record("t", "s", "q", "n", []))
        with self.assertRaises(SchemaValidationError):
            validate_task166({**rec, "response": ["PMC1"]})

    # ---- Task 199 ---------------------------------------------------------------------------
    def test_task199_full_record_shape(self) -> None:
        sentences, references = _t199_inputs()
        rec = build_task199_record("t", "s", "q1", "What does metformin do?", sentences, references)
        validate_task199(rec)
        self.assertEqual(list(rec), ["metadata", "response_str", "sentences", "references"])
        body, section = rec["response_str"].split("\nReferences\n")
        self.assertEqual(body, "Metformin reduced HbA1c in type 2 diabetes [1]. The reduction held versus placebo [2].")
        self.assertIn("[1] PMID: 51000001. Abstract excerpt: \u201cMetformin reduced HbA1c by 1.2%.\u201d", section)
        self.assertIn("[2] PMCID: PMC3001. Full-text excerpt:", section)
        self.assertEqual(rec["sentences"][0], {"sentence1": {"text": sentences[0]["text"], "supported_citations": ["1"]}})
        self.assertEqual([r["reference_id"] for r in rec["references"]], ["1", "2"])

    def test_task199_sentences_entries_are_single_key_sentenceN_dicts(self) -> None:
        """Entry shape must match the official sample JSONL (PM_PMC_Task2_Sample_Submission, row PMT2_1)."""

        def assert_entries(entries: list) -> None:
            for i, entry in enumerate(entries, start=1):
                self.assertEqual(list(entry), [f"sentence{i}"], entry)  # exactly one key: sentenceN, N from 1
                self.assertEqual(set(entry[f"sentence{i}"]), {"text", "supported_citations"})
                self.assertIsInstance(entry[f"sentence{i}"]["text"], str)
                self.assertIsInstance(entry[f"sentence{i}"]["supported_citations"], list)

        official = json.loads(OFFICIAL_T199_SENTENCES)  # copied from the official sample
        assert_entries(official)
        sentences, references = _t199_inputs()
        assert_entries(build_task199_record("t", "s", "q1", "n", sentences, references)["sentences"])

        sample_file = Path.home() / "Downloads" / "nih_spark_data" / "PM_PMC_Task2_Sample_Submission.jsonl.txt"
        if sample_file.exists():  # also check every row of the real sample when it is available locally
            for line in sample_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    assert_entries(json.loads(line)["sentences"])

    def test_task199_unanswerable_row(self) -> None:
        rec = build_task199_record("t", "s", "q1", "n", [], [])
        self.assertEqual(rec["response_str"], "Unanswerable")
        self.assertEqual(list(rec), ["metadata", "response_str"])
        out = self.root / "t199.jsonl"
        write_records(out, [rec], task_id=199)
        self.assertEqual(next(iter(read_records(out)))["response_str"], "Unanswerable")

    def test_task199_rejects_contract_violations(self) -> None:
        sentences, references = _t199_inputs()
        good = build_task199_record("t", "s", "q1", "n", sentences, references)

        def mutated(**changes):
            return {**good, **changes}

        bad_rows = [
            mutated(response_str=good["response_str"].replace("\nReferences\n", "\n")),  # no References section
            mutated(response_str=good["response_str"].replace("HbA1c", "**HbA1c**")),  # bold
            mutated(response_str=good["response_str"].replace("placebo [2]", "placebo [9]")),  # unknown citation
            mutated(response_str=good["response_str"].replace("type 2", "[type 2]")),  # stray brackets
            mutated(references=[{**references[0], "record_id": "PMC3001"}, references[1]]),  # bad record_id
            mutated(references=[references[0], {**references[1], "reference_id": "1"}]),  # duplicate id
            mutated(sentences=[{"sentence1": {"text": "x [1].", "supported_citations": ["1"]}}]),  # marker in text
            mutated(sentences=[{"sentence2": {"text": "x", "supported_citations": []}}]),  # numbering
            {**good, "query_id": "q1"},  # extra key
            {"metadata": good["metadata"], "response_str": "Unanswerable", "sentences": [], "references": []},
        ]
        for bad in bad_rows:
            with self.assertRaises(SchemaValidationError, msg=str(bad)[:120]):
                validate_task199(bad)

    # ---- Inputs / configs ---------------------------------------------------------------------
    def test_input_missing_required_field_errors(self) -> None:
        bad_in = self.root / "bad_queries.jsonl"
        bad_in.write_text('{"metadata": {"info_need_id": "q99"}}\n', encoding="utf-8")
        for task in (100, 166, 199):
            with self.assertRaises(SchemaValidationError):
                list(read_records(bad_in, task_id=task))

    @unittest.skipIf(yaml is None, 'pyyaml not installed')
    def test_configs_match_task_schema_specs(self) -> None:
        for task_id, spec in TASK_SCHEMA_SPECS.items():
            cfg = yaml.safe_load((Path(__file__).parent.parent / "configs" / f"task{task_id}.yaml").read_text(encoding="utf-8"))
            mapping = cfg["io"]["schema_mapping"]
            self.assertEqual(mapping["input_flatten"], list(spec.input_flatten), task_id)
            self.assertEqual(mapping["input_map"], spec.input_map, task_id)
            self.assertEqual(mapping["output_keys"], list(spec.exact_output_keys or ()), task_id)
        self.assertFalse(yaml.safe_load((Path(__file__).parent.parent / "configs" / "task67.yaml").read_text())["io"]["emit_ont_none"])


if __name__ == "__main__":
    unittest.main()
