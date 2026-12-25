from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from common.io_adapters import SchemaValidationError, read_records, write_records


class TestSchemaAdapters(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_task199_enforces_exact_three_keys(self) -> None:
        out_path = self.root / "task199.jsonl"
        write_records(
            out_path,
            [
                {
                    "query_id": "q1",  # Extra internal key must be stripped by exact_output_keys
                    "response_str": "Metformin reduced HbA1c [PMC3001].",
                    "sentences": ["Metformin reduced HbA1c [PMC3001]."],
                    "references": ["PMC3001"],
                }
            ],
            task_id=199,
        )
        rows = list(read_records(out_path))
        self.assertEqual(len(rows), 1)
        self.assertEqual(set(rows[0].keys()), {"response_str", "sentences", "references"})

    def test_task199_rejects_missing_required_key(self) -> None:
        out_path = self.root / "bad_199.jsonl"
        with self.assertRaises(SchemaValidationError):
            write_records(
                out_path,
                [{"response_str": "Only response_str present", "sentences": []}],
                task_id=199,
            )

    def test_task100_allows_calibrated_empty_list(self) -> None:
        out_path = self.root / "task100.jsonl"
        write_records(
            out_path,
            [{"query_id": "q_empty", "studies": [], "debug_extra": 123}],
            task_id=100,
        )
        rows = list(read_records(out_path))
        self.assertEqual(rows, [{"query_id": "q_empty", "studies": []}])

    def test_input_alias_mapping_and_missing_field_error(self) -> None:
        in_path = self.root / "queries.csv"
        in_path.write_text("id,text\nq42,Find WGS studies\n", encoding="utf-8")
        rows = list(read_records(in_path, task_id=100))
        self.assertEqual(rows[0]["query_id"], "q42")
        self.assertEqual(rows[0]["query"], "Find WGS studies")

        bad_in = self.root / "bad_queries.jsonl"
        bad_in.write_text('{"id": "q99"}\n', encoding="utf-8")
        with self.assertRaises(SchemaValidationError):
            list(read_records(bad_in, task_id=100))


if __name__ == "__main__":
    unittest.main()
