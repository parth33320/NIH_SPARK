from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Literal

FormatType = Literal["jsonl", "json", "csv", "tsv"]


class SchemaValidationError(ValueError):
    """Raised when an input or output record violates required task schema rules."""


@dataclass(frozen=True)
class TaskSchemaSpec:
    """
    Declarative field-mapping and validation contract per task.
    TODO(DEC30): Update `input_map`, `output_map`, and `required_output_keys`
    once NLM publishes the official Dec 30, 2026 task schemas.
    """

    task_id: int
    # Maps external_column_name -> internal_canonical_key
    input_map: dict[str, str] = field(default_factory=dict)
    required_input_keys: tuple[str, ...] = ()
    # Maps internal_canonical_key -> external_output_key
    output_map: dict[str, str] = field(default_factory=dict)
    required_output_keys: tuple[str, ...] = ()
    # Strict exact-key whitelist (when set, extra keys are stripped or rejected)
    exact_output_keys: tuple[str, ...] | None = None
    # Key holding list predictions that may legitimately be [] (Task 100 abstention)
    allow_empty_list_keys: tuple[str, ...] = ()


# Default schema specs aligned with current internal pipelines; swap in one place on Dec 30.
TASK_SCHEMA_SPECS: dict[int, TaskSchemaSpec] = {
    67: TaskSchemaSpec(
        task_id=67,
        input_map={
            # TODO(DEC30): Map official Task 67 variable ID / description columns here
            "variable_id": "phv",
            "table_id": "pht",
            "study_id": "phs",
        },
        required_input_keys=("phv",),
        output_map={
            # TODO(DEC30): Map internal keys to official Task 67 output field names
            "phv": "phv",
            "semantic_domain": "semantic_domain",
            "target_vocabulary": "target_vocabulary",
            "mapped_code": "mapped_code",
            "mapped_label": "mapped_label",
            "confidence": "confidence",
            "synthesized_context": "synthesized_context",
        },
        required_output_keys=("phv", "mapped_code"),
    ),
    100: TaskSchemaSpec(
        task_id=100,
        input_map={
            # TODO(DEC30): Map official Task 100 query ID / prompt columns here
            "id": "query_id",
            "text": "query",
        },
        required_input_keys=("query_id", "query"),
        output_map={
            # TODO(DEC30): Map internal keys to official Task 100 output field names
            "query_id": "query_id",
            "studies": "studies",
        },
        required_output_keys=("query_id", "studies"),
        # Calibrated abstention: empty list [] is valid when zero studies satisfy constraints
        allow_empty_list_keys=("studies",),
    ),
    166: TaskSchemaSpec(
        task_id=166,
        input_map={
            # TODO(DEC30): Map official Task 166 query ID / prompt columns here
            "id": "query_id",
            "text": "query",
        },
        required_input_keys=("query_id", "query"),
        output_map={
            # TODO(DEC30): Map internal keys to official Task 166 output field names
            "query_id": "query_id",
            "ranked_pmcids": "ranked_pmcids",
            "ranked_pmids": "ranked_pmids",
        },
        required_output_keys=("query_id", "ranked_pmcids"),
    ),
    199: TaskSchemaSpec(
        task_id=199,
        input_map={
            # TODO(DEC30): Map official Task 199 query ID / prompt columns here
            "id": "query_id",
            "text": "query",
        },
        required_input_keys=("query_id", "query"),
        output_map={
            # TODO(DEC30): Confirm whether query_id is included alongside the 3 mandatory keys
            "response_str": "response_str",
            "sentences": "sentences",
            "references": "references",
        },
        required_output_keys=("response_str", "sentences", "references"),
        # Enforces exact JSONL keys for Task 199 output rows
        exact_output_keys=("response_str", "sentences", "references"),
    ),
}


def build_input_normalizer(spec: TaskSchemaSpec) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Translates external input fields to canonical internal keys and validates presence."""

    def _normalize(raw: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = dict(raw)
        for ext_key, int_key in spec.input_map.items():
            if ext_key in raw and int_key not in out:
                out[int_key] = raw[ext_key]
        for req in spec.required_input_keys:
            if req not in out or out[req] is None or str(out[req]).strip() == "":
                raise SchemaValidationError(
                    f"Task {spec.task_id} input record missing required field '{req}': {raw}"
                )
        return out

    return _normalize


def build_output_serializer(spec: TaskSchemaSpec) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Maps internal keys to external output schema and enforces strict key/type contracts."""

    def _serialize(rec: dict[str, Any]) -> dict[str, Any]:
        if spec.output_map:
            mapped: dict[str, Any] = {}
            for int_key, ext_key in spec.output_map.items():
                if int_key in rec:
                    mapped[ext_key] = rec[int_key]
        else:
            mapped = dict(rec)

        for req in spec.required_output_keys:
            if req not in mapped:
                raise SchemaValidationError(
                    f"Task {spec.task_id} output record missing required key '{req}': {mapped}"
                )

        for list_key in spec.allow_empty_list_keys:
            if list_key in mapped and not isinstance(mapped[list_key], list):
                raise SchemaValidationError(
                    f"Task {spec.task_id} field '{list_key}' must be a list (got {type(mapped[list_key]).__name__})"
                )

        if spec.exact_output_keys is not None:
            expected = set(spec.exact_output_keys)
            filtered = {k: mapped[k] for k in spec.exact_output_keys if k in mapped}
            if set(filtered.keys()) != expected:
                missing = sorted(expected - set(filtered.keys()))
                raise SchemaValidationError(
                    f"Task {spec.task_id} exact schema mismatch; missing keys: {missing}"
                )
            if not isinstance(filtered.get("response_str"), str):
                raise SchemaValidationError("Task 199 'response_str' must be a string")
            if not isinstance(filtered.get("sentences"), list):
                raise SchemaValidationError("Task 199 'sentences' must be a list")
            if not isinstance(filtered.get("references"), list):
                raise SchemaValidationError("Task 199 'references' must be a list")
            return filtered

        return mapped

    return _serialize


def detect_format(path: Path) -> FormatType:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return "jsonl"
    if suffix == ".json":
        return "json"
    if suffix == ".csv":
        return "csv"
    if suffix in {".tsv", ".tab"}:
        return "tsv"
    raise ValueError(f"Unsupported file extension for path: {path}")


def read_records(
    path: str | Path,
    fmt: FormatType | None = None,
    normalizer: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    task_id: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Streaming reader isolating input schema translation and validation."""
    file_path = Path(path)
    resolved_fmt = fmt or detect_format(file_path)
    active_normalizer = normalizer or (
        build_input_normalizer(TASK_SCHEMA_SPECS[task_id]) if task_id in TASK_SCHEMA_SPECS else None
    )

    if resolved_fmt == "jsonl":
        with file_path.open("r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    rec = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {line_num} of {file_path}") from exc
                yield active_normalizer(rec) if active_normalizer else rec

    elif resolved_fmt == "json":
        with file_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        items = payload if isinstance(payload, list) else payload.get("records", [payload])
        for rec in items:
            yield active_normalizer(rec) if active_normalizer else rec

    elif resolved_fmt in {"csv", "tsv"}:
        delimiter = "," if resolved_fmt == "csv" else "\t"
        with file_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            for row in reader:
                rec = dict(row)
                yield active_normalizer(rec) if active_normalizer else rec


def write_records(
    path: str | Path,
    records: Iterable[dict[str, Any]],
    fmt: FormatType | None = None,
    serializer: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    fieldnames: list[str] | None = None,
    task_id: int | None = None,
) -> int:
    """Streaming writer isolating output schema formatting and validation."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_fmt = fmt or detect_format(file_path)
    active_serializer = serializer or (
        build_output_serializer(TASK_SCHEMA_SPECS[task_id]) if task_id in TASK_SCHEMA_SPECS else None
    )

    count = 0
    if resolved_fmt == "jsonl":
        with file_path.open("w", encoding="utf-8") as f:
            for rec in records:
                out = active_serializer(rec) if active_serializer else rec
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
                count += 1
        return count

    if resolved_fmt == "json":
        materialized = [active_serializer(r) if active_serializer else r for r in records]
        with file_path.open("w", encoding="utf-8") as f:
            json.dump(materialized, f, ensure_ascii=False, indent=2)
        return len(materialized)

    if resolved_fmt in {"csv", "tsv"}:
        delimiter = "," if resolved_fmt == "csv" else "\t"
        iterator = iter(records)
        first = next(iterator, None)
        if first is None:
            file_path.write_text("", encoding="utf-8")
            return 0
        first_out = active_serializer(first) if active_serializer else first
        cols = fieldnames or list(first_out.keys())
        with file_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols, delimiter=delimiter, extrasaction="ignore")
            writer.writeheader()
            writer.writerow(_flatten_row(first_out))
            count = 1
            for rec in iterator:
                out = active_serializer(rec) if active_serializer else rec
                writer.writerow(_flatten_row(out))
                count += 1
        return count

    raise ValueError(f"Unsupported format: {resolved_fmt}")


def _flatten_row(row: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for k, v in row.items():
        if isinstance(v, (list, dict)):
            flat[k] = json.dumps(v, ensure_ascii=False)
        else:
            flat[k] = v
    return flat
