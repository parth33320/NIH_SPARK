from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Literal

from common.submission_schema import (
    TASK67_KEYS,
    TASK100_KEYS,
    TASK166_KEYS,
    TASK199_KEYS,
    SchemaValidationError,
    validate_task67,
    validate_task100,
    validate_task166,
    validate_task199,
)

FormatType = Literal["jsonl", "json", "csv", "tsv"]

__all__ = [
    "SchemaValidationError",
    "TaskSchemaSpec",
    "TASK_SCHEMA_SPECS",
    "with_ont_none",
    "build_input_normalizer",
    "build_output_serializer",
    "detect_format",
    "read_records",
    "write_records",
]


@dataclass(frozen=True)
class TaskSchemaSpec:
    """
    Declarative field-mapping and validation contract per task, matching the official
    NIH SPARK sample-submission JSONL schemas (see `common.submission_schema`).
    """

    task_id: int
    # Maps external_column_name -> internal_canonical_key (applied when the internal key is absent/blank)
    input_map: dict[str, str] = field(default_factory=dict)
    required_input_keys: tuple[str, ...] = ()
    # Nested input objects whose keys are hoisted to the top level before `input_map` is applied
    input_flatten: tuple[str, ...] = ()
    # Optional internal_key -> external_key renames for output rows (empty = pass-through)
    output_map: dict[str, str] = field(default_factory=dict)
    required_output_keys: tuple[str, ...] = ()
    # Allowed top-level output keys, emitted in this order; any other key is rejected
    exact_output_keys: tuple[str, ...] | None = None
    # Keys holding list predictions that may legitimately be [] (abstention / no qualifying study)
    allow_empty_list_keys: tuple[str, ...] = ()
    # Task-specific deep validator for the official row
    output_validator: Callable[["TaskSchemaSpec", dict[str, Any]], None] | None = None
    # Task 67 only: allow the ONT_NONE mapping_targets structure (off until NLM's validator confirms it)
    emit_ont_none: bool = False


# PM/PMC readers accept `request` as a fallback for `info_need` (seen in the official T1 sample).
_NEED_INPUT_MAP = {"request": "info_need"}

TASK_SCHEMA_SPECS: dict[int, TaskSchemaSpec] = {
    67: TaskSchemaSpec(
        task_id=67,
        input_flatten=("metadata", "source_variable"),
        input_map={
            "study_accession": "phs",
            "variable_accession": "phv",  # may be "" and may be unversioned
            "variable_name": "name",
            "variable_description": "description",
        },
        required_input_keys=("phs", "name"),
        required_output_keys=TASK67_KEYS,
        exact_output_keys=TASK67_KEYS,
        output_validator=lambda spec, rec: validate_task67(rec, emit_ont_none=spec.emit_ont_none),
    ),
    100: TaskSchemaSpec(
        task_id=100,
        input_flatten=("metadata",),
        input_map=dict(_NEED_INPUT_MAP),
        required_input_keys=("info_need_id", "info_need"),
        required_output_keys=TASK100_KEYS,
        exact_output_keys=TASK100_KEYS,
        allow_empty_list_keys=("results",),  # [] when no study qualifies
        output_validator=lambda spec, rec: validate_task100(rec),
    ),
    166: TaskSchemaSpec(
        task_id=166,
        input_flatten=("metadata",),
        input_map=dict(_NEED_INPUT_MAP),
        required_input_keys=("info_need_id", "info_need"),
        required_output_keys=TASK166_KEYS,
        exact_output_keys=TASK166_KEYS,
        allow_empty_list_keys=("response",),  # [] for unanswerable
        output_validator=lambda spec, rec: validate_task166(rec),
    ),
    199: TaskSchemaSpec(
        task_id=199,
        input_flatten=("metadata",),
        input_map=dict(_NEED_INPUT_MAP),
        required_input_keys=("info_need_id", "info_need"),
        # "Unanswerable" rows carry only metadata + response_str (SOP 2.2); validator enforces which shape.
        required_output_keys=("metadata", "response_str"),
        exact_output_keys=TASK199_KEYS,
        allow_empty_list_keys=("sentences", "references"),
        output_validator=lambda spec, rec: validate_task199(rec),
    ),
}

def with_ont_none(spec: TaskSchemaSpec, enabled: bool) -> TaskSchemaSpec:
    """Copy of `spec` with the ONT_NONE flag set (Task 67)."""
    return replace(spec, emit_ont_none=enabled)


def build_input_normalizer(spec: TaskSchemaSpec) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Hoists nested input objects, maps external names to canonical keys, validates presence."""

    def _blank(v: Any) -> bool:
        return v is None or str(v).strip() == ""

    def _normalize(raw: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = dict(raw)
        for nested_key in spec.input_flatten:
            nested = raw.get(nested_key)
            if isinstance(nested, dict):
                for k, v in nested.items():
                    out.setdefault(k, v)
        for ext_key, int_key in spec.input_map.items():
            if ext_key in out and (int_key not in out or (_blank(out[int_key]) and not _blank(out[ext_key]))):
                out[int_key] = out[ext_key]
        for req in spec.required_input_keys:
            if _blank(out.get(req)):
                raise SchemaValidationError(
                    f"Task {spec.task_id} input record missing required field '{req}': {raw}"
                )
        return out

    return _normalize


def build_output_serializer(spec: TaskSchemaSpec) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Enforces the exact official output schema (keys, order, types) for one task."""

    def _serialize(rec: dict[str, Any]) -> dict[str, Any]:
        mapped = {spec.output_map.get(k, k): v for k, v in rec.items()} if spec.output_map else dict(rec)
        for req in spec.required_output_keys:
            if req not in mapped:
                raise SchemaValidationError(
                    f"Task {spec.task_id} output record missing required key '{req}': {sorted(mapped)}"
                )
        for list_key in spec.allow_empty_list_keys:
            if list_key in mapped and not isinstance(mapped[list_key], list):
                raise SchemaValidationError(
                    f"Task {spec.task_id} field '{list_key}' must be a list (got {type(mapped[list_key]).__name__})"
                )
        if spec.exact_output_keys is not None:
            extra = sorted(set(mapped) - set(spec.exact_output_keys))
            if extra:
                raise SchemaValidationError(f"Task {spec.task_id} unexpected output keys: {extra}")
            mapped = {k: mapped[k] for k in spec.exact_output_keys if k in mapped}
        if spec.output_validator is not None:
            spec.output_validator(spec, mapped)
        return mapped

    return _serialize


def find_input_file(in_dir: Path, stem: str) -> Path:
    """
    The input file for one task inside `in_dir`: `<stem>.jsonl` (what run.sh documents) or the official samples' naming
    `<stem>.jsonl.txt`. When neither exists but the folder holds exactly ONE *.jsonl / *.jsonl.txt file, that file is used.
    Otherwise the preferred name is returned so the caller's "file not found" message names it.
    """
    in_dir = Path(in_dir)
    for name in (f"{stem}.jsonl", f"{stem}.jsonl.txt"):
        if (in_dir / name).is_file():
            return in_dir / name
    found = sorted(p for p in in_dir.glob("*") if p.is_file() and p.name.lower().endswith((".jsonl", ".jsonl.txt")))
    return found[0] if len(found) == 1 else in_dir / f"{stem}.jsonl"


def detect_format(path: Path) -> FormatType:
    suffix = path.suffix.lower()
    if suffix == ".txt" and path.name.lower().endswith(".jsonl.txt"):  # the official samples are named *.jsonl.txt
        return "jsonl"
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
