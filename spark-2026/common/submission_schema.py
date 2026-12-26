"""
Official NIH SPARK sample-submission JSONL contracts (Tasks 67, 100, 166, 199).

Derived from the official sample submissions, task descriptions, FAQ and PM/PMC SOP
(2026-12 packages). Pure Python and offline. Holds the record builders (internal
result -> official row) and the strict validators used by `common.io_adapters`.

Every official row nests identifiers under a `metadata` object.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Mapping, Sequence

from common.logging_utils import get_logger

logger = get_logger("common.submission_schema")


class SchemaValidationError(ValueError):
    """Raised when an input or output record violates required task schema rules."""


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
ENV_TEAM_ID = "SPARK_TEAM_ID"
ENV_SUBMISSION_ID = "SPARK_SUBMISSION_ID"
ENV_EMIT_ONT_NONE = "SPARK_EMIT_ONT_NONE"

TASK67_KEYS = ("metadata", "source_variable", "mapping_targets")
TASK67_METADATA_KEYS = ("team_id", "submission_id", "mapping_id")
TASK67_SOURCE_VARIABLE_KEYS = ("study_accession", "variable_accession", "variable_name", "variable_description")
# From the official sample (rows dbT1_001..013).
TASK67_MAPPING_TYPES = ("exact", "related", "related/compound", "")
VOCAB_TO_TARGET_KEY = {
    "UMLS": "UMLS_targets",
    "RxNorm": "RxNorm_targets",
    "SNOMED_CT": "SNOMED_CT_targets",
    "LOINC": "LOINC_targets",
}
TASK67_MAPPING_TARGET_KEYS = ("mapping_type", *VOCAB_TO_TARGET_KEY.values())
# The FAQ says to write `"mapping_targets":{"ONT_NONE"}`, which is not valid JSON (a set literal).
# Until NLM's executable validator confirms the structure, a single-key object holding an empty
# list is used. Emitted only when the emit_ont_none flag is on. Change this one constant to fix it.
ONT_NONE_MAPPING_TARGETS: dict[str, Any] = {"ONT_NONE": []}

NEED_METADATA_KEYS = ("team_id", "submission_id", "info_need_id", "info_need")
TASK100_KEYS = ("metadata", "results")
TASK166_KEYS = ("metadata", "response")
TASK199_KEYS = ("metadata", "response_str", "sentences", "references")
TASK199_UNANSWERABLE_KEYS = ("metadata", "response_str")

TARGET_RE = re.compile(r"^\S+ \| \S.*$")
VERSIONED_PHS_RE = re.compile(r"^phs\d{6}\.v\d+\.p\d+$")
PM_ID_RE = re.compile(r"^(?:PMID: \d+|PMCID: PMC\d+)$")
TASK166_MAX_RESULTS = 5

TASK199_UNANSWERABLE = "Unanswerable"
TASK199_REFERENCES_MARKER = "\nReferences\n"
TASK199_TARGET_WORDS = (50, 100)  # a target in the SOP, not a hard limit: only warned about
_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_MARKDOWN_RE = re.compile(r"\*|__|`|^\s*#|^\s*[-•]\s|^\s*\d+[.)]\s", re.MULTILINE)


# --------------------------------------------------------------------------- #
# Helpers shared by runners
# --------------------------------------------------------------------------- #
def env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def resolve_metadata(
    rec: Mapping[str, Any],
    team_id: str | None = None,
    submission_id: str | None = None,
) -> tuple[str, str]:
    """team_id / submission_id from the input row, else the explicit argument, else the environment."""
    team = str(rec.get("team_id") or team_id or os.environ.get(ENV_TEAM_ID, ""))
    sub = str(rec.get("submission_id") or submission_id or os.environ.get(ENV_SUBMISSION_ID, ""))
    if not team or not sub:
        logger.warning(
            "team_id/submission_id empty; set them in the input rows or via %s / %s",
            ENV_TEAM_ID, ENV_SUBMISSION_ID,
        )
    return team, sub


def base_accession(value: str) -> str:
    """'phv00012345.v1.p1' -> 'phv00012345' (lower-case, version suffixes removed)."""
    return str(value or "").strip().lower().split(".")[0]


def format_target(code: str, name: str) -> str:
    """'<code> | <name>' with any 'VOCAB:' prefix stripped from the code."""
    bare = code.split(":", 1)[1] if ":" in code else code
    return f"{bare.strip()} | {name.strip()}"


def _need_metadata(team_id: str, submission_id: str, info_need_id: str, info_need: str) -> dict[str, str]:
    return {
        "team_id": team_id,
        "submission_id": submission_id,
        "info_need_id": info_need_id,
        "info_need": info_need,
    }


# --------------------------------------------------------------------------- #
# Builders (internal result -> official row)
# --------------------------------------------------------------------------- #
def build_task67_record(
    team_id: str,
    submission_id: str,
    mapping_id: str,
    source_variable: Mapping[str, Any],
    mapping_type: str = "",
    targets_by_vocab: Mapping[str, Sequence[str]] | None = None,
    emit_ont_none: bool = False,
) -> dict[str, Any]:
    """`targets_by_vocab`: vocab ('LOINC'|'RxNorm'|'SNOMED_CT'|'UMLS') -> ['<code> | <name>', ...].
    Several vocabularies may be populated (multi-vocab exact targets)."""
    targets = {k: list(dict.fromkeys(v)) for k, v in (targets_by_vocab or {}).items() if v}
    unknown = set(targets) - set(VOCAB_TO_TARGET_KEY)
    if unknown:
        raise SchemaValidationError(f"Task 67 unknown target vocabularies: {sorted(unknown)}")
    if targets and not mapping_type:
        mapping_type = "related"
    if not targets and emit_ont_none:
        mapping_targets: dict[str, Any] = json.loads(json.dumps(ONT_NONE_MAPPING_TARGETS))
    else:
        mapping_targets = {"mapping_type": mapping_type if targets else ""}
        for vocab, key in VOCAB_TO_TARGET_KEY.items():
            mapping_targets[key] = targets.get(vocab, [])
    return {
        "metadata": {"team_id": team_id, "submission_id": submission_id, "mapping_id": mapping_id},
        "source_variable": {k: str(source_variable.get(k) or "") for k in TASK67_SOURCE_VARIABLE_KEYS},
        "mapping_targets": mapping_targets,
    }


def build_task100_record(
    team_id: str, submission_id: str, info_need_id: str, info_need: str, results: Sequence[str]
) -> dict[str, Any]:
    return {
        "metadata": _need_metadata(team_id, submission_id, info_need_id, info_need),
        "results": list(dict.fromkeys(results)),
    }


def build_task166_record(
    team_id: str,
    submission_id: str,
    info_need_id: str,
    info_need: str,
    candidates: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Ranked candidates ({'pmid','pmcid'}) -> up to 5 'PMID: <id>' (preferred, per the SOP) or 'PMCID: PMC<id>'."""
    response: list[str] = []
    for c in candidates:
        pmid = str(c.get("pmid") or "").strip()
        pmcid = str(c.get("pmcid") or "").strip().upper()
        ident = f"PMID: {pmid}" if pmid.isdigit() else (f"PMCID: {pmcid}" if pmcid else "")
        if ident and ident not in response:
            response.append(ident)
        if len(response) == TASK166_MAX_RESULTS:
            break
    return {
        "metadata": _need_metadata(team_id, submission_id, info_need_id, info_need),
        "response": response,
    }


def build_task199_record(
    team_id: str,
    submission_id: str,
    info_need_id: str,
    info_need: str,
    sentences: Sequence[Mapping[str, Any]] | None,
    references: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any]:
    """
    `sentences`: [{'text': 'Plain sentence without markers.', 'reference_ids': ['1']}]
    `references`: [{'reference_id': '1', 'ref_excerpt': <verbatim>, 'record_id': 'PMID: 1' | 'PMCID: PMC1'}]
    Without evidence the row is {"metadata", "response_str": "Unanswerable"} as the SOP prescribes.
    """
    metadata = _need_metadata(team_id, submission_id, info_need_id, info_need)
    if not sentences or not references:
        return {"metadata": metadata, "response_str": TASK199_UNANSWERABLE}

    parts: list[str] = []
    for s in sentences:
        text = str(s["text"]).strip()
        ids = [str(i) for i in s.get("reference_ids", [])]
        core, punct = re.match(r"^(.*?)([.!?]?)$", text, re.DOTALL).groups()  # type: ignore[union-attr]
        parts.append(f"{core} [{', '.join(ids)}]{punct or '.'}" if ids else f"{core}{punct or '.'}")
    body = " ".join(parts)
    n_words = len(body.split())
    if not TASK199_TARGET_WORDS[0] <= n_words <= TASK199_TARGET_WORDS[1]:
        logger.warning("Task 199 %s: response has %d words (target %d-%d)", info_need_id, n_words, *TASK199_TARGET_WORDS)

    ref_lines = []
    for r in references:
        label = "Abstract" if str(r["record_id"]).startswith("PMID:") else "Full-text"
        ref_lines.append(f"[{r['reference_id']}] {r['record_id']}. {label} excerpt: \u201c{r['ref_excerpt']}\u201d")
    return {
        "metadata": metadata,
        "response_str": f"{body}{TASK199_REFERENCES_MARKER}" + "\n".join(ref_lines),
        "sentences": [
            {
                f"sentence{i}": {
                    "text": str(s["text"]).strip(),
                    "supported_citations": [str(c) for c in s.get("reference_ids", [])],
                }
            }
            for i, s in enumerate(sentences, start=1)
        ],
        "references": [
            {
                "reference_id": str(r["reference_id"]),
                "ref_excerpt": str(r["ref_excerpt"]),
                "record_id": str(r["record_id"]),
            }
            for r in references
        ],
    }


# --------------------------------------------------------------------------- #
# Validators (official row -> raises SchemaValidationError)
# --------------------------------------------------------------------------- #
def _fail(task: int, msg: str) -> None:
    raise SchemaValidationError(f"Task {task}: {msg}")


def _check_exact_keys(task: int, obj: Any, keys: Sequence[str], where: str) -> None:
    if not isinstance(obj, dict):
        _fail(task, f"{where} must be an object (got {type(obj).__name__})")
    missing = [k for k in keys if k not in obj]
    extra = [k for k in obj if k not in keys]
    if missing or extra:
        _fail(task, f"{where} key mismatch; missing={missing} unexpected={extra}")


def _check_str_fields(task: int, obj: Mapping[str, Any], keys: Sequence[str], where: str) -> None:
    for k in keys:
        if not isinstance(obj[k], str):
            _fail(task, f"{where}.{k} must be a string (got {type(obj[k]).__name__})")


def _check_metadata(task: int, rec: Mapping[str, Any], keys: Sequence[str]) -> None:
    md = rec.get("metadata")
    _check_exact_keys(task, md, keys, "metadata")
    _check_str_fields(task, md, keys, "metadata")


def validate_task67(rec: Mapping[str, Any], emit_ont_none: bool = False) -> None:
    _check_exact_keys(67, rec, TASK67_KEYS, "record")
    _check_metadata(67, rec, TASK67_METADATA_KEYS)
    sv = rec["source_variable"]
    _check_exact_keys(67, sv, TASK67_SOURCE_VARIABLE_KEYS, "source_variable")
    _check_str_fields(67, sv, TASK67_SOURCE_VARIABLE_KEYS, "source_variable")  # variable_accession may be ""
    for k in ("study_accession", "variable_name"):
        if not sv[k].strip():
            _fail(67, f"source_variable.{k} must not be empty")
    mt = rec["mapping_targets"]
    if mt == ONT_NONE_MAPPING_TARGETS:
        if not emit_ont_none:
            _fail(67, "ONT_NONE mapping_targets emitted but the emit_ont_none flag is off")
        return
    _check_exact_keys(67, mt, TASK67_MAPPING_TARGET_KEYS, "mapping_targets")
    if mt["mapping_type"] not in TASK67_MAPPING_TYPES:
        _fail(67, f"mapping_type {mt['mapping_type']!r} not in {list(TASK67_MAPPING_TYPES)}")
    for key in VOCAB_TO_TARGET_KEY.values():
        arr = mt[key]
        if not isinstance(arr, list):
            _fail(67, f"mapping_targets.{key} must be a list")
        for item in arr:
            if not isinstance(item, str) or not TARGET_RE.match(item):
                _fail(67, f"mapping_targets.{key} item must look like '<code> | <name>': {item!r}")


def validate_task100(rec: Mapping[str, Any]) -> None:
    _check_exact_keys(100, rec, TASK100_KEYS, "record")
    _check_metadata(100, rec, NEED_METADATA_KEYS)
    _check_ranked_strings(100, rec["results"], "results", VERSIONED_PHS_RE, "phsXXXXXX.vY.pZ")


def validate_task166(rec: Mapping[str, Any]) -> None:
    _check_exact_keys(166, rec, TASK166_KEYS, "record")
    _check_metadata(166, rec, NEED_METADATA_KEYS)
    _check_ranked_strings(166, rec["response"], "response", PM_ID_RE, "'PMID: <id>' or 'PMCID: PMC<id>'")
    if len(rec["response"]) > TASK166_MAX_RESULTS:
        _fail(166, f"response has {len(rec['response'])} entries; maximum is {TASK166_MAX_RESULTS}")


def _check_ranked_strings(task: int, arr: Any, name: str, pattern: re.Pattern[str], expected: str) -> None:
    if not isinstance(arr, list):
        _fail(task, f"{name} must be a list (use [] when there is no answer)")
    for item in arr:
        if not isinstance(item, str) or not pattern.match(item):
            _fail(task, f"{name} entry must match {expected}: {item!r}")
    if len(set(arr)) != len(arr):
        _fail(task, f"{name} contains duplicates")


def validate_task199(rec: Mapping[str, Any]) -> None:
    if not isinstance(rec, dict) or not isinstance(rec.get("response_str"), str):
        _fail(199, "response_str must be a string")
    if rec["response_str"] == TASK199_UNANSWERABLE:
        _check_exact_keys(199, rec, TASK199_UNANSWERABLE_KEYS, "record")
        _check_metadata(199, rec, NEED_METADATA_KEYS)
        return
    _check_exact_keys(199, rec, TASK199_KEYS, "record")
    _check_metadata(199, rec, NEED_METADATA_KEYS)
    resp, sentences, refs = rec["response_str"], rec["sentences"], rec["references"]
    if not isinstance(sentences, list) or not isinstance(refs, list):
        _fail(199, "sentences and references must be lists")
    if resp.count(TASK199_REFERENCES_MARKER) != 1:
        _fail(199, "response_str must contain exactly one '\\nReferences\\n' section")
    body, ref_section = resp.split(TASK199_REFERENCES_MARKER)

    # Body: prose only, brackets reserved for [n] / [n, m] citations. The References section is exempt.
    if _MARKDOWN_RE.search(body):
        _fail(199, "response body must be plain prose (no markdown, bullets, or bold)")
    stripped = _CITATION_RE.sub("", body)
    if "[" in stripped or "]" in stripped:
        _fail(199, "square brackets in the response body are reserved for [n] citations")

    ref_ids: list[str] = []
    for i, ref in enumerate(refs):
        _check_exact_keys(199, ref, ("reference_id", "ref_excerpt", "record_id"), f"references[{i}]")
        _check_str_fields(199, ref, ("reference_id", "ref_excerpt", "record_id"), f"references[{i}]")
        if not ref["ref_excerpt"].strip():
            _fail(199, f"references[{i}].ref_excerpt must not be empty")
        if not PM_ID_RE.match(ref["record_id"]):
            _fail(199, f"references[{i}].record_id must be 'PMID: <id>' or 'PMCID: PMC<id>': {ref['record_id']!r}")
        if f"[{ref['reference_id']}] {ref['record_id']}" not in ref_section:
            _fail(199, f"reference {ref['reference_id']} missing from the References section")
        ref_ids.append(ref["reference_id"])
    if len(set(ref_ids)) != len(ref_ids):
        _fail(199, "reference_id values must be unique (separate IDs per passage)")

    cited = {n.strip() for grp in _CITATION_RE.findall(body) for n in grp.split(",")}
    if cited - set(ref_ids):
        _fail(199, f"response body cites unknown reference ids {sorted(cited - set(ref_ids))}")

    for i, entry in enumerate(sentences, start=1):
        _check_exact_keys(199, entry, (f"sentence{i}",), f"sentences[{i - 1}]")
        inner = entry[f"sentence{i}"]
        _check_exact_keys(199, inner, ("text", "supported_citations"), f"sentence{i}")
        if not isinstance(inner["text"], str) or not inner["text"].strip():
            _fail(199, f"sentence{i}.text must be a non-empty string")
        if _CITATION_RE.search(inner["text"]):
            _fail(199, f"sentence{i}.text must not contain inline [n] citation markers")
        cites = inner["supported_citations"]
        if not isinstance(cites, list) or any(not isinstance(c, str) for c in cites):
            _fail(199, f"sentence{i}.supported_citations must be a list of strings")
        unknown = [c for c in cites if c not in ref_ids]
        if unknown:
            _fail(199, f"sentence{i} cites unknown reference ids {unknown}")
