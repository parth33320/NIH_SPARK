from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Literal

from common.io_adapters import TASK_SCHEMA_SPECS, build_output_serializer, read_records, with_ont_none, write_records
from common.submission_schema import (
    ENV_EMIT_ONT_NONE,
    base_accession,
    build_task67_record,
    env_flag,
    format_target,
    resolve_metadata,
)
from common.local_llm import OfflineModelSuite, load_offline_llm
from common.logging_utils import get_logger

logger = get_logger("dbgap.task67")

SemanticDomain = Literal["lab_test", "medication", "condition", "demographic"]

DOMAIN_TO_VOCAB: dict[SemanticDomain, str] = {
    "lab_test": "LOINC",
    "medication": "RxNorm",
    "condition": "SNOMED_CT",
    "demographic": "UMLS",
}

DEFAULT_VOCAB_INDEX: list[dict[str, Any]] = [
    {
        "code": "LOINC:2339-0",
        "vocab": "LOINC",
        "domain": "lab_test",
        "label": "Glucose [Mass/volume] in Blood",
        "synonyms": ["fasting blood glucose", "glucose", "fbg", "blood sugar", "serum glucose"],
        "allowed_units": ["mg/dl", "mmol/l"],
    },
    {
        "code": "LOINC:2093-3",
        "vocab": "LOINC",
        "domain": "lab_test",
        "label": "Cholesterol [Mass/volume] in Serum or Plasma",
        "synonyms": ["total cholesterol", "cholesterol", "chol"],
        "allowed_units": ["mg/dl", "mmol/l"],
    },
    {
        "code": "LOINC:8480-6",
        "vocab": "LOINC",
        "domain": "lab_test",
        "label": "Systolic blood pressure",
        "synonyms": ["systolic blood pressure", "sbp", "sys bp"],
        "allowed_units": ["mmhg"],
    },
    {
        "code": "RxNorm:6809",
        "vocab": "RxNorm",
        "domain": "medication",
        "label": "Metformin",
        "synonyms": ["metformin", "glucophage", "metformin hydrochloride"],
        "allowed_units": ["mg", "tablet", ""],
    },
    {
        "code": "RxNorm:83367",
        "vocab": "RxNorm",
        "domain": "medication",
        "label": "Atorvastatin",
        "synonyms": ["atorvastatin", "lipitor", "statin"],
        "allowed_units": ["mg", "tablet", ""],
    },
    {
        "code": "SNOMED:44054006",
        "vocab": "SNOMED_CT",
        "domain": "condition",
        "label": "Type 2 diabetes mellitus",
        "synonyms": ["type 2 diabetes", "t2d", "t2dm", "diabetes mellitus type 2", "non-insulin dependent diabetes"],
        "allowed_units": [""],
    },
    {
        "code": "SNOMED:38341003",
        "vocab": "SNOMED_CT",
        "domain": "condition",
        "label": "Hypertensive disorder",
        "synonyms": ["hypertension", "htn", "high blood pressure"],
        "allowed_units": [""],
    },
    {
        "code": "UMLS:C0001779",
        "vocab": "UMLS",
        "domain": "demographic",
        "label": "Age",
        "synonyms": ["age", "age at enrollment", "subject age", "age_yrs"],
        "allowed_units": ["years", "yrs", "yr", "months", ""],
        # Same concept in another vocabulary: emitted alongside the primary target (multi-vocab exact).
        "also_maps_to": [{"vocab": "SNOMED_CT", "code": "SNOMED:424144002", "label": "Current chronological age"}],
    },
    {
        "code": "UMLS:C0036864",
        "vocab": "UMLS",
        "domain": "demographic",
        "label": "Biological Sex",
        "synonyms": ["sex", "gender", "biological sex"],
        "allowed_units": [""],
    },
]


def synthesize_variable_context(
    var_row: dict[str, Any],
    table_meta: dict[str, Any] | None = None,
    study_meta: dict[str, Any] | None = None,
) -> str:
    """Step 1: Fuse phv description + coded value dicts + parent pht + phs metadata."""
    parts = [
        f"variable={var_row.get('name', '')}",
        f"description={var_row.get('description', '')}",
    ]
    units = str(var_row.get("units") or "").strip()
    if units:
        parts.append(f"units={units}")
    codes = var_row.get("value_codes") or {}
    if isinstance(codes, str):
        try:
            codes = json.loads(codes)
        except json.JSONDecodeError:
            codes = {}
    if codes:
        formatted_codes = ", ".join(f"{k}:{v}" for k, v in codes.items())
        parts.append(f"values=[{formatted_codes}]")
    if table_meta:
        parts.append(f"table={table_meta.get('name', '')} {table_meta.get('description', '')}")
    if study_meta:
        parts.append(f"study={study_meta.get('title', '')}")
    return " | ".join(p for p in parts if p)


_DEMOGRAPHIC_WORDS = frozenset(
    "age ages aged sex gender race races ethnicity ethnic ancestry birth birthdate birthplace dob yob".split()
)
_LAB_WORDS = frozenset("glucose cholesterol assay assays serum plasma biomarker biomarkers lab labs laboratory".split())
_LAB_PHRASES = (("blood", "pressure"),)
_MED_WORDS = frozenset(
    "medication medications medicine medicines drug drugs statin statins metformin dose doses dosage dosing mg prescription "
    "prescriptions prescribed rx therapy therapies".split()
)
_LAB_UNITS = frozenset({"mg/dl", "mmol/l", "mmhg", "iu/l", "ng/ml", "g/dl", "u/l"})
# "age-related macular degeneration" / "age-related hearing loss" name a condition, not the participant's age.
_NOT_AGE_AFTER = frozenset({"related", "dependent", "adjusted", "standardized", "specific"})


def _route_tokens(text: str) -> list[str]:
    """Whole-word tokens: lower-case, camelCase and snake_case split ("AGE_YRS" -> age yrs, "ImmunologicDisorder" -> immunologic disorder)."""
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])", " ", str(text or ""))
    return re.findall(r"[a-z0-9]+", spaced.lower())


def route_semantic_type(var_row: dict[str, Any], synthesized_context: str = "") -> SemanticDomain:
    """
    Step 2: Classify a variable into lab_test | medication | condition | demographic by WHOLE words of the variable's own
    name, description and value labels. Substrings never count ("stage", "language", "dosage" contain "age"), and the
    table / study text in `synthesized_context` is not used: a study title such as "Age-Related Eye Disease Study" says
    nothing about one variable. `synthesized_context` is kept for signature compatibility.
    """
    codes = var_row.get("value_codes") or {}
    if isinstance(codes, str):
        try:
            codes = json.loads(codes)
        except json.JSONDecodeError:
            codes = {}
    labels = " ".join(str(v) for v in codes.values()) if isinstance(codes, dict) else ""
    toks = _route_tokens(f"{var_row.get('name', '')} {var_row.get('description', '')} {labels}")
    words = set(toks)
    units = str(var_row.get("units") or "").strip().lower()

    ages = [i for i, t in enumerate(toks) if t in {"age", "ages", "aged"}]
    age_is_condition = bool(ages) and all(i + 1 < len(toks) and toks[i + 1] in _NOT_AGE_AFTER for i in ages)
    if (words & _DEMOGRAPHIC_WORDS) - ({"age", "ages", "aged"} if age_is_condition else set()):
        return "demographic"
    bigrams = set(zip(toks, toks[1:]))
    if units in _LAB_UNITS or words & _LAB_WORDS or any(p in bigrams for p in _LAB_PHRASES):
        return "lab_test"
    if words & _MED_WORDS:
        return "medication"
    return "condition"


def is_unit_compatible(var_unit: str, allowed_units: list[str]) -> bool:
    """Step 3: Graph/unit compatibility guard to reject mismatched ontology candidates."""
    norm_unit = var_unit.strip().lower()
    if not norm_unit:
        return True
    normalized_allowed = {u.strip().lower() for u in allowed_units if u.strip()}
    if not normalized_allowed:
        return False
    return norm_unit in normalized_allowed


def load_vocab_index(vocab_path: str | Path | None = None) -> list[dict[str, Any]]:
    if vocab_path and Path(vocab_path).exists():
        return list(read_records(vocab_path))
    return DEFAULT_VOCAB_INDEX


EXACT_SCORE_THRESHOLD = 0.60


def _norm_text(text: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def _is_exact(var_row: dict[str, Any], entry: dict[str, Any], score: float) -> bool:
    """Exact when the variable's name/description equals the concept label or a synonym, or the score is high."""
    names = {_norm_text(entry.get("label")), *(_norm_text(s) for s in entry.get("synonyms", []))}
    own = {_norm_text(var_row.get("name")), _norm_text(var_row.get("description"))} - {""}
    return bool(own & names) or score >= EXACT_SCORE_THRESHOLD


def _targets_for(entry: dict[str, Any]) -> dict[str, list[str]]:
    targets = {entry["vocab"]: [format_target(entry["code"], entry["label"])]}
    for extra in entry.get("also_maps_to", []):
        targets.setdefault(extra["vocab"], []).append(format_target(extra["code"], extra["label"]))
    return targets


def normalize_variable(
    var_row: dict[str, Any],
    vocab_index: list[dict[str, Any]],
    table_meta: dict[str, Any] | None = None,
    study_meta: dict[str, Any] | None = None,
    suite: OfflineModelSuite | None = None,
) -> dict[str, Any]:
    model_suite = suite or load_offline_llm()
    context = synthesize_variable_context(var_row, table_meta=table_meta, study_meta=study_meta)
    domain = route_semantic_type(var_row, context)
    target_vocab = DOMAIN_TO_VOCAB[domain]
    var_unit = str(var_row.get("units") or "")

    candidates = [
        c for c in vocab_index
        if c.get("vocab") == target_vocab and is_unit_compatible(var_unit, c.get("allowed_units", []))
    ]
    if not candidates:
        return {
            "phv": var_row.get("phv", ""),
            "pht": var_row.get("pht", ""),
            "phs": var_row.get("phs", ""),
            "semantic_domain": domain,
            "target_vocabulary": target_vocab,
            "mapped_code": None,
            "mapped_label": None,
            "confidence": 0.0,
            "synthesized_context": context,
            "mapping_type": "",
            "targets": {},
        }

    query_text = f"{var_row.get('name', '')} {var_row.get('description', '')}".strip()
    query_tokens = set(re.findall(r"[a-z0-9]+", context.lower()))
    cand_texts = [f"{c.get('label', '')}: {', '.join(c.get('synonyms', []))}" for c in candidates]
    # The variable text is the query (bge adds its query prefix here); ontology candidates are documents (never prefixed).
    q_vec = model_suite.embed_query([query_text])[0]
    cand_vecs = model_suite.embed_documents(cand_texts)

    scored: list[tuple[float, dict[str, Any]]] = []
    for entry, c_vec, c_text in zip(candidates, cand_vecs, cand_texts):
        cand_tokens = set(re.findall(r"[a-z0-9]+", c_text.lower()))
        lex_score = (len(query_tokens & cand_tokens) / len(cand_tokens)) if cand_tokens else 0.0
        dense_score = max(0.0, model_suite.cosine_similarity(q_vec, c_vec))
        hybrid_score = 0.55 * lex_score + 0.45 * dense_score
        scored.append((hybrid_score, entry))

    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_entry = scored[0]

    return {
        "phv": var_row.get("phv", ""),
        "pht": var_row.get("pht", ""),
        "phs": var_row.get("phs", ""),
        "semantic_domain": domain,
        "target_vocabulary": target_vocab,
        "mapped_code": best_entry["code"] if best_score > 0.10 else None,
        "mapped_label": best_entry["label"] if best_score > 0.10 else None,
        "confidence": round(best_score, 4),
        "synthesized_context": context,
        "mapping_type": ("exact" if _is_exact(var_row, best_entry, best_score) else "related") if best_score > 0.10 else "",
        "targets": _targets_for(best_entry) if best_score > 0.10 else {},
    }


def run_task67(
    db_path: str | Path,
    input_path: str | Path | None,
    output_path: str | Path,
    vocab_path: str | Path | None = None,
    team_id: str | None = None,
    submission_id: str | None = None,
    emit_ont_none: bool | None = None,
    vocab_db: str | Path | None = None,
    allow_builtin_vocab: bool = False,
) -> int:
    """
    Writes official Task 67 rows. `emit_ont_none` defaults to the SPARK_EMIT_ONT_NONE env flag (off).

    Vocabulary source, in order: `vocab_db` (the prebuilt vocab.sqlite: SNOMED CT / LOINC / RxNorm / UMLS); a JSONL list at
    `vocab_path`; the 9-entry built-in list ONLY when `allow_builtin_vocab=True` (tests and dry runs). Otherwise it raises,
    because mapping against 9 concepts would silently produce wrong answers.
    """
    # Task 1 maps exactly the submitted variables. Mapping the whole index (about 466k variables) instead would produce a
    # submission with the wrong rows and run for hours, so a missing input file is an error, never a fallback.
    if input_path is None or not Path(input_path).is_file():
        raise FileNotFoundError(
            f"Task 67 input variables file not found: {input_path!r}. Pass the official Task 1 JSONL (one record per variable "
            "with metadata.mapping_id and source_variable) as --input; the whole index is never mapped by default."
        )
    ont_none = env_flag(ENV_EMIT_ONT_NONE) if emit_ont_none is None else emit_ont_none
    suite = load_offline_llm()
    vocab_index = None
    vocab: list[dict[str, Any]] = []
    if vocab_db is not None and Path(vocab_db).is_file():
        from common.vocab_index import VocabIndex

        vocab_index = VocabIndex(vocab_db)
    elif vocab_path and Path(vocab_path).exists():
        vocab = load_vocab_index(vocab_path)
    elif allow_builtin_vocab:
        vocab = DEFAULT_VOCAB_INDEX
    else:
        raise FileNotFoundError(
            "Task 67 needs a terminology index (vocab.sqlite). Build it once from the licensed SNOMED CT / LOINC / RxNorm / UMLS "
            "downloads with `python -m scripts.build_vocab_index` (see README_VOCAB.md). The 9-concept built-in list is for tests only."
        )
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    tables = {r["pht"]: dict(r) for r in conn.execute("SELECT * FROM tables_meta")}
    studies = {r["phs"]: dict(r) for r in conn.execute("SELECT * FROM studies")}
    db_vars = {r["phv"]: dict(r) for r in conn.execute("SELECT * FROM variables")}
    target_vars = list(read_records(input_path, task_id=67))

    def _generate() -> Any:
        for idx, var in enumerate(target_vars, start=1):
            # Echo the submitted accessions exactly; look up the index by unversioned accession.
            source = {
                "study_accession": str(var.get("phs") or ""),
                "variable_accession": str(var.get("phv") or ""),
                "variable_name": str(var.get("name") or ""),
                "variable_description": str(var.get("description") or ""),
            }
            db_row = db_vars.get(base_accession(source["variable_accession"]), {})
            var_row = {**db_row, **{k: v for k, v in var.items() if v not in (None, "")}}
            pht = str(var_row.get("pht") or "").lower()
            study_row = studies.get(base_accession(source["study_accession"]))
            if vocab_index is not None:
                from dbgap.task67_vocab import normalize_variable_indexed

                result = normalize_variable_indexed(var_row, vocab_index, suite, table_meta=tables.get(pht), study_meta=study_row)
            else:
                result = normalize_variable(
                    var_row,
                    vocab_index=vocab,
                    table_meta=tables.get(pht),
                    study_meta=study_row,
                    suite=suite,
                )
            team, sub = resolve_metadata(var, team_id, submission_id)
            yield build_task67_record(
                team_id=team,
                submission_id=sub,
                mapping_id=str(var.get("mapping_id") or f"dbT1_{idx:03d}"),
                source_variable=source,
                mapping_type=result["mapping_type"],
                targets_by_vocab=result["targets"],
                emit_ont_none=ont_none,
            )

    serializer = build_output_serializer(with_ont_none(TASK_SCHEMA_SPECS[67], ont_none))
    written = write_records(output_path, _generate(), serializer=serializer)
    conn.close()
    if vocab_index is not None:
        vocab_index.close()
    logger.info("Task 67 wrote %d variable mappings to %s", written, output_path)
    return written
