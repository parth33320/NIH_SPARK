from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Literal

from common.io_adapters import read_records, write_records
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


def route_semantic_type(var_row: dict[str, Any], synthesized_context: str) -> SemanticDomain:
    """Step 2: Classify variable into lab_test | medication | condition | demographic."""
    text = f"{var_row.get('name', '')} {var_row.get('description', '')} {synthesized_context}".lower()
    units = str(var_row.get("units") or "").strip().lower()

    if any(k in text for k in ("age", "sex", "gender", "race", "ethnicity", "ancestry", "birth")):
        return "demographic"
    if units in {"mg/dl", "mmol/l", "mmhg", "iu/l", "ng/ml", "g/dl", "u/l"} or any(
        k in text for k in ("glucose", "cholesterol", "assay", "serum", "plasma", "blood pressure", "biomarker", "lab")
    ):
        return "lab_test"
    if any(k in text for k in ("medication", "drug", "statin", "metformin", "dose", "mg", "prescription", "rx", "therapy")):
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
        }

    query_text = f"{var_row.get('name', '')} {var_row.get('description', '')}".strip()
    query_tokens = set(re.findall(r"[a-z0-9]+", context.lower()))
    cand_texts = [f"{c.get('label', '')}: {', '.join(c.get('synonyms', []))}" for c in candidates]
    embeddings = model_suite.embed([query_text, *cand_texts])
    q_vec, cand_vecs = embeddings[0], embeddings[1:]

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
    }


def run_task67(
    db_path: str | Path,
    input_path: str | Path | None,
    output_path: str | Path,
    vocab_path: str | Path | None = None,
) -> int:
    suite = load_offline_llm()
    vocab = load_vocab_index(vocab_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    tables = {r["pht"]: dict(r) for r in conn.execute("SELECT * FROM tables_meta")}
    studies = {r["phs"]: dict(r) for r in conn.execute("SELECT * FROM studies")}

    if input_path and Path(input_path).exists():
        target_vars = list(read_records(input_path, task_id=67))
    else:
        target_vars = [dict(r) for r in conn.execute("SELECT * FROM variables")]

    def _generate() -> Any:
        for var in target_vars:
            pht = str(var.get("pht") or "").lower()
            phs = str(var.get("phs") or "").lower()
            yield normalize_variable(
                var,
                vocab_index=vocab,
                table_meta=tables.get(pht),
                study_meta=studies.get(phs),
                suite=suite,
            )

    written = write_records(output_path, _generate(), task_id=67)
    conn.close()
    logger.info("Task 67 wrote %d variable mappings to %s", written, output_path)
    return written
