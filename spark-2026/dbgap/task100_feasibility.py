from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from common.io_adapters import read_records, write_records
from common.local_llm import OfflineLLMBackend, load_offline_llm
from common.logging_utils import get_logger

logger = get_logger("dbgap.task100")


def verify_study_against_predicates(
    conn: sqlite3.Connection,
    study_row: sqlite3.Row,
    predicates: list[dict[str, Any]],
) -> tuple[bool, float, list[dict[str, Any]]]:
    """
    Evaluates a single study against ALL mandatory atomic predicates.
    Returns (passes_all, aggregate_score, provenance_spans).
    """
    phs = study_row["phs"]
    study_text = f"{study_row['title']} {study_row['description']}".lower()
    consents = {c.upper() for c in json.loads(study_row["consent_codes"] or "[]")}
    modalities = {m.upper() for m in json.loads(study_row["modalities"] or "[]")}

    var_rows = conn.execute("SELECT * FROM variables WHERE phs = ?", (phs,)).fetchall()
    provenance: list[dict[str, Any]] = []
    score = 0.0

    for pred in predicates:
        ptype = pred["type"]

        if ptype == "age":
            req_min = pred.get("min")
            req_max = pred.get("max")
            age_vars = [
                v for v in var_rows
                if "age" in f"{v['name']} {v['description']}".lower()
                and (v["min_val"] is not None or v["max_val"] is not None)
            ]
            if not age_vars:
                return False, 0.0, []

            matched_age = False
            for av in age_vars:
                s_min = av["min_val"] if av["min_val"] is not None else 0.0
                s_max = av["max_val"] if av["max_val"] is not None else 120.0
                if req_min is not None and s_max < req_min:
                    continue
                if req_max is not None and s_min > req_max:
                    continue
                matched_age = True
                provenance.append({
                    "predicate": pred["raw"],
                    "source": av["phv"],
                    "span": f"{av['name']} [{s_min}, {s_max}] {av['units']}",
                })
                score += 1.0
                break
            if not matched_age:
                return False, 0.0, []

        elif ptype == "modality":
            req_mod = str(pred["value"]).upper()
            if req_mod not in modalities and req_mod.lower() not in study_text:
                return False, 0.0, []
            provenance.append({
                "predicate": pred["raw"],
                "source": phs,
                "span": f"modalities={sorted(modalities)}",
            })
            score += 1.0

        elif ptype == "consent":
            req_con = str(pred["value"]).upper()
            if req_con not in consents:
                return False, 0.0, []
            provenance.append({
                "predicate": pred["raw"],
                "source": phs,
                "span": f"consent_codes={sorted(consents)}",
            })
            score += 1.0

        elif ptype == "condition":
            term = str(pred["value"]).lower()
            matched_span: str | None = None
            matched_src: str = phs
            if term in study_text:
                matched_span = f"study_text matches '{term}'"
            else:
                for v in var_rows:
                    blob = f"{v['name']} {v['description']} {v['value_codes']}".lower()
                    if term in blob:
                        matched_span = f"{v['name']}: {v['description']}"
                        matched_src = v["phv"]
                        break
            if matched_span is None:
                return False, 0.0, []
            provenance.append({
                "predicate": pred["raw"],
                "source": matched_src,
                "span": matched_span,
            })
            score += 1.0

    final_score = score + (0.01 * len(provenance))
    return True, round(final_score, 4), provenance


def evaluate_cohort_query(
    db_path: str | Path,
    query_record: dict[str, Any],
    llm: OfflineLLMBackend | None = None,
    top_k: int = 20,
) -> dict[str, Any]:
    backend = llm or load_offline_llm()
    qid = str(query_record.get("query_id") or query_record.get("id") or "q0")
    query_text = str(query_record.get("query") or query_record.get("text") or "")

    parsed = backend.generate_json(query_text, schema_hint="cohort_constraints")
    predicates: list[dict[str, Any]] = parsed.get("predicates", [])

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    studies = conn.execute("SELECT * FROM studies").fetchall()

    qualified: list[dict[str, Any]] = []
    for st in studies:
        ok, score, spans = verify_study_against_predicates(conn, st, predicates)
        if ok:
            qualified.append({
                "phs": st["phs"],
                "score": score,
                "provenance": spans,
            })

    conn.close()
    qualified.sort(key=lambda item: (-item["score"], item["phs"]))

    return {
        "query_id": qid,
        "query": query_text,
        "predicates": predicates,
        "studies": qualified[:top_k],
    }


def run_task100(
    db_path: str | Path,
    queries_path: str | Path,
    output_path: str | Path,
    model_path: str | None = None,
) -> int:
    llm = load_offline_llm(model_path=model_path)
    queries = list(read_records(queries_path, task_id=100))

    def _generate() -> Any:
        for q in queries:
            yield evaluate_cohort_query(db_path=db_path, query_record=q, llm=llm)

    written = write_records(output_path, _generate(), task_id=100)
    logger.info("Task 100 wrote %d feasibility responses to %s", written, output_path)
    return written
