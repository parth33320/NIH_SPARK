"""
Task 100 (dbGaP cohort feasibility): deterministic, fully offline.

`parse_cohort_query` turns an information need into atomic hard predicates with regular expressions and the
shared vocabulary in `common.dbgap_terms`. No LLM, no model weights, no network. A study is returned only when
it satisfies EVERY predicate, with evidence from the index (study text, assay terms, consent groups, variable
descriptions / value distributions, and real age ranges normalised to years).

Predicate types: age, modality (assay), design (study design), consent, condition (disease / history of X),
medication (treatment).
"""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from common.dbgap_terms import (
    assay_spans,
    canonical_assay,
    design_spans,
    extract_assay_terms,
    extract_design_terms,
    norm_text,
    unit_to_years_factor,
)
from common.io_adapters import read_records, write_records
from common.logging_utils import get_logger
from common.submission_schema import VERSIONED_PHS_RE, build_task100_record, resolve_metadata
from dbgap.study_view import StudyView

logger = get_logger("dbgap.task100")

# --------------------------------------------------------------------------- #
# Query parser
# --------------------------------------------------------------------------- #
_NUM = r"(\d{1,3}(?:\.\d+)?)"
_UNIT = r"(years?|yrs?|months?|mos?|weeks?|wks?|days?)"
_DASH = r"(?:to|and|-|\u2013|\u2014|through)"

_AGE_RANGE_RES = (
    re.compile(rf"\bage[sd]?\s*(?:between|from)?\s*{_NUM}\s*{_DASH}\s*{_NUM}\s*(?:{_UNIT})?(?:\s*(?:old|of age))?"),
    re.compile(rf"\bbetween\s+{_NUM}\s+and\s+{_NUM}\s*{_UNIT}(?:\s*(?:old|of age))?"),
    re.compile(rf"\b{_NUM}\s*{_DASH}\s*{_NUM}\s*{_UNIT}\s*(?:old|of age)"),
)
_AGE_MIN_RE = re.compile(
    rf"(\bage[sd]?\s*)?(?:>=|\u2265|>|over|older than|above|greater than|at least|more than|minimum age of)\s*{_NUM}\s*(?:{_UNIT})?(?:\s*(?:old|of age))?"
)
_AGE_MAX_RE = re.compile(
    rf"(\bage[sd]?\s*)?(?:<=|\u2264|<|under|younger than|below|less than|at most|up to|maximum age of)\s*{_NUM}\s*(?:{_UNIT})?(?:\s*(?:old|of age))?"
)
# (pattern, min_years, max_years); first match wins. "Under 18" style bounds use 17.99 so an 18.0 minimum is excluded.
_AGE_GROUPS: tuple[tuple[re.Pattern[str], float | None, float | None, str], ...] = (
    (re.compile(r"\b(?:older adults?|elderly|geriatric|seniors?|aged)\b(?!\s*\d)"), 65.0, None, "elderly"),
    (re.compile(r"\b(?:newborns?|neonat\w*)\b"), None, 0.08, "pediatric"),
    (re.compile(r"\binfants?\b"), None, 2.0, "pediatric"),
    (re.compile(r"\badolescen\w*|\bteen\w*"), 12.0, 17.99, "pediatric"),
    (re.compile(r"\b(?:pediatric|paediatric|children|child(?![\s-]*bearing)|childhood|kids?|juvenile)\b"), None, 17.99, "pediatric"),
    (re.compile(r"\badults?\b(?![\s-]*onset)"), 18.0, None, "adult"),
)
# Study-text evidence used ONLY when a study has no numeric age data (see verify_study_against_predicates).
_GROUP_TEXT_RES = {
    "pediatric": re.compile(r"\b(?:child|children|childhood|pediatric|paediatric|infants?|neonat\w*|newborns?|adolescen\w*|juvenile|youth|teen\w*)\b"),  # applied to StudyView.age_text, which drops "child-bearing"
    "adult": re.compile(r"\badults?\b"),
    "elderly": re.compile(r"\b(?:elderly|older adults?|geriatric|seniors?)\b"),
}
_PEOPLE_BEFORE_RE = re.compile(r"(?:adults?|patients?|people|participants?|individuals?|persons?|women|men|subjects?|children)\s*$")
_COUNT_NOUN_AFTER_RE = re.compile(r"\s*(?:participants?|patients?|subjects?|individuals?|people|studies|samples|variables|cases)\b")
_CONSENT = (
    (re.compile(r"\bgru\b|general research use"), "GRU"),
    (re.compile(r"\bhmb\b|health/medical/biomedical"), "HMB"),
)
_DELIM = (
    r"(?=\s+(?:and|or|but|who|whom|that|which|where|whose|aged?|ages|with|having|has|have|in|among|at|from|for|data|"
    r"including|include|includes|received|receiving|treated|taking|undergoing|enrolled|following|after|before|during|within|"
    r"by|using|participating|studied|studies|study|cohorts?|as|on|to|than)\b|[,.;?!()]|\s*$)"
)
_TERM = r"(?P<term>[a-z0-9][a-z0-9\-'/ ]{1,60}?)(?:\s*\((?P<alias>[^)]{2,40})\))?"
_COND_PREFIXES = (
    # "with X as the primary disease" is handled first and most precisely
    r"\bwith\s+(?P<term>[a-z0-9][a-z0-9\-'/ ]{1,60}?)\s+as\s+(?:the\s+)?(?:primary|main|principal)\s+(?:disease|condition|diagnosis|illness)\b(?P<alias>)",
    r"\b(?:in\s+which|where)\s+(?P<term>[a-z0-9][a-z0-9\-'/ ]{1,60}?)\s+is\s+(?:a|an)\s+(?:related|secondary|comorbid)"
    r"(?:\s+or\s+(?:related|secondary))?\s+(?:condition|disease|diagnosis)\b(?P<alias>)",
    r"\bhistory\s+of\s+" + _TERM + _DELIM,
    r"\b(?:diagnosed\s+with|diagnosis\s+of|suffering\s+from|affected\s+by|having)\s+" + _TERM + _DELIM,
    r"\b(?:related\s+to|associated\s+with|focused\s+on|focus\s+on|concerning|regarding)\s+" + _TERM + _DELIM,
    r"\b(?:participants?|patients?|subjects?|individuals?|people|persons?|cases?|children|adults?|women|men|volunteers?|cohorts?)\s+"
    r"(?:with|having|who\s+have|who\s+had)\s+" + _TERM + _DELIM,
    r"\bwith\s+" + _TERM + _DELIM,
)
_NOUN_RE = re.compile(
    r"\b(?:find|show|list|identify|which|get)?\s*(?:pediatric|paediatric|adult|childhood|juvenile|elderly|infant|neonatal|dbgap)?\s*"
    r"(?P<term>[a-z][a-z0-9\-' ]{2,40}?)\s+(?:studies|study|cohorts?|trials?)\b"
)
_MED_RE = re.compile(
    r"\b(?:received|receiving|receive|treated\s+with|treatment\s+with|therapy\s+with|were\s+given|taking|administered|prescribed|exposed\s+to)\s+"
    r"(?P<term>[a-z][a-z0-9\-' ]{2,40}?)(?:\s*\((?P<alias>[^)]{2,40})\))?" + _DELIM
)
_GENERIC_TERMS = {
    "data", "information", "history", "exposure", "participant-level data", "participant level data", "genomic data", "sequence",
    "sequences", "whole genomic sequences", "treatment", "treatments", "therapy", "therapies", "drug", "drugs", "medication",
    "medications", "it", "them", "placebo", "dbgap", "dbgap studies", "participants", "patients", "subjects", "studies", "study",
    "cohort", "consent", "the", "a", "an", "any", "all", "some", "variable", "variables", "phenotype", "phenotypes",
    "treatment response", "response", "adverse events", "genomic", "genetic", "gwas", "samples", "sample",
    "adult", "adults", "children", "elderly", "pediatric", "paediatric", "men", "women",
    "find", "show", "list", "identify", "get", "which", "what", "dbgap study", "randomized", "case-control",
}
# Heuristic synonym groups so a generic disease word matches specific diagnoses ("cancer" -> leukemia, carcinoma, ...).
CONDITION_SYNONYMS: dict[str, tuple[str, ...]] = {
    "cancer": ("cancer", "carcinoma", "neoplasm", "tumor", "tumour", "malignan", "leukemia", "leukaemia", "lymphoma",
               "melanoma", "sarcoma", "glioma", "glioblastoma", "myeloma", "adenocarcinoma", "blastoma"),
}
_CONDITION_ALIASES = {"cancers": "cancer", "tumor": "cancer", "tumors": "cancer", "tumour": "cancer", "tumours": "cancer",
                      "neoplasm": "cancer", "neoplasms": "cancer", "malignancy": "cancer", "malignancies": "cancer"}


def _clean_term(raw: str) -> str:
    term = re.sub(r"^(?:the|a|an|any|their|his|her)\s+", "", raw.strip().strip("-/' "))
    return re.sub(r"\s+", " ", term)


def _usable_term(term: str) -> bool:
    if not term or term in _GENERIC_TERMS or len(term) < 3 or len(term) > 60:
        return False
    if extract_assay_terms(term) or extract_design_terms(term, explicit_only=False) or any(p.search(term) for p, _ in _CONSENT):
        return False
    if re.search(r"\b(?:aged?|years?|months?|old|older|younger)\b", term) or re.fullmatch(r"[\d\s.\-]+", term):
        return False
    return not re.match(r"(?:a\s+)?(?:history|histories)\b", term)  # "history of X" is captured as X by its own pattern


def _age_predicates(q: str) -> list[dict[str, Any]]:
    def years(val: str, unit: str | None) -> float:
        return round(float(val) * (unit_to_years_factor(unit or "years") or 1.0), 4)

    # A group word next to explicit numbers ("pediatric patients aged 3 to 7") is restated by the numbers: covered, not a topic.
    group_spans = [m.span() for rx, _, _, _ in _AGE_GROUPS for m in rx.finditer(q)]
    for rx in _AGE_RANGE_RES:
        m = rx.search(q)
        if m:
            unit = m.group(3) if m.lastindex and m.lastindex >= 3 else None
            return [{"type": "age", "min": years(m.group(1), unit), "max": years(m.group(2), unit), "raw": m.group(0).strip(), "spans": [m.span(), *group_spans]}]
    preds: list[dict[str, Any]] = []
    for rx, key in ((_AGE_MIN_RE, "min"), (_AGE_MAX_RE, "max")):
        for m in rx.finditer(q):
            has_age_word, val, unit = m.group(1), m.group(2), m.group(3)
            before, after = q[max(0, m.start() - 14):m.start()], q[m.end():m.end() + 14]
            about_people = bool(_PEOPLE_BEFORE_RE.search(before)) and not _COUNT_NOUN_AFTER_RE.match(after)
            if not (has_age_word or unit or about_people):
                continue  # "over 50 participants" is a count, not an age bound
            lo, hi = (years(val, unit), None) if key == "min" else (None, years(val, unit))
            preds.append({"type": "age", "min": lo, "max": hi, "raw": m.group(0).strip(), "spans": [m.span()]})
            break
    if preds:
        merged = {"type": "age", "min": None, "max": None, "raw": " ".join(p["raw"] for p in preds), "spans": [*(s for p in preds for s in p["spans"]), *group_spans]}
        for p in preds:
            merged["min"] = p["min"] if p["min"] is not None else merged["min"]
            merged["max"] = p["max"] if p["max"] is not None else merged["max"]
        return [merged]
    for rx, lo, hi, group in _AGE_GROUPS:
        m = rx.search(q)
        if m:
            return [{"type": "age", "min": lo, "max": hi, "raw": m.group(0), "group": group, "spans": [m.span()]}]
    return []


_SECONDARY_RE = re.compile(
    r"\b(?:(?:is |as )?an? )?(?:related|secondary|comorbid)(?: or (?:related|secondary|comorbid))? (?:condition|disease|diagnosis)"
    r"(?: rather than (?:the |a )?(?:main|primary|principal) (?:disease|condition|focus))?"
    r"|\brather than (?:the |a )?(?:main|primary|principal) (?:disease|condition|focus)"
)


def _terms(q: str, patterns: tuple[str, ...], primary: bool = False) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for pat in patterns:
        for m in re.finditer(pat, q):
            term = _clean_term(m.group("term"))
            if _usable_term(term) and term not in {f["value"] for f in found}:
                aliases = [_clean_term(a) for a in re.split(r"[;,/]| or ", (m.groupdict().get("alias") or "")) if a.strip()]
                found.append({"value": term, "aliases": [a for a in aliases if a], "raw": m.group(0).strip(), "primary": primary, "spans": [m.span()]})
    return found


def parse_cohort_query(query: str) -> list[dict[str, Any]]:
    """Deterministic parse of an information need into atomic predicates (see module docstring)."""
    q = " ".join(str(query or "").lower().split())
    predicates: list[dict[str, Any]] = _age_predicates(q)
    for mod in extract_assay_terms(q):
        predicates.append({"type": "modality", "value": mod, "raw": mod, "spans": assay_spans(q)})
    for design in extract_design_terms(q):
        predicates.append({"type": "design", "value": design, "raw": design, "spans": design_spans(q)})
    for rx, code in _CONSENT:
        if rx.search(q):
            predicates.append({"type": "consent", "value": code, "raw": code, "spans": [rx.search(q).span()]})
            break
    meds = _terms(q, (_MED_RE.pattern,))
    med_terms = {m["value"] for m in meds}
    conds = [c for c in _terms(q, (_COND_PREFIXES[0],), primary=True) if c["value"] not in med_terms]  # "... as the primary disease"
    seen = {c["value"] for c in conds}
    conds += [c for c in _terms(q, _COND_PREFIXES[1:]) if c["value"] not in med_terms and c["value"] not in seen]
    if not conds:  # "pediatric asthma studies": the subject noun before "studies" is the study's disease
        conds = [c for c in _terms(q, (_NOUN_RE.pattern,), primary=True) if c["value"] not in med_terms]
    secondary = _SECONDARY_RE.search(q)
    for c in conds:
        pred = {"type": "condition", **c}
        if secondary and not c.get("primary") and c["value"] in q[max(0, secondary.start() - 80):secondary.start()]:
            pred["secondary"] = True  # "X is a related or secondary condition rather than the main disease": X must NOT be the main disease
            pred["spans"] = [*pred.get("spans", []), secondary.span()]
        predicates.append(pred)
    for m in meds:
        predicates.append({"type": "medication", **m})
    return predicates


# --------------------------------------------------------------------------- #
# Evidence matching
# --------------------------------------------------------------------------- #
def _term_regex(term: str) -> re.Pattern[str]:
    """Word-prefix match on normalised text ('asthma' -> 'asthmatic'); whole-word for short terms ('sle' must not match 'sleep')."""
    norm = norm_text(term)
    body = r"\s+".join(re.escape(part) for part in norm.split())
    return re.compile(rf"(?<![a-z0-9]){body}" + (r"(?![a-z0-9])" if len(norm) <= 4 else ""))


def _term_variants(pred: dict[str, Any]) -> list[re.Pattern[str]]:
    term = str(pred["value"]).lower()
    group = _CONDITION_ALIASES.get(term, term)
    names = list(CONDITION_SYNONYMS.get(group, (term,))) if pred["type"] == "condition" else [term]
    names += [str(a).lower() for a in pred.get("aliases", [])]
    return [_term_regex(n) for n in dict.fromkeys(names)]


def _find_term_evidence(pred: dict[str, Any], view: StudyView) -> tuple[str, str, float] | None:
    """
    (span, source, weight) where any variant of the term appears. Tiers: title / main disease (1.0), description (0.7),
    the rest of the study text such as related MeSH disease names and the genotype platform (0.6), variable names /
    descriptions / value labels (0.5). A `primary` condition ("... as the primary disease", "pediatric asthma studies")
    must match the title or main disease; a passing mention is not enough.
    """
    variants = _term_variants(pred)
    main = norm_text(view.row["main_disease"] or "")
    if pred.get("secondary"):
        # Must be present but NOT the main disease. Only `main_disease` decides "main": titles often name related outcomes.
        if any(rx.search(main) for rx in variants):
            return None
    else:
        for rx in variants:
            m = rx.search(view.headline)
            if m:
                return f"title / main disease matches '{m.group(0)}'", "study", 1.0
    if pred.get("primary"):
        return None
    for tier, text, weight in (("description", view.description, 0.7), ("related study text (MeSH names, platform)", view.search, 0.6)):
        for rx in variants:
            m = rx.search(text)
            if m:
                return f"{tier} matches '{m.group(0)}'", "study", weight
    for v, blob in view.variable_blobs:
        for rx in variants:
            if rx.search(blob):
                return f"{v['name']}: {v['description']}", v["phv"], 0.5
    return None


_PRIORITY = {"consent": 0, "modality": 1, "design": 1, "condition": 2, "medication": 2, "age": 3}


def check_predicate(pred: dict[str, Any], view: StudyView, strict_age: bool = False) -> tuple[float, dict[str, Any]] | None:
    """
    One typed requirement against one study: (weight, provenance span) when met, None when not met.

    Age: numeric ranges (var_summary, normalised to years) decide whenever they exist. Only when a study has NO numeric
    age data, a keyword request (adult / pediatric / elderly, not an explicit range) is checked against the study text
    and marked 'inferred' with a lower weight; `strict_age=True` disables that fallback.
    """
    phs, ptype = view.phs, pred["type"]
    if ptype == "age":
        req_min, req_max = pred.get("min"), pred.get("max")
        # Real numeric ranges come from *.var_summary.xml, normalised to years at ingest, so
        # "12-60 months" is stored as 1-5 years and cannot satisfy an adult constraint.
        age_vars = [v for v in view.variables if v["is_age"] and (v["age_min_years"] is not None or v["age_max_years"] is not None)]
        for av in age_vars:
            s_min = av["age_min_years"] if av["age_min_years"] is not None else 0.0
            s_max = av["age_max_years"] if av["age_max_years"] is not None else 120.0
            if (req_min is not None and s_max < req_min) or (req_max is not None and s_min > req_max):
                continue
            return 1.0, {
                "predicate": pred["raw"], "source": av["phv"],
                "span": f"{av['name']} [{s_min}, {s_max}] years (reported units: {av['units'] or 'n/a'}, {av['age_unit_basis']})",
            }
        group = pred.get("group")
        if age_vars or strict_age or not group:
            return None  # numeric data contradicts the request, or the request is an explicit range
        text = view.age_text
        if group == "adult":  # adult unless the text says pediatric-only
            stated = bool(_GROUP_TEXT_RES["adult"].search(text))
            if _GROUP_TEXT_RES["pediatric"].search(text) and not stated:
                return None
            why = "text mentions adults" if stated else "no numeric age data and no pediatric terms"
            weight = 0.75 if stated else 0.5
        elif group in _GROUP_TEXT_RES and _GROUP_TEXT_RES[group].search(text):
            why, weight = f"text mentions {group} participants", 0.75
        else:
            return None
        return weight, {"predicate": pred["raw"], "source": phs, "span": f"inferred from study text ({why}); no numeric age data"}
    if ptype == "modality":
        # Canonical assay terms on both sides ("whole genomic sequences" -> WGS); design terms are not assays.
        req_mod = (canonical_assay(str(pred["value"])) or str(pred["value"])).upper()
        if req_mod not in view.modalities:
            return None
        return 1.0, {"predicate": pred["raw"], "source": phs, "span": f"modalities={sorted(view.modalities)}"}
    if ptype == "design":
        if str(pred["value"]).upper() not in view.designs:
            return None
        return 1.0, {"predicate": pred["raw"], "source": phs, "span": f"design_terms={sorted(view.designs)}"}
    if ptype == "consent":
        if str(pred["value"]).upper() not in view.consents:
            return None
        return 1.0, {"predicate": pred["raw"], "source": phs, "span": f"consent_codes={sorted(view.consents)}"}
    if ptype in {"condition", "medication"}:
        found = _find_term_evidence(pred, view)
        if found is None:
            return None
        span, source, weight = found
        return weight, {"predicate": pred["raw"], "source": phs if source == "study" else source, "span": span}
    return None  # unknown predicate type: never counted as met


def verify_study_against_predicates(
    conn: sqlite3.Connection,
    study_row: sqlite3.Row,
    predicates: list[dict[str, Any]],
    strict_age: bool = False,
    view: StudyView | None = None,
) -> tuple[bool, float, list[dict[str, Any]]]:
    """
    True only when the study meets ALL typed predicates (topics are checked by `evaluate_cohort_query`).
    Returns (passes_all, aggregate_score, provenance_spans). Cheap study-level checks run first; variables load lazily.
    """
    view = view or StudyView(conn, study_row)
    provenance: list[dict[str, Any]] = []
    score = 0.0
    for pred in sorted(predicates, key=lambda p: _PRIORITY.get(p["type"], 9)):
        if pred["type"] == "topic":
            continue
        got = check_predicate(pred, view, strict_age)
        if got is None:
            return False, 0.0, []
        score += got[0]
        provenance.append(got[1])
    return True, round(score + 0.01 * len(provenance), 4), provenance


# Partial matches are returned only when they meet at least this share of the requirements (see evaluate_cohort_query).
MIN_PARTIAL_FRACTION = 0.5


def evaluate_cohort_query(
    db_path: str | Path,
    query_record: dict[str, Any],
    top_k: int | None = None,
    strict_age: bool = False,
    min_partial_fraction: float | None = None,
) -> dict[str, Any]:
    """
    Parse the information need and RANK studies by how many of its requirements they meet. No result cap by default.

    Every requirement is kept (see dbgap.task100_requirements) and counted: each typed predicate (age, assay, design,
    consent, condition, medication) and each topic requirement. Order: studies that meet every requirement first, then
    partial matches by the number of requirements met, then by evidence strength. A partial match is returned only when
    it meets at least `min_partial_fraction` (default MIN_PARTIAL_FRACTION) of the requirements; 1.0 means full matches only,
    which is the old filter behaviour.

    A topic that NO study satisfies is relaxed (reported in `relaxed`, not counted) because that points to words the
    metadata cannot evidence. If no study meets every requirement, the answer is [] (the FAQ's no-result case: partial
    matches only extend a list that has a full match). Official scoring is binary NDCG over the full list with no cutoff,
    so partial matches ranked below every full match cannot lower the score of a query. Each study reports `matched`,
    `total` and the `unmet` requirements, so a partial match is explained.
    """
    from dbgap.task100_requirements import parse_requirements, topic_evidence  # lazy: that module imports this one

    frac = MIN_PARTIAL_FRACTION if min_partial_fraction is None else min_partial_fraction
    qid = str(query_record.get("info_need_id") or "q0")
    query_text = str(query_record.get("info_need") or "")
    parsed = parse_requirements(query_text)
    typed = sorted((p for p in parsed.predicates if p["type"] != "topic"), key=lambda p: _PRIORITY.get(p["type"], 9))
    topics = [p for p in parsed.predicates if p["type"] == "topic"]

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    rows: list[tuple[StudyView, list[tuple[float, dict[str, Any]] | None], list[tuple[str, str, float] | None]]] = []
    if typed or topics:  # an unparseable need must not return every study
        for st in conn.execute("SELECT * FROM studies").fetchall():
            view = StudyView(conn, st)
            rows.append((view, [check_predicate(p, view, strict_age) for p in typed], [topic_evidence(t, view) for t in topics]))
    else:
        logger.warning("Task 100 %s: no requirements parsed from %r; returning []", qid, query_text)

    satisfiable = [any(ev[i] is not None for _, _, ev in rows) for i in range(len(topics))]
    relaxed = [topics[i]["value"] for i in range(len(topics)) if not satisfiable[i]]
    counted_topics = [i for i in range(len(topics)) if satisfiable[i]]
    total = len(typed) + len(counted_topics)
    ranked: list[dict[str, Any]] = []
    for view, checks, ev in rows:
        spans: list[dict[str, Any]] = []
        unmet: list[str] = []
        score = 0.0
        for pred, got in zip(typed, checks):
            if got is None:
                unmet.append(pred["raw"])
            else:
                score += got[0]
                spans.append(got[1])
        for i in counted_topics:
            if ev[i] is None:
                unmet.append(topics[i]["raw"])
            else:
                span, source, weight = ev[i]
                spans.append({"predicate": topics[i]["raw"], "source": view.phs if source == "study" else source, "span": span})
                score += weight
        matched = total - len(unmet)
        if total == 0 or matched == 0 or (matched < total and matched < frac * total):
            continue
        ranked.append({
            "phs": view.phs,
            "accession": view.row["accession"],  # versioned phsNNNNNN.vN.pM from the index, or None (never invented)
            "matched": matched,
            "total": total,
            "unmet": unmet,
            "score": round(score + 0.01 * len(spans), 4),
            "provenance": spans,
        })
    conn.close()
    if not any(item["matched"] == item["total"] for item in ranked):
        # FAQ: return [] when no study qualifies (scored 1.0 when correct). Partial matches only extend a list that has
        # at least one full match; on their own they are not evidence that any study qualifies.
        ranked = []
    ranked.sort(key=lambda item: (-item["matched"], -item["score"], item["phs"]))
    return {
        "info_need_id": qid,
        "info_need": query_text,
        "predicates": parsed.predicates,
        "unverifiable": parsed.unverifiable,
        "ignored": parsed.ignored,
        "relaxed": relaxed,
        "studies": ranked if top_k is None else ranked[:top_k],
    }


def run_task100(
    db_path: str | Path,
    queries_path: str | Path,
    output_path: str | Path,
    team_id: str | None = None,
    submission_id: str | None = None,
    flag_report_path: str | Path | None = None,
    strict_age: bool = False,
    min_partial_fraction: float | None = None,
) -> int:
    """
    Writes official Task 100 rows, fully offline (no model is loaded). Qualifying studies without a versioned
    accession in the index cannot be reported as 'phsXXXXXX.vY.pZ'; they are skipped, counted, logged, and
    (optionally) written to `flag_report_path` as JSON instead of receiving an invented version.
    """
    skipped: dict[str, list[str]] = {}  # info_need_id -> phs without versioned accession
    queries = list(read_records(queries_path, task_id=100))

    def _generate() -> Any:
        for q in queries:
            res = evaluate_cohort_query(db_path=db_path, query_record=q, strict_age=strict_age, min_partial_fraction=min_partial_fraction)
            team, sub = resolve_metadata(q, team_id, submission_id)
            ranked = [s for s in res["studies"] if s["accession"] and VERSIONED_PHS_RE.match(s["accession"])]
            dropped = [s["phs"] for s in res["studies"] if s not in ranked]
            if dropped:
                skipped[res["info_need_id"]] = dropped
            yield build_task100_record(
                team, sub, res["info_need_id"], res["info_need"],
                [s["accession"] for s in ranked],  # ranked; [] when no study qualifies
            )

    written = write_records(output_path, _generate(), task_id=100)
    if skipped:
        n = sum(len(v) for v in skipped.values())
        logger.warning(
            "Task 100 skipped %d qualifying stud(ies) across %d info need(s) with no versioned accession: %s",
            n, len(skipped), {k: v[:10] for k, v in list(skipped.items())[:5]},
        )
        if flag_report_path:
            Path(flag_report_path).write_text(json.dumps(skipped, indent=2), encoding="utf-8")
    logger.info("Task 100 wrote %d feasibility responses to %s", written, output_path)
    return written
