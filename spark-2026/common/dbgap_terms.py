"""
Shared dbGaP vocabulary helpers (pure Python, offline).

* Assay / data-type terms (WGS, WXS, RNA-Seq, SNP, ...) are kept apart from study-design terms
  (Interventional, Observational, Cohort, ...). Real dbGaP `study_type` / `sample_use` mix both.
* Age helpers normalise reported units (years / months / weeks / days) to years so that, for example,
  an age range of 12-60 *months* is 1-5 years and never counts as adult.

Used by `dbgap.ingest` (build time), `dbgap.task100_feasibility` and the mock query parser.
"""
from __future__ import annotations

import re
from typing import Iterable

_F = re.IGNORECASE

# canonical assay / data type -> patterns (any match). Order is the output order.
ASSAY_PATTERNS: dict[str, re.Pattern[str]] = {
    "WGS": re.compile(
        r"\bwgs\b|wgs_markerset|whole[\s_-]+genom\w*(?:[\s_-]+(?:sequenc\w*|seq\b))?|genome[\s_-]+sequenc\w*", _F),  # "whole genomic sequences" too
    "WXS": re.compile(
        r"\bwxs\b|\bwes\b|wes_markerset|whole[\s_-]+exom\w*(?:[\s_-]+(?:sequenc\w*|seq\b))?|exome[\s_-]+sequenc\w*", _F),
    "RNA-Seq": re.compile(
        r"\brna[\s_-]*seq\b|rnaseq|rna[\s_-]+sequenc\w*|transcriptom\w*|seq_rna_expression|single[\s_-]+cell[\s_-]+rna|scrna", _F),
    "scRNA-Seq": re.compile(r"single[\s_-]+cell[\s_-]+rna|scrna|snrna|seq_rna_expression_sc", _F),
    "miRNA-Seq": re.compile(r"mirna[\s_-]*seq|small[\s_-]+rna", _F),
    "SNP": re.compile(
        r"\bsnp\b|_snp|snp_|\bgwas\b|genome[\s_-]+wide[\s_-]+association|genotyp\w*[\s_-]+array|array_snp|imputation"
        r"|global_(?:diversity|screening)_array|humancoreexome|multi-ethnic_global", _F),
    "CNV": re.compile(r"\bcnv\b|_cnv|copy[\s_-]+number", _F),
    "SV": re.compile(r"_sv\b|structural[\s_-]+variant", _F),
    "Methylation": re.compile(r"methylat\w*|bisulfite", _F),
    "ATAC-Seq": re.compile(r"atac[\s_-]*seq", _F),
    "ChIP-Seq": re.compile(r"chip[\s_-]*seq", _F),
    "Amplicon": re.compile(r"\bamplicon\b", _F),
    "Targeted-Seq": re.compile(r"targeted[\s_-]*capture|target_markerset|seq_dna_snp_target|targeted[\s_-]+(?:sequenc|panel)\w*", _F),
    "Metabolomics": re.compile(r"metabolom\w*", _F),
    "Proteomics": re.compile(r"proteom\w*|\bproteome\b", _F),
}
# A term that names one assay can imply another (single-cell RNA-seq is RNA-seq).
ASSAY_IMPLIES: dict[str, tuple[str, ...]] = {"scRNA-Seq": ("RNA-Seq",)}
# Free-text sources (title / description) are only trusted for these unambiguous core assays.
TEXT_TRUSTED_ASSAYS = ("WGS", "WXS", "RNA-Seq")

DESIGN_PATTERNS: dict[str, re.Pattern[str]] = {
    "Interventional": re.compile(
        r"interventional|clinical[\s_-]+trial|phase[\s_-]+(?:iv|i{1,3}|[1-4])\b|double[\s_-]*blind|placebo|randomi[sz]ed", _F),
    "Randomized": re.compile(r"randomi[sz]ed", _F),
    "Observational": re.compile(r"observational", _F),
    "Cohort": re.compile(r"\bcohort\b", _F),
    "Case-Control": re.compile(r"case[\s_-]*control", _F),
    "Case Set": re.compile(r"case[\s_-]+set", _F),
    "Control Set": re.compile(r"control[\s_-]+set", _F),
    "Cross-Sectional": re.compile(r"cross[\s_-]*sectional", _F),
    "Longitudinal": re.compile(r"longitudinal", _F),
    "Prospective": re.compile(r"prospective", _F),
    "Family": re.compile(r"\bfamily\b|\btrios?\b|pedigree", _F),
    "Multicenter": re.compile(r"multi[\s_-]*cent\w+", _F),
    "Meta-Analysis": re.compile(r"meta[\s_-]*analysis", _F),
}
# dbGaP placeholder values that carry no information.
PLACEHOLDERS = {"", "not provided", "not applicable", "n/a", "none", "other"}


def norm_text(text: str) -> str:
    """Lower-case; possessives and apostrophes removed ("Alzheimer's" == "Alzheimer"); other punctuation to single spaces."""
    t = re.sub(r"[\u2019'`]s\b", "", str(text).lower())
    return " ".join(re.sub(r"[^a-z0-9]+", " ", t).split())


def extract_assay_terms(text: str) -> list[str]:
    """Canonical assay terms mentioned in `text` (a query, a term, a description)."""
    found = [canon for canon, pat in ASSAY_PATTERNS.items() if pat.search(text or "")]
    for canon in list(found):
        for implied in ASSAY_IMPLIES.get(canon, ()):
            if implied not in found:
                found.append(implied)
    return found


# Design phrases that unambiguously state a study design when they appear in a request. "family" and
# "multicenter" are excluded (family history / multicenter are ordinary words); "cohort" counts only as "cohort stud...".
_QUERY_DESIGN_EXCLUDED = {"Family", "Multicenter"}


def extract_design_terms(text: str, explicit_only: bool = True) -> list[str]:
    """Canonical study-design terms stated in `text` ('case-control studies' -> ['Case-Control'])."""
    found = []
    for canon, pat in DESIGN_PATTERNS.items():
        if canon in _QUERY_DESIGN_EXCLUDED:
            continue
        if canon == "Cohort" and explicit_only:
            pat = re.compile(r"\bcohort[\s_-]+stud", re.IGNORECASE)
        if pat.search(text or ""):
            found.append(canon)
    return found


def assay_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of every assay phrase in `text` (so a caller can tell which words a modality predicate consumed)."""
    return [m.span() for pat in ASSAY_PATTERNS.values() for m in pat.finditer(text or "")]


def design_spans(text: str, explicit_only: bool = True) -> list[tuple[int, int]]:
    """Character spans of every explicit study-design phrase in `text`."""
    spans: list[tuple[int, int]] = []
    for canon, pat in DESIGN_PATTERNS.items():
        if canon in _QUERY_DESIGN_EXCLUDED:
            continue
        if canon == "Cohort" and explicit_only:
            pat = re.compile(r"\bcohort[\s_-]+stud\w*", re.IGNORECASE)
        spans.extend(m.span() for m in pat.finditer(text or ""))
    return spans


def canonical_assay(term: str) -> str | None:
    """First canonical assay for a single term ('whole genomic sequences' -> 'WGS'), else None."""
    terms = extract_assay_terms(term)
    return terms[0] if terms else None


def classify_terms(
    values: Iterable[str], free_text: str = ""
) -> tuple[list[str], list[str], list[str]]:
    """
    Split dbGaP term values into (assay_terms, design_terms, other_terms).
    Each value goes to the assay list if it names an assay, else to the design list if it names a design,
    else to `other` (kept verbatim). `free_text` (title + description) adds only the core assays.
    """
    assay: list[str] = []
    design: list[str] = []
    other: list[str] = []
    for raw in values:
        value = " ".join(str(raw or "").split())
        if value.lower() in PLACEHOLDERS:
            continue
        a = extract_assay_terms(value)
        if a:
            assay.extend(a)
            continue
        d = [canon for canon, pat in DESIGN_PATTERNS.items() if pat.search(value)]
        if d:
            design.extend(d)
        else:
            other.append(value)
    for canon in extract_assay_terms(free_text):
        if canon in TEXT_TRUSTED_ASSAYS:
            assay.append(canon)
    return _uniq(assay), _uniq(design), _uniq(other)


def _uniq(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


# --------------------------------------------------------------------------- #
# Age variables and units
# --------------------------------------------------------------------------- #
_UNIT_FACTORS: dict[str, float] = {}
for _names, _factor in (
    (("year", "years", "yr", "yrs", "y", "yo"), 1.0),
    (("month", "months", "mo", "mos"), 1.0 / 12.0),
    (("week", "weeks", "wk", "wks"), 7.0 / 365.25),
    (("day", "days"), 1.0 / 365.25),
):
    for _n in _names:
        _UNIT_FACTORS[_n] = _factor

_AGE_TOKEN_RE = re.compile(r"[a-z]+", re.IGNORECASE)
# "age" that is not the participant's age at study (onset, diagnosis, family members, ...).
_NOT_PARTICIPANT_AGE_RE = re.compile(
    r"onset|diagnos|menarche|menopaus|gestation|death|died|parent|father|mother|spouse|sibling|first[\s_-]+(?:birth|child)"
    # derived measures that merely mention age (e.g. "Age and sex standardized BMI z score")
    r"|z[\s_-]?score|standardi[sz]ed|\bscores?\b|percentile|\bindex\b|based on|calculat|adjusted",
    re.IGNORECASE,
)
# A description counts as "an age" only when it starts like one: "Age", "Age (years)", "Subject age at visit".
_AGE_DESCRIPTION_RE = re.compile(
    r"^\s*(?:(?:current|baseline|participant|subject|patient|enrol\w*)\s+)*ages?\b", re.IGNORECASE
)
_TEXT_UNIT_RE = re.compile(r"\b(years?|yrs?|months?|weeks?|days?)\b", re.IGNORECASE)
MAX_PLAUSIBLE_AGE_YEARS = 125.0


def unit_to_years_factor(unit: str | None) -> float | None:
    """Multiplier converting `unit` to years, or None when `unit` is not a time unit."""
    cleaned = re.sub(r"\bof age\b", "", str(unit or "").lower()).strip(" .")
    return _UNIT_FACTORS.get(cleaned)


def is_age_variable(name: str, description: str) -> bool:
    """
    True for participant-age variables. Whole-word match on the variable NAME ('AGE', 'COLLECTION_AGE',
    'AgeAtVisit'), or a description that starts as an age ('Age (years)'). 'STAGE', 'IMAGE', onset ages and
    derived scores such as 'Age and sex standardized BMI z score' do not count.
    """
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(name or ""))  # AgeAtVisit -> Age At Visit
    text = f"{spaced} {description or ''}"
    if _NOT_PARTICIPANT_AGE_RE.search(text):
        return False
    if any(tok.lower() in {"age", "ages"} for tok in _AGE_TOKEN_RE.findall(spaced)):
        return True
    return bool(_AGE_DESCRIPTION_RE.match(str(description or "")))


def normalize_age_range(
    min_val: float | None, max_val: float | None, units: str | None, name: str = "", description: str = ""
) -> tuple[float | None, float | None, str] | None:
    """
    (min_years, max_years, basis) or None when no safe conversion exists.
    basis: 'reported' (units column), 'inferred' (months/weeks/days named in the text), or
    'assumed_years' (no unit at all and values <= 125; counted by the ingest so it is visible).
    """
    if min_val is None and max_val is None:
        return None
    ref = max_val if max_val is not None else min_val
    factor = unit_to_years_factor(units)
    basis = "reported"
    if factor is None:
        if str(units or "").strip():
            return None  # a non-time unit (in, lbs, ...): not an age in time
        m = _TEXT_UNIT_RE.search(f"{name} {description}")
        if m:
            factor, basis = unit_to_years_factor(m.group(1).lower()), "inferred"
        elif ref is not None and ref <= MAX_PLAUSIBLE_AGE_YEARS:
            factor, basis = 1.0, "assumed_years"
        else:
            return None
    assert factor is not None
    if (min_val is not None and min_val < 0) or (max_val is not None and max_val < 0):
        return None  # negative ages are not ages (z-scores and similar)
    lo = None if min_val is None else round(min_val * factor, 4)
    hi = None if max_val is None else round(max_val * factor, 4)
    if (hi if hi is not None else lo) > MAX_PLAUSIBLE_AGE_YEARS:
        return None  # implausible after conversion: wrong unit label, do not use
    return lo, hi, basis
