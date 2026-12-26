"""
Task 100: keep EVERY requirement of an information need.

`parse_cohort_query` extracts the typed predicates (age, assay, design, consent, condition, medication). Everything else in a
request ("treatment response, genomic data, and information on adverse events", "titers for other autoantibodies, specifically
anti-dsDNA, anti-Sm ...", "an Affymetrix genotype marker set is available") used to disappear. Here each leftover clause becomes
one of three explicit things, so nothing is dropped silently:

    topic         a requirement the study must show evidence for (any-of alternatives and aliases are kept)
    unverifiable  a clause dbGaP metadata cannot check (e.g. "samples collected prior to treatment"): kept and reported, never filters
    ignored       contentless scaffolding or words repeating a typed predicate: kept and reported

`uncovered_tokens` checks the invariant: every content word of the request is in a typed span, a topic, an unverifiable clause or
the ignored list.

Matching (`topic_evidence`) is lexical with prefix stemming over the study text (title, description, main disease, MeSH disease
names, genotype platform, population) and over each variable's name / description / value labels, plus a small lexicon of common
cohort-feasibility facets (treatment response, adverse events, survival, genomic data).
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from common.dbgap_terms import norm_text
from dbgap.task100_feasibility import parse_cohort_query

# Words that carry no requirement of their own.
STOP = frozenset("""
a an the and or but nor of for in on at to from by with without within as is are was were be been being do does did have has had which what
who whom whose that this these those there where when how also any all some such than then too very can could would should may might must
will shall not no if into over under about between among other others rather main find show list identify get give dbgap study studies
cohort cohorts trial trials dataset datasets involving involve involves focused focus focuses related relate relates regarding concerning
include includes included including participants participant patients patient subjects subject individuals individual people persons
person adults adult children child women men whether yes specifically namely like
""".split())
# Content-free facet words: they say what kind of thing is wanted, not which thing. "genotype" and "marker/set" are generic in
# dbGaP, where every study has genotype data and platforms are described as "<vendor> marker set".
GENERIC = frozenset("""
data information info level participant-level samples sample collected collection available availability record records measurement
measurements measure measured variable variables condition conditions disease diseases disorder disorders history marker markers set
sets genotype genotypes genotyping treatment treatments therapy therapies consent consents
""".split())
TEMPORAL_RE = re.compile(
    r"\b(?:prior to|before|after|during|baseline|at baseline|following|pre-?treatment|post-?treatment|follow-?up|at diagnosis|since)\b[^,;.?!]*"
)
_LIST_INTRO_RE = re.compile(r"\b(?:such as|for example|e\.g\.?|namely)\b")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-/][a-z0-9]+)*|[,;:.?!()|]")

# Common cohort-feasibility facets: (name, trigger on the phrase, evidence terms). "assay_any" is satisfied by any assay term.
# Genotyping vendors and their product lines: dbGaP often names only the array ("axiom_gw_lat", "Human610-Quad"), not the vendor.
PLATFORM_PRODUCTS: dict[str, tuple[str, ...]] = {
    "affymetrix": ("affy", "axiom", "genechip", "genome wide human snp array", "mapping 500k", "mapping 250k", "mapping 100k",
                   "cytoscan", "thermo fisher"),
    "illumina": ("infinium", "humanhap", "humanomni", "omniexpress", "omni2", "omni5", "human610", "human660w", "human1m",
                 "humancnv370", "humancoreexome", "humanexome", "global screening array", "multi ethnic genotyping array", "beadchip"),
}

FACETS: list[tuple[str, re.Pattern[str], tuple[str, ...]]] = [
    ("treatment response", re.compile(r"\brespon\w*"),
     ("response", "responder", "responders", "recist", "remission", "objective response", "best overall response", "tumor response",
      "progression free", "progression-free", "clinical benefit")),
    ("adverse events", re.compile(r"\badverse\b|\btoxicit\w*|\bside[- ]effects?\b|\bsafety\b"),
     ("adverse", "toxicity", "toxicities", "ctcae", "side effect", "side effects", "safety", "irae")),
    ("survival", re.compile(r"\bsurviv\w*|\bmortality\b"),
     ("survival", "overall survival", "mortality", "death", "vital status", "deceased")),
    ("genomic data", re.compile(r"\bgenomic\w*|\bsequenc\w*"), ("assay_any",)),
]


@dataclass
class Parsed:
    query: str
    predicates: list[dict[str, Any]]  # typed predicates + topic predicates, in query order within each kind
    unverifiable: list[dict[str, str]] = field(default_factory=list)
    ignored: list[dict[str, str]] = field(default_factory=list)


def _stems(tokens: Iterable[str]) -> set[str]:
    """Crude plural-insensitive stems, enough to see that 'titers' and 'titer' name the same thing."""
    return {re.sub(r"(?<=[a-z]{3})s$", "", t) for t in tokens}


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text) if t not in ",;:.?!()|"]


def parse_requirements(query: str) -> Parsed:
    q = " ".join(str(query or "").lower().split())
    typed = parse_cohort_query(q)
    typed_tokens = {t for p in typed for t in _tokens(" ".join([str(p.get("value") or ""), *map(str, p.get("aliases", [])), str(p.get("raw") or "")]))}
    masked = list(q)

    def blank(a: int, b: int, ch: str = "|") -> None:
        for i in range(a, b):
            masked[i] = " "
        if b > a:
            masked[a] = ch

    for p in typed:
        for a, b in p.get("spans", []):
            blank(a, b)
    unverifiable: list[dict[str, str]] = []
    for m in TEMPORAL_RE.finditer("".join(masked)):  # temporal qualifiers are kept and reported, never silently dropped
        unverifiable.append({"text": m.group(0).strip(), "reason": "temporal qualifier: dbGaP metadata cannot say when samples were collected"})
        blank(m.start(), m.end())
    text = _LIST_INTRO_RE.sub("specifically", "".join(masked))
    aliases_at: list[tuple[int, str]] = [(m.start(), m.group(1)) for m in re.finditer(r"\(([^()]{1,40})\)", text)]
    text = re.sub(r"\([^()]{1,40}\)", lambda m: " " * len(m.group(0)), text)  # same length: positions stay valid, the phrase continues

    groups: list[dict[str, Any]] = []
    cur: list[str] = []
    start = 0
    sentence, list_mode = 0, False

    def close(end: int) -> None:
        nonlocal cur
        if cur:
            groups.append({"tokens": cur, "start": start, "end": end, "sentence": sentence, "alt": list_mode, "aliases": []})
        cur = []

    for m in _TOKEN_RE.finditer(text):
        tok = m.group(0)
        if tok in ".?!":
            close(m.start())
            sentence, list_mode = sentence + 1, False
        elif tok in ",;:|()":
            close(m.start())
        elif tok == "specifically":
            close(m.start())
            list_mode = True
        elif tok in STOP:
            close(m.start())
        else:
            if not cur:
                start = m.start()
            cur.append(tok)
    close(len(text))
    for pos, alias in aliases_at:  # "(ANA)" belongs to the phrase it sits in or directly after
        owner = next((g for g in groups if g["start"] <= pos <= g["end"] + 3), None)
        if owner is not None:
            owner["aliases"].extend(a.strip() for a in re.split(r"[;,/]| or ", alias) if a.strip())

    typed_values = [_stems(_tokens(str(p.get("value") or ""))) for p in typed if p["type"] in {"condition", "medication"}]
    seen_stems = _stems(typed_tokens)
    topics: list[dict[str, Any]] = []
    ignored: list[dict[str, str]] = []
    for g in groups:
        toks = g["tokens"]
        core = [t for t in toks if t not in GENERIC]
        phrase = " ".join(toks)
        if not core:
            ignored.append({"text": phrase, "reason": "contentless facet words"})
            continue
        stems = _stems(core)
        if stems <= seen_stems:
            ignored.append({"text": phrase, "reason": "repeats a requirement already kept"})
            continue
        if any(v and v <= stems and len(stems) - len(v) <= 1 for v in typed_values):
            ignored.append({"text": phrase, "reason": "restates a typed requirement"})  # e.g. "smoking exposure" after "history of smoking"
            continue
        for t in toks:
            if t in GENERIC:
                ignored.append({"text": t, "reason": "generic facet word"})
        core_phrase = " ".join(core)
        seen_stems |= stems | _stems([t for a in g["aliases"] for t in _tokens(a)])
        if g["alt"] and topics and topics[-1]["sentence"] == g["sentence"]:
            topics[-1]["alternatives"].append(core_phrase)  # "specifically X, Y, or Z": an any-of list on the previous requirement
            topics[-1]["aliases"].extend(g["aliases"])
            continue
        topics.append({"type": "topic", "value": core_phrase, "aliases": list(g["aliases"]), "alternatives": [], "raw": phrase,
                       "primary": False, "sentence": g["sentence"]})
    for t in topics:
        t["facet"] = next((name for name, trig, _ in FACETS if trig.search(t["value"])), None)
    return Parsed(q, [*typed, *topics], unverifiable, ignored)


def uncovered_tokens(parsed: Parsed) -> list[str]:
    """Content words of the request that are in no typed span, topic, unverifiable clause or ignored entry (must be empty)."""
    seen = set()
    for p in parsed.predicates:
        if p["type"] == "topic":
            seen.update(_tokens(" ".join([p["value"], p["raw"], *p["aliases"], *p["alternatives"]])))
        else:
            seen.update(_tokens(" ".join(parsed.query[a:b] for a, b in p.get("spans", []))))
    for u in (*parsed.unverifiable, *parsed.ignored):
        seen.update(_tokens(u["text"]))
    return [t for t in _tokens(parsed.query) if t not in STOP and t not in GENERIC and t not in seen]


# --------------------------------------------------------------------------- #
# Evidence
# --------------------------------------------------------------------------- #
_RX_CACHE: dict[str, re.Pattern[str]] = {}


def _token_rx(token: str) -> re.Pattern[str]:
    """Word-prefix match on normalised text ("respon" ~ "response"); whole-word for very short tokens ("ana" must not match "analysis")."""
    if token not in _RX_CACHE:
        _RX_CACHE[token] = re.compile(rf"(?<![a-z0-9]){re.escape(token)}" + (r"(?![a-z0-9])" if len(token) <= 3 else ""))
    return _RX_CACHE[token]


def _needed(n: int) -> int:
    return n if n <= 3 else n - 1  # long phrases tolerate one missing word


def _phrase_in(blob: str, phrase: str, partial: bool) -> bool:
    toks = norm_text(phrase).split()
    if not toks:
        return False
    hits = sum(1 for t in toks if _token_rx(t).search(blob))
    return hits >= (_needed(len(toks)) if partial else len(toks))


def topic_evidence(pred: dict[str, Any], view: Any) -> tuple[str, str, float] | None:
    """(span, source, weight) for a topic requirement, or None. Alternatives and aliases are any-of."""
    options = [pred["value"], *pred.get("aliases", []), *pred.get("alternatives", [])]
    facet = next((terms for name, _, terms in FACETS if name == pred.get("facet")), ())
    if "assay_any" in facet:
        if view.modalities:
            return "study has assay data: " + ", ".join(sorted(view.modalities)), "study", 0.7
        facet = ()
    options = [*options, *facet]
    for vendor, products in PLATFORM_PRODUCTS.items():
        if any(vendor in norm_text(o).split() for o in options):
            options += products
    for opt in options:
        if _phrase_in(view.search, opt, partial=False):
            return f"study text matches '{opt}'", "study", 0.7
    for v, blob in view.variable_blobs:
        for opt in options:
            if _phrase_in(blob, opt, partial=len(norm_text(opt).split()) > 3):
                return f"{v['name']}: {v['description']}", v["phv"], 0.5
    return None

def json_list(value: str | None) -> list[str]:
    import json

    try:
        out = json.loads(value or "[]")
    except json.JSONDecodeError:
        return []
    return [str(x) for x in out] if isinstance(out, list) else []
