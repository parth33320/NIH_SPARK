"""
Streaming parsers for the licensed terminology downloads. Pure Python, offline, build-time only.

    SNOMED CT  RF2 Snapshot            sct2_Concept_Snapshot*.txt, sct2_Description_Snapshot-en*.txt,
                                       der2_cRefset_LanguageSnapshot-en*.txt (preferred terms)
    LOINC      Loinc.csv (or LoincTableCore.csv)
    RxNorm     rrf/RXNCONSO.RRF
    UMLS       META/MRCONSO.RRF (plain, or split MRCONSO.RRF.aa.gz, .ab.gz, ... parts)

Each parser takes a `SourceTree` (an unzipped folder or a .zip file) and yields `ConceptRow`s. The licensed files themselves
are never read by the application at run time and never committed: only the derived `vocab.sqlite` is used (see
scripts/build_vocab_index.py).
"""
from __future__ import annotations

import csv
import gzip
import io
import re
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, TextIO

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

SNOMED, LOINC, RXNORM, UMLS = "SNOMED_CT", "LOINC", "RxNorm", "UMLS"
ALL_VOCABS = (SNOMED, LOINC, RXNORM, UMLS)

_SNOMED_FSN = "900000000000003001"
_SNOMED_SYNONYM = "900000000000013009"
_SNOMED_PREFERRED = "900000000000548007"
_SNOMED_REFSET_RANK = {"900000000000509007": 0, "900000000000508004": 1}  # en-US, then en-GB, then any other language refset


@dataclass
class ConceptRow:
    vocab: str
    code: str
    name: str  # the preferred term submitted as "<code> | <name>"
    tag: str | None = None  # SNOMED semantic tag, LOINC class, RxNorm TTY ...
    units: str | None = None  # LOINC example UCUM units
    terms: list[str] = field(default_factory=list)  # every searchable string, name included


class SourceTree:
    """A licensed download as an unzipped folder or a single .zip (nested zips must be unzipped first)."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Terminology source not found: {self.root}")
        self._zip = zipfile.ZipFile(self.root) if self.root.is_file() and self.root.suffix.lower() == ".zip" else None
        if self._zip is None and not self.root.is_dir():
            raise ValueError(f"{self.root} must be a folder or a .zip file")

    def names(self) -> list[str]:
        if self._zip is not None:
            return [n for n in self._zip.namelist() if not n.endswith("/")]
        return [p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file()]

    def find(self, pattern: str) -> list[str]:
        """Names whose path matches the regex (case-insensitive, searched anywhere in the path), sorted."""
        rx = re.compile(pattern, re.IGNORECASE)
        return sorted(n for n in self.names() if rx.search(n))

    def open_text(self, name: str) -> TextIO:
        raw = self._zip.open(name) if self._zip is not None else (self.root / name).open("rb")
        if name.lower().endswith(".gz"):
            raw = gzip.open(raw, "rb")
        return io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline="")

    def size(self, name: str) -> int:
        return self._zip.getinfo(name).file_size if self._zip is not None else (self.root / name).stat().st_size


def _tab_rows(fh: TextIO) -> Iterator[list[str]]:
    header = fh.readline()  # RF2 files have a header row
    if not header:
        return
    for line in fh:
        yield line.rstrip("\r\n").split("\t")


def _pipe_rows(fh: TextIO) -> Iterator[list[str]]:
    for line in fh:
        yield line.rstrip("\r\n").split("|")


def _require(tree: SourceTree, pattern: str, what: str) -> list[str]:
    found = tree.find(pattern)
    if not found:
        raise FileNotFoundError(f"{what}: no file matching /{pattern}/ under {tree.root}")
    return found


# --------------------------------------------------------------------------- #
# SNOMED CT (RF2 Snapshot)
# --------------------------------------------------------------------------- #
def iter_snomed(tree: SourceTree, say: Callable[[str], None] = lambda s: None) -> Iterator[ConceptRow]:
    """Active concepts with their preferred term (language refset, US first), FSN semantic tag and every active English term."""
    concept_files = _require(tree, r"sct2_Concept_Snapshot[^/]*\.txt$", "SNOMED concepts")
    desc_files = _require(tree, r"sct2_Description_Snapshot-en[^/]*\.txt$", "SNOMED English descriptions")
    lang_files = tree.find(r"der2_cRefset_Language(?:Snapshot)?-en[^/]*\.txt$")
    active: set[str] = set()
    for name in concept_files:
        with tree.open_text(name) as fh:
            for row in _tab_rows(fh):  # id, effectiveTime, active, moduleId, definitionStatusId
                if len(row) >= 3 and row[2] == "1":
                    active.add(row[0])
    say(f"[snomed] {len(active):,} active concepts")
    preferred_rank: dict[str, int] = {}  # description id -> best refset rank at which it is the preferred term
    for name in lang_files:
        with tree.open_text(name) as fh:
            for row in _tab_rows(fh):  # id, effectiveTime, active, moduleId, refsetId, referencedComponentId, acceptabilityId
                if len(row) >= 7 and row[2] == "1" and row[6] == _SNOMED_PREFERRED:
                    rank = _SNOMED_REFSET_RANK.get(row[4], 2)
                    if rank < preferred_rank.get(row[5], 9):
                        preferred_rank[row[5]] = rank
    say(f"[snomed] {len(preferred_rank):,} preferred descriptions")
    pt: dict[str, tuple[int, str]] = {}
    fsn: dict[str, str] = {}
    terms: dict[str, set[str]] = {}
    for name in desc_files:
        with tree.open_text(name) as fh:
            for row in _tab_rows(fh):  # id, effectiveTime, active, moduleId, conceptId, languageCode, typeId, term, caseSignificanceId
                if len(row) < 8 or row[2] != "1" or row[4] not in active:
                    continue
                concept, type_id, term = row[4], row[6], row[7]
                if type_id == _SNOMED_FSN:
                    fsn[concept] = term
                elif type_id == _SNOMED_SYNONYM:
                    rank = preferred_rank.get(row[0])
                    if rank is not None and rank < pt.get(concept, (9, ""))[0]:
                        pt[concept] = (rank, term)
                terms.setdefault(concept, set()).add(term)
    for concept in sorted(active):
        full = fsn.get(concept)
        if concept not in terms:
            continue
        tag_match = re.search(r"\(([^()]+)\)\s*$", full or "")
        name = pt[concept][1] if concept in pt else (re.sub(r"\s*\([^()]+\)\s*$", "", full) if full else min(terms[concept], key=len))
        all_terms = [name, *sorted(t for t in terms[concept] if t != name)]
        yield ConceptRow(SNOMED, concept, name, tag_match.group(1) if tag_match else None, None, all_terms)


# --------------------------------------------------------------------------- #
# LOINC
# --------------------------------------------------------------------------- #
def iter_loinc(tree: SourceTree, say: Callable[[str], None] = lambda s: None) -> Iterator[ConceptRow]:
    """LOINC codes with the long common name as the preferred term; short name, component and related names as search terms."""
    names = tree.find(r"(?:^|/)Loinc\.csv$") or _require(tree, r"(?:^|/)LoincTableCore\.csv$", "LOINC table")
    # The LOINC zip ships a second Loinc.csv under AccessoryFiles/PanelsAndForms/; the main table is always preferred.
    names = sorted(names, key=lambda n: (0 if "LoincTable" in n.replace("\\", "/").split("/") else 1, n))
    with tree.open_text(names[0]) as fh:
        for rec in csv.DictReader(fh):
            code = (rec.get("LOINC_NUM") or "").strip()
            status = (rec.get("STATUS") or "ACTIVE").strip().upper()
            if not code or status not in {"ACTIVE", "TRIAL"}:
                continue
            long_name = (rec.get("LONG_COMMON_NAME") or "").strip()
            short = (rec.get("SHORTNAME") or "").strip()
            component = (rec.get("COMPONENT") or "").strip()
            name = long_name or short or component
            if not name:
                continue
            related = [t.strip() for t in re.split(r";", rec.get("RELATEDNAMES2") or "") if t.strip()]
            terms = list(dict.fromkeys([name, short, component, *related]))
            yield ConceptRow(LOINC, code, name, (rec.get("CLASS") or "").strip() or None,
                             (rec.get("EXAMPLE_UCUM_UNITS") or "").strip() or None, [t for t in terms if t])


# --------------------------------------------------------------------------- #
# RxNorm
# --------------------------------------------------------------------------- #
# Term types that name the concept itself (as opposed to SY / TMSY synonyms and PSN prescribable names).
_RX_PRIMARY_TTY = ("SBD", "SCD", "GPCK", "BPCK", "SBDF", "SCDF", "SBDG", "SCDG", "SBDC", "SCDC", "BN", "IN", "PIN", "MIN", "DF", "DFG")


def iter_rxnorm(tree: SourceTree, say: Callable[[str], None] = lambda s: None) -> Iterator[ConceptRow]:
    """RxNorm concepts (SAB=RXNORM, not suppressed): the primary term-type string is the name, all other strings are synonyms."""
    names = _require(tree, r"(?:^|/)RXNCONSO\.RRF$", "RxNorm RXNCONSO.RRF")
    atoms: dict[str, list[tuple[str, str]]] = {}
    with tree.open_text(names[0]) as fh:
        for row in _pipe_rows(fh):  # RXCUI|LAT|TS|LUI|STT|SUI|ISPREF|RXAUI|SAUI|SCUI|SDUI|SAB|TTY|CODE|STR|SRL|SUPPRESS|CVF
            if len(row) < 17 or row[11] != "RXNORM" or row[1] != "ENG" or row[16] not in {"N", ""}:
                continue
            atoms.setdefault(row[0], []).append((row[12], row[14]))
    say(f"[rxnorm] {len(atoms):,} concepts")
    for rxcui in sorted(atoms, key=lambda c: int(c) if c.isdigit() else 0):
        pairs = atoms[rxcui]
        primary = next(((tty, s) for rank in _RX_PRIMARY_TTY for tty, s in pairs if tty == rank), None)
        tty, name = primary or next(((t, s) for t, s in pairs if t == "PSN"), pairs[0])
        yield ConceptRow(RXNORM, rxcui, name, tty, None, list(dict.fromkeys([name, *(s for _, s in pairs)])))


# --------------------------------------------------------------------------- #
# UMLS Metathesaurus
# --------------------------------------------------------------------------- #
def iter_umls(
    tree: SourceTree, say: Callable[[str], None] = lambda s: None, max_terms_per_cui: int = 6, sabs: set[str] | None = None
) -> Iterator[ConceptRow]:
    """
    English, non-suppressed concepts from MRCONSO.RRF, grouped by CUI (the file is sorted by CUI). The preferred atom
    (TS=P, STT=PF, ISPREF=Y) is the name; up to `max_terms_per_cui` distinct strings are kept for search. `sabs` restricts
    the contributing source vocabularies (None = all).
    """
    parts = tree.find(r"(?:^|/)MRCONSO\.RRF(?:\.[a-z]{2}\.gz)?$")
    parts = [p for p in parts if not p.lower().endswith(".gz")] or parts  # a plain file wins over split .gz parts
    if not parts:
        raise FileNotFoundError(f"UMLS MRCONSO.RRF not found under {tree.root}")
    cui: str | None = None
    preferred: str | None = None
    first: str | None = None
    strings: list[str] = []

    def flush() -> ConceptRow | None:
        if cui is None or not strings:
            return None
        name = preferred or first or strings[0]
        return ConceptRow(UMLS, cui, name, None, None, list(dict.fromkeys([name, *strings]))[:max_terms_per_cui])

    for part in parts:
        with tree.open_text(part) as fh:
            for row in _pipe_rows(fh):  # CUI|LAT|TS|LUI|STT|SUI|ISPREF|AUI|SAUI|SCUI|SDUI|SAB|TTY|CODE|STR|SRL|SUPPRESS|CVF
                if len(row) < 17 or row[1] != "ENG" or row[16] != "N" or (sabs and row[11] not in sabs):
                    continue
                if row[0] != cui:
                    out = flush()
                    if out:
                        yield out
                    cui, preferred, first, strings = row[0], None, None, []
                text = row[14]
                if first is None:
                    first = text
                if preferred is None and row[2] == "P" and row[4] == "PF" and row[6] == "Y":
                    preferred = text
                if text not in strings and len(strings) < max_terms_per_cui * 4:
                    strings.append(text)
    out = flush()
    if out:
        yield out
