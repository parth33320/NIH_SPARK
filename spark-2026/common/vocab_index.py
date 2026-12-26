"""
Prebuilt terminology index (vocab.sqlite) and its lexical search. Built once from the licensed downloads by
scripts/build_vocab_index.py; read-only at run time. The licensed source files are never needed by the application.

    concepts(vocab, code, name, tag, units)       one row per concept; `name` is the preferred term
    terms(vocab, code, term)                      every searchable string of a concept (name included)
    fts_snomed / fts_loinc / fts_rxnorm / fts_umls    FTS5 over `terms`, one table per vocabulary so a query never scans another
    vocab_meta(vocab, source, concepts, terms, built_at)

The FTS tables are filled once, in bulk, from `terms` (never row by row: per-row FTS deletes are O(N^2)).
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from common.vocab_sources import ALL_VOCABS, LOINC, RXNORM, SNOMED, UMLS

FTS_TABLE = {SNOMED: "fts_snomed", LOINC: "fts_loinc", RXNORM: "fts_rxnorm", UMLS: "fts_umls"}  # fixed names: never user input

SCHEMA = """
CREATE TABLE IF NOT EXISTS concepts (
    vocab TEXT NOT NULL, code TEXT NOT NULL, name TEXT NOT NULL, tag TEXT, units TEXT,
    PRIMARY KEY (vocab, code)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS terms (
    vocab TEXT NOT NULL, code TEXT NOT NULL, term TEXT NOT NULL,
    PRIMARY KEY (vocab, code, term)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS vocab_meta (vocab TEXT PRIMARY KEY, source TEXT, concepts INTEGER, terms INTEGER, built_at TEXT);
""" + "".join(
    f"CREATE VIRTUAL TABLE IF NOT EXISTS {t} USING fts5(term, code UNINDEXED, tokenize='porter unicode61');\n" for t in FTS_TABLE.values()
)

STOPWORDS = {
    "the", "a", "an", "of", "and", "or", "for", "in", "on", "at", "to", "with", "by", "from", "is", "was", "were", "are", "as",
    "form", "table", "participants", "participant", "subjects", "subject", "study", "variable", "data", "total", "number",
}


@dataclass
class Candidate:
    vocab: str
    code: str
    name: str
    tag: str | None = None
    units: str | None = None
    lex: float = 0.0  # lexical score in (0, 1], best candidate of the query = 1.0
    synonyms: list[str] = field(default_factory=list)

    def text(self, max_synonyms: int = 4) -> str:
        """Text shown to the neural scorers: preferred term plus a few synonyms."""
        return "; ".join([self.name, *[s for s in self.synonyms if s != self.name][:max_synonyms]])


def query_tokens(text: str) -> list[str]:
    """Lower-case alphanumeric tokens without stopwords or single letters (digits are kept: 'type 2 diabetes')."""
    seen: dict[str, None] = {}
    for tok in re.findall(r"[a-z0-9]+", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(text)).lower()):
        if tok not in STOPWORDS and (len(tok) > 1 or tok.isdigit()):
            seen.setdefault(tok, None)
    return list(seen)


class VocabIndex:
    """Read-only lexical retrieval over vocab.sqlite."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(
                f"Vocabulary index {self.path} not found. Build it once from the licensed downloads with "
                f"`python -m scripts.build_vocab_index --snomed DIR --loinc DIR --rxnorm DIR --umls DIR` (see README_VOCAB.md)."
            )
        self.conn = sqlite3.connect(f"file:{self.path.as_posix()}?mode=ro", uri=True)
        self.conn.row_factory = sqlite3.Row
        self.meta = {r["vocab"]: dict(r) for r in self.conn.execute("SELECT * FROM vocab_meta")}

    def close(self) -> None:
        self.conn.close()

    def has(self, vocab: str) -> bool:
        return bool(self.meta.get(vocab, {}).get("concepts"))

    def available(self) -> list[str]:
        return [v for v in ALL_VOCABS if self.has(v)]

    def _run(self, vocab: str, match: str, limit: int) -> list[tuple[str, float]]:
        table = FTS_TABLE[vocab]
        try:
            rows = self.conn.execute(
                f"SELECT code, bm25({table}) AS s FROM {table} WHERE {table} MATCH ? ORDER BY s LIMIT ?", (match, limit)
            ).fetchall()
        except sqlite3.OperationalError:  # a query FTS5 cannot parse is "no match", not a crash
            return []
        return [(r["code"], -float(r["s"])) for r in rows]

    def search(self, text: str, vocab: str, k: int = 30) -> list[Candidate]:
        """
        Top-k concepts of one vocabulary for free text. Ladder: every token (AND), then a relaxed OR when that finds too few.
        Lexical scores are normalised so the best hit is 1.0; ranking quality comes from the neural re-scoring that follows.
        """
        if not self.has(vocab):
            return []
        tokens = query_tokens(text)[:12]
        if not tokens:
            return []
        hits: dict[str, float] = {}
        for match in (" AND ".join(f'"{t}"' for t in tokens[:6]), " OR ".join(f'"{t}"' for t in tokens)):
            for code, score in self._run(vocab, match, k * 6):
                if code not in hits or score > hits[code]:
                    hits[code] = score
            if len(hits) >= k:
                break
        ranked = sorted(hits.items(), key=lambda kv: -kv[1])[:k]
        if not ranked:
            return []
        top = ranked[0][1] or 1.0
        out = []
        for code, score in ranked:
            row = self.conn.execute("SELECT name, tag, units FROM concepts WHERE vocab = ? AND code = ?", (vocab, code)).fetchone()
            if row is None:
                continue
            syn = [r["term"] for r in self.conn.execute("SELECT term FROM terms WHERE vocab = ? AND code = ? LIMIT 12", (vocab, code))]
            out.append(Candidate(vocab, code, row["name"], row["tag"], row["units"], max(score, 0.0) / top, syn))
        return out

    def concept(self, vocab: str, code: str) -> Candidate | None:
        row = self.conn.execute("SELECT name, tag, units FROM concepts WHERE vocab = ? AND code = ?", (vocab, code)).fetchone()
        return Candidate(vocab, code, row["name"], row["tag"], row["units"]) if row else None
