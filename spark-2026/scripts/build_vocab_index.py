"""
Build vocab.sqlite from the licensed terminology downloads (build time only, offline).

    python -m scripts.build_vocab_index [--snomed PATH] [--loinc PATH] [--rxnorm PATH] [--umls PATH]
                                        [--index-dir DIR] [--umls-max-terms 6] [--umls-sab SAB ...] [--limit N]

Each PATH is the unzipped download folder or the .zip itself; give whichever vocabularies you have (at least one):

    --snomed   SNOMED CT release (RF2 Snapshot: sct2_Concept/Description_Snapshot*, der2_cRefset_Language*)
    --loinc    LOINC download (Loinc.csv)
    --rxnorm   RxNorm full release (rrf/RXNCONSO.RRF)
    --umls     UMLS Metathesaurus (META/MRCONSO.RRF)

Output (default <repo>/spark-2026/index, or $SPARK_INDEX_DIR): vocab.sqlite. The folder is created and printed first, progress is
printed live, and the file is built as vocab.sqlite.building and renamed only when complete. The source downloads are licensed:
keep them outside git (spark-2026/vocab_src/ is gitignored) and never copy them into the Docker image; only vocab.sqlite ships.
"""
from __future__ import annotations

import argparse
import itertools
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Iterator

from common.index_paths import VOCAB_DB_NAME
from common.vocab_index import FTS_TABLE, SCHEMA
from common.vocab_sources import (
    LOINC, RXNORM, SNOMED, UMLS, ConceptRow, SourceTree, iter_loinc, iter_rxnorm, iter_snomed, iter_umls,
)

SPARK_DIR = Path(__file__).resolve().parent.parent
BATCH = 20_000


def _say(line: str) -> None:
    print(line, flush=True)


def default_index_dir() -> Path:
    env = os.environ.get("SPARK_INDEX_DIR")
    return Path(env) if env else SPARK_DIR / "index"


def _load(conn: sqlite3.Connection, vocab: str, rows: Iterable[ConceptRow], say: Callable[[str], None], limit: int | None) -> tuple[int, int]:
    """Stream concepts into the base tables only (primary-key de-duplication); FTS is filled later, once."""
    t0 = time.monotonic()
    concepts = terms = 0
    batch_c: list[tuple] = []
    batch_t: list[tuple] = []

    def flush() -> None:
        conn.executemany("INSERT OR REPLACE INTO concepts VALUES (?, ?, ?, ?, ?)", batch_c)
        conn.executemany("INSERT OR IGNORE INTO terms VALUES (?, ?, ?)", batch_t)
        conn.commit()
        batch_c.clear()
        batch_t.clear()

    for row in itertools.islice(rows, limit):
        batch_c.append((row.vocab, row.code, row.name, row.tag, row.units))
        batch_t.extend((row.vocab, row.code, t) for t in row.terms if t)
        concepts += 1
        terms += len(row.terms)
        if len(batch_c) >= BATCH:
            flush()
            say(f"[vocab] {vocab}: {concepts:,} concepts, {terms:,} terms, {time.monotonic() - t0:.0f}s")
    flush()
    say(f"[vocab] {vocab}: loaded {concepts:,} concepts, {terms:,} terms in {time.monotonic() - t0:.0f}s")
    return concepts, terms


def _fill_fts(conn: sqlite3.Connection, vocab: str, say: Callable[[str], None]) -> None:
    t0 = time.monotonic()
    table = FTS_TABLE[vocab]  # fixed mapping, never user input
    conn.execute(f"DELETE FROM {table}")
    conn.execute(f"INSERT INTO {table} (term, code) SELECT term, code FROM terms WHERE vocab = ?", (vocab,))
    conn.commit()
    say(f"[vocab] {vocab}: search index filled (bulk, once) in {time.monotonic() - t0:.0f}s")


def build_vocab_index(
    sources: dict[str, Path],
    index_dir: Path,
    say: Callable[[str], None] = _say,
    umls_max_terms: int = 6,
    umls_sabs: set[str] | None = None,
    limit: int | None = None,
) -> Path:
    if not sources:
        raise ValueError("Give at least one of --snomed / --loinc / --rxnorm / --umls")
    index_dir = index_dir.resolve()
    existed = index_dir.is_dir()
    index_dir.mkdir(parents=True, exist_ok=True)
    say(f"[vocab] index dir: {index_dir}  ({'already existed' if existed else 'created'})")
    final = index_dir / VOCAB_DB_NAME
    tmp = final.with_name(final.name + ".building")
    for leftover in (tmp, Path(str(tmp) + "-wal"), Path(str(tmp) + "-shm")):
        leftover.unlink(missing_ok=True)
    say(f"[vocab] writing {tmp}  (renamed to {final.name} when finished)")
    t_start = time.monotonic()
    conn = sqlite3.connect(str(tmp))
    conn.executescript("PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL; PRAGMA temp_store = MEMORY; PRAGMA cache_size = -200000;")
    conn.executescript(SCHEMA)
    parsers: dict[str, Callable[[SourceTree], Iterator[ConceptRow]]] = {
        SNOMED: lambda tree: iter_snomed(tree, say),
        LOINC: lambda tree: iter_loinc(tree, say),
        RXNORM: lambda tree: iter_rxnorm(tree, say),
        UMLS: lambda tree: iter_umls(tree, say, max_terms_per_cui=umls_max_terms, sabs=umls_sabs),
    }
    for vocab, path in sources.items():
        say(f"[vocab] {vocab}: reading {path}")
        concepts, terms = _load(conn, vocab, parsers[vocab](SourceTree(path)), say, limit)
        conn.execute(
            "INSERT OR REPLACE INTO vocab_meta VALUES (?, ?, ?, ?, ?)",
            (vocab, str(path), concepts, terms, datetime.now(timezone.utc).isoformat(timespec="seconds")),
        )
        conn.commit()
    for vocab in sources:
        _fill_fts(conn, vocab, say)
    say("[vocab] switching to a read-only-mount-friendly journal mode ...")
    conn.execute("PRAGMA journal_mode = DELETE")
    conn.execute("PRAGMA optimize")
    conn.close()
    for suffix in ("-wal", "-shm"):
        Path(str(tmp) + suffix).unlink(missing_ok=True)
    os.replace(tmp, final)
    say(f"[vocab] done in {time.monotonic() - t_start:.0f}s -> {final}  ({final.stat().st_size / 1e6:,.1f} MB)")
    return final


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the offline terminology index (vocab.sqlite) from licensed downloads.")
    for flag, label in (("snomed", "SNOMED CT RF2"), ("loinc", "LOINC"), ("rxnorm", "RxNorm"), ("umls", "UMLS Metathesaurus")):
        ap.add_argument(f"--{flag}", type=Path, default=None, help=f"{label}: unzipped folder or .zip")
    ap.add_argument("--index-dir", type=Path, default=None, help="output folder (default: $SPARK_INDEX_DIR, else <repo>/spark-2026/index)")
    ap.add_argument("--umls-max-terms", type=int, default=6, help="search strings kept per CUI (default 6)")
    ap.add_argument("--umls-sab", action="append", default=None, help="restrict UMLS to these source vocabularies (repeatable)")
    ap.add_argument("--limit", type=int, default=None, help="stop after N concepts per vocabulary (verification runs)")
    a = ap.parse_args(argv)
    sources = {v: p for v, p in ((SNOMED, a.snomed), (LOINC, a.loinc), (RXNORM, a.rxnorm), (UMLS, a.umls)) if p}
    build_vocab_index(sources, a.index_dir or default_index_dir(), umls_max_terms=a.umls_max_terms,
                      umls_sabs=set(a.umls_sab) if a.umls_sab else None, limit=a.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
