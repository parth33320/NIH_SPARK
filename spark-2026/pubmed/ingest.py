"""
PubMed / PMC ingestion into SQLite + FTS5 with passage-level provenance.

Sources (any mix, in one directory tree, a tar.gz, or single files):
  * PubMed baseline  ``pubmed*.xml.gz`` / ``.xml``  (``PubmedArticleSet/PubmedArticle``)
        - kept: publication date in [1959-01-01, 2026-07-31] and NOT the Preprint publication type (MeSH UI D000076942)
        - NOT filtered by Challenge_PMCIDs.txt; a PMCID linked from a citation is stored only if it is in the list
  * PMC JATS XML    ``PMC<id>.<ver>.xml``   (s3://pmc-oa-opendata layout), optionally with sibling
    ``.json`` metadata and ``.txt`` plain text
        - STRICTLY filtered against Challenge_PMCIDs.txt (skipped before parsing when the file name carries the PMCID)
  * legacy flat JSON/JSONL article records (``pmcid`` + text fields), kept for small fixtures; treated like PMC records

Passages follow the SPARK SOP citation rule and are tagged at ingest:
  * ``source='abstract'``  -> excerpt comes from the PubMed record (or an abstract)      -> cite ``PMID: <id>``
  * ``source='fulltext'``  -> excerpt comes from the PMC full text (Challenge corpus)     -> cite ``PMCID: PMC<id>``
Section boundaries are preserved (structured-abstract labels, JATS ``sec/title`` paths), one passage per paragraph.

Build-time only. Task runners load the prebuilt SQLite file.
"""
from __future__ import annotations

import gzip
import json
import re
import sqlite3
import tarfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence
from urllib.parse import urlsplit  # string parsing only: used to strip "?md5=..." from the sidecar's s3:// URLs

from common.logging_utils import get_logger

logger = get_logger("pubmed.ingest")

PREPRINT_PUBTYPE_UI = "D000076942"
WINDOW_START = (1959, 1, 1)
WINDOW_END = (2026, 7, 31)
# Journal-name markers used only for records without PubMed publication types (legacy / PMC JSON).
PREPRINT_MARKERS = ("biorxiv", "medrxiv", "arxiv", "chemrxiv", "ssrn", "research square", "preprint")
MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_PMC_NAME_RE = re.compile(r"^(PMC\d+)(?:\.(\d+))?", re.IGNORECASE)
_SKIP_FILE_NAMES = {"challenge_pmcids.txt", "readme.txt"}


# --------------------------------------------------------------------------- #
# Allowlist, dates, schema
# --------------------------------------------------------------------------- #
def load_allowed_pmcids(pmcids_path: str | Path) -> set[str]:
    """Load the Challenge PMCID allowlist (Challenge_PMCIDs.txt)."""
    path = Path(pmcids_path)
    if not path.exists():
        raise FileNotFoundError(f"Challenge_PMCIDs.txt not found at {path}")
    allowed: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            token = line.strip().split()[0] if line.strip() else ""
            if not token or token.startswith("#"):
                continue
            allowed.add(_normalize_pmcid(token))
    return allowed


def date_in_window(year: int | None, month: int | None = None, day: int | None = None) -> bool:
    """
    True when the (possibly partial) date can fall inside [1959-01-01, 2026-07-31].
    A year-only 2026 is kept; 2026-08 is not; 1958-12 is not. No year -> False.
    """
    if year is None:
        return False
    lo = (year, month or 1, day or 1)
    hi = (year, month or 12, day or 31)
    return hi >= WINDOW_START and lo <= WINDOW_END


def init_pubmed_sqlite(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;
        PRAGMA temp_store = MEMORY;
        CREATE TABLE IF NOT EXISTS articles (
            doc_id TEXT PRIMARY KEY,          -- 'pmid:<n>' or 'pmc:PMC<n>' when the document has no PMID
            pmid TEXT,
            pmcid TEXT,                       -- only PMCIDs that are in Challenge_PMCIDs.txt
            pub_year INTEGER,
            pub_month INTEGER,
            pub_type TEXT,
            journal TEXT,
            title TEXT,
            abstract TEXT,                    -- joined abstract passages
            mesh_terms TEXT,
            methods TEXT,                     -- joined full-text passages under Methods-like sections
            results TEXT,                     -- joined full-text passages under Results-like sections
            has_fulltext INTEGER DEFAULT 0,
            license TEXT,                     -- license text found in the JATS XML, when there is one
            article_version INTEGER,          -- PMC article version (the N in PMC<id>.N)
            -- PMC Open Access S3 sidecar (<PMCID>.<ver>.json) metadata; NULL when unknown or not a PMC article
            doi TEXT,
            mid TEXT,                         -- NIH manuscript id (null for most articles)
            citation TEXT,
            is_pmc_openaccess INTEGER,        -- 0 / 1 / NULL
            is_manuscript INTEGER,
            is_historical_ocr INTEGER,
            is_retracted INTEGER,             -- recorded, not filtered: retracted articles stay indexed and are counted
            license_code TEXT                 -- e.g. 'CC BY'
        );
        CREATE INDEX IF NOT EXISTS idx_articles_pmid ON articles(pmid);
        CREATE INDEX IF NOT EXISTS idx_articles_pmcid ON articles(pmcid);
        CREATE TABLE IF NOT EXISTS passages (
            passage_id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id TEXT NOT NULL,
            source TEXT NOT NULL,             -- 'abstract' (cite PMID) | 'fulltext' (cite PMCID)
            origin TEXT NOT NULL,             -- 'pubmed' | 'pmc'
            section TEXT,
            ord INTEGER,
            text TEXT NOT NULL,
            record_id TEXT NOT NULL           -- exact citation string: 'PMID: 123' | 'PMCID: PMC123'
        );
        CREATE INDEX IF NOT EXISTS idx_passages_doc ON passages(doc_id, source, ord);
        -- NOTE: FTS5 bm25() weights count every declared column, UNINDEXED ones included.
        CREATE VIRTUAL TABLE IF NOT EXISTS fts_articles USING fts5(
            doc_id UNINDEXED,
            pmid UNINDEXED,
            pmcid UNINDEXED,
            title,
            abstract,
            mesh_terms,
            results,
            methods
        );
        CREATE TABLE IF NOT EXISTS ingest_flags (
            kind TEXT,
            accession TEXT,
            reason TEXT
        );
        """
    )
    return conn


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def build_pubmed_index(
    snapshot_path: str | Path | Sequence[str | Path],
    pmcids_path: str | Path,
    db_path: str | Path,
    on_progress: Callable[[str], None] | None = None,
    progress_every: int = 50_000,
    heartbeat_s: float = 10.0,
) -> dict[str, int]:
    """
    Streaming ingestion of PubMed baseline + PMC articles (see module docstring for the rules). Only base tables are
    written during the stream (primary-key INSERT OR REPLACE); the FTS5 table is filled once at the end. Commits and a
    progress line every `progress_every` indexed documents, plus a heartbeat every `heartbeat_s` seconds.
    """
    t0 = time.monotonic()
    say = on_progress or (lambda line: logger.info(line))
    allowed = load_allowed_pmcids(pmcids_path)
    sources = [Path(p) for p in ([snapshot_path] if isinstance(snapshot_path, (str, Path)) else snapshot_path)]
    conn = init_pubmed_sqlite(db_path)
    cur = conn.cursor()
    counts = {
        "scanned": 0, "indexed": 0, "skipped": 0,
        "pubmed_citations": 0, "pmc_fulltext": 0, "abstract_without_pmid": 0,
        "skipped_not_in_challenge": 0, "skipped_preprint": 0, "skipped_out_of_window": 0,
        "skipped_no_date": 0, "skipped_no_id": 0, "skipped_no_body": 0, "multiple_pmc_versions": 0, "pmc_retracted": 0,
    }
    blocked_pmcids: set[str] = set()  # PMCIDs whose PubMed citation was rejected (preprint / out of window)
    last_report = time.monotonic()

    def report(kind: str) -> None:
        nonlocal last_report
        last_report = time.monotonic()
        say(f"[pubmed] {kind}: scanned={counts['scanned']:,} indexed={counts['indexed']:,} skipped={counts['skipped']:,} "
            f"elapsed={last_report - t0:.0f}s")

    for rec in _stream_records(sources, allowed):
        counts["scanned"] += 1
        if time.monotonic() - last_report >= heartbeat_s:
            report("heartbeat")
        reason = rec.get("reason") if rec["kind"] == "skipped" else _reject_reason(rec, allowed, blocked_pmcids)
        if reason:
            counts["skipped"] += 1
            counts[f"skipped_{reason}"] = counts.get(f"skipped_{reason}", 0) + 1
            if rec["kind"] == "pubmed" and reason in {"preprint", "out_of_window"} and rec.get("pmcid") in allowed:
                blocked_pmcids.add(rec["pmcid"])
                _delete_document(cur, rec.get("pmid"), rec["pmcid"])
            continue
        _upsert_document(cur, rec, allowed, counts)
        counts["indexed"] += 1
        if counts["indexed"] % progress_every == 0:
            conn.commit()
            report("progress")
    conn.commit()
    report("stream finished")
    t1 = time.monotonic()
    _populate_fts(conn)
    say(f"[pubmed] filled the search index (bulk, once) in {time.monotonic() - t1:.0f}s")
    conn.commit()
    conn.close()
    logger.info("PubMed/PMC ingestion complete: %s", counts)
    return counts


def _reject_reason(rec: dict[str, Any], allowed: set[str], blocked_pmcids: set[str]) -> str | None:
    kind = rec["kind"]
    if kind == "pubmed":
        if not rec.get("pmid"):
            return "no_id"
        if any(ui == PREPRINT_PUBTYPE_UI or name.lower() == "preprint" for ui, name in rec["pub_types"]):
            return "preprint"
        if rec.get("year") is None:
            return "no_date"
        if not date_in_window(rec["year"], rec.get("month"), rec.get("day")):
            return "out_of_window"
        return None
    # PMC / legacy article records: strictly the Challenge corpus
    pmcid = rec.get("pmcid") or ""
    if not pmcid or pmcid not in allowed:
        return "not_in_challenge"
    if pmcid in blocked_pmcids:
        return "out_of_window"
    names = " ".join([rec.get("journal", ""), *(name for _, name in rec.get("pub_types", []))]).lower()
    if any(marker in names for marker in PREPRINT_MARKERS):
        return "preprint"
    if rec.get("year") is not None and not date_in_window(rec["year"], rec.get("month"), rec.get("day")):
        return "out_of_window"
    return None


def _delete_document(cur: sqlite3.Cursor, pmid: str | None, pmcid: str | None) -> None:
    row = None
    if pmid:
        row = cur.execute("SELECT doc_id FROM articles WHERE pmid = ?", (pmid,)).fetchone()
    if row is None and pmcid:
        row = cur.execute("SELECT doc_id FROM articles WHERE pmcid = ?", (pmcid,)).fetchone()
    if row is not None:
        for table in ("passages", "articles"):
            cur.execute(f"DELETE FROM {table} WHERE doc_id = ?", (row["doc_id"],))


def _upsert_document(cur: sqlite3.Cursor, rec: dict[str, Any], allowed: set[str], counts: dict[str, int]) -> None:
    kind = rec["kind"]
    pmid = rec.get("pmid") or None
    pmcid = rec.get("pmcid") or None
    if kind == "pubmed" and pmcid and pmcid not in allowed:
        pmcid = None  # never expose a PMCID outside the Challenge corpus
    row = cur.execute("SELECT * FROM articles WHERE pmid = ?", (pmid,)).fetchone() if pmid else None
    if row is None and pmcid:
        row = cur.execute("SELECT * FROM articles WHERE pmcid = ?", (pmcid,)).fetchone()
    cur_doc: dict[str, Any] = dict(row) if row is not None else {}
    doc_id = cur_doc.get("doc_id") or (f"pmid:{pmid}" if pmid else f"pmc:{pmcid}")

    def pick(field: str, new: Any) -> Any:
        """PubMed is authoritative for bibliographic fields; PMC/legacy only fill gaps."""
        old = cur_doc.get(field)
        if kind == "pubmed":
            return new if new not in (None, "") else old
        return old if old not in (None, "") else new

    pub_type = "; ".join(name for _, name in rec.get("pub_types", []) if name)
    mesh = ", ".join(rec.get("mesh", []))
    if kind == "pmc" and pmcid:
        ver_row = cur_doc.get("article_version")
        if ver_row and rec.get("version") and str(ver_row) != str(rec["version"]):
            counts["multiple_pmc_versions"] += 1
            cur.execute("INSERT INTO ingest_flags VALUES (?, ?, ?)", ("pmc", pmcid, f"versions {ver_row} and {rec['version']} seen; kept first"))
            if _version_key(rec["version"]) > _version_key(ver_row):
                return  # keep the lowest version (higher ones can be author manuscripts)
    fields = {
        "doc_id": doc_id,
        "pmid": pick("pmid", pmid),
        "pmcid": pick("pmcid", pmcid),
        "pub_year": pick("pub_year", rec.get("year")),
        "pub_month": pick("pub_month", rec.get("month")),
        "pub_type": pick("pub_type", pub_type),
        "journal": pick("journal", rec.get("journal") or ""),
        "title": pick("title", rec.get("title") or ""),
        "mesh_terms": pick("mesh_terms", mesh),
        "license": pick("license", rec.get("license")),
        "article_version": pick("article_version", rec.get("version")),
        "doi": pick("doi", rec.get("doi")),
        "mid": pick("mid", rec.get("mid")),
        "citation": pick("citation", rec.get("citation")),
        "license_code": pick("license_code", rec.get("license_code")),
        **{flag: pick(flag, _bool_int(rec.get(flag))) for flag in SIDECAR_FLAGS},
    }
    if rec.get("is_retracted") is True and not cur_doc.get("is_retracted"):
        counts["pmc_retracted"] += 1
        cur.execute("INSERT INTO ingest_flags VALUES (?, ?, ?)", ("pmc", pmcid, "retracted (sidecar is_retracted=true); indexed and flagged"))
    # ---- passages: replace only the part this record is authoritative for
    if kind == "pubmed":
        cur.execute("DELETE FROM passages WHERE doc_id = ? AND source = 'abstract'", (doc_id,))
        _insert_passages(cur, doc_id, "abstract", "pubmed", rec.get("abstract_passages", []))
        counts["pubmed_citations"] += 1
    else:
        cur.execute("DELETE FROM passages WHERE doc_id = ? AND source = 'fulltext'", (doc_id,))
        _insert_passages(cur, doc_id, "fulltext", "pmc", rec.get("fulltext_passages", []))
        has_abstract = cur.execute("SELECT 1 FROM passages WHERE doc_id = ? AND source = 'abstract' LIMIT 1", (doc_id,)).fetchone()
        if not has_abstract:  # a PubMed abstract, when present, takes precedence
            _insert_passages(cur, doc_id, "abstract", "pmc", rec.get("abstract_passages", []))
        if rec.get("fulltext_passages"):
            counts["pmc_fulltext"] += 1
    # ---- citation strings (PMID for abstract text, PMCID for full text) and derived text columns
    abstract_id = f"PMID: {fields['pmid']}" if fields["pmid"] else (f"PMCID: {fields['pmcid']}" if fields["pmcid"] else None)
    if abstract_id and not fields["pmid"]:
        counts["abstract_without_pmid"] += 1
        cur.execute("INSERT INTO ingest_flags VALUES (?, ?, ?)", ("abstract", fields["pmcid"], "no PMID; abstract cited by PMCID"))
    if abstract_id:
        cur.execute("UPDATE passages SET record_id = ? WHERE doc_id = ? AND source = 'abstract'", (abstract_id, doc_id))
    if fields["pmcid"]:
        cur.execute("UPDATE passages SET record_id = ? WHERE doc_id = ? AND source = 'fulltext'", (f"PMCID: {fields['pmcid']}", doc_id))
    else:
        cur.execute("DELETE FROM passages WHERE doc_id = ? AND source = 'fulltext'", (doc_id,))  # cannot be cited
    rows = cur.execute("SELECT source, section, text FROM passages WHERE doc_id = ? ORDER BY source, ord", (doc_id,)).fetchall()
    abstract = " ".join(r["text"] for r in rows if r["source"] == "abstract")
    methods = " ".join(r["text"] for r in rows if r["source"] == "fulltext" and _section_bucket(r["section"]) == "methods")
    results = " ".join(r["text"] for r in rows if r["source"] == "fulltext" and _section_bucket(r["section"]) == "results")
    has_fulltext = int(any(r["source"] == "fulltext" for r in rows))
    cur.execute(
        "INSERT OR REPLACE INTO articles (doc_id, pmid, pmcid, pub_year, pub_month, pub_type, journal, title, abstract, "
        "mesh_terms, methods, results, has_fulltext, license, article_version, doi, mid, citation, is_pmc_openaccess, "
        "is_manuscript, is_historical_ocr, is_retracted, license_code) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (doc_id, fields["pmid"], fields["pmcid"], fields["pub_year"], fields["pub_month"], fields["pub_type"], fields["journal"],
         fields["title"], abstract, fields["mesh_terms"], methods, results, has_fulltext, fields["license"], fields["article_version"],
         fields["doi"], fields["mid"], fields["citation"], fields["is_pmc_openaccess"], fields["is_manuscript"],
         fields["is_historical_ocr"], fields["is_retracted"], fields["license_code"]),
    )
    # fts_articles is filled once at the end (see _populate_fts): per-row DELETE on an FTS5 table is a full scan.


def _populate_fts(conn: sqlite3.Connection) -> None:
    """Fill fts_articles in one bulk statement from the de-duplicated `articles` table (idempotent: cleared first)."""
    cur = conn.cursor()
    cur.execute("DELETE FROM fts_articles")
    cur.execute(
        "INSERT INTO fts_articles (doc_id, pmid, pmcid, title, abstract, mesh_terms, results, methods) "
        "SELECT doc_id, pmid, pmcid, title, abstract, mesh_terms, results, methods FROM articles"
    )


def _insert_passages(cur: sqlite3.Cursor, doc_id: str, source: str, origin: str, passages: Sequence[tuple[str, str]]) -> None:
    for ord_, (section, text) in enumerate(passages):
        if text.strip():
            cur.execute(
                "INSERT INTO passages (doc_id, source, origin, section, ord, text, record_id) VALUES (?, ?, ?, ?, ?, ?, '')",
                (doc_id, source, origin, section, ord_, text),
            )


def _version_key(v: Any) -> tuple[int, str]:
    s = str(v)
    return (int(s), s) if s.isdigit() else (10**9, s)


def _section_bucket(section: str | None) -> str | None:
    s = (section or "").lower()
    if re.search(r"method|material|experimental|procedure|design", s):
        return "methods"
    if re.search(r"result|finding", s):
        return "results"
    return None


# --------------------------------------------------------------------------- #
# Streaming
# --------------------------------------------------------------------------- #
def _stream_records(sources: Sequence[Path], allowed: set[str]) -> Iterator[dict[str, Any]]:
    for src in sources:
        if src.is_file():
            yield from _stream_single_file(src, allowed, meta_path=_sibling(src, ".json"))
        elif src.is_dir():
            yield from _stream_dir(src, allowed)
        else:
            raise FileNotFoundError(f"PubMed/PMC source not found at {src}")


def _stem(path: Path) -> str:
    name = path.name
    for suffix in (".xml.gz", ".jsonl.gz", ".tar.gz", ".xml", ".json", ".txt", ".jsonl"):
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def _sibling(path: Path, suffix: str) -> Path | None:
    cand = path.with_name(_stem(path) + suffix)
    return cand if cand != path and cand.is_file() else None


def _is_pmc_sidecar(raw: Any) -> bool:
    """The PMC Open Access S3 `<PMCID>.<ver>.json`: metadata only (identifiers, title, flags, license, file URLs), never text."""
    return isinstance(raw, dict) and "pmcid" in raw and any(k in raw for k in ("xml_url", "text_url", "is_pmc_openaccess", "license_code"))


def _sibling_body(json_path: Path, meta: dict[str, Any]) -> Path | None:
    """
    The article body that belongs to a sidecar: `<same stem>.xml` / `.xml.gz` (preferred), else `.txt`. The version is part
    of the stem, so this works for PMC<id>.2 and higher as well. Names taken from the sidecar's own `xml_url` / `text_url`
    (with any `?md5=...` query stripped) are a fallback for naming variants.
    """
    d, stem = json_path.parent, _stem(json_path)
    xml = [f"{stem}.xml", f"{stem}.xml.gz"]
    txt = [f"{stem}.txt"]
    for key, bucket in (("xml_url", xml), ("text_url", txt)):
        url = meta.get(key)
        base = Path(urlsplit(url).path).name if isinstance(url, str) and url else ""
        if base:
            bucket.append(base)
    for name in (*xml, *txt):
        if (d / name).is_file():
            return d / name
    return None


def _load_json_quietly(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _stream_dir(root: Path, allowed: set[str]) -> Iterator[dict[str, Any]]:
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name.lower() in _SKIP_FILE_NAMES:
            continue
        low = path.name.lower()
        has_xml = _sibling(path, ".xml") or _sibling(path, ".xml.gz")
        if low.endswith((".xml", ".xml.gz")):
            yield from _stream_single_file(path, allowed, meta_path=_sibling(path, ".json"))
        elif low.endswith(".txt"):
            if not has_xml:  # plain text is used only when no JATS XML exists for the article
                yield from _stream_single_file(path, allowed, meta_path=_sibling(path, ".json"))
        elif low.endswith(".json"):
            raw = _load_json_quietly(path)
            if _is_pmc_sidecar(raw):
                # Metadata only. It is read together with its body file; on its own it must never create a document.
                if _sibling_body(path, read_pmc_metadata(path)) is None:
                    yield _early_skip(path.name, allowed) or {"kind": "skipped", "reason": "no_body"}
            elif not (has_xml or _sibling(path, ".txt")):  # a flat legacy article record
                yield from _stream_single_file(path, allowed)
        elif low.endswith((".jsonl", ".jsonl.gz", ".tar.gz", ".tgz")):
            yield from _stream_single_file(path, allowed)


def _early_skip(name: str, allowed: set[str]) -> dict[str, Any] | None:
    """PMC S3 files are named PMC<id>.<version>.<ext>; skip non-Challenge articles before parsing them."""
    m = _PMC_NAME_RE.match(Path(name).name)
    if m and _normalize_pmcid(m.group(1)) not in allowed:
        return {"kind": "skipped", "reason": "not_in_challenge"}
    return None


def _stream_single_file(path: Path, allowed: set[str], meta_path: Path | None = None) -> Iterator[dict[str, Any]]:
    name = path.name.lower()
    meta = read_pmc_metadata(meta_path) if meta_path else {}
    if name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(path, mode="r|gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                mname = member.name.lower()
                if mname.endswith(".xml"):
                    skip = _early_skip(member.name, allowed)
                    if skip:
                        yield skip
                    else:
                        yield from _iter_xml_stream(extracted, {})
                elif mname.endswith(".jsonl"):
                    for line in extracted:
                        s = line.decode("utf-8", errors="replace").strip()
                        if s:
                            yield _legacy_record(json.loads(s))
                elif mname.endswith(".json"):
                    for item in _unwrap_json_payload(json.loads(extracted.read().decode("utf-8", errors="replace"))):
                        yield _legacy_record(item)
    elif name.endswith(".jsonl.gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.strip():
                    yield _legacy_record(json.loads(line))
    elif name.endswith(".jsonl"):
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.strip():
                    yield _legacy_record(json.loads(line))
    elif name.endswith(".json"):
        for item in _unwrap_json_payload(json.loads(path.read_text(encoding="utf-8"))):
            yield _legacy_record(item)
    elif name.endswith(".xml.gz") or name.endswith(".xml"):
        skip = _early_skip(path.name, allowed)
        if skip:
            yield skip
            return
        with (gzip.open(path, "rb") if name.endswith(".gz") else path.open("rb")) as f:
            yield from _iter_xml_stream(f, _with_name_version(meta, path))
    elif name.endswith(".txt"):
        skip = _early_skip(path.name, allowed)
        if skip:
            yield skip
            return
        yield parse_pmc_plain_text(path.read_text(encoding="utf-8", errors="replace"), _with_name_version(meta, path))


def _with_name_version(meta: dict[str, Any], path: Path) -> dict[str, Any]:
    """The PMCID in the file name is what the Challenge allowlist check used, so it is authoritative over the sidecar's."""
    m = _PMC_NAME_RE.match(path.name)
    out = dict(meta)
    if m:
        name_pmcid = _normalize_pmcid(m.group(1))
        if out.get("pmcid") and out["pmcid"] != name_pmcid:
            logger.warning("%s: sidecar pmcid %s differs from the file name; using %s", path.name, out["pmcid"], name_pmcid)
        out["pmcid"] = name_pmcid
        if out.get("version") is None and m.group(2):
            out["version"] = int(m.group(2))
    return out


def _unwrap_json_payload(payload: Any) -> Iterator[dict[str, Any]]:
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                yield item
    elif isinstance(payload, dict):
        if isinstance(payload.get("articles"), list):
            for item in payload["articles"]:
                if isinstance(item, dict):
                    yield item
        else:
            yield payload


# --------------------------------------------------------------------------- #
# Record parsers
# --------------------------------------------------------------------------- #
def _local(tag: Any) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _text(el: ET.Element | None) -> str:
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def _iter_xml_stream(stream: Any, meta: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Constant-memory iterparse over a PubMed baseline file or a PMC JATS article."""
    root: ET.Element | None = None
    for event, elem in ET.iterparse(stream, events=("start", "end")):
        if event == "start":
            if root is None:
                root = elem
            continue
        tag = _local(elem.tag)
        if tag == "PubmedArticle":
            rec = parse_pubmed_article(elem)
            elem.clear()
            if root is not None and root is not elem:
                root.clear()
            if rec:
                yield rec
        elif tag == "article":
            rec = parse_jats_article(elem, meta)
            elem.clear()
            if rec:
                yield rec


def _parse_date_el(el: ET.Element | None) -> tuple[int | None, int | None, int | None]:
    if el is None:
        return None, None, None
    year = _parse_year(_text(el.find("Year")) or _text(el.find("year")))
    month = _parse_month(_text(el.find("Month")) or _text(el.find("month")))
    day_txt = _text(el.find("Day")) or _text(el.find("day"))
    day = int(day_txt) if day_txt.isdigit() and 1 <= int(day_txt) <= 31 else None
    if year is None:  # <MedlineDate>1998 Dec-1999 Jan</MedlineDate>
        medline = _text(el.find("MedlineDate"))
        year = _parse_year(medline)
        month = _parse_month(medline[4:] if year else medline)
    return year, month, day


def parse_pubmed_article(elem: ET.Element) -> dict[str, Any] | None:
    """One ``PubmedArticle`` -> normalized record. Structured-abstract labels become section names."""
    mc = elem.find("MedlineCitation")
    if mc is None:
        return None
    art = mc.find("Article")
    if art is None:
        return None
    year, month, day = _parse_date_el(art.find("Journal/JournalIssue/PubDate"))
    if year is None:
        year, month, day = _parse_date_el(art.find("ArticleDate"))
    abstract_passages: list[tuple[str, str]] = []
    for at in art.findall("Abstract/AbstractText"):
        text = _text(at)
        if text:
            abstract_passages.append(((at.get("Label") or "Abstract").strip() or "Abstract", text))
    pmcid = ""
    for aid in elem.findall("PubmedData/ArticleIdList/ArticleId"):
        if (aid.get("IdType") or "").lower() == "pmc":
            pmcid = _normalize_pmcid(_text(aid))
    return {
        "kind": "pubmed",
        "pmid": _text(mc.find("PMID")),
        "pmcid": pmcid,
        "title": _text(art.find("ArticleTitle")),
        "journal": _text(art.find("Journal/Title")),
        "year": year, "month": month, "day": day,
        "pub_types": [((pt.get("UI") or "").strip(), _text(pt)) for pt in art.findall("PublicationTypeList/PublicationType")],
        "mesh": [_text(d) for d in mc.findall("MeshHeadingList/MeshHeading/DescriptorName") if _text(d)],
        "abstract_passages": abstract_passages,
        "fulltext_passages": [],
    }


# Only sec / p / these wrappers are read, so tables, figures, captions and reference lists are never passages.
_JATS_DESCEND = {"list", "list-item", "boxed-text", "disp-quote", "statement", "def-list", "def-item", "def"}


def _walk_jats(node: ET.Element, path: list[str], out: list[tuple[str, str]], default: str) -> None:
    """One passage per paragraph; section = '>'-joined titles of the enclosing <sec>s."""
    for child in node:
        tag = _local(child.tag)
        if tag == "sec":
            title = _text(child.find("title"))
            _walk_jats(child, path + ([title] if title else []), out, default)
        elif tag == "p":
            text = _text(child)
            if text:
                out.append((" > ".join(path) or default, text))
        elif tag in _JATS_DESCEND:
            _walk_jats(child, path, out, default)


def parse_jats_article(elem: ET.Element, meta: dict[str, Any] | None = None) -> dict[str, Any] | None:
    meta = meta or {}
    front = elem.find("front")
    am = front.find("article-meta") if front is not None else None
    if am is None:
        return None
    pmcid = pmid = ""
    uid = ""
    for aid in am.findall("article-id"):
        kind, val = (aid.get("pub-id-type") or "").lower(), _text(aid)
        if kind in {"pmcid", "pmc"} and val:
            pmcid = _normalize_pmcid(val)
        elif kind == "pmc-uid" and val:
            uid = val
        elif kind == "pmid" and val:
            pmid = val
    pmcid = pmcid or (_normalize_pmcid(uid) if uid else "") or meta.get("pmcid") or ""
    year = month = day = None
    for pd in am.findall("pub-date"):
        y, m, d = _parse_date_el(pd)
        if y is not None and (year is None or (pd.get("pub-type") or pd.get("date-type") or "") in {"epub", "pub", "collection", "ppub"}):
            year, month, day = y, m, d
    abstract_passages: list[tuple[str, str]] = []
    for ab in am.findall("abstract"):
        if (ab.get("abstract-type") or "").lower() in {"graphical", "teaser", "toc", "short"}:
            continue
        _walk_jats(ab, [], abstract_passages, "Abstract")  # structured abstracts keep their <sec><title> labels
    fulltext: list[tuple[str, str]] = []
    body = elem.find("body")
    if body is not None:
        _walk_jats(body, [], fulltext, "Body")
    lic = am.find("permissions/license")
    license_ = ""
    if lic is not None:
        license_ = lic.get("license-type") or lic.get("{http://www.w3.org/1999/xlink}href") or _text(lic)[:200]
    return {
        "kind": "pmc",
        "pmid": pmid or meta.get("pmid") or "",  # the sidecar's pmid is None when null: never the string "None"
        "pmcid": pmcid,
        "title": meta.get("title") or _text(am.find("title-group/article-title")),  # the sidecar title is kept verbatim
        "journal": _text(front.find("journal-meta/journal-title-group/journal-title")) or _text(front.find("journal-meta/journal-title")),
        "year": year, "month": month, "day": day,
        "pub_types": [("", elem.get("article-type") or "")] if elem.get("article-type") else [],
        "mesh": [],
        "abstract_passages": abstract_passages,
        "fulltext_passages": fulltext,
        "license": license_ or None,  # license text from the JATS; the sidecar's license_code is stored separately
        "version": meta.get("version"),
        **_sidecar_fields(meta),
    }


_HEADING_RE = re.compile(r"^[A-Z][A-Za-z0-9 ,&/()'-]{1,79}$")


def parse_pmc_plain_text(text: str, meta: dict[str, Any]) -> dict[str, Any]:
    """
    PMC ``.txt`` (extracted from the JATS). Blocks are paragraphs; a short single-line block with no final
    period that precedes more text is a section heading. Used only when no JATS XML is available.
    """
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    title = meta.get("title") or ""  # verbatim from the sidecar when there is one
    if blocks and "\n" not in blocks[0] and not blocks[0].endswith("."):  # a leading one-line block is the title, not a passage
        title = title or blocks[0]
        blocks = blocks[1:]
    section = "Body"
    abstract: list[tuple[str, str]] = []
    fulltext: list[tuple[str, str]] = []
    for i, block in enumerate(blocks):
        single = "\n" not in block
        if single and _HEADING_RE.match(block) and not block.endswith(".") and i + 1 < len(blocks):
            section = block
            continue
        passage = " ".join(block.split())
        (abstract if section.lower().startswith("abstract") else fulltext).append((section, passage))
    return {
        "kind": "pmc",
        "pmid": meta.get("pmid") or "",
        "pmcid": meta.get("pmcid") or "",
        "title": title,
        "journal": "",
        "year": None, "month": None, "day": None,
        "pub_types": [],
        "mesh": [],
        "abstract_passages": abstract,
        "fulltext_passages": fulltext,
        "license": None,
        "version": meta.get("version"),
        **_sidecar_fields(meta),
    }


SIDECAR_FLAGS = ("is_pmc_openaccess", "is_manuscript", "is_historical_ocr", "is_retracted")


def _as_int(v: Any) -> int | None:
    """int for an int (never a bool) or a digit string; anything else is unknown, not guessed."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v.strip().isdigit():
        return int(v.strip())
    return None


def _verbatim(v: Any) -> str | None:
    """A non-blank string exactly as given (no strip, no whitespace collapsing); anything else is None."""
    return v if isinstance(v, str) and v.strip() else None


def _bool_int(v: Any) -> int | None:
    return int(v) if isinstance(v, bool) else None


def read_pmc_metadata(path: Path | None) -> dict[str, Any]:
    """
    Reader for the PMC Open Access S3 sidecar `<PMCID>.<ver>.json`. The sidecar is METADATA ONLY: it has no abstract and no
    body (those are in the sibling .xml / .txt). Real example (PMC176545.1.json), with its key types:

        pmcid "PMC176545", version 1 (int), pmid 12929205 (int, may be null), doi, mid (usually null), title, citation,
        is_pmc_openaccess / is_manuscript / is_historical_ocr / is_retracted (bool), license_code "CC BY",
        pdf_url / text_url / xml_url (s3 URLs ending in ?md5=...), media_urls [...]

    Returns pmcid (normalised), version (int), pmid (str, or None when null), doi, mid, title (verbatim), citation,
    license_code, the four flags (bool, or None when absent / not a bool) and the text / xml URLs. {} for a missing file,
    invalid JSON or a non-object.
    """
    if path is None or not path.is_file():
        return {}
    raw = _load_json_quietly(path)
    if not isinstance(raw, dict):
        if raw is None:
            logger.warning("Unreadable PMC metadata JSON skipped: %s", path)
        return {}
    pmcid_raw = raw.get("pmcid")
    pmid = _as_int(raw.get("pmid"))
    out: dict[str, Any] = {
        "pmcid": _normalize_pmcid(pmcid_raw) if isinstance(pmcid_raw, (str, int)) and not isinstance(pmcid_raw, bool) and str(pmcid_raw).strip() else None,
        "version": _as_int(raw.get("version")),
        "pmid": str(pmid) if pmid is not None else None,
        "doi": _verbatim(raw.get("doi")),
        "mid": _verbatim(raw.get("mid")),
        "title": _verbatim(raw.get("title")),
        "citation": _verbatim(raw.get("citation")),
        "license_code": _verbatim(raw.get("license_code")),
        "text_url": _verbatim(raw.get("text_url")),
        "xml_url": _verbatim(raw.get("xml_url")),
    }
    for flag in SIDECAR_FLAGS:
        out[flag] = raw[flag] if isinstance(raw.get(flag), bool) else None
    return out


def _sidecar_fields(meta: dict[str, Any]) -> dict[str, Any]:
    """The sidecar values carried on a normalized record (None when there is no sidecar)."""
    return {
        "doi": meta.get("doi"), "mid": meta.get("mid"), "citation": meta.get("citation"),
        "license_code": meta.get("license_code"), **{flag: meta.get(flag) for flag in SIDECAR_FLAGS},
    }


def _legacy_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Flat article record (pmcid + abstract/methods/results text) -> normalized PMC-style record."""
    pmcid = _normalize_pmcid(rec.get("pmcid") or rec.get("pmc_id") or "")
    date = rec.get("pub_date")
    mesh_raw = rec.get("mesh_terms") or rec.get("mesh") or []
    abstract = str(rec.get("abstract") or "").strip()
    fulltext = [(label, str(rec[key]).strip()) for key, label in (("methods", "Methods"), ("results", "Results")) if str(rec.get(key) or "").strip()]
    pub_type = str(rec.get("pub_type") or rec.get("publication_type") or "Journal Article")
    return {
        "kind": "legacy",
        "pmid": str(rec.get("pmid") or "").strip(),
        "pmcid": pmcid,
        "title": str(rec.get("title") or ""),
        "journal": str(rec.get("journal") or ""),
        "year": _parse_year(rec.get("pub_year") or rec.get("year") or date),
        "month": _parse_month(rec.get("pub_month") or rec.get("month") or date),
        "day": None,
        "pub_types": [("", pub_type)],
        "mesh": mesh_raw if isinstance(mesh_raw, list) else [str(mesh_raw)],
        "abstract_passages": [("Abstract", abstract)] if abstract else [],
        "fulltext_passages": fulltext,
        "license": None,
        "version": None,
    }


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _normalize_pmcid(val: Any) -> str:
    s = str(val or "").strip().upper()
    if not s:
        return ""
    return s if s.startswith("PMC") else f"PMC{s}"


def _parse_year(val: Any) -> int | None:
    if val is None:
        return None
    m = re.search(r"(?<!\d)(1[89]\d{2}|20\d{2})(?!\d)", str(val))
    return int(m.group(1)) if m else None


def _parse_month(val: Any) -> int | None:
    if val is None:
        return None
    s = str(val).strip().lower()
    if not s:
        return None
    if s.isdigit():
        m = int(s)
        return m if 1 <= m <= 12 else None
    named = [(mm.start(), num) for abbr, num in MONTH_MAP.items() for mm in re.finditer(rf"\b{abbr}", s)]
    if named:
        return min(named)[1]  # earliest month named: "1998 Dec-1999 Jan" -> December
    m = re.search(r"(?:19|20)\d{2}[-/](\d{1,2})", s)
    if m:
        num = int(m.group(1))
        return num if 1 <= num <= 12 else None
    return None
