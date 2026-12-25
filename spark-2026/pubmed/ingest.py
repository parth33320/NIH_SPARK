from __future__ import annotations

import gzip
import json
import re
import sqlite3
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Iterator

from common.logging_utils import get_logger

logger = get_logger("pubmed.ingest")

PREPRINT_MARKERS = (
    "biorxiv",
    "medrxiv",
    "arxiv",
    "chemrxiv",
    "ssrn",
    "research square",
    "preprint",
)

MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def load_allowed_pmcids(pmcids_path: str | Path) -> set[str]:
    """Load CC-BY allowlisted PMCIDs from Challenge_PMCIDs.txt."""
    path = Path(pmcids_path)
    if not path.exists():
        raise FileNotFoundError(f"Challenge_PMCIDs.txt not found at {path}")
    allowed: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            token = line.strip().split()[0] if line.strip() else ""
            if not token or token.startswith("#"):
                continue
            norm = token.upper()
            if not norm.startswith("PMC"):
                norm = f"PMC{norm}"
            allowed.add(norm)
    return allowed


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
            pmcid TEXT PRIMARY KEY,
            pmid TEXT,
            pub_year INTEGER,
            pub_month INTEGER,
            pub_type TEXT,
            journal TEXT,
            title TEXT,
            abstract TEXT,
            mesh_terms TEXT,
            methods TEXT,
            results TEXT,
            body_text TEXT
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS fts_articles USING fts5(
            pmcid UNINDEXED,
            pmid UNINDEXED,
            title,
            abstract,
            mesh_terms,
            results,
            methods
        );
        """
    )
    return conn


def is_valid_frozen_record(rec: dict[str, Any], allowed_pmcids: set[str]) -> bool:
    """Enforce Challenge_PMCIDs.txt, 1959-July 2026 date cutoff, and preprint exclusion."""
    pmcid = _normalize_pmcid(rec.get("pmcid") or rec.get("pmc_id") or "")
    if not pmcid or pmcid not in allowed_pmcids:
        return False

    pub_type = str(rec.get("pub_type") or rec.get("publication_type") or "").lower()
    journal = str(rec.get("journal") or "").lower()
    if any(marker in pub_type or marker in journal for marker in PREPRINT_MARKERS):
        return False

    year = _parse_year(rec.get("pub_year") or rec.get("year") or rec.get("pub_date"))
    month = _parse_month(rec.get("pub_month") or rec.get("month") or rec.get("pub_date"))
    if year is not None:
        if year < 1959 or year > 2026:
            return False
        if year == 2026 and month is not None and month > 7:
            return False

    return True


def build_pubmed_index(
    snapshot_path: str | Path,
    pmcids_path: str | Path,
    db_path: str | Path,
) -> dict[str, int]:
    """Memory-bounded streaming ingestion of frozen PubMed/PMC snapshot filtered by Challenge_PMCIDs.txt."""
    allowed_pmcids = load_allowed_pmcids(pmcids_path)
    conn = init_pubmed_sqlite(db_path)
    cur = conn.cursor()

    counts = {"scanned": 0, "indexed": 0, "skipped": 0}
    for rec in _stream_pubmed_records(Path(snapshot_path)):
        counts["scanned"] += 1
        if not is_valid_frozen_record(rec, allowed_pmcids):
            counts["skipped"] += 1
            continue

        pmcid = _normalize_pmcid(rec.get("pmcid") or rec.get("pmc_id") or "")
        pmid = str(rec.get("pmid") or "").strip()
        year = _parse_year(rec.get("pub_year") or rec.get("year") or rec.get("pub_date")) or 0
        month = _parse_month(rec.get("pub_month") or rec.get("month") or rec.get("pub_date")) or 1
        pub_type = str(rec.get("pub_type") or "Journal Article")
        journal = str(rec.get("journal") or "")
        title = str(rec.get("title") or "")
        abstract = str(rec.get("abstract") or "")
        mesh_raw = rec.get("mesh_terms") or rec.get("mesh") or []
        mesh_str = ", ".join(mesh_raw) if isinstance(mesh_raw, list) else str(mesh_raw)
        methods = str(rec.get("methods") or "")
        results = str(rec.get("results") or "")
        body = str(rec.get("body_text") or f"{abstract}\n{methods}\n{results}").strip()

        cur.execute(
            "INSERT OR REPLACE INTO articles VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (pmcid, pmid, year, month, pub_type, journal, title, abstract, mesh_str, methods, results, body),
        )
        cur.execute("DELETE FROM fts_articles WHERE pmcid = ?", (pmcid,))
        cur.execute(
            "INSERT INTO fts_articles (pmcid, pmid, title, abstract, mesh_terms, results, methods) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (pmcid, pmid, title, abstract, mesh_str, results, methods),
        )
        counts["indexed"] += 1

    conn.commit()
    conn.close()
    logger.info("PubMed/PMC ingestion complete: %s", counts)
    return counts


def _stream_pubmed_records(src: Path) -> Iterator[dict[str, Any]]:
    if src.is_file():
        yield from _stream_single_file(src)
    elif src.is_dir():
        for file_path in sorted(src.rglob("*")):
            if file_path.is_file() and file_path.name != "Challenge_PMCIDs.txt":
                yield from _stream_single_file(file_path)
    else:
        raise FileNotFoundError(f"PubMed snapshot source not found at {src}")


def _stream_single_file(path: Path) -> Iterator[dict[str, Any]]:
    name = path.name.lower()
    if name.endswith(".tar.gz") or name.endswith(".tgz"):
        with tarfile.open(path, mode="r|gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                mname = member.name.lower()
                if mname.endswith(".jsonl"):
                    for line in extracted:
                        s = line.decode("utf-8", errors="replace").strip()
                        if s:
                            yield json.loads(s)
                elif mname.endswith(".json"):
                    payload = json.loads(extracted.read().decode("utf-8", errors="replace"))
                    yield from _unwrap_json_payload(payload)
                elif mname.endswith(".xml"):
                    yield from _iter_xml_stream(extracted)
    elif name.endswith(".jsonl.gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    elif name.endswith(".jsonl"):
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    elif name.endswith(".json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        yield from _unwrap_json_payload(payload)
    elif name.endswith(".xml.gz"):
        with gzip.open(path, "rb") as f:
            yield from _iter_xml_stream(f)
    elif name.endswith(".xml"):
        with path.open("rb") as f:
            yield from _iter_xml_stream(f)


def _unwrap_json_payload(payload: Any) -> Iterator[dict[str, Any]]:
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                yield item
    elif isinstance(payload, dict):
        if "articles" in payload and isinstance(payload["articles"], list):
            for item in payload["articles"]:
                if isinstance(item, dict):
                    yield item
        else:
            yield payload


def _iter_xml_stream(stream: Any) -> Iterator[dict[str, Any]]:
    """Streaming JATS/PMC XML parser using iterparse + elem.clear() for constant RAM."""
    context = ET.iterparse(stream, events=("end",))
    for _, elem in context:
        tag = elem.tag.split("}")[-1]
        if tag == "article":
            rec = _parse_jats_article(elem)
            elem.clear()
            if rec:
                yield rec


def _parse_jats_article(elem: ET.Element) -> dict[str, Any]:
    pmcid = ""
    pmid = ""
    for aid in elem.findall(".//article-id"):
        id_type = aid.attrib.get("pub-id-type", "")
        text = (aid.text or "").strip()
        if id_type in {"pmc", "pmcid"} and text:
            pmcid = text
        elif id_type == "pmid" and text:
            pmid = text

    title_el = elem.find(".//article-title")
    title = "".join(title_el.itertext()).strip() if title_el is not None else ""

    abstract_el = elem.find(".//abstract")
    abstract = " ".join("".join(abstract_el.itertext()).split()) if abstract_el is not None else ""

    journal_el = elem.find(".//journal-title")
    journal = "".join(journal_el.itertext()).strip() if journal_el is not None else ""

    year_el = elem.find(".//pub-date/year")
    month_el = elem.find(".//pub-date/month")
    pub_year = (year_el.text or "").strip() if year_el is not None else ""
    pub_month = (month_el.text or "").strip() if month_el is not None else ""

    methods_parts: list[str] = []
    results_parts: list[str] = []
    for sec in elem.findall(".//body//sec"):
        sec_title_el = sec.find("title")
        sec_title = ("".join(sec_title_el.itertext()) if sec_title_el is not None else "").lower()
        sec_text = " ".join("".join(sec.itertext()).split())
        if "method" in sec_title or "material" in sec_title:
            methods_parts.append(sec_text)
        elif "result" in sec_title or "finding" in sec_title:
            results_parts.append(sec_text)

    return {
        "pmcid": pmcid,
        "pmid": pmid,
        "pub_year": pub_year,
        "pub_month": pub_month,
        "pub_type": elem.attrib.get("article-type", "research-article"),
        "journal": journal,
        "title": title,
        "abstract": abstract,
        "methods": " ".join(methods_parts),
        "results": " ".join(results_parts),
    }


def _normalize_pmcid(val: Any) -> str:
    s = str(val or "").strip().upper()
    if not s:
        return ""
    return s if s.startswith("PMC") else f"PMC{s}"


def _parse_year(val: Any) -> int | None:
    if val is None:
        return None
    m = re.search(r"(19\d{2}|20\d{2})", str(val))
    return int(m.group(1)) if m else None


def _parse_month(val: Any) -> int | None:
    if val is None:
        return None
    s = str(val).strip().lower()
    if s.isdigit():
        m = int(s)
        return m if 1 <= m <= 12 else None
    for abbr, num in MONTH_MAP.items():
        if abbr in s:
            return num
    m = re.search(r"(?:19|20)\d{2}[-/](\d{1,2})", s)
    if m:
        num = int(m.group(1))
        return num if 1 <= num <= 12 else None
    return None
