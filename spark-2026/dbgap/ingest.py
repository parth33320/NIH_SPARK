from __future__ import annotations

import json
import re
import sqlite3
import tarfile
from pathlib import Path
from typing import Any, Iterator

from common.logging_utils import get_logger

logger = get_logger("dbgap.ingest")

ACCESSION_RE = re.compile(r"(phs\d+|pht\d+|phv\d+|phg\d+|phd\d+)", re.IGNORECASE)


def init_dbgap_sqlite(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;
        PRAGMA temp_store = MEMORY;

        CREATE TABLE IF NOT EXISTS studies (
            phs TEXT PRIMARY KEY,
            title TEXT,
            description TEXT,
            consent_codes TEXT,
            modalities TEXT,
            raw_json TEXT
        );

        CREATE TABLE IF NOT EXISTS tables_meta (
            pht TEXT PRIMARY KEY,
            phs TEXT,
            name TEXT,
            description TEXT,
            raw_json TEXT
        );

        CREATE TABLE IF NOT EXISTS variables (
            phv TEXT PRIMARY KEY,
            pht TEXT,
            phs TEXT,
            name TEXT,
            description TEXT,
            units TEXT,
            data_type TEXT,
            min_val REAL,
            max_val REAL,
            value_codes TEXT,
            synthesized_text TEXT
        );

        CREATE TABLE IF NOT EXISTS documents (
            doc_id TEXT PRIMARY KEY,
            phs TEXT,
            doc_type TEXT,
            text_content TEXT
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS fts_studies USING fts5(
            phs UNINDEXED,
            content
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS fts_variables USING fts5(
            phv UNINDEXED,
            phs UNINDEXED,
            content
        );
        """
    )
    return conn


def stream_tar_json_records(tar_path: str | Path) -> Iterator[tuple[str, dict[str, Any]]]:
    """Stream JSON/JSONL members from dbgap.tar.gz without loading the archive into RAM."""
    with tarfile.open(tar_path, mode="r|gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            lower_name = member.name.lower()
            if not (lower_name.endswith(".json") or lower_name.endswith(".jsonl")):
                continue
            extracted = tf.extractfile(member)
            if extracted is None:
                continue
            if lower_name.endswith(".jsonl"):
                for raw_line in extracted:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if line:
                        yield member.name, json.loads(line)
            else:
                payload = json.loads(extracted.read().decode("utf-8", errors="replace"))
                if isinstance(payload, list):
                    for item in payload:
                        if isinstance(item, dict):
                            yield member.name, item
                elif isinstance(payload, dict):
                    yield member.name, payload


def build_dbgap_index(source_path: str | Path, db_path: str | Path) -> dict[str, int]:
    """Ingests dbgap.tar.gz (or a directory of JSON/JSONL files) into a compact SQLite FTS5 store."""
    src = Path(source_path)
    conn = init_dbgap_sqlite(db_path)
    counts = {"studies": 0, "tables": 0, "variables": 0, "documents": 0}

    records: Iterator[tuple[str, dict[str, Any]]]
    if src.is_file() and src.name.endswith(".tar.gz"):
        records = stream_tar_json_records(src)
    elif src.is_dir():
        records = _iter_dir_records(src)
    else:
        raise FileNotFoundError(f"Expected dbgap.tar.gz or directory at {src}")

    cur = conn.cursor()
    for member_name, rec in records:
        rec_type = _classify_record(member_name, rec)
        if rec_type == "phs":
            phs = str(rec.get("phs") or rec.get("accession") or _extract_id(member_name, "phs")).lower()
            title = str(rec.get("title") or rec.get("name") or "")
            desc = str(rec.get("description") or "")
            consents = json.dumps(rec.get("consent_codes") or rec.get("consents") or [])
            modalities = json.dumps(rec.get("modalities") or rec.get("assay_types") or [])
            cur.execute(
                "INSERT OR REPLACE INTO studies VALUES (?, ?, ?, ?, ?, ?)",
                (phs, title, desc, consents, modalities, json.dumps(rec)),
            )
            fts_blob = " ".join([phs, title, desc, consents, modalities])
            cur.execute("DELETE FROM fts_studies WHERE phs = ?", (phs,))
            cur.execute("INSERT INTO fts_studies (phs, content) VALUES (?, ?)", (phs, fts_blob))
            counts["studies"] += 1

        elif rec_type == "pht":
            pht = str(rec.get("pht") or rec.get("accession") or _extract_id(member_name, "pht")).lower()
            phs = str(rec.get("phs") or "").lower()
            name = str(rec.get("name") or rec.get("title") or "")
            desc = str(rec.get("description") or "")
            cur.execute(
                "INSERT OR REPLACE INTO tables_meta VALUES (?, ?, ?, ?, ?)",
                (pht, phs, name, desc, json.dumps(rec)),
            )
            counts["tables"] += 1

        elif rec_type == "phv":
            phv = str(rec.get("phv") or rec.get("accession") or _extract_id(member_name, "phv")).lower()
            pht = str(rec.get("pht") or "").lower()
            phs = str(rec.get("phs") or "").lower()
            name = str(rec.get("name") or rec.get("var_name") or "")
            desc = str(rec.get("description") or "")
            units = str(rec.get("units") or rec.get("unit") or "")
            dtype = str(rec.get("data_type") or rec.get("type") or "")
            min_v = _to_float(rec.get("min") if "min" in rec else rec.get("logical_min"))
            max_v = _to_float(rec.get("max") if "max" in rec else rec.get("logical_max"))
            codes = rec.get("value_codes") or rec.get("codes") or {}
            synth = f"{name} | {desc} | units={units} | codes={json.dumps(codes)}"
            cur.execute(
                "INSERT OR REPLACE INTO variables VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (phv, pht, phs, name, desc, units, dtype, min_v, max_v, json.dumps(codes), synth),
            )
            cur.execute("DELETE FROM fts_variables WHERE phv = ?", (phv,))
            cur.execute("INSERT INTO fts_variables (phv, phs, content) VALUES (?, ?, ?)", (phv, phs, synth))
            counts["variables"] += 1

        else:
            doc_id = str(rec.get("id") or rec.get("phg") or rec.get("phd") or member_name)
            phs = str(rec.get("phs") or "").lower()
            text = str(rec.get("text") or rec.get("description") or json.dumps(rec))
            cur.execute(
                "INSERT OR REPLACE INTO documents VALUES (?, ?, ?, ?)",
                (doc_id, phs, rec_type, text),
            )
            if phs:
                cur.execute("INSERT INTO fts_studies (phs, content) VALUES (?, ?)", (phs, text))
            counts["documents"] += 1

    conn.commit()
    conn.close()
    logger.info("Indexed dbGaP archive: %s", counts)
    return counts


def _iter_dir_records(root: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() == ".jsonl":
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield path.name, json.loads(line)
        elif path.suffix.lower() == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                for item in payload:
                    if isinstance(item, dict):
                        yield path.name, item
            elif isinstance(payload, dict):
                yield path.name, payload


def _classify_record(member_name: str, rec: dict[str, Any]) -> str:
    explicit = str(rec.get("record_type") or "").lower()
    if explicit in {"phs", "pht", "phv", "phg", "phd"}:
        return explicit
    for key in ("phv", "pht", "phs", "phg", "phd"):
        if key in rec and rec[key]:
            return key
    m = ACCESSION_RE.search(member_name)
    if m:
        return m.group(1)[:3].lower()
    return "phd"


def _extract_id(name: str, prefix: str) -> str:
    m = re.search(rf"({prefix}\d+)", name, re.IGNORECASE)
    return m.group(1).lower() if m else f"{prefix}000000"


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None
