"""
dbGaP ingestion into a compact SQLite + FTS5 store.

Real layout (dbgap.tar.gz, see its README):
    dbgap/studies/<phs.vN.pM>/<phs.vN.pM>.json                       study            (_meta + fields)
    dbgap/studies/<phs.vN.pM>/pheno_datasets/<pht...>.json           phenotype dataset
    dbgap/studies/<phs.vN.pM>/variables/<phv...>.json                variable
    dbgap/studies/<phs.vN.pM>/pheno_datasets/<pht...>.var_summary.xml  per-variable stats: n, nulls, min, max, mean, sd,
                                                                     median, units, enum value counts (the ONLY place
                                                                     real numeric ranges exist; JSON/HTML have none)
    dbgap/studies/<phs.vN.pM>/{genotype_datasets,documents,analyses}/*.json
    dbgap/collections/*.json, dbgap/collections.json, dbgap/web/**   skipped (collection hosts are
                                                                     already present under studies/)
Study accessions are versioned and are taken from `_meta.accession`. A study whose versioned accession
cannot be determined is stored with accession NULL and recorded in the `ingest_flags` table; no
version is ever invented.

The older flat layout (records carrying `phs` / `phv` keys, optionally with `record_type`) is still
accepted so small synthetic fixtures keep working.

This module is build-time only. Task runners load the prebuilt SQLite file and never call it.
"""
from __future__ import annotations

import html
import json
import re
import sqlite3
import tarfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable, Iterator

from common.dbgap_terms import classify_terms, is_age_variable, normalize_age_range
from common.logging_utils import get_logger

logger = get_logger("dbgap.ingest")

ACCESSION_RE = re.compile(r"(phs\d+|pht\d+|phv\d+|phg\d+|phd\d+|pha\d+)", re.IGNORECASE)
VERSIONED_STUDY_RE = re.compile(r"^phs\d{6}\.v\d+\.p\d+$")
GAPOBJ_TO_TYPE = {
    "study": "phs",
    "dataset": "pht",
    "variable": "phv",
    "genotype": "phg",
    "document": "phd",
    "analysis": "pha",
}
PLACEHOLDER_VALUES = {"not provided", "not applicable", "n/a", "none", ""}
# Archive members that are never indexed.
_SKIPPED_DIRS = {"collections", "web"}
# Study fields kept in studies.raw_json (the full Solr dump is ~30 KB per study and not needed at runtime).
_STUDY_RAW_FIELDS = (
    "accession", "name", "study_version", "study_pset_number", "consent_abbrev",
    "main_disease", "study_type", "study_design", "sample_use", "genotype_platform",
)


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
            raw_json TEXT,
            accession TEXT,           -- versioned 'phsNNNNNN.vN.pM', NULL when unknown (see ingest_flags)
            main_disease TEXT,
            design_terms TEXT,        -- JSON list: Interventional, Observational, Cohort, ... (study design)
            other_terms TEXT,         -- JSON list: unmapped term values kept verbatim
            search_text TEXT          -- title, description, main disease, MeSH disease names, genotype platform, population: what Task 100 reads
        );  -- `modalities` holds canonical ASSAY terms only: WGS, WXS, RNA-Seq, SNP, ...
        CREATE TABLE IF NOT EXISTS tables_meta (
            pht TEXT PRIMARY KEY,
            phs TEXT,
            name TEXT,
            description TEXT,
            raw_json TEXT,
            accession TEXT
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
            synthesized_text TEXT,
            accession TEXT,
            is_age INTEGER DEFAULT 0,
            age_min_years REAL,       -- min/max normalised to years (months/weeks/days converted)
            age_max_years REAL,
            age_unit_basis TEXT,      -- reported | inferred | assumed_years
            stats_json TEXT           -- n, nulls, mean, sd, median, calculated_type, value distribution
        );
        CREATE TABLE IF NOT EXISTS variable_stats (
            phv TEXT PRIMARY KEY,
            accession TEXT,
            units TEXT,
            min_val REAL,
            max_val REAL,
            stats_json TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_variables_phs ON variables(phs);
        CREATE TABLE IF NOT EXISTS documents (
            doc_id TEXT PRIMARY KEY,
            phs TEXT,
            doc_type TEXT,
            text_content TEXT
        );
        CREATE TABLE IF NOT EXISTS ingest_flags (
            kind TEXT,
            accession TEXT,
            reason TEXT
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


def stream_tar_json_records(
    tar_path: str | Path, max_studies: int | None = None
) -> Iterator[tuple[str, dict[str, Any]]]:
    """
    Stream JSON/JSONL members from dbgap.tar.gz without loading the archive into RAM.
    `max_studies` stops after that many distinct study directories (for quick verification runs).
    """
    seen_studies: list[str] = []
    with tarfile.open(tar_path, mode="r|gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            lower_name = member.name.lower()
            is_stats = lower_name.endswith(".var_summary.xml")
            if not (is_stats or lower_name.endswith(".json") or lower_name.endswith(".jsonl")):
                continue
            parts = lower_name.split("/")
            if _SKIPPED_DIRS & set(parts[:-1]) or parts[-1] == "collections.json":
                continue
            if max_studies is not None and "studies" in parts:
                study_dir = parts[parts.index("studies") + 1]
                if study_dir not in seen_studies:
                    if len(seen_studies) >= max_studies:
                        break
                    seen_studies.append(study_dir)
            extracted = tf.extractfile(member)
            if extracted is None:
                continue
            if is_stats:
                yield member.name, {"_var_summary": extracted.read()}
            elif lower_name.endswith(".jsonl"):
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


def build_dbgap_index(
    source_path: str | Path,
    db_path: str | Path,
    max_studies: int | None = None,
    on_progress: Callable[[str], None] | None = None,
    progress_every: int = 250,
    heartbeat_s: float = 10.0,
) -> dict[str, int]:
    """
    Ingests dbgap.tar.gz (or a directory of JSON/JSONL files) into SQLite, in ONE streaming pass.

    Speed rules (a per-row DELETE on an FTS5 table is a full scan, i.e. O(N^2) over ~466K variables):
      * during the stream only the base tables are written, with primary-key INSERT OR REPLACE (dedupe by id)
      * the FTS5 tables are filled once at the end, in bulk, from the base tables (see `_populate_fts`)
      * changes are committed every `progress_every` studies, and a progress line is emitted at the same time
        (plus a heartbeat every `heartbeat_s` seconds, so a slow stretch of the archive is never silent)
    Returns counts, including `flagged` (records stored without a versioned study accession).
    """
    t0 = time.monotonic()
    say = on_progress or (lambda line: logger.info(line))
    src = Path(source_path)
    conn = init_dbgap_sqlite(db_path)
    counts = {
        "studies": 0, "tables": 0, "variables": 0, "documents": 0, "flagged": 0,
        "variable_stats": 0, "bad_xml": 0,
    }
    records: Iterator[tuple[str, dict[str, Any]]]
    if src.is_file() and src.name.endswith((".tar.gz", ".tgz")):
        records = stream_tar_json_records(src, max_studies=max_studies)
    elif src.is_dir():
        records = _iter_dir_records(src, max_studies=max_studies)
    else:
        raise FileNotFoundError(f"Expected dbgap.tar.gz or directory at {src}")
    cur = conn.cursor()

    def flag(kind: str, accession: str, reason: str) -> None:
        cur.execute("INSERT INTO ingest_flags VALUES (?, ?, ?)", (kind, accession, reason))
        counts["flagged"] += 1

    last_report = time.monotonic()
    members = 0

    def report(kind: str) -> None:
        nonlocal last_report
        last_report = time.monotonic()
        say(f"[dbgap] {kind}: studies={counts['studies']:,} variables={counts['variables']:,} "
            f"members={members:,} elapsed={last_report - t0:.0f}s")

    for member_name, rec in records:
        members += 1
        if time.monotonic() - last_report >= heartbeat_s:
            report("heartbeat")
        rec_type = _classify_record(member_name, rec)
        if rec_type == "vs":
            try:
                parsed = parse_var_summary(rec["_var_summary"])
            except ET.ParseError:
                counts["bad_xml"] += 1
                logger.warning("Unparseable var_summary XML skipped: %s", member_name)
                continue
            for s in parsed:
                dist = dict(sorted(s["distribution"].items(), key=lambda kv: -kv[1])[:MAX_DISTRIBUTION_ENTRIES])
                stats = {k: s[k] for k in ("n", "nulls", "mean", "sd", "median", "min", "max", "calculated_type") if s[k] not in (None, "")}
                if dist:
                    stats["distribution"] = dist
                cur.execute(
                    "INSERT OR REPLACE INTO variable_stats VALUES (?, ?, ?, ?, ?, ?)",
                    (s["phv"], s["accession"], s["units"], s["min"], s["max"], json.dumps(stats)),
                )
                counts["variable_stats"] += 1
            continue
        f = _fields(rec)
        meta = rec.get("_meta") if isinstance(rec.get("_meta"), dict) else {}
        if rec_type == "phs":
            full_acc = str(meta.get("accession") or f.get("accession") or rec.get("accession") or rec.get("phs") or "").strip().lower()
            phs = _base(full_acc) if full_acc else _extract_id(member_name, "phs")
            versioned = _versioned_study(full_acc, f, rec)
            if versioned is None:
                flag("study", phs, "no versioned accession (_meta.accession / version fields absent)")
            g = f or rec  # real records nest attributes under `fields`; legacy flat records do not
            title = _clean(g.get("name") or g.get("title") or "")
            desc = _clean(g.get("description") or "")
            consents = _as_list(g.get("consent_abbrev") or g.get("consent_codes") or g.get("consents"))
            # Assay terms (modalities) are separated from study-design terms with canonical synonyms.
            term_values = (
                _as_list(g.get("sample_use") or g.get("modalities") or g.get("assay_types"))
                + _as_list(g.get("study_type")) + _as_list(g.get("study_design")) + _as_list(g.get("genotype_platform"))
            )
            modalities, design_terms, other_terms = classify_terms(term_values, free_text=f"{title} {desc}")
            main_disease = _clean(g.get("main_disease") or "")
            raw = {k: f[k] for k in _STUDY_RAW_FIELDS if k in f} if "fields" in rec else dict(rec)
            cur.execute(
                "INSERT OR REPLACE INTO studies (phs, title, description, consent_codes, modalities, raw_json, accession, "
                "main_disease, design_terms, other_terms, search_text) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (phs, title, desc, json.dumps(consents), json.dumps(modalities), json.dumps(raw), versioned,
                 main_disease, json.dumps(design_terms), json.dumps(other_terms), _study_search_text(g, title, desc, main_disease)),
            )
            counts["studies"] += 1
            if counts["studies"] % progress_every == 0:
                conn.commit()  # batched commits: progress survives an interrupt and the transaction stays small
                report("progress")
        elif rec_type == "pht":
            full_acc = str(meta.get("accession") or f.get("accession") or rec.get("accession") or rec.get("pht") or "").strip().lower()
            pht = _base(full_acc) if full_acc else _extract_id(member_name, "pht")
            phs = _base(str(meta.get("study_acc") or f.get("study_accession") or rec.get("phs") or ""))
            cur.execute(
                "INSERT OR REPLACE INTO tables_meta (pht, phs, name, description, raw_json, accession) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    pht, phs,
                    _clean(f.get("name") or f.get("title") or rec.get("name") or ""),
                    _clean(f.get("description") or rec.get("description") or ""),
                    json.dumps({"accession": full_acc}),
                    full_acc if "." in full_acc else None,
                ),
            )
            counts["tables"] += 1
        elif rec_type == "phv":
            full_acc = str(meta.get("accession") or f.get("accession") or rec.get("accession") or rec.get("phv") or "").strip().lower()
            phv = _base(full_acc) if full_acc else _extract_id(member_name, "phv")
            pht = _base(str(f.get("dataset_accession") or rec.get("pht") or ""))
            phs = _base(str(meta.get("study_acc") or f.get("study_accession") or rec.get("phs") or ""))
            name = _clean(f.get("name") or f.get("var_name") or rec.get("name") or rec.get("var_name") or "")
            desc = _clean(f.get("description") or rec.get("description") or "")
            units = _clean(f.get("variable_units") or rec.get("units") or rec.get("unit") or "")
            dtype = _clean(f.get("variable_data_type") or rec.get("data_type") or rec.get("type") or "")
            min_v = _to_float(rec.get("min") if "min" in rec else rec.get("logical_min"))
            max_v = _to_float(rec.get("max") if "max" in rec else rec.get("logical_max"))
            codes = rec.get("value_codes") or rec.get("codes") or {}
            synth = f"{name} | {desc} | units={units} | codes={json.dumps(codes)}"
            cur.execute(
                "INSERT OR REPLACE INTO variables (phv, pht, phs, name, description, units, data_type, min_val, max_val, "
                "value_codes, synthesized_text, accession) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (phv, pht, phs, name, desc, units, dtype, min_v, max_v, json.dumps(codes), synth,
                 full_acc if "." in full_acc else None),
            )
            counts["variables"] += 1
        else:
            doc_id = str(meta.get("accession") or f.get("accession") or rec.get("id") or rec.get("phg") or rec.get("phd") or member_name)
            phs = _base(str(meta.get("study_acc") or f.get("study_accession") or rec.get("phs") or ""))
            if f:
                text = " ".join(x for x in (_clean(f.get("name") or ""), _clean(f.get("description") or "")) if x)
            else:
                text = str(rec.get("text") or rec.get("description") or json.dumps(rec))
            cur.execute(
                "INSERT OR REPLACE INTO documents VALUES (?, ?, ?, ?)",
                (doc_id, phs, rec_type, text),
            )
            counts["documents"] += 1
    conn.commit()
    report("stream finished")
    t1 = time.monotonic()
    _apply_variable_stats_and_ages(conn, counts)
    say(f"[dbgap] joined variable stats + normalised ages in {time.monotonic() - t1:.0f}s")
    t2 = time.monotonic()
    _populate_fts(conn)
    say(f"[dbgap] filled the search indexes (bulk, once) in {time.monotonic() - t2:.0f}s")
    conn.commit()
    conn.close()
    logger.info("Indexed dbGaP archive: %s", counts)
    if counts["flagged"]:
        logger.warning("%d dbGaP record(s) have no versioned accession; see ingest_flags", counts["flagged"])
    return counts


_SEARCH_FIELDS = ("disease_mesh_name", "genotype_platform", "all_population", "study_population", "study_design", "study_type", "sample_use")


def _study_search_text(g: dict[str, Any], title: str, desc: str, main_disease: str) -> str:
    """
    Everything a requirement may legitimately be matched against at study level. Adds what the JSON carries beyond the title
    and description: every related MeSH disease name (not only the main disease), the genotype platform ("Affymetrix ...")
    and the population. Placeholder values ("Not Provided") are dropped, repeats are removed case-insensitively.
    """
    parts = [title, desc, main_disease]
    for key in _SEARCH_FIELDS:
        value = g.get(key)
        if isinstance(value, str) and value.strip().startswith("["):  # lists are serialised as "['a', 'b']" in some fields
            try:
                value = [x.strip(" '\"") for x in value.strip("[]").split("', '")]
            except Exception:  # noqa: BLE001
                pass
        parts.extend(_as_list(value))
    seen: set[str] = set()
    out = []
    for part in parts:
        key = part.lower()
        if part and key not in seen:
            seen.add(key)
            out.append(part)
    return " | ".join(out)


def _populate_fts(conn: sqlite3.Connection) -> None:
    """
    Fill the FTS5 tables ONCE from the (already de-duplicated) base tables. Clearing first makes a rebuild idempotent.
    Never delete single rows from an FTS5 table: with `phv` / `phs` UNINDEXED that is a full scan per row.
    """
    cur = conn.cursor()
    cur.execute("DELETE FROM fts_studies")
    cur.execute("DELETE FROM fts_variables")
    cur.execute(
        "INSERT INTO fts_studies (phs, content) SELECT phs, phs || ' ' || COALESCE(title, '') || ' ' || COALESCE(description, '') "
        "|| ' ' || COALESCE(main_disease, '') || ' ' || COALESCE(consent_codes, '') || ' ' || COALESCE(modalities, '') "
        "|| ' ' || COALESCE(design_terms, '') || ' ' || COALESCE(search_text, '') FROM studies"
    )
    cur.execute("INSERT INTO fts_studies (phs, content) SELECT phs, text_content FROM documents WHERE phs <> ''")
    cur.execute("INSERT INTO fts_variables (phv, phs, content) SELECT phv, phs, synthesized_text FROM variables")


def _apply_variable_stats_and_ages(conn: sqlite3.Connection, counts: dict[str, int]) -> None:
    """
    Join `variable_stats` (from *.var_summary.xml) onto `variables`, then normalise age ranges to years.
    Done after the stream because pheno_datasets/*.var_summary.xml precede variables/*.json in the archive.
    """
    cur = conn.cursor()
    cur.execute(
        """
        UPDATE variables SET
          min_val = COALESCE(min_val, (SELECT s.min_val FROM variable_stats s WHERE s.phv = variables.phv)),
          max_val = COALESCE(max_val, (SELECT s.max_val FROM variable_stats s WHERE s.phv = variables.phv)),
          units = CASE WHEN units = '' THEN COALESCE((SELECT s.units FROM variable_stats s WHERE s.phv = variables.phv), '') ELSE units END,
          stats_json = (SELECT s.stats_json FROM variable_stats s WHERE s.phv = variables.phv)
        WHERE EXISTS (SELECT 1 FROM variable_stats s WHERE s.phv = variables.phv)
        """
    )
    counts.update({"age_variables": 0, "age_units_assumed_years": 0, "age_units_unrecognized": 0})
    rows = cur.execute(
        "SELECT phv, name, description, units, min_val, max_val FROM variables "
        "WHERE (min_val IS NOT NULL OR max_val IS NOT NULL) AND (name LIKE '%age%' OR description LIKE '%age%')"
    ).fetchall()
    for phv, name, desc, units, lo, hi in rows:
        if not is_age_variable(name, desc):
            continue
        norm = normalize_age_range(lo, hi, units, name, desc)
        if norm is None:
            counts["age_units_unrecognized"] += 1
            cur.execute("UPDATE variables SET is_age = 1 WHERE phv = ?", (phv,))  # an age variable we cannot use
            continue
        lo_y, hi_y, basis = norm
        counts["age_variables"] += 1
        counts["age_units_assumed_years"] += basis == "assumed_years"
        cur.execute(
            "UPDATE variables SET is_age = 1, age_min_years = ?, age_max_years = ?, age_unit_basis = ? WHERE phv = ?",
            (lo_y, hi_y, basis, phv),
        )
    counts["studies_with_age_bounds"] = cur.execute(
        "SELECT COUNT(DISTINCT phs) FROM variables WHERE age_min_years IS NOT NULL OR age_max_years IS NOT NULL"
    ).fetchone()[0]


def _iter_dir_records(root: Path, max_studies: int | None = None) -> Iterator[tuple[str, dict[str, Any]]]:
    seen_studies: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or _SKIPPED_DIRS & {p.lower() for p in path.relative_to(root).parts[:-1]}:
            continue
        if path.name.lower() == "collections.json":
            continue
        if path.name.lower().endswith(".var_summary.xml"):
            if max_studies is not None and "studies" in path.parts:
                study_dir = path.parts[path.parts.index("studies") + 1]
                if study_dir not in seen_studies:
                    if len(seen_studies) >= max_studies:
                        continue
                    seen_studies.append(study_dir)
            yield path.name, {"_var_summary": path.read_bytes()}
            continue
        if max_studies is not None and "studies" in path.parts:
            study_dir = path.parts[path.parts.index("studies") + 1]
            if study_dir not in seen_studies:
                if len(seen_studies) >= max_studies:
                    continue
                seen_studies.append(study_dir)
        if path.suffix.lower() == ".jsonl":
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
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
    if "_var_summary" in rec:
        return "vs"
    meta = rec.get("_meta")
    if isinstance(meta, dict) and meta.get("gapobj_type") in GAPOBJ_TO_TYPE:
        return GAPOBJ_TO_TYPE[meta["gapobj_type"]]
    explicit = str(rec.get("record_type") or "").lower()
    if explicit in {"phs", "pht", "phv", "phg", "phd", "pha"}:
        return explicit
    for key in ("phv", "pht", "phs", "phg", "phd", "pha"):
        if key in rec and rec[key]:
            return key
    m = ACCESSION_RE.search(member_name)
    if m:
        return m.group(1)[:3].lower()
    return "phd"


_CONSENT_GROUP_RE = re.compile(r"\.c\d+$")
MAX_DISTRIBUTION_ENTRIES = 30


def _num(value: Any) -> float | None:
    try:
        return None if value in (None, "") else float(value)
    except (TypeError, ValueError):
        return None


def parse_var_summary(data: bytes) -> list[dict[str, Any]]:
    """
    Parse one `*.var_summary.xml` into one stats dict per variable (keyed by unversioned phv).
    A row without a `.cN` suffix is the all-consent total and is preferred; when only per-consent-group
    rows exist, min/max/n are merged (min of mins, max of maxes). Raises ET.ParseError on bad XML.
    """
    root = ET.fromstring(data)
    merged: dict[str, dict[str, Any]] = {}
    for v in root.iter("variable"):
        vid = v.get("id") or ""
        phv = _base(vid)
        if not phv:
            continue
        is_group = bool(_CONSENT_GROUP_RE.search(vid))
        stat = v.find("./total/stats/stat")
        a = stat.attrib if stat is not None else {}
        dist: dict[str, int] = {}
        for e in v.findall("./total/stats/enum"):
            label = _clean(e.text or "") or str(e.get("code") or "")
            if label:
                dist[label] = dist.get(label, 0) + int(_num(e.get("count")) or 0)
        entry: dict[str, Any] = {
            "phv": phv,
            "accession": _CONSENT_GROUP_RE.sub("", vid),
            "units": _clean(v.get("units") or ""),
            "calculated_type": v.get("calculated_type") or "",
            "n": _num(a.get("n")), "nulls": _num(a.get("nulls")),
            "mean": _num(a.get("mean")), "sd": _num(a.get("sd")), "median": _num(a.get("median")),
            "min": _num(a.get("min")), "max": _num(a.get("max")),
            "distribution": dist, "group": is_group,
        }
        prev = merged.get(phv)
        if prev is None or (prev["group"] and not is_group):
            merged[phv] = entry
        elif prev["group"] and is_group:
            mins = [x for x in (prev["min"], entry["min"]) if x is not None]
            maxs = [x for x in (prev["max"], entry["max"]) if x is not None]
            prev["min"], prev["max"] = (min(mins) if mins else None), (max(maxs) if maxs else None)
            prev["n"] = (prev["n"] or 0) + (entry["n"] or 0)
            prev["mean"] = prev["sd"] = prev["median"] = None  # not derivable from group summaries
            for k, c in dist.items():
                prev["distribution"][k] = prev["distribution"].get(k, 0) + c
    return list(merged.values())


def _fields(rec: dict[str, Any]) -> dict[str, Any]:
    f = rec.get("fields")
    return f if isinstance(f, dict) else {}


def _versioned_study(full_acc: str, f: dict[str, Any], rec: dict[str, Any]) -> str | None:
    """Versioned 'phsNNNNNN.vN.pM' from the accession, else composed from real version fields, else None."""
    if VERSIONED_STUDY_RE.match(full_acc):
        return full_acc
    base = _base(full_acc)
    version = _first_int(f.get("study_version"), rec.get("study_version"), rec.get("version"))
    pset = _first_int(f.get("study_pset_number"), rec.get("study_pset_number"), rec.get("participant_set"))
    if base and version is not None and pset is not None:
        return f"{base}.v{version}.p{pset}"
    return None


def _first_int(*values: Any) -> int | None:
    for v in values:
        if isinstance(v, list):
            v = v[0] if v else None
        m = re.search(r"\d+", str(v)) if v is not None else None
        if m:
            return int(m.group(0))
    return None


def _base(accession: str) -> str:
    return str(accession or "").strip().lower().split(".")[0]


def _clean(value: Any) -> str:
    """Unescape entities, collapse whitespace, and blank dbGaP placeholder values."""
    if isinstance(value, list):
        value = " ".join(str(v) for v in value)
    text = " ".join(html.unescape(str(value or "")).split())
    return "" if text.lower() in PLACEHOLDER_VALUES else text


def _as_list(value: Any) -> list[str]:
    items = value if isinstance(value, list) else [value]
    out = [_clean(v) for v in items if v is not None]
    return [v for v in out if v]


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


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
