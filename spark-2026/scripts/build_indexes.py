"""
Build-time index builder (run once, outside the evaluation container run).

    python -m scripts.build_indexes --input <data_dir> [--index-dir DIR] [--only dbgap|pubmed] [--max-studies N]

<data_dir> holds dbgap.tar.gz (or an extracted dbgap/ directory) and, for PubMed/PMC,
pubmed_snapshot/ plus Challenge_PMCIDs.txt. Output goes to --index-dir, which defaults to $SPARK_INDEX_DIR if set and
otherwise to <repo>/spark-2026/index (NOT /index: that is only the path inside the Docker image):

    dbgap.sqlite, pubmed.sqlite   prebuilt indexes read by run.sh
    build_report.json             counts, sha256 of each index, and the ingest_flags list

The first line printed is the resolved output folder, which is created before anything is read. The archive is
streamed in a single pass (no member listing, no second open) and progress is printed live, flushed.
Runtime never imports the build_* functions; no network access is used here either.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Callable

from common.index_paths import BUILD_REPORT_NAME, DBGAP_DB_NAME, PUBMED_DB_NAME
from common.logging_utils import get_logger
from dbgap.ingest import build_dbgap_index
from pubmed.ingest import build_pubmed_index

logger = get_logger("scripts.build_indexes")
MAX_REPORTED_FLAGS = 200
SPARK_DIR = Path(__file__).resolve().parent.parent


def _say(line: str) -> None:
    print(line, flush=True)


def default_index_dir() -> Path:
    """$SPARK_INDEX_DIR when set, else <repo>/spark-2026/index. (The Docker path /index is not a sensible local default.)"""
    env = os.environ.get("SPARK_INDEX_DIR")
    return Path(env) if env else SPARK_DIR / "index"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _finalize(db_path: Path) -> None:
    """Switch to rollback-journal mode so the file opens from a read-only mount (WAL needs -shm writes)."""
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode = DELETE")
    conn.execute("PRAGMA optimize")
    conn.close()
    for suffix in ("-wal", "-shm"):
        Path(str(db_path) + suffix).unlink(missing_ok=True)


def _build_into(final_path: Path, builder: Callable[[Path], Any], say: Callable[[str], None], label: str) -> tuple[Any, Path]:
    """Build into <name>.building, then atomically replace; a failed build never leaves a half index."""
    tmp = final_path.with_name(final_path.name + ".building")
    for leftover in (tmp, Path(str(tmp) + "-wal"), Path(str(tmp) + "-shm")):
        leftover.unlink(missing_ok=True)
    say(f"[build] {label}: writing {tmp}  (renamed to {final_path.name} when finished)")
    t0 = time.monotonic()
    counts = builder(tmp)
    say(f"[build] {label}: switching to a read-only-mount-friendly journal mode ...")
    _finalize(tmp)
    os.replace(tmp, final_path)
    say(f"[build] {label}: done in {time.monotonic() - t0:.0f}s -> {final_path}")
    return counts, final_path


def build_all(
    input_dir: Path,
    index_dir: Path,
    only: str = "all",
    max_studies: int | None = None,
    pubmed_sources: list[Path] | None = None,
    say: Callable[[str], None] = _say,
) -> dict[str, Any]:
    index_dir = index_dir.resolve()
    existed = index_dir.is_dir()
    index_dir.mkdir(parents=True, exist_ok=True)  # before anything is scanned
    say(f"[build] index dir: {index_dir}  ({'already existed' if existed else 'created'})")
    say(f"[build] input dir: {input_dir.resolve()}  only={only}  max_studies={max_studies}")
    report: dict[str, Any] = {"input_dir": str(input_dir), "max_studies": max_studies}
    if only in {"all", "dbgap"}:
        archive = input_dir / "dbgap.tar.gz"
        if archive.is_file():
            src = archive
        elif (input_dir / "dbgap").is_dir():
            src = input_dir / "dbgap"
        else:
            raise FileNotFoundError(f"No dbgap.tar.gz or dbgap/ directory in {input_dir}")
        say(f"[build] dbgap: streaming {src} in a single pass (progress every 250 studies)")
        counts, path = _build_into(
            index_dir / DBGAP_DB_NAME,
            lambda tmp: build_dbgap_index(src, tmp, max_studies=max_studies, on_progress=say),
            say, "dbgap",
        )
        say("[build] dbgap: reading the ingest flags and hashing the index ...")
        conn = sqlite3.connect(str(path))
        flags = [dict(zip(("kind", "accession", "reason"), r)) for r in conn.execute("SELECT kind, accession, reason FROM ingest_flags")]
        conn.close()
        report["dbgap"] = {
            "counts": counts,
            "sha256": _sha256(path),
            "flagged_total": len(flags),
            "flagged": flags[:MAX_REPORTED_FLAGS],
        }
    if only in {"all", "pubmed"}:
        # Explicit sources only: never fall back to the whole input dir (it holds dbgap.tar.gz and other non-PubMed files).
        sources = list(pubmed_sources or [input_dir / "pubmed_snapshot"])
        missing = [str(s) for s in sources if not s.exists()]
        if missing:
            raise FileNotFoundError(
                f"PubMed/PMC source(s) not found: {missing}. Put the PubMed baseline *.xml.gz and the PMC articles under "
                f"<input>/pubmed_snapshot/ or pass --pubmed-source <dir-or-file> (repeatable)."
            )
        counts, path = _build_into(
            index_dir / PUBMED_DB_NAME,
            lambda tmp: build_pubmed_index(
                snapshot_path=sources,
                pmcids_path=input_dir / "Challenge_PMCIDs.txt",
                db_path=tmp,
                on_progress=say,
            ),
            say, "pubmed",
        )
        report["pubmed"] = {"counts": counts, "sha256": _sha256(path)}
    (index_dir / BUILD_REPORT_NAME).write_text(json.dumps(report, indent=2), encoding="utf-8")
    say(f"[build] wrote {index_dir / BUILD_REPORT_NAME}")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the prebuilt SPARK indexes (build time only).")
    ap.add_argument("--input", required=True, type=Path, help="directory with dbgap.tar.gz / pubmed_snapshot / Challenge_PMCIDs.txt")
    ap.add_argument("--index-dir", type=Path, default=None,
                    help="output directory (default: $SPARK_INDEX_DIR, else <repo>/spark-2026/index)")
    ap.add_argument("--only", choices=["all", "dbgap", "pubmed"], default="all")
    ap.add_argument("--max-studies", type=int, default=None, help="dbGaP: stop after N study directories (verification runs)")
    ap.add_argument("--pubmed-source", type=Path, action="append", default=None,
                    help="PubMed baseline / PMC article file or directory (repeatable; default: <input>/pubmed_snapshot)")
    args = ap.parse_args(argv)
    report = build_all(args.input, args.index_dir or default_index_dir(), args.only, args.max_studies, args.pubmed_source)
    print(json.dumps({k: (v if k not in {"dbgap"} else {**v, "flagged": v["flagged"][:5]}) for k, v in report.items()}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
