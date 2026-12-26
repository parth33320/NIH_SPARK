"""Where the prebuilt indexes live. Runtime only reads them; `scripts/build_indexes.py` writes them."""
from __future__ import annotations

import os
from pathlib import Path

INDEX_DIR_ENV = "SPARK_INDEX_DIR"
DEFAULT_INDEX_DIR = "/index"  # baked into the image (COPY index/ /index/) or mounted read-only at run time
DBGAP_DB_NAME = "dbgap.sqlite"
PUBMED_DB_NAME = "pubmed.sqlite"
VOCAB_DB_NAME = "vocab.sqlite"  # SNOMED CT / LOINC / RxNorm / UMLS search index (derived from licensed downloads)
BUILD_REPORT_NAME = "build_report.json"


def resolve_index_dir(explicit: str | Path | None = None) -> Path:
    return Path(explicit or os.environ.get(INDEX_DIR_ENV) or DEFAULT_INDEX_DIR)


def require_prebuilt_index(db_name: str, index_dir: str | Path | None = None) -> Path:
    """Path to a prebuilt index file. Never builds one: raises FileNotFoundError with the fix instead."""
    path = resolve_index_dir(index_dir) / db_name
    if not path.is_file():
        raise FileNotFoundError(
            f"Prebuilt index {path} not found. Runtime does not build indexes (no startup indexing). "
            f"Build it once with `python -m scripts.build_indexes --input <data_dir> --index-dir <dir>`, then "
            f"copy it into the image at {DEFAULT_INDEX_DIR} or mount it there (set {INDEX_DIR_ENV} to change)."
        )
    return path
