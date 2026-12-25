#!/usr/bin/env bash
set -euo pipefail

TASK=""
INPUT_DIR="/data"
OUTPUT_DIR="/out"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --task)
      TASK="$2"
      shift 2
      ;;
    --input)
      INPUT_DIR="$2"
      shift 2
      ;;
    --output)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -z "$TASK" ]]; then
  echo "Usage: ./run.sh --task {67,100,166,199} --input /data --output /out" >&2
  exit 1
fi

export PYTHONPATH="/app:${PYTHONPATH:-}"
WORK_DIR="/tmp/spark_work"
mkdir -p "$WORK_DIR" "$OUTPUT_DIR"

python3 - "$TASK" "$INPUT_DIR" "$OUTPUT_DIR" "$WORK_DIR" <<'PY'
import sys
from pathlib import Path

from dbgap.ingest import build_dbgap_index
from dbgap.task67_normalize import run_task67
from dbgap.task100_feasibility import run_task100
from pubmed.ingest import build_pubmed_index
from pubmed.task166_provenance import run_task166
from pubmed.task199_synthesis import run_task199

task, in_dir, out_dir, work_dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])

if task in {"67", "100"}:
    db_path = work_dir / "dbgap.sqlite"
    archive = in_dir / "dbgap.tar.gz"
    src = archive if archive.exists() else in_dir
    build_dbgap_index(src, db_path)

    if task == "67":
        vars_in = in_dir / "variables.jsonl"
        run_task67(
            db_path=db_path,
            input_path=vars_in if vars_in.exists() else None,
            output_path=out_dir / "task67_predictions.jsonl",
            vocab_path=in_dir / "ontologies.jsonl",
        )
    elif task == "100":
        run_task100(
            db_path=db_path,
            queries_path=in_dir / "queries.jsonl",
            output_path=out_dir / "task100_predictions.jsonl",
        )

elif task in {"166", "199"}:
    db_path = work_dir / "pubmed.sqlite"
    pmcids_path = in_dir / "Challenge_PMCIDs.txt"
    snapshot_dir = in_dir / "pubmed_snapshot"
    src = snapshot_dir if snapshot_dir.exists() else in_dir
    build_pubmed_index(snapshot_path=src, pmcids_path=pmcids_path, db_path=db_path)

    if task == "166":
        run_task166(
            db_path=db_path,
            queries_path=in_dir / "queries.jsonl",
            output_path=out_dir / "task166_predictions.jsonl",
            top_k=5,
        )
    elif task == "199":
        run_task199(
            db_path=db_path,
            queries_path=in_dir / "queries.jsonl",
            output_path=out_dir / "task199_predictions.jsonl",
        )
else:
    raise ValueError(f"Unsupported task ID: {task}")
PY
