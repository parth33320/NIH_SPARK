#!/usr/bin/env bash
# Runtime entrypoint. Loads PREBUILT indexes only: nothing is indexed at startup and no network is used.
# Build the indexes once with `python -m scripts.build_indexes` (see README_INDEX.md), then either bake
# them into the image (COPY index/ /index/) or mount them read-only at /index.
set -euo pipefail
TASK=""
INPUT_DIR="/data"
OUTPUT_DIR="/out"
INDEX_DIR="${SPARK_INDEX_DIR:-/index}"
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
    --index)
      INDEX_DIR="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done
if [[ -z "$TASK" ]]; then
  echo "Usage: ./run.sh --task {67,100,166,199} --input /data --output /out [--index /index]" >&2
  exit 1
fi
export PYTHONPATH="/app:${PYTHONPATH:-}"
export SPARK_INDEX_DIR="$INDEX_DIR"
mkdir -p "$OUTPUT_DIR"
python3 - "$TASK" "$INPUT_DIR" "$OUTPUT_DIR" <<'PY'
import sys
from pathlib import Path
from common.index_paths import DBGAP_DB_NAME, PUBMED_DB_NAME, VOCAB_DB_NAME, require_prebuilt_index
from common.io_adapters import find_input_file
from dbgap.task67_normalize import run_task67
from dbgap.task100_feasibility import run_task100
from pubmed.task166_provenance import run_task166
from pubmed.task199_synthesis import run_task199

task, in_dir, out_dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
if task == "67":
    vars_in = find_input_file(in_dir, "variables")  # variables.jsonl, variables.jsonl.txt, or the only *.jsonl in the folder
    run_task67(
        db_path=require_prebuilt_index(DBGAP_DB_NAME),
        input_path=vars_in,  # required: a missing file stops the run (the whole index is never mapped)
        output_path=out_dir / "task67_predictions.jsonl",
        vocab_path=in_dir / "ontologies.jsonl",
        vocab_db=require_prebuilt_index(VOCAB_DB_NAME),
    )
elif task == "100":
    run_task100(
        db_path=require_prebuilt_index(DBGAP_DB_NAME),
        queries_path=find_input_file(in_dir, "queries"),
        output_path=out_dir / "task100_predictions.jsonl",
    )
elif task == "166":
    run_task166(
        db_path=require_prebuilt_index(PUBMED_DB_NAME),
        queries_path=find_input_file(in_dir, "queries"),
        output_path=out_dir / "task166_predictions.jsonl",
        top_k=5,
    )
elif task == "199":
    run_task199(
        db_path=require_prebuilt_index(PUBMED_DB_NAME),
        queries_path=find_input_file(in_dir, "queries"),
        output_path=out_dir / "task199_predictions.jsonl",
    )
else:
    raise ValueError(f"Unsupported task ID: {task}")
PY
