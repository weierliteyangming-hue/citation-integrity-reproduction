#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
RUNS_DIR="${RUNS_DIR:-../runs}"
RUN="$1"; SPLIT="$2"; EP="$3"; CKPT="${4:-model_best.pt}"; shift 4 || shift 3
LOWER=$(echo "$SPLIT" | tr 'A-Z' 'a-z')
python ci_struct.py \
  --run "$RUN" --split "$SPLIT" \
  --preds "$RUNS_DIR/$RUN/preds_${LOWER}_ep${EP}.jsonl" \
  --run-dir "$RUNS_DIR/$RUN" \
  --ckpt "$CKPT" \
  --out "struct_${RUN}_${SPLIT}_ep${EP}.json" \
  "$@"
