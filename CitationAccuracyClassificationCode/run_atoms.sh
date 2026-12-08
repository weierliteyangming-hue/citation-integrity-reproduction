#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
RUNS_DIR="${RUNS_DIR:-../runs}"
RUN="${1:-baseline_topk20}"
SPLIT="${2:-Dev}"
EP="${3:-5}"
CKPT="${4:-model_last.pt}"
python ci_struct.py \
  --run "$RUN" --split "$SPLIT" \
  --preds "$RUNS_DIR/$RUN/preds_$(echo "$SPLIT" | tr 'A-Z' 'a-z')_ep${EP}.jsonl" \
  --run-dir "$RUNS_DIR/$RUN" \
  --ckpt "$CKPT" \
  --claim-atoms --atoms-only \
  --out "struct_atom_${RUN}_${SPLIT}_ep${EP}.json" \
  --batch-size 32
