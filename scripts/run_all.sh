#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

python scripts/synthetic_check.py

for SUBSET in FD001 FD002 FD003 FD004; do
  for MODEL in hmm hsmm branching; do
    python scripts/run_model.py --subset "$SUBSET" --model "$MODEL" --stages 5
  done
done

python scripts/compare_models.py --subset FD001 --stages 3 4 5 6 7
