#!/usr/bin/env bash
set -euo pipefail
# Run from repository root. Existing runs are not intentionally overwritten.
for s in 0 1 2 3 4 5 6 7 8 9; do
    python train_abc.py \
        --output_dir "abc_rnn_runs/baseline_h100_seed${s}" \
        --seed "${s}" \
        --hidden_size 100 \
        --no_plots
done
