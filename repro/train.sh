#!/usr/bin/env bash
# STEP 3 — the only trained part: the instruction rewriter, a LoRA (r=16, alpha=32, q/k/v/o,
# 1 epoch, lr 1e-4 one-cycle, batch 12) on the frozen pretrained Qwen2.5-3B-Instruct, fitted on
# HA-R2R TRAIN -> R2R TRAIN text pairs (repro/collect_data.sh). Every random choice is seeded
# (--seed 7, deterministic kernels), so the command is repeatable.
# Usage: repro/train.sh [OUT]      default $W/repro/trained -> OUT/rewriter (about 35 min, 30 GB GPU)
# If step 1 (repro/build_policy.sh) has not been run, the policy is built into OUT/network first.
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$REPO"
OUT=${1:-$W/repro/trained}
[ -f "$OUT/network/weights.npz" ] || "$REPO/repro/build_policy.sh" "$OUT/network"
mkdir -p "$OUT/rewriter"
PYTHONPATH=$PYPANO:${PYTHONPATH:-} $PYNAV scripts/train_rewriter.py train "$W/repro/pairs_train.json" "$QWEN_DIR" \
  "$OUT/rewriter" --seed 7 2>&1 | grep --line-buffered -v -i "warn" | tee "$OUT/rewriter/train.log"
