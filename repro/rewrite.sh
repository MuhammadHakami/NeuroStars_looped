#!/usr/bin/env bash
# Rewrite the HA-R2R instructions of one split with the rewriter (frozen Qwen2.5-3B-Instruct + LoRA).
#   repro/rewrite.sh SPLIT OUT.json [ADAPTER_DIR] [--ids 1,2,3]
# ADAPTER_DIR defaults to the submitted adapter shipped in weights/rewriter. Greedy decoding,
# batch 24, shortest texts first; resumable (OUT is extended, never overwritten).
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$REPO"
SPLIT=$1; OUT=$2; ADAPTER=${3:-$REPO/weights/rewriter}; shift $(( $# < 3 ? $# : 3 ))
PYTHONPATH=$PYPANO:${PYTHONPATH:-} $PYNAV scripts/train_rewriter.py apply \
  "$DATA_ROOT/HA-R2R/$SPLIT/$SPLIT.json.gz" "$QWEN_DIR" "$ADAPTER" "$OUT" "$@" 2>&1 | grep --line-buffered -v -i warn
