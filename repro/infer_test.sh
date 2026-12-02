#!/usr/bin/env bash
# ONE COMMAND for the final Phase 2 submission (CodaBench 1072524): test texts -> actions -> ZIP.
#   repro/infer_test.sh [OUT_DIR] [ADAPTER_DIR] [NETWORK_DIR]
#     defaults: $W/repro/test, the submitted adapter (weights/rewriter), the shipped policy (lwsp/network);
#     after repro/train.sh use  repro/infer_test.sh OUT $W/repro/trained/rewriter $W/repro/trained/network
# 1. rewrite the 3,408 test instructions with the submitted adapter (weights/rewriter)
# 2. start the PanoVLN navigator server
# 3. 12 resumable workers run the agent (single forward RGB-D camera, pose, instruction)
# 4. merge, check with the official validator, write $W/submission/submission.zip (no upload)
# Takes about 30 h on one GB10 (navigator-bound, ~1.9 episodes/min); see README for memory.
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$REPO"
OUT=${1:-$W/repro/test}; ADAPTER=${2:-$REPO/weights/rewriter}; NETWORK=${3:-$REPO/lwsp/network}; mkdir -p "$OUT"
"$REPO/repro/rewrite.sh" test "$OUT/rewrites_test.json" "$ADAPTER"
if cmp -s "$OUT/rewrites_test.json" "$REPO/weights/rewrites_test.json"; then
  echo "rewrites identical to the ones used for the submission"
else
  echo "NOTE: rewrites differ from weights/rewrites_test.json (see README, determinism)"
fi
"$REPO/repro/serve_navigator.sh" /tmp/panovln.sock > "$OUT/navigator.log" 2>&1 &
SERVER=$!; trap 'kill $SERVER 2>/dev/null' EXIT
until grep -q ready "$OUT/navigator.log" 2>/dev/null; do sleep 5; kill -0 $SERVER || exit 1; done
"$REPO/repro/run_agent.sh" test "$OUT/parts" "$OUT/rewrites_test.json" 12 --network "$NETWORK"
$PY scripts/make_submission.py "$OUT/parts" "$W"
cp "$W/submission/submission.zip" "$W/submission/test.json" "$OUT/"
echo "written $OUT/submission.zip"
