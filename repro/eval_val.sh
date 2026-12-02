#!/usr/bin/env bash
# Score check on val_unseen (JUDGING ONLY: val_unseen is never used for training or fitting).
#   repro/eval_val.sh [ADAPTER_DIR] [OUT_DIR] [N_WORKERS] [NETWORK_DIR] [STRIDE]
# Rewrites every STRIDE-th episode of val_unseen (default 16: 115 episodes) with ADAPTER_DIR (default: the
# submitted adapter), runs the submitted agent on it with the simulator's success / distance /
# collision measurements, and prints the official-formula score. Uses the navigator server on
# /tmp/panovln.sock if one is running, otherwise starts one.
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$REPO"
ADAPTER=${1:-$REPO/weights/rewriter}; OUT=${2:-$W/repro/val}; N=${3:-10}
NETWORK=${4:-$REPO/lwsp/network}; STRIDE=${5:-16}; mkdir -p "$OUT"
IDS=$($PY -c "
import gzip,json
e=sorted(json.load(gzip.open('$DATA_ROOT/HA-R2R/val_unseen/val_unseen.json.gz','rt'))['episodes'],key=lambda e:int(e['episode_id']))
print(','.join(str(x['episode_id']) for x in e[::$STRIDE]))")
"$REPO/repro/rewrite.sh" val_unseen "$OUT/rewrites_val_unseen.json" "$ADAPTER" --ids "$IDS"
if ! $PY -c "from multiprocessing.connection import Client; Client('/tmp/panovln.sock', 'AF_UNIX').close()" 2>/dev/null; then
  # no live server (a socket file left by a stopped one does not count): start one
  "$REPO/repro/serve_navigator.sh" /tmp/panovln.sock > "$OUT/navigator.log" 2>&1 &
  SERVER=$!; trap 'kill $SERVER 2>/dev/null' EXIT
  until grep -q ready "$OUT/navigator.log" 2>/dev/null; do sleep 5; kill -0 $SERVER || exit 1; done
fi
"$REPO/repro/run_agent.sh" val_unseen "$OUT/parts" "$OUT/rewrites_val_unseen.json" "$N" \
  --episode-stride "$STRIDE" --network "$NETWORK" --measurements DISTANCE_TO_GOAL SUCCESS COLLISIONS
W=$W $PY repro/score_val.py "$OUT/parts"
