#!/usr/bin/env bash
# Workers of the submitted agent on one split (navigator server must be running).
#   repro/run_agent.sh SPLIT OUT_DIR REWRITES.json [N_PARTS] [extra run_lwsp.py flags...]
# Each of N_PARTS workers takes every N-th episode (--episode-part i/N) and is restarted until it
# finishes; finished episodes are kept, so the same command resumes.
# Flags of the submission: --grounding panovln --instructions REWRITES --explain --no-view-head
# (--no-view-head: the view head in lwsp/pano_agent.py was added on 2026-11-29, after the final
#  submission of 2026-11-28, and is NOT part of it.)
set -uo pipefail
source "$(dirname "$0")/config.sh"
cd "$REPO"
SPLIT=$1; OUT=$2; TEXTS=$3; N=${4:-12}; shift $(( $# < 4 ? $# : 4 ))
mkdir -p "$OUT/logs"
for part in $(seq 0 $((N-1))); do
  ( until W=$W $PY scripts/run_lwsp.py --split "$SPLIT" --output-dir "$OUT/$part" --episode-part $part/$N \
        --grounding panovln --instructions "$TEXTS" --explain --no-view-head \
        --runtime-config "$RUNTIME_CONFIG" --data-root "$DATA_ROOT" --source-root "$HAVLN_SRC" "$@" \
        > "$OUT/logs/$part.out" 2>> "$OUT/logs/$part.err"; do sleep 20; done ) &
done
wait
