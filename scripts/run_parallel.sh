#!/usr/bin/env bash
# Usage: run_parallel.sh WORKERS <run_lwsp.py arguments...>   (source env.sh first)
set -euo pipefail
workers=$1; shift
here=$(cd "$(dirname "$0")" && pwd)
pids=()
for ((i = 0; i < workers; i++)); do
  "$W/mm/bin/micromamba" run -n hav313 python "$here/run_lwsp.py" "$@" --worker "$i/$workers" >"/dev/null" 2>"${LOG_DIR:-/tmp}/lwsp-worker-$i.err" &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
[ "$status" -eq 0 ] || { echo "a worker failed; see ${LOG_DIR:-/tmp}/lwsp-worker-*.err" >&2; exit 1; }
"$W/mm/bin/micromamba" run -n hav313 python "$here/run_lwsp.py" "$@" 2>/dev/null | tail -1
