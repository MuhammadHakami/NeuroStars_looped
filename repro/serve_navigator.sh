#!/usr/bin/env bash
# The frozen PanoVLN navigator as a local socket server (blocks; start it before the workers).
#   repro/serve_navigator.sh [SOCKET]      default /tmp/panovln.sock, batch 12 as in the submission
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$REPO"
PYTHONPATH=$PYPANO:$W/src/PanoVLN:${PYTHONPATH:-} exec $PYNAV scripts/panovln_server.py \
  --source "$W/src/PanoVLN" --model "$PANO_DIR" --batch 12 --socket "${1:-/tmp/panovln.sock}"
