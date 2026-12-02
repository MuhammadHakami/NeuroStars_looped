#!/usr/bin/env bash
# Assemble the reproducibility ZIP for the organisers (code + configs + submitted weights; no data).
#   repro/make_package.sh [DEST_DIR]      default $W/package
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$REPO"
DEST=${1:-$W/package}; NAME=NeuroStars_HA-VLN_track2_repro; P=$DEST/$NAME
rm -rf "$P"; mkdir -p "$P/scripts" "$P/lwsp/network" "$P/weights" "$P/repro" "$P/tests"
cp lwsp/*.py "$P/lwsp/"; cp lwsp/network/weights.npz lwsp/network/network.json "$P/lwsp/network/"
cp scripts/{run_lwsp,panovln_server,panovln_model,train_rewriter,collect_rewriter_pairs,make_submission,score_dev,fit_decision_head}.py "$P/scripts/"
cp -r weights/rewriter "$P/weights/"; cp weights/rewrites_test.json "$P/weights/"
cp repro/*.sh repro/*.py repro/Dockerfile "$P/repro/"; cp -r repro/env repro/logs "$P/repro/" 2>/dev/null || true
rm -f "$P/repro/make_package.sh"
cp tests/test_lwsp_*.py "$P/tests/"
cp README.md "$P/README.md"; mkdir -p "$P/docs"; cp -r docs/figures "$P/docs/"
find "$P" -name __pycache__ -prune -exec rm -rf {} +
( cd "$P" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS )
if grep -rIl -E "CODABENCH_TOKEN=|HF_TOKEN=|L2D_TOKEN=|hf_[A-Za-z0-9]{30,}" "$P"; then echo "secret-like string found; aborting"; exit 1; fi
( cd "$DEST" && rm -f "$NAME.zip" && zip -qr "$NAME.zip" "$NAME" )
du -sh "$DEST/$NAME.zip"; echo "package: $DEST/$NAME.zip"
