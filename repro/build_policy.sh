#!/usr/bin/env bash
# STEP 1 — the LoopedWSP policy, from scratch. Every one of its 667,506 weights is constructed
# analytically (wavefront path search, parent pointers, corridor probes, action read-out); there is
# no training and no data. Output is bit-identical to the shipped lwsp/network (checked below).
#   repro/build_policy.sh [OUT]      default $W/repro/trained/network
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$REPO"
OUT=${1:-$W/repro/trained/network}
$PY -m lwsp.build_weights "$OUT"
$PY - "$OUT" <<'PY'
import json, sys
import numpy as np
a, b = np.load("lwsp/network/weights.npz"), np.load(sys.argv[1] + "/weights.npz")
same = sorted(a.files) == sorted(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files)
same &= json.load(open("lwsp/network/network.json")) == json.load(open(sys.argv[1] + "/network.json"))
print("policy weights identical to the submitted lwsp/network" if same else "WARNING: policy weights differ")
PY
