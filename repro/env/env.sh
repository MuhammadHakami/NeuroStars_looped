# Native runtime paths: what we sourced as $W/env.sh on the DGX Spark (repro/config.sh ENV_SETUP).
# Expected layout under $W:
#   mm/                  micromamba root with the env "hav313" (repro/env/hav313.environment.yml)
#   habitat-sim/         Habitat-Sim v0.1.7 built in place (repro/env/build_habitat_sim.sh)
#   magnum-py/           the Magnum Python bindings from that build
#   rt/app, rt/havln-challenge   runtime copied from the challenge image (/app, /opt/havln-challenge),
#                        patched for NumPy 2 by repro/env/patch_runtime_numpy2.py
#   src/habitat-lab      Habitat-Lab v0.1.7 source (habitat_baselines)
: "${W:=$HOME/Documents/challenge/havln-work}"
export W MAMBA_ROOT_PREFIX=$W/mm
export PYTHONPATH=$W/habitat-sim:$W/magnum-py:${PYTHONPATH:-}
export LD_LIBRARY_PATH=$W/habitat-sim/habitat_sim/_ext:${LD_LIBRARY_PATH:-}
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
R=$W/rt
mkdir -p "$W/src/baseline-packages" && ln -sfn "$W/src/habitat-lab/habitat_baselines" "$W/src/baseline-packages/habitat_baselines"
export PYTHONPATH=$R/havln-challenge/scoring:$R/havln-challenge/docker/runtime:$R/app:$R/app/VLN-CE:$R/app/habitat-lab:$W/src/baseline-packages:$PYTHONPATH
# dtw has no Python 3.13 build; NDTW is not a challenge metric (repro/env/stubs/dtw.py raises if called)
export PYTHONPATH=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/stubs:$PYTHONPATH
