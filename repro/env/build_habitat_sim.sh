#!/usr/bin/env bash
# Habitat-Sim v0.1.7 (git 856d4b08c1a2632626bf0d205bf46471a99502b7) for Python 3.13 on aarch64.
# Before building: git submodule update --init --recursive; check out pybind11 v2.13.6
# (src/deps/pybind11 @ a2e59f0e7065404b44dfe92a28aca47ba1378dc4) and apply habitat-sim-0.1.7.patch.
set -eo pipefail
W=~/Documents/challenge/havln-work; cd $W/habitat-sim
P=$W/mm/envs/hav313
cmake -S src -B build313 -GNinja -DCMAKE_BUILD_TYPE=Release -DBUILD_GUI_VIEWERS=OFF -DTARGET_HEADLESS=ON \
  -DBUILD_TEST=OFF -DBUILD_WITH_BULLET=OFF -DBUILD_DATATOOL=OFF -DBUILD_WITH_CUDA=OFF -DBUILD_PYTHON_BINDINGS=ON \
  -DPYTHON_EXECUTABLE=$P/bin/python -DCMAKE_PREFIX_PATH=$P \
  -DCMAKE_CXX_FLAGS="-include cstdint -include cstring -include limits -w -fpermissive" -DCMAKE_C_FLAGS="-w"
cmake --build build313 -- -k 0
