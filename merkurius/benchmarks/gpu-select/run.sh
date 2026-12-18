#!/usr/bin/env bash
# Builds the GPU select benchmark and runs its two cases, alternating, for
# a number of rounds each (README.md): two GPU processes on one GPU playing
# ping-pong through receive goals, and through receive/5 with `any`.
#
#   run.sh [build-dir] [offload-arch]
#
# build-dir is the Merkurius build, ../../../../build-merk by default;
# offload-arch is the GPU's, this machine's first by default, as amdgpu-arch
# finds it. GPU_SELECT_ROUNDS sets the ping-pong rounds of each run, 100000
# by default, and GPU_SELECT_RUNS the runs of each case, 7 by default. Set
# ROCR_VISIBLE_DEVICES to choose the GPU.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
build="$(cd "${1:-$here/../../../../build-merk}" && pwd)"
arch="${2:-$("$build/bin/amdgpu-arch" 2>/dev/null | head -n1)}"
rounds="${GPU_SELECT_ROUNDS:-100000}"
runs="${GPU_SELECT_RUNS:-7}"
out="$(mktemp -d)"
# libomp is built in the runtimes' tree, not installed into lib.
omp="$build/runtimes/runtimes-bins/openmp/runtime/src"
libs=("$omp" "$build/lib" "$build/lib/x86_64-unknown-linux-gnu")
flags=()
for d in "${libs[@]}"; do flags+=("-L$d"); done
export LD_LIBRARY_PATH="$(IFS=:; echo "${libs[*]}")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

"$build/bin/merkc" -O2 -freceive-goal -fprocess-declarations \
  --offload-arch="$arch" "${flags[@]}" "$here/gpu-select.m" \
  -o "$out/gpu-select"
for ((i = 0; i < runs; ++i)); do
  "$out/gpu-select" goal "$rounds"
  "$out/gpu-select" receive5 "$rounds"
done
