#!/usr/bin/env bash
# Builds the memory bandwidth benchmark three ways, sequential, OpenMP on
# the host's threads and OpenMP on a GPU, and runs each; with a GPU, also
# bandwidth-process.m, whose kernels a GPU process runs across its teams.
#
#   run.sh [build-dir] [offload-arch]
#
# build-dir is the Merkurius build, ../../../../build-merk by default;
# offload-arch is the GPU's, this machine's by default, as amdgpu-arch finds
# it, and without one the GPU build is left out. BANDWIDTH_ARRAY_SIZE and
# BANDWIDTH_NUM_TIMES pass through to the program; OMP_NUM_THREADS sets the
# host's threads. BANDWIDTH_GPU_ONLY=1 leaves out the two host builds, for a
# GPU run while the host is busy.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
build="$(cd "${1:-$here/../../../../build-merk}" && pwd)"
arch="${2:-$("$build/bin/amdgpu-arch" 2>/dev/null | head -n1)}"
out="${BANDWIDTH_OUT:-$(mktemp -d)}"
merkc="$build/bin/merkc"
# libomp is built in the runtimes' tree, not installed into lib.
omp="$build/runtimes/runtimes-bins/openmp/runtime/src"
libs=("$omp" "$build/lib" "$build/lib/x86_64-unknown-linux-gnu")
flags=()
for d in "${libs[@]}"; do flags+=("-L$d"); done
export LD_LIBRARY_PATH="$(IFS=:; echo "${libs[*]}")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
src="$here/bandwidth.m"

if [[ "${BANDWIDTH_GPU_ONLY:-0}" != 1 ]]; then
  echo "== sequential"
  "$merkc" -O2 -fdo-loops "$src" -o "$out/sequential"
  "$out/sequential"

  echo "== OpenMP, host"
  "$merkc" -O2 -fopenmp -fdo-loops "${flags[@]}" "$src" -o "$out/host"
  OMP_TARGET_OFFLOAD=DISABLED "$out/host"
fi

if [[ -n "$arch" ]]; then
  echo "== OpenMP, GPU ($arch)"
  "$merkc" -O2 -fopenmp -fdo-loops --offload-arch="$arch" "${flags[@]}" "$src" -o "$out/gpu"
  OMP_TARGET_OFFLOAD=MANDATORY "$out/gpu"
  echo "== GPU process ($arch)"
  "$merkc" -O2 -fopenmp -fdo-loops -fprocess-declarations --offload-arch="$arch" \
    "${flags[@]}" "$here/bandwidth-process.m" -o "$out/process"
  # The process's arena holds the three arrays.
  MERK_DEVICE_ARENA_BYTES="${MERK_DEVICE_ARENA_BYTES:-$((4 * 8 * ${BANDWIDTH_ARRAY_SIZE:-33554432} + (64 << 20)))}" \
    "$out/process"
else
  echo "== OpenMP, GPU: skipped, no offload-arch given"
fi
