#!/usr/bin/env bash
# Builds the ping-pong latency benchmark and runs its measurements: node
# 1's main and node 1's target region, each against node 2 over TCP on
# loopback and against an echo thread in node 1; and the floors under them,
# plain C round trips over TCP, through condition variables, and over a
# GPU's RPC server (README.md).
#
#   run.sh [build-dir] [offload-arch]
#
# build-dir is the Merkurius build, ../../../../build-merk by default;
# offload-arch is the GPU's, this machine's by default, as amdgpu-arch finds
# it, and without one the GPU's measurements are left out. PINGPONG_ROUNDS
# sets the rounds, 10000 by default. The runs with a process on each node
# are a job of two nodes that utils/merkrun starts, node 0 spawning the echo
# on node 1. PINGPONG_PROCESS_MASK is the GPU's compute units for them, 0-7
# by default, which merkrun splits, four each: they measure messages, not
# throughput.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
build="$(cd "${1:-$here/../../../../build-merk}" && pwd)"
arch="${2:-$("$build/bin/amdgpu-arch" 2>/dev/null | head -n1)}"
rounds="${PINGPONG_ROUNDS:-10000}"
out="${PINGPONG_OUT:-$(mktemp -d)}"
process_mask="${PINGPONG_PROCESS_MASK:-0-7}"
# libomp is built in the runtimes' tree, not installed into lib.
omp="$build/runtimes/runtimes-bins/openmp/runtime/src"
libs=("$omp" "$build/lib" "$build/lib/x86_64-unknown-linux-gnu")
flags=()
for d in "${libs[@]}"; do flags+=("-L$d"); done
export LD_LIBRARY_PATH="$(IFS=:; echo "${libs[*]}")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
llvm="$(cd "$here/../../.." && pwd)"
merkrun=(python3 -I "$here/../../utils/merkrun" -n 2 --output plain)

"$build/bin/clang" -O2 "$here/tcp-floor.c" -o "$out/tcp-floor"
"$build/bin/clang" -O2 "$here/condvar-floor.c" -lpthread -o "$out/condvar-floor"

if [[ -n "$arch" ]]; then
  "$build/bin/merkc" -O2 -fopenmp -fprocess-declarations \
    --offload-arch="$arch" "${flags[@]}" "$here/pingpong.m" -o "$out/pingpong"
  "$build/bin/clang++" -O2 -std=c++17 -fopenmp --offload-arch="$arch" \
    -I"$llvm/libc" "${flags[@]}" "$here/rpc-floor.cpp" -o "$out/rpc-floor"
  export OMP_TARGET_OFFLOAD=MANDATORY
  python3 -I "$here/pair.py" "$out/pingpong" cpu "$rounds"
  python3 -I "$here/pair.py" "$out/pingpong" gpu "$rounds"
  echo "gpu below: with node 2 also on the GPU, another process"
  python3 -I "$here/pair.py" "$out/pingpong" gpu "$rounds" partner-gpu
  echo "a process on each node, at the host, then on the GPU"
  "${merkrun[@]}" "$out/pingpong" processes host host "$rounds"
  "${merkrun[@]}" --cu-mask "$process_mask" \
    "$out/pingpong" processes gpu gpu "$rounds"
  "${merkrun[@]}" --cu-mask "$process_mask" \
    "$out/pingpong" processes gpu host "$rounds"
  "$out/pingpong" cpu-local "$rounds"
  "$out/pingpong" gpu-local "$rounds"
  "$out/tcp-floor" "$rounds"
  "$out/condvar-floor" "$rounds"
  "$out/rpc-floor" "$rounds"
else
  "$build/bin/merkc" -O2 -fprocess-declarations "$here/pingpong.m" \
    -o "$out/pingpong"
  python3 -I "$here/pair.py" "$out/pingpong" cpu "$rounds"
  "${merkrun[@]}" "$out/pingpong" processes host host "$rounds"
  "$out/pingpong" cpu-local "$rounds"
  "$out/tcp-floor" "$rounds"
  "$out/condvar-floor" "$rounds"
  echo "the GPU's measurements: skipped, no offload-arch given"
fi
