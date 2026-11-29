#!/usr/bin/env bash
# Builds the spawn benchmark and runs it (README.md): spawns of closures and
# of kinds at the host, on one worker and on all, in turns with Erlang's
# spawn on as many schedulers; then GPU processes' spawns at gpu(0) in
# batches of 1, 8 and 32. Each line is a run; the best of the rounds is the
# number to keep.
#
#   run.sh [build-dir] [offload-arch] [rounds]
#
# build-dir is the Merkurius build, ../../../../build-merk by default;
# offload-arch is the GPU's, this machine's by default, as amdgpu-arch finds
# it, and without one the GPU's runs are left out; rounds, 5 by default.
# SPAWN_COUNT sets the host's spawns a run, 100000 by default, and
# SPAWN_GPU_COUNT the GPU's, 1024. On a GPU that drives a display the CU
# mask is half its units, as pipeline/sweep.sh's, unless
# LIBOMPTARGET_AMDGPU_CU_MASK gives one.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
build="$(cd "${1:-$here/../../../../build-merk}" && pwd)"
arch="${2:-$("$build/bin/amdgpu-arch" 2>/dev/null | head -n1)}"
rounds="${3:-5}"
count="${SPAWN_COUNT:-100000}"
gpu_count="${SPAWN_GPU_COUNT:-1024}"
out="${SPAWN_OUT:-$(mktemp -d)}"
omp="$build/runtimes/runtimes-bins/openmp/runtime/src"
libs=("$omp" "$build/lib" "$build/lib/x86_64-unknown-linux-gnu")
flags=()
for d in "${libs[@]}"; do flags+=("-L$d"); done
export LD_LIBRARY_PATH="$(IFS=:; echo "${libs[*]}")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
threads="$(nproc)"

"$build/bin/merkc" -O2 -fprocess-declarations "$here/spawn.m" -o "$out/spawn"
for ((r = 1; r <= rounds; r++)); do
  for workers in 1 "$threads"; do
    for how in closure kind; do
      echo "workers $workers: $(MERK_WORKERS=$workers "$out/spawn" "$how" "$count")"
    done
    echo "workers $workers: $(ERL_FLAGS="+S $workers" escript "$here/spawn.erl" "$count")"
  done
done

if [[ -n "$arch" ]]; then
  "$build/bin/merkc" -O2 -fprocess-declarations --offload-arch="$arch" \
    "${flags[@]}" "$here/spawn.m" -o "$out/spawn-gpu"
  mask="${LIBOMPTARGET_AMDGPU_CU_MASK-$(python3 -I "$here/../../utils/lit/gpu_info.py" unit-mask)}"
  [[ -z "$mask" ]] || export LIBOMPTARGET_AMDGPU_CU_MASK="$mask"
  for ((r = 1; r <= rounds; r++)); do
    for batch in 1 8 32; do
      timeout 120 "$out/spawn-gpu" gpu "$gpu_count" "$batch"
    done
  done
fi
