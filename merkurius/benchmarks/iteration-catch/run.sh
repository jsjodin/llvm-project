#!/usr/bin/env bash
# Builds iteration_catch.m with merkc, and iteration_catch.c and
# iteration_catch.cpp with the same build's clang, all at -O2 with OpenMP,
# and runs them in turns (README.md).
#
#   run.sh [build-dir] [N] [R] [rounds]
#
# build-dir is the Merkurius build, ../../../../build-merk by default; pi
# has N iterations, 50000000, and the map N/5; each loop's best of R runs,
# 10, is printed; rounds, each a run of the three programs, 3.
# OMP_NUM_THREADS and OMP_PROC_BIND pass through.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
build="$(cd "${1:-$here/../../../../build-merk}" && pwd)"
n="${2:-50000000}"
r="${3:-10}"
rounds="${4:-3}"
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
omp="$build/runtimes/runtimes-bins/openmp/runtime/src"
libs=("$omp" "$build/lib" "$build/lib/x86_64-unknown-linux-gnu")
flags=()
for d in "${libs[@]}"; do flags+=("-L$d"); done
export LD_LIBRARY_PATH="$(IFS=:; echo "${libs[*]}")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$build/bin/merkc" -O2 -fopenmp -fdo-loops "${flags[@]}" "$here/iteration_catch.m" \
  -o "$out/merkurius"
"$build/bin/clang" -O2 -fopenmp "${flags[@]}" "$here/iteration_catch.c" -o "$out/c"
"$build/bin/clang++" -O2 -fopenmp "${flags[@]}" "$here/iteration_catch.cpp" \
  -o "$out/cpp"
for ((k = 1; k <= rounds; k++)); do
  echo "round $k"
  "$out/merkurius" "$n" "$r"
  "$out/c" "$n" "$r"
  "$out/cpp" "$n" "$r"
done
