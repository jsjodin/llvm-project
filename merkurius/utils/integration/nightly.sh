#!/bin/bash
# The nightly integration with upstream LLVM: rebases merkurius/integration,
# fresh from merkurius/main, onto llvm/llvm-project's main, builds it, and runs
# every suite, the GPUs' last. It never pushes, and commits only by the
# rebase. The user reads the summary in the morning and decides whether
# merkurius/main moves.
#
#   nightly.sh
#
# It works in a git worktree and a build of its own, so that it never
# changes the user's checkout or build-merk:
#
#   NIGHTLY_SRC    the worktree, ~/git/merkurius/nightly-src
#   NIGHTLY_BUILD  its build, ~/git/merkurius/build-nightly
#   NIGHTLY_LOGS   a directory a night, ~/git/merkurius/nightly-logs/DATE,
#                  and `latest`, a link to the last
#   NIGHTLY_REPO   the repository, the one this script is in
#   NIGHTLY_UPSTREAM  upstream's URL, llvm/llvm-project on GitHub
#   NIGHTLY_COMPUTE_GPU  ROCm device of the compute GPU, 0 (the RX 9070 XT)
#   NIGHTLY_DISPLAY_GPU  ROCm device of the GPU that drives the display, 1
#                  (the RX 6950 XT), "" for none
#   NIGHTLY_DISPLAY_MASK  its compute units, 0-39
#   NIGHTLY_LAST_STEP  the last step to run, 1 to 5, for trying it; 5
#
# Steps, each with its log; summary.txt says what happened:
#
#   1. Rebase. A conflict that git rerere remembers is resolved as before and
#      listed (rerere.enabled and rerere.autoUpdate must be on); a new one
#      aborts the rebase, and the night ends there.
#   2. Build: all, UnitTests, FlangUnitTests and liboffload's unit tests. A
#      failure ends the night.
#   3. What conflicts miss: runtime/liboffload.h against OffloadAPI.h, and
#      runtime/device/wave.ll's data layout against Clang's for amdgcn.
#   4. Host suites: LLVM, LLVM unit, Flang, Flang unit, ClangIR, Merkurius unit,
#      Merkurius host without the GPU tests.
#   5. GPUs, one test at a time, each with a timeout: the compute GPU's
#      suite, liboffload's unit tests on it, the tests of both GPUs, then the
#      display GPU's suite, last, as a reset there logs the user out. A GPU
#      fault or reset in the kernel's log ends the night.

set -u

repo="${NIGHTLY_REPO:-$(cd "$(dirname "$0")" && git rev-parse --show-toplevel)}"
src="${NIGHTLY_SRC:-$HOME/git/merkurius/nightly-src}"
build="${NIGHTLY_BUILD:-$HOME/git/merkurius/build-nightly}"
logroot="${NIGHTLY_LOGS:-$HOME/git/merkurius/nightly-logs}"
upstream="${NIGHTLY_UPSTREAM:-https://github.com/llvm/llvm-project.git}"
compute="${NIGHTLY_COMPUTE_GPU:-0}"
display="${NIGHTLY_DISPLAY_GPU-1}"
mask="${NIGHTLY_DISPLAY_MASK:-0-39}"
last_step="${NIGHTLY_LAST_STEP:-5}"
jobs="$(nproc)"
export PATH="$HOME/.local/bin:$PATH" # CMake 3.31 or later

log="$logroot/$(date +%Y-%m-%d)"
summary="$log/summary.txt"
mkdir -p "$log"
ln -sfn "$log" "$logroot/latest"
exec 9> "$logroot/.lock"
if ! flock -n 9; then
  echo "nightly.sh: another run holds $logroot/.lock" >&2
  exit 1
fi
: > "$summary"

say() { echo "$*" | tee -a "$summary"; }

# Ends the night after step $1 if NIGHTLY_LAST_STEP says so.
step_done() {
  if [ "$last_step" -le "$1" ]; then
    finish "stopped after step $1 (NIGHTLY_LAST_STEP)"
  fi
}

finish() {
  say ""
  say "Ended $(date '+%F %T'): $1"
  exit "${2:-0}"
}

# The GPU faults and resets in the kernel's log since $1.
gpu_trouble() {
  journalctl -k --since "$1" --no-pager -q 2>/dev/null |
    grep -iE "amdgpu.*(page fault|GPU reset|wedged|oversubscribed|ring .* timeout)"
}

# The counts of a lit run's log, and its failing tests.
lit_result() {
  local counts
  counts=$(grep -E '^  (Passed|Failed|Unresolved|Timed Out|Unsupported)' "$1" |
    tr -s ' ' | sed 's/ ([^)]*)//' | paste -sd, -)
  say "$2: ${counts:-no results, see $(basename "$1")}"
  grep -E '^(FAIL|UNRESOLVED|TIMEOUT):' "$1" | sed 's/^/    /' | head -40 |
    tee -a "$summary" > /dev/null
}

say "Nightly integration, started $(date '+%F %T')"
say "Logs: $log"

# 1. Rebase.
git -C "$repo" fetch --quiet "$upstream" +main:refs/remotes/llvm/main ||
  finish "could not fetch upstream's main" 1
if [ ! -e "$src" ]; then
  git -C "$repo" worktree add --quiet "$src" merkurius/integration ||
    finish "could not make the worktree $src" 1
fi
cd "$src" || finish "no worktree at $src" 1
if [ -n "$(git status --porcelain)" ] || [ -e "$(git rev-parse --git-path rebase-merge)" ]; then
  finish "the worktree $src has changes or a rebase in progress" 1
fi
old_base=$(git merge-base merkurius/main llvm/main)
new_base=$(git rev-parse llvm/main)
yesterday=$(git rev-parse --short merkurius/integration)
git checkout --quiet -B merkurius/integration merkurius/main ||
  finish "could not reset merkurius/integration to merkurius/main" 1
say ""
say "1. Rebase of merkurius/main ($(git rev-parse --short merkurius/main))"
say "   upstream $(git rev-parse --short "$old_base")..$(git rev-parse --short "$new_base"), $(git rev-list --count "$old_base..$new_base") commits"
say "   yesterday's merkurius/integration was $yesterday"
GIT_EDITOR=true git rebase llvm/main > "$log/rebase.log" 2>&1
stops=0
while [ -e "$(git rev-parse --git-path rebase-merge)" ]; do
  stops=$((stops + 1))
  if [ $stops -gt 1000 ]; then
    git rebase --abort
    finish "the rebase stopped more than 1000 times, see rebase.log" 1
  fi
  stopped=$(git log --oneline -1 REBASE_HEAD 2>/dev/null)
  unresolved=$(git diff --name-only --diff-filter=U)
  if [ -n "$unresolved" ]; then
    say "   CONFLICT in $stopped:"
    echo "$unresolved" | sed 's/^/     /' | tee -a "$summary" > /dev/null
    git rebase --abort
    git checkout --quiet merkurius/integration 2>/dev/null
    finish "a new conflict; merkurius/integration is merkurius/main again" 1
  fi
  if git diff --cached --quiet; then
    say "   $stopped: empty, upstream has it; skipped"
    GIT_EDITOR=true git rebase --skip >> "$log/rebase.log" 2>&1
  else
    say "   $stopped: resolved as before (rerere):"
    git diff --cached --name-only | sed 's/^/     /' | tee -a "$summary" > /dev/null
    GIT_EDITOR=true git rebase --continue >> "$log/rebase.log" 2>&1
  fi
done
if ! git merge-base --is-ancestor llvm/main HEAD; then
  git checkout --quiet -B merkurius/integration merkurius/main
  finish "the rebase did not finish, see rebase.log" 1
fi
say "   merkurius/integration is $(git rev-parse --short HEAD)"
step_done 1

# 2. Build.
say ""
say "2. Build ($build)"
if [ ! -e "$build/build.ninja" ]; then
  cmake -G Ninja -S "$src/llvm" -B "$build" \
    -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_ASSERTIONS=ON \
    -DBUILD_SHARED_LIBS=ON -DLLVM_CCACHE_BUILD=ON -DLLVM_PARALLEL_LINK_JOBS=8 \
    -DLLVM_ENABLE_PROJECTS="mlir;clang;lld;flang" \
    -DLLVM_ENABLE_RUNTIMES="openmp;compiler-rt;offload" \
    -DLLVM_TARGETS_TO_BUILD="X86;AMDGPU;AArch64" -DCLANG_ENABLE_CIR=ON \
    -DLLVM_EXTERNAL_PROJECTS=merkurius \
    -DLLVM_EXTERNAL_MERKURIUS_SOURCE_DIR="$src/merkurius" \
    -DLLVM_ENABLE_PER_TARGET_RUNTIME_DIR=ON \
    -DLLVM_RUNTIME_TARGETS="default;amdgcn-amd-amdhsa" \
    -DRUNTIMES_amdgcn-amd-amdhsa_LLVM_ENABLE_RUNTIMES="libc;openmp" \
    -DRUNTIMES_amdgcn-amd-amdhsa_LLVM_ENABLE_PER_TARGET_RUNTIME_DIR=ON \
    -DCOMPILER_RT_BUILD_SANITIZERS=ON \
    -DOFFLOAD_TESTS_FORCE_AMDGPU_ARCH=gfx1201 \
    -DCMAKE_INSTALL_PREFIX="$build/install" > "$log/configure.log" 2>&1 ||
    finish "configure failed, see configure.log" 1
fi
started=$SECONDS
ninja -C "$build" -k 0 > "$log/build.log" 2>&1 &&
  ninja -C "$build" -k 0 UnitTests FlangUnitTests >> "$log/build.log" 2>&1 &&
  ninja -C "$build/runtimes/runtimes-bins" -k 0 OffloadUnitTests \
    >> "$log/build.log" 2>&1
if [ $? -ne 0 ]; then
  grep -E '^FAILED:|error:' "$log/build.log" | head -20 | sed 's/^/   /' |
    tee -a "$summary" > /dev/null
  finish "the build failed, see build.log" 1
fi
say "   built in $(( (SECONDS - started) / 60 )) minutes"
step_done 2

# 3. What conflicts miss.
say ""
say "3. What conflicts miss"
python3 -I "$src/merkurius/utils/integration/check-liboffload-header.py" \
  "$src/merkurius/runtime/liboffload.h" \
  "$build/runtimes/runtimes-bins/offload/liboffload/API" "$build/bin/clang++" \
  > "$log/liboffload-header.log" 2>&1
say "   $(tail -1 "$log/liboffload-header.log")"
theirs=$(echo | "$build/bin/clang" -cc1 -triple amdgcn-amd-amdhsa -emit-llvm -o - -x c - |
  grep '^target datalayout')
ours=$(grep '^target datalayout' "$src/merkurius/runtime/device/wave.ll")
if [ "$theirs" = "$ours" ]; then
  say "   wave.ll: its data layout is amdgcn's"
else
  say "   wave.ll: DATA LAYOUT DIFFERS"
  say "     ours:   $ours"
  say "     theirs: $theirs"
fi
step_done 3

# 4. Host suites.
say ""
say "4. Host suites"
lit="timeout 14400 $build/bin/llvm-lit -v -j$jobs"
$lit "$src/llvm/test" > "$log/llvm.log" 2>&1
lit_result "$log/llvm.log" "   LLVM"
$lit "$build/test/Unit" > "$log/llvm-unit.log" 2>&1
lit_result "$log/llvm-unit.log" "   LLVM unit"
$lit "$src/flang/test" > "$log/flang.log" 2>&1
lit_result "$log/flang.log" "   Flang"
$lit "$build/tools/flang/test/Unit" > "$log/flang-unit.log" 2>&1
lit_result "$log/flang-unit.log" "   Flang unit"
$lit "$src/clang/test/CIR" > "$log/cir.log" 2>&1
lit_result "$log/cir.log" "   ClangIR"
ninja -C "$build" check-merkurius-unit > "$log/merkurius-unit.log" 2>&1
lit_result "$log/merkurius-unit.log" "   Merkurius unit"
$lit --filter-out='-(gpu|two-gpus)\.test$' "$src/merkurius/test" \
  > "$log/merkurius-host.log" 2>&1
lit_result "$log/merkurius-host.log" "   Merkurius host"
step_done 4

# 5. GPUs, the display's last.
say ""
say "5. GPUs, one test at a time"
gpu_tests=$(find "$src/merkurius/test" -name '*-gpu.test' | sort)
two_gpu_tests=$(find "$src/merkurius/test" -name '*-two-gpus.test' | sort)

# Runs each of $2 alone with lit into $1's log, with the environment
# that follows; stops at a GPU fault or reset.
run_one_by_one() {
  local name=$1 tests=$2 t since
  shift 2
  : > "$log/$name.log"
  for t in $tests; do
    since=$(date '+%F %T')
    env "$@" timeout 900 $build/bin/llvm-lit -v "$t" >> "$log/$name.log" 2>&1
    echo "exit $? $t" >> "$log/$name.log"
    if gpu_trouble "$since" > "$log/$name-fault.log"; then
      say "   $name: GPU FAULT OR RESET at $(basename "$t"):"
      head -5 "$log/$name-fault.log" | sed 's/^/     /' | tee -a "$summary" > /dev/null
      return 1
    fi
    rm -f "$log/$name-fault.log"
  done
}

# A summary line of a one-by-one run, and its failing tests.
gpu_result() {
  say "   $2: $(grep -c '^PASS' "$1") passed, $(grep -c '^FAIL' "$1") failed, $(grep -c '^UNSUPPORTED' "$1") unsupported, $(grep -c '^exit 124' "$1") timed out"
  grep -E '^(FAIL|UNRESOLVED):|^exit 124' "$1" | sed 's/^/    /' |
    tee -a "$summary" > /dev/null
}

run_one_by_one gpu-compute "$gpu_tests" ROCR_VISIBLE_DEVICES="$compute" ||
  finish "a GPU fault; nothing more ran" 1
gpu_result "$log/gpu-compute.log" "Compute GPU (device $compute)"

since=$(date '+%F %T')
: > "$log/offload-unit.log"
for t in "$build"/runtimes/runtimes-bins/offload/unittests/OffloadAPI/*.unittests; do
  PATH="$build/bin:$PATH" ROCR_VISIBLE_DEVICES="$compute" timeout 900 "$t" \
    >> "$log/offload-unit.log" 2>&1
  echo "exit $? $t" >> "$log/offload-unit.log"
done
say "   liboffload unit (device $compute): $(grep -E '^\[  PASSED  \]' "$log/offload-unit.log" | awk '{s += $4} END {print s + 0}') passed, $(grep -E '^\[  SKIPPED \] [0-9]' "$log/offload-unit.log" | awk '{s += $4} END {print s + 0}') skipped, $(grep -E '^\[  FAILED  \] [0-9]' "$log/offload-unit.log" | awk '{s += $4} END {print s + 0}') failed"
grep -E '^\[  FAILED  \] [A-Za-z]' "$log/offload-unit.log" | sed 's/^/    /' |
  tee -a "$summary" > /dev/null
if gpu_trouble "$since" > /dev/null; then
  finish "a GPU fault in liboffload's unit tests; nothing more ran" 1
fi

if [ -z "$display" ]; then
  finish "done, without a display GPU"
fi
# The CU mask holds the display GPU to its half; the other ignores it.
run_one_by_one two-gpus "$two_gpu_tests" LIBOMPTARGET_AMDGPU_CU_MASK="$mask" ||
  finish "a GPU fault; the display GPU's suite did not run" 1
gpu_result "$log/two-gpus.log" "Both GPUs"

run_one_by_one gpu-display "$gpu_tests" ROCR_VISIBLE_DEVICES="$display" \
  LIBOMPTARGET_AMDGPU_CU_MASK="$mask" || finish "a GPU fault" 1
gpu_result "$log/gpu-display.log" "Display GPU (device $display, units $mask)"

finish "done"
