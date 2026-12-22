#!/usr/bin/env bash
# Builds try_goals.m with two merkc builds, at -O2, and runs them in turns,
# to compare the code of try goals before and after a change (README.md).
#
#   run.sh [new-build-dir] [old-dir] [N] [R] [rounds]
#
# new-build-dir is the Merkurius build, ../../../../build-merk by default;
# old-dir is another build or install, ../../../../install-merk by default;
# each loop has N try goals, 10000000, and its best of R runs, 10, is
# printed; rounds, each a run of both programs, 3.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
new="$(cd "${1:-$here/../../../../build-merk}" && pwd)"
old="$(cd "${2:-$here/../../../../install-merk}" && pwd)"
n="${3:-10000000}"
r="${4:-10}"
rounds="${5:-3}"
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
"$new/bin/merkc" -O2 "$here/try_goals.m" -o "$out/new"
"$old/bin/merkc" -O2 "$here/try_goals.m" -o "$out/old"
for ((k = 1; k <= rounds; k++)); do
  echo "round $k"
  echo "old ($old)"; "$out/old" "$n" "$r"
  echo "new ($new)"; "$out/new" "$n" "$r"
done
