#!/bin/bash
# Checks merkurius-mode's indentation: layout-2.m, stripped of its
# indentation, must come back the same with an offset of 2, and every test
# file of Merkurius, written in Mercury's library layout, is re-indented
# with an offset of 4 and the lines that would change counted (SHOW=1
# prints them). Needs Emacs 27 or later.
#
#   utils/emacs/check.sh
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
emacs --batch -Q -L "$here" -l "$here/reindent.el" 2 \
  "$here/layout-2.m" "$out/layout-2.m" 2> /dev/null
if diff -u "$here/layout-2.m" "$out/layout-2.m"; then
  echo "layout-2.m: re-indented the same"
else
  echo "layout-2.m: re-indented differently" >&2
  exit 1
fi
mapfile -t files < <(find "$here/../../test" -name '*.m' | sort)
emacs --batch -Q -L "$here" -l "$here/check-indent.el" 4 "${files[@]}" 2>&1 |
  grep -vE '^(Indenting region|Loading)'
