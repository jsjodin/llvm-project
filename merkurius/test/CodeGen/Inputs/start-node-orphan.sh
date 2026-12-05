# Runs PROGRAM orphan [MASK] (process-start-node.m), which starts a node, on
# whose GPU, with the units of the mask, a persistent kernel runs if a mask
# is given, and prints its process id; kills the starter with SIGKILL; and
# says whether the node ends, as its standard input does, within ten seconds.
program=$1
shift
out=$(mktemp)
"$program" orphan "$@" > "$out" 2>&1 &
starter=$!
pid=
for _ in $(seq 1 200); do
  pid=$(sed -n 's/^node pid \([0-9]*\)$/\1/p' "$out")
  [ -n "$pid" ] && break
  sleep 0.1
done
if [ -z "$pid" ]; then
  echo "no node pid:"
  cat "$out"
  kill -9 "$starter"
  rm -f "$out"
  exit 1
fi
kill -9 "$starter"
wait "$starter" 2> /dev/null
rm -f "$out"
for _ in $(seq 1 100); do
  if ! kill -0 "$pid" 2> /dev/null; then
    echo "the node ended with its starter"
    exit 0
  fi
  sleep 0.1
done
echo "the node $pid still runs"
kill -9 "$pid"
exit 1
