# Spawns

What a spawn costs, at the host and at a GPU: the benchmark that decides
whether a spawn of a known body should start without making and copying
a closure at the host, and without gathering its arguments' words into a
list and an array at a GPU (`docs/INPROGRESS.md`, Concurrency in merk,
step 2 (c2)). Results are in the design document, "Measurements".

    run.sh [build-dir] [offload-arch] [rounds]

- `spawn closure COUNT`: COUNT processes spawned at the host from a
  closure a variable holds, with four ints and a mailbox captured; each
  waits for a message, so that the spawns' time is theirs alone, then
  gets one and ends.
- `spawn kind COUNT`: the same, as a kind written out, `spawn(host,
  waiter(...))`, which is a closure's spawn too today.
- `spawn.erl COUNT`: the baseline, Erlang's spawn of a fun with the same
  captures, on as many schedulers as the Merkurius run has workers.
- `spawn gpu COUNT BATCH`: GPU processes of a kind with four ints and a
  mailbox, spawned at `gpu(0)` in batches; each replies and ends, and a
  batch's replies are collected before the next. The time is split into
  the spawns' calls, at the host, and the waits for the replies.

Host spawns need the address space of their stacks, 64 MB each, so raise
any `ulimit -v`.
