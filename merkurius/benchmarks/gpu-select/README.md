# Receives between GPU processes

How long a round trip between two GPU processes on one GPU takes, through
receive goals or through receive/5. Each ping carries the pinger's mailbox
and a number, `ping(From, N)`, as Erlang's `{self(), N}` does, and the pong
answers N + 1; a ping is a term that holds a cell, the mailbox, so the
select gives it to the receive goal's cases, which the merk.free pass frees
with what the matcher made of it (docs/INPROGRESS.md, Concurrency in merk,
step 1). The rounds after a warm-up of 1000 are timed on the host, between
the pinger's two reports, which adds a trip from the GPU to the host.

| Case | What it measures |
| --- | --- |
| `goal N` | The pong selects `ping(From, N)` or `finished` with a receive goal, and the pinger its answer |
| `receive5 N` | Both take the next message with `receive(Self, any, infinity, R, !IO)` and switch on it |

`run.sh [build-dir] [offload-arch]` builds the program and runs the cases,
alternating. `GPU_SELECT_ROUNDS` sets the rounds, 100000 by default, and
`GPU_SELECT_RUNS` the runs of each case, 7 by default. The rounds vary by
up to half from run to run, so compare medians.

The numbers are in the design document's Measurements section, "Receive
goals in GPU processes".
