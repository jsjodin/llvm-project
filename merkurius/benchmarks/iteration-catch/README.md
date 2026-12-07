# iteration-catch

What catching exceptions in a host parallel loop costs (design document,
Loops, "Exceptions"). A loop whose body may throw runs its iterations in
blocks, each through `merk_try_iteration`, a try entry, so that the first
exception in the loop's order can be thrown again after the join. A body
that cannot throw is called directly.

`iteration_catch.m` has two loops, each twice:

- `pi`: the midpoint rule with a `+` reduction, compute bound.
- `map`: `A[I] := X[I] / (Y[I] + 1.0)`, memory bound and vectorizable.

The *checked* loops use float `/`, which throws on division by zero, so
their blocks catch. The *unchecked* ones use `float.unchecked_quotient`, so
their bodies are called directly. `iteration_catch.c` is the same loops in C
with OpenMP and no check. `iteration_catch.cpp` is the checked loops in C++,
with a `try` in each iteration, and in C with a hand-written check: the bar
for the checked loops.

    run.sh [build-dir] [N] [R] [rounds]

`pi` runs N iterations (50000000 by default) and `map` N/5. Each loop
prints the best of R runs (10), in nanoseconds an iteration, with a
checksum that must match C's. Each round runs the three programs (3
rounds).
`OMP_NUM_THREADS` and `OMP_PROC_BIND` pass through. For the check's cost
without the catch, build `iteration_catch.m` without `-fopenmp`.

The numbers are in the design document, Measurements, "Catching in parallel
loops".
