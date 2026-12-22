# try-goals

What a try goal costs on the host. `try_goals.m` runs N try goals in a loop
for each kind that code generation makes `merk.try`: det, semidet and with
io. A fourth loop is det with a goal that throws in every 1000th
iteration. Each goal calls a procedure that is not inlined, so what is
measured is the try around it: the runtime's entry, which saves the
callee-saved registers and the FP control words and pushes a TryFrame, and
what code generation puts around it.

`run.sh` builds the program with two merkc builds, the build and the
install by default, and runs both in turns, to compare the code of try
goals before and after a change.

    run.sh [new-build-dir] [old-dir] [N] [R] [rounds]

## Measurements

2026-12-22, on top of 59d1d2f0acfb, x86-64 host, best of 10 runs of 10^7 try
goals, ns a try goal (three rounds agree within 0.4 ns). Old: the library's
`try` and `try_io` with a heap closure, an outputs tuple and an
`exception_result` cell. New: `merk.try`, with the goal's environment in
the caller's frame.

| loop    | old   | new  |
|---------|-------|------|
| det     | 13.75 | 8.87 |
| semidet | 12.21 | 9.06 |
| io      | 12.44 | 8.66 |
| throw   | 12.90 | 9.12 |

Later the same day, with tries whose goal cannot throw removed
(`RemoveTries`): the io loop's goal, `bump`, cannot throw, and its try
went from 8.66 to 1.33 ns; the others, whose goals check for division by
zero or throw, are unchanged.
