# Experiment results

Results of the runs listed in `experiments.txt`, as they come in. Each entry
says what was run, on what, and what it shows. A result moves to
`INPROGRESS.md` once it leads to an action. Its numbers go to the design
document's Measurements, or to the INPROGRESS entry of a design still open:
the r11 runs of 2026-11-20 are there (Shallow water, second order; SERGHEI's
shallow water, ported; Monte Carlo transport against Quicksilver; UTS on one
GPU; and in INPROGRESS, Direct sends and GPU processes that run loops).

## r11 (gfx90a), 2026-11-20

Setup:
- llvm-project at 987ff6231755 (`merkurius/spills`), with `build-merk` rebuilt
  from it.
- `merkurius-serghei-swe` at 4712169.
- SERGHEI at 2728883, built by `scripts/build-serghei.sh gfx90a`.
- One MI250 die, 104 CUs (GPU 4; r11's GPUs are MI250s, not MI250Xs as
  2e and 3's commit messages say) through `with-gpus.py --gpus 4`. Another user's jobs
  were on GPUs 0–3, and 4–7 were idle.

### 1. SERGHEI dam break: faces-once on the gfx90a

```
scripts/compare-dambreak.sh gfx90a 2048 5
```

Circular dam break, 2048², 8 s, 5 rounds. Times are medians of the average
step.

| Program | ms per step | vs SERGHEI |
|---|---|---|
| SERGHEI (Kokkos, HIP), `swe.solve` timer | 2.605 | 1.00× |
| Port, kernel 0 (each face's solver twice) | 1.746 | 1.49× |
| Port, kernel 2, tiles of 32 | 2.832 | 0.92× |
| Port, kernel 2, tiles of 64 | 3.068 | 0.85× |

- **Results match:** all four take 252 steps to volume 1.443898750e+06 m³.
- **Spread across rounds:** the port's flux time varied by 1–3%. Kernel 0 took
  1.304–1.306 ms, kernel 2/32 2.36–2.42 ms and kernel 2/64 2.57–2.66 ms.
- **SERGHEI's whole run** is 15.905 ms per step. Its `swe.solve` timer, used in
  the table, leaves out the volume sum each step and its output, so the table
  shows SERGHEI's best case.
- **Faces-once reverses on the gfx90a:** on the gfx1030 kernel 2 was 1.64×
  faster than kernel 0. Here kernel 0 is 1.62× faster than kernel 2 with tiles
  of 32.
- **The port is ahead of SERGHEI:** kernel 0 beats SERGHEI's best case by
  1.49×.

Open:
- Why kernel 2 loses here. Not checked yet. One guess is that its state per
  tile costs registers or LDS, and with fp64 and wave64 that cuts occupancy.
- The compiler work in INPROGRESS.md, "Each shared call once a tile, by the
  compiler", was waiting on this run. This result undercuts the reason for it
  on the gfx90a.

Logs: `merkurius-serghei-swe/results/dambreak-gfx90a-2048-20261120-055751`
(not in git).

### 2. SERGHEI valley flood: stopped, SERGHEI stalls

```
scripts/compare-valley.sh gfx90a 2048 3
```

Valley flood, 2048², 600 s; 527,864 of the cells (12.6%) start wet. No
numbers yet: the first run, SERGHEI's (default build, with FMA), never
finished, so the run was stopped.

- **SERGHEI's time step went to exactly 0** between iterations 6000 and
  7000. Simulated time froze at 470.269601950454 s.
- **The first 6000 steps were normal:** dt fell steadily from 0.089 s to
  0.064 s.
- **It then ran 125,000 more iterations** without moving, about 5 minutes
  in all, and was killed.
- **The port didn't run:** the script runs SERGHEI first.
- **Not checked yet:** why SERGHEI's step hits 0 here. On the gfx1030 the port
  matched SERGHEI's no-FMA build (`SERGHEI_VARIANT=nofma`), and the two
  builds take different steps on this case.

Logs: `merkurius-serghei-swe/results/valley-gfx90a-2048-20261120-060800`
(not in git).

### 2b. Valley flood: the port alone, and SERGHEI without FMA

```
MERK_CONFIGS="SWE_KERNEL=0;SWE_KERNEL=2 SWE_TILE=32;SWE_KERNEL=3 SWE_TILE=32" \
  scripts/time-port.sh gfx90a 3 2048 3                             # GPU 4
SERGHEI_VARIANT=nofma SERGHEI_CMAKE_FLAGS=-DCMAKE_CXX_FLAGS=-ffp-contract=off \
  scripts/build-serghei.sh gfx90a
HSA_XNACK=1 build/gfx90a-nofma/bin/serghei build/valley-2048/ <out>/ 1   # GPU 6
```

These runs took the place of item 2's script. The port ran alone, and SERGHEI
without FMA ran once on another package. The port run was stopped after round
2's kernel 2, because each kernel-3 run took 4 minutes. The times below are
from round 1. Round 2 gave the same steps and checksum, and kernels 0 and 2
were within 0.3% of round 1.

| Program | Steps | ms per step | Fluxes only | vs SERGHEI-nofma |
|---|---|---|---|---|
| SERGHEI-nofma, `swe.solve` | 7182 | 2.046 | | 1.00× |
| SERGHEI-nofma, whole run | 7182 | 3.056 | | |
| Port, kernel 0 | 7270 | 1.105 | 0.796 | 1.85× |
| Port, kernel 2, tiles of 32 | 7270 | 2.187 | 1.858 | 0.94× |
| Port, kernel 3, tiles of 32 | 7270 | **32.409** | 1.167 | 0.06× |

- **SERGHEI without FMA finishes:** it reaches 600 s in 7182 steps, at the
  same volume as the port, 1.265744941e+08 m³. Its default build stalls at
  470 s (item 2), so FMA rounding is the likely trigger.
- **Steps differ by 1.2%:** the port takes 7270 steps and SERGHEI-nofma 7182.
  That's the cube-root ulp difference already known from the gfx1030, so the
  times are compared per step.
- **Kernel 0 beats SERGHEI-nofma's best case by 1.85×.**
- **Kernel 2 again loses to kernel 0,** by 1.98× here, as in the dam break.
- **Kernel 3 is broken on the gfx90a:** its fluxes take 1.167 ms a step,
  which is 37% less than kernel 2's, over 43.2% of the 4096 tiles. But its
  whole step takes 32.4 ms. The other 31 ms is spent outside the fluxes,
  probably in the bookkeeping for the active tiles. On the gfx1030, kernel
  3's whole step was 5.26 ms against kernel 2's 6.18 ms.

Open:
- ~~Where kernel 3's 31 ms a step goes.~~ Found, see 2c.
- Why kernels 2 and 3 lose to kernel 0 on the gfx90a (item 1).

Logs: `merkurius-serghei-swe/results/port-gfx90a-3-2048-*` and
`results/valley-nofma-gfx90a-2048-20261120-061636` (not in git).

### 2c. Kernel 3's lost time: a GPU malloc for every tile

Scratch copies of the port, timed with `MERK_SOURCE=<copy> scripts/time-port.sh
gfx90a 3 <N> 1` (builds at -O2), one each on GPUs 4–7. The copies are in the
session scratchpad, not in git.

**Where:** with the step's timer moved to after `update_tiles`, it covered
32.58 of the 32.61 ms. So `update_tiles` takes about 31.4 ms a step, and
`activate` about 0.03 ms.

**Not the reductions:** at 1024², with the wet flag's integer `max` changed
to a float `max`, a step took 7.60 ms, against 7.78 ms for the original.
With that reduction removed, every tile ran and a step took 16.6 ms. The
cost grows with the number of tiles that run.

**Cause:** `tile_update`'s inner `parallel do` calls `cell(P, ...)`, so its
body captures the parameter record `P`: 11 words, 88 bytes. merkc boxes the
record with `merk_device_alloc` to pass it to the team loop, once per tile.
`tile_faces` and `tile_cells` pass scalars and don't allocate. The `-O2` IR
keeps the call. In a worker team's first wave, `merk_device_alloc` goes to
`NewBlock` (runtime/device/device.cpp), whose costs are:
- **GPU malloc:** libc's `malloc` on the GPU, through `RawAllocate`, which
  the runtime's own comment puts at some microseconds each. All the teams
  call it at once.
- **One shared list:** every block is pushed onto it with a compare-and-swap.
- **Never freed:** `merk_device_free` does nothing for a team block until the
  process ends. That's about 1770 blocks a step at 2048², about 13 million in
  a run of 7270 steps.

Kernel 2's flat `update` also boxes `P`, but once per step, in the
process's own wave, from its cache of small blocks.

**Check (copy E):** `cell` takes `n`, `dx` and `hmin` as scalars inside
`tile_update`. That's a measurement copy only, not a fix. Its tile_update
has no allocation in the IR. Steps and checksums are the same as the
original's.

| Valley flood, step (ms) | 1024² | 2048² |
|---|---|---|
| Kernel 0 | | 1.105 |
| Kernel 2, tiles of 32 | 0.730 | 2.187 |
| Kernel 3, original | 7.775 | 32.409 |
| Kernel 3, copy E | **0.603** | **1.564** |

- **Kernel 3 works on the gfx90a without the allocation:** it is 1.21× faster
  than kernel 2 at 1024² and 1.40× at 2048², against 1.15× at 2048² on the
  gfx1030.
- **It still loses to kernel 0:** 1.564 ms against 1.105 ms at 2048². That's
  item 1's question about the tiled kernels.

Fixes to choose from (not done):
1. **merkc:** pass a record that fits in the loop's words (32) by value, as
   scalars, instead of boxing it. That removes the allocation for any
   loop that captures a small record.
2. **Runtime:** make a team's first-wave cells cheap and reclaimed. For
   example, bump them from the team's own region and reset it each
   iteration, as group-private arrays are. That also stops the growth of
   memory for the process's lifetime.

Both are worth doing. 1 removes the cost here, and 2 covers the cases 1
can't, such as a record too large for the loop's words, or a cell that's
really made in the body.

### 2d. Fix 1: merkc passes a flat record a word for each field

merkc now splits a flat record that a loop in a GPU process takes into one
word per field, for every kind of loop (`LoopRecord`,
lib/CodeGen/MLIRGenProcesses.cpp). It takes the record apart with
`merk.deconstruct` before the loop's words, and the rounds make it again
with `merk.construct` for each call of the body. A flat record here has
one constructor, no hidden fields, and at least two fields that are all
integers or floats. Lowering keeps such records by value, so neither side
makes a cell. Other records still go as one boxed word. In the port's
`-O2` process IR, all six 88-byte boxings of `P` are gone. Test:
`test/CodeGen/process-loop-records.m` and `-gpu.test`.

A/B on GPU 4: the unchanged port built by the previous and the new code
generator, alternating, 3 rounds each (kernel 3 old: 1 round), 2048²,
median ms a step. Every pair gave the same checksum.

| Case and kernel | Before | After | After / before |
|---|---|---|---|
| Dam break, kernel 0 | 1.742 | 1.723 | 0.99 |
| Dam break, kernel 2, tiles of 32 | 2.859 | 3.154 | **1.10** |
| Dam break, kernel 2, tiles of 64 | 3.029 | 3.017 | 1.00 |
| Valley, kernel 0 | 1.104 | 1.098 | 0.99 |
| Valley, kernel 2, tiles of 32 | 2.202 | 2.219 | 1.01 |
| Valley, kernel 3, tiles of 32 | 30.597 | **1.569** | 0.05 |

- **Kernel 3 is fixed:** it is now 1.40× faster than kernel 2 on the valley,
  with the same steps and checksum. That matches the hand-edited copy E
  (1.564 ms).
- **The dam break's kernel 2 with tiles of 32 is 10% slower, but the fix
  doesn't cause it.** Copy E only changes `tile_update`'s source, and the
  previous compiler builds it the same way. Built that way, E was just as
  slow: 3.07 ms against 2.87 for the original (4 runs each). That loop's
  generated code is almost the same before and after: `merk_process_loop`'s
  IR differs by 18 `readfirstlane` calls and one alloc/free pair. Splitting
  records only for team loops didn't help either (3.115 ms).
- **What it is:** every loop body of the module is inlined into one function,
  `merk_process_loop`. Changing kernel 3's code shifts the register
  allocation and layout of kernel 2's code, which runs at about 10% different
  speeds with tiles of 32 and 16. Kernel 2 with tiles of 16, whose faces fit
  in LDS, was also slower: 3.78 against 4.40 ms, with more spread. The
  alignment experiment's ±1.5% (2026-11-20, gfx1030) looks like the same
  kind of effect.

Open, found on the way:
- **Fragile code generation:** the loops of a module share one function, so
  any change to one loop can move another's speed by 10%. Each loop's
  cases could be kept apart, for example by not inlining a loop's rounds
  into `merk_process_loop`'s switch. Not tried.
- **Group-private fallback:** a group-private array that doesn't fit in LDS
  falls back to libc's GPU malloc and free, once per iteration
  (`GroupAllocate`, runtime/device/device.cpp). Kernel 2's face array is
  101 KB with tiles of 32 and 400 KB with tiles of 64, against 64 KB of
  LDS, so it pays that every tile in every step. That could be part of why
  kernel 2 loses to kernel 0 on the gfx90a (item 1).
- **Fix 2 (runtime) is still open:** a team's first wave that really makes a
  cell in a distribute body still goes to the GPU's malloc and keeps the
  block until the process ends.

### 2e. SERGHEI against the port, alternating, after fix 1

```
scripts/compare-dambreak.sh gfx90a 2048 5                         # GPU 4
SERGHEI_VARIANT=nofma scripts/compare-valley.sh gfx90a 2048 3     # GPU 6
```

In each round SERGHEI and the port took turns on one GPU. The port was
built by merkc with fix 1 (2d). The dam break ran on GPU 4 and the valley
on GPU 6, at the same time, on different packages. The baseline is
SERGHEI's default build for the dam break, and its no-FMA build for the
valley, whose default build stalls (item 2). Times are medians; the spread
across rounds is at most 1.8%.

| 2048², ms a step | Dam break (252 steps) | vs SERGHEI | Valley (7182 / 7270 steps) | vs SERGHEI |
|---|---|---|---|---|
| SERGHEI (Kokkos, HIP), `swe.solve` | 2.598 | 1.00× | 1.999 | 1.00× |
| SERGHEI, whole run | 15.565 | | 2.972 | |
| Port, kernel 0 | **1.731** | **1.50×** | **1.099** | **1.82×** |
| Port, kernel 2, tiles of 32 | 3.153 | 0.82× | 2.203 | 0.91× |
| Port, kernel 2, tiles of 64 | 3.061 | 0.85× | | |
| Port, kernel 3, tiles of 32 | | | 1.565 | 1.28× |

- **Same results:** all runs of a case end at the same volume. On the
  valley the port takes 7270 steps and SERGHEI-nofma 7182, so the times are
  compared per step.
- **The comparison is against SERGHEI's best case:** `swe.solve` leaves out
  its volume sum each step and its output. Its whole run per step, with
  managed memory (`Kokkos::SharedSpace` for every array, src/define.h),
  is 9.0× kernel 0's on the dam break and 2.7× on the valley.
- **Kernel 0 is the port's best case on the gfx90a.** The tiled kernels lose
  to it. Kernel 3 beats SERGHEI on the valley, but not kernel 0.
- **Agrees with the earlier, separate runs** (items 1 and 2b, the A/B in
  2d) within 2.5%. SERGHEI-nofma on the valley was 2.3% faster here than
  in 2b (1.999 against 2.046 ms), with that run on a different GPU.

Logs: `merkurius-serghei-swe/results/dambreak-gfx90a-2048-20261120-072716`
and `results/valley-gfx90a-2048-20261120-072719` (not in git).

### 3. Register budget on swe-muscl: waves 2, 3 and 4

```
MERKC_FLAGS=-fgpu-process-waves=$w SWE_KERNEL=$k \
  ./compare-swe-muscl.sh $B gfx90a 5          # w 2 3 4, k 1 2, GPU 4
```

swe-muscl at its defaults: a 2048² world, tiles of 32, 1000 steps, at
most 484 tiles. 5 rounds each, Mercury, C (OpenMP offload) and HIP
taking turns. Every program gave the same checksum, 7e6ebd06a6e0a7a6.
Times are the average step in ms; the C and HIP programs don't depend on
the waves, so their times are the same in every run, within 1%.

| Waves | Mercury `step` (k1) | Mercury `step_faces` (k2) | C | HIP k1 | HIP k2 |
|---|---|---|---|---|---|
| 2 (today's default) | **0.304** | **0.556** | 0.228 | 0.310 | 0.250 |
| 3 | 0.361 | 0.745 | 0.228 | 0.310 | 0.248 |
| 4 | 0.573 | 0.757 | 0.227 | 0.310 | 0.248 |

- **2 waves is best for both kernels,** by 19% to 88%. The default stays,
  and by the rule in experiments.txt, ca8b002 (`inreg`) doesn't stay: it
  was only to be kept if 3 or 4 waves beat 2.
- **Kernel 1 matches HIP's kernel 1** (0.304 against 0.310 ms). Mercury's
  bookkeeping, 0.078 ms a step, is included; HIP's is 0.053.
- **C with OpenMP offload is the fastest program** at 0.228 ms. Mercury's
  best is 1.33× slower than it, and HIP's best (k2) 1.09× slower.
- **Mercury's kernel 2 is 2.2× slower than HIP's kernel 2,** and slower
  than Mercury's own kernel 1: the same pattern as the SERGHEI port's
  tiled kernel 2 (items 1, 2e). step_faces' group-private arrays are
  4 × 32 × 33 and 3 × 32 × 32 doubles, 58 KB together. If the team's
  share of LDS is less than that, they fall back to the GPU's malloc in
  every tile (2d, "group-private fallback"). Not checked yet.
- **The goal, Mercury 1.5 to 2× faster than today on the gfx90a, isn't
  reached by the register budget:** more waves only make it slower.

Logs: the per-run traces went to /tmp (deleted); the summary is in this
session's scratchpad, waves.log.

### 3b. Do step_faces' group-private arrays fit in LDS? Not at 2 waves

A team's share of LDS for group-private arrays is `GroupBytes`
(runtime/gpu-processes.cpp): the most dynamic LDS that keeps the
kernel's occupancy. swe-muscl's kernel has 248 VGPRs, so 2 waves a SIMD;
a team of 256 threads is 4 waves of 64, so two teams share a CU's 64 KB.
A temporary probe in `GroupAllocate` (reverted) printed what the runtime
chose, and the first array that didn't fit:

| Build | Team's LDS budget | step_faces `Faces0` (33,800 B) | `Diffs0` (24,584 B) |
|---|---|---|---|
| swe-muscl, 2 waves (default) | 31,232 B | malloc'd in every tile | in LDS |
| swe-muscl, 1 wave | 64,000 B | in LDS | in LDS |
| SERGHEI port, kernel 2, tiles of 32 (101,384 B) | 31,232 B | malloc'd in every tile | |

So at the default, every tile of `step_faces`, and of the port's kernel 2,
pays the GPU's malloc and free for its faces, and keeps them in global
memory.

But that isn't most of kernel 2's gap to HIP (item 3: 0.556 against 0.250 ms):

| swe-muscl, ms a step (3 rounds, GPU 4) | 1 wave | 2 waves (item 3) |
|---|---|---|
| Mercury `step` (k1) | 0.364 | 0.304 |
| Mercury `step_faces` (k2) | 0.550 | 0.556 |
| HIP `step_faces` | 0.250 | 0.250 |

- **Occupancy costs `step` 20% at 1 wave.** If `step_faces` lost the same,
  fitting its arrays in LDS gained about 17%.
- **HIP's `step_faces` runs at the same occupancy as Mercury's 1-wave
  build.** It asks for the 33.8 KB of faces in dynamic LDS, one block a CU,
  so 1 wave a SIMD. Even then, with nothing malloc'd, Mercury's is 2.2×
  slower.
- **HIP keeps each thread's differences in registers** (4 cells a thread,
  `dm`/`dn`/`da`). Mercury keeps them in a second group-private array,
  `Diffs0`, with a team loop and its barriers to write and read them.

Open:
- **Where the rest of the 2.2× goes.** Candidates: `Diffs0` in LDS against
  registers, and the per-tile team loops (`x_faces`, `x_diffs`, ...)
  with their barriers against HIP's one kernel body. A probe of the
  per-phase times would tell.
- **Fallback cost:** a team could keep its fallback block from one tile to
  the next instead of a malloc and free each time. That's cheap to try,
  and helps whenever an array doesn't fit.
- **Choosing the budget:** when a module's group-private arrays need more
  than the occupancy-preserving share, the runtime could size dynamic LDS
  for them and give up occupancy, as HIP's launch does.

### 3c. Where step_faces' time goes, phase by phase, against HIP's

Scratch copies of swe-muscl.m and swe-muscl.hip (not in git) read the
GPU's steady counter (`__builtin_readsteadycounter`, 25 MHz on the gfx90a)
in each tile of `step_faces`, between its phases. Mercury reads it in the
distribute body, by the team's first wave, between the team loops; HIP
reads it in every thread after each `__syncthreads`, and thread 0 adds the
times up. Both runs are at the defaults (2048², tiles of 32, 1000 steps,
253,090 tile-steps), on GPU 4, with the usual checksum. Two runs of each
agree within 1%.

| µs per tile | Mercury, 2 waves | Mercury, 1 wave | HIP (1 block a CU) | Mercury 1 wave / HIP |
|---|---|---|---|---|
| Group-private arrays (`GroupAllocate`) | 27.9 | 6.8 | | |
| `x_faces` (1056 faces) | 89.8 | 61.6 | 24.7 | 2.5× |
| `x_diffs` | 19.8 | 6.1 | 0.7 | 8.4× |
| `y_faces` (1056 faces) | 74.2 | 52.6 | 23.5 | 2.2× |
| `faces_tile` (1024 cells) | 56.1 | 32.5 | 11.4 | 2.8× |
| **Total** | **268** | **160** | **60** | **2.7×** |
| Whole step, ms (host) | 0.571 | 0.583 | 0.252 | |

- **No single phase explains the gap.** The arithmetic-heavy phases,
  the two face loops and the cell update, each take 2.2 to 2.8× HIP's
  time at the same occupancy. Together they are 92% of the 1-wave tile.
- **At 2 waves, the malloc fallback costs 28 µs a tile** (3b), 10% of the
  tile, and two teams on each CU make every phase about 1.5× slower than at
  1 wave. The step's time stays the same, because twice as many tiles run
  at once.
- **`x_diffs` is a team loop where HIP has none:** 6 to 20 µs, against
  0.7 µs for HIP's loads into registers.
- **The two programs have the same structure.** HIP's `step_faces` also
  walks its 1056 faces in 5 rounds of 256 threads, with the same
  `faces_at` and `hllc` calls, and a barrier after each phase.

Differences that could account for the 2.2 to 2.8×, none tested yet:
- **Registers:** HIP's `step_faces` has 120 VGPRs and no scratch.
  Mercury's process kernel has 248 VGPRs and 768 bytes of scratch a lane,
  for all the module's loops in one `merk_process_loop` (2d).
- **Barriers:** Mercury's team loops have a barrier after every round
  (`merk_device_sync_threads` in `ProcessLoopRounds`), 5 per face loop.
  HIP has one after the loop. INPROGRESS.md (d2) measured the per-round
  barrier as a gain of 8 to 17% on light loops; this body is heavy.
- **Calls:** each round calls the body, and the rounds are recursion turned
  into a loop. HIP's loop body is inlined into the kernel.

### 3d. Without the per-round barrier: no gain

A temporary switch in `ProcessLoopRounds` (reverted) made merkc keep a
team loop's barrier only after its last round, not after every round.
The 3c phase-timed build ran with and without it, two runs each, on GPU 4.
Every run gave the usual checksum.

| µs per tile | 2 waves, per round | 2 waves, last only | 1 wave, per round | 1 wave, last only |
|---|---|---|---|---|
| Group-private arrays | 27.8 | 28.6 | 7.1 | 6.3 |
| `x_faces` | 89.7 | 87.0 | 63.1 | 62.9 |
| `x_diffs` | 19.8 | 24.0 | 6.1 | 5.4 |
| `y_faces` | 74.1 | 69.4 | 52.0 | 49.6 |
| `faces_tile` | 56.3 | 56.5 | 33.0 | 31.9 |
| Whole step, ms (host) | 0.571 | 0.564 | 0.588 | 0.571 |

- **The barriers cost 1 to 3% of the step,** within the noise of a phase
  or two. They aren't the 2.7× gap to HIP (3c), so the per-round barrier
  stays, as INPROGRESS.md (d2) found it a gain on light loops.
- **One run of the 1-wave build without the barriers printed nothing.**
  Its output wasn't kept. 31 more runs of the variants without the barriers
  all passed, so it may be the switch, or a flake like gpu-pairs'.
  Not followed up, since the switch was reverted.

Left from 3c: registers and scratch (248 VGPRs and 768 B against HIP's
120 and none), and the body called from the rounds rather than inlined.

### 3e. Registers, scratch and code: not the gap either

From the assembly of swe-muscl's process code, `-save-temps`, at the
default 2 waves:

| Function | VGPRs | Scratch, B a lane | Code |
|---|---|---|---|
| `merk_team_loop` (every loop under parallel do in a distribute body) | 248 | 304 | 60 KB |
| `merk_process_loop` | 248 | 576 | 39 KB |
| HIP `step_faces` | 120 | 0 | |

- **The bodies are inlined** into `merk_team_loop`: its only calls are
  to `merk_device_uncaught_exception` and `memcpy`.
- **Loop by loop, the code is HIP's size.** Matched by their
  `v_div_scale_f64`s (60 in a face loop, 26 in the cell update):

  | Loop | Mercury instructions | HIP instructions | Mercury spill ops |
  |---|---|---|---|
  | face loop | 1698 | 1720 (`x_faces`) | 0 |
  | face loop | 1821 | 1410 (`y_faces`) | 50 |
  | cell update | 965 | 905 (`faces_tile`) | 0 |

  Spills are in one face loop and in one small loop. Both face loops are
  2.2 to 2.5× HIP's time (3c), with or without spills.
- **Every array access is flat** in Mercury (`flat_load`, `flat_store`):
  global arrays and the group-private ones in LDS alike. HIP uses `global_*`
  and `ds_*`. Forcing flat on HIP's `step_faces`, by hiding its pointers
  behind an empty `asm`, keeps it at 120 VGPRs and costs it 7%
  (0.251 → 0.266 ms a step; `x_diffs` 0.7 → 1.2 µs a tile). Flat is a
  small part of the gap, and not what raises Mercury's VGPRs.

So the same instructions take 2.5× as long. They aren't spills or a lot
more code. They're stalls, or time outside the loop bodies:
- **A fixed cost per team loop** is likely: `x_diffs`, a few loads a
  thread, takes 6.1 µs a tile at 1 wave against HIP's 0.7. That suggests
  roughly 5 µs to start and end each team loop (the first wave writing its
  words, the other waves noticing, the join), about 20 µs of the 4 loops'
  100 µs gap.
- **The rest** needs the hardware's counters, but rocprofv3 records
  nothing from Mercury's persistent `merk_place` kernel (it does for HIP).
  A probe would have to read them on the device, or time a team loop's
  start, rounds and join separately.

### 3f. A team loop's start, rounds and join

A temporary probe in the device runtime (reverted) timed each team loop
from `merk_device_team_loop`, in the first wave's first lane:
- **start:** the barrier that wakes the other waves;
- **rounds:** the first wave's `merk_team_loop`;
- **reduce:** the reductions across the team;
- **join:** the last barrier.

The probe ran on the 3c phase-timed build, two runs each, which agree
within 2%. The probe itself makes the phases up to 25% slower (`x_diffs`
6.1 → 8.6 µs a tile at 1 wave).

| µs per call | 1 wave: start | rounds | reduce | join | 2 waves: start | rounds | reduce | join |
|---|---|---|---|---|---|---|---|---|
| `x_faces` (loop 3) | 0.05 | 60.2 | 0.1 | 0.7 | 0.05 | 82.5 | 0.1 | 1.7 |
| `y_faces` (loop 4) | 0.05 | 53.5 | 0.1 | 0.7 | 0.05 | 71.8 | 0.1 | 1.5 |
| `x_diffs` (loop 5) | 0.05 | 5.3 | 0.1 | 0.5 | 0.07 | 19.6 | 0.1 | 1.7 |
| `faces_tile` (loop 6) | 0.06 | 30.2 | 5.6 | 1.1 | 0.10 | 47.6 | 7.7 | 1.2 |

- **Starting and joining a team loop costs under 2 µs.** The guess in 3e,
  about 5 µs a loop, is wrong: the time is in the rounds.
- **At 1 wave every group-private array is in LDS.** A second probe
  counted 400,079 arrays that fit and none that fell back. At 2 waves,
  half fell back (199,988 fit, 200,195 malloc'd: `Faces0` each time).
- **`x_diffs`' rounds are slow even in LDS.** At 1 wave, 4 rounds take
  5.3 µs, about 1.3 µs a round. Each round of its code is 4 flat loads,
  3 adds, 3 flat stores, an `s_waitcnt lgkmcnt(0)` and a barrier. HIP's
  four loads into registers take 0.7 µs in all, or 1.2 µs with every
  access forced flat (3e). Without the per-round barrier, it's still
  5.4 µs (3d).
- **`faces_tile`'s reductions take 5.6 µs** at 1 wave (`ReduceAcrossTeam`,
  3 reductions). HIP's `reduce` is inside its 11.4 µs.

Open: why a round of a few flat accesses to LDS takes about a
microsecond in a team loop. A microbenchmark would show it: a team loop
over a group-private array, against the same loads in HIP, flat and `ds_`.

### 3g. LDS microbenchmark: rounds are cheap, a team loop costs ~1.5 µs

Scratch programs (not in git): a Mercury process and a HIP twin. Each tile
runs four loops across a team of 256 threads, timed by the steady counter:
- **fill:** `G[k] := k`, into LDS;
- **one store:** `D[k] := 0`, into LDS;
- **diffs:** `x_diffs`' body, LDS to LDS;
- **diffs, global:** the same body on global arrays.

The HIP twin comes in four builds: `ds_` or flat addressing (pointers
hidden behind an empty `asm`), each with HIP's own loops or with
Mercury's rounds (a guarded iteration and a `__syncthreads` in each round).

**Not a kernel setting.** `merk_place`'s descriptor matches HIP's apart
from scratch, with no tgsplit and the same mode bits. rocm-smi shows both
at 1700 MHz throughout a long run.

**The first run, with tiles of 32, wasn't a fair comparison.** The
microbenchmark's kernel has 185 VGPRs (`-fgpu-process-waves=1` only caps
them), so two teams fit per CU. Each team got 31 KB of LDS, so `G`
(33.8 KB) fell back to global memory, and two tiles shared each CU where
HIP ran one.

**At matched occupancy:** tiles of 16, 1760 of them, two teams per CU.
Every array fits in Mercury's 31,232 bytes, and HIP asks for 31,232 bytes
of dynamic LDS. Two runs each, alternating, within 1%:

| µs per tile | fill (5 rounds) | one store (3) | diffs, LDS (1) | diffs, global (1) |
|---|---|---|---|---|
| Mercury | 2.01 | 1.58 | 2.30 | 3.04 |
| HIP, `ds_`, Mercury's rounds | 0.35 | 0.22 | 0.33 | 2.00 |
| HIP, flat, Mercury's rounds | 0.48 | 0.31 | 0.56 | 1.97 |
| HIP, `ds_`, its own loops | 0.29 | 0.19 | 0.39 | 2.02 |

- **Mercury adds 1.1 to 1.7 µs to each team loop,** whether it has 1
  round or 5. So the rounds are cheap, and the cost is per loop: the
  first wave writing the loop's words, the start, the join, and the calls
  into `merk_team_loop`. 3f timed start and join from inside at under
  2 µs.
- **Flat costs HIP 0.1 to 0.2 µs a loop here,** and Mercury's round
  structure about as much.

**This contradicts 3f.** There, swe-muscl's `x_diffs` spent 5.3 µs in 4
rounds at one team per CU, with its arrays in LDS. Here a round costs
next to nothing. The obvious difference is the code around the loop: in
swe-muscl, `merk_team_loop` is 60 KB, with 248 VGPRs and 304 bytes of
scratch; here it's small. To test that, grow this microbenchmark's
`merk_team_loop`, for example with swe-muscl's face loops as further
cases that never run, and see whether the rounds slow down (instruction
cache, or spills on entry).

### 3h. The cost is merk_team_loop's callee-saved registers

The 3g microbenchmark's loops went into a copy of swe-muscl.m (scratch, not
in git), as a further GPU process that `main` runs under `SWE_BENCH=1`. The
module's loops all share one `merk_team_loop`, so the microbenchmark's
loops run inside swe-muscl's 63 KB function, and swe-muscl's own loops
never run. Both builds run two teams per CU, and the arrays fit in LDS.

| µs per tile, tiles of 16 | `merk_team_loop` | fill (5 rounds) | one store (3) | diffs, LDS (1) | diffs, global (1) |
|---|---|---|---|---|---|
| microbenchmark alone | 2.7 KB, 40 VGPRs, 96 B scratch | 2.02 | 1.58 | 2.29 | 3.03 |
| inside swe-muscl | 63 KB, 248 VGPRs, 304 B scratch | 21.1 | 18.0 | 20.5 | 22.9 |
| inside swe-muscl, `-fgpu-process-no-callee-saved` | 61 KB, 197 VGPRs, 112 B scratch | 2.35 | 1.97 | 2.64 | 3.34 |

- **Inside swe-muscl, every team loop costs about 18 µs more,** whatever
  its rounds. That is paid on each call of `merk_team_loop`, whose
  prologue saves 50 VGPRs to scratch (`buffer_store_dword`) and 37 SGPRs
  into lanes, and whose epilogue restores them. It explains 3f's
  `x_diffs`, 19.6 µs at 2 waves and 5.3 at 1, nearly all of it outside
  the work.
- **Without callee-saved registers, nearly all of it goes:** within
  0.3 µs a loop of the microbenchmark alone.

swe-muscl itself, `compare-swe-muscl.sh` 3 rounds, GPU 4, same checksum
(this is item 4's first configuration):

| ms a step | Mercury, default | Mercury, no callee-saved | C | HIP |
|---|---|---|---|---|
| `step` (k1) | 0.304 | **0.232** (1.31×) | 0.235 | 0.311 |
| `step_faces` (k2) | 0.555 | **0.394** (1.41×) | 0.234 | 0.252 |

- **Kernel 1 now beats HIP** (0.232 against 0.311 ms) and ties C with
  OpenMP offload.
- **Kernel 2 is still 1.56× HIP.** What's left includes the malloc
  fallback for `Faces0` at 2 waves (3b, 28 µs a tile), about 2 µs a team
  loop (3g), and `x_diffs` as a loop of its own.
- **By item 4's rule this is a clear gain,** so 4745adb and 2b5a81e stay.
  The flag is a candidate for the gfx90a's default. The rest of item 4
  (with 3 waves, and `merk_process_loop`'s side) still has to run.

### 4. No callee-saved registers (-fgpu-process-no-callee-saved)

**swe-muscl** (`compare-swe-muscl.sh` 5 rounds, GPU 4, same checksum). The
columns without the flag are item 3's:

| ms a step | 2 waves | 2 waves, no callee-saved | 3 waves | 3 waves, no callee-saved |
|---|---|---|---|---|
| `step` (k1) | 0.304 | **0.231** | 0.361 | 0.323 |
| `step_faces` (k2) | 0.556 | **0.394** | 0.745 | 0.645 |
| C | 0.228 | 0.235 | 0.228 | 0.241 |
| HIP (k1 / k2) | 0.310 / 0.250 | 0.311 / 0.249 | 0.310 / 0.248 | 0.311 / 0.251 |

**The SERGHEI port** with the flag, against 2e's runs without it. Dam
break: 5 rounds on GPU 6. Valley: 3 rounds on GPU 2, against
SERGHEI-nofma. Both ran at the same time and give 2e's volumes.
SERGHEI's own times are within 0.4% of 2e's.

| 2048², ms a step | Dam break, 2e | with the flag | vs SERGHEI | Valley, 2e | with the flag | vs SERGHEI |
|---|---|---|---|---|---|---|
| SERGHEI, `swe.solve` | 2.598 | 2.594 | 1.00× | 1.999 | 1.992 | 1.00× |
| Port, kernel 0 | 1.731 | 1.732 | 1.50× | 1.099 | 1.094 | 1.82× |
| Port, kernel 2, tiles of 32 | 3.153 | **2.839** | 0.91× | 2.203 | **2.012** | 0.99× |
| Port, kernel 2, tiles of 64 | 3.061 | **2.976** | 0.87× | | | |
| Port, kernel 3, tiles of 32 | | | | 1.565 | **1.413** | 1.41× |

- **A clear gain wherever there are team loops:** swe-muscl's kernels
  24 and 29% faster at 2 waves, the port's tiled kernels 3 to 10%.
  Kernel 0, which has no team loops, doesn't change. By the list's rule,
  4745adb and 2b5a81e stay.
- **2 waves stays the default.** At 3 waves the flag helps too, 11 to
  13%, but still loses to 2 waves.
- **The flag should be the gfx90a's default:** nothing measured here
  gets slower. Kernel 0 and SERGHEI's other loops run in
  `merk_process_loop`, which the flag also compiles without callee-saved
  registers, and kernel 0 stays the same.
- **The port's tiled kernels still lose to kernel 0,** and kernel 2 to
  SERGHEI on the dam break. The flag takes the dam break's kernel 2 with
  tiles of 32 back to where it was before fix 1 (2.86, 2d). That fits
  2d's suspicion that fix 1's slowdown there was a side effect of the
  shared function's code.

To pass the flag, merkurius-serghei-swe's compare scripts now take
`MERKC_FLAGS`, as swe-muscl's does (uncommitted there).

Logs: `merkurius-serghei-swe/results/dambreak-gfx90a-2048-20261120-083323`
and `results/valley-gfx90a-2048-20261120-083323`; swe-muscl's in this
session's scratchpad, ncs.log.

### 5. MC E1.1 on the gfx90a: the place against Quicksilver

```
OMPI_CXX=amdclang++ scripts/build_quicksilver.sh hip
QS_ENV="HSA_XNACK=1" GPU_WRAP="$W --gpus 4 --" bench/e11.sh 16 10   # and 32
```

merkurius-mc at 5b6e93e. Quicksilver is LLNL's at eb68bb8 with the P4
patch, built for gfx90a as `bin/qs-hip`. The problem is P1 (CTS2),
10 particles a cell, one rank, on GPU 4. Figures of merit are segments
per second of tracking. Each is a single run.

| E1.1 | 16³ | 32³ |
|---|---|---|
| Place (Mercury GPU process), default | 1.462e7 | 3.516e7 |
| Place, `-fgpu-process-no-callee-saved` | 1.435e7 | 3.417e7 |
| Quicksilver (qs-hip, `HSA_XNACK=1`) | 1.288e6 | 3.606e6 |
| **Place / Quicksilver** | **11.4×** | **9.75×** |

- **The place is about 10× Quicksilver's HIP build on the gfx90a,**
  against 4.77× on the gfx1030, where qs-hip was no speed reference. All
  of Quicksilver's checks pass: absorption, fission and scatter ratios,
  no particles lost, and homogeneous fluence.
- **Quicksilver runs 100 cycles, not 10.** `-N 10` doesn't override
  `nSteps: 100` in `problems/P1_cts2.inp`. Its figure is still an average
  over cycles, but a 32³ run takes about 14 minutes, at 8.3 s of tracking
  a cycle.
- **Without callee-saved registers the place is 2 to 3% slower,** within
  what one run each can tell. The place's tracking runs in the process
  itself, not in team loops, which is where item 4 gained.
- **`e11.sh` raced with `with-gpus.py`:** started right after the place,
  Quicksilver found GPU 4 still held by the place's exiting process
  ("GPU 4 is in use"). `set -e` then ended the script before its summary.
  This happened in both 16³ runs. The 16³ Quicksilver figure above is
  from a separate run of the same command line.

Logs: `merkurius-mc/mc-transport/results/E1.1/20261120-0839-16`,
`-0841-32`, `-0857-16` and `-0859-32` (not in git); Quicksilver at 16³
in this session's scratchpad, qs16.log.

**After fixing `e11.sh`** (merkurius-mc): Quicksilver now runs from a copy
of P1's input with `nSteps` set to the script's cycles. The script waits
for the wrapper to accept a command before starting Quicksilver, and
names its output folders to the second. Both sizes, end to end, at
10 cycles each:

| E1.1, 10 cycles each | 16³ | 32³ |
|---|---|---|
| Place, default | 1.457e7 | 3.491e7 |
| Quicksilver | 1.262e6 | 3.701e6 |
| **Place / Quicksilver** | **11.55×** | **9.43×** |

Quicksilver's figure at 10 cycles is within 3% of its figure at 100.
Logs: `results/E1.1/20261120-090946-16` and `-091106-32`.

### 6. UTS E1.2 and E1.3: the place (S4) against HIP (S2) and resident HIP (S2r)

```
scripts/build_uts.sh; scripts/build_place.sh; scripts/build_hip.sh
GPUS=4 UNITS=0-103 bench/gpu1.sh place|hip|hip-resident "65536 262144 1048576" T1L T3L G2
```

merkurius-uts at 99ecaef. The reference UTS is 722e896, which
`build_uts.sh` clones. One whole die (104 CUs) of GPU 4, 5 runs a tree
and K, medians in millions of nodes a second. Every tree's size matches
the reference's.

| Mnodes/s | K | S4 place | S2 HIP | S2r resident HIP | S4/S2 | S4/S2r |
|---|---|---|---|---|---|---|
| T1L | 65536 | 505.2 | 452.1 | 571.9 | 1.12 | 0.88 |
| | 262144 | 1165.8 | 1068.2 | 1348.4 | 1.09 | 0.86 |
| | 1048576 | 1594.1 | 1555.2 | 1778.1 | 1.03 | 0.90 |
| T3L | 65536 | 130.6 | 109.0 | 194.1 | 1.20 | 0.67 |
| | 262144 | 130.7 | 108.7 | 193.5 | 1.20 | 0.68 |
| | 1048576 | 130.5 | 109.3 | 195.2 | 1.19 | 0.67 |
| G2 | 65536 | 399.9 | 326.8 | 480.8 | 1.22 | 0.83 |
| | 262144 | 442.5 | 369.6 | 520.2 | 1.20 | 0.85 |
| | 1048576 | 442.0 | 370.1 | 520.8 | 1.19 | 0.85 |

- **The place beats the HIP baseline everywhere,** by 3 to 22%, and
  loses to resident HIP everywhere, by 10 to 33%.
- **Against resident HIP, closer than on the gfx1030,** which used half
  the card: T3L 0.67 against 0.53, G2 0.85 against 0.80.
- **T3L is the place's worst case,** at 0.67 of resident HIP, whatever K.
  T3L is the deep binomial tree, with little work per round.
- **Spreads are within 3%,** except T1L at K = 65536 (up to 6%).

How the run went:
- **The list's `UNITS=0-109` doesn't fit r11.** Its GPUs are MI250s,
  104 CUs a die, not MI250Xs with 110. With 0-109, the place's runtime
  refuses the CU mask ("a compute unit past the last, of 104"), and
  resident HIP launches 330 blocks for 110 CUs, which aren't all
  resident ("give fewer with -G"). Plain HIP ran, as `HSA_CU_MASK`
  ignores CUs that don't exist; its numbers at 0-109 are within 3% of
  those above. The list now says `UNITS=0-103`.
- **`gpu1.sh` would have run on GPU 0:** it called `with-gpus.py --count
  1`, which picks the first free GPU. It now takes `GPUS`, passed as
  `--gpus`. Its retry, for a GPU still held by the run before, now also
  matches `--gpus`'s "GPU 4 is in use", which cost one T3L run. That case
  was rerun.

Logs: `merkurius-uts/uts/results/S4/20261120-092201` and, for T3L at
262144, `S4/20261120-092635`; `S2r/20261120-092327`; `S2/20261120-092446`
(not in git).

### H1. A message between GPUs, profiled

Not from experiments.txt. It comes from the halo comparison:
merkurius-serghei-swe's port on several GPUs (its docs/INPROGRESS.md). Its
strips spend 0.25–0.30 ms a step waiting in rounds of small messages. A
message cost about 13 µs at each end (merkurius/rounds.m there).

Setup:
- runtime/device/device.cpp with probes, restored afterwards. Each wave
  adds `__builtin_readsteadycounter()` ticks (40 ns) per phase into a
  global array, which the process reads through `merk_device_prof` and
  sends to the host.
- Two GPU processes on ROCR 4 and 5, `MERK_GPU_PEER=1`, arrays of 2 floats,
  which go inline in the peer queue's slot.
- 2000 messages after 200 to warm up. Stream: process 1 sends and 0
  receives. Ping-pong: each sends after it receives.
- Scratch: scratchpad sendprof/ (prof.m, device.cpp.prof).

Stream, µs a message. The sender takes 15.5 µs a message in all, the
receiver 15.8.

| Sender | µs | Receiver | µs |
| --- | --- | --- | --- |
| `merk_device_send_array` | 10.78 | `merk_device_receive_array` | 8.73 |
| – `RouteOf`, the cached route | 1.52 | – `TakePeer`, the slot's flag and fields | 0.70 |
| – `ArrayToPool`, inline: no copy | 0.70 | – `DeliverPeer`: alloc, copy 2 words | 3.34 |
| – `EnterPeerQueue`, remote add | 1.00 | – `FreePeerSlot` | 0.49 |
| – `PutPeer`: tail add, then load of the slot's sequence | 2.74 | – the host ring, every 8th look (2.91 a look) | 0.36 |
| – `PutPeer`: stores, release at system scope | 2.81 | – `TakeQueued`, the local queue | 0.33 |
| – `LeavePeerQueue`, remote add | 0.35 | – not probed (`RouteOf`, set-up) | 3.5 |
| – rest | 1.66 | | |
| Outside: `array.init`, free, the loop | 4.7 | Outside: free of the array, the loop | 7.0 |

The receiver found each message on its first look, so none of its time is
waiting.

Ping-pong: a round takes 52.2 µs. Each process sends in 9.7 µs. A receive
takes 30.9 µs, waiting included: 7.7 looks, each about 2.2 µs. A look is:
- `TakePeer`, 0.37 µs;
- `TakeQueued`, 0.33;
- `Now()` for the deadline, 0.33;
- `s_sleep(16)`, 0.77;
- every 8th look, the host ring at 2.9.

So a message one way costs about 26 µs: the sender's 9.7 and Mercury's
allocation, about 1.2 for the flag, about 1.1 for the poll to see it, and
the receiver's delivery and allocation.

What it shows:
- **No single cause:** a dozen steps of 0.3–3.3 µs each, at each end.
  They are mostly dependent loads and remote atomics, at 0.5–1 µs each.
  The link's own 1.2 µs is a small part.
- **The sender's biggest costs:**
  - The system-scope release before the slot fills, 2.8 µs. On gfx90a
    that writes back the L2 (gfx90a-system-scope-atomics). For an inline
    message every word goes by stores into the receiver's memory. If
    those don't stay in the sender's L2 (peer memory's MTYPE), then a wait
    for the stores to complete should order them. That needs checking with
    peer.hip first.
  - Four remote operations per send: enter, the tail add, the slot's
    sequence, leave. That's 4.1 µs. A sender could keep credits: slots it
    knows are free, from an occasional read of the queue's head. That
    would skip the sequence load. Entering and leaving count senders for
    the receiver's close, and might fold into the tail add.
  - The cached route, 1.5 µs: `RouteIs` compares 5 handle words through
    dependent loads. The last route's key could be compared in LDS, or
    one word first.
- **The receiver's biggest costs:** `DeliverPeer`'s 3.3 µs for 2 words
  (`merk_device_alloc` and the copy), and 3.5 µs that weren't probed.
- **Mercury's own allocation** of each array, and its free, cost 4.7–7.0
  µs a message at each end, outside the runtime's send and receive.
- **Polling isn't the problem:** a look every 2.2 µs adds about 1.1 µs
  on average. Each look still pays for `Now()`, needed only for a finite
  timeout, and every 8th pays 2.9 µs for the host ring.

### H2. The inline peer send's release: system scope isn't needed, and costs 2 µs under load

```
clang -x hip -O2 --offload-arch=gfx90a --rocm-path=/opt/rocm \
  benchmarks/gpu-pairs/peer.hip -L/opt/rocm/lib -lamdhip64 -lstdc++ \
  -Wl,-rpath,/opt/rocm/lib -o peer
ROCR_VISIBLE_DEVICES=4,5 ./peer slot 0 1 1000000 4     # and 32 words
```

H1 found 2.8 µs in `PutPeer`'s stores and its release at system scope.
On gfx90a a release at system scope and one at device scope differ only by
`buffer_wbl2`, which writes back the L2's dirty lines. Both wait for the
stores to complete (`s_waitcnt vmcnt(0)`, from clang for gfx90a). An inline
message's words, and its slot's fields, all go by stores into the
receiver's fine-grained memory. The peer queues are there
(runtime/gpu-processes.cpp, RunningProcess). Nothing of the sender's own
memory is read.

peer.hip's new `slot` mode (experiment 5) is `PutPeer` and `TakePeer`
alone, between waves on ROCR 4 and 5:
- A wave on A puts messages into 16 slots in B's fine-grained memory, and
  publishes each by a store of the slot's sequence. The store is relaxed
  with no wait (a control), a release at device scope, or at system scope.
- A wave on B takes each after an acquire at device scope, as `TakePeer`
  does, checks every word, and frees the slot.
- A's L2 is clean, or the sender dirties 64 lines of A's memory before each
  message, or 96 other teams on A write 32 MiB over and over meanwhile, as a
  place's other processes would.
- Device-timed on A, 1M messages each.

| µs a message, wrong words | 4 words | 32 words |
| --- | --- | --- |
| Relaxed, no wait | 1.436, 0 | 8.037, **1** |
| Release, device scope | 1.417, 0 | 7.475, 0 |
| Release, system scope | 1.341, 0 | 7.798, 0 |
| Relaxed, no wait, 64 lines dirtied | 2.925, 0 | 7.640, 0 |
| Release, device scope, 64 lines | 3.362, 0 | 7.903, 0 |
| Release, system scope, 64 lines | 3.412, 0 | 7.070, 0 |
| Relaxed, no wait, other teams | 3.368, 0 | 7.572, 0 |
| Release, device scope, other teams | 4.181, 0 | 8.058, 0 |
| Release, system scope, other teams | **6.259**, 0 | **9.770**, 0 |

- **The device scope is enough for an inline message.** Over 6M messages
  it let no wrong word through. The relaxed control did, twice, so the
  check can catch reordering. The sender's stores to the receiver's
  fine-grained memory aren't held in its L2. Once they're complete, the
  receiver sees them.
- **The writeback costs what the L2 holds dirty.** With a clean L2, or 64
  lines, the scopes cost the same. With other teams writing, system scope
  costs 2.1 µs more at 4 words and 1.7 at 32. That matches H1's 2.8 µs
  inside a place, where the process's own arena and the other processes
  dirty the L2.
- **Only inline messages qualify.** A message with a copy in the sender's
  send pool, in its own memory, needs the writeback, so the receiver's
  loads across the link see the copy (H1; INPROGRESS.md, Direct sends,
  step 3). So does `LeavePeerQueue`'s release, which follows the put: with
  the put at device scope, it would pay the writeback instead, unless it
  goes to device scope too for inline messages.
- **The runtime's peer queues are the same kind of memory:**
  `DeviceAllocateFine` (runtime/devices.cpp) calls `olMemAlloc` with
  `kOlAllocTypeDeviceFineGrained`, which the AMDGPU plugin takes from the
  GPU's fine-grained memory pool (offload/liboffload/plugins/amdgpu/src/rtl.cpp;
  `TARGET_ALLOC_DEVICE_FINE` before the plugins took liboffload's kinds), as
  `hipDeviceMallocFinegrained` does.

### H3. Inline peer sends with a device-scope release: no change in an idle place or in the strips

After H2, `PutPeer` and `LeavePeerQueue` release at the device's scope
when the message has no copy in the sender's send pool (runtime/device,
`PeerRelease`). A device-scope fence goes before their store and add,
which stay relaxed at system scope. That drops only `buffer_wbl2` (clang
for gfx90a). Messages with a copy keep the system scope.

Same runs as before, ROCR 4–7, `MERK_GPU_PEER=1`:

| | Before | After |
| --- | --- | --- |
| rounds.m, 2 processes, 2 floats | 43.8 µs | 42.1 µs |
| rounds.m, star of 4, 2 floats | 84.0 | 84.2 |
| rounds.m, 2 processes, 12,289 floats | 244 | 241.5 |
| rounds.m, stream, sender per message | 13.1 | 13.1 |
| serghei-swe-gpus.m, dam break 2048², 4 GPUs, step | 0.869 ms | 0.870 ms |
| serghei-swe-gpus.m, valley 2048², 4 GPUs, step | 0.845 | 0.837 |

The checksums are unchanged.

- **No gain here.** In rounds.m the place's L2 is nearly clean, so the
  writeback cost little (H2, clean L2). H1's 2.8 µs in `PutPeer` was then
  mostly the wait for the remote stores to complete, which both scopes
  pay.
- **In the strips,** only the time steps' messages are inline: two or
  three per strip per step. Saving up to about 2 µs on each is under 1% of
  a step. The rows go through the send pool, and still need the
  writeback.
- **The gain is there when a busy place sends many small messages:**
  about 2 µs a message in H2 with other teams writing.

## r11 and r6 (gfx90a), 2026-12-30

Setup:
- llvm-project at aadd21e141b4 (`merkurius/main`), with `build-merk`
  rebuilt from it (CMake 3.31.8, as upstream now needs 3.31).
- r11: 8 MI250 dies, ROCm 7.2.0. r6: 3 Instinct MI210s (gfx90a, one die
  each), ROCm 6.4.0. The two are on one network (10.55.0.131 and
  10.55.0.126), with /home on NFS for both.
- Programs built on r11 only. r6 runs the same binary and libraries, and
  its own ROCm's `libhsa-runtime64`.

### N1. Two GPUs on two machines play ping-pong

Not from experiments.txt. It is the milestone of the goal decided on
2026-11-07: GPU-to-GPU messaging between hosts (INPROGRESS, Direct sends
between the nodes of one machine, which calls itself the first half). A GPU
process on r11 and one on r6, each on a whole GPU of its node, send each
other messages, started as one merkrun job of two nodes.

The program, the user's (`/work/jsjodin/local/merkurius-pingpong/pingpong.m`;
only `import_module list` added): `pong` and `ping` are GPU processes;
`main` spawns `pong` at node 0's GPU 0 and `ping` at node 1's, gives
`ping` `pong`'s mailbox and its own, and waits for `done`. `ping` sends
`ping(Self)` three times, each time waiting for `pong`, then `finished`
to `pong` and `done` to `main`.

```
:- type ping_msg ---> ping(mailbox(pong_msg))
                 ; finished.
:- type pong_msg ---> pong.
:- type done ---> done.

:- process pong receives ping_msg on gpu.
pong(Self, !IO) :-
  receive [io(!IO)] (
    select(Self, finished) ->
      true ;
    select(Self, ping(PingMB)) ->
      io.write_string("Received ping\n", !IO),
      send(PingMB, pong, !IO),
      pong(Self, !IO)).

:- process ping(mailbox(done), mailbox(ping_msg))
  receives pong_msg on gpu.
ping(Host, Pong, Self, !IO) :-
  ( for(_, 0, 2) do
    send(Pong, ping(Self), !IO),
    receive [io(!IO)] (
      select(Self, pong) ->
        io.write_string("Received pong\n", !IO)
    )
  ),
  send(Pong, finished, !IO),
  send(Host, done, !IO).

main(!IO) :-
  new_mailbox(Self, !IO),
  nodes(Nodes, !IO),
  (if (Nodes = [Node0, Node1]) then
    spawn(at(Node0, gpu(0)), pong, Pong, !IO),
    spawn(at(Node1, gpu(0)), ping(Self, Pong), _Ping, !IO),
    receive [io(!IO)] (
      select(Self, done) -> true
    ),
    io.write_string("Done!\n", !IO)
  else
    io.write_string("Run with merkrun -n 2\n", !IO)
   ).
```

Built on r11:

```
merkc -O2 -fopenmp --offload-arch=gfx90a \
  -L$B/runtimes/runtimes-bins/openmp/runtime/src -L$B/lib \
  -L$B/lib/x86_64-unknown-linux-gnu pingpong.m -o pingpong
```

with `B=/work2/jsjodin/git/merkurius/build-merk`. Process declarations and
do loops are on by default; only `-fopen-types` must still be asked for.
The binary that ran was built with `-fprocess-declarations -fdo-loops` as
well, and is byte for byte the same. The program has no `%$omp`
directives: without `-fopenmp` it builds too, as a different binary, which
has not been run.

The same files are at the same path on both machines,
`/work/jsjodin/local/merkurius-pingpong/` (`/work` is a link to `/work2`
on r11 and local disk on r6). merkrun runs one command line on every
host:
- `pingpong` and `pingpong.m`.
- `lib/`: the 65 build libraries that `ldd` shows the binary needs (138 MB
  with the binary): libomp, libomptarget, libLLVMOffload and the LLVM
  libraries they link. Copied to r6 by rsync.
- `run.sh`, which sets what merkrun does not pass over ssh. merkrun passes
  only the MERK_* variables, ROCR_VISIBLE_DEVICES and the CU mask:

```
#!/bin/sh
# Runs a Merkurius program as one node of a merkrun job, with the build's
# libraries beside it and one whole GPU of its own: ROCR 4 on r11 (never
# GPU 0 there), ROCR 1 on r6. MERKURIUS_GPU overrides it.
here="$(cd "$(dirname "$0")" && pwd)"
case "$(hostname -s)" in
  r11) gpu=4 ;;
  r6) gpu=1 ;;
  *) gpu=0 ;;
esac
export ROCR_VISIBLE_DEVICES="${MERKURIUS_GPU:-$gpu}"
export LD_LIBRARY_PATH="$here/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_TARGET_OFFLOAD=MANDATORY MERK_ROUTE_STATS=1
exec stdbuf -oL "$@"
```

The run, from r11. Both nodes are started over ssh. merkrun takes
MERK_ROOT from the first host's name, and `--hosts localhost,r6`, as the
gpu-to-gpu README has it, would point r6 at itself:

```
D=/work/jsjodin/local/merkurius-pingpong
python3 -I merkurius/utils/merkrun -n 2 --hosts r11,r6 --output ranks \
  --timeout 120 $D/run.sh $D/pingpong
```

Output, exit status 0:

```
== rank 0
Received ping
Received ping
Received ping
Done!
routes: 0 in a kernel, 0 between GPUs, 0 between nodes, 1 through the hosts
GPU memory let go by 0 of 0 nodes
== rank 1
Received pong
Received pong
Received pong
routes: 0 in a kernel, 0 between GPUs, 0 between nodes, 2 through the hosts
GPU memory let go by 0 of 0 nodes
```

Rank 0 is r11 (`main` and `pong` on its GPU 4), rank 1 is r6 (`ping` on
its GPU 1).

- **It works the first time, with no change to merkc or the runtime.**
  Three pings and three pongs arrive, and `main` gets `done`. Both
  processes' kernels started all their teams, as each had a GPU to itself.
  Afterwards both machines' GPUs were healthy: KFD opens and the RAS
  uncorrectable counts are 0.
- **Between machines every send goes through the hosts:** an RPC from the
  GPU to its host, a frame over TCP, a copy into the other GPU's ring.
  Rank 0's one route is `pong` to `ping`'s mailbox on r6. Rank 1's two are
  `ping` to `pong` on r11, and to `main`'s mailbox there.
- **Two ROCm versions in one job** (7.2.0 and 6.4.0) cause no trouble
  with a binary built against neither: the offload plugin loads each
  machine's own `libhsa-runtime64`.
- **On one machine, one GPU per node** (r11's ROCR 4 and 5, the wrapper
  giving rank r GPU 4 + r) also ran this program and examples/gpu-to-gpu,
  earlier the same day.

Open:
- Timing. The program prints no times. A round trip between the machines
  over the host route, against rounds.m on one machine, is the first
  number to get.
- Repeat runs. (gpu-to-gpu between the machines: N2.)
- merkrun: `--hosts` with `localhost` sends the other host to itself, and
  the environment the nodes need has to come from a wrapper.
  `--gpus-per-node` counts from GPU 0 on every host, which on r11 is a GPU
  we must not use.
- **Two nodes on one GPU fail on the gfx90a.** With `--cu-mask` splitting
  a GPU, as the tests' 0–7 does, each node's processes' kernel starts 12
  of its 20 teams, then 8 of 12, then 4 of 8, and the second node's often
  none. Four tests fail this way in both peer modes, run alone:
  `CodeGen/process-gpu-two-nodes-gpu`, `Examples/gpu-to-gpu-gpu`,
  `Benchmarks/pingpong-gpu` and `CodeGen/process-gpu-remote-fence-gpu`.
  All of them are new since the last r11 run of 2026-11-20 and were
  written on the gfx1030. The rest of the suite passes (2016 tests: 1942
  pass with `MERK_GPU_PEER=1`; with `=0`, two more failed only under the
  suite's load and pass alone). A first test: one node alone on
  `--cu-mask 0-3`.

### N2. examples/gpu-to-gpu between r11 and r6

The same setup as N1, with the repo's demo built from
`examples/gpu-to-gpu/gpu_to_gpu.m` at aadd21e141b4, by the same `merkc`
line, beside `pingpong` in `/work/jsjodin/local/merkurius-pingpong/`. It
needs no other libraries. GPU A, on node 0 (r11, GPU 4), sends GPU B, on
node 1 (r6, GPU 1), an array of 1000 numbers three times, and GPU B sends
back their sum.

```
D=/work/jsjodin/local/merkurius-pingpong
python3 -I merkurius/utils/merkrun -n 2 --hosts r11,r6 --output ranks \
  --timeout 120 $D/run.sh $D/gpu_to_gpu
```

Output, exit status 0:

```
== rank 0
[node A] spawning GPU A here and GPU B on node B
[GPU A] sending numbers, each 1
[GPU A] got the sum 1000
[GPU A] sending numbers, each 2
[GPU A] got the sum 2000
[GPU A] sending numbers, each 3
[GPU A] got the sum 3000
[node A] every sum was right
routes: 0 in a kernel, 0 between GPUs, 0 between nodes, 2 through the hosts
GPU memory let go by 0 of 0 nodes
== rank 1
[GPU B] got this many numbers: 1000
[GPU B] sending back their sum 1000
[GPU B] got this many numbers: 1000
[GPU B] sending back their sum 2000
[GPU B] got this many numbers: 1000
[GPU B] sending back their sum 3000
routes: 0 in a kernel, 0 between GPUs, 0 between nodes, 1 through the hosts
GPU memory let go by 0 of 0 nodes
```

- **Arrays cross the machines too,** 1000 numbers a message, and every sum
  is right. Rank 0's two routes are GPU A's arrays to GPU B and its
  reports to `main`. Rank 1's one is GPU B's sums to GPU A. All go through
  the hosts.
- `MERK_GPU_PEER` was not set. Between machines there is no direct route
  to choose.
- Both machines' GPUs were healthy afterwards.

### N3. The work-stealing Mandelbrot zoom on 6 GPUs of two machines

The same setup as N1. The program is mandel-gpus's `mandel_gpus.m`
(`/work2/jsjodin/git/merkurius/mandel-gpus`, not in git), copied to
`/work/jsjodin/local/merkurius-mandel/` and changed to span the job's
nodes:
- `main` takes `nodes(Nodes)`, and MANDEL_GPUS must be a multiple of
  their count. Global GPU g is `at(Node_(g / PerNode), gpu(g mod
  PerNode))`; with one node it stays `gpu(g)`.
- `set_worker_teams` refuses another node's GPU ("the place is another
  node's"). So node 0 sets its own GPUs' shares, and a `configure`
  process spawned at each other node's host sets that node's, and says
  when it has, before any place is spawned.
- Today's merkc rejects its two `%$omp distribute parallel do` loops
  across a GPU process's teams; they are now `teams distribute parallel
  do`, as the error asks. The original fails the same way and needs the
  same change.

Built as N1's programs are (`-O2 -fopenmp --offload-arch=gfx90a`, which
mandel-gpus/run.sh's extra `-fdo-loops -fprocess-declarations` no longer
change: they are the defaults), with `lib` a link to N1's. Its `run.sh`
gives each node three GPUs, ROCR 4,5,6 on r11 and 0,1,2 on r6 (all of
r6's), with `MERK_GPU_PEER=1` as mandel-gpus/run.sh sets it. merkrun
passes only MERK_* over ssh, so the settings go on the command line:

```
M=/work/jsjodin/local/merkurius-mandel
python3 -I merkurius/utils/merkrun -n 2 --hosts r11,r6 --output ranks \
  --timeout 300 $M/run.sh env MANDEL_GPUS=6 $M/mg
```

That is 6 GPUs with 4 places each, 24 places, the `local` policy, a
barrier after every frame, and 40 frames of 8192² in tiles of 256²:
places 0–11 on r11, 12–23 on r6. Exit status 0. Output without the
clock and per-place lines:

```
Mandelbrot zoom, Merkurius, 6 GPUs, 4 places a GPU, local, barrier on
Frames: 40 of 8192 x 8192 pixels, tiles of 256 x 256
Nodes: 2, 3 GPUs each
Iterations: 1943226820805
Checksum: 59358356474393
Steals: 1429, 309 from another GPU; requests: 2389
Balance: 1.167
Start: 0.514 s
Time: 0.949135 s, 2047.4 Giterations/s
routes: 35 in a kernel, 39 between GPUs, 0 between nodes, 44 through the hosts   (rank 0, r11)
routes: 33 in a kernel, 0 between GPUs, 0 between nodes, 77 through the hosts    (rank 1, r6)
```

| Run | GPUs | Places | Time | Balance | Steals (another GPU) |
| --- | --- | --- | ---: | ---: | --- |
| 1 node, r11 ROCR 4–6, 2048² (check) | 3 | 12 | 0.197 s | 1.404 | 111 (13) |
| r11 + r6, 2 GPUs each (defaults: the settings did not reach the nodes) | 4 | 16 | 1.181 s | 1.089 | 1271 (267) |
| r11 + r6, 3 GPUs each | 6 | 24 | 0.949 s | 1.167 | 1429 (309) |

- **The zoom is right across machines.** The iterations and checksum are
  mandel-gpus/run.py's reference for 8192² and 40 frames in both runs on
  two machines, and its 2048² reference on one node. Places steal from
  each other with the `local` policy across both machines' GPUs, and the
  host on r11 collects every place's tiles.
- **On r6 nothing goes between GPUs directly, by design.** Rank 1 has 0
  routes between GPUs and 77 through the hosts; on r11, 39 go between
  GPUs. r6's MI210s are separate PCIe cards with no xGMI
  (`rocm-smi --showtopo`: every pair `PCIE`). `MERK_GPU_PEER=1` sends
  directly only over xGMI, and PCIe-only pairs need
  `MERK_GPU_PCIE_PEER=1`, the experimental path (INPROGRESS, Direct sends
  over PCIe, decided 2026-12-11). That path is not pursued: over PCIe
  messages go through the hosts.
- "From another GPU" counts steals between machines with those between a
  machine's GPUs; the program does not tell them apart.
- One run each, not a measurement: the times are not comparable to
  mandel-gpus/RESULTS.md's 4-GPU runs on r11 without repeats.
- GPUs healthy on both machines before and after each run, with a
  minute's pause between runs.

### L1. Game of Life's target regions on the gfx90a: the fixed cost a step is gone

Not from experiments.txt. benchmarks/life/README.md has, from 2026-11-14
on r11, that `life.m`, a target region a step, took 464 µs a step at 1024²
against `life.c`'s 46 (2.46 Gcells/s, a tenth of C's), and half C's speed
at 4096²: "a fixed cost a step that is still to find". On the gfx1030 it
was level with C.

Same build as N1 (aadd21e141b4), r11 only, ROCR 4 with all 104 CUs, run
before the GPU outage of the same day. `life.m` and `life.c` (8-byte
cells) were built as `compare-c.sh` builds them, then each was run once
with LIFE_STEPS=200. Times are a step's, from the host, a region's launch
included:

| | Merkurius, fastest / average | C `int64_t`, fastest / average |
| --- | ---: | ---: |
| 1024² | 38 / 39 µs | 39 / 40 µs |
| 4096² | 412 / 427 µs | 420 / 431 µs |

With the host bound to either socket (`numactl --cpunodebind --membind`,
nodes 0 and 8), at 1024²: 42 / 43 µs and 42 / 44 µs on node 0, and 38 /
39 µs and 39 / 41 µs on node 8, Merkurius first.

`compare-c.sh` itself, 1024², 200 steps, 5 rounds, the median of each
program's fastest step:

```
ROCR_VISIBLE_DEVICES=4 LIFE_SIZE=1024 LIFE_STEPS=200 \
  merkurius/benchmarks/life/compare-c.sh build-merk gfx90a 5
```

| Program | 2026-11-14 | 2026-12-30 | Average step, 12-30 |
| --- | ---: | ---: | ---: |
| Merkurius, target regions | 2.46 Gcells/s | 27.3 Gcells/s | 40 µs |
| Merkurius, GPU process | 35.6 | 33.6 | 33 µs |
| Merkurius, GPU process, `uint8` | 53.7 | 49.6 | 22 µs |
| C, `int64_t` | 23.8 | 26.9 | 40 µs |
| C, `uint8_t` | 27.8 | 32.8 | 33 µs |

Every program gave the same cells.

- **The fixed cost of ~400 µs a step is gone.** Target regions are level
  with C at both sizes, as on the gfx1030, and were 10x slower at 1024².
- **What removed it is not known.** It may be a Merkurius commit after
  2026-11-14, or upstream's AMDGPU offload plugin, which the rebase onto
  upstream brought in (merkurius/integration). The rebase reset the
  commit dates. Not pursued: finding it would take a build of the old
  tree beside this one.
- The README's line about the slowdown is out of date.

## r11 (gfx90a), 2026-12-31

Setup: llvm-project `merkurius/main` at aadd21e141b4 (the build of
2026-12-30; the commits since change only docs), r11's GPU 4
(`ROCR_VISIBLE_DEVICES=4`), one run at a time with a minute between runs
and the GPUs' health checked before each.

### M1. A CU mask must give each of the gfx90a's 8 shader engines a unit

The four tests that failed alone in both peer modes on 2026-12-30
(`CodeGen/process-gpu-two-nodes-gpu`, `Examples/gpu-to-gpu-gpu`,
`Benchmarks/pingpong-gpu`, `CodeGen/process-gpu-remote-fence-gpu`) each
give two nodes on one GPU 4 compute units apiece, `0-3` and `4-7`. Every
node's processes' kernel started only some of its teams and relaunched
with fewer: 12 of 20, then 8 of 12, then 4 of 8.

One node alone shows the same, so sharing is not the cause.
`process-gpu-select.m`, built with
`merkc -O2 -freceive-goal -Wno-unselected-message --offload-arch=gfx90a`,
run as
`LIBOMPTARGET_AMDGPU_CU_MASK=<mask> ./select gpu`:

| Mask | Units | Shader engines with a unit | Teams that started |
| --- | ---: | ---: | --- |
| `0-3` (twice) | 4 | 4 | 12 of 20, then 8 of 12, 4 of 8, then all 4 |
| `4-7` | 4 | 4 | the same |
| `0-5` | 6 | 6 | 23 of 30, about ¾ each time, down to 5 |
| `0-3,8-11` | 8 | 4 | 20 of 40, then 12 of 20, 8 of 12, 4 of 8 |
| `0-7` | 8 | 8 | all 40 |
| `0-15`, `0-51`, none | 16, 52, 104 | 8 | all |

Every run's program output was right.

- **A gfx90a die has 8 shader engines** (KFD topology: `array_count 8`,
  `simd_arrays_per_engine 1`). KFD spreads a CU mask's bits across the
  engines in turn, so bit *i* is a unit of engine *i* mod 8. The dispatcher
  still deals a kernel's work groups out to all 8 engines, and those dealt
  to an engine with no unit in the mask never start. For `0-3` that gives
  exactly 12 of 20, 8 of 12 and 4 of 8.
- **`0-3,8-11` decides it:** as many units as `0-7`, but on 4 engines, and
  exactly half of its 40 teams started. `0-7` started all of them.
- **The relaunches shrink for the same reason,** not because the ended
  kernel overlaps the next one on the queue.
- **The tests were written on the gfx1030,** where 4 units a node leave no
  engine empty.

Two nodes sharing GPU 4 with a mask that covers every engine for each:
`process-gpu-two-nodes.m`, built with `merkc -O2 --offload-arch=gfx90a`,
run as the test runs it, but with `--cu-mask 0-15`, which merkrun splits
into `0-7` and `8-15`:

```
MERK_GPU_PEER=<0 or 1> MERK_ROUTE_STATS=1 \
  merkrun -n 2 --cu-mask 0-15 --output ranks --timeout 120 ./two gpu
```

| `MERK_GPU_PEER` | Output check | Routes check | Each rank's routes |
| --- | --- | --- | --- |
| 0 | pass | `HOSTS` pass | 0 between nodes, 4 through the hosts |
| 1 | pass | `DIRECT` pass | 2 between nodes, 2 through the hosts; memory let go by 1 of 1 nodes |

No relaunches: with masks that give every engine a unit, this program's
two nodes run on one gfx90a, direct sends between them included. The
fixes are in INPROGRESS.md, "CU masks on the gfx90a".

**Corrected the same day: that is not enough for every program.** With
the same masks, `pingpong-gpu`'s `processes gpu gpu` and
`gpu-to-gpu-gpu` still fail every time: one node's processes' kernel
starts none of its teams. Masks were one cause, not the only one (M2).

### M2. Two nodes' processes' kernels on one gfx90a do not run at once

With merkrun splitting by engine (INPROGRESS.md, "CU masks on the gfx90a",
step 2) and the tests' masks moved to `0-15` and `0-23` (step 3), each
test run alone on GPUs 4-7 (`ROCR_VISIBLE_DEVICES=4,5,6,7 llvm-lit`):

| Test | Result |
| --- | --- |
| `Utils/merkrun` | pass |
| `CodeGen/process-gpu-two-nodes-gpu` | pass, no relaunches |
| `CodeGen/process-gpu-remote-fence-gpu` | pass, no relaunches |
| `CodeGen/process-job-spawn-gpu` (now `0-23`) | pass |
| `Benchmarks/pingpong-gpu` | fail: node 0 "started none of the 40 teams ... within 10000 ms" |
| `Examples/gpu-to-gpu-gpu` | fail: "GPU A did not report", no routes on either node |

`pingpong-gpu`'s failing case on its own: `benchmarks/pingpong/pingpong.m`
built with `merkc -O2 -fopenmp --offload-arch=gfx90a`, on GPU 4, run as

```
merkrun -n 2 --cu-mask 0-15 --output plain --timeout 180 \
  ./pp processes gpu gpu 200
```

so node 0 has units `0-7` and node 1 `8-15`, every engine a unit each.
Node 0 spawns the echo on node 1's GPU first, then its own pinger.

| Run | Runs | Result |
| --- | ---: | --- |
| As the test runs it | 4 | all fail: node 0's pinger kernel starts none of its 40 teams within 10 s; 10.7 s (one 22.7 s) |
| `MERK_TEAMS_STALL_MILLISECONDS=60000` | 3 | no error, but the echo never answers: "0 in order", 200 rounds in 10.0 s, which is the pinger giving up on its first ping after 10 s; 40.6 s each |
| A 3 s `sleep` between the two spawns | 2 | all fail as the first row; 13.7 s |

- **Not a race at launch:** the delay changes nothing. Once node 1's
  kernel runs, node 0's does not start within 10 s.
- **With a longer limit node 0's kernel starts, and node 1's then answers
  nothing,** not one ping in the warm-up or the rounds. Only one of the
  two nodes' kernels seems to run at a time. When node 0's teams start is
  not known: the runtime does not report it.
- **Not GWS:** `/sys/module/amdgpu/parameters/hws_gws_support` is `N`
  (and `sched_policy` 0, `hws_max_conc_proc` -1, `mes` 0, `cwsr_enable`
  1).
- **Not too many queues:** each node has 5 KFD queues
  (`/sys/class/kfd/kfd/proc/PID/queues`) the whole run, 10 against the
  GPU's 24 compute queues (`num_cp_queues`).
- **Not seen with a GPU each:** N1-N3 and the user's ping-pong on r11
  with a GPU per node work.
- **Open:** why `process-gpu-two-nodes` passes and these two fail.

Kernel traces of both nodes, each node run as
`rocprofv3 --kernel-trace --scratch-memory-trace [--hsa-trace] -f csv`
under the same merkrun command, times from rank 1's kernel's start:

| | `pingpong` with a 60 s limit (fails) | `process-gpu-two-nodes` (passes) |
| --- | --- | --- |
| Rank 1's kernel | 0.000 to 20.002 s | 0.000 to 0.280 s |
| Rank 0 writes its dispatch | 0.040 s | 0.254 s |
| Rank 0's scratch (15 MiB) allocated, its kernel starts | 20.002 s | 0.255 s |
| Rank 0's kernel ends | 40.005 s | 0.280 s |

Both kernels are `merk_place`, 40 teams of 256 lanes, 1536 bytes of
scratch a lane, 84+4 VGPRs, 112 SGPRs and 1536 bytes of LDS.

- **The GPU does not switch between the two processes:** in `pingpong`
  the two kernels never overlap. Node 0's dispatch waits in its queue
  for 20 s, until node 1's kernel ends, which it does when the echo gives
  up after 20 s without a ping; only then does the command processor
  take it (its scratch is allocated then). Rank 0's host is on time:
  it creates the queue at 0.034 s, sets its mask, writes the dispatch at
  0.040 s, and then waits on a signal until 20.003 s.
- **Two processes' kernels can run at once on one gfx90a:** in
  `process-gpu-two-nodes` they do, rank 0's starting 0.3 ms after its
  dispatch while rank 1's runs.
- **Not a queue made while the other kernel runs:** in the passing test
  rank 0 also creates its queues (0.218 s and 0.248 s) after rank 1's
  kernel has started.
- **What only `pingpong`'s rank 0 does:** it sets up the GPU twice. At
  -0.076 s, before rank 1's kernel starts, it creates a queue, sets its
  mask and makes 64 signals; at 0.001 s `hsa_init` runs and it does the
  same again, then loads two code objects. The SDMA copy
  (`hsa_amd_memory_async_copy_on_engine`, 0.027 s) is not the difference:
  the passing test's rank 0 does one too, at 0.241 s, before its own
  dispatch. (An earlier version of this entry listed the copy as unique.)
- **Where the first setup comes from:** the failing programs are the ones
  built with `-fopenmp` that link `libomptarget.so` and register an
  OpenMP image (`__tgt_register_lib`): `pingpong.m` has target regions,
  `gpu_to_gpu.m` a `teams distribute parallel do`. libomptarget has an
  AMDGPU plugin of its own, besides the one in `libLLVMOffload.so` that
  the processes' runtime opens (`FindGpus`, `runtime/devices.cpp`), and
  64 signals is that plugin's initial pool. The passing tests
  (`process-gpu-two-nodes`, `-remote-fence`, `job-spawn`) are built
  without `-fopenmp`, load only `libLLVMOffload.so`, and set up the GPU
  once. That the -0.076 s queue is libomptarget's is inferred from this,
  not traced to a call stack.
- **libomptarget is the cause:** with `OMP_TARGET_OFFLOAD=DISABLED`, which
  keeps libomptarget off the GPU and changes nothing else (neither
  program runs a target region in these runs), both failing programs
  pass on GPU 4 with `--cu-mask 0-15`, each run after a minute's pause
  and a health check:

  | Program | `OMP_TARGET_OFFLOAD=MANDATORY` | `DISABLED` |
  | --- | --- | --- |
  | `pingpong processes gpu gpu 200` | 4 of 4 fail: started none of the 40 teams | 3 of 3 pass, 200 in order, 170 to 178 µs a round, 0.8 s a run |
  | `gpu_to_gpu` | fails: "GPU A did not report" | passes: "every sum was right" |

  Both nodes run the same binary, so with libomptarget on, both have
  libomptarget's and liboffload's AMDGPU plugins on the GPU (rank 1's
  trace shows libomptarget's queue at -0.055 s and liboffload's
  `hsa_init` at -0.039 s, as rank 0's does). So when both nodes have both
  plugins, rank 0's processes' kernel does not start while rank 1's
  persistent kernel runs. (An earlier version of this entry said this of
  a node with both plugins, as if only rank 0 had them.) How the plugin
  holds the dispatch is not known.
- **When each node sets up the GPU** (`--hsa-trace`, times from rank 1's
  kernel's start):

  | `OMP_TARGET_OFFLOAD` | Rank 0's queues made | Rank 0's kernel | Result |
  | --- | --- | --- | --- |
  | `MANDATORY` | -0.076, 0.001, 0.034 s | 20.002 s | fails |
  | unset | -0.075, 0.001, 0.030 s | 20.002 s | fails (60 s limit: 0 of 200 in order) |
  | `DISABLED` | 0.223, 0.249 s | 0.256 s | passes |

  `LIBOMPTARGET_AMDGPU_NUM_HSA_QUEUES=1` was not run: both plugins read
  it, and each makes only one queue at its start anyway. With the
  variable unset libomptarget still sets up the GPU when the program
  starts, before any target region, so only `DISABLED` keeps it off.
  With it off, rank 0 sets up the GPU once, after rank 1's kernel has
  started, as in `process-gpu-two-nodes`. So two explanations are still
  open: (a) any queue rank 0 makes before rank 1's kernel starts holds
  its later dispatch, or (b) a second plugin does, whenever its queue is
  made. These runs cannot tell them apart, because libomptarget always
  makes its queue at the start, which is before rank 1's kernel.
- **(a) is ruled out:** a variant of `pingpong.m` sets up rank 0's GPU
  through liboffload first. Before spawning the echo it spawns, on its
  own `gpu(0)`, a process that only sends a message, waits for that
  message, and sleeps 1 s:

  ```
  :- process warm_kind(mailbox(int)) receives int on gpu.

  warm_kind(Report, _Self, !IO) :-
      send(Report, 0, !IO).
  ...
          new_mailbox(Warm, !IO),
          spawn(gpu(0), warm_kind(Warm), _, !IO),
          receive(Warm, any, after(20000), _, !IO),
          sleep(1000, !IO),
  ```

  Run with `OMP_TARGET_OFFLOAD=DISABLED`, so that rank 0 has one plugin.
  Traced (60 s limit), rank 0 makes its two queues at -1.290 and
  -1.263 s and runs the warm process's kernel from -1.256 to -1.255 s.
  Its pinger's kernel then starts at 0.001 s, while rank 1's runs
  (0.000 to 0.063 s): 200 of 200 rounds in order, 186 µs a round. A
  second run, untraced with the 10 s limit, passes too (176 µs a round).
  So a queue made before the other node's kernel starts does not hold a
  dispatch. What does is libomptarget's plugin being on the GPU too, in
  both nodes in these runs.
  One difference remains: libomptarget's queue is idle, while the
  variant's early queue had run a kernel. How the second plugin holds
  the dispatch is not known. The variant is kept in
  `/work/jsjodin/local/pingpong-early-setup.m` on r11.
- **It takes libomptarget's plugin in both nodes:** a wrapper sets
  `OMP_TARGET_OFFLOAD=DISABLED` in one rank only, chosen by `MERK_RANK`,
  and leaves `MANDATORY` in the other. Same binary, GPU 4,
  `--cu-mask 0-15`, 10 s limit, each run after a minute's pause and a
  health check:

  | libomptarget's plugin in | Runs | Result |
  | --- | --- | --- |
  | rank 0 only (rank 1 `DISABLED`) | 2 | both pass, 200 of 200 in order, 177 and 173 µs a round |
  | rank 1 only (rank 0 `DISABLED`) | 2 | both pass, 200 of 200 in order, 171 and 163 µs a round |
  | both, through the same wrapper (control) | 1 | fails: GPU 0 started none of the 40 teams |

  So neither node's second plugin is enough by itself: rank 0's dispatch
  is held only when both processes on the GPU have libomptarget's plugin
  as well as liboffload's, four plugin setups of one GPU in two
  processes, where three are fine. What about that combination holds
  the dispatch is not known.
- **What each process sets up, from the HSA traces** (calls in the first
  second after rank 1's kernel starts; the same in both ranks unless
  noted):

  | Trace | Plugins a rank | HSA queues a rank | Signals a rank | Code objects | Event handlers | Scratch a rank | Result |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | libomptarget on (`MANDATORY` or unset) | 2 | 3 | 132 (2 + 130) | 2 | 2 | 15 MiB | fails |
  | `DISABLED` | 1 | 2 | 66 (1 + 65) | 1 | 1 | 15 MiB | passes |
  | variant, `DISABLED` | 1 | 2 | 66 | 1 | 1 | 15 MiB | passes |
  | `process-gpu-two-nodes` | 1 | 2 | 66 | 1 | 1 | 15 MiB | passes |

  libomptarget's plugin adds one queue (it makes one eagerly at its
  start, `AMDGPUStreamManager.init`, and the rest only when a stream needs
  one), 65 signals, its own copy of the code object and an event handler.
  Scratch is the same: 15 MiB a rank, allocated when the rank's kernel
  starts. Memory-pool calls differ, but only because the failing runs
  are stuck while the passing ones go on. Each queue gets the node's CU
  mask (3 `cu_set_mask` calls a rank with libomptarget, 2 without).
  Counted over the GPU, the HSA queues are 6 when the run fails and 4
  when it passes; the one-rank runs above, untraced, would have 5 and
  pass. That a GPU-wide count of queues crosses a limit between 5 and 6
  fits every run so far but is not shown: the traces do not list the
  queues ROCr makes for itself, such as its SDMA queues, and 6 is far
  below the 24 compute queues KFD reports for the die.
- **Not a count of queues on the GPU:** `holdq`, a 40-line C program
  against ROCr (kept in `/work/jsjodin/local/holdq/holdq.c` on r11), makes
  idle AQL queues on GPU 4, each with a CU mask, and sleeps. It ran as a
  third process beside both nodes with `OMP_TARGET_OFFLOAD=DISABLED`
  (2 HSA queues a node), made its queues before the nodes started, and
  kept them through the run:

  | `holdq`'s queues (masks) | HSA queues on the GPU | Result |
  | --- | --- | --- |
  | 1 (0-7) | 5 | passes, 170 µs a round |
  | 2 (0-7, 8-15) | 6 | passes, 173 µs a round |
  | 4 (0-7, 8-15 twice) | 8 | passes, 175 µs a round |
  | 10 (0-7, 8-15 five times) | 14 | passes, 175 µs a round |

  So 6 or more queues on the GPU are fine when the extra ones are in
  another process. What fails is the two nodes' processes each having
  libomptarget's plugin: a third queue in each, or something else the
  plugin sets up there (65 signals, a code object, an event handler).
- **A third queue in each node is enough:** `extraq.so` (kept in
  `/work/jsjodin/local/holdq/extraq.c` on r11), preloaded through a
  wrapper so that it is in the nodes' processes and not merkrun's, makes
  one idle AQL queue before `main`, with the node's mask from
  `LIBOMPTARGET_AMDGPU_CU_MASK`, or none when `EXTRAQ_NOMASK` is set.
  Both nodes run with `OMP_TARGET_OFFLOAD=DISABLED`, so each has one
  plugin:

  | Extra idle queue in | Its mask | HSA queues a node (rank 0, rank 1) | Runs | Result |
  | --- | --- | --- | --- | --- |
  | both nodes | the node's | 3, 3 | 2 | both fail: started none of the 40 teams |
  | both nodes | none | 3, 3 | 1 | fails the same way |
  | rank 0 only | the node's | 3, 2 | 1 | passes, 179 µs a round |

  So libomptarget only adds the queue that does it: rank 0's dispatch is
  held when both processes sharing the GPU have three queues, whatever
  their masks, while three queues in one of them, or many more in a
  third process (`holdq`), are fine. Why the hardware scheduler holds it
  is not known. Each node has an idle queue even without libomptarget:
  liboffload's plugin makes one eagerly at its start
  (`AMDGPUStreamManager.init`, `Queues.front().init`) beside the
  processes' kernel's own queue. A program that runs target regions as
  well as GPU processes would have more queues still.
- **Only three queues in both fails:** `extraq` now takes a count of idle
  queues, `EXTRAQ_COUNT_<rank>` (else `EXTRAQ_COUNT`, else 1). Both nodes
  `DISABLED`, each with the node's mask; all runs in the order shown,
  each after a minute's pause and a health check:

  | Extra queues (rank 0, rank 1) | HSA queues a node | Runs | Result |
  | --- | --- | --- | --- |
  | 0, 0 | 2, 2 | many (above) | pass |
  | 1, 0 | 3, 2 | 1 (above) | passes |
  | 0, 1 | 2, 3 | 1 | passes, 166 µs a round |
  | 2, 0 | 4, 2 | 1 | passes, 171 µs |
  | 0, 2 | 2, 4 | 1 | passes, 177 µs |
  | 1, 1 | 3, 3 | 3 (2 above) | all fail: started none of the 40 teams |
  | 2, 2 | 4, 4 | 2 | both pass, 174 and 170 µs |
  | 3, 3 | 5, 5 | 1 | passes, 169 µs |

  The count is not monotonic: one extra queue in each node fails, two or
  three in each pass. The extra queues are made first, then liboffload's
  eager queue, then the processes' kernel's queue, so the failing runs,
  here and with libomptarget, are exactly those in which both nodes'
  processes' kernel queue is the third HSA queue its process makes. That
  points to where a queue lands in the hardware (its queue id, doorbell
  or pipe), not to how many there are, but this is not shown: KFD's
  queue ids and the HWS's mapping are not visible to a user, and ROCr's
  own SDMA queues, made in between, are not counted here.
