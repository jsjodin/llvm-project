# Memory bandwidth

`bandwidth.m` measures memory bandwidth in the manner of
[BabelStream](https://github.com/UoB-HPC/BabelStream) (Deakin et al.,
"Evaluating attainable memory bandwidth of parallel programming models via
BabelStream", 2018), written in Mercury with Merkurius's OpenMP directives.
It is our own program, not a port of BabelStream's code. Its numbers are
not BabelStream benchmark results, and are comparable with BabelStream's
only as far as its kernels and its measurement are the same, below; when
publishing them, call them results of a benchmark modeled on BabelStream.

## What it does

Three arrays of `float` (double precision), `A`, `B` and `C`, start at 0.1,
0.2 and 0.0. Five kernels run in turn, `BANDWIDTH_NUM_TIMES` times (100
by default), over `BANDWIDTH_ARRAY_SIZE` elements (2^25 by default, 268 MB
an array):

| Kernel | Operation | Bytes moved |
| --- | --- | --- |
| Copy | `C = A` | 2 × 8 × N |
| Mul | `B = 0.4 × C` | 2 × 8 × N |
| Add | `C = A + B` | 3 × 8 × N |
| Triad | `A = B + 0.4 × C` | 3 × 8 × N |
| Dot | `Sum = A · B` | 2 × 8 × N |

Each kernel is a do loop under `%$omp target teams distribute parallel do`,
and Dot has `reduction((+) : Sum)`. The arrays are threaded through the
kernels as unique arrays, updated in place; a kernel reads the others as
`array_ui`. The runs are under `%$omp target data map(tofrom: A, B, C)`, so
the arrays are copied to the device once, before the runs, and back once,
after them, and each kernel's own map finds them there and copies nothing.
The program times each kernel with the monotonic clock, and leaves
out each kernel's first run, as BabelStream does. Its bandwidth is from its
fastest run, in MB/s (10^6 bytes).

Before it prints the table, it checks the arrays as BabelStream does: it
runs the kernels on scalars for the expected value of each element. Each
array's average error, relative to that value, must be within 100 times
the machine epsilon, and the dot product's within 10^-8. If a check fails,
it says which, and exits with status 1.

## Building and running

`run.sh [build-dir] [offload-arch]` builds and runs the program three ways.
The build directory defaults to `build-merk`, beside `llvm-project`:

```sh
merkurius/benchmarks/bandwidth/run.sh "" gfx1030
```

- **Sequential**, `merkc -O2 -fdo-loops`: the directives are comments.
- **OpenMP on the host**, `merkc -O2 -fopenmp -fdo-loops`: with no device
  image, OpenMP runs each target region on the host, its teams and threads
  on the host's cores. `OMP_NUM_THREADS` sets the threads.
- **OpenMP on a GPU**, `merkc -O2 -fopenmp -fdo-loops --offload-arch=gfx1030`,
  run with `OMP_TARGET_OFFLOAD=MANDATORY`. Each kernel is an SPMD kernel.

`BANDWIDTH_GPU_ONLY=1` runs only the GPU builds, for when the host is busy
and its times would not count.

The OpenMP builds link libomp and libomptarget from the build; the script
sets `-L` and `LD_LIBRARY_PATH` for them.

## Results

On an AMD Ryzen Threadripper PRO 5965WX (24 cores, 48 threads) and an AMD
Radeon RX 6950 XT (gfx1030), with the default sizes, on 2026-11-04, each from
one run of `run.sh`:

| Kernel | Sequential | OpenMP, host (48 threads) | OpenMP, GPU |
| --- | --- | --- | --- |
| Copy | 27,876 MB/s | 99,676 MB/s | 297,358 MB/s |
| Mul | 27,728 MB/s | 96,123 MB/s | 264,506 MB/s |
| Add | 31,355 MB/s | 105,249 MB/s | 309,747 MB/s |
| Triad | 30,239 MB/s | 106,687 MB/s | 324,757 MB/s |
| Dot | 20,316 MB/s | 127,659 MB/s | 417,102 MB/s |

Three further GPU runs agree: Copy reached 297,000 to 323,000 MB/s, Mul 265,000
to 280,000, Add 309,000 to 314,000, Triad 323,000 to 326,000 and Dot 412,000 to
417,000. The card's memory is rated at 512 GB/s. Over a run, the only copies during the kernels are
Dot's 8-byte `Sum` and each launch's 32 bytes of arguments.

Before `target data`, each kernel mapped its arrays over PCIe in each run, and
the same GPU measured 10,458 MB/s for Copy and 22,999 MB/s for Dot, which were
the transfers' speed and not its memory's.

## Compared with C

`bandwidth.c` is the same program in C with OpenMP: the same kernels, maps,
timing and check, each kernel a plain
`#pragma omp target teams distribute parallel for`. It has no tuning for either
compiler. `compare-c.sh [build-dir] [offload-arch] [rounds]` builds it with the
same build's clang, at `-O2`, and takes turns running it and `bandwidth.m`.

On the same machine, on 2026-11-04, the median of 7 rounds, each a kernel's
fastest of 100 runs, in MB/s:

| Kernel | Mercury | C |
| --- | --- | --- |
| Copy | 311,982 | 531,733 |
| Mul | 271,219 | 456,067 |
| Add | 308,900 | 78,069 |
| Triad | 324,071 | 78,711 |
| Dot | 413,621 | 515,025 |

C's Add and Triad vary the most, from 70,000 to 141,000 MB/s and from 69,000
to 97,000 MB/s over the rounds. Both programs launch the same teams and threads,
in SPMD mode. Most of the difference in Copy and Mul is where the elements
start: a Mercury array's size word puts them 8 bytes past the device block's
start, and a stream from elements not on 256 bytes is up to a quarter slower
(design document, Measurements, "Dense stencils").

## In a GPU process

`bandwidth-process.m` runs the same kernels, with the same check and table,
in a GPU process: each kernel is a do loop under `%$omp teams distribute parallel
do`, which the process runs across its worker teams, and Dot and the check's
average errors are loops with reductions. The process makes the arrays in
its arena and times each kernel with libc's clock on the device; it sends the
times and what the check needs to the host, which prints the table. Build it
with `-fprocess-declarations`, and give the device's arenas room for the
three arrays:

```sh
merkc -O2 -fopenmp -fdo-loops -fprocess-declarations --offload-arch=gfx1030 \
  bandwidth-process.m -o process
MERK_DEVICE_ARENA_BYTES=2147483648 ./process
```

`run.sh` runs it after the OpenMP GPU build. On 2026-11-11 its kernels were
6 to 42% slower than the target regions', as the processes' kernel takes 205
VGPRs and so runs a quarter of the waves; with the kernel capped at 128 they
were within 14%, and Copy faster. A loop costs about 2 µs, a target region
about 16. The numbers are in the design document, Measurements, "Memory
bandwidth". Since 2026-11-13 the process's arrays have their elements on
256 bytes, which made Copy 11% faster, 537 GB/s on half the units, level with
C. By 2026-11-18 the lane's batched message copy had taken the kernel to 149
VGPRs and Copy to 375 GB/s; with smaller batches it takes 76 and Copy is 545.
`test/Benchmarks/bandwidth-process-gpu.test` runs it on small arrays.

## On gfx90a

On one die of an AMD Instinct MI250 (gfx90a, 104 compute units, 64 GB of
HBM2e, rated at 1.6 TB/s a die) and two AMD EPYC 7713 (128 cores in 16 NUMA
nodes), with the default sizes, on 2026-11-14 at 693f7c3053d4, each from one
run of `run.sh` on a GPU that `utils/gpu/with-gpus.py` chose, all its compute
units, in MB/s. The GPU process's column is from a later run, with its
barriers at device scope and the device's clock right (below):

| Kernel | Sequential | OpenMP, host (64 threads) | OpenMP, GPU | GPU process |
| --- | --- | --- | --- | --- |
| Copy | 26,701 | 145,275 | 597,522 | 1,281,189 |
| Mul | 25,845 | 139,869 | 603,492 | 1,254,370 |
| Add | 28,871 | 162,048 | 690,629 | 1,157,849 |
| Triad | 29,142 | 165,287 | 671,485 | 1,130,540 |
| Dot | 18,950 | 200,680 | 642,747 | 1,330,470 |

- **The host's arrays need their pages spread.** The host column is 64
  threads on the first socket's cores (`OMP_PROC_BIND=close`,
  `OMP_PLACES=cores`) under `numactl --interleave=0-7`. Without the
  interleave the same threads moved 30,000 to 33,000 MB/s: `array.init`
  fills each array on the main thread, so its pages are all on that
  thread's NUMA node, and the loops get one node's bandwidth. With 128
  threads on both sockets and `--interleave=all`, 210,000 to 313,000 MB/s.
  Filling a large array in parallel, so that each thread first touches the
  pages it later works on, would fix it without `numactl`.
- **A GPU process is faster than a target region here,** 1.7 to 2.1
  times, and than C in Copy, Mul and Dot (1.11 to 1.13 times), where on
  gfx1030 it was level or slower: its kernels have the elements on 256
  bytes (In a GPU process), and the region's arrays do not. It reaches 71
  to 83% of the rated 1.6 TB/s. That is with its barrier between its
  worker teams at device scope (2026-11-14): at system scope, as before,
  each loop's barrier wrote back and invalidated the L2. The first run's
  GPU process numbers, 709,000 to 893,000 MB/s, were from the device's
  clock, which libc took to tick at 100 MHz where gfx90a's ticks at 25:
  they were four times too high, and the GPU process was then about a
  quarter of the region's speed.

Mercury against C (`compare-c.sh "" "" 7`), the median of 7 rounds and its
range, in MB/s:

| Kernel | Mercury | C |
| --- | --- | --- |
| Copy | 601,884 (599,602 to 609,207) | 1,150,878 (1,142,996 to 1,155,116) |
| Mul | 603,601 (601,224 to 610,116) | 1,150,106 (1,149,001 to 1,156,613) |
| Add | 685,837 (681,413 to 705,331) | 161,837 (154,108 to 265,319) |
| Triad | 675,514 (667,753 to 692,729) | 157,536 (151,255 to 285,784) |
| Dot | 647,399 (632,617 to 660,550) | 1,212,295 (1,195,977 to 1,270,196) |

C's Copy, Mul and Dot reach 72 to 76% of the rated 1.6 TB/s, and Mercury's
region 52 to 53% of C's, against 59 to 80% on gfx1030: the elements' 8
bytes past the block's start cost more here than the quarter measured on
gfx1030, which is to measure. C's Add and Triad are slow as on gfx1030.

## Differences from BabelStream

- One program for every build: BabelStream's OpenMP model chooses between
  `target teams distribute parallel for` and `parallel for` when it is
  compiled; ours runs the target directive's host fallback on the host.
- Its settings come from the environment rather than the command line,
  since Merkurius's library has no lists yet, which
  `io.command_line_arguments` needs.
- No `nstream` kernel, and only double precision.
- The arrays are initialized by a kernel of the same kind, as BabelStream
  initializes them, so that, on the host, each thread first touches the
  elements it uses.

`test/Benchmarks/bandwidth.test` builds it and runs it on 100003 elements,
sequentially and on four host threads; `bandwidth-gpu.test` runs it on the
GPU, and `bandwidth-c-gpu.test` runs `bandwidth.c` there.
