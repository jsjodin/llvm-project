# Game of Life

The first reference of the demo of a stencil whose active region moves
(`docs/INPROGRESS.md`, step 1): Conway's Game of Life, dense, on one GPU,
written twice. `life.c` is the bar, in C with OpenMP offload, and `life.m`
is the same program in Mercury with Merkurius's OpenMP directives. Together
they say whether Mercury's code is slower than C's before any process is
involved, which the process-oriented version would have to make up for.

## What it does

The grid is `LIFE_SIZE` cells square (4096 by default), with a border of
dead cells around it, in one array of `(LIFE_SIZE + 2)^2` cells by rows.
About 30% of the cells start alive, chosen by a multiplicative hash of each
cell's index, so every program starts from the same grid without a random
number generator. With `LIFE_SOUP` set, only a square of that side at the
grid's centre starts so, a *soup*, and every other cell starts dead: a soup
burns for a while, sheds gliders and settles, so the live region moves, as
the sparse program's world starts (`docs/INPROGRESS.md`, sparse tiles). By
default the soup is the whole grid. A step computes every cell from its
eight neighbours into the other array: a cell with three live neighbours
lives, one with two keeps its state, and any other dies. The two arrays swap
after each step, for `LIFE_STEPS` steps (100 by default).

- **The kernels** are flat loops over the grid's cells, under
  `target teams distribute parallel do` in Mercury and
  `target teams distribute parallel for` in C, each in a function of its own,
  computing a cell's row and column from its index.
- **The arrays stay on the device** for all the steps, under
  `target data map(tofrom: A, B)`, so that a step measures its kernel and not
  copies.
- **The cells** are Mercury's `int`, 8 bytes. The C program's cell type is
  `CELL`: `int64_t` by default, to compare like with like, and `uint8_t`
  (`-DCELL=uint8_t`) as C would usually have it, which shows what Mercury's
  wider cells cost. The GPU process has both (In a GPU process, below).
- **The output** is the final population and a checksum, the sum of the live
  cells' indices, which every build must agree on, as Life is exact; and each
  step's time but the first, which includes starting the kernels, as min,
  max and average, with cells updated a second from the fastest.

## Building and running

`run.sh [build-dir] [offload-arch]` builds and runs `life.m` sequentially,
on the host's threads and on a GPU. `compare-c.sh [build-dir] [offload-arch]
[rounds]` builds `life.m` with merkc and `life.c` with the same build's clang,
with both cell types, all at -O2, runs them in turn for each round, checks
that they agree, and prints each one's median rate and average step:

```sh
python3 -I merkurius/utils/gpu/with-gpus.py --count 1 -- \
  merkurius/benchmarks/life/compare-c.sh "" gfx1030
```

On a machine that others share, both go through `utils/gpu/with-gpus.py`,
which gives them a GPU that no one else is using.

## Two nodes over TCP

`life_two.m` is step 2 of the demo: the same Life on two nodes on one
machine, over TCP on loopback, both with the GPU. Node 1 owns the top half
of the rows, node 2 the bottom half, each in an array with a halo row above
and below. After each step, a target region on the GPU makes an array of the
node's edge row, with the step's number after it, sends it to the other
node's mailbox, receives the other's and copies it into the halo. Node 2
sends its population and checksum to node 1 at the end, which prints the
whole grid's, and its step times, with the exchanges' part of them.

```sh
python3 -I merkurius/benchmarks/life/pair.py PROGRAM
```

`pair.py` starts node 2, `PROGRAM partner`, which prints its port, and then
node 1, `PROGRAM first PORT`, with a cookie of their own and a temporary
HOME. `LIFE_SIZE` and `LIFE_STEPS` pass through.

2026-11-11, gfx1030, 300 x 300 cells: an exchange from the GPU took about
240 µs, from the CPU (the sequential build) about 16 µs. A probe put most of
it on the region's arena (`docs/INPROGRESS.md`, the demo's step 2), which a
fix to the runtime is next for; this is not yet a measurement of the design.

## In a GPU process

`life-process.m` runs the same steps in a GPU process, each a loop across
the process's teams under `%$omp teams distribute parallel do`, rather than a
target region each (`docs/INPROGRESS.md`, GPU processes that run loops).
The process makes both grids in its arena, times each step by the device's
clock, counts the live cells with a loop of two reductions, and sends the
times and the count to the host, which prints them as `life.m` does.
`life-process8.m` is the same with cells of one byte, `uint8`, as C's
`uint8_t` (arrays of narrow elements, `runtime/array.h`). `compare-c.sh`
runs them as the fourth and fifth programs.

2026-11-12, gfx1030, on compute units 0-39 (`LIBOMPTARGET_AMDGPU_CU_MASK`),
the median over the rounds of each program's fastest step:

| Program | 4096², 100 steps | 1024², 200 steps |
| --- | ---: | ---: |
| Mercury, target regions | 21.8 Gcells/s | 28.3 Gcells/s |
| Mercury, GPU process | 24.7 Gcells/s | 30.0 Gcells/s |
| Mercury, GPU process, `uint8` cells | 37.3 Gcells/s | 32.8 Gcells/s |
| C, `int64_t` cells | 20.6 Gcells/s | 23.7 Gcells/s |
| C, `uint8_t` cells | 31.8 Gcells/s | 23.6 Gcells/s |

A step of the GPU process starts no kernel, which counts most where steps
are short. The others time their steps from the host, a target region's
start included.

On gfx90a, one die of an AMD Instinct MI250, all 104 compute units, the
host's threads on the other socket, the median of 5 rounds; 2026-11-14,
with the GPU process's barriers at device scope and the device's clock
right (design document, Measurements, "Barriers between teams"):

| Program | 4096², 100 steps | 1024², 200 steps |
| --- | ---: | ---: |
| Mercury, target regions | 20.6 Gcells/s | 2.46 Gcells/s |
| Mercury, GPU process | 38.5 Gcells/s | 35.6 Gcells/s |
| Mercury, GPU process, `uint8` cells | 66.0 Gcells/s | 53.7 Gcells/s |
| C, `int64_t` cells | 39.1 Gcells/s | 23.8 Gcells/s |
| C, `uint8_t` cells | 58.2 Gcells/s | 27.8 Gcells/s |

- **The GPU process is level with C at 4096² and ahead at 1024²,** 1.5 to
  1.9 times, as it starts no kernel a step; with `uint8` cells it is 1.13
  times C's `uint8_t` at 4096².
- **The target regions were not:** half C's speed at 4096² and a tenth at
  1024², where a step took 464 µs against C's 46, a fixed cost a step.
  That cost is gone (below).
- Before the barriers went to device scope, the GPU process took about 6.5
  ms a step at 4096² and 1.2 at 1024². The first gfx90a run reported a
  quarter of that, from the device's clock, which libc took to tick at 100
  MHz where gfx90a's ticks at 25.

2026-12-30, the same die (ROCR 4), on aadd21e141b4 of `merkurius/main`,
`compare-c.sh` at 1024², 200 steps, the median of 5 rounds
(docs/EXPERIMENTS.md, L1):

| Program | 1024², 200 steps | Average step |
| --- | ---: | ---: |
| Mercury, target regions | 27.3 Gcells/s | 40 µs |
| Mercury, GPU process | 33.6 Gcells/s | 33 µs |
| Mercury, GPU process, `uint8` cells | 49.6 Gcells/s | 22 µs |
| C, `int64_t` cells | 26.9 Gcells/s | 40 µs |
| C, `uint8_t` cells | 32.8 Gcells/s | 33 µs |

- **The target regions are level with C now,** at 1024² and, in single
  runs, at 4096² too: 412 µs at the fastest step against C's 420. The fixed
  cost of about 400 µs a step is gone, whichever socket the host's threads
  are on. What removed it, a Merkurius commit after 2026-11-14 or
  upstream's AMDGPU offload plugin, is not known.

## Sparse tiles

`life-sparse.m` steps only the tiles where life is, in one GPU process
(`docs/INPROGRESS.md`, sparse tiles on one place). The world is
`LIFE_WORLD` cells square (8192), dead beyond its edge, in tiles of
`LIFE_TILE` cells square (64, a power of two that divides the world), and
starts from a soup of side `LIFE_SOUP` (256) at its centre, as `life.m` and
`life.c` do with `LIFE_SOUP`, which give the same population and checksum
for the same world and `LIFE_STEPS` (1000).

- **The pool** holds `LIFE_CAPACITY` tiles' cells (the world's tiles, at
  most 8192, and the dead tile), `uint8`, in two arrays that swap after
  each step. Tile 0 is the dead tile, all zero, which stands in for a
  missing neighbour, so the step never branches on one.
- **The tiles' fields** are an array each: the place in the world, nine
  neighbours (the middle one the tile itself, so that a neighbouring cell's
  tile comes from its row and column shifted by the tile's log), the live
  cells and live edges after the last step, and the steps it has been
  quiet. A directory gives the tile at each place of the world.
- **A step** is a loop under `distribute` over the active tiles, a team
  for each, around a loop under `parallel do` over the tile's cells, which
  reduces its live cells and the bits of its live edges and corners.
- **The bookkeeping** after each step is a loop across all the teams'
  threads that decides each tile's fate from the step's results: it ends
  when it has had no live cell, and no live edge of a neighbour facing it,
  for four steps, and starts a tile beyond each live edge or corner that
  faces none, inside the world. Only when some tile has a fate does the
  process's lane end and start tiles, and a loop across the teams zero the
  new tiles' cells.

The output is the population, the checksum, the most active tiles at once
and at the end, and the steps' times, with the bookkeeping's part;
`LIFE_TRACE=1` prints each step's tiles and time, for a chart. The first
argument `host` spawns the process at the host.

`life-sparse.c` is the C reference: the same world, tiles and rules in C
with OpenMP, as a C programmer would write them for a GPU. The host keeps
the tiles' tables and does the bookkeeping; the GPU keeps the cells. Each
step is one kernel, `target teams distribute` over the active tiles with
`parallel for` over their cells, which reduce each tile's live cells and
edges. The host copies those back, a pair for each tile, and only when
tiles end or start copies the active tiles' neighbours to the GPU and
zeroes the new tiles there, a second kernel. It prints what `life-sparse.m`
prints, active tiles too.

`compare-sparse.sh` runs `life-sparse.m`, `life-sparse.c` and dense
`life.c` with `uint8_t` cells on the same world in turns, checks that they
give the same cells and that the sparse ones have the same tiles, and
prints each one's median average step and bookkeeping. The first round
writes both sparse programs' steps, with their active tiles, to
`merkurius.trace` and `c.trace`, for a chart.

2026-11-12, gfx1030, on compute units 0-39, a soup of 256², 1000 steps, the
median over 5 rounds of each program's average step:

| World, tile | Active tiles, most | Mercury, GPU process | C, sparse | C, dense |
| --- | ---: | ---: | ---: | ---: |
| 8192², 64² | 45 | 33 µs | 62 µs | 2000 µs |
| 8192², 32² | 126 | 42 µs | 64 µs | 1999 µs |
| 8192², 128² | 21 | 59 µs | 88 µs | 1998 µs |
| 2048², 64² | 57 | 37 µs | 65 µs | 138 µs |

The GPU process starts no kernel and copies nothing. With 64² tiles, a
third of its step is the bookkeeping, against nearly half of C's (design
document, Measurements, Dense stencils).

On gfx90a, 2026-11-14, GPU 1, all 104 compute units, with the GPU
process's barriers at device scope and the device's clock right, the same
soup and steps, the median over 5 rounds, the bookkeeping's part in
brackets:

| World, tile | Active tiles, most | Mercury, GPU process | C, sparse | C, dense |
| --- | ---: | ---: | ---: | ---: |
| 8192², 64² | 45 | 91 µs (41) | 80 µs (29) | 1066 µs |
| 8192², 32² | 126 | 97 µs (49) | 77 µs (34) | 1064 µs |
| 8192², 128² | 21 | 148 µs (40) | 131 µs (23) | 1066 µs |
| 2048², 64² | 57 | 93 µs (43) | 79 µs (29) | 87 µs |

The GPU process, the fastest on gfx1030, is 1.1 to 1.3 times C's sparse
program here, and 2.3 to 2.8 times its own gfx1030 step, while C's is as
fast or faster than there. Its bookkeeping, on the process's one lane, is
40 to 49 µs, against about 11 on gfx1030 at 64²: what a lane does is about three
times slower on gfx90a (design document, Measurements, "A GPU process's
blocks"). Before the barriers went to device scope its step took about
2.3 ms (575 µs by the device's clock, four times slow then).

## Several places

`life-places.m` runs the sparse world of `life-sparse.m` on several places
of one GPU, each a GPU process with a share of the GPU's teams, with a
directory on the host (`docs/INPROGRESS.md`, step 5 of the demo).
`LIFE_PLACES` (2, at most 32) is the number of places, and `LIFE_MOVES`
(4) the most tiles the directory moves a step, 0 for fixed owners; the
other settings are `life-sparse.m`'s, `LIFE_CAPACITY` for each place's pool. Its
population, checksum and active tiles are `life-sparse.m`'s for the same
world, for any number of places.

- **The directory** is the program's main. It holds the world map, which
  place owns each tile position, and alone changes it. The soup's tiles go
  round the places by rows. A new tile goes to the place whose tile asked
  for it, the first by place number if several did. After each step but
  the last, while a place has more than its share of the world's tiles and
  another fewer, it moves a tile of the one to the other, the first by
  position next to the other's tiles, so that each place's tiles stay
  together and its halos small, or else its first.
- **A place** keeps `life-sparse.m`'s pool and neighbour links, with its
  own tiles, which it steps, and ghosts: copies of the tiles that other
  places own next to its own, which it never steps. A cell at a tile's
  edge reads a ghost as it reads its own tiles, so the step is
  `life-sparse.m`'s.
- **A step:** each place steps its own tiles and sends the directory a
  summary of them, each tile's position, whether it is dead, and its live
  edges. The directory decides every tile's fate from all the summaries and
  sends every place the changes to the map. Each place applies them: it
  sends the tiles it moves to their new places, whole, and makes those
  moved to it its own, from its ghosts of them if it has them. Once its
  moved tiles have come, it sends each neighbouring place a halo, the
  border cells of its tiles next to that place's, each after its position.
  The places copy the halos into their ghosts, starting a ghost where they
  have none.
- **Before the first step,** the directory sends each place every place's
  mailbox, which it keeps in an array, and waits until each is ready.

The directory decides, rather than each place, as a tile ends only if no
neighbour's live edge faces it, and a neighbour's edges are known to its
owner alone until its halo comes. Halos and moved tiles carry their tiles'
positions, as a place may get them before the directory's map. A place's
halos wait for the tiles moved to it, which they read. No tile moves after
the last step, as the outcome reads the live cells that a step counts.

It prints how many tiles moved, after `life-sparse.m`'s output.

`compare-places.sh [build-dir] [offload-arch] [rounds]` builds
`life-sparse.m` and `life-places.m` at -O2 with `-fopenmp`, runs
`life-sparse.m` and `life-places.m` on each number of places in
`LIFE_PLACES_LIST` (1, 2 and 4) with each `LIFE_MOVES_LIST` (4) in turn for
each round, checks that they give the same cells, and prints each one's
median average step and tiles moved.

2026-11-18, gfx1030, on compute units 0-39, the default world and soup,
1000 steps, the median over 5 rounds of each one's average step:

| Program | Average step | Tiles moved |
| --- | ---: | ---: |
| `life-sparse.m` | 37 µs | |
| 1 place | 199 µs | 0 |
| 2 places | 284 µs | 15 |
| 4 places | 349 µs | 23 |

The first argument `host` spawns the places at the host. On the GPU, the
places' calls take 784 bytes of stack a lane, with or without
`-fopenmp`, within a GPU process's 1536.

## Tests

`test/Benchmarks/life.test` runs `life.m` sequentially and on the host's
threads, at -O0 and -O2; `life-gpu.test` on the GPU, checking that the
kernels are SPMD and that no step copies the arrays; `life-c-gpu.test` the C
program with both cell types; `life-two.test` and `life-two-gpu.test` the two
nodes, with even and odd splits; `life-process-gpu.test` the GPU process,
in parallel and on the process's own lane, and with `uint8` cells;
`life-sparse.test` the sparse programs at the host, `life-sparse-gpu.test`
the Mercury one on the GPU and `life-sparse-c-gpu.test` the C one;
`life-places.test` and `life-places-gpu.test` the places, with 1 to 7 of
them. All check the population and checksum, which come from an
independent program in Python, or from the dense programs for the sparse
one.
