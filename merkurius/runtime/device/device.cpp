//===-- runtime/device/device.cpp - The device's runtime ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The runtime that target regions call on a GPU (design document, "The
// device runtime"): send and receive over the offload plugin's RPC server,
// with our opcodes (rpc-opcodes.h), which the host's callback (offload.cpp)
// handles. It is compiled to bitcode, which the driver links into the device
// image beside the OpenMP device runtime, whose RPC client it uses, and into
// the image of a module's GPU process kinds, whose start object defines the
// client (process-start.cpp). The host's merkrt has the same functions for
// a region that runs on the host.
//
// It uses gpuintrin.h and LLVM's GPU libc rather than OpenMP's API, so that
// it works in a GPU process's kernel, which has no OpenMP device runtime, as
// in a region's (docs/INPROGRESS.md, GPU processes without omp target,
// step 2).
//
//===----------------------------------------------------------------------===//

#include "shared/rpc.h"
#include "../copy.h"
#include "../device-ring.h"
#include "../place.h"
#include "../rpc-opcodes.h"
#include <gpuintrin.h>
#include <stdlib.h>
#include <time.h>

// The OpenMP device runtime's client, which the plugin points at the host's
// buffer when it loads the image.
extern "C" rpc::Client __llvm_rpc_client;

// OpenMP's number of the device, in a region's image only.
extern "C" int omp_get_device_num(void) __attribute__((weak));

// The device's number, as the host's runtime knows it, or -1 if not set.
// A GPU process's image defines it in its start object, so that it is
// exported (process-start.cpp). Temporary (step 4c of GPU processes without
// omp target, docs/INPROGRESS.md): the runtime sets it when it loads such an
// image. Until then it is -1, as in a region's image, which takes OpenMP's
// number.
extern "C" [[gnu::visibility("protected"), gnu::weak]] int merk_device_number{
    -1};

// Whether the image's code makes group-private arrays, which the host reads
// when it loads a GPU process image, to launch its kernel with dynamic local
// memory for them (gpu-processes.cpp, GroupBytes): lowering defines it as 1
// in a module that has them (docs/INPROGRESS.md, GPU processes that run
// loops, (s5)).
extern "C" [[gnu::visibility("protected"), gnu::weak]] int
    merk_device_group_private{0};

// The stack, a lane, that the image's kernel was launched with, which its
// recursion checks (process-start.cpp, which defines it for a GPU process's
// image). In a region's image nothing sets it, and there is no limit.
extern "C" [[gnu::visibility("protected"),
    gnu::weak]] uint32_t merk_device_stack_bytes{0xffffffffu};

// The stack pointer, which is an offset in the lane's scratch.
extern "C" __attribute__((address_space(5))) void *merk_device_stack_save(
    void) __asm("llvm.stacksave.p5");

extern "C" [[noreturn]] void merk_device_stack_overflow(void);

// Back to the return of merk_place_guard from deep in a GPU process
// (ProcessJump), with what the guard saved: the exec mask first, which the
// scalar moves after it do not use, then the stack's pointers and the
// return address, which the guard's caller finds in s[30:31] as after any
// return. The values are in registers that the moves do not overwrite
// before they are read. It calls back into nothing (leaf, which clang gives
// only a function of external linkage), so neither does its assembly,
// which keeps it and its callers norecurse and the kernel's stack static
// (CodeGen/process-kernels.m).
extern "C" [[noreturn, gnu::noinline, gnu::leaf,
    gnu::visibility("hidden")]] void
merk_device_jump_back(uint64_t pc, uint64_t exec, uint32_t stack,
    uint32_t frame, uint32_t base) {
  __asm__ volatile("s_mov_b64 exec, %3\n\t"
                   "s_mov_b32 s32, %0\n\t"
                   "s_mov_b32 s33, %1\n\t"
                   "s_mov_b32 s34, %2\n\t"
                   "s_mov_b64 s[30:31], %4\n\t"
                   "s_setpc_b64 s[30:31]"
                   :
                   : "{s8}"(stack), "{s9}"(frame), "{s10}"(base),
                   "{s[4:5]}"(exec), "{s[6:7]}"(pc)
                   : "memory");
  __builtin_unreachable();
}

namespace {

int DeviceNumber() {
  int number{__scoped_atomic_load_n(
      &merk_device_number, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE)};
  if (number >= 0) {
    return number;
  }
  return omp_get_device_num ? omp_get_device_num() : 0;
}

// Nanoseconds by libc's steady clock, whose frequency the offload plugin
// gives libc when it loads the image (setupLibcClock): libc would take it to
// be 100 MHz, but gfx90a's ticks at 25 MHz.
int64_t Now() {
  timespec time;
  clock_gettime(CLOCK_MONOTONIC, &time);
  return static_cast<int64_t>(time.tv_sec) * 1000000000 + time.tv_nsec;
}

// The time `milliseconds` from now, or the end of time for a wait of more
// than about 146 years.
int64_t Deadline(int64_t milliseconds) {
  constexpr int64_t kLongest{INT64_MAX / 2 / 1000000};
  if (milliseconds > kLongest) {
    return INT64_MAX;
  }
  return Now() + milliseconds * 1000000;
}

} // namespace

using merkurius::runtime::ArrayHeaderWords;
using merkurius::runtime::ArrayWords;
using merkurius::runtime::CopyWords;
using merkurius::runtime::DeviceRing;
using merkurius::runtime::kArenaClearWords;
using merkurius::runtime::kBumpWords;
using merkurius::runtime::kChunkBytes;
using merkurius::runtime::kFailNumbers;
using merkurius::runtime::HopTable;
using merkurius::runtime::kGroupAbort;
using merkurius::runtime::kNoRegionSlot;
using merkurius::runtime::kPeerInline;
using merkurius::runtime::kPeerInlineWords;
using merkurius::runtime::kPeerQueueSlots;
using merkurius::runtime::kPlaceIdle;
using merkurius::runtime::kPlaceReserved;
using merkurius::runtime::kPlaceRunning;
using merkurius::runtime::kPlaceTeamThreads;
using merkurius::runtime::kPlaceWorking;
using merkurius::runtime::kProcessLoopReductions;
using merkurius::runtime::kProcessLoopWords;
using merkurius::runtime::kProcessQueueSlots;
using merkurius::runtime::kRegionRingSlots;
using merkurius::runtime::kRegionSlotClearing;
using merkurius::runtime::kRegionSlots;
using merkurius::runtime::kRegionSlotWords;
using merkurius::runtime::kRingCacheSlots;
using merkurius::runtime::kRingClosed;
using merkurius::runtime::kRingOfArrays;
using merkurius::runtime::kRingOfTerms;
using merkurius::runtime::kRingOfWords;
using merkurius::runtime::kRingSlots;
using merkurius::runtime::kSendPoolBlock;
using merkurius::runtime::kSendPoolOrders;
using merkurius::runtime::kSendPoolQuickOrders;
using merkurius::runtime::kTeamsPlace;
using merkurius::runtime::PeerQueue;
using merkurius::runtime::PeerQueueSlot;
using merkurius::runtime::PlaceSlot;
using merkurius::runtime::PlaceSlots;
using merkurius::runtime::PlaceTable;
using merkurius::runtime::ProcessQueue;
using merkurius::runtime::ProcessQueueSlot;
using merkurius::runtime::RegionSlotGeneration;
using merkurius::runtime::RegionSlotNumber;
using merkurius::runtime::ReturnRing;
using merkurius::runtime::ReturnRingSlot;
using merkurius::runtime::RingSlots;
using merkurius::runtime::rpcAttach;
using merkurius::runtime::rpcChunk;
using merkurius::runtime::rpcCopyPeer;
using merkurius::runtime::rpcProcessFailed;
using merkurius::runtime::rpcDmaBytes;
using merkurius::runtime::rpcDrain;
using merkurius::runtime::rpcFail;
using merkurius::runtime::rpcGiveArray;
using merkurius::runtime::rpcPeerDmaBytes;
using merkurius::runtime::rpcPinnedChunk;
using merkurius::runtime::rpcProcessEnded;
using merkurius::runtime::rpcRoute;
using merkurius::runtime::rpcSend;
using merkurius::runtime::rpcSendArrayFromDevice;
using merkurius::runtime::rpcSendTerm;
using merkurius::runtime::rpcTakeArray;
using merkurius::runtime::rpcTakeArrayInto;
using merkurius::runtime::rpcTakeTerm;
using merkurius::runtime::rpcTeamsStall;
using merkurius::runtime::SendPool;
using merkurius::runtime::SendPoolClearBytes;

namespace {

// A chunk of the arena, which the host allocated on the device: its size
// in bytes, and how many of them are taken, this header's included. The
// count may pass the size, by the allocations that did not fit.
struct Chunk {
  uint64_t size;
  uint64_t used;
};

// Where cells are bumped from: the current chunk, or none, which the host
// clears when it frees the chunks; and whether a wave is asking the host for
// a new chunk. One asks at a time: a chunk that lost a race to become the
// current one would be wasted but for one cell, and a GPU has thousands of
// waves.
struct Bump {
  Chunk *current;
  uint32_t refilling;
  uint32_t unused;
};
static_assert(sizeof(Bump) == kBumpWords * sizeof(uint64_t));

// An arena: its chunks, freed when no region is running, or for a GPU
// process's when it ends. It has the table of the rings this device has
// attached, by the mailbox's slot, each in the arena, which the host clears
// with it.
struct RingEntry {
  uint64_t slot, generation, secret;
  DeviceRing *ring;
  // The next message to take: only this device's receiver moves it.
  uint64_t head;
  // The next ring whose mailbox's slot falls in the same place of the table.
  RingEntry *next;
};

struct TeamTable;

struct Block;

// A GPU process's arena also has the blocks that it holds (Block): those
// its own wave made, which it may free, and those its worker teams made in
// its loops, freed when it ends; and the bytes they take, which the host
// reports the most of (MERK_CHECK_PROCESS_MEMORY). Only the own wave counts
// its own blocks, `held` and `peak`, without atomics, which cost it a round
// trip each; the workers add theirs to `teamHeld`, with an atomic whose
// result none waits for. As the workers' blocks stay until the process
// ends, the most it held is at most `peak` and `teamHeld` together, which
// it reports.
struct Route;

// Where a stop or an uncaught exception in a GPU process jumps back to: the
// return of the kernel's call of merk_place_guard into the process, which
// merkc makes (Lowering.cpp, AddProcessGuard). The guard keeps no register
// for its caller, so the jump restores only what the guard had where it
// called the process: the address it returns to, the exec mask, and the
// stack, frame and base pointers, which it saved here. `outcome` is how the
// process ended.
struct ProcessJump {
  uint64_t pc;
  uint64_t exec;
  uint32_t stack, frame, base;
  uint32_t outcome;
};

// A ProcessJump's outcome (place.h).
using merkurius::runtime::kProcessEndedFailed;
using merkurius::runtime::kProcessEndedStopped;

struct Select;

struct Arena {
  Bump bump;
  RingEntry *rings[kRingCacheSlots];
  Block *blocks;
  Block *teamBlocks;
  uint64_t held;
  uint64_t peak;
  uint64_t teamHeld;
  Route *routes;
  void *small[merkurius::runtime::kSmallClasses];
  uint64_t smallBytes;
  uint64_t returnRing;
  uint64_t returnHop;
  uint64_t returnCount;
  uint64_t returnBytes;
  uint64_t returns[merkurius::runtime::kReturnBatch];
  Select *select;
  ProcessJump jump;
};
static_assert(sizeof(Arena) == kArenaClearWords * sizeof(uint64_t));
static_assert(sizeof(ProcessJump) ==
    merkurius::runtime::kProcessJumpWords * sizeof(uint64_t));
Arena arena{{nullptr, 0, 0}, {}, nullptr, nullptr, 0, 0, 0, nullptr, {}, 0, 0,
    0, 0, 0, {}, nullptr, {}};

// In a region's image, by the slot of each region that runs (device-ring.h):
// where its cells are bumped from, its teams' table if it is a target teams
// region, which its first team to start makes, and the table of the rings
// it has attached, by the mailbox's slot; and the generation of the region
// whose they are (device-ring.h). The host takes back a region's chunks when
// it ends, and frees a ring once no running region or GPU process has
// attached it; the next region of the slot clears its words as it starts. A
// GPU process keeps its table of rings in its arena.
struct RegionSlot {
  Bump bump;
  TeamTable *teams;
  uint64_t generation;
  RingEntry *rings[kRegionRingSlots];
};
static_assert(sizeof(RegionSlot) == kRegionSlotWords * sizeof(uint64_t));
RegionSlot regionSlots[kRegionSlots];

// The slot of the region that the team runs, which merk_device_region_enter
// sets at the start of each of its teams, since local memory starts
// undefined.
template <typename T> using Local = __attribute__((address_space(3))) T;
[[clang::loader_uninitialized]] Local<RegionSlot *> regionSlot;

// In the kernel of a GPU's processes (place.h), the arena of the process
// that each wave of the team runs, by the wave's place in the team, which
// the wave sets as the process starts.
constexpr uint32_t kMostPlaceWaves{kPlaceTeamThreads / 32};
// The threads of a team of merk_place, which has exactly kPlaceTeamThreads
// (process-start.cpp). Its code uses this, not __gpu_num_threads_x(), which
// loads the dispatch's sizes from the kernel's implicit arguments. The
// plugin keeps those in host memory, so each load crosses the bus: one in
// the reduction of a process's loop took 2.5 µs of its 3.4 on the gfx1030.
constexpr uint32_t kTeamThreads{kPlaceTeamThreads};
// The most sleeps of an idle wave of merk_place between looks at its slot.
constexpr uint32_t kMostPlaceSleeps{64};
[[clang::loader_uninitialized]] Local<Arena *> placeArenas[kMostPlaceWaves];

// In the same kernel, the queue of the process that each wave of the team
// runs, by the wave's place in the team (place.h, ProcessQueue), which the
// wave sets as the process starts; and the kernel's table, which every wave
// sets as the kernel starts, the same for all.
[[clang::loader_uninitialized]] Local<ProcessQueue *>
    placeQueues[kMostPlaceWaves];
// The route that each wave's process last took to send, and to receive
// (RouteOf), by the wave's place in the team; null as the process starts.
struct Route;
enum RouteUse { kRouteToReceive, kRouteToSend };
[[clang::loader_uninitialized]] Local<Route *> lastRoutes[2][kMostPlaceWaves];

// By wave of the team, whether its process holds copies to return
// (HoldReturn), so that a send or a poll that finds none pays no load of
// the arena.
[[clang::loader_uninitialized]] Local<uint32_t> holdsReturns[kMostPlaceWaves];
PlaceTable *placeTable{nullptr};
// Whether the kernel counts its blocks of messages (PlaceTable's `check`).
uint32_t countBlocks{0};
// From how many bytes a process's worker teams fill and copy for it
// (PlaceTable's `bulkBytes`, Bulk).
uint64_t bulkBytes{~uint64_t{0}};
// Each team's local memory for its group-private arrays (PlaceTable's
// `groupBytes`, GroupAllocate).
uint64_t groupBytes{0};
// For direct sends between GPUs, the peer queue of the process that each
// wave of the team runs, or null (place.h, PeerQueue); and the GPU's send
// pool, its bytes, and its return ring, the same for every kernel of the
// GPU, or null (PlaceTable's `sendPool`, `sendPoolBytes` and `returns`).
[[clang::loader_uninitialized]] Local<PeerQueue *>
    placePeerQueues[kMostPlaceWaves];
// By wave of the team, the `head` of its process's queue and of its peer
// queue, which only the process reads, kept here as it moves so that a
// look at either queue pays no load for it (docs/INPROGRESS.md, The cost of
// a message); the queues' own words, which the next process of the slot
// starts from, are stored as they move too.
[[clang::loader_uninitialized]] Local<uint64_t> queueHeads[kMostPlaceWaves];
[[clang::loader_uninitialized]] Local<uint64_t> peerHeads[kMostPlaceWaves];
SendPool *sendPool{nullptr};
uint64_t sendPoolBytes{0};
ReturnRing *returnRing{nullptr};
// The GPU's hops to other nodes of the machine (PlaceTable's `hops`), or
// null.
HopTable *hopTable{nullptr};

// Counts blocks of messages that no process holds, if the kernel does.
void CountBlocks(int64_t change) {
  if (countBlocks) {
    __scoped_atomic_fetch_add(
        &__atomic_load_n(&placeTable, __ATOMIC_RELAXED)->blocks, change,
        __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }
}

// Counts in the kernel's table, if it counts its blocks, a message put in a
// peer queue, or a copy in a send pool made or given back (PlaceTable).
void CountPeer(int64_t PlaceTable::*field, int64_t change) {
  if (countBlocks) {
    __scoped_atomic_fetch_add(
        &(__atomic_load_n(&placeTable, __ATOMIC_RELAXED)->*field), change,
        __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }
}

// A kernel's queues' making, and a process's opening and closing of its own
// (Messages between the processes of a kernel, below).
void MakeQueue(PlaceTable *table, uint64_t wave);
ProcessQueue *OpenQueue(PlaceTable *table, PlaceSlot *slot, uint64_t wave);
void CloseQueue(ProcessQueue *queue);
PeerQueue *OpenPeerQueue(PlaceTable *table, PlaceSlot *slot, uint64_t wave);
void ClosePeerQueue(PeerQueue *queue);
void FlushReturns();
bool InProcess();

// A process's control block, in its arena, through which it runs its loops
// across its worker teams (place.h): the counts of the barrier that the
// process's wave and its worker teams cross together, how many cross it, the
// loop that runs, its first counter, its step and its trip count, whether
// it is a distribute loop, which the teams' first waves run, and the words
// its body takes; whether the process has ended; and the process's arena,
// which the workers bump the cells of the loops' bodies from.
struct ProcessControl {
  int64_t arrived;
  int64_t rounds;
  int64_t crossing;
  uint64_t loop;
  int64_t first;
  int64_t step;
  int64_t count;
  uint64_t distribute;
  uint64_t end;
  Arena *arena;
  // A distribute loop's iterations that worker teams have taken, each the
  // next as it ends its last (Distribute).
  int64_t taken;
  uint64_t values[kProcessLoopWords];
  // The loop's reductions: how many, their values before the loop, which the
  // process sets and which are their results after it, how many worker
  // teams have stored their partial results, and each team's partial
  // results, kProcessLoopReductions words a team, which follow the block.
  uint64_t reductions;
  uint64_t stored;
  uint64_t results[kProcessLoopReductions];
  uint64_t partials[];
};

// The control block of the process that each wave of the team runs, by the
// wave's place in the team, or null for one without worker teams, and for a
// worker team's waves.
[[clang::loader_uninitialized]] Local<ProcessControl *>
    placeControls[kMostPlaceWaves];

// The partial results of a loop's reductions of each wave of a worker team,
// which the team's first thread combines.
[[clang::loader_uninitialized]] Local<uint64_t>
    wavePartials[kMostPlaceWaves][kProcessLoopReductions];

// Whether the worker team is the last to store its partial results of a
// loop's reductions, which then combines all the teams'.
[[clang::loader_uninitialized]] Local<uint32_t> lastToStore;

// In a worker team, the loop under parallel do that the team's first wave,
// running a distribute loop's body, has the team's threads run
// (merk_device_team_loop), or that the team's share of the distribute loop
// has ended; with the words its body takes, and its reductions' values
// before it, which are their results after it.
struct TeamLoop {
  uint64_t loop;
  int64_t first;
  int64_t step;
  int64_t count;
  uint64_t reductions;
  uint64_t end;
};
[[clang::loader_uninitialized]] Local<TeamLoop> teamLoop;
// The runtime's own loop in `teamLoop.loop`, a fill (TeamMainFill), where a
// loop's is its number in the module (MLIRGenProcesses.cpp).
constexpr uint64_t kTeamFillLoop{~uint64_t{0}};
[[clang::loader_uninitialized]] Local<uint64_t> teamValues[kProcessLoopWords];
[[clang::loader_uninitialized]] Local<uint64_t>
    teamResults[kProcessLoopReductions];

// By the wave's place in the team, whether it runs a distribute loop's body,
// as the first wave of a worker team does, all its lanes the same: they
// make one cell between them (merk_device_alloc), and may run a loop across
// the team's threads. Each wave sets its own when it starts a process or
// works for one.
[[clang::loader_uninitialized]] Local<uint32_t> teamMains[kMostPlaceWaves];

// By the wave's place in the team, whether it runs a process, whose blocks
// it may free (Block), rather than working for one.
[[clang::loader_uninitialized]] Local<uint32_t> processWaves[kMostPlaceWaves];

// By the wave's place in the team, for its process, so that a stop can end
// it from anywhere in its body (StopIfAsked): its slot, the slot's number,
// its incarnation, and its receives since it last read its slot's `stop`.
[[clang::loader_uninitialized]] Local<PlaceSlot *> placeSlots[kMostPlaceWaves];
[[clang::loader_uninitialized]] Local<uint64_t> placeWaves[kMostPlaceWaves];
[[clang::loader_uninitialized]] Local<uint64_t>
    placeIncarnations[kMostPlaceWaves];
[[clang::loader_uninitialized]] Local<uint32_t> stopReceives[kMostPlaceWaves];

// A worker team's group-private arrays (docs/INPROGRESS.md, GPU processes
// that run loops, (s5)), which its first wave makes in a distribute loop's
// body, each iteration's gone at the next's start: the bytes of the team's
// local memory they take; the blocks of those that did not fit, in the
// process's memory instead; and how the next array the wave makes is
// group private, if it is (merk_device_group_next).
struct GroupSpill {
  GroupSpill *next;
  void *raw;
  uint64_t bytes;
  uint64_t unused;
};
static_assert(sizeof(GroupSpill) % 16 == 0);
[[clang::loader_uninitialized]] Local<uint64_t> groupUsed;
[[clang::loader_uninitialized]] Local<GroupSpill *> groupSpills;
[[clang::loader_uninitialized]] Local<uint32_t> groupNext;

} // namespace

// The team's dynamic local memory, after its static local memory, of
// groupBytes bytes: the kernel's launch sizes it.
extern "C" alignas(16) __gpu_local uint64_t merk_group_memory[];

// Whether this is a GPU process's image, whose start object defines it as
// 1 (process-start.cpp). In a region's image it stays 0, and the compiler
// folds what depends on it.
extern "C"
    [[gnu::visibility("hidden"), gnu::weak]] int merk_device_process_image{0};

namespace {

// The arena of what runs, for its tables: a region's image has one, its
// global, and each GPU process one of its own, which the host allocates and
// frees when the process ends (gpu-processes.cpp). The wave that runs the
// process keeps it in local memory, so it is found from anywhere in the
// process.
Arena *CurrentArena() {
  if (!merk_device_process_image) {
    return &arena;
  }
  return placeArenas[__gpu_thread_id_x() / __gpu_num_lanes()];
}

// Tells the host that the process of the slot has ended, and the most
// bytes of blocks it held at once, and whether it was stopped
// (rpcProcessEnded).
void ProcessEnded(
    PlaceTable *table, uint64_t slot, uint64_t peak, uint32_t outcome) {
  rpc::Client::Port port{__llvm_rpc_client.open<rpcProcessEnded>()};
  port.send([&](rpc::Buffer *buffer, uint32_t) {
    buffer->data[0] = static_cast<uint64_t>(DeviceNumber());
    buffer->data[1] = reinterpret_cast<uint64_t>(table);
    buffer->data[2] = slot;
    buffer->data[3] = peak;
    buffer->data[4] = outcome;
  });
  port.recv([](rpc::Buffer *, uint32_t) {});
}

// Where the cells of what runs are bumped from: a GPU process's arena, or
// the slot of the region.
Bump *CurrentBump() {
  if (merk_device_process_image) {
    return &CurrentArena()->bump;
  }
  return &regionSlot->bump;
}

// A new chunk from the host, the current one from now on, of at least
// `bytes` after its header, of which the first `bytes` are taken. The host
// frees a region's chunks when it ends, and others when no region runs.
void *NewChunk(Bump *bump, uint64_t bytes) {
  uint64_t wanted{sizeof(Chunk) + bytes};
  Chunk *chunk{nullptr};
  uint64_t size{0};
  auto *region{reinterpret_cast<RegionSlot *>(bump)};
  uint64_t slot{region >= regionSlots && region < regionSlots + kRegionSlots
          ? static_cast<uint64_t>(region - regionSlots)
          : kNoRegionSlot};
  {
    rpc::Client::Port port{__llvm_rpc_client.open<rpcChunk>()};
    port.send([&](rpc::Buffer *buffer, uint32_t) {
      buffer->data[0] = static_cast<uint64_t>(DeviceNumber());
      buffer->data[1] = reinterpret_cast<uint64_t>(bump);
      buffer->data[2] = wanted > kChunkBytes ? wanted : kChunkBytes;
      buffer->data[3] = slot;
    });
    port.recv([&](rpc::Buffer *buffer, uint32_t) {
      chunk = reinterpret_cast<Chunk *>(buffer->data[0]);
      size = buffer->data[1];
    });
  }
  chunk->size = size;
  chunk->used = wanted;
  __atomic_store_n(&bump->current, chunk, __ATOMIC_RELEASE);
  return chunk + 1;
}

// `bytes` bumped from the chunks of `bump`. When they do not fit, one lane
// on the device asks the host for a new chunk and takes its cell from it;
// the others sleep and try again in it.
void *Allocate(Bump *bump, uint64_t bytes) {
  bytes = (bytes + 7) & ~uint64_t{7};
  for (;;) {
    Chunk *chunk{__atomic_load_n(&bump->current, __ATOMIC_ACQUIRE)};
    if (chunk) {
      uint64_t at{__atomic_fetch_add(&chunk->used, bytes, __ATOMIC_RELAXED)};
      if (at + bytes <= chunk->size) {
        return reinterpret_cast<char *>(chunk) + at;
      }
    }
    uint32_t idle{0};
    if (rpc::is_first_lane(rpc::get_lane_mask()) &&
        __atomic_compare_exchange_n(&bump->refilling, &idle, 1, false,
            __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
      // Another wave may have made one since this one looked.
      void *cell{nullptr};
      if (__atomic_load_n(&bump->current, __ATOMIC_ACQUIRE) == chunk) {
        cell = NewChunk(bump, bytes);
      }
      __atomic_store_n(&bump->refilling, 0, __ATOMIC_RELEASE);
      if (cell) {
        return cell;
      }
    } else {
      __builtin_amdgcn_s_sleep(127);
    }
  }
}

// The region's slot, cleared if its words are an earlier region's, by the
// first wave of the region to find so; the first lane of each wave asks, so
// that no lane waits for another of its own wave. A wave that finds another
// clearing it waits for that one. Only this GPU's waves use the slot while
// the region runs, so the atomics are the device's: at the system's scope,
// gfx12 invalidates and writes back its L2 for each, which made a stencil's
// target region 36% slower than C on gfx1201 (design document, Measurements,
// The RX 9070 XT).
void ClaimRegionSlot(RegionSlot *slot, uint64_t generation) {
  for (;;) {
    uint64_t seen{__scoped_atomic_load_n(
        &slot->generation, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE)};
    if (seen == generation) {
      return;
    }
    if (seen != kRegionSlotClearing &&
        __scoped_atomic_compare_exchange_n(&slot->generation, &seen,
            kRegionSlotClearing, false, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED,
            __MEMORY_SCOPE_DEVICE)) {
      slot->bump.current = nullptr;
      slot->bump.refilling = 0;
      slot->bump.unused = 0;
      slot->teams = nullptr;
      for (uint64_t i{0}; i < kRegionRingSlots; ++i) {
        slot->rings[i] = nullptr;
      }
      __scoped_atomic_store_n(&slot->generation, generation,
          __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
      return;
    }
    __builtin_amdgcn_s_sleep(1);
  }
}

} // namespace

// At the start of each team of a target region, before it makes a cell: the
// slot that the host gave the region, and its generation (merk_region_enter).
extern "C" void merk_device_region_enter(uint64_t word) {
  RegionSlot *slot{&regionSlots[RegionSlotNumber(word)]};
  if (rpc::is_first_lane(rpc::get_lane_mask())) {
    ClaimRegionSlot(slot, RegionSlotGeneration(word));
  }
  regionSlot = slot;
}

// Memory that the threads of a parallel region on the device can all reach,
// unlike a thread's stack. Freed in the reverse order.
extern "C" void *__kmpc_alloc_shared(uint64_t bytes);
extern "C" void __kmpc_free_shared(void *pointer, uint64_t bytes);

extern "C" void *merk_device_shared_alloc(uint64_t bytes) {
  return __kmpc_alloc_shared(bytes);
}

extern "C" void merk_device_shared_free(void *pointer, uint64_t bytes) {
  __kmpc_free_shared(pointer, bytes);
}

namespace {

// A block of a GPU process's memory (docs/INPROGRESS.md, Memory that a GPU
// process gives back): its header, just before the bytes it gives, which
// start on 16 bytes, or on 256 after an array's header words. The process's
// own blocks are on a list, through `next` and `prev`, that only its wave
// changes, so that it can free one; its worker teams' are on a list of their
// own, through `next` alone, which their lanes push onto together, and go
// when the process ends. A message the process receives is a group of
// blocks, its first block their leader, on the list, and the rest after it
// through `member`, so that freeing any of them frees the message.
struct Block {
  Block *next;
  Block *prev;
  // What the allocator gave, and how many bytes.
  void *raw;
  uint64_t bytes;
  Block *leader;
  Block *member;
};
static_assert(sizeof(Block) % 16 == 0);

// A worker team's block, which only the process's end frees.
Block *const kTeamBlock{reinterpret_cast<Block *>(uintptr_t{1})};

Block *BlockOf(void *bytes) {
  return reinterpret_cast<Block *>(
      reinterpret_cast<uintptr_t>(bytes) - sizeof(Block));
}

// Blocks of at least half of one of libc's slabs, which libc asks the host
// for over RPC, rounded up to 2 MiB, and gives back the same way. The image
// keeps such blocks that processes have freed, by their size, up to
// kLargeCacheBytes, and reuses them before it asks libc. A GPU has an
// image of its own, so each GPU has its cache.
constexpr uint64_t kLargeBytes{uint64_t{1} << 20};
constexpr uint64_t kLargeRound{uint64_t{2} << 20};
constexpr uint64_t kLargeCacheBytes{uint64_t{512} << 20};

struct LargeBlock {
  LargeBlock *next;
  uint64_t bytes;
};

struct LargeCache {
  uint32_t lock;
  uint64_t bytes;
  LargeBlock *first;
};
LargeCache largeCache{0, 0, nullptr};

// Runs `use` with the cache's lock held. A lane that holds the lock runs
// `use` and lets go inside the loop, so that lanes of one wave that wait for
// it do not keep it from going on.
template <typename Use> void WithLargeCache(Use use) {
  for (;;) {
    if (__atomic_exchange_n(&largeCache.lock, 1, __ATOMIC_ACQUIRE) == 0) {
      use();
      __atomic_store_n(&largeCache.lock, 0, __ATOMIC_RELEASE);
      return;
    }
    __builtin_amdgcn_s_sleep(1);
  }
}

[[noreturn]] void OutOfDeviceMemory(uint64_t bytes);
[[noreturn]] void GroupTooBig(uint64_t bytes, uint64_t left);

// `bytes` from libc's allocator or the cache, and in `given` how many it
// gave.
void *RawAllocate(uint64_t bytes, uint64_t &given) {
  if (bytes < kLargeBytes) {
    given = bytes;
    void *raw{malloc(bytes)};
    if (!raw) {
      OutOfDeviceMemory(bytes);
    }
    return raw;
  }
  given = (bytes + kLargeRound - 1) & ~(kLargeRound - 1);
  LargeBlock *found{nullptr};
  WithLargeCache([&]() {
    for (LargeBlock **at{&largeCache.first}; *at; at = &(*at)->next) {
      if ((*at)->bytes == given) {
        found = *at;
        *at = found->next;
        largeCache.bytes -= given;
        return;
      }
    }
  });
  if (found) {
    return found;
  }
  void *raw{malloc(given)};
  if (!raw) {
    OutOfDeviceMemory(given);
  }
  return raw;
}

// Gives back what RawAllocate gave: a large block to the cache, unless it
// is full.
void RawFree(void *raw, uint64_t bytes) {
  if (bytes < kLargeBytes) {
    free(raw);
    return;
  }
  bool kept{false};
  WithLargeCache([&]() {
    if (largeCache.bytes + bytes <= kLargeCacheBytes) {
      auto *block{static_cast<LargeBlock *>(raw)};
      block->bytes = bytes;
      block->next = largeCache.first;
      largeCache.first = block;
      largeCache.bytes += bytes;
      kept = true;
    }
  });
  if (!kept) {
    free(raw);
  }
}

// A GPU process's cache of small blocks: libc's malloc and
// free on the GPU cost some microseconds each, from one lane, and a process
// that receives a message makes and frees blocks for it every time. A block
// of a process's own wave, of up to 64 KiB, is a power of two from 64 bytes,
// a class; a freed block whose size is a class goes on the arena's list for
// it, up to kSmallCacheBytes in all, and a new one of that class is the
// last freed. Worker teams make blocks at the same time as their process,
// from libc. The process's end gives the cache back to libc.
constexpr uint64_t kSmallLeastOrder{6};
constexpr uint64_t kSmallCacheBytes{uint64_t{1} << 20};

// The class of a block of `bytes`, or kSmallClasses if it is larger.
uint64_t SmallClass(uint64_t bytes) {
  uint64_t order{
      bytes <= 1 ? 0 : 64 - static_cast<uint64_t>(__builtin_clzll(bytes - 1))};
  order = order < kSmallLeastOrder ? kSmallLeastOrder : order;
  uint64_t index{order - kSmallLeastOrder};
  return index < merkurius::runtime::kSmallClasses
      ? index
      : merkurius::runtime::kSmallClasses;
}

// Gives back a block of the process's own wave: to the cache if its size
// is a class and the cache has room, or to libc.
void SmallFree(Arena *arena, void *raw, uint64_t bytes) {
  uint64_t index{SmallClass(bytes)};
  if (index < merkurius::runtime::kSmallClasses &&
      bytes == uint64_t{1} << (index + kSmallLeastOrder) &&
      arena->smallBytes + bytes <= kSmallCacheBytes) {
    *static_cast<void **>(raw) = arena->small[index];
    arena->small[index] = raw;
    arena->smallBytes += bytes;
    return;
  }
  RawFree(raw, bytes);
}

// As the process ends: the cache, to libc.
void FreeSmallCache(Arena *arena) {
  for (uint64_t index{0}; index < merkurius::runtime::kSmallClasses; ++index) {
    for (void *raw{arena->small[index]}; raw;) {
      void *next{*static_cast<void **>(raw)};
      RawFree(raw, uint64_t{1} << (index + kSmallLeastOrder));
      raw = next;
    }
    arena->small[index] = nullptr;
  }
  arena->smallBytes = 0;
}

// NewBlock for the process's own wave, from its cache. Every word of the
// arena that it needs is loaded before its first store, so that the loads
// are in flight together, and the cached block's link after them: two round
// trips to the GPU's memory, where one after another took about five
// (docs/INPROGRESS.md, The cost of a message).
void *NewOwnBlock(Arena *arena, uint64_t asked, uint64_t before, Block *leader) {
  constexpr uint64_t kAlign{256};
  uint64_t index{SmallClass(asked)};
  bool small{index < merkurius::runtime::kSmallClasses};
  void *raw{small ? arena->small[index] : nullptr};
  uint64_t smallBytes{arena->smallBytes};
  uint64_t held{arena->held};
  uint64_t peak{arena->peak};
  Block *first{leader ? nullptr : arena->blocks};
  uint64_t given{0};
  if (raw) {
    given = uint64_t{1} << (index + kSmallLeastOrder);
    arena->small[index] = *static_cast<void **>(raw);
    arena->smallBytes = smallBytes - given;
  } else {
    raw = RawAllocate(
        small ? uint64_t{1} << (index + kSmallLeastOrder) : asked, given);
  }
  uintptr_t start{reinterpret_cast<uintptr_t>(raw) + sizeof(Block)};
  if (before) {
    start += (kAlign - (start + before) % kAlign) % kAlign;
  }
  Block *block{BlockOf(reinterpret_cast<void *>(start))};
  block->raw = raw;
  block->bytes = given;
  held += given;
  arena->held = held;
  arena->peak = held > peak ? held : peak;
  if (leader) {
    block->leader = leader;
    block->member = leader->member;
    leader->member = block;
    block->next = nullptr;
    block->prev = nullptr;
    return reinterpret_cast<void *>(start);
  }
  block->leader = block;
  block->member = nullptr;
  block->prev = nullptr;
  block->next = first;
  if (first) {
    first->prev = block;
  }
  arena->blocks = block;
  return reinterpret_cast<void *>(start);
}

// A block of `bytes` for what runs on the wave, whose bytes start on 256
// bytes after `before` bytes, or on 16 if `before` is 0; in `leader`'s
// group if it is not null. The process's own wave takes it from its cache
// of small blocks (NewOwnBlock); a worker team's block goes on the arena's
// list of them, which only the process's end frees.
void *NewBlock(Arena *arena, uint64_t bytes, uint64_t before, Block *leader) {
  constexpr uint64_t kAlign{256};
  uint64_t given{0};
  uint64_t asked{sizeof(Block) + bytes + (before ? kAlign : 0)};
  if (processWaves[__gpu_thread_id_x() / __gpu_num_lanes()]) {
    return NewOwnBlock(arena, asked, before, leader);
  }
  void *raw{RawAllocate(asked, given)};
  uintptr_t start{reinterpret_cast<uintptr_t>(raw) + sizeof(Block)};
  if (before) {
    start += (kAlign - (start + before) % kAlign) % kAlign;
  }
  Block *block{BlockOf(reinterpret_cast<void *>(start))};
  block->raw = raw;
  block->bytes = given;
  __scoped_atomic_fetch_add(
      &arena->teamHeld, given, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  block->prev = kTeamBlock;
  block->leader = block;
  block->member = nullptr;
  Block *first{__atomic_load_n(&arena->teamBlocks, __ATOMIC_RELAXED)};
  do {
    block->next = first;
  } while (!__atomic_compare_exchange_n(&arena->teamBlocks, &first, block,
      true, __ATOMIC_RELEASE, __ATOMIC_RELAXED));
  return reinterpret_cast<void *>(start);
}

// Gives back a block and the rest of its group, which are on no list. Only
// the process's own wave frees blocks, to its cache; a worker's block goes
// as the process ends, uncounted.
void FreeGroup(Arena *arena, Block *leader) {
  for (Block *block{leader}; block;) {
    Block *member{block->member};
    if (block->prev != kTeamBlock) {
      arena->held -= block->bytes;
    }
    SmallFree(arena, block->raw, block->bytes);
    block = member;
  }
}

// As the process ends: every block it holds.
void FreeProcessBlocks(Arena *arena) {
  for (Block *leader{arena->blocks}; leader;) {
    Block *next{leader->next};
    FreeGroup(arena, leader);
    leader = next;
  }
  for (Block *block{arena->teamBlocks}; block;) {
    Block *next{block->next};
    FreeGroup(arena, block);
    block = next;
  }
  arena->blocks = nullptr;
  arena->teamBlocks = nullptr;
  FreeSmallCache(arena);
}

// Whether what runs on the wave makes blocks rather than bumping cells: a
// GPU process, or a worker team of one.
bool MakesBlocks() {
  return merk_device_process_image &&
      placeArenas[__gpu_thread_id_x() / __gpu_num_lanes()];
}

} // namespace

namespace {

// The bytes of the team's local memory that its group-private arrays have
// left.
uint64_t GroupLeft() {
  uint64_t start{(groupUsed + 15) & ~uint64_t{15}};
  return start <= groupBytes ? groupBytes - start : 0;
}

// A group-private array's `bytes` (merk_device_group_next), for a worker
// team's first wave's first active lane: from the team's local memory, on
// 16 bytes, or, if they do not fit, under fallback(abort) null, and
// otherwise a block of the process's memory that the next iteration's start
// frees. An array's elements in local memory need no more alignment than
// that; a block of the fallback loses the 256 bytes of a large array's
// (merk_device_alloc_aligned).
void *GroupAllocate(uint64_t bytes) {
  uint32_t fallback{groupNext};
  groupNext = 0;
  uint64_t start{(groupUsed + 15) & ~uint64_t{15}};
  if (start <= groupBytes && bytes <= groupBytes - start) {
    groupUsed = start + bytes;
    return (void *)(reinterpret_cast<__gpu_local char *>(merk_group_memory) +
        start);
  }
  if (fallback == kGroupAbort) {
    return nullptr;
  }
  uint64_t given{0};
  auto *spill{static_cast<GroupSpill *>(
      RawAllocate(sizeof(GroupSpill) + bytes, given))};
  spill->next = groupSpills;
  spill->raw = spill;
  spill->bytes = given;
  groupSpills = spill;
  return spill + 1;
}

// The end of an iteration's group-private arrays, at the next one's start
// and after the loop, for the first active lane of the team's first wave.
void GroupRelease() {
  for (GroupSpill *spill{groupSpills}; spill;) {
    GroupSpill *next{spill->next};
    RawFree(spill->raw, spill->bytes);
    spill = next;
  }
  groupSpills = nullptr;
  groupUsed = 0;
  groupNext = 0;
}

} // namespace

// The next array that the wave makes is group private, with OpenMP's
// fallback `fallback` (kGroupDefaultMem or kGroupAbort): lowering calls it
// just before the runtime's merk_array_new (Lowering.cpp). Only a worker
// team's first wave, running a distribute loop's body, makes them.
extern "C" void merk_device_group_next(uint32_t fallback) {
  if (__gpu_is_first_in_lane(__gpu_lane_mask())) {
    groupNext = fallback;
  }
}

// The start of an iteration of a distribute loop whose body makes
// group-private arrays: the last iteration's go (GroupRelease).
extern "C" void merk_device_group_begin(void) {
  if (__gpu_is_first_in_lane(__gpu_lane_mask())) {
    GroupRelease();
  }
}

namespace {

// A cell or an array of `bytes`, its elements `before` bytes in, for the
// lanes of a team's first wave that run a distribute loop's body: its first
// active lane makes it, and the rest take its address. A group-private array
// that does not fit under fallback(abort) ends the program, which the whole
// wave asks for after the branch: a lane that failed within it would never
// rejoin the rest, so they could go on first and read another lane's null.
void *TeamMainAllocate(uint64_t bytes, uint64_t before) {
  uint64_t mask{__gpu_lane_mask()};
  uint64_t cell{0};
  uint32_t tooBig{0};
  if (__gpu_is_first_in_lane(mask)) {
    if (groupNext) {
      cell = reinterpret_cast<uint64_t>(GroupAllocate(bytes));
      tooBig = cell == 0;
    } else {
      cell = reinterpret_cast<uint64_t>(
          NewBlock(CurrentArena(), bytes, before, nullptr));
    }
  }
  if (__gpu_read_first_lane_u32(mask, tooBig)) {
    GroupTooBig(bytes, GroupLeft());
  }
  return reinterpret_cast<void *>(__gpu_read_first_lane_u64(mask, cell));
}

} // namespace

// A cell, or an array, on the device (docs/INPROGRESS.md, The device's side
// of the first slice, step 6): a block of a GPU process's (Block), or bumped
// from the chunks of the region that runs, with an atomic add. The lanes of
// a team's first wave that run a distribute loop's body all run the same
// code with the same values, so they make one cell between them, which their
// first active lane makes: each its own would leave the lanes' arrays apart,
// and a loop across the team's threads would update only one of them.
extern "C" void *merk_device_alloc(uint64_t bytes) {
  if (merk_device_process_image &&
      teamMains[__gpu_thread_id_x() / __gpu_num_lanes()]) {
    return TeamMainAllocate(bytes, 0);
  }
  if (MakesBlocks()) {
    return NewBlock(CurrentArena(), bytes, 0, nullptr);
  }
  return Allocate(CurrentBump(), bytes);
}

// The same for a large array, whose elements start `before` bytes into it,
// after its header words: they start on 256 bytes, which streaming loads and
// stores want (design document, Measurements, "Where an array's elements
// start"), at a cost of at most 248 bytes. A cell is 8-byte aligned, so it
// takes those more and starts where its elements will be aligned.
extern "C" void *merk_device_alloc_aligned(uint64_t bytes, uint64_t before) {
  constexpr uint64_t kAlign{256};
  if (merk_device_process_image &&
      teamMains[__gpu_thread_id_x() / __gpu_num_lanes()]) {
    return TeamMainAllocate(bytes, before);
  }
  if (MakesBlocks()) {
    return NewBlock(CurrentArena(), bytes, before, nullptr);
  }
  auto cell{reinterpret_cast<uint64_t>(
      Allocate(CurrentBump(), bytes + kAlign - sizeof(uint64_t)))};
  return reinterpret_cast<void *>(
      cell + ((kAlign - (cell + before) % kAlign) % kAlign));
}

// The section of static cells and strings that lowering makes on a device
// (Lowering.cpp, kStaticSection), by the symbols that the linker defines
// for it, or null if the image has none.
extern "C"
    [[gnu::weak, gnu::visibility("hidden")]] const char __start_merk_static[];
extern "C"
    [[gnu::weak, gnu::visibility("hidden")]] const char __stop_merk_static[];

// Frees a cell, an array or a string that a GPU process made or received,
// with the rest of its message if it is part of one (Block). A static cell
// or string, and in a region, and for a worker team's block, it leaves
// alone: their memory goes when the image, the region or the process does.
extern "C" void merk_device_free(void *bytes) {
  if (!bytes || !MakesBlocks() ||
      !processWaves[__gpu_thread_id_x() / __gpu_num_lanes()]) {
    return;
  }
  auto address{reinterpret_cast<uintptr_t>(bytes)};
  if (address >= reinterpret_cast<uintptr_t>(__start_merk_static) &&
      address < reinterpret_cast<uintptr_t>(__stop_merk_static)) {
    return;
  }
  // The block's words and the arena's go out together before any store, and
  // the cache's head after them, as NewOwnBlock loads them: most messages
  // are one block.
  Block *block{BlockOf(bytes)};
  Block *prev{block->prev};
  Block *next{block->next};
  Block *leader{block->leader};
  Block *member{block->member};
  void *raw{block->raw};
  uint64_t given{block->bytes};
  Arena *arena{CurrentArena()};
  uint64_t held{arena->held};
  uint64_t smallBytes{arena->smallBytes};
  if (prev == kTeamBlock) {
    return;
  }
  if (leader != block || member) {
    if (leader->prev) {
      leader->prev->next = leader->next;
    } else {
      arena->blocks = leader->next;
    }
    if (leader->next) {
      leader->next->prev = leader->prev;
    }
    FreeGroup(arena, leader);
    return;
  }
  if (prev) {
    prev->next = next;
  } else {
    arena->blocks = next;
  }
  if (next) {
    next->prev = prev;
  }
  arena->held = held - given;
  uint64_t index{SmallClass(given)};
  if (index < merkurius::runtime::kSmallClasses &&
      given == uint64_t{1} << (index + kSmallLeastOrder) &&
      smallBytes + given <= kSmallCacheBytes) {
    *static_cast<void **>(raw) = arena->small[index];
    arena->small[index] = raw;
    arena->smallBytes = smallBytes + given;
    return;
  }
  RawFree(raw, given);
}

namespace {

ProcessJump *ProcessJumpHere();
[[noreturn]] void JumpBack(ProcessJump *jump, uint32_t outcome);

// Reports an error, as the host reports the same: `kind` is 0 for an
// uncaught exception, 1 for a feature not yet implemented and 2 for a limit
// of the runtime (rpc-opcodes.h). With no `numbers`, the text is `format`
// followed by `detail`, which the host joins; with numbers, at most
// kFailNumbers, the host replaces each %d of `format` by the next of them
// and %s by `detail`. The host builds the text, so that no buffer on the
// stack of a GPU process holds it. An uncaught exception in a GPU process,
// where it may jump back (ProcessJumpHere), ends the process alone, as on
// the host (rpcProcessFailed); anything else ends the program. Either way
// this does not return. Cold and not inlined, so that the code that may
// fail keeps its registers for its own work.
template <typename... Numbers>
[[noreturn, gnu::noinline, gnu::cold]] void FailWith(
    uint64_t kind, const char *format, const char *detail, Numbers... numbers) {
  static_assert(sizeof...(Numbers) <= kFailNumbers,
      "the numbers fit in the words of an RPC buffer");
  ProcessJump *jump{kind == 0 ? ProcessJumpHere() : nullptr};
  uint64_t size{0};
  while (format[size]) {
    ++size;
  }
  uint64_t detailSize{0};
  while (detail[detailSize]) {
    ++detailSize;
  }
  {
    rpc::Client::Port port{jump ? __llvm_rpc_client.open<rpcProcessFailed>()
                                : __llvm_rpc_client.open<rpcFail>()};
    if (jump) {
      uint32_t inTeam{__gpu_thread_id_x() / __gpu_num_lanes()};
      port.send([&](rpc::Buffer *buffer, uint32_t) {
        buffer->data[0] = static_cast<uint64_t>(DeviceNumber());
        buffer->data[1] = reinterpret_cast<uint64_t>(placeTable);
        buffer->data[2] = placeWaves[inTeam];
      });
    }
    port.send([&](rpc::Buffer *buffer, uint32_t) {
      buffer->data[0] = kind;
      buffer->data[1] = sizeof...(Numbers);
      uint32_t next{2};
      ((buffer->data[next++] = static_cast<uint64_t>(numbers)), ...);
    });
    port.send_n(format, size + 1);
    port.send_n(detail, detailSize + 1);
    port.recv([](rpc::Buffer *, uint32_t) {});
  }
  // The port is closed, as the jump leaves no destructor to close it.
  if (jump) {
    JumpBack(jump, kProcessEndedFailed);
  }
  // The host ends the program rather than answer, so the wave never gets
  // here. It ends rather than trap: llvm.trap is not nocallback, so no
  // function that calls it is norecurse, and a kernel that calls one has
  // the plugin's dynamic stack, whose scratch can keep some of a GPU
  // process kernel's teams from ever starting.
  __builtin_amdgcn_endpgm();
}

// An error whose text is `text` followed by `detail`, as FailWith.
[[noreturn]] void Fail(
    uint64_t kind, const char *text, const char *detail = "") {
  FailWith(kind, text, detail);
}

// A group-private array of `bytes` under fallback(abort), where its team's
// local memory has `left`.
[[noreturn]] void GroupTooBig(uint64_t bytes, uint64_t left) {
  FailWith(2,
      "a group-private array of %d bytes does not fit in the %d bytes of "
      "local memory left to its team, and its fallback is abort",
      "", static_cast<int64_t>(bytes), static_cast<int64_t>(left));
}

// libc's allocator, or the host behind it, has no block of `bytes` for a
// GPU process.
[[noreturn]] void OutOfDeviceMemory(uint64_t bytes) {
  FailWith(2,
      "a GPU process could not allocate %d bytes of the device's memory", "",
      static_cast<int64_t>(bytes));
}

// Team mailboxes (docs/INPROGRESS.md, Processes as teams, step 2): in a
// target teams region, each team has a mailbox for each message type, made
// when first used, which any team of the region sends to and only its team
// receives from, with no call of the host. Each is a ring of slots in the
// arena, so it lasts as long as the region. A sender takes the next position
// with an atomic add; the slot's sequence says which position it holds, as
// in Vyukov's bounded queue: a slot of position p is free when its sequence
// is p, and holds the message when it is p + 1. The receiver takes the
// positions in order, and frees a slot by the position a lap on.
//
// A send does not wait, as a send on the host does not: a mailbox has no
// bound, so a team may send more to its own mailbox than the ring holds
// before it receives. A sender whose slot still holds the message of the lap
// before puts its message in the slot's list of spilled messages instead,
// with its position, where the receiver finds it when it reaches that
// position. Only spilled messages cost memory beyond the ring, until the
// region ends.
constexpr uint64_t kTeamRingSlots{256};

struct TeamSlot {
  uint64_t sequence;
  uint64_t message;
};

struct TeamSpill {
  uint64_t position;
  uint64_t message;
  TeamSpill *next;
};

// The positions that senders and the receiver move, in cache lines of their
// own, which the allocation aligns.
struct TeamRing {
  uint64_t key;
  TeamRing *next;
  uint64_t tail;
  uint64_t pad0[5];
  uint64_t head;
  uint64_t pad1[7];
  TeamSlot slots[kTeamRingSlots];
  // By slot: senders push onto a list, and only the receiver removes.
  TeamSpill *spills[kTeamRingSlots];
};

// A target teams region's table, which the first of its teams to start
// makes: by team, its rings.
struct TeamTable {
  uint64_t id;
  uint64_t nodeHigh, nodeLow;
  int64_t teams;
  TeamRing **rings;
  // The teams that have started (merk_device_teams_wait_all), and whether
  // one of them is reporting that the others did not.
  int64_t started;
  uint32_t reporting;
  // The barrier's (merk_device_team_barrier): the teams that have arrived
  // in this round, and the rounds that have ended.
  int64_t arrived;
  int64_t rounds;
};

// The table of the target teams region that this team runs, or none in any
// other region: in the team's local memory, so each team of each kernel has
// its own. A region's code sets it at its start (merk_device_teams_enter and
// merk_device_no_teams), since local memory starts undefined.
[[clang::loader_uninitialized]] Local<TeamTable *> currentTeams;

} // namespace

// An uncaught exception in device code, which code generation calls where
// the host's code calls merk_uncaught_exception (exception.cpp): the host
// prints it, as that does, and ends the program. Code
// generation calls these rather than trap, as FailWith ends rather than
// trap: a call of llvm.trap would make every function above it in the call
// graph, up to a GPU process kernel, not norecurse, and so give the kernel
// a dynamic stack.
extern "C" [[noreturn]] void merk_device_uncaught_exception(
    const char *exception) {
  Fail(0, exception);
}

// The library's index_out_of_bounds exception, as merk_index_out_of_bounds
// (array.cpp).
extern "C" [[noreturn]] void merk_device_index_out_of_bounds(
    const char *what, int64_t index, int64_t max) {
  FailWith(0, "index_out_of_bounds(\"%s: index %d not in range [0, %d]\")",
      what, index, max);
}

// At the start of each team of a target teams region, after
// merk_device_region_enter: finds the region's table in its slot, or makes
// it, and makes it the team's. Its id is the one the host chose, which its
// teams' mailboxes are named by.
extern "C" void merk_device_teams_enter(
    uint64_t id, uint64_t nodeHigh, uint64_t nodeLow, int32_t teams) {
  TeamTable **slot{&regionSlot->teams};
  if (TeamTable * table{__atomic_load_n(slot, __ATOMIC_ACQUIRE)}) {
    currentTeams = table;
    return;
  }
  // Another team may make one too, wasting this one if it is first.
  uint64_t count{static_cast<uint64_t>(teams)};
  auto *bytes{static_cast<char *>(
      merk_device_alloc(sizeof(TeamTable) + count * sizeof(TeamRing *)))};
  auto *made{reinterpret_cast<TeamTable *>(bytes)};
  made->id = id;
  made->nodeHigh = nodeHigh;
  made->nodeLow = nodeLow;
  made->teams = teams;
  made->started = 0;
  made->reporting = 0;
  made->arrived = 0;
  made->rounds = 0;
  made->rings = reinterpret_cast<TeamRing **>(bytes + sizeof(TeamTable));
  for (uint64_t i{0}; i < count; ++i) {
    made->rings[i] = nullptr;
  }
  TeamTable *none{nullptr};
  if (__atomic_compare_exchange_n(
          slot, &none, made, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
    currentTeams = made;
  } else {
    currentTeams = none;
  }
}

// How long, unless the host says otherwise (rpcTeamsStall), the teams of a
// region with team mailboxes wait for another of them to start. Teams that
// fit on an idle device start within microseconds, but on a device that
// other programs' kernels fill they start as those end: a region whose
// teams waited a second from their own start for all to start failed so
// under a full test run, beside a test whose teams filled the GPU.
constexpr int64_t kTeamsStallMilliseconds{10000};

// The host's answer for how long teams wait for another to start.
int64_t TeamsStallMilliseconds() {
  int64_t milliseconds{kTeamsStallMilliseconds};
  rpc::Client::Port port{__llvm_rpc_client.open<rpcTeamsStall>()};
  port.send([](rpc::Buffer *, uint32_t) {});
  port.recv([&](rpc::Buffer *buffer, uint32_t) {
    milliseconds = static_cast<int64_t>(buffer->data[0]);
  });
  return milliseconds;
}

// After merk_device_teams_enter, in each team of a target teams region whose
// code uses team mailboxes: waits until every team of the region has started
// (docs/INPROGRESS.md, Processes as teams, step 4). A team that is not
// running deadlocks the teams that wait for its messages, and a GPU runs no
// more teams at once than its compute units hold, which depends on the
// kernel's registers and on what else the GPU runs. So while teams still
// start the others wait, and when none has started for the stall time, one
// team reports how many have, and the program ends. A team asks the host
// for the stall time only once it has waited a millisecond, which teams
// that fit do not.
extern "C" void merk_device_teams_wait_all(void) {
  TeamTable *table{currentTeams};
  int64_t started{__atomic_add_fetch(&table->started, 1, __ATOMIC_ACQ_REL)};
  int64_t seen{started};
  int64_t stall{kTeamsStallMilliseconds};
  bool asked{false};
  int64_t asking{Deadline(1)};
  int64_t deadline{Deadline(stall)};
  while (started < table->teams) {
    if (!asked && Now() >= asking) {
      asked = true;
      stall = TeamsStallMilliseconds();
      deadline = Deadline(stall);
    }
    if (started != seen) {
      seen = started;
      deadline = Deadline(stall);
    }
    if (Now() >= deadline) {
      uint32_t none{0};
      if (__atomic_compare_exchange_n(&table->reporting, &none, 1, false,
              __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
        FailWith(2,
            "target teams: only %d of the %d teams ran at once on the device, "
            "and the teams of a region with team mailboxes must all run at "
            "once",
            "", static_cast<int64_t>(started),
            static_cast<int64_t>(table->teams));
      }
      // The host ends the program for the team that reports.
      for (;;) {
        __builtin_amdgcn_s_sleep(127);
      }
    }
    __builtin_amdgcn_s_sleep(127);
    started = __atomic_load_n(&table->started, __ATOMIC_ACQUIRE);
  }
}

namespace {

// One team's arrival at a barrier of `teams` teams, whose counts are
// `arrived` and `rounds`: the last team to arrive ends the round, and the
// others wait until it has, which costs about one atomic round trip a team.
// The teams are all on this GPU, so its atomics are at device scope: at
// system scope, as plain __atomic_* are, gfx90a writes back the whole L2 at
// each release and invalidates it at each acquire, every poll included,
// which made a barrier of a GPU process's hundreds of worker teams take
// hundreds of microseconds (benchmarks/team-barrier, "On gfx90a"). What the
// host is to see after it goes there by a release at system scope of its
// own, as a message's does.
void ArriveAndWait(int64_t *arrived, int64_t *rounds, int64_t teams) {
  // Read before arriving: the round cannot end before this team arrives.
  int64_t round{
      __scoped_atomic_load_n(rounds, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE)};
  if (__scoped_atomic_add_fetch(
          arrived, 1, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) == teams) {
    // No team arrives in the next round until it sees this one end.
    __scoped_atomic_store_n(
        arrived, 0, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    __scoped_atomic_add_fetch(
        rounds, 1, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    return;
  }
  while (__scoped_atomic_load_n(
             rounds, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) == round) {
    __builtin_amdgcn_s_sleep(1);
  }
}

} // namespace

// A barrier across the threads of the team, which the rounds of a loop that
// a GPU process runs across its teams end with (MLIRGenProcesses.cpp,
// GenerateProcessLoops).
extern "C" void merk_device_sync_threads(void) { __gpu_sync_threads(); }

// process.team_barrier on a device, which a team's initial thread calls. Only
// a region whose teams all run at once can wait like this, so one that calls
// it waits for its teams to start (merk_device_teams_wait_all,
// MarkRegionsForTeamMailboxes), and reports it if they do not. Outside a
// teams region there is one team.
extern "C" void merk_device_team_barrier(void) {
  TeamTable *table{currentTeams};
  if (!table || table->teams <= 1) {
    return;
  }
  ArriveAndWait(&table->arrived, &table->rounds, table->teams);
}

// At the end of each team of a target teams region: nothing to do on a
// device, whose next region sets the team's table again.
extern "C" void merk_device_teams_leave(void) {}

// A procedure of a GPU process that recurses other than by tail calls has
// found no room for its calls in merk_device_stack_bytes (Lowering.cpp,
// AddDeviceStackChecks): rather than overflow the stack that its kernel was
// launched with, the program ends, as on the host.
extern "C" [[noreturn]] void merk_device_stack_overflow(void) {
  Fail(2,
      "stack overflow in a GPU process: MERK_GPU_PROCESS_STACK_BYTES "
      "gives GPU processes more stack");
}

// The start of a process of the module by its kind's number, with the
// address of its argument words, which merkc makes in each image of GPU
// processes (MLIRGenProcesses.cpp).
extern "C" void merk_process_dispatch(uint64_t kind, uint64_t words);

// What the kernel's whole wave calls each process under, which merkc makes
// in each image of GPU processes (Lowering.cpp, AddProcessGuard): it keeps
// no register for its caller, and on lane 0, with a `jump`, saves where a
// jump comes back to there and calls merk_process_dispatch. Weak, as an
// image of target regions has no processes, and no merk_device_place, which
// calls it.
extern "C" [[gnu::weak]] void merk_place_guard(
    uint64_t kind, uint64_t words, ProcessJump *jump);

// A thread's share of the module's loop with the number, which runs across a
// GPU process's teams (MLIRGenProcesses.cpp, GenerateProcessLoops): `rounds`
// rounds, the iteration `start` in the first and `stride` further in each
// next, those below `count` with the counter `first` + iteration * `step`,
// and merk_device_sync_threads after each round, with the words its body
// takes at `values` and the thread's partial results of the loop's
// reductions at `partials`, which it updates. Every thread of a team goes
// round as often. A loop under schedule(dynamic) takes its iterations from
// the word after its words instead, with no barrier.
extern "C" void merk_process_loop(uint64_t loop, int64_t start, int64_t rounds,
    int64_t stride, int64_t count, int64_t first, int64_t step, uint64_t values,
    uint64_t partials);

// Sets the partial results at the address to the identities of the loop's
// reductions.
extern "C" void merk_process_loop_start(uint64_t loop, uint64_t *partials);

// Combines the partial results at `from` into those at `into`, each by its
// reduction's operator.
extern "C" void merk_process_loop_reduce(
    uint64_t loop, uint64_t *into, const uint64_t *from);

// A thread's share of a loop under parallel do in the body of a distribute
// loop, as merk_process_loop's of another, with the words its body takes in
// the team's local memory.
extern "C" void merk_team_loop(uint64_t loop, int64_t start, int64_t rounds,
    int64_t stride, int64_t count, int64_t first, int64_t step, uint64_t values,
    uint64_t partials);

namespace {

// The process's wave arrives at its control block's barrier and waits there
// for its worker teams: its writes before are seen by every worker thread
// after, and theirs by it. They are all on this GPU, so at device scope
// (ArriveAndWait).
void ProcessArrive(ProcessControl *control) {
  __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
  ArriveAndWait(&control->arrived, &control->rounds, control->crossing);
  __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}

// A worker team arrives at the barrier: every thread of the team calls it.
// Each thread's writes are made visible to the device before the team's
// barrier, so that thread 0's arrival publishes the team's, and each thread
// sees the others' writes after it.
void WorkerArrive(ProcessControl *control) {
  __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
  __gpu_sync_threads();
  if (__gpu_thread_id_x() == 0) {
    ArriveAndWait(&control->arrived, &control->rounds, control->crossing);
  }
  __gpu_sync_threads();
  __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}

// A word of the table, which is in host memory, read by the wave's first
// active lane alone, for the whole wave: a read by every lane of every wave
// of a kernel on all of a GPU's units, each polling, slowed a process ten
// times (docs/INPROGRESS.md, Open after (p1)).
// The same, relaxed: for a poll, which takes an acquire only once the word
// has changed. On gfx90a every acquire at system scope invalidates the
// whole of the GPU's L2 (buffer_invl2), and the idle waves of a kernel of a
// GPU's processes, 1248 on a gfx90a GCD, each polling two words with one,
// kept the L2 empty for the processes that ran: a send to the queue of a
// process of the kernel took 28 us, as each load of it went to memory, and
// 9 us with the poll relaxed (docs/INPROGRESS.md, Direct sends between the
// GPUs of a node, step 4). The table is in host memory, which a relaxed load
// at system scope reads fresh.
uint64_t PollSlotWord(uint64_t *word) {
  uint64_t mask{__gpu_lane_mask()};
  uint64_t value{0};
  if (__gpu_is_first_in_lane(mask)) {
    value =
        __scoped_atomic_load_n(word, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  }
  return __gpu_read_first_lane_u64(mask, value);
}

uint64_t LoadSlotWord(uint64_t *word) {
  uint64_t mask{__gpu_lane_mask()};
  uint64_t value{0};
  if (__gpu_is_first_in_lane(mask)) {
    value =
        __scoped_atomic_load_n(word, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
  }
  return __gpu_read_first_lane_u64(mask, value);
}

void EndProcess(PlaceTable *table, uint32_t inTeam, uint32_t outcome);

// Lane 0 of a wave whose slot the host has set running: the start of the
// process, which starts its worker teams first if it has any; its jump,
// under which the kernel calls merk_place_guard(kind, words, jump), which
// runs it; or null if the slot is not running. Only lane 0 runs a process's
// code, which merk_process_dispatch calls, so the compiler takes its values
// from the first active lane, which keeps them in scalar registers and makes
// its branches uniform (Lowering.cpp, MarkProcessCodeSingleLane): a process
// must never run on more than one lane of a wave.
[[gnu::noinline]] ProcessJump *StartProcess(PlaceTable *table, PlaceSlot *slot,
    uint64_t wave, uint32_t inTeam, uint64_t &kind, uint64_t &words) {
  if (__scoped_atomic_load_n(&slot->state, __ATOMIC_RELAXED,
          __MEMORY_SCOPE_SYSTEM) != kPlaceRunning) {
    return nullptr;
  }
  kind = __scoped_atomic_load_n(
      &slot->kind, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  words = __scoped_atomic_load_n(
      &slot->words, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  uint64_t workers{__scoped_atomic_load_n(
      &slot->workers, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM)};
  // The arena is in the device's memory, which only the device writes
  // while the kernel runs, so the wave clears it rather than the host.
  auto *arena{reinterpret_cast<Arena *>(__scoped_atomic_load_n(
      &slot->arena, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM))};
  auto *clear{reinterpret_cast<uint64_t *>(arena)};
  for (uint64_t i{0}; i < kArenaClearWords; ++i) {
    clear[i] = 0;
  }
  placeArenas[inTeam] = arena;
  teamMains[inTeam] = 0;
  processWaves[inTeam] = 1;
  lastRoutes[kRouteToReceive][inTeam] = nullptr;
  lastRoutes[kRouteToSend][inTeam] = nullptr;
  holdsReturns[inTeam] = 0;
  ProcessQueue *queue{OpenQueue(table, slot, wave)};
  placeQueues[inTeam] = queue;
  PeerQueue *peerQueue{OpenPeerQueue(table, slot, wave)};
  placePeerQueues[inTeam] = peerQueue;
  ProcessControl *control{nullptr};
  if (workers > 0) {
    control = static_cast<ProcessControl *>(Allocate(&arena->bump,
        sizeof(ProcessControl) +
            workers * kProcessLoopReductions * sizeof(uint64_t)));
    control->arrived = 0;
    control->rounds = 0;
    control->crossing = static_cast<int64_t>(workers) + 1;
    control->end = 0;
    control->arena = arena;
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    uint64_t slots{__scoped_atomic_load_n(
        &table->slots, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM)};
    for (uint64_t i{0}; i < slots; ++i) {
      PlaceSlot *other{PlaceSlots(table) + i};
      if (__scoped_atomic_load_n(&other->state, __ATOMIC_ACQUIRE,
              __MEMORY_SCOPE_SYSTEM) == kPlaceReserved &&
          __scoped_atomic_load_n(
              &other->owner, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) == wave) {
        __scoped_atomic_store_n(&other->control,
            reinterpret_cast<uint64_t>(control), __ATOMIC_RELAXED,
            __MEMORY_SCOPE_SYSTEM);
        __scoped_atomic_store_n(&other->state, kPlaceWorking, __ATOMIC_RELEASE,
            __MEMORY_SCOPE_SYSTEM);
      }
    }
  }
  placeControls[inTeam] = control;
  placeSlots[inTeam] = slot;
  placeWaves[inTeam] = wave;
  placeIncarnations[inTeam] = __scoped_atomic_load_n(
      &slot->incarnation, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  stopReceives[inTeam] = 0;
  return &arena->jump;
}

// The end of the process of the wave at `inTeam` in its team, after its body
// returned, or it jumped back from the middle of it as it was stopped or
// failed (ProcessJump): its worker teams stop, what it holds goes, the slot
// is idle for another, and the host is told. Not inlined into the kernel,
// where what it needs would live across the guard's call, which keeps no
// register, and its RPC loops would reload it at every turn.
[[gnu::noinline]] void EndProcess(
    PlaceTable *table, uint32_t inTeam, uint32_t outcome) {
  ProcessControl *control{placeControls[inTeam]};
  ProcessQueue *queue{placeQueues[inTeam]};
  PeerQueue *peerQueue{placePeerQueues[inTeam]};
  Arena *arena{placeArenas[inTeam]};
  PlaceSlot *slot{placeSlots[inTeam]};
  uint64_t wave{placeWaves[inTeam]};
  placeSlots[inTeam] = nullptr;
  if (control) {
    // The workers see the end, set their slots reserved again, and cross
    // once more, after which none reads the control block, which goes with
    // the arena.
    __scoped_atomic_store_n(
        &control->end, 1, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    ProcessArrive(control);
    ProcessArrive(control);
    placeControls[inTeam] = nullptr;
  }
  // Messages sent to it that it did not take go, before what it holds,
  // once no sender is in flight; those from other GPUs go back to their
  // senders' pools.
  FlushReturns();
  if (peerQueue) {
    ClosePeerQueue(peerQueue);
    placePeerQueues[inTeam] = nullptr;
  }
  CloseQueue(queue);
  placeQueues[inTeam] = nullptr;
  // What the process holds goes, as its arena does, once its workers have
  // stopped making blocks.
  uint64_t peak{arena->peak +
      __scoped_atomic_load_n(
          &arena->teamHeld, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE)};
  FreeProcessBlocks(arena);
  processWaves[inTeam] = 0;
  __scoped_atomic_store_n(
      &slot->state, kPlaceIdle, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
  ProcessEnded(table, wave, peak, outcome);
}

// Ends the process of the jump with the outcome (place.h), back where its
// wave called it (merk_device_jump_back).
[[noreturn]] void JumpBack(ProcessJump *jump, uint32_t outcome) {
  jump->outcome = outcome;
  merk_device_jump_back(
      jump->pc, jump->exec, jump->stack, jump->frame, jump->base);
}

// The jump of the process of the calling wave, if it may jump back now: a
// process runs on the wave, and only its lane 0 is active, as where the
// guard called it, so not in a loop's body. Else null.
ProcessJump *ProcessJumpHere() {
  if (!merk_device_process_image) {
    return nullptr;
  }
  uint32_t inTeam{__gpu_thread_id_x() / __gpu_num_lanes()};
  if (inTeam >= kMostPlaceWaves || !processWaves[inTeam] ||
      !placeSlots[inTeam]) {
    return nullptr;
  }
  ProcessJump *jump{&placeArenas[inTeam]->jump};
  return __builtin_amdgcn_read_exec() == jump->exec ? jump : nullptr;
}

// How many receives a process makes between reads of its slot's `stop`,
// other than those that find no message, which each read it: the slot is in
// host memory, a read of a few microseconds, which a receive that finds its
// message at once in the process's queue should not pay each time.
constexpr uint32_t kStopReceives{64};

// In a GPU process's receive: if a stop has asked it to end, it jumps back
// to where the kernel called it, which ends it as at the end of its body,
// if it may jump from here (ProcessJumpHere); else a later receive does.
// `waiting` for a receive that has found no message.
void StopIfAsked(bool waiting) {
  uint32_t inTeam{__gpu_thread_id_x() / __gpu_num_lanes()};
  if (!merk_device_process_image || !processWaves[inTeam]) {
    return;
  }
  PlaceSlot *slot{placeSlots[inTeam]};
  if (!slot || (!waiting && ++stopReceives[inTeam] < kStopReceives)) {
    return;
  }
  stopReceives[inTeam] = 0;
  if (__scoped_atomic_load_n(&slot->stop, __ATOMIC_RELAXED,
          __MEMORY_SCOPE_SYSTEM) != placeIncarnations[inTeam]) {
    return;
  }
  if (ProcessJump *jump{ProcessJumpHere()}) {
    JumpBack(jump, kProcessEndedStopped);
  }
}

// The partial results of a loop's reductions of the wave's lanes, at
// `partials`, combined into those of every lane, by exchanging them across
// halves of the wave.
void ReduceAcrossWave(uint64_t loop, uint64_t *partials) {
  uint64_t mask{__gpu_lane_mask()};
  uint32_t lanes{__gpu_num_lanes()};
  uint32_t lane{__gpu_lane_id()};
  uint64_t other[kProcessLoopReductions];
  for (uint32_t offset{lanes / 2}; offset > 0; offset /= 2) {
    for (uint32_t r{0}; r < kProcessLoopReductions; ++r) {
      other[r] = __gpu_shuffle_idx_u64(mask, lane ^ offset, partials[r], lanes);
    }
    merk_process_loop_reduce(loop, partials, other);
  }
}

static_assert(kMostPlaceWaves <= 32, "a team's waves fit in a wave's lanes");

// The partial results of a loop's reductions of the team's threads, at
// `partials`, combined into those of its first thread: in each wave, then
// the waves', which the first wave's lanes load from the team's local memory,
// one wave's a lane, the rest of its lanes the reductions' identities, and
// combine in the same way. The first thread combining them one after another
// took 5 µs a loop of 160 teams (design document, Measurements, Memory
// bandwidth).
void ReduceAcrossTeam(uint64_t loop, uint64_t *partials, uint32_t inTeam) {
  ReduceAcrossWave(loop, partials);
  uint32_t lanes{__gpu_num_lanes()};
  uint32_t lane{__gpu_lane_id()};
  if (lane == 0) {
    for (uint32_t r{0}; r < kProcessLoopReductions; ++r) {
      wavePartials[inTeam][r] = partials[r];
    }
  }
  __gpu_sync_threads();
  if (__gpu_thread_id_x() < lanes) {
    if (lane < kTeamThreads / lanes) {
      for (uint32_t r{0}; r < kProcessLoopReductions; ++r) {
        partials[r] = wavePartials[lane][r];
      }
    } else {
      merk_process_loop_start(loop, partials);
    }
    ReduceAcrossWave(loop, partials);
  }
}

// The partial results of a loop's reductions of a worker team's threads,
// combined across the team and stored in the team's words of the control
// block. The last team to store them then combines every team's, each of
// its threads loading those of other teams, so that the loads overlap, into
// the values before the loop: one after another on the process's lane, a
// GPU of 160 teams took 26 µs a loop (design document, Measurements, Memory
// bandwidth). The process reads them after the barrier that ends the loop.
[[gnu::noinline]] void CombineTeamPartials(ProcessControl *control,
    uint64_t loop, const uint64_t *threadPartials, uint64_t worker,
    uint64_t workers, uint32_t inTeam) {
  // A copy of all kProcessLoopReductions words, so that the indices are
  // constants and the copy stays in registers.
  uint64_t partials[kProcessLoopReductions];
  for (uint32_t r{0}; r < kProcessLoopReductions; ++r) {
    partials[r] = threadPartials[r];
  }
  ReduceAcrossTeam(loop, partials, inTeam);
  if (__gpu_thread_id_x() == 0) {
    for (uint32_t r{0}; r < kProcessLoopReductions; ++r) {
      control->partials[worker * kProcessLoopReductions + r] = partials[r];
    }
    lastToStore = __scoped_atomic_fetch_add(&control->stored, 1,
                      __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) == workers - 1;
  }
  __gpu_sync_threads();
  if (!lastToStore) {
    return;
  }
  __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
  merk_process_loop_start(loop, partials);
  uint64_t threads{kTeamThreads};
  for (uint64_t team{__gpu_thread_id_x()}; team < workers; team += threads) {
    merk_process_loop_reduce(
        loop, partials, control->partials + team * kProcessLoopReductions);
  }
  ReduceAcrossTeam(loop, partials, inTeam);
  if (__gpu_thread_id_x() == 0) {
    merk_process_loop_reduce(loop, control->results, partials);
  }
}

// The team's local memory as the generic address that generated code takes.
uint64_t *TeamWords(Local<uint64_t> *words) { return (uint64_t *)words; }

// Every thread of a worker team: its share of the loop under parallel do
// that the team's first wave, running a distribute loop's body, set in
// teamLoop, in rounds of the team's threads' consecutive iterations, with a
// barrier across the team after each, as a loop across the process's teams
// has (Work); its reductions combined across the team into teamResults; and
// a barrier, after which the first wave reads them, and may set the next.
[[gnu::noinline]] void TeamShare(uint32_t inTeam) {
  uint64_t loop{teamLoop.loop};
  int64_t first{teamLoop.first};
  int64_t step{teamLoop.step};
  int64_t count{teamLoop.count};
  // The runtime's own loop, a fill (TeamMainFill): `count` words from
  // `first` on, each `step`.
  if (loop == kTeamFillLoop) {
    auto *to{reinterpret_cast<uint64_t *>(first)};
    for (int64_t i = __gpu_thread_id_x(); i < count; i += kTeamThreads) {
      to[i] = static_cast<uint64_t>(step);
    }
    __gpu_sync_threads();
    return;
  }
  uint64_t reductions{teamLoop.reductions};
  uint64_t partials[kProcessLoopReductions];
  if (reductions) {
    merk_process_loop_start(loop, partials);
  }
  int64_t threads{kTeamThreads};
  int64_t rounds{count > 0 ? (count + threads - 1) / threads : 0};
  merk_team_loop(loop, static_cast<int64_t>(__gpu_thread_id_x()), rounds,
      threads, count, first, step,
      reinterpret_cast<uint64_t>(TeamWords(teamValues)),
      reinterpret_cast<uint64_t>(partials));
  if (reductions) {
    ReduceAcrossTeam(loop, partials, inTeam);
    if (__gpu_thread_id_x() == 0) {
      merk_process_loop_reduce(loop, TeamWords(teamResults), partials);
    }
  }
  __gpu_sync_threads();
}

// Every thread of a worker team, for a distribute loop: the team's first
// wave runs the bodies of the iterations that it takes, one at a time, the
// next not yet taken by any team, all its lanes the same, and its other
// waves wait for the loops
// that the bodies run across the team's threads, until the first wave says
// that its iterations have ended. The first wave is told by a value that the
// compiler knows is the same in all its lanes, so that whole waves take each
// branch, and none crosses the other's barriers.
//
// Taken rather than dealt `workers` apart, as iterations' times differ, and
// teams' counts too where the count is not a multiple of theirs: 472 tiles
// of swe-sparse.m's step_faces, 13 for some of 39 teams and 12 for the rest,
// took 438 us a step dealt, 23 us more than taken in a HIP copy of it
// (design document, Measurements, "Shallow water on sparse tiles"). OpenMP
// leaves the schedule to the implementation without dist_schedule, and a
// distribute loop here has no reductions, whose order could differ.
void Distribute(ProcessControl *control, uint64_t loop, int64_t first,
    int64_t step, int64_t count, uint64_t values, uint32_t inTeam) {
  uint32_t wave{__gpu_read_first_lane_u32(__gpu_lane_mask(), inTeam)};
  if (wave == 0) {
    teamMains[0] = 1;
    uint64_t mask{__gpu_lane_mask()};
    for (;;) {
      int64_t taken{0};
      if (__gpu_is_first_in_lane(mask)) {
        taken = __scoped_atomic_fetch_add(
            &control->taken, 1, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
      }
      taken = static_cast<int64_t>(
          __gpu_read_first_lane_u64(mask, static_cast<uint64_t>(taken)));
      if (taken >= count) {
        break;
      }
      merk_process_loop(loop, taken, 1, 1, count, first, step, values, 0);
    }
    teamMains[0] = 0;
    if (__gpu_is_first_in_lane(__gpu_lane_mask())) {
      GroupRelease();
    }
    if (__gpu_lane_id() == 0) {
      teamLoop.end = 1;
    }
    __gpu_sync_threads();
    return;
  }
  for (;;) {
    __gpu_sync_threads();
    if (teamLoop.end) {
      return;
    }
    TeamShare(wave);
  }
}

// Large fills and copies of a GPU process's memory (docs/INPROGRESS.md,
// Messages between GPU processes on one GPU, step 3), which its one lane
// did at about 3 GB/s: array.init of a frame of 8 MiB took 2.9 ms (design
// document, Measurements, A pipeline of GPU processes). A process with
// worker teams has them do it, as a loop of the runtime's own across them,
// from bulkBytes up, where crossing their barrier twice costs less than
// the lane's loop, which the host chooses for the GPU (PlaceTable). The
// process lane's words are in the control block: what to do, where to, from
// where or the word to fill with, and how many words.
constexpr uint64_t kBulkLoop{~uint64_t{0}};
constexpr uint64_t kBulkFill{0};
constexpr uint64_t kBulkCopy{1};
// A fill with a record of whole words, values[3] of them at values[2]: an
// array of records' init or resize (array.cpp, FillBytes), which the lane
// did record by record, at some tens of MB/s: array.init of 163,840
// particles of 15 words took 94% of a Monte Carlo transport pass's time.
constexpr uint64_t kBulkFillRecord{2};

// A worker thread's share of the process's fill or copy: words `stride`
// apart from `start`, in rounds of the team's threads' consecutive words,
// as a loop's iterations are (Work).
void BulkShare(
    const uint64_t *values, int64_t count, int64_t start, int64_t stride) {
  auto *to{reinterpret_cast<uint64_t *>(values[1])};
  if (values[0] == kBulkFill) {
    uint64_t word{values[2]};
    for (int64_t i{start}; i < count; i += stride) {
      to[i] = word;
    }
    return;
  }
  const auto *from{reinterpret_cast<const uint64_t *>(values[2])};
  if (values[0] == kBulkFillRecord) {
    // Word i is the record's word i % words, kept as a remainder that
    // each step advances, rather than divided for each word.
    auto words{static_cast<int64_t>(values[3])};
    int64_t at{start % words};
    int64_t step{stride % words};
    for (int64_t i{start}; i < count; i += stride) {
      to[i] = from[at];
      at += step;
      at -= at >= words ? words : 0;
    }
    return;
  }
  for (int64_t i{start}; i < count; i += stride) {
    to[i] = from[i];
  }
}

// The process's worker teams fill or copy `words` words: true, or false if
// the wave runs no process, the process has no worker teams, or there are
// too few words, for the caller's own loop.
// The control block of the process of this wave, which has worker teams to
// fill or copy `words` words for it (Bulk); or null.
ProcessControl *BulkControl(uint64_t words) {
  if (!merk_device_process_image || words * sizeof(uint64_t) <
          __atomic_load_n(&bulkBytes, __ATOMIC_RELAXED)) {
    return nullptr;
  }
  uint32_t inTeam{__gpu_thread_id_x() / __gpu_num_lanes()};
  return processWaves[inTeam] ? placeControls[inTeam] : nullptr;
}

bool Bulk(uint64_t what, uint64_t *to, uint64_t fromOrWord, uint64_t words,
    uint64_t recordWords = 0) {
  ProcessControl *control{BulkControl(words)};
  if (!control) {
    return false;
  }
  control->loop = kBulkLoop;
  control->count = static_cast<int64_t>(words);
  control->distribute = 0;
  control->reductions = 0;
  control->values[0] = what;
  control->values[1] = reinterpret_cast<uint64_t>(to);
  control->values[2] = fromOrWord;
  control->values[3] = recordWords;
  ProcessArrive(control);
  ProcessArrive(control);
  // A copy may be into host memory, a message's for the host: the workers'
  // words are the process's to publish, at system scope, as its own are.
  if (what == kBulkCopy) {
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
  }
  return true;
}

// Every thread of a wave whose slot its process has set working: the team
// runs the process's loops with its other worker teams, each thread taking
// iterations a team's threads apart, from its own in its team's block, until
// the process ends.
[[gnu::noinline]] void Work(PlaceSlot *slot, uint32_t inTeam) {
  auto *control{
      reinterpret_cast<ProcessControl *>(LoadSlotWord(&slot->control))};
  uint64_t worker{LoadSlotWord(&slot->worker)};
  uint64_t workers{LoadSlotWord(&slot->workers)};
  placeArenas[inTeam] = control->arena;
  placeControls[inTeam] = nullptr;
  teamMains[inTeam] = 0;
  processWaves[inTeam] = 0;
  int64_t threads{kTeamThreads};
  int64_t stride{static_cast<int64_t>(workers) * threads};
  int64_t base{static_cast<int64_t>(worker) * threads};
  int64_t thread{static_cast<int64_t>(__gpu_thread_id_x())};
  for (;;) {
    WorkerArrive(control);
    if (__scoped_atomic_load_n(
            &control->end, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM)) {
      break;
    }
    uint64_t loop{control->loop};
    int64_t first{control->first};
    int64_t step{control->step};
    int64_t count{control->count};
    uint64_t reductions{control->reductions};
    auto values{reinterpret_cast<uint64_t>(control->values)};
    if (loop == kBulkLoop) {
      BulkShare(control->values, count, base + thread, stride);
      WorkerArrive(control);
      continue;
    }
    if (control->distribute) {
      Distribute(control, loop, first, step, count, values, inTeam);
      WorkerArrive(control);
      continue;
    }
    uint64_t partials[kProcessLoopReductions];
    auto partialsAt{reinterpret_cast<uint64_t>(partials)};
    if (reductions) {
      merk_process_loop_start(loop, partials);
    }
    // In rounds, the team's threads `threads` consecutive iterations, the
    // teams `stride` apart, with a barrier across the team after each round,
    // so that its waves stay together, as the device runtime's loops do for
    // stencils, whose waves read the same rows (design document, A barrier
    // after each round). Every thread goes round as often as the team. The
    // loop's procedure runs the rounds, with its body inlined, so that only
    // the loops' registers count in it (design document, Measurements,
    // Memory bandwidth). A loop under schedule(dynamic) ignores the rounds:
    // its threads claim their iterations from a word after its words, with
    // no barrier (MLIRGenProcesses.cpp, ProcessLoopClaims).
    int64_t rounds{count > base ? (count - base + stride - 1) / stride : 0};
    merk_process_loop(loop, base + thread, rounds, stride, count, first, step,
        values, partialsAt);
    if (reductions) {
      CombineTeamPartials(control, loop, partials, worker, workers, inTeam);
    }
    WorkerArrive(control);
  }
  if (__gpu_lane_id() == 0) {
    __scoped_atomic_store_n(
        &slot->state, kPlaceReserved, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
  }
  WorkerArrive(control);
}

} // namespace

// A GPU process's fill of `words` words with `word`, or copy of `words`
// words, which its worker teams do if it has them and there are enough
// (Bulk): true, or false for the caller's own loop. The arrays (array.cpp)
// and the copies of messages (copy.h, CopyWords) call them.
// By every lane of the wave (device/wave.ll): the caller must be the wave's
// only active lane.
extern "C" void merk_device_wave_copy(
    uint64_t *to, const uint64_t *from, uint64_t words);
extern "C" void merk_device_wave_fill(
    uint64_t *to, uint64_t word, uint64_t words);

// The fewest words that the wave's lanes copy or fill for a lane that runs
// alone, as a GPU process's does: below, the lane's own loop, which needs no
// registers kept on the stack. A copy by the lane alone moved 30 to 40 MB/s
// on gfx90a, by the wave 1.6 to 2.3 GB/s (docs/INPROGRESS.md, Direct sends
// between the GPUs of a node, Results of the experiments). 16, two of the
// lane's batches of 8 (CopyWords), which are kept small for the registers.
constexpr uint64_t kWaveWords{16};

// Whether the calling lane is its wave's only active one, so that the
// wave's other lanes can work for it, whatever the code it runs.
bool AloneInWave() {
  return __builtin_popcountll(__builtin_amdgcn_read_exec()) == 1;
}

// Fills or copies by the process's worker teams if it has them and the words
// are many (Bulk), or else by every lane of the caller's wave if the caller
// runs alone in it: true, or false for the caller's own loop.
// Fills `words` words for a worker team's first wave, in a distribute
// loop's body, whose lanes all run the same code, as an array.init of a
// group-private array does (docs/INPROGRESS.md, GPU processes that run
// loops, (s5)): by every thread of the team, as a loop across them, from
// a team's threads' worth of words, else by the wave's lanes; rather than
// every lane all of them. A group-private array of Faces and Diffs in
// swe-sparse.m, 7296 words, cost 4 us a tile filled by the wave alone, a
// tenth of the step (design document, Measurements, "Shallow water on
// sparse tiles"). Only with all the wave's lanes active; true if it filled.
bool TeamMainFill(uint64_t *to, uint64_t word, uint64_t words) {
  uint32_t inTeam{__gpu_thread_id_x() / __gpu_num_lanes()};
  if (!merk_device_process_image || !teamMains[inTeam]) {
    return false;
  }
  uint64_t mask{__gpu_lane_mask()};
  uint32_t lanes{__gpu_num_lanes()};
  if (mask != (lanes == 64 ? ~uint64_t{0} : (uint64_t{1} << lanes) - 1)) {
    return false;
  }
  if (words >= kTeamThreads) {
    if (__gpu_is_first_in_lane(mask)) {
      teamLoop.loop = kTeamFillLoop;
      teamLoop.first = static_cast<int64_t>(reinterpret_cast<uintptr_t>(to));
      teamLoop.step = static_cast<int64_t>(word);
      teamLoop.count = static_cast<int64_t>(words);
      teamLoop.reductions = 0;
      teamLoop.end = 0;
    }
    teamMains[inTeam] = 0;
    __gpu_sync_threads();
    TeamShare(inTeam);
    teamMains[inTeam] = 1;
    return true;
  }
  for (uint64_t i{__gpu_lane_id()}; i < words; i += lanes) {
    to[i] = word;
  }
  __scoped_atomic_thread_fence(__ATOMIC_ACQ_REL, __MEMORY_SCOPE_WVFRNT);
  __gpu_sync_lane(mask);
  return true;
}

extern "C" bool merk_device_bulk_fill(
    uint64_t *to, uint64_t word, uint64_t words) {
  if (Bulk(kBulkFill, to, word, words) || TeamMainFill(to, word, words)) {
    return true;
  }
  if (words < kWaveWords || !AloneInWave()) {
    return false;
  }
  merk_device_wave_fill(to, word, words);
  return true;
}

// Fills `words` words with copies of a record of `recordWords` words, by
// the process's worker teams if it has them and the words are many (Bulk):
// true, or false for the caller's own loop.
extern "C" bool merk_device_bulk_fill_record(uint64_t *to,
    const uint64_t *record, uint64_t recordWords, uint64_t words) {
  return recordWords != 0 &&
      Bulk(kBulkFillRecord, to, reinterpret_cast<uint64_t>(record), words,
          recordWords);
}

extern "C" bool merk_device_bulk_copy(
    uint64_t *to, const uint64_t *from, uint64_t words) {
  if (Bulk(kBulkCopy, to, reinterpret_cast<uint64_t>(from), words)) {
    return true;
  }
  if (words < kWaveWords || !AloneInWave()) {
    return false;
  }
  merk_device_wave_copy(to, from, words);
  return true;
}

// Each wave of the kernel of a GPU's processes, merk_place (place.h): lane 0
// polls the wave's slot of the table, sleeping, and runs each process that
// the host starts there, while the wave's other lanes wait for it; the whole
// wave works when its team is a process's worker team; and it returns once
// the table's end is set while the slot is idle. The table is in host memory,
// which the host writes while the kernel runs, so it is read at system scope.
// Each team first counts itself started, which the host waits for.
extern "C" [[gnu::always_inline]] void merk_device_place(PlaceTable *table) {
  uint32_t inTeam{__gpu_thread_id_x() / __gpu_num_lanes()};
  uint64_t wave{static_cast<uint64_t>(__gpu_block_id_x()) *
          (kTeamThreads / __gpu_num_lanes()) +
      inTeam};
  bool hasSlot{inTeam < kMostPlaceWaves && wave < LoadSlotWord(&table->slots)};
  if (hasSlot && __gpu_lane_id() == 0) {
    __atomic_store_n(&placeTable, table, __ATOMIC_RELAXED);
    __atomic_store_n(&countBlocks,
        static_cast<uint32_t>(__scoped_atomic_load_n(
            &table->check, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM)),
        __ATOMIC_RELAXED);
    __atomic_store_n(&bulkBytes,
        __scoped_atomic_load_n(
            &table->bulkBytes, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM),
        __ATOMIC_RELAXED);
    __atomic_store_n(&groupBytes,
        __scoped_atomic_load_n(
            &table->groupBytes, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM),
        __ATOMIC_RELAXED);
    if (inTeam == 0) {
      groupUsed = 0;
      groupSpills = nullptr;
      groupNext = 0;
    }
    __atomic_store_n(&sendPool,
        reinterpret_cast<SendPool *>(__scoped_atomic_load_n(
            &table->sendPool, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM)),
        __ATOMIC_RELAXED);
    __atomic_store_n(&sendPoolBytes,
        __scoped_atomic_load_n(
            &table->sendPoolBytes, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM),
        __ATOMIC_RELAXED);
    __atomic_store_n(&returnRing,
        reinterpret_cast<ReturnRing *>(__scoped_atomic_load_n(
            &table->returns, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM)),
        __ATOMIC_RELAXED);
    __atomic_store_n(&hopTable,
        reinterpret_cast<HopTable *>(__scoped_atomic_load_n(
            &table->hops, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM)),
        __ATOMIC_RELAXED);
    placeQueues[inTeam] = nullptr;
    placePeerQueues[inTeam] = nullptr;
    MakeQueue(table, wave);
  }
  __gpu_sync_threads();
  if (__gpu_thread_id_x() == 0) {
    __scoped_atomic_fetch_add(
        &table->started, 1, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
  }
  if (!hasSlot) {
    return;
  }
  PlaceSlot *slot{PlaceSlots(table) + wave};
  // A wave whose slot stays as it is sleeps twice as long before each look,
  // up to kMostPlaceSleeps sleeps of about 3.5 us: every wave of a kernel on
  // all of a GPU's units looking at the table in host memory every sleep
  // slowed a process ten times (docs/INPROGRESS.md, Open after (p1)).
  uint64_t seen{kPlaceIdle};
  uint32_t sleeps{1};
  for (;;) {
    uint64_t state{PollSlotWord(&slot->state)};
    if (state != seen) {
      seen = state;
      sleeps = 1;
    }
    // What the host wrote before it set the slot running or working.
    if (state != kPlaceIdle) {
      __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    }
    if (state == kPlaceRunning) {
      uint64_t kind{0}, words{0};
      ProcessJump *jump{nullptr};
      if (__gpu_lane_id() == 0) {
        jump = StartProcess(table, slot, wave, inTeam, kind, words);
      }
      // The whole wave calls the guard, which runs the process on lane 0: a
      // jump back skips the restores of the inactive lanes of the registers
      // that the process's functions wrote with the whole wave, so the
      // other lanes keep nothing in registers across the call, which they
      // would if lane 0 called it alone.
      merk_place_guard(kind, words, jump);
      if (__gpu_lane_id() == 0 && jump) {
        EndProcess(table, inTeam, jump->outcome);
      }
      continue;
    }
    if (state == kPlaceWorking) {
      Work(slot, inTeam);
      continue;
    }
    if (state == kPlaceIdle && PollSlotWord(&table->end)) {
      __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
      return;
    }
    for (uint32_t i{0}; i < sleeps; ++i) {
      __builtin_amdgcn_s_sleep(127);
    }
    if (sleeps < kMostPlaceSleeps) {
      sleeps *= 2;
    }
  }
}

// The words of the loop that the process is about to run across its worker
// teams (MLIRGenProcesses.cpp, ProcessLoop), in its control block.
extern "C" uint64_t *merk_device_loop_values(void) {
  ProcessControl *control{
      placeControls[__gpu_thread_id_x() / __gpu_num_lanes()]};
  if (!control) {
    Fail(1,
        "a loop under teams distribute parallel do or teams distribute in the "
        "body of another loop, or in a GPU process without worker teams");
  }
  return control->values;
}

// The words of the values of the loop's reductions before it, which the
// process sets, and which are their results after it.
extern "C" uint64_t *merk_device_loop_results(void) {
  ProcessControl *control{
      placeControls[__gpu_thread_id_x() / __gpu_num_lanes()]};
  if (!control) {
    Fail(1,
        "a loop under teams distribute parallel do or teams distribute in the "
        "body of another loop, or in a GPU process without worker teams");
  }
  return control->results;
}

// How many worker teams the calling process has, 0 for none: for a program
// to report what its share of the GPU came to.
extern "C" int64_t merk_device_worker_teams(void) {
  ProcessControl *control{
      placeControls[__gpu_thread_id_x() / __gpu_num_lanes()]};
  return control ? control->crossing - 1 : 0;
}

// Runs the loop with the number across the process's worker teams, from the
// first counter by the step, `count` times, with the words that
// merk_device_loop_values gave, and `reductions` reductions: the workers
// start when the process's wave arrives at the barrier, and it returns when
// they arrive again, done, the last of them having combined their teams'
// partial results into those of merk_device_loop_results
// (CombineTeamPartials).
extern "C" void merk_device_process_loop(uint64_t loop, int64_t first,
    int64_t step, int64_t count, uint64_t reductions) {
  ProcessControl *control{
      placeControls[__gpu_thread_id_x() / __gpu_num_lanes()]};
  if (!control) {
    Fail(1,
        "a loop under teams distribute parallel do or teams distribute in the "
        "body of another loop, or in a GPU process without worker teams");
  }
  control->loop = loop;
  control->first = first;
  control->step = step;
  control->count = count;
  control->distribute = 0;
  control->reductions = reductions;
  control->stored = 0;
  ProcessArrive(control);
  ProcessArrive(control);
}

// Runs the distribute loop with the number across the process's worker
// teams, each team's first wave running the bodies of its iterations, from
// the first counter by the step, `count` times, with the words that
// merk_device_loop_values gave (Distribute).
extern "C" void merk_device_process_distribute(
    uint64_t loop, int64_t first, int64_t step, int64_t count) {
  ProcessControl *control{
      placeControls[__gpu_thread_id_x() / __gpu_num_lanes()]};
  if (!control) {
    Fail(1,
        "a loop under teams distribute parallel do or teams distribute in the "
        "body of another loop, or in a GPU process without worker teams");
  }
  control->loop = loop;
  control->first = first;
  control->step = step;
  control->count = count;
  control->distribute = 1;
  control->taken = 0;
  control->reductions = 0;
  control->stored = 0;
  ProcessArrive(control);
  ProcessArrive(control);
}

namespace {

// The wave runs a distribute loop's body, the only code that may run a loop
// across a team's threads; check-gpu-code reports any other at compile time.
void CheckTeamMain() {
  if (!merk_device_process_image ||
      !teamMains[__gpu_thread_id_x() / __gpu_num_lanes()]) {
    Fail(1,
        "a loop under parallel do in a GPU process's code outside the body "
        "of a teams distribute loop");
  }
}

} // namespace

// The words of the loop under parallel do that a distribute loop's body is
// about to run across the team's threads (MLIRGenProcesses.cpp,
// ProcessLoop), in the team's local memory.
extern "C" uint64_t *merk_device_team_values(void) {
  CheckTeamMain();
  return TeamWords(teamValues);
}

// The words of the values of its reductions before it, which the first wave
// sets, and which are their results after it.
extern "C" uint64_t *merk_device_team_results(void) {
  CheckTeamMain();
  return TeamWords(teamResults);
}

// Runs the loop with the number across the team's threads, from the first
// counter by the step, `count` times, with the words that
// merk_device_team_values gave, and `reductions` reductions, whose results
// are in those of merk_device_team_results when it returns: the team's
// other waves, waiting in Distribute, start when the first wave crosses the
// team's barrier, and every thread of the team takes its share (TeamShare).
// Every lane of the first wave calls it, with the same values.
extern "C" void merk_device_team_loop(uint64_t loop, int64_t first,
    int64_t step, int64_t count, uint64_t reductions) {
  CheckTeamMain();
  uint32_t inTeam{__gpu_thread_id_x() / __gpu_num_lanes()};
  if (__gpu_is_first_in_lane(__gpu_lane_mask())) {
    teamLoop.loop = loop;
    teamLoop.first = first;
    teamLoop.step = step;
    teamLoop.count = count;
    teamLoop.reductions = reductions;
    teamLoop.end = 0;
  }
  // The iterations make their own cells.
  teamMains[inTeam] = 0;
  __gpu_sync_threads();
  TeamShare(inTeam);
  teamMains[inTeam] = 1;
}

// At the start of any other region that a module with team mailboxes runs.
extern "C" void merk_device_no_teams(void) { currentTeams = nullptr; }

namespace {

// Team `team`'s ring for the message type whose key is `key`, made the
// first time, by whichever team asks first.
TeamRing *TeamRingOf(TeamTable *table, int64_t team, uint64_t key) {
  TeamRing **bucket{&table->rings[team]};
  TeamRing *made{nullptr};
  for (;;) {
    TeamRing *first{__atomic_load_n(bucket, __ATOMIC_ACQUIRE)};
    for (TeamRing *ring{first}; ring; ring = ring->next) {
      if (ring->key == key) {
        return ring;
      }
    }
    if (!made) {
      auto at{reinterpret_cast<uint64_t>(
          merk_device_alloc(sizeof(TeamRing) + 56))};
      made = reinterpret_cast<TeamRing *>((at + 63) & ~uint64_t{63});
      made->key = key;
      made->tail = 0;
      made->head = 0;
      for (uint64_t i{0}; i < kTeamRingSlots; ++i) {
        made->slots[i].sequence = i;
        made->spills[i] = nullptr;
      }
    }
    made->next = first;
    if (__atomic_compare_exchange_n(bucket, &first, made, false,
            __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {
      return made;
    }
  }
}

bool IsTeamHandle(const uint64_t *handle) {
  return handle[2] >> 48 == kTeamsPlace;
}

// A team mailbox shares an array or a term by its pointer, which a GPU
// process's code would free at its last use (Frees.cpp): the process's wave
// may send and receive only words through one.
void TeamBlockFromProcess() {
  if (MakesBlocks() && processWaves[__gpu_thread_id_x() / __gpu_num_lanes()]) {
    Fail(1,
        "arrays and terms sent or received through team mailboxes in GPU "
        "processes");
  }
}

int64_t TeamOf(const uint64_t *handle) {
  return static_cast<int64_t>(handle[2] & ((uint64_t{1} << 48) - 1));
}

// The table of the region that this team runs, which must be that of the
// team mailbox's handle; `what` names the operation for the error.
TeamTable *TableOf(const uint64_t *handle, const char *what) {
  TeamTable *table{currentTeams};
  if (!table || table->id != handle[3]) {
    FailWith(0,
        "Software Error: %s: the mailbox of team %d is not of this target "
        "teams region",
        what, static_cast<int64_t>(TeamOf(handle)));
  }
  return table;
}

void TeamSend(const uint64_t *handle, uint64_t message) {
  TableOf(handle, "send");
  auto *ring{reinterpret_cast<TeamRing *>(handle[4])};
  uint64_t position{__atomic_fetch_add(&ring->tail, 1, __ATOMIC_RELAXED)};
  uint64_t index{position % kTeamRingSlots};
  TeamSlot &slot{ring->slots[index]};
  if (__atomic_load_n(&slot.sequence, __ATOMIC_ACQUIRE) == position) {
    slot.message = message;
    __atomic_store_n(&slot.sequence, position + 1, __ATOMIC_RELEASE);
    return;
  }
  auto *spill{static_cast<TeamSpill *>(merk_device_alloc(sizeof(TeamSpill)))};
  spill->position = position;
  spill->message = message;
  spill->next = __atomic_load_n(&ring->spills[index], __ATOMIC_RELAXED);
  while (!__atomic_compare_exchange_n(&ring->spills[index], &spill->next,
      spill, true, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {
  }
}

// Takes the spilled message of the position from a slot's list, if its
// sender has put it there, and gives it, or null. Senders only push onto the
// list, so a spill that is not the first stays where it is while the
// receiver unlinks it.
TeamSpill *TakeSpill(TeamSpill **list, uint64_t position) {
  TeamSpill *first{__atomic_load_n(list, __ATOMIC_ACQUIRE)};
  TeamSpill *before{nullptr};
  TeamSpill *spill{first};
  while (spill && spill->position != position) {
    before = spill;
    spill = spill->next;
  }
  if (!spill) {
    return nullptr;
  }
  if (before) {
    before->next = spill->next;
    return spill;
  }
  if (__atomic_compare_exchange_n(list, &first, spill->next, false,
          __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    return spill;
  }
  // Senders pushed in front of it: it has a spill before it now.
  for (before = __atomic_load_n(list, __ATOMIC_ACQUIRE);
       before->next != spill; before = before->next) {
  }
  before->next = spill->next;
  return spill;
}

// One look at a team mailbox's ring: whether the message of the next
// position has arrived, in its slot or spilled, which it takes.
bool TeamTake(TeamRing *ring, uint64_t *message) {
  uint64_t position{__atomic_load_n(&ring->head, __ATOMIC_RELAXED)};
  uint64_t index{position % kTeamRingSlots};
  TeamSlot &slot{ring->slots[index]};
  // The slot is free for this position or holds its message: the receiver
  // has taken the position a lap before.
  uint64_t sequence{__atomic_load_n(&slot.sequence, __ATOMIC_ACQUIRE)};
  if (sequence == position + 1) {
    *message = slot.message;
  } else if (TeamSpill * spill{TakeSpill(&ring->spills[index], position)}) {
    *message = spill->message;
  } else {
    return false;
  }
  __atomic_store_n(&ring->head, position + 1, __ATOMIC_RELAXED);
  __atomic_store_n(
      &slot.sequence, position + kTeamRingSlots, __ATOMIC_RELEASE);
  return true;
}

// Takes the oldest message of a team mailbox, which must be this team's,
// waiting until `milliseconds` pass, or forever if it is negative.
int TeamReceive(const uint64_t *handle, int64_t milliseconds,
    uint64_t *message) {
  TableOf(handle, "receive");
  int64_t team{TeamOf(handle)};
  if (team != __gpu_block_id_x()) {
    FailWith(0,
        "Software Error: receive: team %d received from the mailbox of team "
        "%d",
        "", static_cast<int64_t>(__gpu_block_id_x()), team);
  }
  auto *ring{reinterpret_cast<TeamRing *>(handle[4])};
  if (TeamTake(ring, message)) {
    return 1;
  }
  int64_t deadline{Deadline(milliseconds)};
  for (;;) {
    if (milliseconds >= 0 && Now() >= deadline) {
      return 0;
    }
    // About 64 clocks between looks: no host thread serves this ring.
    __builtin_amdgcn_s_sleep(1);
    if (TeamTake(ring, message)) {
      return 1;
    }
  }
}

} // namespace

// Team `team`'s mailbox for the message type whose key is `key`, in the
// target teams region that this team runs: a handle of five words in the
// arena, the node's id, the teams' place and the team, the region's id, and
// the ring.
extern "C" uint64_t *merk_device_team_mailbox(int64_t team, uint64_t key) {
  TeamTable *table{currentTeams};
  if (!table) {
    Fail(1, "team_mailbox on a device outside a target teams region");
  }
  if (team < 0 || team >= table->teams) {
    FailWith(0,
        "Software Error: team_mailbox: the team number, %d, is not from 0 to "
        "%d",
        "", team, static_cast<int64_t>(table->teams - 1));
  }
  TeamRing *ring{TeamRingOf(table, team, key)};
  auto *handle{static_cast<uint64_t *>(merk_device_alloc(5 * sizeof(uint64_t)))};
  handle[0] = table->nodeHigh;
  handle[1] = table->nodeLow;
  handle[2] = kTeamsPlace << 48 | static_cast<uint64_t>(team);
  handle[3] = table->id;
  handle[4] = reinterpret_cast<uint64_t>(ring);
  return handle;
}

namespace {

// Messages between the processes of a kernel through their queues
// (DirectSend and DirectReceive, below).
bool DirectSendWord(const uint64_t *handle, uint64_t message);
template <bool Quiet, typename FromHost>
int DirectReceive(const uint64_t *handle, uint64_t kind, int64_t milliseconds,
    const void *typeInfo, uint64_t *message, FromHost fromHost);

} // namespace

// Sends a one-word message to the mailbox whose handle is the cell of five
// words at `handle`. The host queues it, or sends it on to another node,
// encoding it by the type_info that a module registered under `key`, a
// hash of the message type's name. It returns once the host
// has, as a send on the host does: a send alone returns when the buffer is
// handed over, so a region could end before its messages were queued, and
// the next send could take another port, which the server may serve first.
extern "C" void merk_device_send(
    const uint64_t *handle, uint64_t key, uint64_t message) {
  if (IsTeamHandle(handle)) {
    TeamSend(handle, message);
    return;
  }
  if (DirectSendWord(handle, message)) {
    return;
  }
  rpc::Client::Port port{__llvm_rpc_client.open<rpcSend>()};
  port.send([&](rpc::Buffer *buffer, uint32_t) {
    for (int i{0}; i < 5; ++i) {
      buffer->data[i] = handle[i];
    }
    buffer->data[5] = key;
    buffer->data[6] = message;
  });
  port.recv([](rpc::Buffer *, uint32_t) {});
}

namespace {

// Calls `poll` until it finds a message or `milliseconds` pass, or forever
// if it is negative; whether it found one.
template <typename Poll> bool Wait(int64_t milliseconds, Poll poll) {
  int64_t deadline{Deadline(milliseconds)};
  StopIfAsked(false);
  for (;;) {
    if (poll()) {
      return true;
    }
    StopIfAsked(true);
    if (milliseconds >= 0 && Now() >= deadline) {
      return false;
    }
    // About 8 microseconds (127 * 64 clocks at about 1 GHz) between polls,
    // so that the device does not keep the host's server thread busy.
    __builtin_amdgcn_s_sleep(127);
  }
}

// The entry of the mailbox's ring, attaching it the first time, or null if
// the mailbox is closed.
RingEntry *RingOf(const uint64_t *handle, uint64_t kind) {
  RingEntry **bucket{merk_device_process_image
          ? &CurrentArena()->rings[handle[2] % kRingCacheSlots]
          : &regionSlot->rings[handle[2] % kRegionRingSlots]};
  for (RingEntry *entry{__atomic_load_n(bucket, __ATOMIC_ACQUIRE)}; entry;
       entry = entry->next) {
    if (entry->slot == handle[2] && entry->generation == handle[3] &&
        entry->secret == handle[4]) {
      return entry;
    }
  }
  DeviceRing *ring{nullptr};
  uint64_t head{0};
  {
    rpc::Client::Port port{__llvm_rpc_client.open<rpcAttach>()};
    port.send([&](rpc::Buffer *buffer, uint32_t) {
      for (int i{0}; i < 5; ++i) {
        buffer->data[i] = handle[i];
      }
      buffer->data[5] = static_cast<uint64_t>(DeviceNumber());
      buffer->data[6] = kind;
      // The region that attaches it, which the host counts as a user of the
      // ring until it ends.
      buffer->data[7] = merk_device_process_image
          ? kNoRegionSlot
          : static_cast<uint64_t>(regionSlot - regionSlots);
    });
    port.recv([&](rpc::Buffer *buffer, uint32_t) {
      ring = reinterpret_cast<DeviceRing *>(buffer->data[0]);
      head = buffer->data[1];
    });
  }
  if (!ring) {
    return nullptr;
  }
  // Only a mailbox's one receiver adds its entry, but other mailboxes' may
  // be added to the same place at once.
  auto *entry{static_cast<RingEntry *>(merk_device_alloc(sizeof(RingEntry)))};
  *entry = {handle[2], handle[3], handle[4], ring, head,
      __atomic_load_n(bucket, __ATOMIC_RELAXED)};
  while (!__atomic_compare_exchange_n(bucket, &entry->next, entry, true,
      __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {
  }
  return entry;
}

// A receive from a mailbox that is closed, or another node's, which the
// host found as the device attached its ring, or marked in the ring's tail
// as it closed it: an error, as on the host (process.receive).
[[noreturn]] void ClosedMailbox() {
  Fail(0,
      "Software Error: receive: the mailbox is closed or another "
      "node's");
}

void NoteClosed();

// Asks the host for the messages that did not fit in the ring.
void Drain(const uint64_t *handle) {
  rpc::Client::Port port{__llvm_rpc_client.open<rpcDrain>()};
  port.send([&](rpc::Buffer *buffer, uint32_t) {
    for (int i{0}; i < 5; ++i) {
      buffer->data[i] = handle[i];
    }
  });
  port.recv([](rpc::Buffer *, uint32_t) {});
}

// One look at the ring, with no call of the host unless messages wait
// outside it: whether it has a message, whose slot is then in `value`, and
// the ring's entry, found once: a caller that already has it passes it in
// `entry`, and null otherwise. The message stays until Taken. A closed
// mailbox fails the process, or, `Quiet`, as a receive that selects polls
// it, gives no message and says so (NoteClosed).
template <bool Quiet>
bool Look(
    const uint64_t *handle, uint64_t kind, RingEntry *&entry, uint64_t *value) {
  if (!entry) {
    entry = RingOf(handle, kind);
    if (!entry) {
      if constexpr (Quiet) {
        NoteClosed();
        return false;
      }
      ClosedMailbox();
    }
  }
  // The ring is in host memory, which a relaxed load reads fresh: a look
  // that finds nothing takes no acquire, which on gfx90a would invalidate
  // the GPU's L2 (PollSlotWord).
  DeviceRing *ring{entry->ring};
  uint64_t tail{__atomic_load_n(&ring->tail, __ATOMIC_RELAXED)};
  if (tail == kRingClosed) {
    if constexpr (Quiet) {
      NoteClosed();
      return false;
    }
    ClosedMailbox();
  }
  if (entry->head == tail) {
    // What waits outside the ring is in it after the drain, so that a
    // receive with no time to wait still finds it.
    if (!__atomic_load_n(&ring->spilled, __ATOMIC_RELAXED)) {
      return false;
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    Drain(handle);
    tail = __atomic_load_n(&ring->tail, __ATOMIC_ACQUIRE);
    if (tail == kRingClosed) {
      if constexpr (Quiet) {
        NoteClosed();
        return false;
      }
      ClosedMailbox();
    }
    if (entry->head == tail) {
      return false;
    }
  }
  __atomic_thread_fence(__ATOMIC_ACQUIRE);
  *value = __atomic_load_n(
      &ring->slots[entry->head % kRingSlots], __ATOMIC_RELAXED);
  return true;
}

void Taken(RingEntry *entry) {
  __atomic_store_n(&entry->ring->head, ++entry->head, __ATOMIC_RELEASE);
}

} // namespace

// Takes the oldest message of the mailbox whose handle is the cell of five
// words at `handle`, looking at its ring (device-ring.h) until it has one
// or `milliseconds` pass, or forever if it is negative. It returns 1 with
// the message in `message`, or 0.
// `Quiet`, a closed mailbox gives no message (Look).
namespace {
template <bool Quiet>
int ReceiveWord(
    const uint64_t *handle, int64_t milliseconds, uint64_t *message) {
  if (IsTeamHandle(handle)) {
    return TeamReceive(handle, milliseconds, message);
  }
  int direct{DirectReceive<Quiet>(handle, kRingOfWords, milliseconds, nullptr,
      message, [&](RingEntry *&entry, uint64_t *found) {
        if (!Look<Quiet>(handle, kRingOfWords, entry, found)) {
          return false;
        }
        Taken(entry);
        return true;
      })};
  if (direct >= 0) {
    return direct;
  }
  RingEntry *entry{nullptr};
  if (!Wait(milliseconds, [&]() {
        return Look<Quiet>(handle, kRingOfWords, entry, message);
      })) {
    return 0;
  }
  Taken(entry);
  return 1;
}
} // namespace

extern "C" int merk_device_receive(
    const uint64_t *handle, int64_t milliseconds, uint64_t *message) {
  return ReceiveWord<false>(handle, milliseconds, message);
}

// process.sleep on a device (library/process.m): waits `milliseconds`,
// positive, without receiving, its GPU's clock deciding when they have
// passed. A GPU process's stop ends it, as it ends a receive, and the
// blocks of messages it was sent and has freed go back as a waiting
// receive gives them (FlushReturns); about 8 microseconds between looks,
// as a receive through the host waits, so that a sleeping process leaves
// its SIMD to the others.
extern "C" void merk_device_sleep(int64_t milliseconds) {
  StopIfAsked(false);
  int64_t deadline{Deadline(milliseconds)};
  while (Now() < deadline) {
    StopIfAsked(true);
    if (InProcess()) {
      FlushReturns();
    }
    __builtin_amdgcn_s_sleep(127);
  }
}

// As merk_device_receive, for a mailbox of arrays of one-word elements: the
// ring gives the oldest message's size, the host copies the message into
// host memory that the device reads (rpcTakeArray), and the device copies
// that into an array in its arena before it moves the ring's head, after
// which the host frees its copy. From a team mailbox, the sender's array
// itself (merk_device_send_array).
// Temporary (docs/INPROGRESS.md, GPU processes without omp target, step 5,
// "Flat records"): one lane copies, a batch of words at a time (CopyWords),
// until messages travel as their bytes and a wave's lanes copy them
// together.
namespace {

// From how many bytes an array that the device sends or receives through
// the host goes by the host's copy engine, from or into the device's memory
// (rpcDmaBytes), asked once; 0 before.
uint64_t dmaBytes{0};

uint64_t DmaBytes() {
  uint64_t bytes{__atomic_load_n(&dmaBytes, __ATOMIC_RELAXED)};
  if (bytes == 0) {
    rpc::Client::Port port{__llvm_rpc_client.open<rpcDmaBytes>()};
    port.send([](rpc::Buffer *buffer, uint32_t) {
      buffer->data[0] = static_cast<uint64_t>(__builtin_amdgcn_wavefrontsize());
    });
    port.recv([&](rpc::Buffer *buffer, uint32_t) { bytes = buffer->data[0]; });
    __atomic_store_n(&dmaBytes, bytes, __ATOMIC_RELAXED);
  }
  return bytes;
}

// The oldest message of a mailbox of arrays, which its ring, `entry`, has
// shown with its header, `header`: copied by the host into host memory
// (rpcTakeArray), and from there into an array of the device's; or, from
// DmaBytes up, by the host's copy engine straight into an array of the
// device's (rpcTakeArrayInto). False if the mailbox closed meanwhile.
bool TakeArrayFromHost(const uint64_t *handle, RingEntry *entry,
    uint64_t header, uint64_t *message) {
  uint64_t bytes{sizeof(uint64_t) * ArrayWords(&header)};
  if (bytes >= DmaBytes()) {
    auto *array{static_cast<uint64_t *>(merk_device_alloc(bytes))};
    bool found{false};
    rpc::Client::Port port{__llvm_rpc_client.open<rpcTakeArrayInto>()};
    port.send([&](rpc::Buffer *buffer, uint32_t) {
      for (int i{0}; i < 5; ++i) {
        buffer->data[i] = handle[i];
      }
      buffer->data[5] = reinterpret_cast<uint64_t>(array);
      buffer->data[6] = static_cast<uint64_t>(DeviceNumber());
      buffer->data[7] = bytes;
    });
    port.recv([&](rpc::Buffer *buffer, uint32_t) {
      found = buffer->data[0] != 0;
    });
    // A mailbox that closed meanwhile has no message, and the array stays
    // in the arena unused.
    if (!found) {
      return false;
    }
    // The host's copy was done before it answered.
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    *message = reinterpret_cast<uint64_t>(array);
    Taken(entry);
    return true;
  }
  bool found{false};
  const uint64_t *copy{nullptr};
  {
    rpc::Client::Port port{__llvm_rpc_client.open<rpcTakeArray>()};
    port.send([&](rpc::Buffer *buffer, uint32_t) {
      for (int i{0}; i < 5; ++i) {
        buffer->data[i] = handle[i];
      }
    });
    port.recv([&](rpc::Buffer *buffer, uint32_t) {
      found = buffer->data[0] != 0;
      copy = reinterpret_cast<const uint64_t *>(buffer->data[1]);
    });
  }
  // A mailbox that closed meanwhile has no message.
  if (!found) {
    return false;
  }
  // The host wrote the copy before it answered.
  __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
  uint64_t words{ArrayWords(copy)};
  auto *array{
      static_cast<uint64_t *>(merk_device_alloc(sizeof(uint64_t) * words))};
  CopyWords(array, copy, words);
  *message = reinterpret_cast<uint64_t>(array);
  Taken(entry);
  return true;
}

} // namespace

namespace {
template <bool Quiet>
int ReceiveArray(
    const uint64_t *handle, int64_t milliseconds, uint64_t *message) {
  if (IsTeamHandle(handle)) {
    TeamBlockFromProcess();
    return TeamReceive(handle, milliseconds, message);
  }
  // The slot is the array's header (array.h).
  uint64_t header{0};
  int direct{DirectReceive<Quiet>(handle, kRingOfArrays, milliseconds, nullptr,
      message, [&](RingEntry *&entry, uint64_t *found) {
        return Look<Quiet>(handle, kRingOfArrays, entry, &header) &&
            TakeArrayFromHost(handle, entry, header, found);
      })};
  if (direct >= 0) {
    return direct;
  }
  RingEntry *entry{nullptr};
  if (!Wait(milliseconds, [&]() {
        return Look<Quiet>(handle, kRingOfArrays, entry, &header);
      })) {
    return 0;
  }
  return TakeArrayFromHost(handle, entry, header, message) ? 1 : 0;
}
} // namespace

extern "C" int merk_device_receive_array(
    const uint64_t *handle, int64_t milliseconds, uint64_t *message) {
  return ReceiveArray<false>(handle, milliseconds, message);
}

namespace {

using merkurius::runtime::CopyTyped;
using merkurius::runtime::Resolve;

// Reports a value that a copy of a message cannot copy (copy.h).
[[noreturn]] void CopyFailed(const char *message, const char *detail) {
  Fail(2, message, detail);
}

// Before each value that a copy copies, which recurses on the value's
// structure: that the stack has room after the copy's frame for what its
// calls may take, as the image's own recursion checks (Lowering.cpp,
// AddDeviceStackChecks). It is inlined into the copy, whose callees the
// backend measures.
[[gnu::always_inline]] inline void CheckCopyStack() {
  auto at{static_cast<uint32_t>(
      reinterpret_cast<uintptr_t>(merk_device_stack_save()))};
  if (at + __builtin_amdgcn_callee_stack_size() > merk_device_stack_bytes)
      [[unlikely]] {
    merk_device_stack_overflow();
  }
}

// Where the device's copy of a message it receives goes: its arena, or in a
// GPU process's wave, a group of blocks (Block), so that freeing the
// message frees all of it.
struct ArenaMemory {
  static constexpr bool kOtherImage{true};
  Block *leader{nullptr};
  void *Allocate(uint64_t bytes) {
    if (!MakesBlocks() ||
        !processWaves[__gpu_thread_id_x() / __gpu_num_lanes()]) {
      return merk_device_alloc(bytes);
    }
    void *cell{NewBlock(CurrentArena(), bytes, 0, leader)};
    if (!leader) {
      leader = BlockOf(cell);
    }
    return cell;
  }
  [[gnu::always_inline]] void CheckStack() { CheckCopyStack(); }
  [[noreturn]] void Fail(const char *message, const char *detail) {
    CopyFailed(message, detail);
  }
};

// Where the device's copy of a message it sends goes: host memory that the
// host reads, in chunks that the host gives (rpcPinnedChunk), linked by
// their first word. Only the sending thread uses them.
struct PinnedChunk {
  PinnedChunk *next;
  uint64_t device;
  uint64_t bytes;
};

class PinnedMemory {
public:
  static constexpr bool kOtherImage{true};
  PinnedChunk *First() const { return first_; }
  [[gnu::always_inline]] void CheckStack() { CheckCopyStack(); }

  void *Allocate(uint64_t bytes) {
    bytes = (bytes + 7) & ~uint64_t{7};
    if (static_cast<uint64_t>(limit_ - next_) < bytes) {
      PinnedChunk *chunk{nullptr};
      {
        rpc::Client::Port port{__llvm_rpc_client.open<rpcPinnedChunk>()};
        port.send([&](rpc::Buffer *buffer, uint32_t) {
          buffer->data[0] = static_cast<uint64_t>(DeviceNumber());
          buffer->data[1] = bytes;
        });
        port.recv([&](rpc::Buffer *buffer, uint32_t) {
          chunk = reinterpret_cast<PinnedChunk *>(buffer->data[0]);
        });
      }
      if (last_) {
        last_->next = chunk;
      } else {
        first_ = chunk;
      }
      last_ = chunk;
      next_ = reinterpret_cast<char *>(chunk + 1);
      limit_ = reinterpret_cast<char *>(chunk) + chunk->bytes;
    }
    void *cell{next_};
    next_ += bytes;
    return cell;
  }

  [[noreturn]] void Fail(const char *message, const char *detail) {
    CopyFailed(message, detail);
  }

private:
  PinnedChunk *first_{nullptr};
  PinnedChunk *last_{nullptr};
  char *next_{nullptr};
  char *limit_{nullptr};
};

} // namespace

namespace {

// Messages between the processes of a kernel (docs/INPROGRESS.md, Messages
// between GPU processes on one GPU): a GPU process sends to the mailbox of
// another process of its kernel through that process's queue in the
// device's memory (place.h, ProcessQueue), with no call of the host but the
// first, which asks for the route. The queue's fields are read and written
// at the device's scope, as only the device uses them.

constexpr int kDevice{__MEMORY_SCOPE_DEVICE};

// Whether the wave runs a GPU process, which may send and receive directly.
bool InProcess() {
  return merk_device_process_image &&
      processWaves[__gpu_thread_id_x() / __gpu_num_lanes()];
}

// The process's route to a mailbox, which the host gave at its first send
// to it (rpcRoute), on a list in its arena that goes with it: the queue of
// the mailbox's process if it is of this kernel, or its peer queue if it
// runs on another GPU that this one reaches (place.h, PeerQueue), with the
// incarnation it wants there; or neither, for a send through the host. For
// its own mailbox, which it receives from, whether the host's ring has the
// next turn when it and a queue both have a message, and whether the peer
// queue has the next turn before the local one; the entry of its ring
// (RingOf), once a receive has found it; and how many times receives from
// it have polled, so that the host's ring gets every eighth poll across
// receives, not the first of each.
struct Route {
  uint64_t handle[5];
  ProcessQueue *queue;
  PeerQueue *peer;
  uint64_t incarnation;
  // For a peer route to another node of the machine (docs/INPROGRESS.md,
  // Direct sends between the nodes of one machine): what is added to an
  // address in this GPU's send pool to make the receiver's; this GPU's
  // return ring as the receiver maps it; this GPU's hop to that node; and
  // the receiving GPU's hop to this one, which the slot carries
  // (PeerQueueSlot's `from`). All 0 for a route within the node.
  uint64_t delta;
  uint64_t returnTo;
  uint64_t hop;
  uint64_t from;
  uint64_t hostFirst;
  uint64_t peerFirst;
  RingEntry *entry;
  uint64_t looks;
  Route *next;
};

bool RouteIs(const Route *route, const uint64_t *handle) {
  return route->handle[0] == handle[0] && route->handle[1] == handle[1] &&
      route->handle[2] == handle[2] && route->handle[3] == handle[3] &&
      route->handle[4] == handle[4];
}

// The process's route to the mailbox, for a send of messages of `kind` or a
// receive. The last route for each is kept in the team's local memory: a
// process mostly receives from its own mailbox and sends to the same one
// again, and each step down the list is a load from the GPU's memory, most
// of a microsecond from one lane. The host is told the kind of a send, as a
// route to another node is only for words and arrays (rpcRoute).
Route *RouteOf(const uint64_t *handle, RouteUse use, uint64_t kind) {
  Route *&last{lastRoutes[use][__gpu_thread_id_x() / __gpu_num_lanes()]};
  if (last && RouteIs(last, handle)) {
    return last;
  }
  Arena *own{CurrentArena()};
  for (Route *route{own->routes}; route; route = route->next) {
    if (RouteIs(route, handle)) {
      last = route;
      return route;
    }
  }
  ProcessQueue *queue{nullptr};
  PeerQueue *peer{nullptr};
  uint64_t incarnation{0};
  uint64_t remote[4]{};
  {
    rpc::Client::Port port{__llvm_rpc_client.open<rpcRoute>()};
    port.send([&](rpc::Buffer *buffer, uint32_t) {
      for (int i{0}; i < 5; ++i) {
        buffer->data[i] = handle[i];
      }
      buffer->data[5] = static_cast<uint64_t>(DeviceNumber());
      buffer->data[6] = reinterpret_cast<uint64_t>(
          __atomic_load_n(&placeTable, __ATOMIC_RELAXED));
      buffer->data[7] = use == kRouteToSend ? kind + 1 : 0;
    });
    port.recv([&](rpc::Buffer *buffer, uint32_t) {
      queue = reinterpret_cast<ProcessQueue *>(buffer->data[0]);
      peer = reinterpret_cast<PeerQueue *>(buffer->data[2]);
      incarnation = queue ? buffer->data[1] : buffer->data[3];
      for (int i{0}; i < 4; ++i) {
        remote[i] = queue ? 0 : buffer->data[4 + i];
      }
    });
  }
  auto *route{static_cast<Route *>(merk_device_alloc(sizeof(Route)))};
  for (int i{0}; i < 5; ++i) {
    route->handle[i] = handle[i];
  }
  route->queue = queue;
  route->peer = queue ? nullptr : peer;
  route->incarnation = incarnation;
  route->delta = remote[0];
  route->returnTo = remote[1];
  route->hop = remote[2];
  route->from = remote[3];
  route->hostFirst = 0;
  route->peerFirst = 0;
  route->entry = nullptr;
  route->looks = 0;
  route->next = own->routes;
  own->routes = route;
  last = route;
  return route;
}

// A block of `bytes` that no process holds, from the GPU's heap, whose
// bytes start on 256 bytes after `before` bytes, or on 16 if `before` is 0,
// in `leader`'s group if it is not null, as NewBlock makes for a process:
// the group of a message on its way, which its receiver takes as its own
// (Adopt), or which goes if no one does (FreeDetached).
void *NewDetachedBlock(uint64_t bytes, uint64_t before, Block *leader) {
  constexpr uint64_t kAlign{256};
  uint64_t given{0};
  void *raw{RawAllocate(sizeof(Block) + bytes + (before ? kAlign : 0), given)};
  uintptr_t start{reinterpret_cast<uintptr_t>(raw) + sizeof(Block)};
  if (before) {
    start += (kAlign - (start + before) % kAlign) % kAlign;
  }
  Block *block{BlockOf(reinterpret_cast<void *>(start))};
  block->raw = raw;
  block->bytes = given;
  block->next = nullptr;
  block->prev = nullptr;
  CountBlocks(1);
  if (leader) {
    block->leader = leader;
    block->member = leader->member;
    leader->member = block;
  } else {
    block->leader = block;
    block->member = nullptr;
  }
  return reinterpret_cast<void *>(start);
}

void FreeDetached(Block *leader) {
  for (Block *block{leader}; block;) {
    Block *member{block->member};
    RawFree(block->raw, block->bytes);
    CountBlocks(-1);
    block = member;
  }
}

// The receiving process takes a message's group as its own: on its list,
// its bytes counted as its.
void Adopt(Block *leader) {
  Arena *own{CurrentArena()};
  uint64_t bytes{0};
  for (Block *block{leader}; block; block = block->member) {
    bytes += block->bytes;
    CountBlocks(-1);
  }
  own->held += bytes;
  own->peak = own->held > own->peak ? own->held : own->peak;
  leader->prev = nullptr;
  leader->next = own->blocks;
  if (own->blocks) {
    own->blocks->prev = leader;
  }
  own->blocks = leader;
}

// Where a copy of a term for a queue goes: a group that no process holds.
struct DetachedMemory {
  static constexpr bool kOtherImage{false};
  Block *leader{nullptr};
  void *Allocate(uint64_t bytes) {
    void *cell{NewDetachedBlock(bytes, 0, leader)};
    if (!leader) {
      leader = BlockOf(cell);
    }
    return cell;
  }
  [[gnu::always_inline]] void CheckStack() { CheckCopyStack(); }
  [[noreturn]] void Fail(const char *message, const char *detail) {
    CopyFailed(message, detail);
  }
};

// Whether a GPU process's array is a block of its own that it may give to a
// message: on its list, as a group of one, not a worker team's, nor static.
// An array that a send that is its last use moves is so, or is copied
// (Frees.cpp).
bool Movable(const uint64_t *array) {
  if (!InProcess()) {
    return false;
  }
  auto address{reinterpret_cast<uintptr_t>(array)};
  if (address >= reinterpret_cast<uintptr_t>(__start_merk_static) &&
      address < reinterpret_cast<uintptr_t>(__stop_merk_static)) {
    return false;
  }
  Block *block{BlockOf(const_cast<uint64_t *>(array))};
  return block->prev != kTeamBlock && block->leader == block && !block->member;
}

// Takes a movable block off the process's list: no process holds it now,
// as a group of one, or in `leader`'s group if it is not null.
void Detach(Block *block, Block *leader) {
  Arena *own{CurrentArena()};
  if (block->prev) {
    block->prev->next = block->next;
  } else {
    own->blocks = block->next;
  }
  if (block->next) {
    block->next->prev = block->prev;
  }
  own->held -= block->bytes;
  CountBlocks(1);
  block->next = nullptr;
  block->prev = nullptr;
  if (leader) {
    block->leader = leader;
    block->member = leader->member;
    leader->member = block;
  }
}

// Where a send that moves its message puts it (merk.foreign_call's
// `moves`): its cells copied into a group that no process holds, as
// DetachedMemory, and its arrays that are blocks of their own given to
// that group rather than copied.
struct MovingMemory : DetachedMemory {
  uint64_t *Move(const uint64_t *array) {
    if (!leader || !Movable(array)) {
      return nullptr;
    }
    Detach(BlockOf(const_cast<uint64_t *>(array)), leader);
    return const_cast<uint64_t *>(array);
  }
};

// A queue's message, as its slot holds it: a word; an array in a group of
// its own; or a block whose word is a term, the leader of the term's group.
uint64_t ArrayForQueue(const uint64_t *array) {
  uint64_t words{ArrayWords(array)};
  auto *copy{static_cast<uint64_t *>(NewDetachedBlock(sizeof(uint64_t) * words,
      sizeof(uint64_t) * ArrayHeaderWords(array), nullptr))};
  CopyWords(copy, array, words);
  return reinterpret_cast<uint64_t>(copy);
}

// An array that a send moves, itself if it is movable, or a copy.
uint64_t MovedArrayForQueue(const uint64_t *array) {
  if (!Movable(array)) {
    return ArrayForQueue(array);
  }
  Detach(BlockOf(const_cast<uint64_t *>(array)), nullptr);
  return reinterpret_cast<uint64_t>(array);
}

template <typename Memory>
uint64_t TermForQueue(uint64_t message, const void *typeInfo) {
  Memory memory;
  auto *envelope{static_cast<uint64_t *>(memory.Allocate(sizeof(uint64_t)))};
  *envelope = merkurius::runtime::CopyTyped(message,
      merkurius::runtime::Resolve(
          reinterpret_cast<uint64_t>(typeInfo), nullptr),
      memory);
  return reinterpret_cast<uint64_t>(envelope);
}

// Frees a queue's message that no one will receive.
void Discard(uint64_t kind, uint64_t message) {
  if (kind != kRingOfWords) {
    FreeDetached(BlockOf(reinterpret_cast<void *>(message))->leader);
  }
}

// The message as the receiver gets it, its group now the receiver's.
uint64_t Deliver(uint64_t kind, uint64_t message) {
  if (kind == kRingOfWords) {
    return message;
  }
  Block *leader{BlockOf(reinterpret_cast<void *>(message))->leader};
  if (kind == kRingOfArrays) {
    Adopt(leader);
    return message;
  }
  uint64_t term{*reinterpret_cast<uint64_t *>(message)};
  // A term with no cells needs no group, and its block goes now.
  if (!leader->member) {
    RawFree(leader->raw, leader->bytes);
    CountBlocks(-1);
  } else {
    Adopt(leader);
  }
  return term;
}

// Counts a sender into the queue if the process it wants runs there: 1; 0
// if that process has ended; -1 if it has not yet started. With the queue's
// closing (CloseQueue), sequentially consistent: either the sender sees it
// closed, or the closing process sees the sender in flight and waits. A
// sender first looks without counting itself: a process that has ended
// never runs again, so a stale sender, which may send many times, leaves
// `senders` alone, which the slot's later processes wait on as they close.
int EnterQueue(ProcessQueue *queue, uint64_t incarnation) {
  uint64_t want{incarnation << 1 | 1};
  uint64_t state{
      __scoped_atomic_load_n(&queue->state, __ATOMIC_RELAXED, kDevice)};
  if (state == want) {
    __scoped_atomic_fetch_add(&queue->senders, 1, __ATOMIC_SEQ_CST, kDevice);
    state = __scoped_atomic_load_n(&queue->state, __ATOMIC_SEQ_CST, kDevice);
    if (state == want) {
      return 1;
    }
    __scoped_atomic_fetch_sub(&queue->senders, 1, __ATOMIC_RELEASE, kDevice);
  }
  return (state >> 1) < incarnation ? -1 : 0;
}

// Puts a message in the queue at the next position, in its slot, or spilled
// to the slot's list if the slot still holds the message of a lap before:
// a send never waits (Processes as teams, step 2). A spill is from the
// GPU's heap, which the receiver frees.
void Put(ProcessQueue *queue, uint64_t message) {
  uint64_t position{
      __scoped_atomic_fetch_add(&queue->tail, 1, __ATOMIC_RELAXED, kDevice)};
  uint64_t index{position % kProcessQueueSlots};
  ProcessQueueSlot &slot{queue->slots[index]};
  if (__scoped_atomic_load_n(&slot.sequence, __ATOMIC_ACQUIRE, kDevice) ==
      position) {
    __scoped_atomic_store_n(&slot.message, message, __ATOMIC_RELAXED, kDevice);
    __scoped_atomic_store_n(
        &slot.sequence, position + 1, __ATOMIC_RELEASE, kDevice);
    return;
  }
  uint64_t given{0};
  auto *spill{static_cast<TeamSpill *>(RawAllocate(sizeof(TeamSpill), given))};
  CountBlocks(1);
  spill->position = position;
  spill->message = message;
  auto **list{reinterpret_cast<TeamSpill **>(&queue->spills[index])};
  spill->next = __scoped_atomic_load_n(list, __ATOMIC_RELAXED, kDevice);
  while (!__scoped_atomic_compare_exchange_n(list, &spill->next, spill, true,
      __ATOMIC_RELEASE, __ATOMIC_RELAXED, kDevice)) {
  }
}

// One look at the process's own queue: whether the message of the next
// position has arrived, in its slot or spilled, which it takes.
// The spill of `position` from the slot `index` of the receiver's own
// queue, or null if it is not there yet. The receiver's list for the slot
// holds what it has moved from the senders' stack, in the order of
// positions; it moves the stack when the list does not start with the
// position. Senders that took positions in one order may push in another,
// so a moved spill goes in its place, at the end almost always.
TeamSpill *TakeOwnSpill(
    ProcessQueue *queue, uint64_t index, uint64_t position) {
  auto *&first{reinterpret_cast<TeamSpill *&>(queue->taken[index])};
  auto *&last{reinterpret_cast<TeamSpill *&>(queue->takenLast[index])};
  auto **stack{reinterpret_cast<TeamSpill **>(&queue->spills[index])};
  if ((!first || first->position != position) &&
      __scoped_atomic_load_n(stack, __ATOMIC_RELAXED, kDevice)) {
    TeamSpill *pushed{
        __scoped_atomic_exchange_n(stack, nullptr, __ATOMIC_ACQUIRE, kDevice)};
    // The stack has the last push first.
    TeamSpill *moved{nullptr};
    while (pushed) {
      TeamSpill *next{pushed->next};
      pushed->next = moved;
      moved = pushed;
      pushed = next;
    }
    while (moved) {
      TeamSpill *next{moved->next};
      moved->next = nullptr;
      if (!first) {
        first = last = moved;
      } else if (moved->position > last->position) {
        last->next = moved;
        last = moved;
      } else {
        TeamSpill **at{&first};
        while ((*at)->position < moved->position) {
          at = &(*at)->next;
        }
        moved->next = *at;
        *at = moved;
      }
      moved = next;
    }
  }
  if (!first || first->position != position) {
    return nullptr;
  }
  TeamSpill *spill{first};
  first = spill->next;
  if (!first) {
    last = nullptr;
  }
  return spill;
}

// The slot's sequence and the spill lists' heads are loaded together, so
// that an empty queue costs one round trip.
bool TakeQueued(ProcessQueue *queue, uint64_t *message) {
  uint64_t position{queueHeads[__gpu_thread_id_x() / __gpu_num_lanes()]};
  uint64_t index{position % kProcessQueueSlots};
  ProcessQueueSlot &slot{queue->slots[index]};
  uint64_t sequence{
      __scoped_atomic_load_n(&slot.sequence, __ATOMIC_RELAXED, kDevice)};
  uint64_t taken{queue->taken[index]};
  uint64_t spilled{
      __scoped_atomic_load_n(&queue->spills[index], __ATOMIC_RELAXED, kDevice)};
  if (sequence == position + 1) {
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, kDevice);
    *message = __scoped_atomic_load_n(&slot.message, __ATOMIC_RELAXED, kDevice);
    __scoped_atomic_store_n(&slot.sequence, position + kProcessQueueSlots,
        __ATOMIC_RELEASE, kDevice);
  } else if (!taken && !spilled) {
    return false;
  } else if (TeamSpill * spill{TakeOwnSpill(queue, index, position)}) {
    *message = spill->message;
    RawFree(spill, sizeof(TeamSpill));
    CountBlocks(-1);
  } else {
    return false;
  }
  queueHeads[__gpu_thread_id_x() / __gpu_num_lanes()] = position + 1;
  __scoped_atomic_store_n(
      &queue->head, position + 1, __ATOMIC_RELAXED, kDevice);
  return true;
}

// Direct sends between the GPUs of a node (docs/INPROGRESS.md, Direct
// sends between the GPUs of a node): a process sends to one on another GPU
// that the host gave it a peer route to by copying the message into its
// GPU's send pool and putting it in the receiver's peer queue, in the
// receiver's fine-grained memory (place.h, PeerQueue). The receiver copies
// it into its own memory and puts the copy's block on the sending GPU's
// return ring, from which a sender of that GPU frees it into the pool. A
// word goes in the queue's slot itself. The peer queue's words are read and
// written at system scope: the sender's release writes its copy back from
// its L2, and the receiver's acquire drops the stale lines of peer memory
// from its own, both needed (Results of the experiments, 1).

constexpr int kSystem{__MEMORY_SCOPE_SYSTEM};

// The send pool (place.h, SendPool): a buddy allocator over the pool's
// data, from blocks of kSendPoolBlock bytes, 2^kPoolLeastOrder, up. A block
// in use starts with its order and the next block of the same copy, which
// a term's copy chains (PoolMemory); a free one, with the links of its
// order's free list. The state byte of each kSendPoolBlock bytes is its
// order plus one where a free block starts, and 0 elsewhere, so that a
// freed block finds whether its buddy is free, and joins it.
//
// A block of one of the kSendPoolQuickOrders smallest orders, which most
// messages take, goes back instead on its order's quick list, as it is,
// and the next block of that order is the last freed there: joining it
// with its buddy and splitting the next one again cost the sender some
// microseconds a message (docs/INPROGRESS.md, The cost of a message). A
// block on a quick list keeps the state byte of a block in use, so no
// buddy joins it. Only when the free lists have no block large enough do
// the quick lists go back to them (FlushQuick), joined.
constexpr uint64_t kPoolLeastOrder{10};
static_assert(uint64_t{1} << kPoolLeastOrder == kSendPoolBlock);

struct PoolBlock {
  uint64_t order;
  PoolBlock *chain;
};

struct FreePoolBlock {
  FreePoolBlock *next;
  FreePoolBlock *prev;
};

uint8_t *PoolStates(SendPool *pool) {
  return reinterpret_cast<uint8_t *>(pool + 1);
}

void PushFree(SendPool *pool, uint64_t offset, uint64_t order) {
  auto *block{reinterpret_cast<FreePoolBlock *>(pool->data + offset)};
  auto *head{reinterpret_cast<FreePoolBlock *>(pool->free[order])};
  block->next = head;
  block->prev = nullptr;
  if (head) {
    head->prev = block;
  }
  pool->free[order] = reinterpret_cast<uint64_t>(block);
  PoolStates(pool)[offset >> kPoolLeastOrder] = static_cast<uint8_t>(order + 1);
}

void UnlinkFree(SendPool *pool, FreePoolBlock *block, uint64_t order) {
  if (block->prev) {
    block->prev->next = block->next;
  } else {
    pool->free[order] = reinterpret_cast<uint64_t>(block->next);
  }
  if (block->next) {
    block->next->prev = block->prev;
  }
  PoolStates(pool)[(reinterpret_cast<uint64_t>(block) - pool->data) >>
      kPoolLeastOrder] = 0;
}

// The first sender of the GPU makes the pool's free lists: its data, after
// the state bytes, as the largest blocks that fit, each on a multiple of
// its size from the data's start, as a buddy's address needs.
void ReadyPool(SendPool *pool, uint64_t poolBytes) {
  auto base{reinterpret_cast<uint64_t>(pool)};
  uint64_t data{(base + SendPoolClearBytes(poolBytes) + kSendPoolBlock - 1) &
      ~(kSendPoolBlock - 1)};
  uint64_t bytes{(base + poolBytes - data) & ~(kSendPoolBlock - 1)};
  pool->data = data;
  pool->dataBytes = bytes;
  uint64_t offset{0};
  for (uint64_t order{63 - static_cast<uint64_t>(__builtin_clzll(bytes))};
      order >= kPoolLeastOrder; --order) {
    if (offset + (uint64_t{1} << order) <= bytes) {
      PushFree(pool, offset, order);
      offset += uint64_t{1} << order;
    }
  }
  pool->ready = 1;
}

// Frees a block into the pool, joined with its buddy while that is free.
void PoolFree(SendPool *pool, PoolBlock *block) {
  uint64_t order{block->order};
  uint64_t offset{reinterpret_cast<uint64_t>(block) - pool->data};
  while (order + 1 < kSendPoolOrders) {
    uint64_t size{uint64_t{1} << order};
    uint64_t buddy{offset ^ size};
    if (buddy + size > pool->dataBytes ||
        PoolStates(pool)[buddy >> kPoolLeastOrder] != order + 1) {
      break;
    }
    UnlinkFree(
        pool, reinterpret_cast<FreePoolBlock *>(pool->data + buddy), order);
    offset &= ~size;
    ++order;
  }
  PushFree(pool, offset, order);
}

// A copy's blocks, the first and those chained to it: to the quick lists
// when small.
void FreeCopy(SendPool *pool, PoolBlock *block) {
  while (block) {
    PoolBlock *chain{block->chain};
    uint64_t quick{block->order - kPoolLeastOrder};
    if (quick < kSendPoolQuickOrders) {
      block->chain = reinterpret_cast<PoolBlock *>(pool->quick[quick]);
      pool->quick[quick] = reinterpret_cast<uint64_t>(block);
    } else {
      PoolFree(pool, block);
    }
    block = chain;
  }
}

// A block of the quick list of `order`, or null.
PoolBlock *TakeQuick(SendPool *pool, uint64_t order) {
  uint64_t quick{order - kPoolLeastOrder};
  if (quick >= kSendPoolQuickOrders || !pool->quick[quick]) {
    return nullptr;
  }
  auto *block{reinterpret_cast<PoolBlock *>(pool->quick[quick])};
  pool->quick[quick] = reinterpret_cast<uint64_t>(block->chain);
  block->chain = nullptr;
  return block;
}

// Every block of the quick lists back to the free lists, joined with their
// buddies: whether there were any.
bool FlushQuick(SendPool *pool) {
  bool any{false};
  for (uint64_t quick{0}; quick < kSendPoolQuickOrders; ++quick) {
    for (auto *block{reinterpret_cast<PoolBlock *>(pool->quick[quick])};
        block;) {
      PoolBlock *chain{block->chain};
      PoolFree(pool, block);
      block = chain;
      any = true;
    }
    pool->quick[quick] = 0;
  }
  return any;
}

// Only the pool's GPU takes its lock, so the device's scope does.
void LockPool(SendPool *pool) {
  for (;;) {
    uint64_t unlocked{0};
    if (__scoped_atomic_compare_exchange_n(&pool->lock, &unlocked, 1, false,
            __ATOMIC_ACQUIRE, __ATOMIC_RELAXED, kDevice)) {
      return;
    }
    __builtin_amdgcn_s_sleep(2);
  }
}

void UnlockPool(SendPool *pool) {
  __scoped_atomic_store_n(&pool->lock, 0, __ATOMIC_RELEASE, kDevice);
}

// Frees the copies that receivers have put on the GPU's return ring: with
// the pool's lock held, so one sender reads the ring at a time, and keeps
// its head in the pool. Every GPU's pool has the same bytes, so the ring's
// slots need no load. Whether it freed any.
bool TakeReturns(SendPool *pool, ReturnRing *ring) {
  uint64_t slots{merkurius::runtime::ReturnRingSlots(
      __atomic_load_n(&sendPoolBytes, __ATOMIC_RELAXED))};
  bool any{false};
  for (uint64_t head{pool->returnHead};; ++head) {
    ReturnRingSlot &slot{RingSlots(ring)[head % slots]};
    if (__scoped_atomic_load_n(&slot.sequence, __ATOMIC_RELAXED, kSystem) !=
        head + 1) {
      pool->returnHead = head;
      return any;
    }
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, kSystem);
    uint64_t address{
        __scoped_atomic_load_n(&slot.address, __ATOMIC_RELAXED, kSystem)};
    __scoped_atomic_store_n(
        &slot.sequence, head + slots, __ATOMIC_RELEASE, kSystem);
    FreeCopy(pool, reinterpret_cast<PoolBlock *>(address));
    any = true;
  }
}

// A block of the pool with `bytes` after its header: the last freed of its
// order on the quick list, or else, after taking back what receivers have
// returned, from the quick list again or the free lists, and only then the
// quick lists joined back into the free lists. The return ring is read only
// when the quick list is empty: each look costs a load at the system's
// scope, and an acquire there for each copy taken. If the pool has nothing
// for it even then, the sender waits for receivers to return copies: its
// messages are in flight, and none goes through the host instead, which
// would break their order. A message larger than the pool can hold ends the
// program.
PoolBlock *PoolAllocate(uint64_t bytes) {
  SendPool *pool{__atomic_load_n(&sendPool, __ATOMIC_RELAXED)};
  uint64_t need{bytes + sizeof(PoolBlock)};
  uint64_t order{
      64 - static_cast<uint64_t>(__builtin_clzll(need - 1))};
  order = order < kPoolLeastOrder ? kPoolLeastOrder : order;
  for (;;) {
    LockPool(pool);
    if (!pool->ready) {
      ReadyPool(pool, __atomic_load_n(&sendPoolBytes, __ATOMIC_RELAXED));
    }
    if (order >= kSendPoolOrders || (uint64_t{1} << order) > pool->dataBytes) {
      UnlockPool(pool);
      FailWith(2,
          "a GPU process sent a message of %d bytes to another GPU, more "
          "than its GPU's send pool of %d bytes can hold "
          "(MERK_GPU_SEND_POOL_BYTES)",
          "", static_cast<int64_t>(bytes),
          static_cast<int64_t>(
              __atomic_load_n(&sendPoolBytes, __ATOMIC_RELAXED)));
    }
    PoolBlock *block{TakeQuick(pool, order)};
    if (!block &&
        TakeReturns(pool, __atomic_load_n(&returnRing, __ATOMIC_RELAXED))) {
      block = TakeQuick(pool, order);
    }
    for (bool flushed{false}; !block;) {
      uint64_t found{order};
      while (found < kSendPoolOrders && !pool->free[found]) {
        ++found;
      }
      if (found < kSendPoolOrders) {
        auto *free{reinterpret_cast<FreePoolBlock *>(pool->free[found])};
        UnlinkFree(pool, free, found);
        uint64_t offset{reinterpret_cast<uint64_t>(free) - pool->data};
        while (found > order) {
          --found;
          PushFree(pool, offset + (uint64_t{1} << found), found);
        }
        block = reinterpret_cast<PoolBlock *>(free);
        block->order = order;
        block->chain = nullptr;
      } else if (flushed || !FlushQuick(pool)) {
        break;
      } else {
        flushed = true;
      }
    }
    UnlockPool(pool);
    if (block) {
      return block;
    }
    __builtin_amdgcn_s_sleep(64);
  }
}

// Frees a copy that no one will receive, sent to a process that had ended.
void DiscardCopy(PoolBlock *copy) {
  if (copy) {
    CountPeer(&PlaceTable::peerCopies, -1);
    SendPool *pool{__atomic_load_n(&sendPool, __ATOMIC_RELAXED)};
    LockPool(pool);
    FreeCopy(pool, copy);
    UnlockPool(pool);
  }
}

// Where a copy of a term for another GPU goes: blocks of the send pool,
// chained to the first, from which its cells are cut. The receiver's code
// is of another image, as another GPU loads its own.
constexpr uint64_t kPoolChunkBytes{4096 - sizeof(PoolBlock)};

// A term's copy for a receiver on another node of the machine holds the
// addresses of its cells as that node maps this GPU's send pool, `delta`
// away (Route; copy.h, Seen), so that the receiver reads it as it reads a
// copy from its own node, and the sender, which only frees the copy's
// blocks, never reads it.
struct PoolMemory {
  static constexpr bool kOtherImage{true};
  PoolBlock *first{nullptr};
  char *next{nullptr};
  char *limit{nullptr};
  uint64_t delta{0};
  uint64_t Seen(uint64_t address) const { return address + delta; }
  void *Allocate(uint64_t bytes) {
    bytes = (bytes + 7) & ~uint64_t{7};
    if (static_cast<uint64_t>(limit - next) < bytes) {
      PoolBlock *block{
          PoolAllocate(bytes > kPoolChunkBytes ? bytes : kPoolChunkBytes)};
      if (first) {
        block->chain = first->chain;
        first->chain = block;
      } else {
        first = block;
      }
      next = reinterpret_cast<char *>(block + 1);
      limit = reinterpret_cast<char *>(block) + (uint64_t{1} << block->order);
    }
    void *cell{next};
    next += bytes;
    return cell;
  }
  [[gnu::always_inline]] void CheckStack() { CheckCopyStack(); }
  [[noreturn]] void Fail(const char *message, const char *detail) {
    CopyFailed(message, detail);
  }
};

// A message as a peer queue's slot holds it: the message, and the block of
// the send pool that holds its copy, or null; or for a small array,
// kPeerInline and the array, whose words go in the slot (PutPeer).
// `translated` says that `message` is already the receiver's address of the
// copy, as a term's is (PoolMemory).
struct PeerCopy {
  uint64_t message;
  PoolBlock *copy;
  const uint64_t *words{nullptr};
  bool translated{false};
};

// From how many bytes an array goes into the send pool, and out of it, by
// the copy engine (rpcPeerDmaBytes), asked once; 0 before. And whether a
// process's worker teams copy it instead when they would (BulkControl).
uint64_t peerDmaBytes{0};
bool peerWorkersFirst{false};

uint64_t PeerDmaBytes() {
  uint64_t bytes{__atomic_load_n(&peerDmaBytes, __ATOMIC_RELAXED)};
  if (bytes == 0) {
    bool workers{false};
    rpc::Client::Port port{__llvm_rpc_client.open<rpcPeerDmaBytes>()};
    port.send([](rpc::Buffer *buffer, uint32_t) {
      buffer->data[0] = static_cast<uint64_t>(__builtin_amdgcn_wavefrontsize());
    });
    port.recv([&](rpc::Buffer *buffer, uint32_t) {
      bytes = buffer->data[0];
      workers = buffer->data[1] != 0;
    });
    __atomic_store_n(&peerWorkersFirst, workers, __ATOMIC_RELAXED);
    __atomic_store_n(&peerDmaBytes, bytes, __ATOMIC_RELAXED);
  }
  return bytes;
}

// Whether an array of `words` words goes into the send pool or out of it by
// the copy engine: from PeerDmaBytes up, unless the process's worker teams
// would copy it (step 6, worker teams first).
bool PeerByEngine(uint64_t words) {
  if (sizeof(uint64_t) * words < PeerDmaBytes()) {
    return false;
  }
  return !(__atomic_load_n(&peerWorkersFirst, __ATOMIC_RELAXED) &&
      BulkControl(words));
}

// Copies `bytes` from `from` to `to`, in this device's memory, by the copy
// engine that the host drives (rpcCopyPeer): `from` is in this device's
// memory if `returns` is 0, and otherwise in the send pool of the GPU whose
// return ring it is. What this device wrote to `from` is written back
// first, and what the copy wrote is seen after.
void CopyByEngine(void *to, const void *from, uint64_t bytes, uint64_t returns) {
  __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
  uint64_t made{0};
  rpc::Client::Port port{__llvm_rpc_client.open<rpcCopyPeer>()};
  port.send([&](rpc::Buffer *buffer, uint32_t) {
    buffer->data[0] = reinterpret_cast<uint64_t>(to);
    buffer->data[1] = reinterpret_cast<uint64_t>(from);
    buffer->data[2] = bytes;
    buffer->data[3] = static_cast<uint64_t>(DeviceNumber());
    buffer->data[4] = returns;
  });
  port.recv([&](rpc::Buffer *buffer, uint32_t) { made = buffer->data[0]; });
  if (!made) {
    Fail(2, "could not copy an array between GPUs by the copy engine");
  }
  // The host's copy was done before it answered.
  __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
}

// The sender's copy in its GPU's send pool; from PeerDmaBytes up, the copy
// engine makes it, as one wave copies far below what the GPU's memory
// gives (docs/INPROGRESS.md, Direct sends between the GPUs of a node,
// step 6).
PeerCopy ArrayToPool(const uint64_t *array) {
  uint64_t words{ArrayWords(array)};
  if (words <= kPeerInlineWords) {
    return {kPeerInline, nullptr, array};
  }
  uint64_t bytes{sizeof(uint64_t) * words};
  PoolBlock *block{PoolAllocate(bytes)};
  auto *copy{reinterpret_cast<uint64_t *>(block + 1)};
  if (PeerByEngine(words)) {
    CopyByEngine(copy, array, bytes, 0);
  } else {
    CopyWords(copy, array, words);
  }
  return {reinterpret_cast<uint64_t>(copy), block};
}

// A term's copy, with its addresses as the receiver sees them, `delta` from
// the sender's (PoolMemory).
PeerCopy TermToPool(uint64_t message, const void *typeInfo, uint64_t delta) {
  PoolMemory memory;
  memory.delta = delta;
  uint64_t copy{merkurius::runtime::CopyTyped(message,
      merkurius::runtime::Resolve(reinterpret_cast<uint64_t>(typeInfo), nullptr),
      memory)};
  return {copy, memory.first, nullptr, true};
}

// Counts a sender into the peer queue if the process it wants runs there:
// 1; 0 if that process has ended; -1 if it has not yet started. One remote
// add on the queue's state, which says which process runs (place.h,
// PeerQueue); relaxed, as the closing receiver's clear of the same word
// reads every count before it.
int EnterPeerQueue(PeerQueue *queue, uint64_t incarnation) {
  uint64_t state{
      __scoped_atomic_fetch_add(&queue->state, 1, __ATOMIC_RELAXED, kSystem)};
  uint64_t running{state >> merkurius::runtime::kPeerQueueOpenBit};
  if (running == (incarnation << 1 | 1)) {
    return 1;
  }
  __scoped_atomic_fetch_add(
      &queue->state, ~uint64_t{0}, __ATOMIC_RELAXED, kSystem);
  return (running >> 1) < incarnation ? -1 : 0;
}

// The release before a sender's store or add that a receiver on another GPU
// acquires. A message with a copy in the sender's send pool needs it at
// system scope, which writes the copy back from the sender's L2 before the
// receiver reads it across the link. An inline message needs only the
// device's scope: every word of it, and of its slot, goes by stores into
// the receiver's fine-grained memory, which the sender's L2 does not hold,
// so once the stores are done (the wait both scopes make) the receiver
// sees them. On gfx90a the system scope adds buffer_wbl2, which writes back
// all the L2's dirty lines: about 2 us a message while a place's other
// processes write (docs/EXPERIMENTS.md, H1 and H2). The store or add that
// follows stays at system scope.
void PeerRelease(bool inlinePut) {
  if (inlinePut) {
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, kDevice);
  } else {
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, kSystem);
  }
}

// The sender is done with the peer queue: its put before the closing
// receiver's drain. The count goes down by an add of -1, as a subtract
// has no atomic operation over PCIe, between GPUs without a link (see
// FlushReturns). After an inline put, the release is at the device's
// scope, as PutPeer's is (PeerRelease).
void LeavePeerQueue(PeerQueue *queue, bool inlinePut) {
  PeerRelease(inlinePut);
  __scoped_atomic_fetch_add(
      &queue->state, ~uint64_t{0}, __ATOMIC_RELAXED, kSystem);
}

// Holds the GPU's hop to another node of the machine, while this kernel
// touches that node's memory: true, or false if the host has closed it, as
// this node or that one is about to exit (place.h, HopTable). The add is
// at system scope, so the host's copy engine reads it from memory; the
// fence at the device's scope waits for it before the load of `closed`, so
// that either the host's read of `inflight` sees the add, or this load sees
// the host's `closed`, which it wrote before that read.
bool EnterHop(uint64_t hop) {
  HopTable *table{__atomic_load_n(&hopTable, __ATOMIC_RELAXED)};
  __scoped_atomic_fetch_add(
      &table->inflight[hop], 1, __ATOMIC_RELAXED, kSystem);
  __scoped_atomic_thread_fence(__ATOMIC_SEQ_CST, kDevice);
  if (__scoped_atomic_load_n(&table->closed[hop], __ATOMIC_RELAXED, kSystem) ==
      0) {
    return true;
  }
  __scoped_atomic_fetch_add(
      &table->inflight[hop], ~uint64_t{0}, __ATOMIC_RELAXED, kSystem);
  return false;
}

// Whether the host has closed the hop that this kernel holds: a sender
// waiting on the other node's queue looks, so that it never waits for a
// node that is going.
bool HopClosed(uint64_t hop) {
  HopTable *table{__atomic_load_n(&hopTable, __ATOMIC_RELAXED)};
  return __scoped_atomic_load_n(
             &table->closed[hop], __ATOMIC_RELAXED, kSystem) != 0;
}

// Lets the hop go: what this kernel wrote into the other node's memory is
// done before the host can see the count fall. An add of -1, as in
// FlushReturns.
void LeaveHop(uint64_t hop) {
  HopTable *table{__atomic_load_n(&hopTable, __ATOMIC_RELAXED)};
  __scoped_atomic_thread_fence(__ATOMIC_RELEASE, kSystem);
  __scoped_atomic_fetch_add(
      &table->inflight[hop], ~uint64_t{0}, __ATOMIC_RELAXED, kSystem);
}

// Puts a message in the peer queue at the next position, waiting while its
// slot still holds the message of a lap before. The release (PeerRelease)
// writes the sender's copy back from its L2, if it has one, before the
// receiver sees the slot. The sender writes the slot only once it has seen
// it free, which the receiver frees after it has read it. A small array's
// words go in the slot, across the link, as stores that do not wait for
// each other. On a route to another node, the message's address and the
// return ring are written as the receiver maps them (Route), and a sender
// that waits for its slot gives up if its hop closes: false, and the
// position stays unfilled, as the node at its other end is about to exit.
bool PutPeer(PeerQueue *queue, const PeerCopy &peerCopy, const Route *route) {
  uint64_t message{peerCopy.message};
  PoolBlock *copy{peerCopy.copy};
  uint64_t position{
      __scoped_atomic_fetch_add(&queue->tail, 1, __ATOMIC_RELAXED, kSystem)};
  PeerQueueSlot &slot{queue->slots[position % kPeerQueueSlots]};
  for (uint32_t look{1};
      __scoped_atomic_load_n(&slot.sequence, __ATOMIC_RELAXED, kSystem) !=
      position;
      ++look) {
    if (route->hop && look % 64 == 0 && HopClosed(route->hop)) {
      return false;
    }
    __builtin_amdgcn_s_sleep(8);
  }
  if (const uint64_t *words{peerCopy.words}) {
    uint64_t count{ArrayWords(words)};
    for (uint64_t i{0}; i < count; ++i) {
      __scoped_atomic_store_n(
          &slot.words[i], words[i], __ATOMIC_RELAXED, kSystem);
    }
  }
  uint64_t returnTo{0};
  if (copy) {
    if (!peerCopy.translated) {
      message += route->delta;
    }
    returnTo = route->returnTo
        ? route->returnTo
        : reinterpret_cast<uint64_t>(
              __atomic_load_n(&returnRing, __ATOMIC_RELAXED));
  }
  __scoped_atomic_store_n(&slot.message, message, __ATOMIC_RELAXED, kSystem);
  __scoped_atomic_store_n(&slot.copy, reinterpret_cast<uint64_t>(copy),
      __ATOMIC_RELAXED, kSystem);
  __scoped_atomic_store_n(&slot.returnTo, returnTo, __ATOMIC_RELAXED, kSystem);
  // Every message says its node, so that the receiver drops any from a node
  // it has fenced, words and small arrays as well (DirectReceive).
  __scoped_atomic_store_n(&slot.from, route->from, __ATOMIC_RELAXED, kSystem);
  PeerRelease(copy == nullptr);
  __scoped_atomic_store_n(
      &slot.sequence, position + 1, __ATOMIC_RELAXED, kSystem);
  return true;
}

// Sends to the process of a peer route. A message to a process that has
// ended goes nowhere, and its copy back into the pool. On a route to another
// node, the sender holds its hop throughout (EnterHop); a message on a hop
// that has closed goes nowhere too, as one to a lost node does. Copies to
// another node are not counted (PlaceTable's `peerCopies`): its receiver
// counts in its own node's tables.
template <typename MakePeer>
void PeerSend(Route *route, MakePeer makePeer) {
  PeerQueue *queue{route->peer};
  PeerCopy copy{makePeer(route->delta)};
  uint64_t hop{route->hop};
  if (copy.copy && !hop) {
    CountPeer(&PlaceTable::peerCopies, 1);
  }
  auto discard{[&]() {
    if (hop) {
      CountPeer(&PlaceTable::peerCopies, 1);
    }
    DiscardCopy(copy.copy);
  }};
  if (hop && !EnterHop(hop)) {
    discard();
    return;
  }
  for (uint32_t look{1};; ++look) {
    int entered{EnterPeerQueue(queue, route->incarnation)};
    if (entered > 0) {
      break;
    }
    if (entered == 0 || (hop && look % 64 == 0 && HopClosed(hop))) {
      if (hop) {
        LeaveHop(hop);
      }
      discard();
      return;
    }
    __builtin_amdgcn_s_sleep(8);
  }
  if (!PutPeer(queue, copy, route)) {
    LeavePeerQueue(queue, true);
    LeaveHop(hop);
    discard();
    return;
  }
  LeavePeerQueue(queue, copy.copy == nullptr);
  if (hop) {
    if (copy.copy) {
      __scoped_atomic_fetch_add(
          &__atomic_load_n(&hopTable, __ATOMIC_RELAXED)->remoteSent, 1,
          __ATOMIC_RELAXED, kSystem);
    }
    LeaveHop(hop);
  }
  CountPeer(&PlaceTable::peerSends, 1);
}

// Puts the copy on the return ring (ReturnCopy).
void ReturnCopyTo(ReturnRing *ring, uint64_t copy) {
  uint64_t slots{merkurius::runtime::ReturnRingSlots(
      __atomic_load_n(&sendPoolBytes, __ATOMIC_RELAXED))};
  uint64_t position{
      __scoped_atomic_fetch_add(&ring->tail, 1, __ATOMIC_RELAXED, kSystem)};
  ReturnRingSlot &slot{RingSlots(ring)[position % slots]};
  while (__scoped_atomic_load_n(&slot.sequence, __ATOMIC_RELAXED, kSystem) !=
      position) {
    __builtin_amdgcn_s_sleep(8);
  }
  __scoped_atomic_store_n(&slot.address, copy, __ATOMIC_RELAXED, kSystem);
  __scoped_atomic_store_n(
      &slot.sequence, position + 1, __ATOMIC_RELEASE, kSystem);
}

// Puts a copy that a receiver is done with on its GPU's return ring. The
// ring has a slot for each block its pool can hold, so it is never full;
// every GPU's pool has the same bytes, so the receiver's own says how many.
// The release orders the receiver's loads of the copy before the sender
// can free it. A copy from another node was not counted (PeerSend), and its
// receiver holds the hop to that node.
void ReturnCopy(ReturnRing *ring, uint64_t copy, uint64_t from) {
  if (!from) {
    CountPeer(&PlaceTable::peerCopies, -1);
  }
  ReturnCopyTo(ring, copy);
  // Counted for the sender's node, which waits for it before it exits
  // (HopTable's `remoteSent`).
  if (from) {
    __scoped_atomic_fetch_add(
        &ring->remoteReturns, 1, __ATOMIC_RELAXED, kSystem);
  }
}

// A process returns the small copies it has received in batches (Arena,
// returns): each return costs a remote add on the ring's tail, a remote
// load of the slot and a release at the system's scope, some 3 us from one
// lane, which a batch pays about once (docs/INPROGRESS.md, The cost of a
// message). It holds at most kReturnBatch copies, of one ring, of at most
// kReturnHeldBytes of the sender's pool, and returns them once it holds
// as many, or another ring's copy comes, or before it might wait: as a
// poll finds nothing, as it sends, as a receive goes through the host, and
// as it ends. A process that computes long after a receive keeps them
// that long; the bound keeps what it holds of a pool of 64 MiB small.
constexpr uint64_t kReturnHeldBytes{uint64_t{32} << 10};

void FlushReturns() {
  constexpr uint64_t kBatch{merkurius::runtime::kReturnBatch};
  if (!holdsReturns[__gpu_thread_id_x() / __gpu_num_lanes()]) {
    return;
  }
  holdsReturns[__gpu_thread_id_x() / __gpu_num_lanes()] = 0;
  Arena *arena{CurrentArena()};
  uint64_t count{arena->returnCount};
  auto *ring{reinterpret_cast<ReturnRing *>(arena->returnRing)};
  uint64_t hop{arena->returnHop};
  arena->returnCount = 0;
  arena->returnBytes = 0;
  // Copies from another node go back while the process holds the hop
  // there; once it has closed, that node is exiting, and they are dropped
  // with its pool.
  if (hop && !EnterHop(hop)) {
    return;
  }
  // A process that sends after each receive, as a relay does, holds one.
  if (count == 1) {
    ReturnCopy(ring, arena->returns[0], hop);
    if (hop) {
      LeaveHop(hop);
    }
    return;
  }
  uint64_t slots{merkurius::runtime::ReturnRingSlots(
      __atomic_load_n(&sendPoolBytes, __ATOMIC_RELAXED))};
  // The loops run over the whole batch, unrolled, so that the copies and
  // the slots' sequences stay in registers and their loads go out together,
  // one round trip for all, rather than one each; a slot past the batch is
  // only read.
  uint64_t copies[kBatch];
#pragma unroll
  for (uint64_t i{0}; i < kBatch; ++i) {
    copies[i] = arena->returns[i];
  }
  uint64_t position{
      __scoped_atomic_fetch_add(&ring->tail, count, __ATOMIC_RELAXED, kSystem)};
  // One division for the batch: a 64-bit one is a long sequence on the GPU.
  uint64_t first{position % slots};
  ReturnRingSlot *batch[kBatch];
#pragma unroll
  for (uint64_t i{0}; i < kBatch; ++i) {
    uint64_t index{first + i};
    batch[i] = &RingSlots(ring)[index < slots ? index : index - slots];
  }
  uint64_t sequences[kBatch];
#pragma unroll
  for (uint64_t i{0}; i < kBatch; ++i) {
    sequences[i] =
        __scoped_atomic_load_n(&batch[i]->sequence, __ATOMIC_RELAXED, kSystem);
  }
#pragma unroll
  for (uint64_t i{0}; i < kBatch; ++i) {
    if (i < count) {
      ReturnRingSlot &slot{*batch[i]};
      while (sequences[i] != position + i) {
        __builtin_amdgcn_s_sleep(8);
        sequences[i] =
            __scoped_atomic_load_n(&slot.sequence, __ATOMIC_RELAXED, kSystem);
      }
      __scoped_atomic_store_n(
          &slot.address, copies[i], __ATOMIC_RELAXED, kSystem);
    }
  }
  // Orders the receiver's loads of the copies, and the addresses, before
  // the slots fill.
  __scoped_atomic_thread_fence(__ATOMIC_RELEASE, kSystem);
#pragma unroll
  for (uint64_t i{0}; i < kBatch; ++i) {
    if (i < count) {
      __scoped_atomic_store_n(&batch[i]->sequence, position + i + 1,
          __ATOMIC_RELAXED, kSystem);
    }
  }
  if (hop) {
    __scoped_atomic_fetch_add(
        &ring->remoteReturns, count, __ATOMIC_RELAXED, kSystem);
    LeaveHop(hop);
    return;
  }
  // One add of -1 a copy, not one of -count: the compiler makes adding a
  // negative variable an atomic subtract, which PCIe has no operation for,
  // and the table is in host memory, where the subtract was lost.
  for (uint64_t i{0}; i < count; ++i) {
    CountPeer(&PlaceTable::peerCopies, -1);
  }
}

// Holds the copy of an array of `bytes` to return to `ring` with the
// process's batch, or returns it now if it is large. `from` is the hop to
// the copy's node, or 0 for this node's (PeerQueueSlot), which the caller
// holds; a batch is of one ring, so of one hop.
void HoldReturn(ReturnRing *ring, uint64_t copy, uint64_t bytes,
    uint64_t from) {
  uint64_t need{bytes + 2 * sizeof(uint64_t)};
  uint64_t block{need <= kSendPoolBlock
          ? kSendPoolBlock
          : uint64_t{1} << (64 - __builtin_clzll(need - 1))};
  if (block > kReturnHeldBytes) {
    ReturnCopy(ring, copy, from);
    return;
  }
  Arena *arena{CurrentArena()};
  if (arena->returnCount &&
      (arena->returnRing != reinterpret_cast<uint64_t>(ring) ||
          arena->returnBytes + block > kReturnHeldBytes)) {
    FlushReturns();
  }
  arena->returnRing = reinterpret_cast<uint64_t>(ring);
  arena->returnHop = from;
  arena->returns[arena->returnCount++] = copy;
  holdsReturns[__gpu_thread_id_x() / __gpu_num_lanes()] = 1;
  arena->returnBytes += block;
  if (arena->returnCount == merkurius::runtime::kReturnBatch) {
    FlushReturns();
  }
}

// One look at the process's peer queue: whether the message of the next
// position has arrived, which it takes, with the copy to return and where.
// The slot stays the receiver's until it frees it (FreePeerSlot), so that
// a small array's words can be read out of it first.
//
// The poll is a relaxed load. A message there costs an acquire at the
// device's scope, which orders the reads of the slot after it: the
// sender's writes into this GPU's memory go through this GPU's L2, and are
// seen so (Results of the experiments, 1). Only a message with a copy in
// the sender's send pool, which the receiver reads across the link, costs
// an acquire at system scope, which drops stale lines of peer memory from
// the L2 (ibid., 1 and 3); on gfx90a that drops all of the L2, and the
// receiver's next loads of its own memory, its arena's for the array it
// makes, each went to memory (docs/INPROGRESS.md, The cost of a message).
PeerQueueSlot *TakePeer(PeerQueue *queue, uint64_t *message, uint64_t *copy,
    uint64_t *returnTo, uint64_t *from) {
  uint64_t head{peerHeads[__gpu_thread_id_x() / __gpu_num_lanes()]};
  PeerQueueSlot &slot{queue->slots[head % kPeerQueueSlots]};
  if (__scoped_atomic_load_n(&slot.sequence, __ATOMIC_RELAXED, kSystem) !=
      head + 1) {
    return nullptr;
  }
  __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, kDevice);
  *message = __scoped_atomic_load_n(&slot.message, __ATOMIC_RELAXED, kSystem);
  *copy = __scoped_atomic_load_n(&slot.copy, __ATOMIC_RELAXED, kSystem);
  *returnTo =
      __scoped_atomic_load_n(&slot.returnTo, __ATOMIC_RELAXED, kSystem);
  *from = __scoped_atomic_load_n(&slot.from, __ATOMIC_RELAXED, kSystem);
  if (*copy) {
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, kSystem);
  }
  return &slot;
}

// Gives the slot that TakePeer took back to the senders. The release orders
// the receiver's reads of it before a sender's next writes; at the device's
// scope, as the receiver wrote nothing a sender reads, and the slot is in
// this GPU's memory, whose L2 the sender's reads go through.
void FreePeerSlot(PeerQueue *queue, PeerQueueSlot *slot) {
  uint64_t head{peerHeads[__gpu_thread_id_x() / __gpu_num_lanes()]};
  __scoped_atomic_store_n(&slot->sequence, head + kPeerQueueSlots,
      __ATOMIC_RELEASE, kDevice);
  peerHeads[__gpu_thread_id_x() / __gpu_num_lanes()] = head + 1;
  __scoped_atomic_store_n(&queue->head, head + 1, __ATOMIC_RELAXED, kDevice);
}

// The message from a peer queue as the receiver gets it, copied into its
// own memory, and the sender's copy returned: an array as the host's ring
// gives one (TakeArrayFromHost), from the slot if it is small, a term by
// its type_info into the arena.
//
// A message from another node with a copy in its send pool is read and
// returned while the receiver holds its hop (`hop`, the slot's `from`),
// which the caller has entered.
uint64_t DeliverPeer(uint64_t kind, uint64_t message, uint64_t copy,
    uint64_t returnTo, uint64_t hop, const void *typeInfo,
    const PeerQueueSlot *slot) {
  uint64_t result{message};
  if (kind == kRingOfArrays) {
    auto *from{message == kPeerInline
            ? slot->words
            : reinterpret_cast<const uint64_t *>(message)};
    uint64_t words{ArrayWords(from)};
    uint64_t bytes{sizeof(uint64_t) * words};
    auto *array{static_cast<uint64_t *>(merk_device_alloc(bytes))};
    // From PeerDmaBytes up, the copy engine pulls it, as one wave loads
    // across the link at under 1 GB/s, unless the process's worker teams
    // do (step 6). The acquire at system scope that took the message
    // dropped the L2's lines of the pool, and the workers' barrier their
    // L1s'.
    if (PeerByEngine(words)) {
      CopyByEngine(array, from, bytes, returnTo);
    } else {
      CopyWords(array, from, words);
    }
    result = reinterpret_cast<uint64_t>(array);
    if (copy) {
      HoldReturn(reinterpret_cast<ReturnRing *>(returnTo), copy, bytes, hop);
      return result;
    }
  } else if (kind == kRingOfTerms) {
    ArenaMemory memory;
    result = merkurius::runtime::CopyTyped(message,
        merkurius::runtime::Resolve(
            reinterpret_cast<uint64_t>(typeInfo), nullptr),
        memory);
  }
  if (copy) {
    ReturnCopy(reinterpret_cast<ReturnRing *>(returnTo), copy, hop);
  }
  return result;
}

// As the process of the slot starts: its peer queue opens, for its
// incarnation, if the kernel has peer queues. The queue is not cleared:
// the last process of the slot, of this kernel or an earlier one, left it
// empty as it closed.
PeerQueue *OpenPeerQueue(PlaceTable *table, PlaceSlot *slot, uint64_t wave) {
  uint64_t queues{__scoped_atomic_load_n(
      &table->peerQueues, __ATOMIC_RELAXED, kSystem)};
  if (!queues) {
    return nullptr;
  }
  auto *queue{reinterpret_cast<PeerQueue *>(queues) + wave};
  peerHeads[__gpu_thread_id_x() / __gpu_num_lanes()] =
      __scoped_atomic_load_n(&queue->head, __ATOMIC_RELAXED, kDevice);
  uint64_t incarnation{
      __scoped_atomic_load_n(&slot->incarnation, __ATOMIC_RELAXED, kSystem)};
  // Stale senders may be counted in, for as long as they take to see the
  // state and leave: their count stays.
  uint64_t open{(incarnation << 1 | 1)
      << merkurius::runtime::kPeerQueueOpenBit};
  uint64_t state{
      __scoped_atomic_load_n(&queue->state, __ATOMIC_RELAXED, kSystem)};
  while (!__scoped_atomic_compare_exchange_n(&queue->state, &state,
      open | (state & merkurius::runtime::kPeerQueueSenders), false,
      __ATOMIC_RELEASE, __ATOMIC_RELAXED, kSystem)) {
  }
  return queue;
}

// As the process ends: its peer queue closes, and what it holds goes back
// to the senders' pools, while senders in flight finish, as a full slot
// makes one wait for the receiver, and once they have.
void ClosePeerQueue(PeerQueue *queue) {
  __scoped_atomic_fetch_and(&queue->state,
      ~merkurius::runtime::kPeerQueueOpen, __ATOMIC_RELAXED, kSystem);
  auto drain{[&]() {
    uint64_t message{0};
    uint64_t copy{0};
    uint64_t returnTo{0};
    uint64_t from{0};
    while (PeerQueueSlot *slot{
        TakePeer(queue, &message, &copy, &returnTo, &from)}) {
      FreePeerSlot(queue, slot);
      if (copy && (!from || EnterHop(from))) {
        ReturnCopy(reinterpret_cast<ReturnRing *>(returnTo), copy, from);
        if (from) {
          LeaveHop(from);
        }
      }
    }
  }};
  for (;;) {
    drain();
    if ((__scoped_atomic_load_n(&queue->state, __ATOMIC_ACQUIRE, kSystem) &
            merkurius::runtime::kPeerQueueSenders) == 0) {
      break;
    }
    __builtin_amdgcn_s_sleep(1);
  }
  drain();
}

// How a send went: through the host, through the queue of a process of the
// kernel, or through a peer queue to another GPU.
enum class Sent { kHost, kLocal, kPeer };

// Sends through the queue of the mailbox's process if it is one of this
// kernel's, or its peer queue if it runs on another GPU that the host gave
// a route to, or else says to send through the host. `make` copies the
// message for the queue, and `makePeer` into the send pool for the peer
// queue, given the route's `delta` for a term's addresses (PoolMemory),
// before the sender counts itself in, so that a process that ends does not
// wait for a copy.
template <typename Make, typename MakePeer>
Sent DirectSend(
    const uint64_t *handle, uint64_t kind, Make make, MakePeer makePeer) {
  if (!InProcess()) {
    return Sent::kHost;
  }
  FlushReturns();
  Route *route{RouteOf(handle, kRouteToSend, kind)};
  ProcessQueue *queue{route->queue};
  if (!queue) {
    if (route->peer) {
      PeerSend(route, makePeer);
      return Sent::kPeer;
    }
    return Sent::kHost;
  }
  uint64_t message{make()};
  for (;;) {
    int entered{EnterQueue(queue, route->incarnation)};
    if (entered > 0) {
      break;
    }
    // A message to a mailbox that has closed goes nowhere.
    if (entered == 0) {
      Discard(kind, message);
      return Sent::kLocal;
    }
    // Its process is about to start: the host has set its slot running.
    __builtin_amdgcn_s_sleep(8);
  }
  __scoped_atomic_store_n(&queue->kind, kind, __ATOMIC_RELAXED, kDevice);
  Put(queue, message);
  __scoped_atomic_fetch_sub(&queue->senders, 1, __ATOMIC_RELEASE, kDevice);
  return Sent::kLocal;
}

bool DirectSendWord(const uint64_t *handle, uint64_t message) {
  return DirectSend(handle, kRingOfWords, [&]() { return message; },
             [&](uint64_t) { return PeerCopy{message, nullptr}; }) !=
      Sent::kHost;
}

// Takes the oldest message of the process's own mailbox from its queue or
// from the ring that the host fills, waiting until `milliseconds` pass, or
// forever if it is negative: 1 with the message, or 0; or -1 if the wave
// runs no process, or the mailbox is not its own, for a receive through the
// host alone. `fromHost` takes the ring's oldest message if it has one. The
// queue is looked at every poll, about a microsecond apart, and the ring
// every eighth, about as often as a receive through the host alone looks;
// when both have messages they take turns. The polls are counted across
// receives (Route::looks): each look at the ring reads host memory, a few
// microseconds, which a receive that finds its message in the queue at once
// should not pay every time. After a message from the ring, the next
// receive looks at the ring first, as a process that the host feeds would
// otherwise wait up to eight polls for each message. Once the host has closed the mailbox, a look
// at the ring finds it so, and the receive fails (ClosedMailbox).
template <bool Quiet, typename FromHost>
int DirectReceive(const uint64_t *handle, uint64_t kind, int64_t milliseconds,
    const void *typeInfo, uint64_t *message, FromHost fromHost) {
  if (!InProcess()) {
    return -1;
  }
  ProcessQueue *own{placeQueues[__gpu_thread_id_x() / __gpu_num_lanes()]};
  PeerQueue *peer{placePeerQueues[__gpu_thread_id_x() / __gpu_num_lanes()]};
  Route *route{RouteOf(handle, kRouteToReceive, 0)};
  if (!own || route->queue != own) {
    FlushReturns();
    return -1;
  }
  // One look at the peer queue, if the process has one.
  auto fromPeer{[&]() {
    uint64_t queued{0};
    uint64_t copy{0};
    uint64_t returnTo{0};
    uint64_t from{0};
    PeerQueueSlot *slot{
        peer ? TakePeer(peer, &queued, &copy, &returnTo, &from) : nullptr};
    if (!slot) {
      return false;
    }
    // A message from a node whose hop is closed is dropped: the node was
    // lost, and fenced, or is exiting, and its copy is not there to read.
    // A lost node whose host was only stopped may still run its kernels,
    // and send; its messages taken after the loss are dropped, as the
    // host drops a lost node's frames (docs/INPROGRESS.md, Direct sends
    // between the nodes of one machine, point 5). Only a copy is read while
    // the hop is held.
    bool holdsHop{copy && from};
    if (holdsHop ? !EnterHop(from) : from && HopClosed(from)) {
      FreePeerSlot(peer, slot);
      return false;
    }
    // Only a small array is read from the slot; the rest free it first.
    bool inSlot{kind == kRingOfArrays && queued == kPeerInline};
    if (!inSlot) {
      FreePeerSlot(peer, slot);
    }
    *message =
        DeliverPeer(kind, queued, copy, returnTo, from, typeInfo, slot);
    if (holdsHop) {
      LeaveHop(from);
    }
    if (inSlot) {
      FreePeerSlot(peer, slot);
    }
    route->hostFirst = 1;
    route->peerFirst = 0;
    return true;
  }};
  if (!route->entry) {
    route->entry = RingOf(handle, kind);
    if (!route->entry) {
      if constexpr (Quiet) {
        NoteClosed();
        return 0;
      }
      ClosedMailbox();
    }
  }
  RingEntry *&entry{route->entry};
  StopIfAsked(false);
  int64_t deadline{Deadline(milliseconds)};
  for (uint64_t look{route->looks};; ++look) {
    bool hostLook{look % 8 == 0};
    // A look at the ring finds it closed; one that comes after the queue
    // this poll needs its own check, which reads the same word.
    if (hostLook && !route->hostFirst &&
        __atomic_load_n(&entry->ring->tail, __ATOMIC_RELAXED) == kRingClosed) {
      if constexpr (Quiet) {
        NoteClosed();
        return 0;
      }
      ClosedMailbox();
    }
    if (hostLook && route->hostFirst && fromHost(entry, message)) {
      route->hostFirst = 0;
      route->looks = 0;
      return 1;
    }
    bool peerFirst{route->peerFirst != 0};
    if (peerFirst && fromPeer()) {
      route->looks = look + 1;
      return 1;
    }
    uint64_t queued{0};
    if (TakeQueued(own, &queued)) {
      *message = Deliver(kind, queued);
      route->hostFirst = 1;
      route->peerFirst = 1;
      route->looks = look + 1;
      return 1;
    }
    if (!peerFirst && fromPeer()) {
      route->looks = look + 1;
      return 1;
    }
    if (hostLook && !route->hostFirst && fromHost(entry, message)) {
      route->looks = 0;
      return 1;
    }
    // With the host's look, which reads host memory too.
    if (hostLook) {
      StopIfAsked(true);
    }
    FlushReturns();
    if (milliseconds >= 0 && Now() >= deadline) {
      route->looks = look + 1;
      return 0;
    }
    __builtin_amdgcn_s_sleep(16);
  }
}

// As a kernel starts, each wave whose slot the table has: its queue,
// empty, before its team counts itself started, so that no sender sees it
// unmade.
void MakeQueue(PlaceTable *table, uint64_t wave) {
  auto *queue{reinterpret_cast<ProcessQueue *>(__scoped_atomic_load_n(
                  &table->queues, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM)) +
      wave};
  queue->state = 0;
  queue->senders = 0;
  queue->kind = kRingOfWords;
  queue->tail = 0;
  queue->head = 0;
  for (uint64_t i{0}; i < kProcessQueueSlots; ++i) {
    queue->slots[i].sequence = i;
    queue->slots[i].message = 0;
    queue->spills[i] = 0;
    queue->taken[i] = 0;
    queue->takenLast[i] = 0;
  }
  __scoped_atomic_thread_fence(__ATOMIC_RELEASE, kDevice);
}

// As the process of the slot starts: its queue opens, for its incarnation.
ProcessQueue *OpenQueue(PlaceTable *table, PlaceSlot *slot, uint64_t wave) {
  auto *queue{reinterpret_cast<ProcessQueue *>(__scoped_atomic_load_n(
                  &table->queues, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM)) +
      wave};
  uint64_t incarnation{__scoped_atomic_load_n(
      &slot->incarnation, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM)};
  queueHeads[__gpu_thread_id_x() / __gpu_num_lanes()] =
      __scoped_atomic_load_n(&queue->head, __ATOMIC_RELAXED, kDevice);
  __scoped_atomic_store_n(
      &queue->state, incarnation << 1 | 1, __ATOMIC_SEQ_CST, kDevice);
  return queue;
}

// As the process ends: its queue closes, and once no sender is in flight,
// what it still holds goes. The next process of the slot finds it empty.
void CloseQueue(ProcessQueue *queue) {
  __scoped_atomic_fetch_and(
      &queue->state, ~uint64_t{1}, __ATOMIC_SEQ_CST, kDevice);
  while (
      __scoped_atomic_load_n(&queue->senders, __ATOMIC_SEQ_CST, kDevice) != 0) {
    __builtin_amdgcn_s_sleep(1);
  }
  uint64_t kind{
      __scoped_atomic_load_n(&queue->kind, __ATOMIC_RELAXED, kDevice)};
  for (uint64_t message{0}; TakeQueued(queue, &message);) {
    Discard(kind, message);
  }
}

} // namespace

namespace {

// The array, copied into host memory, which the host reads once the device
// has passed it the copy: not read by the host from the device's memory,
// whose lines the device's L2 cache may hold unwritten while it runs, which
// the device's fences do not write back.
// Temporary (docs/INPROGRESS.md, GPU processes without omp target, step 5,
// "Flat records"): one lane copies, a batch of words at a time (CopyWords),
// until messages travel as their bytes and a wave's lanes copy them
// together.
uint64_t *CopyToHost(const uint64_t *array, PinnedMemory &memory) {
  uint64_t words{ArrayWords(array)};
  auto *copy{
      static_cast<uint64_t *>(memory.Allocate(sizeof(uint64_t) * words))};
  CopyWords(copy, array, words);
  __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
  return copy;
}

} // namespace

// What a region gives for an output array: the array, if it is the given
// array numbered `number`, which is mapped back; or else, for -1, a copy on
// the host of one the device made, since the arena does not outlive the
// region.
extern "C" uint64_t *merk_device_give_array(uint64_t *array, int64_t number) {
  if (number >= 0) {
    return array;
  }
  PinnedMemory memory;
  uint64_t *pinned{CopyToHost(array, memory)};
  uint64_t *copy{nullptr};
  rpc::Client::Port port{__llvm_rpc_client.open<rpcGiveArray>()};
  port.send([&](rpc::Buffer *buffer, uint32_t) {
    buffer->data[0] = reinterpret_cast<uint64_t>(pinned);
    buffer->data[2] = reinterpret_cast<uint64_t>(memory.First());
  });
  port.recv([&](rpc::Buffer *buffer, uint32_t) {
    copy = reinterpret_cast<uint64_t *>(buffer->data[0]);
  });
  return copy;
}

// Sends an array of one-word elements, as merk_device_send sends a word:
// the device copies the array into host memory (CopyToHost), and the host
// sends that copy, as merk_device_send_term sends a term's, and returns
// once it has queued it. To a team mailbox, the array goes by its
// pointer (docs/INPROGRESS.md, Processes as teams, step 3): every team of
// the region can address it, in the arena or mapped for the region, and
// neither team can update it in place, since a send makes the sender's
// array shared and a receive gives a shared one.
namespace {
void SendArrayThroughHost(
    const uint64_t *handle, uint64_t key, const uint64_t *array);

template <bool kMoves>
void SendArray(const uint64_t *handle, uint64_t key, const uint64_t *array) {
  if (IsTeamHandle(handle)) {
    TeamBlockFromProcess();
    TeamSend(handle, reinterpret_cast<uint64_t>(array));
    return;
  }
  Sent sent{DirectSend(
      handle, kRingOfArrays,
      [&]() {
        return kMoves ? MovedArrayForQueue(array) : ArrayForQueue(array);
      },
      [&](uint64_t) { return ArrayToPool(array); })};
  if (sent == Sent::kLocal) {
    return;
  }
  if (sent == Sent::kHost) {
    SendArrayThroughHost(handle, key, array);
  }
  // Through the host or to another GPU, a moved array is copied, and goes
  // once it is.
  if (kMoves && Movable(array)) {
    merk_device_free(const_cast<uint64_t *>(array));
  }
}
} // namespace

extern "C" void merk_device_send_array(
    const uint64_t *handle, uint64_t key, const uint64_t *array) {
  SendArray<false>(handle, key, array);
}

// The same for a send that is the array's last use, which moves it
// (merk.foreign_call's `moves`): to a process of the kernel, the array's
// block itself goes, if it is one of its own (Movable).
extern "C" void merk_device_send_array_moving(
    const uint64_t *handle, uint64_t key, const uint64_t *array) {
  SendArray<true>(handle, key, array);
}

namespace {
void SendArrayThroughHost(
    const uint64_t *handle, uint64_t key, const uint64_t *array) {
  // A large array goes by the host's copy engine, from the device's memory
  // as the release writes it back, rather than by this lane across the bus.
  if (sizeof(uint64_t) * ArrayWords(array) >= DmaBytes()) {
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    rpc::Client::Port port{__llvm_rpc_client.open<rpcSendArrayFromDevice>()};
    port.send([&](rpc::Buffer *buffer, uint32_t) {
      for (int i{0}; i < 5; ++i) {
        buffer->data[i] = handle[i];
      }
      buffer->data[5] = key;
      buffer->data[6] = reinterpret_cast<uint64_t>(array);
      buffer->data[7] = static_cast<uint64_t>(DeviceNumber());
    });
    port.recv([](rpc::Buffer *, uint32_t) {});
    return;
  }
  PinnedMemory memory;
  uint64_t *copy{CopyToHost(array, memory)};
  rpc::Client::Port port{__llvm_rpc_client.open<rpcSendTerm>()};
  port.send([&](rpc::Buffer *buffer, uint32_t) {
    for (int i{0}; i < 5; ++i) {
      buffer->data[i] = handle[i];
    }
    buffer->data[5] = key;
    buffer->data[6] = reinterpret_cast<uint64_t>(copy);
    buffer->data[7] = reinterpret_cast<uint64_t>(memory.First());
  });
  port.recv([](rpc::Buffer *, uint32_t) {});
}
} // namespace

// Sends a message of any type that is not one word or an array of one-word
// elements (docs/INPROGRESS.md, GPU processes without omp target, step 4e):
// the device copies it by its type_info, `typeInfo`, into host memory, and
// the host sends that copy, as merk_device_send sends a word, and frees it.
// To a team mailbox, the message goes by its pointer, as an array does.
namespace {
void SendTermThroughHost(const uint64_t *handle, uint64_t key, uint64_t message,
    const void *typeInfo);

template <bool kMoves>
void SendTerm(const uint64_t *handle, uint64_t key, uint64_t message,
    const void *typeInfo) {
  if (IsTeamHandle(handle)) {
    TeamBlockFromProcess();
    TeamSend(handle, message);
    return;
  }
  uint64_t (*forQueue)(uint64_t, const void *){
      kMoves ? TermForQueue<MovingMemory> : TermForQueue<DetachedMemory>};
  Sent sent{DirectSend(
      handle, kRingOfTerms, [&]() { return forQueue(message, typeInfo); },
      [&](uint64_t delta) {
        if (!kMoves) {
          return TermToPool(message, typeInfo, delta);
        }
        // The moved arrays are copied from the group that they now are
        // in, which goes once they are, as through the host.
        auto *envelope{reinterpret_cast<uint64_t *>(
            TermForQueue<MovingMemory>(message, typeInfo))};
        PeerCopy copy{TermToPool(*envelope, typeInfo, delta)};
        FreeDetached(BlockOf(envelope)->leader);
        return copy;
      })};
  if (sent != Sent::kHost) {
    return;
  }
  if (!kMoves || !InProcess()) {
    SendTermThroughHost(handle, key, message, typeInfo);
    return;
  }
  // Through the host, the moved arrays are copied from the group that they
  // now are in, which goes once they are.
  auto *envelope{reinterpret_cast<uint64_t *>(
      TermForQueue<MovingMemory>(message, typeInfo))};
  SendTermThroughHost(handle, key, *envelope, typeInfo);
  FreeDetached(BlockOf(envelope)->leader);
}
} // namespace

extern "C" void merk_device_send_term(const uint64_t *handle, uint64_t key,
    uint64_t message, const void *typeInfo) {
  SendTerm<false>(handle, key, message, typeInfo);
}

// The same for a send that is the message's last use, which moves its
// arrays (merk.foreign_call's `moves`): to a process of the kernel, each
// array's block itself goes with the message, if it is one of its own
// (Movable).
extern "C" void merk_device_send_term_moving(const uint64_t *handle,
    uint64_t key, uint64_t message, const void *typeInfo) {
  SendTerm<true>(handle, key, message, typeInfo);
}

namespace {
void SendTermThroughHost(const uint64_t *handle, uint64_t key, uint64_t message,
    const void *typeInfo) {
  PinnedMemory memory;
  uint64_t copy{CopyTyped(
      message, Resolve(reinterpret_cast<uint64_t>(typeInfo), nullptr), memory)};
  // The host reads the copy once it has the buffer.
  __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
  rpc::Client::Port port{__llvm_rpc_client.open<rpcSendTerm>()};
  port.send([&](rpc::Buffer *buffer, uint32_t) {
    for (int i{0}; i < 5; ++i) {
      buffer->data[i] = handle[i];
    }
    buffer->data[5] = key;
    buffer->data[6] = copy;
    buffer->data[7] = reinterpret_cast<uint64_t>(memory.First());
  });
  port.recv([](rpc::Buffer *, uint32_t) {});
}
} // namespace

// As merk_device_receive, for a mailbox of messages of any other type: the
// ring says that a message is there, the host copies it into host memory
// that the device reads (rpcTakeTerm), and the device copies that into its
// arena by the message type's type_info, `typeInfo`, before it moves the
// ring's head, after which the host frees its copy. A mailbox that closed
// meanwhile has no message. From a team mailbox, the sender's message
// itself.
namespace {

// The oldest message of a mailbox of terms, which its ring, `entry`, has
// shown: copied by the host into host memory (rpcTakeTerm), and from there
// into the device's memory by its type_info; or false if the mailbox closed
// meanwhile.
bool TakeTermFromHost(const uint64_t *handle, RingEntry *entry,
    const void *typeInfo, uint64_t *message) {
  bool found{false};
  uint64_t copy{0};
  {
    rpc::Client::Port port{__llvm_rpc_client.open<rpcTakeTerm>()};
    port.send([&](rpc::Buffer *buffer, uint32_t) {
      for (int i{0}; i < 5; ++i) {
        buffer->data[i] = handle[i];
      }
    });
    port.recv([&](rpc::Buffer *buffer, uint32_t) {
      found = buffer->data[0] != 0;
      copy = buffer->data[1];
    });
  }
  if (!found) {
    return false;
  }
  // The host wrote the copy before it answered.
  __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
  ArenaMemory memory;
  *message = CopyTyped(
      copy, Resolve(reinterpret_cast<uint64_t>(typeInfo), nullptr), memory);
  Taken(entry);
  return true;
}

template <bool Quiet>
int ReceiveTerm(const uint64_t *handle, int64_t milliseconds,
    const void *typeInfo, uint64_t *message) {
  if (IsTeamHandle(handle)) {
    TeamBlockFromProcess();
    return TeamReceive(handle, milliseconds, message);
  }
  uint64_t present{0};
  int direct{DirectReceive<Quiet>(handle, kRingOfTerms, milliseconds, typeInfo,
      message, [&](RingEntry *&entry, uint64_t *found) {
        return Look<Quiet>(handle, kRingOfTerms, entry, &present) &&
            TakeTermFromHost(handle, entry, typeInfo, found);
      })};
  if (direct >= 0) {
    return direct;
  }
  RingEntry *entry{nullptr};
  if (!Wait(milliseconds, [&]() {
        return Look<Quiet>(handle, kRingOfTerms, entry, &present);
      })) {
    return 0;
  }
  return TakeTermFromHost(handle, entry, typeInfo, message) ? 1 : 0;
}

} // namespace

extern "C" int merk_device_receive_term(const uint64_t *handle,
    int64_t milliseconds, const void *typeInfo, uint64_t *message) {
  return ReceiveTerm<false>(handle, milliseconds, typeInfo, message);
}

// A GPU process's receive that selects: a receive goal, whose merk.receive
// lowering (Lowering.cpp, LowerSelect) asks for the messages it may take
// one at a time, tries each with its mailbox's matcher, and takes or skips
// it (docs/INPROGRESS.md, Concurrency in merk, step 1). A mailbox's
// messages are tried in the order they came: first those that earlier
// receives took off its ring or queue and did not select, then new ones.
// Each is tried with every case of its mailbox, in the cases' order, before
// the next is. There is no order across mailboxes, which are polled in
// turn. A message
// skipped stays on the process's list for the mailbox, in its arena, for a
// later receive. The state is the process's: a receive's ends before
// another can start, as a matcher cannot receive.
namespace {

// A message taken off a mailbox and not selected yet.
struct SavedMessage {
  uint64_t message;
  SavedMessage *next;
};

// A mailbox's messages not selected yet, oldest first.
struct SavedList {
  uint64_t handle[5];
  SavedMessage *first;
  SavedMessage **last;
  SavedList *next;
};

// The most cases of one receive; code generation reports a receive goal
// with more as not yet implemented (MLIRGenCalls.cpp, FormReceiveOp).
constexpr uint32_t kMostSelectCases{8};

constexpr uint32_t kNoCase{~0u};

// A case of a receive. The cases of one mailbox are a group, whose first
// case, its leader, holds what is the mailbox's: its saved messages, the
// link to the next one to try, and whether it is closed.
struct SelectCase {
  const uint64_t *handle;
  uint64_t kind;
  const void *typeInfo;
  // The group's leader, and the group's next case, or kNoCase.
  uint32_t leader;
  uint32_t nextSame;
  // A leader's.
  uint32_t closed;
  SavedList *saved;
  SavedMessage **next;
};

struct Select {
  // The message last given, which the select's code loads from the state's
  // first word (Lowering.cpp, LowerSelect).
  uint64_t message;
  SelectCase cases[kMostSelectCases];
  uint32_t count;
  // The leader whose saved messages are tried, until it is `count`; then
  // the case to poll next.
  uint32_t savedCase;
  uint32_t poll;
  // The case of the message last given, and whether it was a saved one,
  // whose link is `link`; `pending` once a case skipped it and the next
  // case of its group is to try it.
  uint32_t current;
  uint32_t fromSaved;
  uint32_t pending;
  SavedMessage **link;
  int64_t milliseconds;
  int64_t deadline;
  // Set by a poll that finds its mailbox closed (NoteClosed).
  uint32_t closedSeen;
  SavedList *lists;
  SavedMessage *free;
};
static_assert(__builtin_offsetof(Select, message) == 0);

// A receive that selects found a mailbox closed as it polled it (Look's
// `Quiet`), which only a GPU process's receive that selects does.
void NoteClosed() { CurrentArena()->select->closedSeen = 1; }

// The process's list of the mailbox's messages not selected yet.
SavedList *SavedListOf(Select *select, const uint64_t *handle) {
  for (SavedList *list{select->lists}; list; list = list->next) {
    if (list->handle[0] == handle[0] && list->handle[1] == handle[1] &&
        list->handle[2] == handle[2] && list->handle[3] == handle[3] &&
        list->handle[4] == handle[4]) {
      return list;
    }
  }
  auto *list{static_cast<SavedList *>(merk_device_alloc(sizeof(SavedList)))};
  for (int i{0}; i < 5; ++i) {
    list->handle[i] = handle[i];
  }
  list->first = nullptr;
  list->last = &list->first;
  list->next = select->lists;
  select->lists = list;
  return list;
}

// One look at a case's mailbox: 1 with a message, 0 with none, or 2 if the
// mailbox is closed.
// The receives' own code, apart from theirs, which a closed mailbox fails,
// so that a GPU process that does not select keeps its registers.
int PollCase(Select *select, SelectCase &c, uint64_t *message) {
  select->closedSeen = 0;
  int found{c.kind == kRingOfArrays ? ReceiveArray<true>(c.handle, 0, message)
          : c.kind == kRingOfTerms
          ? ReceiveTerm<true>(c.handle, 0, c.typeInfo, message)
          : ReceiveWord<true>(c.handle, 0, message)};
  if (found) {
    return 1;
  }
  return select->closedSeen ? 2 : 0;
}

} // namespace

// Starts a receive that selects, which waits `milliseconds`, or forever if
// it is negative: its state, to which merk_device_select_case adds each
// mailbox, first written first. Only a GPU process selects. The functions
// are merk.foreign_calls (Lowering.cpp, LowerSelect), so the state is a
// word, and outputs go through pointers after the inputs.
extern "C" [[clang::noinline]] uint64_t merk_device_select_begin(
    int64_t milliseconds) {
  if (!InProcess()) {
    Fail(1, "a receive goal on a device outside a GPU process");
  }
  Arena *own{CurrentArena()};
  Select *select{own->select};
  if (!select) {
    select = static_cast<Select *>(merk_device_alloc(sizeof(Select)));
    select->lists = nullptr;
    select->free = nullptr;
    own->select = select;
  }
  select->count = 0;
  select->savedCase = 0;
  select->poll = 0;
  select->pending = 0;
  select->milliseconds = milliseconds;
  select->deadline = Deadline(milliseconds);
  StopIfAsked(false);
  return reinterpret_cast<uint64_t>(select);
}

// Adds a mailbox, whose handle is `handle`, of messages of the ring kind
// `kind` (device-ring.h), with the type_info of a copied term's. What it
// selects is the caller's, which frees a copied term's block (Lowering.cpp,
// LowerSelect).
extern "C" [[clang::noinline]] void merk_device_select_case(uint64_t state,
    const uint64_t *handle, int64_t kind, const void *typeInfo) {
  auto *select{reinterpret_cast<Select *>(state)};
  if (select->count == kMostSelectCases) {
    Fail(1, "a receive goal with too many cases");
  }
  uint32_t index{select->count++};
  SelectCase &c{select->cases[index]};
  c.handle = handle;
  c.kind = static_cast<uint64_t>(kind);
  c.typeInfo = typeInfo;
  c.leader = index;
  c.nextSame = kNoCase;
  c.closed = 0;
  c.saved = SavedListOf(select, handle);
  c.next = &c.saved->first;
  // A case of a mailbox an earlier case has joins its group, last.
  for (uint32_t i{0}; i < index; ++i) {
    SelectCase &other{select->cases[i]};
    if (other.leader == i && other.saved == c.saved) {
      c.leader = i;
      uint32_t last{i};
      while (select->cases[last].nextSame != kNoCase) {
        last = select->cases[last].nextSame;
      }
      select->cases[last].nextSame = index;
      break;
    }
  }
}

// The next message to try: its case's number, with the message in the
// state's `message`, or -1 once the time to wait has passed, or every
// mailbox is closed. The caller takes it or skips it before it asks again.
// Nothing goes through a pointer to the caller's stack, which would give
// every receive goal slots in its procedure's frame.
extern "C" [[clang::noinline]] int64_t merk_device_select_next(uint64_t state) {
  auto *select{reinterpret_cast<Select *>(state)};
  // The message a case skipped, for the next case of its mailbox.
  if (select->pending) {
    select->pending = 0;
    return select->current;
  }
  // The saved messages, each mailbox's in turn.
  for (; select->savedCase < select->count; ++select->savedCase) {
    SelectCase &c{select->cases[select->savedCase]};
    if (c.leader != select->savedCase) {
      continue;
    }
    if (SavedMessage * saved{*c.next}) {
      select->current = select->savedCase;
      select->fromSaved = 1;
      select->link = c.next;
      select->message = saved->message;
      return select->savedCase;
    }
  }
  // New messages, polling the open mailboxes in turn.
  for (;;) {
    uint32_t open{0};
    for (uint32_t i{0}; i < select->count; ++i) {
      uint32_t k{select->poll};
      select->poll = (k + 1) % select->count;
      SelectCase &c{select->cases[k]};
      if (c.leader != k || c.closed) {
        continue;
      }
      ++open;
      int found{PollCase(select, c, &select->message)};
      if (found == 1) {
        select->current = k;
        select->fromSaved = 0;
        return k;
      }
      if (found == 2) {
        c.closed = 1;
        --open;
      }
    }
    if (open == 0) {
      return -1;
    }
    StopIfAsked(true);
    if (select->milliseconds >= 0 && Now() >= select->deadline) {
      return -1;
    }
    __builtin_amdgcn_s_sleep(16);
  }
}

// The message last given is selected.
extern "C" [[clang::noinline]] void merk_device_select_take(uint64_t state) {
  auto *select{reinterpret_cast<Select *>(state)};
  SelectCase &c{select->cases[select->current]};
  if (!select->fromSaved) {
    return;
  }
  SavedList *list{select->cases[c.leader].saved};
  SavedMessage *saved{*select->link};
  *select->link = saved->next;
  if (list->last == &saved->next) {
    list->last = select->link;
  }
  saved->next = select->free;
  select->free = saved;
}

// The message last given is not selected by its case: the next case of
// its mailbox tries it, and once none is left, a saved one stays, and a new
// one is saved, after the mailbox's others.
extern "C" [[clang::noinline]] void merk_device_select_skip(uint64_t state) {
  auto *select{reinterpret_cast<Select *>(state)};
  SelectCase &tried{select->cases[select->current]};
  if (tried.nextSame != kNoCase) {
    select->current = tried.nextSame;
    select->pending = 1;
    return;
  }
  SelectCase &c{select->cases[tried.leader]};
  if (select->fromSaved) {
    c.next = &(*select->link)->next;
    return;
  }
  SavedMessage *saved{select->free};
  if (saved) {
    select->free = saved->next;
  } else {
    saved =
        static_cast<SavedMessage *>(merk_device_alloc(sizeof(SavedMessage)));
  }
  saved->message = select->message;
  saved->next = nullptr;
  *c.saved->last = saved;
  c.saved->last = &saved->next;
}
