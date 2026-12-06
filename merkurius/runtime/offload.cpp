//===-- runtime/offload.cpp - The host's side of target regions ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// What a target region's sends and receives need of the host (design
// document, "Send and receive in a target region"). A region that runs on a
// GPU calls the device's runtime (device/device.cpp), which sends our
// opcodes (rpc-opcodes.h) over the offload plugin's RPC server; the callback
// here handles them on the plugin's server thread. A region that runs on the
// host calls the same functions here.
//
// The device calls, and the callback's registration, are devices.h's. One
// server thread serves every device, so the callback never waits
// (docs/INPROGRESS.md, The device's side of the first slice).
//
//===----------------------------------------------------------------------===//

#include "copy.h"
#include "device-ring.h"
#include "devices.h"
#include "fragment.h"
#include "process.h"
#include "rpc-opcodes.h"
#include "shared/rpc.h"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <pthread.h>
#include <unistd.h>

extern "C" std::int32_t merk_compare_type_infos(
    std::uint64_t x, std::uint64_t y);

extern "C" void merk_mailbox_send(std::int64_t nodeHigh, std::int64_t nodeLow,
    std::int64_t placeAndSlot, std::int64_t generation, std::int64_t secret,
    std::uint64_t typeInfo, std::uint64_t value);

extern "C" std::int64_t merk_mailbox_poll(std::int64_t nodeHigh,
    std::int64_t nodeLow, std::int64_t placeAndSlot, std::int64_t generation,
    std::int64_t secret, std::int64_t position);
extern "C" std::uint64_t merk_mailbox_message(std::int64_t nodeHigh,
    std::int64_t nodeLow, std::int64_t placeAndSlot, std::int64_t generation,
    std::int64_t secret, std::int64_t position);
extern "C" void merk_mailbox_remove(std::int64_t nodeHigh,
    std::int64_t nodeLow, std::int64_t placeAndSlot, std::int64_t generation,
    std::int64_t secret, std::int64_t position);
extern "C" std::int64_t merk_mailbox_deadline(std::int64_t milliseconds);
extern "C" std::int64_t merk_mailbox_wait(std::int64_t nodeHigh,
    std::int64_t nodeLow, std::int64_t placeAndSlot, std::int64_t generation,
    std::int64_t secret, std::int64_t position, std::int64_t deadline);

extern "C" merkurius::runtime::DeviceRing *merk_mailbox_attach(
    std::int64_t nodeHigh, std::int64_t nodeLow, std::int64_t placeAndSlot,
    std::int64_t generation, std::int64_t secret, std::uint64_t kind,
    int device, merkurius::runtime::DeviceRing *(*allocate)(int),
    void (*freeRing)(int, merkurius::runtime::DeviceRing *),
    std::uint64_t region, std::uint64_t *head);
extern "C" bool merk_mailbox_copy_for_ring(std::int64_t nodeHigh,
    std::int64_t nodeLow, std::int64_t placeAndSlot, std::int64_t generation,
    std::int64_t secret,
    std::uint64_t (*copy)(
        int device, std::uint64_t typeInfo, std::uint64_t value, void **held),
    void (*release)(int device, void *held), std::uint64_t *result);
extern "C" void merk_mailbox_drain(std::int64_t nodeHigh, std::int64_t nodeLow,
    std::int64_t placeAndSlot, std::int64_t generation, std::int64_t secret);
extern "C" void merk_mailbox_region_ended(std::uint64_t region);
namespace merkurius::runtime {
void FreeRing(int device, DeviceRing *ring);
// A GPU process has ended (rpcProcessEnded, gpu-processes.cpp).
void PlaceProcessEnded(
    int device, std::uint64_t table, std::uint64_t slot, std::uint64_t outcome);
// A GPU process has failed (rpcProcessFailed, gpu-processes.cpp).
void PlaceProcessFailed(
    int device, std::uint64_t table, std::uint64_t slot, char *text);
std::uint64_t PlaceRoute(const std::uint64_t *handle, int device,
    std::uint64_t table, std::uint64_t sendKind, std::uint64_t *incarnation,
    std::uint64_t *peerQueue, std::uint64_t (&remote)[4]);
std::int64_t PlaceMessageBlocks();
void PlacePeerCounts(std::int64_t *sends, std::int64_t *copies);
int PeerGpuOfReturns(std::uint64_t returns, int device);
// The most bytes of blocks that a GPU process held at once, of all those
// that have ended, which MERK_CHECK_PROCESS_MEMORY reports.
std::atomic<std::uint64_t> processPeakBytes{0};
} // namespace merkurius::runtime
extern "C" [[noreturn]] void merk_uncaught_exception(const char *exception);


namespace {

using namespace merkurius::runtime;

// Not exit: on the plugin's server thread, its handlers would wait for
// a kernel that is itself waiting for the server.
[[noreturn]] void Fail(const char *message, std::uint64_t key) {
  std::fflush(stdout);
  std::fprintf(stderr, "Merkurius runtime: %s%016llx\n", message,
      static_cast<unsigned long long>(key));
  std::_Exit(1);
}

[[noreturn]] void Fail(const char *message) {
  std::fflush(stdout);
  std::fprintf(stderr, "Merkurius runtime: %s\n", message);
  std::_Exit(1);
}

// The message types that device code sends, by their keys, which the
// modules with target regions register at start-up: a table of open
// addressing, whose keys are hashes already, and 0 an empty entry.
struct MessageType {
  std::uint64_t key;
  std::uint64_t typeInfo;
};
pthread_mutex_t typesLock = PTHREAD_MUTEX_INITIALIZER;
MessageType *types{nullptr};
std::uint64_t typeCapacity{0}, typeCount{0};

MessageType &Slot(MessageType *table, std::uint64_t capacity,
    std::uint64_t key) {
  std::uint64_t i{key & (capacity - 1)};
  while (table[i].key != 0 && table[i].key != key) {
    i = (i + 1) & (capacity - 1);
  }
  return table[i];
}

void GrowTypes() {
  std::uint64_t capacity{typeCapacity ? 2 * typeCapacity : 64};
  auto *table{static_cast<MessageType *>(
      std::calloc(capacity, sizeof(MessageType)))};
  if (!table) {
    Fail("out of memory for message types: ", 0);
  }
  for (std::uint64_t i{0}; i < typeCapacity; ++i) {
    if (types[i].key != 0) {
      Slot(table, capacity, types[i].key) = types[i];
    }
  }
  std::free(types);
  types = table;
  typeCapacity = capacity;
}

// The host's type_info of the message type with the key.
std::uint64_t TypeInfoOfKey(std::uint64_t key) {
  pthread_mutex_lock(&typesLock);
  std::uint64_t typeInfo{
      typeCapacity ? Slot(types, typeCapacity, key).typeInfo : 0};
  pthread_mutex_unlock(&typesLock);
  if (!typeInfo) {
    Fail("a message was sent of a type that no module registered: ", key);
  }
  return typeInfo;
}

// A handle's cell of five words, as library/process.m has it, sent a
// message of the type with the key.
void SendTo(const std::uint64_t *handle, std::uint64_t key,
    std::uint64_t message) {
  merk_mailbox_send(static_cast<std::int64_t>(handle[0]),
      static_cast<std::int64_t>(handle[1]),
      static_cast<std::int64_t>(handle[2]),
      static_cast<std::int64_t>(handle[3]),
      static_cast<std::int64_t>(handle[4]), TypeInfoOfKey(key), message);
}

// The mailbox's oldest message, removed, if it has one. Only the region
// that has the handle receives from the mailbox, as only the process that
// made a mailbox receives from it, so the message stays the oldest between
// the poll and the removal.
bool TakeOldest(const std::uint64_t *handle, std::uint64_t &message) {
  const std::int64_t *h{reinterpret_cast<const std::int64_t *>(handle)};
  if (merk_mailbox_poll(h[0], h[1], h[2], h[3], h[4], 0) <= 0) {
    return false;
  }
  message = merk_mailbox_message(h[0], h[1], h[2], h[3], h[4], 0);
  merk_mailbox_remove(h[0], h[1], h[2], h[3], h[4], 0);
  return true;
}

// The devices' arenas (docs/INPROGRESS.md, The device's side of the first
// slice, step 6): the chunks the host allocated for each arena of a device
// for its cells and arrays, how many bytes they have, and where the device
// keeps its current chunk. A region's image has an arena for its table of
// rings, whose chunks the host frees when no region is running, and whose
// words it then clears. Regions on any device are counted together. Each
// region that runs has a slot (device-ring.h), and the cells it makes on a
// device are bumped from chunks of that slot, which go when it ends. Each
// GPU process has an arena of its own, which goes when the process ends.
struct ArenaChunk {
  void *address;
  std::uint64_t bytes;
};
struct DeviceArena {
  int device;
  std::uint64_t address;
  // The region's slot, or kNoRegionSlot.
  std::uint64_t region;
  ArenaChunk *chunks;
  std::uint64_t count, capacity, bytes;
};
pthread_mutex_t arenaLock = PTHREAD_MUTEX_INITIALIZER;
DeviceArena *arenas{nullptr};
std::uint64_t arenaCount{0}, arenaCapacity{0};
std::uint64_t runningRegions{0};

// The regions' slots that are taken, and a condition that a region waiting
// for one waits on, with arenaLock.
bool regionSlotTaken[kRegionSlots];
std::uint64_t regionSlotsTaken{0};
// Each slot's last generation (device-ring.h).
std::uint64_t regionSlotGeneration[kRegionSlots];
pthread_cond_t regionSlotFreed = PTHREAD_COND_INITIALIZER;

// The mailboxes' rings that are allocated, which MERK_CHECK_DEVICE_MEMORY
// counts. Its lock is taken with the mailboxes' lock held, and so comes
// after it, and after arenaLock.
pthread_mutex_t ringsLock = PTHREAD_MUTEX_INITIALIZER;
struct RingOfDevice {
  DeviceRing *ring;
  int device;
};
RingOfDevice *rings{nullptr};
std::uint64_t ringCount{0}, ringCapacity{0};

// Chunks of kChunkBytes that arenas have finished with, kept for the next
// that asks on the same device, with arenaLock: a target region allocates
// its first chunk when it first makes a cell, and an allocation and a free
// on the device each take tens of microseconds, which a short region, such
// as one that sends a halo every step, would otherwise pay every time.
// At most kPooledChunks for each device are kept; they count towards
// arenaBytes, and go when an allocation would pass the limit.
constexpr std::uint64_t kPooledChunks{16};
struct ChunkPool {
  int device;
  std::uint64_t count;
  void *chunks[kPooledChunks];
};
ChunkPool *pools{nullptr};
std::uint64_t poolCount{0}, poolCapacity{0};

// How many bytes of chunks the devices may hold at once, all told: a
// program that allocates without end would otherwise fill the device's
// memory, and on a GPU that also drives a display, starve its graphics
// until the driver resets the GPU. MERK_DEVICE_ARENA_BYTES replaces it.
std::uint64_t arenaBytes{0}, arenaLimit{std::uint64_t{8} << 30};

// How long the teams of a region with team mailboxes wait for another of
// them to start (rpcTeamsStall). MERK_TEAMS_STALL_MILLISECONDS replaces it:
// a program that shares its GPU with others that fill it may need longer,
// and one that is known to have too many teams, as a test, shorter, so that
// it does not hold the GPU from the others meanwhile.
std::uint64_t teamsStallMilliseconds{10000};

// Grows an array of `T` to hold one more than `count`.
template <typename T>
void Reserve(T *&items, std::uint64_t count, std::uint64_t &capacity) {
  if (count < capacity) {
    return;
  }
  capacity = capacity ? 2 * capacity : 8;
  items = static_cast<T *>(std::realloc(items, capacity * sizeof(T)));
  if (!items) {
    Fail("out of memory for the devices' arenas");
  }
}

// The device's arena at the address, made when it first asks for a chunk.
DeviceArena &ArenaOf(int device, std::uint64_t address, std::uint64_t region) {
  for (std::uint64_t i{0}; i < arenaCount; ++i) {
    if (arenas[i].device == device && arenas[i].address == address) {
      return arenas[i];
    }
  }
  Reserve(arenas, arenaCount, arenaCapacity);
  arenas[arenaCount] = {device, address, region, nullptr, 0, 0, 0};
  return arenas[arenaCount++];
}

// The device's pool of chunks, with arenaLock held.
ChunkPool &PoolOf(int device) {
  for (std::uint64_t i{0}; i < poolCount; ++i) {
    if (pools[i].device == device) {
      return pools[i];
    }
  }
  Reserve(pools, poolCount, poolCapacity);
  pools[poolCount] = {device, 0, {}};
  return pools[poolCount++];
}

// With arenaLock held: frees every pooled chunk, of every device.
void FreePools() {
  for (std::uint64_t i{0}; i < poolCount; ++i) {
    ChunkPool &pool{pools[i]};
    for (std::uint64_t j{0}; j < pool.count; ++j) {
      DeviceFree(pool.device, pool.chunks[j]);
    }
    arenaBytes -= pool.count * kChunkBytes;
    pool.count = 0;
  }
}

// With arenaLock held: a pooled chunk of the device, or null.
void *PooledChunk(int device) {
  ChunkPool &pool{PoolOf(device)};
  return pool.count == 0 ? nullptr : pool.chunks[--pool.count];
}

// A chunk of `bytes` on the device, for its arena at `address`, which is the
// region's of that slot, or none: a pooled one if it is of kChunkBytes and
// the device has one, which needs no call to the device.
void *NewChunk(int device, std::uint64_t address, std::uint64_t bytes,
    std::uint64_t region) {
  pthread_mutex_lock(&arenaLock);
  void *chunk{bytes == kChunkBytes ? PooledChunk(device) : nullptr};
  if (!chunk) {
    arenaBytes += bytes;
    if (arenaBytes > arenaLimit) {
      FreePools();
    }
    bool tooMany{arenaBytes > arenaLimit};
    pthread_mutex_unlock(&arenaLock);
    if (tooMany) {
      Fail("the devices' arenas are full: see MERK_DEVICE_ARENA_BYTES");
    }
    chunk = DeviceAllocate(device, bytes);
    if (!chunk) {
      Fail("out of memory on a device, for its arena");
    }
    pthread_mutex_lock(&arenaLock);
  }
  DeviceArena &arena{ArenaOf(device, address, region)};
  Reserve(arena.chunks, arena.count, arena.capacity);
  arena.chunks[arena.count++] = {chunk, bytes};
  arena.bytes += bytes;
  pthread_mutex_unlock(&arenaLock);
  return chunk;
}

// With arenaLock held: the arena's chunks go to its device's pool while it
// has room for those of kChunkBytes, and are freed otherwise.
void FreeChunks(DeviceArena &arena) {
  ChunkPool &pool{PoolOf(arena.device)};
  std::uint64_t pooled{0};
  for (std::uint64_t j{0}; j < arena.count; ++j) {
    const ArenaChunk &chunk{arena.chunks[j]};
    if (chunk.bytes == kChunkBytes && pool.count < kPooledChunks) {
      pool.chunks[pool.count++] = chunk.address;
      pooled += chunk.bytes;
    } else {
      DeviceFree(arena.device, chunk.address);
    }
  }
  arena.count = 0;
  arenaBytes -= arena.bytes - pooled;
  arena.bytes = 0;
}

// Frees the arena's chunks and clears its words on the device, `words` of
// them, with arenaLock held.
void ClearArena(DeviceArena &arena, std::uint64_t words) {
  FreeChunks(arena);
  const std::uint64_t none[kArenaClearWords]{};
  if (!CopyToDevice(arena.device, reinterpret_cast<void *>(arena.address), none,
          words * sizeof(std::uint64_t))) {
    Fail("could not clear a device's arena");
  }
}

// With arenaLock held and no region or GPU process running, so that only
// regions' images have arenas: every chunk freed, and each device's arena
// cleared.
void FreeArenas() {
  for (std::uint64_t i{0}; i < arenaCount; ++i) {
    if (arenas[i].count != 0) {
      ClearArena(arenas[i], kArenaClearWords);
    }
  }
}

// With arenaLock held, as the region of the slot ends: the chunks of its
// cells on each device go. The next region of the slot clears its words on
// the device (device-ring.h).
void FreeRegionArenas(std::uint64_t region) {
  for (std::uint64_t i{0}; i < arenaCount;) {
    DeviceArena &arena{arenas[i]};
    if (arena.region != region) {
      ++i;
      continue;
    }
    FreeChunks(arena);
    std::free(arena.chunks);
    arena = arenas[--arenaCount];
  }
}

// The bytes of an array, from its header words (array.h).
std::size_t ArrayBytes(const std::uint64_t *array) {
  return sizeof(std::uint64_t) * ArrayWords(array);
}

// Chunks of host memory that a device reads and writes directly, for a
// copy of a message (copy.h), as rpc-opcodes.h's rpcPinnedChunk describes
// them: the next chunk of the copy, the device's number and the chunk's
// size, and then its cells. The device writes a copy into chunks that it
// asks for, and the host one that it makes for the device.
struct PinnedChunk {
  PinnedChunk *next;
  std::uint64_t device;
  std::uint64_t bytes;
};

constexpr std::uint64_t kPinnedChunkBytes{4096};

// How many such chunks are allocated, for MERK_CHECK_PINNED.
std::atomic<std::int64_t> pinnedChunks{0};

// Freed chunks, kept for the next message of their device and size, as
// allocating host memory that a device may use costs tens of microseconds
// from 8 KiB (the offload plugin's memory manager keeps smaller ones), which
// was most of a GPU's send of an array of 1024 words on gfx90a. A chunk's
// size is a power of two from kPinnedChunkBytes, its class the power; each
// device keeps up to kPinnedPoolBytes of them.
constexpr int kPinnedClasses{48};
constexpr std::uint64_t kPinnedPoolBytes{std::uint64_t{64} << 20};

struct PinnedPool {
  PinnedChunk *free[kPinnedClasses];
  std::uint64_t bytes;
};

PinnedPool pinnedPools[kMostGpus];
pthread_mutex_t pinnedPoolLock = PTHREAD_MUTEX_INITIALIZER;

int PinnedClass(std::uint64_t size) {
  int power{0};
  while ((std::uint64_t{1} << power) < size) {
    ++power;
  }
  return power;
}

PinnedChunk *NewPinnedChunk(int device, std::uint64_t bytes) {
  std::uint64_t size{sizeof(PinnedChunk) + bytes};
  size = size < kPinnedChunkBytes ? kPinnedChunkBytes : size;
  int power{PinnedClass(size)};
  size = std::uint64_t{1} << power;
  PinnedChunk *chunk{nullptr};
  if (device >= 0 && device < kMostGpus && power < kPinnedClasses) {
    pthread_mutex_lock(&pinnedPoolLock);
    PinnedPool &pool{pinnedPools[device]};
    if ((chunk = pool.free[power])) {
      pool.free[power] = chunk->next;
      pool.bytes -= size;
    }
    pthread_mutex_unlock(&pinnedPoolLock);
  }
  if (!chunk) {
    chunk = static_cast<PinnedChunk *>(DeviceAllocateHost(device, size));
    if (!chunk) {
      Fail("out of host memory for a device's message");
    }
  }
  *chunk = {nullptr, static_cast<std::uint64_t>(device), size};
  pinnedChunks.fetch_add(1);
  return chunk;
}

void FreePinnedChunks(PinnedChunk *chunk) {
  while (chunk) {
    pinnedChunks.fetch_sub(1);
    PinnedChunk *next{chunk->next};
    int device{static_cast<int>(chunk->device)};
    int power{PinnedClass(chunk->bytes)};
    bool kept{false};
    if (device >= 0 && device < kMostGpus && power < kPinnedClasses) {
      pthread_mutex_lock(&pinnedPoolLock);
      PinnedPool &pool{pinnedPools[device]};
      if (pool.bytes + chunk->bytes <= kPinnedPoolBytes) {
        chunk->next = pool.free[power];
        pool.free[power] = chunk;
        pool.bytes += chunk->bytes;
        kept = true;
      }
      pthread_mutex_unlock(&pinnedPoolLock);
    }
    if (!kept) {
      DeviceFreeHost(device, chunk);
    }
    chunk = next;
  }
}

// From how many bytes an array that a device sends or receives goes by the
// host's copy from or into the device's memory (rpcDmaBytes):
// MERK_GPU_DMA_BYTES, or for a device whose waves have 64 lanes, which on
// AMD GPUs are gfx9's, 8 KiB, where the copy engine's start costs less than
// the device's one lane copying across the bus a word at a time; and never
// for others. On gfx90a a release at system scope writes back the L2's
// lines of the device's memory, and the copy engine's writes to it reach
// the L2 (measured 2026-11-14 with a running kernel); gfx1030's L2 may hold
// the array's lines unwritten, and held stale ones after such a copy. The device gives its
// wave's lanes, since a program without GPU processes does not load
// liboffload, which would name the GPU.
std::uint64_t DmaBytes(std::uint64_t lanes) {
  if (const char *text{std::getenv("MERK_GPU_DMA_BYTES")}) {
    char *end{nullptr};
    unsigned long long bytes{std::strtoull(text, &end, 10)};
    if (end != text && *end == '\0') {
      // The device takes 0 for not yet asked.
      return bytes ? bytes : 1;
    }
  }
  return lanes == 64 ? std::uint64_t{8} << 10 : ~std::uint64_t{0};
}

// From how many bytes an array sent directly to another GPU of the node goes
// into the send pool, and out of it, by the copy engine (rpcPeerDmaBytes):
// MERK_GPU_PEER_DMA_BYTES, or for a device whose waves have 64 lanes, as
// for DmaBytes, 64 KiB, where one RPC and the copy engine's start cost less
// than the wave's copy across the link in ping, measured on gfx90a between
// packages (docs/INPROGRESS.md, Direct sends between the GPUs of a node,
// step 6); and never for others.
std::uint64_t PeerDmaBytes(std::uint64_t lanes) {
  if (const char *text{std::getenv("MERK_GPU_PEER_DMA_BYTES")}) {
    char *end{nullptr};
    unsigned long long bytes{std::strtoull(text, &end, 10)};
    if (end != text && *end == '\0') {
      return bytes ? bytes : 1;
    }
  }
  return lanes == 64 ? std::uint64_t{64} << 10 : ~std::uint64_t{0};
}

// Whether a GPU process's worker teams copy an array sent directly to
// another GPU, where they would copy it (device.cpp, Bulk), rather than the
// copy engine (rpcPeerDmaBytes): unless MERK_GPU_PEER_WORKERS is 0.
bool PeerWorkersFirst() {
  const char *text{std::getenv("MERK_GPU_PEER_WORKERS")};
  return !(text && std::strcmp(text, "0") == 0);
}

// rpcCopyPeer: a copy into the asking device's memory, from its own or from
// the send pool of the GPU of the return ring `returns`; whether it made it.
bool CopyPeer(std::uint64_t to, std::uint64_t from, std::uint64_t bytes,
    int device, std::uint64_t returns) {
  // A copy from another node's pool is read through this GPU's mapping of
  // it (PeerGpuOfReturns).
  int fromDevice{returns ? PeerGpuOfReturns(returns, device) : device};
  return fromDevice >= 0 &&
      CopyBetweenDevices(device, reinterpret_cast<void *>(to), fromDevice,
          reinterpret_cast<const void *>(from), bytes);
}

// The most bytes of one copy from or to a device: the AMDGPU plugin copies
// more, from LIBOMPTARGET_AMDGPU_MAX_ASYNC_COPY_BYTES, 1 MiB, with host
// memory it did not pin itself by another path, which on gfx90a waited
// until the kernels of another process on the same GPU ended.
constexpr std::uint64_t kDmaPieceBytes{std::uint64_t{512} << 10};

// rpcSendArrayFromDevice: the array's words, its size word first, copied
// from the device by its copy engine into a pinned chunk, and sent.
void SendArrayFromDevice(const std::uint64_t *handle, std::uint64_t key,
    const std::uint64_t *array, int device) {
  std::uint64_t size{0};
  if (!CopyFromDevice(device, &size, array, sizeof size)) {
    Fail("could not copy an array from a device");
  }
  std::uint64_t bytes{sizeof(std::uint64_t) * ArrayWords(&size)};
  PinnedChunk *chunk{NewPinnedChunk(device, bytes)};
  auto *copy{reinterpret_cast<std::uint64_t *>(chunk + 1)};
  for (std::uint64_t at{0}; at < bytes; at += kDmaPieceBytes) {
    std::uint64_t n{bytes - at < kDmaPieceBytes ? bytes - at : kDmaPieceBytes};
    if (!CopyFromDevice(device, reinterpret_cast<char *>(copy) + at,
            reinterpret_cast<const char *>(array) + at, n)) {
      Fail("could not copy an array from a device");
    }
  }
  SendTo(handle, key, reinterpret_cast<std::uint64_t>(copy));
  FreePinnedChunks(chunk);
}

// rpcTakeArrayInto: where the message goes, the device's array, and its
// bytes, for CopyArrayIntoDevice on the RPC server's thread.
thread_local std::uint64_t *takeInto{nullptr};
thread_local std::uint64_t takeBytes{0};

// The mailbox's message, an array, copied by the device's copy engine into
// the device's array, for merk_mailbox_copy_for_ring; nothing is held.
std::uint64_t CopyArrayIntoDevice(
    int device, std::uint64_t, std::uint64_t value, void **held) {
  const auto *array{reinterpret_cast<const std::uint64_t *>(value)};
  std::uint64_t bytes{sizeof(std::uint64_t) * ArrayWords(array)};
  if (bytes != takeBytes) {
    Fail("a device's array for a message is not the message's size");
  }
  for (std::uint64_t at{0}; at < bytes; at += kDmaPieceBytes) {
    std::uint64_t n{bytes - at < kDmaPieceBytes ? bytes - at : kDmaPieceBytes};
    if (!CopyToDevice(device, reinterpret_cast<char *>(takeInto) + at,
            reinterpret_cast<const char *>(array) + at, n)) {
      Fail("could not copy an array to a device");
    }
  }
  *held = nullptr;
  return reinterpret_cast<std::uint64_t>(takeInto);
}

// Where the host's copy of a message for a device goes (copy.h).
class PinnedMemory {
public:
  explicit PinnedMemory(int device) : device_{device} {}
  static constexpr bool kOtherImage{true};
  // A host thread's stack is checked by the code that calls the copy.
  void CheckStack() {}
  PinnedChunk *First() const { return first_; }

  void *Allocate(std::uint64_t bytes) {
    bytes = (bytes + 7) & ~std::uint64_t{7};
    if (static_cast<std::uint64_t>(limit_ - next_) < bytes) {
      PinnedChunk *chunk{NewPinnedChunk(device_, bytes)};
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

  // On the plugin's server thread, where exit would hang.
  [[noreturn]] void Fail(const char *message, const char *detail) {
    std::fflush(stdout);
    std::fprintf(stderr, "Merkurius runtime: %s%s\n", message, detail);
    std::_Exit(1);
  }

private:
  int device_;
  PinnedChunk *first_{nullptr};
  PinnedChunk *last_{nullptr};
  char *next_{nullptr};
  char *limit_{nullptr};
};

// The mailbox's message, copied by its type_info into host memory that the
// device reads, for merk_mailbox_copy_for_ring.
std::uint64_t CopyForDevice(
    int device, std::uint64_t typeInfo, std::uint64_t value, void **held) {
  PinnedMemory memory{device};
  std::uint64_t copy{CopyTyped(value, Resolve(typeInfo, nullptr), memory)};
  *held = memory.First();
  return copy;
}

// The mailbox's message, an array, copied into host memory that the device
// reads, for merk_mailbox_copy_for_ring. Not into the device's memory: a
// device that runs may hold stale lines of it in its L2 cache, which its
// fences do not invalidate.
std::uint64_t CopyArrayForDevice(
    int device, std::uint64_t, std::uint64_t value, void **held) {
  const auto *array{reinterpret_cast<const std::uint64_t *>(value)};
  PinnedMemory memory{device};
  void *copy{memory.Allocate(ArrayBytes(array))};
  std::memcpy(copy, array, ArrayBytes(array));
  *held = memory.First();
  return reinterpret_cast<std::uint64_t>(copy);
}

void ReleaseForDevice(int, void *held) {
  FreePinnedChunks(static_cast<PinnedChunk *>(held));
}

// A mailbox's ring, in memory that the device reads directly. It is freed
// (FreeRing) once no running region, nor the GPU process whose mailbox it
// is, has it attached (merk_mailbox_attach).
DeviceRing *NewRing(int device) {
  auto *ring{static_cast<DeviceRing *>(
      DeviceAllocateHost(device, sizeof(DeviceRing)))};
  if (!ring) {
    Fail("out of memory for a mailbox's ring");
  }
  std::memset(static_cast<void *>(ring), 0, sizeof(DeviceRing));
  pthread_mutex_lock(&ringsLock);
  Reserve(rings, ringCount, ringCapacity);
  rings[ringCount++] = {ring, device};
  pthread_mutex_unlock(&ringsLock);
  return ring;
}

// `text` followed by `detail`, of the sizes given, in a block of Malloc's.
char *Join(const char *text, std::uint64_t size, const char *detail,
    std::uint64_t detailSize) {
  auto *joined{static_cast<char *>(Malloc(size + detailSize + 1))};
  std::memcpy(joined, text, size);
  std::memcpy(joined + size, detail, detailSize);
  joined[size + detailSize] = '\0';
  return joined;
}

// A device's error text (rpc-opcodes.h, rpcFail): `format` with each %d
// replaced by the next of the `count` numbers and %s by `detail`, in a block
// of Malloc's. A %d past the numbers stays as it is.
char *Format(const char *format, const char *detail,
    const std::int64_t *numbers, std::uint64_t count) {
  // At most 20 characters a number, and the detail for each %s.
  std::uint64_t size{std::strlen(format) + 1};
  for (const char *c{format}; *c; ++c) {
    if (c[0] == '%' && c[1] == 's') {
      size += std::strlen(detail);
    }
  }
  size += 20 * count;
  auto *text{static_cast<char *>(Malloc(size))};
  char *end{text};
  std::uint64_t next{0};
  for (const char *c{format}; *c; ++c) {
    if (c[0] == '%' && c[1] == 'd' && next < count) {
      end += std::snprintf(end, size - (end - text), "%lld",
          static_cast<long long>(numbers[next++]));
      ++c;
    } else if (c[0] == '%' && c[1] == 's') {
      std::uint64_t length{std::strlen(detail)};
      std::memcpy(end, detail, length);
      end += length;
      ++c;
    } else {
      *end++ = *c;
    }
  }
  *end = '\0';
  return text;
}

// A device's error (rpcFail), for its first lane that has one: its kind
// (rpc-opcodes.h) and its text, in a block of Malloc's; or null for none.
char *ReceiveDeviceFailure(rpc::Server::Port &port, std::uint64_t &kind) {
  std::uint64_t kinds[64]{};
  std::uint64_t counts[64]{};
  std::int64_t numbers[64][kFailNumbers]{};
  std::uint64_t sizes[64]{};
  void *texts[64]{};
  port.recv([&](rpc::Buffer *buffer, std::uint32_t lane) {
    kinds[lane] = buffer->data[0];
    counts[lane] = std::min<std::uint64_t>(buffer->data[1], kFailNumbers);
    for (std::uint64_t i{0}; i < counts[lane]; ++i) {
      numbers[lane][i] = static_cast<std::int64_t>(buffer->data[2 + i]);
    }
  });
  port.recv_n(texts, sizes, [](std::uint64_t size) { return Malloc(size + 1); });
  // What follows the text, which the device sends apart (device.cpp, Fail).
  std::uint64_t detailSizes[64]{};
  void *details[64]{};
  port.recv_n(details, detailSizes,
      [](std::uint64_t size) { return Malloc(size + 1); });
  for (int lane{0}; lane < 64; ++lane) {
    if (!texts[lane]) {
      continue;
    }
    kind = kinds[lane];
    return counts[lane] == 0
        ? Join(static_cast<const char *>(texts[lane]), sizes[lane],
              static_cast<const char *>(details[lane]), detailSizes[lane])
        : Format(static_cast<const char *>(texts[lane]),
              static_cast<const char *>(details[lane]), numbers[lane],
              counts[lane]);
  }
  return nullptr;
}

// An error on a device, reported as the host reports the same. A region is
// running, so the program ends at once (ExitProgram), with the kernel, and
// the device gets no answer.
[[noreturn]] void ReportDeviceFailure(rpc::Server::Port &port) {
  std::uint64_t kind{0};
  char *text{ReceiveDeviceFailure(port, kind)};
  if (!text) {
    Fail("a device reported an error with no text");
  }
  if (kind == 0) {
    merk_uncaught_exception(text);
  }
  if (kind == 2) {
    Fail(text);
  }
  std::fflush(stdout);
  std::fprintf(stderr, "Not yet implemented: %s\n", text);
  ExitProgram(1);
}

// An uncaught exception in a GPU process (rpcProcessFailed), which its lane
// 0 sends: the process, then its error as rpcFail sends it. The process
// ends alone, once answered.
void ReportProcessFailure(rpc::Server::Port &port) {
  std::uint64_t words[3]{};
  port.recv([&](rpc::Buffer *buffer, std::uint32_t lane) {
    if (lane == 0) {
      for (int i{0}; i < 3; ++i) {
        words[i] = buffer->data[i];
      }
    }
  });
  std::uint64_t kind{0};
  char *text{ReceiveDeviceFailure(port, kind)};
  if (!text) {
    Fail("a GPU process reported an error with no text");
  }
  PlaceProcessFailed(static_cast<int>(words[0]), words[1], words[2], text);
  port.send([](rpc::Buffer *, std::uint32_t) {});
}

unsigned HandleOpcode(void *raw, unsigned) {
  auto &port{*static_cast<rpc::Server::Port *>(raw)};
  switch (port.get_opcode()) {
  case rpcFail:
    ReportDeviceFailure(port);
  case rpcProcessEnded:
    port.recv_and_send([](rpc::Buffer *buffer, std::uint32_t) {
      std::uint64_t peak{buffer->data[3]};
      std::uint64_t seen{processPeakBytes.load()};
      while (peak > seen && !processPeakBytes.compare_exchange_weak(seen, peak))
        ;
      PlaceProcessEnded(static_cast<int>(buffer->data[0]), buffer->data[1],
          buffer->data[2], buffer->data[4]);
    });
    return rpc::RPC_SUCCESS;
  case rpcProcessFailed:
    ReportProcessFailure(port);
    return rpc::RPC_SUCCESS;
  case rpcTeamsStall:
    port.recv_and_send([](rpc::Buffer *buffer, std::uint32_t) {
      buffer->data[0] = teamsStallMilliseconds;
    });
    return rpc::RPC_SUCCESS;
  case rpcDmaBytes:
    port.recv_and_send([](rpc::Buffer *buffer, std::uint32_t) {
      buffer->data[0] = DmaBytes(buffer->data[0]);
    });
    return rpc::RPC_SUCCESS;
  case rpcPeerDmaBytes:
    port.recv_and_send([](rpc::Buffer *buffer, std::uint32_t) {
      buffer->data[0] = PeerDmaBytes(buffer->data[0]);
      buffer->data[1] = PeerWorkersFirst();
    });
    return rpc::RPC_SUCCESS;
  case rpcCopyPeer:
    port.recv_and_send([](rpc::Buffer *buffer, std::uint32_t) {
      buffer->data[0] = CopyPeer(buffer->data[0], buffer->data[1],
          buffer->data[2], static_cast<int>(buffer->data[3]),
          buffer->data[4]);
    });
    return rpc::RPC_SUCCESS;
  case rpcTakeArrayInto:
    port.recv_and_send([](rpc::Buffer *buffer, std::uint32_t) {
      const std::int64_t *h{
          reinterpret_cast<const std::int64_t *>(buffer->data)};
      takeInto = reinterpret_cast<std::uint64_t *>(buffer->data[5]);
      takeBytes = buffer->data[7];
      std::uint64_t copy{0};
      buffer->data[0] = merk_mailbox_copy_for_ring(h[0], h[1], h[2], h[3],
          h[4], CopyArrayIntoDevice, ReleaseForDevice, &copy);
    });
    return rpc::RPC_SUCCESS;
  case rpcSendArrayFromDevice:
    port.recv_and_send([](rpc::Buffer *buffer, std::uint32_t) {
      SendArrayFromDevice(buffer->data, buffer->data[5],
          reinterpret_cast<const std::uint64_t *>(buffer->data[6]),
          static_cast<int>(buffer->data[7]));
    });
    return rpc::RPC_SUCCESS;
  case rpcRoute:
    // Words 0 and 1: the queue of a process of the same kernel and its
    // incarnation. Words 2 and 3: with the peer path, a process's peer queue
    // on another GPU and its incarnation (place.h, PeerQueue), through
    // which the device then sends directly (device/device.cpp, PeerSend).
    // Words 4 to 7: for a peer queue on another node of the machine, the
    // pool's delta, the return ring, the hop and the receiver's hop
    // (device/device.cpp, Route). The device sends in word 7 the kind of a
    // send plus one, or 0 for a receive.
    port.recv_and_send([](rpc::Buffer *buffer, std::uint32_t) {
      std::uint64_t incarnation{0};
      std::uint64_t peerQueue{0};
      std::uint64_t remote[4]{};
      std::uint64_t queue{PlaceRoute(buffer->data,
          static_cast<int>(buffer->data[5]), buffer->data[6], buffer->data[7],
          &incarnation, &peerQueue, remote)};
      buffer->data[0] = queue;
      buffer->data[1] = queue ? incarnation : 0;
      buffer->data[2] = peerQueue;
      buffer->data[3] = peerQueue ? incarnation : 0;
      for (int i{0}; i < 4; ++i) {
        buffer->data[4 + i] = remote[i];
      }
    });
    return rpc::RPC_SUCCESS;
  case rpcSend:
    // The answer tells the device that the message is queued.
    port.recv_and_send([](rpc::Buffer *buffer, std::uint32_t) {
      SendTo(buffer->data, buffer->data[5], buffer->data[6]);
    });
    return rpc::RPC_SUCCESS;
  case rpcAttach:
    port.recv_and_send([](rpc::Buffer *buffer, std::uint32_t) {
      const std::int64_t *h{reinterpret_cast<const std::int64_t *>(buffer->data)};
      std::uint64_t head{0};
      DeviceRing *ring{merk_mailbox_attach(h[0], h[1], h[2], h[3], h[4],
          buffer->data[6], static_cast<int>(buffer->data[5]), NewRing,
          merkurius::runtime::FreeRing, buffer->data[7], &head)};
      buffer->data[0] = reinterpret_cast<std::uint64_t>(ring);
      buffer->data[1] = head;
    });
    return rpc::RPC_SUCCESS;
  case rpcDrain:
    port.recv_and_send([](rpc::Buffer *buffer, std::uint32_t) {
      const std::int64_t *h{reinterpret_cast<const std::int64_t *>(buffer->data)};
      merk_mailbox_drain(h[0], h[1], h[2], h[3], h[4]);
    });
    return rpc::RPC_SUCCESS;
  case rpcTakeArray:
    port.recv_and_send([](rpc::Buffer *buffer, std::uint32_t) {
      const std::int64_t *h{
          reinterpret_cast<const std::int64_t *>(buffer->data)};
      std::uint64_t copy{0};
      bool found{merk_mailbox_copy_for_ring(h[0], h[1], h[2], h[3], h[4],
          CopyArrayForDevice, ReleaseForDevice, &copy)};
      buffer->data[0] = found;
      buffer->data[1] = copy;
    });
    return rpc::RPC_SUCCESS;
  case rpcChunk:
    port.recv_and_send([](rpc::Buffer *buffer, std::uint32_t) {
      std::uint64_t bytes{buffer->data[2]};
      buffer->data[0] = reinterpret_cast<std::uint64_t>(
          NewChunk(static_cast<int>(buffer->data[0]), buffer->data[1], bytes,
              buffer->data[3]));
      buffer->data[1] = bytes;
    });
    return rpc::RPC_SUCCESS;
  case rpcGiveArray:
    port.recv_and_send([](rpc::Buffer *buffer, std::uint32_t) {
      // In a fragment, as a message is. The device's copy is in host
      // memory, which it wrote before it called.
      const auto *array{
          reinterpret_cast<const std::uint64_t *>(buffer->data[0])};
      Fragment fragment;
      void *copy{fragment.Allocate(ArrayBytes(array))};
      std::memcpy(copy, array, ArrayBytes(array));
      FreePinnedChunks(reinterpret_cast<PinnedChunk *>(buffer->data[2]));
      buffer->data[0] = reinterpret_cast<std::uint64_t>(copy);
    });
    return rpc::RPC_SUCCESS;
  case rpcPinnedChunk:
    port.recv_and_send([](rpc::Buffer *buffer, std::uint32_t) {
      buffer->data[0] = reinterpret_cast<std::uint64_t>(
          NewPinnedChunk(static_cast<int>(buffer->data[0]), buffer->data[1]));
    });
    return rpc::RPC_SUCCESS;
  case rpcSendTerm:
    // The copy is in the chunks, which the send copies again.
    port.recv_and_send([](rpc::Buffer *buffer, std::uint32_t) {
      SendTo(buffer->data, buffer->data[5], buffer->data[6]);
      FreePinnedChunks(reinterpret_cast<PinnedChunk *>(buffer->data[7]));
    });
    return rpc::RPC_SUCCESS;
  case rpcTakeTerm:
    port.recv_and_send([](rpc::Buffer *buffer, std::uint32_t) {
      const std::int64_t *h{
          reinterpret_cast<const std::int64_t *>(buffer->data)};
      std::uint64_t copy{0};
      bool found{merk_mailbox_copy_for_ring(h[0], h[1], h[2], h[3], h[4],
          CopyForDevice, ReleaseForDevice, &copy)};
      buffer->data[0] = found;
      buffer->data[1] = copy;
    });
    return rpc::RPC_SUCCESS;
  default:
    return rpc::RPC_UNHANDLED_OPCODE;
  }
}

} // namespace

// A region that runs on the host sends as the device does.
extern "C" void merk_device_send(const std::uint64_t *handle,
    std::uint64_t key, std::uint64_t message) {
  SendTo(handle, key, message);
}

extern "C" void merk_device_send_array(const std::uint64_t *handle,
    std::uint64_t key, const std::uint64_t *array) {
  SendTo(handle, key, reinterpret_cast<std::uint64_t>(array));
}

// A region that runs on the host sends a message of any other type as the
// device does, by its key.
extern "C" void merk_device_send_term(const std::uint64_t *handle,
    std::uint64_t key, std::uint64_t message, const void *) {
  SendTo(handle, key, message);
}

// A region that runs on the host gives the array itself.
extern "C" std::uint64_t *merk_device_give_array(
    std::uint64_t *array, std::int64_t) {
  return array;
}

// Registers a message type that device code may send, by its key, a hash
// of its name that code generation computes. Two modules may register the
// same type; two types with the same key stop the program.
extern "C" void merk_register_message_type(
    std::uint64_t key, std::uint64_t typeInfo) {
  if (key == 0) {
    Fail("a message type's key is the empty entry's: ", key);
  }
  pthread_mutex_lock(&typesLock);
  if (2 * (typeCount + 1) > typeCapacity) {
    GrowTypes();
  }
  MessageType &slot{Slot(types, typeCapacity, key)};
  if (slot.key == 0) {
    slot = {key, typeInfo};
    ++typeCount;
  } else if (merk_compare_type_infos(slot.typeInfo, typeInfo) != 0) {
    Fail("two message types have the same key: ", key);
  }
  pthread_mutex_unlock(&typesLock);
}

// Before and after each target region, on the host, wherever the region
// runs: the last region to end frees the devices' arenas. What a region
// gives back is scalars, arrays mapped from the host and copies on the
// host of arrays it made, so nothing in the arenas outlives it.
// While the program is ending, a region neither starts nor cleans up. Its
// thread waits for the end.
static void StopIfProgramEnding() {
  if (merkurius::runtime::ProgramEnding()) {
    for (;;) {
      pause();
    }
  }
}

namespace merkurius::runtime {
std::uint64_t TeamsStallMilliseconds() { return teamsStallMilliseconds; }

bool RegionsRunning() {
  pthread_mutex_lock(&arenaLock);
  bool running{runningRegions != 0};
  pthread_mutex_unlock(&arenaLock);
  return running;
}
} // namespace merkurius::runtime

// Checks that messages were freed, for tests. When the program ends, it
// waits up to ten seconds for the regions and GPU processes still running,
// so that what their mailboxes held has gone. With MERK_CHECK_PINNED set,
// it reports how many chunks of copies of messages between the host and
// the devices are still allocated (docs/INPROGRESS.md, GPU processes
// without omp target, step 4e); with MERK_CHECK_MESSAGES, how many messages
// that were queued neither a process read nor a mailbox freed, leaving out
// those still in open mailboxes, as their processes may still run; and with
// MERK_CHECK_DEVICE_MEMORY, how many chunks of the devices' arenas and how
// many mailboxes' rings are still allocated; with MERK_CHECK_PROCESS_MEMORY,
// the most bytes of blocks that a GPU process held at once
// (device/device.cpp, Block).
namespace merkurius::runtime {
static bool Set(const char *name) {
  const char *value{std::getenv(name)};
  return value && *value;
}

bool CheckingDeviceMemory() { return Set("MERK_CHECK_DEVICE_MEMORY"); }

void CheckFreedAtEnd() {
  bool pinned{Set("MERK_CHECK_PINNED")}, messages{Set("MERK_CHECK_MESSAGES")};
  bool device{Set("MERK_CHECK_DEVICE_MEMORY")};
  bool process{Set("MERK_CHECK_PROCESS_MEMORY")};
  if (!pinned && !messages && !device && !process) {
    return;
  }
  for (int i{0}; i < 10000 && RegionsRunning(); ++i) {
    timespec millisecond{0, 1000000};
    nanosleep(&millisecond, nullptr);
  }
  std::fflush(stdout);
  if (pinned) {
    std::fprintf(stderr,
        "Merkurius runtime: %lld chunks of host memory for devices' messages "
        "are allocated\n",
        static_cast<long long>(pinnedChunks.load()));
  }
  if (messages) {
    std::fprintf(stderr,
        "Merkurius runtime: %lld messages are neither read nor freed\n",
        static_cast<long long>(HeldMessages()));
  }
  if (device) {
    pthread_mutex_lock(&arenaLock);
    std::uint64_t chunks{0};
    for (std::uint64_t i{0}; i < arenaCount; ++i) {
      chunks += arenas[i].count;
    }
    pthread_mutex_unlock(&arenaLock);
    pthread_mutex_lock(&ringsLock);
    std::uint64_t ringsLeft{ringCount};
    pthread_mutex_unlock(&ringsLock);
    std::fprintf(stderr,
        "Merkurius runtime: %llu chunks of the devices' arenas and %llu rings "
        "are allocated\n",
        static_cast<unsigned long long>(chunks),
        static_cast<unsigned long long>(ringsLeft));
  }
  if (process) {
    std::fprintf(stderr,
        "Merkurius runtime: a GPU process held at most %llu bytes of blocks at "
        "once\n",
        static_cast<unsigned long long>(processPeakBytes.load()));
  }
  if (device) {
    std::fprintf(stderr,
        "Merkurius runtime: %lld blocks of messages between GPU processes are "
        "allocated\n",
        static_cast<long long>(PlaceMessageBlocks()));
    // Only a program whose processes sent directly between GPUs.
    std::int64_t sends{0};
    std::int64_t copies{0};
    PlacePeerCounts(&sends, &copies);
    if (sends != 0 || copies != 0) {
      std::fprintf(stderr,
          "Merkurius runtime: %lld messages went directly between GPUs, and "
          "%lld of their copies were not given back\n",
          static_cast<long long>(sends), static_cast<long long>(copies));
    }
  }
}
} // namespace merkurius::runtime

// With arenaLock held, once no region or GPU process runs: the regions'
// images' arenas go. Rings go as their last users end.
static void FreeWhenIdle() { FreeArenas(); }

// A process that runs on a GPU (gpu-processes.cpp) counts as a running
// region while its kernel runs, so that a ring that it may read stays, and
// the program ends at once if main ends first. What is its own, its arena
// and its mailbox's ring, goes when it ends, before it stops counting, on a
// thread of the runtime's: its kernel's end runs on liboffload's thread,
// which must not call liboffload.
namespace merkurius::runtime {
void GpuProcessStarted() {
  pthread_mutex_lock(&arenaLock);
  ++runningRegions;
  pthread_mutex_unlock(&arenaLock);
}

void GpuProcessEnded() {
  pthread_mutex_lock(&arenaLock);
  // As the program ends, its end frees everything.
  if (--runningRegions == 0 && !ProgramEnding()) {
    FreeWhenIdle();
  }
  pthread_mutex_unlock(&arenaLock);
}

// A GPU process's arena: the words on the device where it keeps its current
// chunk and its tables, or null. The wave that runs the process clears them
// (place.h), as the device may hold stale lines of what the host writes.
void *NewProcessArena(int device) {
  return DeviceAllocate(device, sizeof(std::uint64_t) * kArenaClearWords);
}

// Frees a GPU process's arena, and the chunks it took, once it has ended.
void FreeProcessArena(int device, void *address) {
  pthread_mutex_lock(&arenaLock);
  for (std::uint64_t i{0}; i < arenaCount; ++i) {
    DeviceArena &arena{arenas[i]};
    if (arena.device == device &&
        arena.address == reinterpret_cast<std::uint64_t>(address)) {
      FreeChunks(arena);
      std::free(arena.chunks);
      arena = arenas[--arenaCount];
      break;
    }
  }
  pthread_mutex_unlock(&arenaLock);
  DeviceFree(device, address);
}

// Frees the ring of a GPU process's mailbox once its kernel has ended.
void FreeRing(int device, DeviceRing *ring) {
  pthread_mutex_lock(&ringsLock);
  for (std::uint64_t i{0}; i < ringCount; ++i) {
    if (rings[i].ring == ring) {
      rings[i] = rings[--ringCount];
      break;
    }
  }
  pthread_mutex_unlock(&ringsLock);
  DeviceFreeHost(device, ring);
}
} // namespace merkurius::runtime

// Before a target region: counts it, and gives it a slot for the cells it
// makes on a device, with the slot's next generation (device-ring.h), which
// it passes to the device (merk_device_region_enter) and back to
// merk_region_exit.
extern "C" std::int64_t merk_region_enter(void) {
  merkurius::runtime::Pin();
  pthread_mutex_lock(&arenaLock);
  while (regionSlotsTaken == kRegionSlots) {
    pthread_cond_wait(&regionSlotFreed, &arenaLock);
  }
  std::uint64_t slot{0};
  while (regionSlotTaken[slot]) {
    ++slot;
  }
  regionSlotTaken[slot] = true;
  ++regionSlotsTaken;
  ++runningRegions;
  std::uint64_t generation{regionSlotGeneration[slot] % 0xfffffffe + 1};
  regionSlotGeneration[slot] = generation;
  pthread_mutex_unlock(&arenaLock);
  // After the count, so that ExitProgram sees the region or the region sees
  // that the program is ending.
  StopIfProgramEnding();
  return static_cast<std::int64_t>(slot | generation << 32);
}

// After a target region, whose device has finished with what it made.
extern "C" void merk_region_exit(std::int64_t word) {
  std::uint64_t slot{RegionSlotNumber(static_cast<std::uint64_t>(word))};
  StopIfProgramEnding();
  merk_mailbox_region_ended(static_cast<std::uint64_t>(slot));
  pthread_mutex_lock(&arenaLock);
  FreeRegionArenas(static_cast<std::uint64_t>(slot));
  regionSlotTaken[slot] = false;
  --regionSlotsTaken;
  pthread_cond_signal(&regionSlotFreed);
  if (--runningRegions == 0) {
    FreeWhenIdle();
  }
  pthread_mutex_unlock(&arenaLock);
  merkurius::runtime::Unpin();
}

// At the start of each team of a target region that runs on the host, whose
// cells are the host's.
extern "C" void merk_device_region_enter(std::int64_t) {}

// A target teams region's num_teams, before it starts: OpenMP's is 32 bits,
// and libomptarget takes one that is not positive for its default.
extern "C" void merk_check_teams(std::int64_t teams) {
  if (teams >= 1 && teams <= INT32_MAX) {
    return;
  }
  char text[128];
  std::snprintf(text, sizeof text,
      "Software Error: target teams: the number of teams, %lld, is not from 1 "
      "to %d",
      static_cast<long long>(teams), INT32_MAX);
  merk_uncaught_exception(text);
}

// A program built for a GPU runs its target regions there or not at all
// (design document, Target regions, "Offload is mandatory"). In OpenMP's
// default mode, libomptarget runs the whole program on the host when it
// finds no device it has an image for, as on a GPU of another architecture:
// the results are right, the time is not, and nothing says so. So a program
// with offload entries sets OMP_TARGET_OFFLOAD to MANDATORY, unless it is
// set, and OMP_TARGET_OFFLOAD=DEFAULT gives back the fallback. A program
// built without --offload-arch has no entries, so its regions, which run on
// the host, are left as they are.
//
// libomp reads the variable once, when libomptarget's registration starts
// it, in a constructor of the program's with priority 101, so this one has
// priority 100, which GCC reserves for the implementation; the runtime is
// the language's implementation. An entry of .preinit_array would run
// earlier, but before libc's own initialisation, which sets environ back to
// the array the program started with, so the variable would be lost.
extern "C" __attribute__((weak)) const char __start_llvm_offload_entries[];
extern "C" __attribute__((weak)) const char __stop_llvm_offload_entries[];

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wprio-ctor-dtor"
#endif
__attribute__((constructor(100))) static void MakeOffloadMandatory() {
  const char *start{__start_llvm_offload_entries};
  const char *stop{__stop_llvm_offload_entries};
  if (start != stop) {
    setenv("OMP_TARGET_OFFLOAD", "MANDATORY", 0);
  }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

// Whether a device clause's number, a variable's, names the host, where a
// target region does not run (design document, Target regions, "No if and
// no nowait"): OpenMP 5.2's omp_initial_device, -1, or another negative
// number, and in a program with an image, omp_get_initial_device's number.
// A program without one runs its regions on the host whatever the number,
// so it takes the numbers as given, as the sequential build does.
extern "C" int omp_get_initial_device(void) __attribute__((weak));

extern "C" std::int64_t merk_device_is_host(std::int64_t device) {
  if (device < 0) {
    return 1;
  }
  const char *start{__start_llvm_offload_entries};
  const char *stop{__stop_llvm_offload_entries};
  return start != stop && omp_get_initial_device &&
      device == omp_get_initial_device();
}

// At start-up, before any region runs.
// A program that ends by C's exit while a target region or a GPU process
// runs, as a foreign_proc may end it, ends as ExitProgram ends it: without
// the exit handlers registered before this one, liboffload's and
// libomptarget's among them, which would free device memory that the
// kernels still use. They fault on it, and the plugin then aborts the
// program, so neither the status nor buffered output survived. Handlers run
// in the reverse order of their registration, and each library registers
// its teardown as it starts: libomptarget before main, liboffload when the
// first GPU process looks for the GPUs (devices.cpp). So this is registered
// after each; running it twice is harmless. glibc's on_exit, as atexit
// gives no status.
static void EndWhileRegionsRun(int status, void *) {
  if (merkurius::runtime::RegionsRunning()) {
    std::fflush(nullptr);
    std::_Exit(status);
  }
}

namespace merkurius::runtime {
void EndExitWhileRegionsRun() { on_exit(EndWhileRegionsRun, nullptr); }
} // namespace merkurius::runtime

extern "C" void merk_offload_start(void) {
  merkurius::runtime::EndExitWhileRegionsRun();
  if (const char *limit{std::getenv("MERK_DEVICE_ARENA_BYTES")}) {
    arenaLimit = std::strtoull(limit, nullptr, 10);
  }
  if (const char *stall{std::getenv("MERK_TEAMS_STALL_MILLISECONDS")}) {
    char *end{nullptr};
    unsigned long long milliseconds{std::strtoull(stall, &end, 10)};
    if (end == stall || *end != '\0' || milliseconds == 0) {
      std::fprintf(stderr,
          "Merkurius runtime: MERK_TEAMS_STALL_MILLISECONDS is not a positive "
          "number of milliseconds: %s\n",
          stall);
      merkurius::runtime::ExitProgram(1);
    }
    teamsStallMilliseconds = milliseconds;
  }
  RegisterRpcCallback(HandleOpcode);
}

// A region that runs on the host receives as receive/5 does with any:
// it waits on the mailbox, then takes its oldest message.
extern "C" int merk_device_receive(const std::uint64_t *handle,
    std::int64_t milliseconds, std::uint64_t *message) {
  const std::int64_t *h{reinterpret_cast<const std::int64_t *>(handle)};
  if (merk_mailbox_wait(h[0], h[1], h[2], h[3], h[4], 0,
          merk_mailbox_deadline(milliseconds)) <= 0) {
    return 0;
  }
  return TakeOldest(handle, *message);
}

// A region that runs on the host receives a message of any other type as
// it receives a word.
extern "C" int merk_device_receive_term(const std::uint64_t *handle,
    std::int64_t milliseconds, const void *, std::uint64_t *message) {
  return merk_device_receive(handle, milliseconds, message);
}

// A region that runs on the host receives an array as any other message.
extern "C" int merk_device_receive_array(const std::uint64_t *handle,
    std::int64_t milliseconds, std::uint64_t *message) {
  return merk_device_receive(handle, milliseconds, message);
}
