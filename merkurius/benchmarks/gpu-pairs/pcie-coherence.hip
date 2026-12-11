// Whether a GPU's stores reach another reader while the writing kernel runs,
// as a direct send between GPUs needs them to (docs/INPROGRESS.md, Direct
// sends over PCIe). The owner GPU writes `round` into every word of a buffer
// in its own memory, releases at system scope and raises a flag in host
// memory; the reader waits for the flag, acquires at system scope, counts the
// words that are not `round`, and acknowledges in host memory. One wave a
// kernel, and every spin is bounded, so no kernel can hang.
//
//   pcie-coherence OWNER WORDS ROUNDS ALLOC READER WRITER
//
// OWNER, 0 or 1, is the GPU whose memory holds the buffer, of the two that
// ROCR_VISIBLE_DEVICES shows. ALLOC is hipExtMallocWithFlags' flags: 0
// coarse-grained, 1 fine-grained, 3 uncached. READER is `gpu`, a kernel on
// the other GPU that runs throughout, or `host`. WRITER is `kernel`, one
// kernel that runs throughout, or `rounds`, a kernel a round, the host
// raising the flag after each ends. It prints how many rounds and words were
// stale, and the first word the reader saw in a few rounds.
//
// 2026-12-11, a gfx1201 (GPU 0) and a gfx1030 (GPU 1) on PCIe, 1024 words,
// 2000 rounds: owner 1, uncached, reader gpu, writer kernel: half to all
// rounds stale, from run to run either all of round 1's value or the round
// before's; reader host: none; writer rounds: none. Owner 1, fine-grained or
// coarse, reader host: every round stale, up to about 20 rounds behind.
// Owner 0, uncached, reader gpu: none.
//
//   hipcc -O2 --offload-arch=gfx1201,gfx1030 pcie-coherence.hip \
//     -o pcie-coherence
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CHECK(x)                                                              \
  do {                                                                        \
    hipError_t e{x};                                                          \
    if (e != hipSuccess) {                                                    \
      std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e));             \
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

constexpr long kSpins{200000000};

// Waits for `word` to be `value`, then acquires at system scope; false if
// it waited too long.
__device__ bool WaitFor(unsigned *word, unsigned value) {
  for (long spin{0}; spin < kSpins; ++spin) {
    if (__hip_atomic_load(word, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) ==
        value) {
      __atomic_thread_fence(__ATOMIC_ACQUIRE);
      return true;
    }
    __builtin_amdgcn_s_sleep(1);
  }
  return false;
}

__device__ void Fill(unsigned *buffer, unsigned words, unsigned value) {
  for (unsigned i{threadIdx.x}; i < words; i += blockDim.x) {
    buffer[i] = value;
  }
}

__global__ void FillOnce(unsigned *buffer, unsigned words, unsigned value) {
  Fill(buffer, words, value);
}

// The writer that runs throughout; flag[1] says that it gave up waiting.
__global__ void Writer(unsigned *buffer, unsigned words, int rounds,
    unsigned *flag, unsigned *ack) {
  for (int round{1}; round <= rounds; ++round) {
    if (threadIdx.x == 0 && !WaitFor(ack, round - 1)) {
      flag[1] = 1;
    }
    __syncthreads();
    Fill(buffer, words, round);
    __syncthreads();
    if (threadIdx.x == 0) {
      __atomic_thread_fence(__ATOMIC_RELEASE);
      __hip_atomic_store(
          flag, round, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
  }
}

// The reader on the other GPU, with system-scope loads: seen[0] counts stale
// words, seen[1] stale rounds, seen[2 + round] the first word of each round.
__global__ void Reader(const unsigned *buffer, unsigned words, int rounds,
    unsigned *flag, unsigned *ack, unsigned *seen) {
  __shared__ unsigned count;
  for (int round{1}; round <= rounds; ++round) {
    if (threadIdx.x == 0) {
      count = 0;
      if (!WaitFor(flag, round)) {
        ack[1] = 1;
      }
    }
    __syncthreads();
    unsigned mine{0};
    for (unsigned i{threadIdx.x}; i < words; i += blockDim.x) {
      mine += __hip_atomic_load(&buffer[i], __ATOMIC_RELAXED,
                  __HIP_MEMORY_SCOPE_SYSTEM) != unsigned(round);
    }
    atomicAdd(&count, mine);
    __syncthreads();
    if (threadIdx.x == 0) {
      seen[2 + round] = __hip_atomic_load(
          &buffer[0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
      seen[0] += count;
      seen[1] += count != 0;
      __atomic_thread_fence(__ATOMIC_RELEASE);
      __hip_atomic_store(
          ack, round, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
  }
}

// Waits on the host for `word` to be `value`; false if it waited too long.
bool HostWait(const unsigned *word, unsigned value) {
  for (long spin{0}; spin < 4000000000L; ++spin) {
    if (__atomic_load_n(word, __ATOMIC_ACQUIRE) == value) {
      return true;
    }
  }
  return false;
}

int main(int argc, char **argv) {
  if (argc != 7) {
    std::fprintf(stderr,
        "usage: %s OWNER WORDS ROUNDS ALLOC gpu|host kernel|rounds\n",
        argv[0]);
    return 2;
  }
  int owner{std::atoi(argv[1])};
  int other{1 - owner};
  unsigned words{unsigned(std::atoi(argv[2]))};
  int rounds{std::atoi(argv[3])};
  unsigned alloc{unsigned(std::atoi(argv[4]))};
  bool hostReads{std::strcmp(argv[5], "host") == 0};
  bool writerRuns{std::strcmp(argv[6], "kernel") == 0};
  unsigned *flag, *ack, *seen;
  CHECK(hipHostMalloc(&flag, 2 * sizeof(unsigned), hipHostMallocCoherent));
  CHECK(hipHostMalloc(&ack, 2 * sizeof(unsigned), hipHostMallocCoherent));
  CHECK(hipHostMalloc(
      &seen, (rounds + 3) * sizeof(unsigned), hipHostMallocCoherent));
  std::memset(flag, 0, 2 * sizeof(unsigned));
  std::memset(ack, 0, 2 * sizeof(unsigned));
  std::memset(seen, 0, (rounds + 3) * sizeof(unsigned));
  CHECK(hipSetDevice(owner));
  unsigned *buffer;
  CHECK(hipExtMallocWithFlags(
      reinterpret_cast<void **>(&buffer), words * sizeof(unsigned), alloc));
  CHECK(hipMemset(buffer, 0, words * sizeof(unsigned)));
  CHECK(hipDeviceSynchronize());
  if (!hostReads) {
    CHECK(hipSetDevice(other));
    CHECK(hipDeviceEnablePeerAccess(owner, 0));
    Reader<<<1, 64>>>(buffer, words, rounds, flag, ack, seen);
    CHECK(hipSetDevice(owner));
  }
  if (writerRuns) {
    Writer<<<1, 64>>>(buffer, words, rounds, flag, ack);
  }
  bool gaveUp{false};
  for (int round{1}; round <= rounds && (hostReads || !writerRuns); ++round) {
    if (!writerRuns) {
      if (!HostWait(&ack[0], round - 1)) {
        gaveUp = true;
        break;
      }
      FillOnce<<<1, 64>>>(buffer, words, round);
      CHECK(hipDeviceSynchronize());
      __atomic_store_n(&flag[0], unsigned(round), __ATOMIC_RELEASE);
    }
    if (hostReads) {
      if (!HostWait(&flag[0], round)) {
        gaveUp = true;
        break;
      }
      unsigned count{0};
      for (unsigned i{0}; i < words; ++i) {
        count += __atomic_load_n(&buffer[i], __ATOMIC_RELAXED) !=
            unsigned(round);
      }
      seen[2 + round] = __atomic_load_n(&buffer[0], __ATOMIC_RELAXED);
      seen[0] += count;
      seen[1] += count != 0;
      __atomic_store_n(&ack[0], unsigned(round), __ATOMIC_RELEASE);
    }
  }
  CHECK(hipSetDevice(owner));
  CHECK(hipDeviceSynchronize());
  CHECK(hipSetDevice(other));
  CHECK(hipDeviceSynchronize());
  for (int round : {1, 2, 10, 100, 1000, rounds}) {
    if (round <= rounds) {
      std::printf("round %d: word 0 read %u\n", round, seen[2 + round]);
    }
  }
  std::printf("owner %d, %u words, alloc %u, %s reads, %s writes: %u of %d "
              "rounds stale, %u stale words%s\n",
      owner, words, alloc, hostReads ? "host" : "gpu",
      writerRuns ? "one kernel" : "a kernel a round", seen[1], rounds, seen[0],
      gaveUp || flag[1] || ack[1] ? " (gave up waiting)" : "");
  return 0;
}
