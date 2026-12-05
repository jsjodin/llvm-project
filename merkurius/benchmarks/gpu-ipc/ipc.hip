// IPC probes between two OS processes sharing GPU memory, as two nodes of
// one machine would: what the hardware and ROCr give for direct sends
// between nodes, with no Merkurius in it (docs/INPROGRESS.md, Direct sends
// between the nodes of one machine, experiment 1). Built and run as
//
//   clang -x hip -O2 --offload-arch=gfx1030 --rocm-path=/opt/rocm ipc.hip \
//     -L/opt/rocm/lib -lamdhip64 -lstdc++ -Wl,-rpath,/opt/rocm/lib -o ipc
//   ./ipc lat 10000
//
// The program forks. Each process allocates its memory, exports it with
// hipIpcGetMemHandle (ROCr's hsa_amd_ipc_memory_create), sends the handles
// to the other over a socket pair, and opens the other's. Each runs one
// wave on its own stream, limited to its own compute units: 0-3 for the
// first process, 4-7 for the second, whole work group processors, as
// merkrun's --cu-mask 0-7 splits them. Both use HIP device 0, so on a
// machine with one GPU they share it, as two nodes on the gfx1030 do; with
// IPC_DEVICES=A,B they use devices A and B. Every wait gives up after two
// seconds of the GPU's wall clock and says so, so that no kernel spins on.
//
// Modes:
//   ipc lat [rounds]        a flag ping-pong, each wave polling a
//                           fine-grained word of its own memory that the
//                           other writes
//   ipc push [words] [rounds] [coarse|fine]
//                           the first stores `words` words into the
//                           second's buffer, releases at system scope and
//                           sets a flag there; the second, which has read
//                           the buffer's old contents, acquires and checks
//                           every word, then answers with a flag
//   ipc pull [words] [rounds]
//                           the first writes its OWN coarse-grained buffer,
//                           releases and sets a flag in the second's
//                           memory; the second acquires and loads the
//                           buffer from the first's memory, and checks it

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(call)                                                          \
  do {                                                                       \
    hipError_t e_ = (call);                                                  \
    if (e_ != hipSuccess) {                                                  \
      std::fprintf(stderr, "[%d] %s: %s\n", side, #call,                     \
                   hipGetErrorString(e_));                                   \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

static int side;

// The GPU's wall clock, 100 MHz on gfx10 and gfx9.
__device__ static long Clock() {
  return static_cast<long>(__builtin_amdgcn_s_memrealtime());
}

constexpr long kGiveUp{200000000};

// Waits for `cond`, giving up after two seconds: then it sets result[1] and
// leaves the kernel.
#define WAIT(cond)                                                           \
  do {                                                                       \
    long start_ = Clock();                                                   \
    while (!(cond)) {                                                        \
      if (Clock() - start_ > kGiveUp) {                                      \
        result[1] = 1;                                                       \
        return;                                                              \
      }                                                                      \
    }                                                                        \
  } while (0)

__device__ static long LoadSystem(long *p) {
  return __scoped_atomic_load_n(p, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
}

__device__ static void StoreRelease(long *p, long v) {
  __scoped_atomic_store_n(p, v, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
}

__device__ static void AcquireSystem() {
  __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
}

// result: [0] the ticks of the timed rounds, [1] gave up, [2] wrong words.
__global__ void Lat(long *mine, long *theirs, long rounds, int first,
                    long *result) {
  if (threadIdx.x != 0) return;
  long t0 = 0;
  for (long i = 1; i <= rounds; ++i) {
    if (i == 2) t0 = Clock();
    if (first) {
      StoreRelease(theirs, i);
      WAIT(LoadSystem(mine) == i);
    } else {
      WAIT(LoadSystem(mine) == i);
      StoreRelease(theirs, i);
    }
    AcquireSystem();
  }
  result[0] = Clock() - t0;
}

// The first writes `buffer` (the second's, or its own for a pull) with
// round i's values and sets the second's flag; the second checks `buffer`
// (its own, or the first's) and answers on the first's flag.
__global__ void Move(long *mine, long *theirs, long *buffer, long words,
                     long rounds, int first, long *result) {
  int lane = threadIdx.x;
  int lanes = blockDim.x;
  __shared__ long wrong;
  __shared__ long gaveUp;
  if (lane == 0) { wrong = 0; gaveUp = 0; }
  __syncthreads();
  long t0 = 0;
  for (long i = 1; i <= rounds; ++i) {
    if (i == 2) t0 = Clock();
    if (first) {
      for (long w = lane; w < words; w += lanes) buffer[w] = i * 1000003 + w;
      __syncthreads();
      if (lane == 0) {
        StoreRelease(theirs, i);
        long start = Clock();
        while (LoadSystem(mine) != i) {
          if (Clock() - start > kGiveUp) { gaveUp = 1; break; }
        }
        AcquireSystem();
      }
      __syncthreads();
      if (gaveUp) break;
    } else {
      // Bring the old contents into this GPU's caches first.
      long sum = 0;
      for (long w = lane; w < words; w += lanes) sum += buffer[w];
      if (sum == 42) result[3] = sum;
      __syncthreads();
      if (lane == 0) {
        long start = Clock();
        while (LoadSystem(mine) != i) {
          if (Clock() - start > kGiveUp) { gaveUp = 1; break; }
        }
      }
      __syncthreads();
      if (gaveUp) break;
      AcquireSystem();
      long bad = 0;
      for (long w = lane; w < words; w += lanes) {
        if (buffer[w] != i * 1000003 + w) ++bad;
      }
      if (bad) atomicAdd(reinterpret_cast<unsigned long long *>(&wrong), bad);
      __syncthreads();
      if (lane == 0) StoreRelease(theirs, i);
    }
  }
  if (lane == 0) {
    result[0] = Clock() - t0;
    result[1] = gaveUp;
    result[2] = wrong;
  }
}

static void SendAll(int fd, const void *data, size_t bytes) {
  const char *p = static_cast<const char *>(data);
  while (bytes) {
    ssize_t n = write(fd, p, bytes);
    if (n <= 0) { std::perror("write"); std::exit(1); }
    p += n; bytes -= n;
  }
}

static void ReceiveAll(int fd, void *data, size_t bytes) {
  char *p = static_cast<char *>(data);
  while (bytes) {
    ssize_t n = read(fd, p, bytes);
    if (n <= 0) { std::fprintf(stderr, "[%d] the other process ended\n", side); std::exit(1); }
    p += n; bytes -= n;
  }
}

static void Barrier(int fd) {
  char c = 'b';
  SendAll(fd, &c, 1);
  ReceiveAll(fd, &c, 1);
}

static int Device(int which) {
  const char *devices = std::getenv("IPC_DEVICES");
  if (!devices) return 0;
  int a = 0, b = 0;
  if (std::sscanf(devices, "%d,%d", &a, &b) != 2) return 0;
  return which ? b : a;
}

static int Run(int fd, const std::string &mode, long words, long rounds,
               bool fineBuffer) {
  int first = side == 0;
  CHECK(hipSetDevice(Device(side)));
  uint32_t mask = first ? 0x0fu : 0xf0u;
  hipStream_t stream;
  CHECK(hipExtStreamCreateWithCUMask(&stream, 1, &mask));

  long *flag, *buffer, *result;
  CHECK(hipExtMallocWithFlags(reinterpret_cast<void **>(&flag), 4096,
                              hipDeviceMallocFinegrained));
  CHECK(hipMemset(flag, 0, 4096));
  size_t bufferBytes = static_cast<size_t>(words > 0 ? words : 1) * 8;
  bufferBytes = (bufferBytes + 4095) / 4096 * 4096;
  if (fineBuffer) {
    CHECK(hipExtMallocWithFlags(reinterpret_cast<void **>(&buffer),
                                bufferBytes, hipDeviceMallocFinegrained));
  } else {
    CHECK(hipMalloc(reinterpret_cast<void **>(&buffer), bufferBytes));
  }
  CHECK(hipMemset(buffer, 0, bufferBytes));
  CHECK(hipHostMalloc(reinterpret_cast<void **>(&result), 64,
                      hipHostMallocCoherent));
  std::memset(result, 0, 64);
  CHECK(hipDeviceSynchronize());

  hipIpcMemHandle_t handles[2];
  CHECK(hipIpcGetMemHandle(&handles[0], flag));
  CHECK(hipIpcGetMemHandle(&handles[1], buffer));
  hipIpcMemHandle_t theirHandles[2];
  SendAll(fd, handles, sizeof handles);
  ReceiveAll(fd, theirHandles, sizeof theirHandles);
  long *theirFlag, *theirBuffer;
  CHECK(hipIpcOpenMemHandle(reinterpret_cast<void **>(&theirFlag),
                            theirHandles[0], hipIpcMemLazyEnablePeerAccess));
  CHECK(hipIpcOpenMemHandle(reinterpret_cast<void **>(&theirBuffer),
                            theirHandles[1], hipIpcMemLazyEnablePeerAccess));
  Barrier(fd);

  if (mode == "lat") {
    hipLaunchKernelGGL(Lat, dim3(1), dim3(32), 0, stream, flag, theirFlag,
                       rounds, first, result);
  } else {
    // A push writes the second's buffer; a pull, the first's own, which
    // the second loads from the first's memory. The second always checks
    // the buffer that was written.
    long *target = mode == "push" ? (first ? theirBuffer : buffer)
                                  : (first ? buffer : theirBuffer);
    hipLaunchKernelGGL(Move, dim3(1), dim3(256), 0, stream, flag, theirFlag,
                       target, words, rounds, first, result);
  }
  CHECK(hipStreamSynchronize(stream));
  int wallRate = 0;
  CHECK(hipDeviceGetAttribute(&wallRate, hipDeviceAttributeWallClockRate,
                              Device(side)));
  double us = result[0] / (wallRate / 1000.0) / (rounds > 1 ? rounds - 1 : 1);
  if (first) {
    std::printf("%s", mode.c_str());
    if (mode != "lat") std::printf(" %ld words %s", words,
                                   fineBuffer ? "fine" : "coarse");
    std::printf(": %ld rounds, %.2f us a round trip, %s\n", rounds, us,
                result[1] ? "GAVE UP" : "done");
    std::fflush(stdout);
  }
  Barrier(fd);
  long theirs[3];
  long ours[3] = {result[0], result[1], result[2]};
  SendAll(fd, ours, sizeof ours);
  ReceiveAll(fd, theirs, sizeof theirs);
  if (first && mode != "lat") {
    std::printf("  second: %ld wrong words, %s\n", theirs[2],
                theirs[1] ? "GAVE UP" : "done");
  }
  Barrier(fd);
  CHECK(hipIpcCloseMemHandle(theirFlag));
  CHECK(hipIpcCloseMemHandle(theirBuffer));
  Barrier(fd);
  return result[1] || (!first && result[2]) ? 1 : 0;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: ipc lat [rounds] | push [words] [rounds] "
                         "[coarse|fine] | pull [words] [rounds]\n");
    return 2;
  }
  std::string mode = argv[1];
  long words = 0, rounds = 1000;
  bool fine = false;
  if (mode == "lat") {
    if (argc > 2) rounds = std::atol(argv[2]);
  } else if (mode == "push" || mode == "pull") {
    words = argc > 2 ? std::atol(argv[2]) : 512;
    if (argc > 3) rounds = std::atol(argv[3]);
    fine = argc > 4 && std::string(argv[4]) == "fine";
  } else {
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 2;
  }
  int fds[2];
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) {
    std::perror("socketpair");
    return 1;
  }
  // Fork before HIP starts: each process has its own runtime, as a node.
  pid_t child = fork();
  if (child == 0) {
    side = 1;
    close(fds[0]);
    return Run(fds[1], mode, words, rounds, fine);
  }
  side = 0;
  close(fds[1]);
  int status = Run(fds[0], mode, words, rounds, fine);
  int childStatus = 0;
  waitpid(child, &childStatus, 0);
  return status || !WIFEXITED(childStatus) || WEXITSTATUS(childStatus);
}
