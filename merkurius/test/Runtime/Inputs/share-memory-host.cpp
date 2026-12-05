// The host of share-memory-gpu.test: memory shared between two processes of
// one machine through liboffload (olMemAllocShareable, olMemExport,
// olMemImport and olMemImportRelease, this fork's), as two nodes share it
// (docs/INPROGRESS.md, Direct sends between the nodes of one machine).
//
// The program forks before liboffload starts, so each process has its own,
// as a node does, and each takes four compute units of the first GPU, 0-3
// and 4-7. Each makes a fine-grained word of 64 bytes, below the memory
// manager's size threshold, and a coarse-grained buffer, exports both, and
// sends the handles to the other over a socket pair, which imports them.
// Then their kernels play `rounds` round trips of ping-pong, each polling
// its own word, which the other writes through its mapping; and the first
// copies a pattern into the second's buffer through its mapping, which the
// second reads back from its own memory.
#include "../../../runtime/liboffload.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

int side;
ol_device_handle_t gpu{nullptr};

bool FindGpu(ol_device_handle_t device, void *) {
  ol_platform_handle_t platform;
  std::uint32_t backend{0};
  if (olGetDeviceInfo(device, kOlDeviceInfoPlatform, sizeof platform,
          &platform) == nullptr &&
      olGetPlatformInfo(platform, kOlPlatformInfoBackend, sizeof backend,
          &backend) == nullptr &&
      backend == kOlPlatformBackendAmdgpu) {
    gpu = device;
    return false;
  }
  return true;
}

void Check(ol_result_t result, const char *what) {
  if (result) {
    std::printf("[%d] %s: %s\n", side, what, result->details);
    std::fflush(stdout);
    std::_Exit(1);
  }
}

void SendAll(int fd, const void *data, std::size_t bytes) {
  const char *p{static_cast<const char *>(data)};
  while (bytes) {
    ssize_t n{write(fd, p, bytes)};
    if (n <= 0)
      std::_Exit(1);
    p += n;
    bytes -= static_cast<std::size_t>(n);
  }
}

void ReceiveAll(int fd, void *data, std::size_t bytes) {
  char *p{static_cast<char *>(data)};
  while (bytes) {
    ssize_t n{read(fd, p, bytes)};
    if (n <= 0) {
      std::printf("[%d] the other process ended\n", side);
      std::_Exit(1);
    }
    p += n;
    bytes -= static_cast<std::size_t>(n);
  }
}

void Barrier(int fd) {
  char c{'b'};
  SendAll(fd, &c, 1);
  ReceiveAll(fd, &c, 1);
}

constexpr std::size_t kWordBytes{64};
constexpr std::size_t kBufferBytes{1 << 20};

int Run(int fd, const std::vector<char> &image, std::uint32_t rounds) {
  bool first{side == 0};
  // Each process's queues take its own units, as merkrun's --cu-mask 0-7
  // gives two nodes.
  setenv("LIBOMPTARGET_AMDGPU_CU_MASK", first ? "0-3" : "4-7", 1);
  Check(olInit(nullptr), "olInit");
  Check(olIterateDevices(FindGpu, nullptr), "olIterateDevices");
  if (!gpu) {
    std::printf("no GPU\n");
    return 1;
  }
  ol_context_handle_t context;
  Check(olCreateContext(1, &gpu, &context), "olCreateContext");
  ol_program_handle_t program;
  Check(olCreateProgram(context, gpu, image.data(), image.size(), &program),
      "olCreateProgram");
  ol_queue_handle_t queue;
  Check(olCreateQueue(context, gpu, &queue), "olCreateQueue");

  void *word, *buffer;
  Check(olMemAllocShareable(context, gpu, kOlAllocTypeDeviceFineGrained,
            kWordBytes, &word),
      "olMemAllocShareable");
  Check(olMemAllocShareable(context, gpu, kOlAllocTypeDevice, kBufferBytes,
            &buffer),
      "olMemAllocShareable");
  std::vector<char> zeros(kBufferBytes, 0);
  Check(olMemcpy(queue, word, gpu, zeros.data(), nullptr, kWordBytes),
      "olMemcpy");
  Check(olMemcpy(queue, buffer, gpu, zeros.data(), nullptr, kBufferBytes),
      "olMemcpy");
  Check(olSyncQueue(queue), "olSyncQueue");

  unsigned char handles[2][kOlMemIpcHandleSize], theirs[2][kOlMemIpcHandleSize];
  Check(olMemExport(context, word, handles[0]), "olMemExport");
  Check(olMemExport(context, buffer, handles[1]), "olMemExport");
  char address[32]{}, theirAddress[32]{};
  Check(olGetDeviceInfo(gpu, kOlDeviceInfoPciAddress, sizeof address, address),
      "olGetDeviceInfo");
  SendAll(fd, handles, sizeof handles);
  SendAll(fd, address, sizeof address);
  ReceiveAll(fd, theirs, sizeof theirs);
  ReceiveAll(fd, theirAddress, sizeof theirAddress);
  void *theirWord, *theirBuffer;
  Check(olMemImport(context, gpu, theirs[0], kWordBytes, &theirWord),
      "olMemImport");
  Check(olMemImport(context, gpu, theirs[1], kBufferBytes, &theirBuffer),
      "olMemImport");
  Barrier(fd);

  // Ping-pong: each polls its own word, which the other writes through its
  // mapping.
  void *stuck;
  Check(olMemAllocHost(context, gpu, 64, &stuck), "olMemAllocHost");
  *static_cast<std::uint32_t *>(stuck) = 0;
  ol_symbol_handle_t kernel;
  Check(olGetSymbol(program, "fine_ping", kOlSymbolKindKernel, &kernel),
      "olGetSymbol");
  std::uint32_t firstWord{first ? 1u : 0u};
  void *arguments[]{&word, &theirWord, &rounds, &firstWord, &stuck};
  std::size_t sizes[]{sizeof(void *), sizeof(void *), sizeof rounds,
      sizeof firstWord, sizeof(void *)};
  ol_kernel_launch_size_args_t size{1, {1, 1, 1}, {64, 1, 1}, 0};
  Check(olLaunchKernel(queue, gpu, kernel, &size, nullptr, 5, arguments,
            sizes),
      "olLaunchKernel");
  Check(olSyncQueue(queue), "olSyncQueue");
  bool wasStuck{*static_cast<std::uint32_t *>(stuck) != 0};
  bool theirStuck{false};
  SendAll(fd, &wasStuck, sizeof wasStuck);
  ReceiveAll(fd, &theirStuck, sizeof theirStuck);

  // The first writes a pattern into the second's buffer through its
  // mapping; the second reads its own buffer.
  std::vector<std::uint32_t> pattern(kBufferBytes / 4);
  for (std::size_t i{0}; i < pattern.size(); ++i)
    pattern[i] = static_cast<std::uint32_t>(i * 2654435761u);
  if (first) {
    Check(olMemcpy(queue, theirBuffer, gpu, pattern.data(), nullptr,
              kBufferBytes),
        "olMemcpy");
    Check(olSyncQueue(queue), "olSyncQueue");
  }
  Barrier(fd);
  bool right{true};
  if (!first) {
    std::vector<std::uint32_t> back(kBufferBytes / 4);
    Check(olMemcpy(queue, back.data(), nullptr, buffer, gpu, kBufferBytes),
        "olMemcpy");
    Check(olSyncQueue(queue), "olSyncQueue");
    right = back == pattern;
  }
  bool theirRight{true};
  SendAll(fd, &right, sizeof right);
  ReceiveAll(fd, &theirRight, sizeof theirRight);

  if (first) {
    std::printf("same PCI address: %s\n",
        std::strcmp(address, theirAddress) == 0 && address[0] ? "yes" : "no");
    std::printf("%u round trips through each other's words: %s\n", rounds,
        wasStuck || theirStuck ? "stuck" : "done");
    std::printf("%zu bytes copied into the other's buffer: %s\n",
        kBufferBytes, theirRight ? "right" : "wrong");
    std::fflush(stdout);
  }

  // Neither frees what the other still maps.
  Check(olMemImportRelease(context, theirWord), "olMemImportRelease");
  Check(olMemImportRelease(context, theirBuffer), "olMemImportRelease");
  Barrier(fd);
  Check(olMemFree(context, stuck), "olMemFree");
  Check(olMemFree(context, word), "olMemFree");
  Check(olMemFree(context, buffer), "olMemFree");
  return wasStuck || theirStuck || !theirRight || !right;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 3) {
    std::printf("usage: %s image rounds\n", argv[0]);
    return 1;
  }
  std::uint32_t rounds{static_cast<std::uint32_t>(std::atoi(argv[2]))};
  std::FILE *file{std::fopen(argv[1], "rb")};
  if (!file) {
    std::printf("cannot open %s\n", argv[1]);
    return 1;
  }
  std::vector<char> image;
  for (int c; (c = std::fgetc(file)) != EOF;)
    image.push_back(static_cast<char>(c));
  std::fclose(file);

  int fds[2];
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0)
    return 1;
  std::fflush(stdout);
  pid_t child{fork()};
  if (child == 0) {
    side = 1;
    close(fds[0]);
    std::_Exit(Run(fds[1], image, rounds));
  }
  side = 0;
  close(fds[1]);
  int status{Run(fds[0], image, rounds)};
  int childStatus{0};
  waitpid(child, &childStatus, 0);
  return status || !WIFEXITED(childStatus) || WEXITSTATUS(childStatus);
}
