//===-- runtime/machine.cpp - This machine and this binary ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "machine.h"
#include "devices.h"
#include <cstdio>
#include <cstring>
#include <elf.h>
#include <fcntl.h>
#include <link.h>
#include <pthread.h>
#include <unistd.h>

namespace merkurius::runtime {
namespace {

int HexDigit(char c) {
  if (c >= '0' && c <= '9') {
    return c - '0';
  }
  if (c >= 'a' && c <= 'f') {
    return c - 'a' + 10;
  }
  if (c >= 'A' && c <= 'F') {
    return c - 'A' + 10;
  }
  return -1;
}

// The build id of the program itself, the first object dl_iterate_phdr
// gives, from its PT_NOTE segments.
struct BuildId {
  std::uint8_t bytes[kBinaryIdBytes];
  bool found;
};

int FindBuildId(dl_phdr_info *info, std::size_t, void *data) {
  auto *result{static_cast<BuildId *>(data)};
  for (int i{0}; i < info->dlpi_phnum; ++i) {
    const ElfW(Phdr) &header{info->dlpi_phdr[i]};
    if (header.p_type != PT_NOTE) {
      continue;
    }
    const auto *at{reinterpret_cast<const std::uint8_t *>(
        info->dlpi_addr + header.p_vaddr)};
    const std::uint8_t *end{at + header.p_memsz};
    while (at + sizeof(ElfW(Nhdr)) <= end) {
      const auto *note{reinterpret_cast<const ElfW(Nhdr) *>(at)};
      const std::uint8_t *name{at + sizeof(ElfW(Nhdr))};
      const std::uint8_t *desc{name + ((note->n_namesz + 3) & ~3u)};
      if (note->n_type == NT_GNU_BUILD_ID && note->n_namesz == 4 &&
          std::memcmp(name, "GNU", 4) == 0 && desc + note->n_descsz <= end) {
        std::size_t n{note->n_descsz < kBinaryIdBytes ? note->n_descsz
                                                      : kBinaryIdBytes};
        std::memcpy(result->bytes, desc, n);
        result->found = true;
        return 1;
      }
      at = desc + ((note->n_descsz + 3) & ~3u);
    }
  }
  // Only the program: a library's build id would not name the binary.
  return 1;
}

// FNV-1a over the executable's bytes, in kBinaryIdBytes: the first eight
// bytes are the hash, the next eight the length.
bool HashExecutable(std::uint8_t (&id)[kBinaryIdBytes]) {
  int file{open("/proc/self/exe", O_RDONLY | O_CLOEXEC)};
  if (file < 0) {
    return false;
  }
  std::uint64_t hash{0xcbf29ce484222325u};
  std::uint64_t length{0};
  std::uint8_t buffer[65536];
  for (;;) {
    ssize_t n{read(file, buffer, sizeof buffer)};
    if (n < 0) {
      close(file);
      return false;
    }
    if (n == 0) {
      break;
    }
    for (ssize_t i{0}; i < n; ++i) {
      hash = (hash ^ buffer[i]) * 0x100000001b3u;
    }
    length += static_cast<std::uint64_t>(n);
  }
  close(file);
  std::memset(id, 0, kBinaryIdBytes);
  std::memcpy(id, &hash, 8);
  std::memcpy(id + 8, &length, 8);
  return true;
}

pthread_once_t binaryOnce = PTHREAD_ONCE_INIT;
std::uint8_t binaryId[kBinaryIdBytes];
bool binaryKnown{false};

void ComputeBinaryId() {
  BuildId build{{}, false};
  dl_iterate_phdr(FindBuildId, &build);
  if (build.found) {
    std::memcpy(binaryId, build.bytes, kBinaryIdBytes);
    binaryKnown = true;
  } else {
    binaryKnown = HashExecutable(binaryId);
  }
}

} // namespace

bool MachineId(std::uint8_t (&id)[kMachineIdBytes]) {
  std::FILE *file{std::fopen("/proc/sys/kernel/random/boot_id", "re")};
  if (!file) {
    return false;
  }
  char text[64]{};
  bool read{std::fgets(text, sizeof text, file) != nullptr};
  std::fclose(file);
  if (!read) {
    return false;
  }
  // A UUID: 32 hex digits and four dashes.
  std::size_t n{0};
  int high{-1};
  for (const char *c{text}; *c && *c != '\n'; ++c) {
    if (*c == '-') {
      continue;
    }
    int digit{HexDigit(*c)};
    if (digit < 0 || n == kMachineIdBytes) {
      return false;
    }
    if (high < 0) {
      high = digit;
    } else {
      id[n++] = static_cast<std::uint8_t>(high << 4 | digit);
      high = -1;
    }
  }
  return n == kMachineIdBytes && high < 0;
}

bool BinaryId(std::uint8_t (&id)[kBinaryIdBytes]) {
  pthread_once(&binaryOnce, ComputeBinaryId);
  if (binaryKnown) {
    std::memcpy(id, binaryId, kBinaryIdBytes);
  }
  return binaryKnown;
}

bool IdentityOfGpu(int device, GpuIdentity &identity) {
  std::memset(&identity, 0, sizeof identity);
  return MachineId(identity.machine) && DevicePciAddress(device, identity.pci);
}

bool SameGpu(const GpuIdentity &a, const GpuIdentity &b) {
  return std::memcmp(a.machine, b.machine, kMachineIdBytes) == 0 &&
      std::strncmp(a.pci, b.pci, sizeof a.pci) == 0;
}

} // namespace merkurius::runtime
