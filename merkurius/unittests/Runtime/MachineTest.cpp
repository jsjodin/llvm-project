//===-- unittests/Runtime/MachineTest.cpp ---------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// What nodes compare before they share memory (runtime/machine.h): the
// machine id is boot_id's bytes and the same on each read; the binary id is
// the same on each call and not all zeros; and two GPUs are one only if both
// their machine and their PCI address are.
//
//===----------------------------------------------------------------------===//

#include "machine.h"
#include "gtest/gtest.h"
#include <cstdio>
#include <cstring>

using namespace merkurius::runtime;

namespace {

TEST(MachineTest, MachineIdIsBootId) {
  std::uint8_t id[kMachineIdBytes];
  ASSERT_TRUE(MachineId(id));
  std::uint8_t again[kMachineIdBytes];
  ASSERT_TRUE(MachineId(again));
  EXPECT_EQ(std::memcmp(id, again, kMachineIdBytes), 0);

  std::FILE *file{std::fopen("/proc/sys/kernel/random/boot_id", "r")};
  ASSERT_NE(file, nullptr);
  char text[64]{};
  ASSERT_NE(std::fgets(text, sizeof text, file), nullptr);
  std::fclose(file);
  char hex[2 * kMachineIdBytes + 1];
  for (std::size_t i{0}; i < kMachineIdBytes; ++i) {
    std::snprintf(hex + 2 * i, 3, "%02x", id[i]);
  }
  std::string digits;
  for (const char *c{text}; *c && *c != '\n'; ++c) {
    if (*c != '-') {
      digits += *c;
    }
  }
  EXPECT_EQ(digits, hex);
}

TEST(MachineTest, BinaryIdIsStable) {
  std::uint8_t id[kBinaryIdBytes];
  ASSERT_TRUE(BinaryId(id));
  std::uint8_t again[kBinaryIdBytes];
  ASSERT_TRUE(BinaryId(again));
  EXPECT_EQ(std::memcmp(id, again, kBinaryIdBytes), 0);
  std::uint8_t zeros[kBinaryIdBytes]{};
  EXPECT_NE(std::memcmp(id, zeros, kBinaryIdBytes), 0);
}

TEST(MachineTest, SameGpuNeedsMachineAndAddress) {
  GpuIdentity a{};
  ASSERT_TRUE(MachineId(a.machine));
  std::snprintf(a.pci, sizeof a.pci, "0000:03:00.0");
  GpuIdentity b{a};
  EXPECT_TRUE(SameGpu(a, b));
  std::snprintf(b.pci, sizeof b.pci, "0000:04:00.0");
  EXPECT_FALSE(SameGpu(a, b));
  // Another machine with a GPU at the same bus address.
  GpuIdentity c{a};
  c.machine[0] ^= 1;
  EXPECT_FALSE(SameGpu(a, c));
}

} // namespace
