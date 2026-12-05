//===------- Offload API tests - memory shared between processes ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// olMemAllocShareable, olMemExport, olMemImport, olMemImportRelease and the
// PCI address. Importing needs a second process, so these tests check what
// one process can: allocating, exporting, and what is refused.
//
//===----------------------------------------------------------------------===//

#include "../common/Fixtures.hpp"
#include <OffloadAPI.h>
#include <cstring>
#include <gtest/gtest.h>

using olMemShareTest = OffloadDeviceTest;
OFFLOAD_TESTS_INSTANTIATE_DEVICE_FIXTURE(olMemShareTest);

// Whether the device's backend shares memory between processes.
static bool SharesMemory(ol_platform_backend_t Backend) {
  return Backend == OL_PLATFORM_BACKEND_AMDGPU;
}

TEST_P(olMemShareTest, AllocAndFree) {
  void *Alloc = nullptr;
  ASSERT_SUCCESS(olMemAllocShareable(Context, Device, OL_ALLOC_TYPE_DEVICE,
                                     1 << 20, &Alloc));
  ASSERT_NE(Alloc, nullptr);
  ASSERT_SUCCESS(olMemFree(Context, Alloc));
}

// An allocation below the memory manager's size threshold, which olMemAlloc
// would carve from a larger block, is still one of its own: its base is
// itself, and its size what was asked for.
TEST_P(olMemShareTest, SmallIsWhole) {
  void *Alloc = nullptr;
  ASSERT_SUCCESS(
      olMemAllocShareable(Context, Device, OL_ALLOC_TYPE_DEVICE, 64, &Alloc));
  void *Base = nullptr;
  size_t Size = 0;
  ASSERT_SUCCESS(
      olGetMemInfo(Context, Alloc, OL_MEM_INFO_BASE, sizeof(Base), &Base));
  ASSERT_SUCCESS(
      olGetMemInfo(Context, Alloc, OL_MEM_INFO_SIZE, sizeof(Size), &Size));
  EXPECT_EQ(Base, Alloc);
  EXPECT_EQ(Size, 64u);
  if (SharesMemory(getPlatformBackend())) {
    uint8_t Handle[OL_MEM_IPC_HANDLE_SIZE];
    ASSERT_SUCCESS(olMemExport(Context, Alloc, Handle));
  }
  ASSERT_SUCCESS(olMemFree(Context, Alloc));
}

TEST_P(olMemShareTest, InvalidType) {
  void *Alloc = nullptr;
  ASSERT_ERROR(OL_ERRC_INVALID_ENUMERATION,
               olMemAllocShareable(Context, Device, OL_ALLOC_TYPE_HOST, 1024,
                                   &Alloc));
  ASSERT_ERROR(OL_ERRC_INVALID_ENUMERATION,
               olMemAllocShareable(Context, Device, OL_ALLOC_TYPE_MANAGED,
                                   1024, &Alloc));
}

TEST_P(olMemShareTest, InvalidSize) {
  void *Alloc = nullptr;
  ASSERT_ERROR(OL_ERRC_INVALID_SIZE,
               olMemAllocShareable(Context, Device, OL_ALLOC_TYPE_DEVICE, 0,
                                   &Alloc));
}

TEST_P(olMemShareTest, Export) {
  void *Alloc = nullptr;
  ASSERT_SUCCESS(olMemAllocShareable(Context, Device, OL_ALLOC_TYPE_DEVICE,
                                     1 << 20, &Alloc));
  uint8_t Handle[OL_MEM_IPC_HANDLE_SIZE];
  if (SharesMemory(getPlatformBackend())) {
    std::memset(Handle, 0, sizeof(Handle));
    ASSERT_SUCCESS(olMemExport(Context, Alloc, Handle));
    uint8_t Zero[OL_MEM_IPC_HANDLE_SIZE] = {};
    EXPECT_NE(std::memcmp(Handle, Zero, sizeof(Handle)), 0);
  } else {
    ASSERT_ERROR(OL_ERRC_UNSUPPORTED, olMemExport(Context, Alloc, Handle));
  }
  ASSERT_SUCCESS(olMemFree(Context, Alloc));
}

TEST_P(olMemShareTest, ExportFineGrained) {
  if (!SharesMemory(getPlatformBackend()))
    GTEST_SKIP() << "the backend does not share memory";
  void *Alloc = nullptr;
  ASSERT_SUCCESS(olMemAllocShareable(Context, Device,
                                     OL_ALLOC_TYPE_DEVICE_FINE_GRAINED, 4096,
                                     &Alloc));
  uint8_t Handle[OL_MEM_IPC_HANDLE_SIZE];
  ASSERT_SUCCESS(olMemExport(Context, Alloc, Handle));
  ASSERT_SUCCESS(olMemFree(Context, Alloc));
}

// Only the start of a shareable allocation is exported: not memory of
// olMemAlloc, which the memory manager may have served, and not a pointer
// into an allocation.
TEST_P(olMemShareTest, ExportRefused) {
  uint8_t Handle[OL_MEM_IPC_HANDLE_SIZE];
  void *Plain = nullptr;
  ASSERT_SUCCESS(
      olMemAlloc(Context, Device, OL_ALLOC_TYPE_DEVICE, 1024, &Plain));
  ASSERT_ERROR(OL_ERRC_INVALID_ARGUMENT, olMemExport(Context, Plain, Handle));
  ASSERT_SUCCESS(olMemFree(Context, Plain));

  void *Alloc = nullptr;
  ASSERT_SUCCESS(olMemAllocShareable(Context, Device, OL_ALLOC_TYPE_DEVICE,
                                     4096, &Alloc));
  ASSERT_ERROR(OL_ERRC_INVALID_ARGUMENT,
               olMemExport(Context, static_cast<char *>(Alloc) + 256, Handle));
  ASSERT_SUCCESS(olMemFree(Context, Alloc));
}

TEST_P(olMemShareTest, ReleaseRefused) {
  int NotAMapping = 0;
  ASSERT_ERROR(OL_ERRC_INVALID_ARGUMENT,
               olMemImportRelease(Context, &NotAMapping));
}

TEST_P(olMemShareTest, PciAddress) {
  size_t Size = 0;
  ol_result_t Result =
      olGetDeviceInfoSize(Device, OL_DEVICE_INFO_PCI_ADDRESS, &Size);
  if (getPlatformBackend() != OL_PLATFORM_BACKEND_AMDGPU) {
    if (Result != OL_SUCCESS)
      GTEST_SKIP() << "the backend gives no PCI address";
  } else {
    ASSERT_SUCCESS(Result);
  }
  std::string Address(Size, '\0');
  ASSERT_SUCCESS(olGetDeviceInfo(Device, OL_DEVICE_INFO_PCI_ADDRESS, Size,
                                 Address.data()));
  Address.resize(std::strlen(Address.c_str()));
  // domain:bus:device.function, as 0000:03:00.0.
  ASSERT_EQ(Address.size(), 12u) << Address;
  EXPECT_EQ(Address[4], ':');
  EXPECT_EQ(Address[7], ':');
  EXPECT_EQ(Address[10], '.');
}
