//===-- runtime/machine.h - This machine and this binary --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// What two nodes compare before they share memory directly
// (docs/INPROGRESS.md, Direct sends between the nodes of one machine,
// point 1): whether they run on one machine, and whether they run one
// binary.
//
//===----------------------------------------------------------------------===//

#ifndef MERKURIUS_RUNTIME_MACHINE_H_
#define MERKURIUS_RUNTIME_MACHINE_H_

#include <cstddef>
#include <cstdint>

namespace merkurius::runtime {

constexpr std::size_t kMachineIdBytes{16};
constexpr std::size_t kBinaryIdBytes{20};

// This machine and boot: Linux's boot_id, which differs between machines and
// between boots, and is the same in every container of one host. False if
// it cannot be read.
bool MachineId(std::uint8_t (&id)[kMachineIdBytes]);

// This binary: its GNU build id, which merkc's links give it, padded with
// zeros or cut to kBinaryIdBytes; or, for a binary without one, a hash of
// the executable's bytes. False if neither can be had.
bool BinaryId(std::uint8_t (&id)[kBinaryIdBytes]);

// A GPU's identity on this machine: the machine id and the device's PCI
// address, as "0000:03:00.0". PCI addresses repeat between machines, and the
// gfx1030 has no UUID, so neither alone names a GPU.
struct GpuIdentity {
  std::uint8_t machine[kMachineIdBytes];
  char pci[32];
};

// The identity of GPU `device`: false if its machine or PCI address is not
// known.
bool IdentityOfGpu(int device, GpuIdentity &identity);

// Whether two identities are one GPU.
bool SameGpu(const GpuIdentity &a, const GpuIdentity &b);

// How kernels on two GPUs of this machine reach each other's memory.
// kSameGpu: they are one GPU, as for two nodes that share one, whose kernels
// reach its memory as their own. kFabric: over a GPU fabric only, xGMI, as
// between the dies of an MI250, where AMD supports direct access and
// coherence holds while kernels run. kPcie: over PCIe, through the CPU's
// root complex or a switch, as between two consumer cards, where it does
// not on every card (docs/INPROGRESS.md, Direct sends over PCIe).
enum class GpuLink { kSameGpu, kFabric, kPcie };

// The link between the GPUs of PCI addresses `a` and `b`, as "0000:43:00.0":
// kSameGpu if they are one address; else from the KFD topology
// (/sys/class/kfd), kFabric if it has an xGMI link
// between them, direct or through other GPUs; kPcie otherwise, also when it
// does not know either GPU, as on a machine without the amdgpu driver's
// topology.
GpuLink LinkBetween(const char *a, const char *b);

} // namespace merkurius::runtime

#endif // MERKURIUS_RUNTIME_MACHINE_H_
