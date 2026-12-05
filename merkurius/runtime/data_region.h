//===-- runtime/data_region.h - A target data region's record ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MERKURIUS_RUNTIME_DATA_REGION_H
#define MERKURIUS_RUNTIME_DATA_REGION_H

#include <cstdint>

namespace merkurius::runtime {

struct TryFrame;

// A target data region's record, in its procedure's frame, which code
// generation fills (MLIRGenOpenMP.cpp, TargetData): its device, -1 for the
// default one, and each array's pointer and bytes as the region mapped them.
// A throw releases the mappings by them (exception.cpp), and the collector
// leaves the arrays where they are, as the device copies back to those
// addresses at the region's end (roots.cpp).
struct DataRegion {
  DataRegion *previous;
  // The innermost try when the region started: a throw to it, or past it,
  // leaves the region.
  TryFrame *innermost;
  std::int64_t device;
  std::int64_t count;
  struct {
    void *pointer;
    std::int64_t bytes;
  } arrays[];
};

// Releases the mappings of the regions a process is still in when it ends
// without unwinding, stopped or failed (process.cpp, Finish).
struct Process;
void LeaveAllDataRegions(Process *process);

} // namespace merkurius::runtime

#endif // MERKURIUS_RUNTIME_DATA_REGION_H
