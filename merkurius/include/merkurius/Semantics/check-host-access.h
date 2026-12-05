//===-- include/merkurius/Semantics/check-host-access.h ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MERKURIUS_SEMANTICS_CHECK_HOST_ACCESS_H_
#define MERKURIUS_SEMANTICS_CHECK_HOST_ACCESS_H_

// That the host does not use an array a target data region maps, in the
// region's goal (design document, Target regions, "Data regions", The host
// does not touch a mapped array). The device's copy is the array's for the
// goal's extent: a host write would be overwritten by the copy back at the
// region's end, and a host read would see the elements from before the
// region, but only on a GPU, so tests without one cannot find it. Host array
// accesses carry no check, so the use is excluded at compile time.
//
// Each procedure of the module gets a summary: which of its input arguments
// its host part uses the elements of, as an operation on the array, a call
// that uses them, an escape into a term or a closure, a closure call, or a
// unification that tests it. A target region's goal is not the host part.
// The summaries are found together, as procedures may be recursive. Then each
// data region's goal is walked: a host use of a mapped array, or of a version
// of it, is an error that names the array and where its elements are used.
// A procedure of another module has no summary, so passing it a mapped array
// is a use, but for the array operations that read only the header. It runs
// on the bodies that determinism analysis builds, if there are no errors.

#include "merkurius/Parser/message.h"
#include "merkurius/Parser/token.h"
#include "merkurius/Semantics/check-determinism.h"
#include "merkurius/Semantics/check-modes.h"

namespace merkurius::semantics {

// `mmcUniqueness`: arrays may have aliases, which the check does not follow,
// so it warns that it is not a guarantee.
void CheckHostAccess(const parser::TokenSequence &, ModeChecking &,
    const DeterminismChecking &, bool mmcUniqueness,
    parser::Messages &);

} // namespace merkurius::semantics

#endif // MERKURIUS_SEMANTICS_CHECK_HOST_ACCESS_H_
