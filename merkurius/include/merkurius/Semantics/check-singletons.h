//===-- include/merkurius/Semantics/check-singletons.h ----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MERKURIUS_SEMANTICS_CHECK_SINGLETONS_H_
#define MERKURIUS_SEMANTICS_CHECK_SINGLETONS_H_

// The singleton-variable warnings (design document, "Singleton variables").
// A named variable of a clause that occurs only once in its scope is most
// likely a misspelling or a leftover, and one whose name starts with an
// underscore says it is unused, so its occurring more than once is warned
// about too. It runs on the parse tree, where each occurrence is in the
// source, before desugaring adds occurrences of its own.

#include "merkurius/Parser/message.h"
#include "merkurius/Parser/parse-tree.h"
#include "merkurius/Parser/token.h"

namespace merkurius::semantics {

void CheckSingletons(const parser::ParseTree &, const parser::TokenSequence &,
    parser::Messages &);

} // namespace merkurius::semantics

#endif // MERKURIUS_SEMANTICS_CHECK_SINGLETONS_H_
