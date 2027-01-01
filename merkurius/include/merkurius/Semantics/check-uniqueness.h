//===-- include/merkurius/Semantics/check-uniqueness.h ----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MERKURIUS_SEMANTICS_CHECK_UNIQUENESS_H_
#define MERKURIUS_SEMANTICS_CHECK_UNIQUENESS_H_

// Uniqueness checking (design document, "Semantic analysis", pass 6): the
// second phase of unique mode analysis, which needs to know where
// backtracking can happen, and so runs after determinism analysis, on the
// bodies it built (Overton 2003, section 3.2). "A value is not
// considered `unique' if it might be needed on backtracking" (reference
// manual, "Unique modes"): a unique value that a goal may need when it is
// run again on backtracking is mostly_unique there, so that a call that
// would update it destructively, or a head variable that must end unique,
// is a mode error, as in mmc. A value is needed so
//
// - after a goal that can succeed more than once, if it was bound before
//   the goal and is used after it, since backtracking into the goal runs
//   what follows again, or if a call so made it, since the callee may need
//   it to find its next solution; where only the first solution is
//   wanted, only if a goal after it there can fail;
// - in a disjunction that can succeed more than once, if it was bound
//   before the disjunction and is used in it, as mmc makes it, since a
//   later branch may run after one has used it; where only its first
//   solution is wanted, or it has at most one, in a branch that can fail
//   and uses it;
// - in the condition of an if-then-else, if the else part uses it too
//   and the condition clobbers it or what it makes from it, but no
//   longer once the condition has succeeded;
// - after an if-then-else, if it was bound before it and is used after
//   it, as for each of its parts;
// - in a negated goal, if it is used after the negation.
//
// A promise_equivalent_solutions or arbitrary scope, and a goal with no
// outputs, commits to its first solution, so that what follows it is not
// run again on backtracking into it. A value made from
// one that is mostly_unique, by an assignment or a construction, or taken
// from one, by a deconstruction, is mostly_unique too. A lambda expression's
// body is checked where it is, as a procedure of its own, a closure as a
// lambda expression whose body calls its procedure, and a higher-order
// call's arguments against its term's modes. Goals whose end mode
// analysis does not reach are left out. Only procedures whose modes and
// determinisms were checked are, and only the first error of each is
// reported, as in mmc's first phase.

#include "merkurius/Parser/message.h"
#include "merkurius/Parser/token.h"
#include "merkurius/Semantics/check-determinism.h"
#include "merkurius/Semantics/check-modes.h"

namespace merkurius::semantics {

// With `mmc`, as mmc does, which misses some values an if-then-else needs
// (see the design document's register).
//
// Each error at an argument of a call to an inferred procedure, mostly
// unique where the procedure's mode first inferred wants it unique, also
// gives that argument, by predicate and position. Mode checking again with
// those inferred shared (ModeCheckOptions::sharedArguments) can accept the
// module: a loop's predicate inferred from a call with a literal list is
// first inferred (di, uo), which a body that leaves a choice point does
// not allow.
//
// With `loops`, an error in a loop's predicates names the loop by its line
// and the clause that holds it, not the translation's predicate (design
// document, "Loops", Errors).
std::set<std::pair<const Symbol *, unsigned>> CheckUniqueness(
    const parser::TokenSequence &, ModeChecking &, const DeterminismChecking &,
    parser::Messages &, bool mmc = false,
    const LoopTranslation *loops = nullptr);

} // namespace merkurius::semantics
#endif // MERKURIUS_SEMANTICS_CHECK_UNIQUENESS_H_
