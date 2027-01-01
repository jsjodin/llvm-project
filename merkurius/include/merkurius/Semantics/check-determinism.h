//===-- include/merkurius/Semantics/check-determinism.h ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MERKURIUS_SEMANTICS_CHECK_DETERMINISM_H_
#define MERKURIUS_SEMANTICS_CHECK_DETERMINISM_H_

// Determinism analysis (design document, "Semantic analysis", pass 5).
// It works on the body of each procedure that mode analysis checked,
// in the form mmc gives it after mode analysis: one set of variables
// for the procedure, its clauses the branches of a disjunction that
// bind the head variables, HeadVar__N, its conjunctions in execution
// order, and each unification of a bound X with f(Y1, ..., Yn) a
// deconstruction into distinct new variables, each followed by a test
// of the new variable and the argument it stands for if that was
// bound. Switch detection turns a disjunction whose branches test a
// variable bound before it against different functors into a switch
// (reference manual, "Determinism checking and inference"; Henderson,
// Somogyi and Conway, 1996, section 3), and common subexpression
// elimination moves a deconstruction that every branch makes out of
// the disjunction, so that the variables it binds may be switched on
// (ibid., section 4). The determinism of each goal is then inferred
// from its parts' (reference manual, "Determinism checking and
// inference"; ibid., section 5.1), and a procedure's declared
// determinism checked against its body's, with the goals that make the
// difference (ibid., section 5.3). A committed choice call must be
// where only its first solution is wanted (reference manual,
// "Committed choice nondeterminism").

#include "merkurius/Parser/message.h"
#include "merkurius/Parser/token.h"
#include "merkurius/Semantics/check-modes.h"
#include "merkurius/Semantics/check-types.h"
#include "merkurius/Semantics/insts.h"
#include "merkurius/Semantics/semantic-form.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include <deque>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace merkurius::semantics {

// A variable of a procedure's body.
using BodyVar = std::uint32_t;

struct BodyVarInfo {
  // As mmc names it: the program's name, HeadVar__N, STATE_VARIABLE_S_N,
  // or V_N for the others.
  std::string name;
  const Type *type;
  // Whether its inst has `any` in it before some goal: a goal may then bind
  // variables in it, of an open type at any depth, or of a type variable
  // that is open(U) at the call (design document, "Open terms as built").
  bool any{false};
};

ENUM_CLASS(BodyKind, Unify, Call, HOCall, Conj, Disj, Switch, IfThenElse,
    Not, Scope)

struct Body;

// An arm of a switch: the goal run when the variable has the functor, or
// one of the others.
struct SwitchCase {
  InstFunctor functor;
  const Body *goal;
  std::vector<InstFunctor> others{};

  bool Has(const InstFunctor &f) const {
    return functor == f || llvm::is_contained(others, f);
  }
};

struct Body {
  BodyKind kind;
  // Those of the goal it comes from.
  TokenRange tokens;
  // For a goal of the clauses, its modes: the procedure a call calls.
  const GoalModes *modes{nullptr};
  // For a unification: X = Y if isVar, else X = f(Y1, ..., Yn), and how it
  // runs; for a function application or a field access, a call, whose
  // result is X.
  UnifyKind unify{UnifyKind::Test};
  bool isVar{false};
  BodyVar left{0};
  BodyVar var{0};
  const Unify *source{nullptr};
  InstFunctor functor{};
  // Whether it tests the variable of the switch whose case it is in, so
  // that it cannot fail.
  bool switchTest{false};
  // A lambda expression's body, and its head variables.
  const Body *lambda{nullptr};
  std::vector<BodyVar> lambdaHead;
  // The arguments of a unification's functor, of a call, or of a
  // higher-order call, after its closure.
  std::vector<BodyVar> arguments;
  // The variables of open types made fresh unbound variables just before
  // it (GoalModes::fresh).
  std::vector<BodyVar> fresh;
  const Call *call{nullptr};
  const HOCall *hoCall{nullptr};
  BodyVar closure{0};
  // A conjunction's or a disjunction's goals; an if-then-else's condition,
  // then part and else part; the goal of a negation or a scope.
  std::vector<const Body *> goals;
  ScopeKind scope{ScopeKind::Some};
  // For an Omp scope, the directive on its goal, and the goal's nonlocal
  // variables, which a TryGoal scope has too.
  const parser::OmpDirective *directive{nullptr};
  std::vector<BodyVar> nonlocals;
  // For a Try scope, its result and the versions of each io(!S)'s state
  // before and after its goal (desugar.cpp, DesugarTry).
  std::vector<BodyVar> tryVars;
  // For a fail that replaces a unification that cannot succeed, the
  // unification's variables, which mmc's quantification still finds in it
  // until it quantifies the body again (ProcedureBody::requantified,
  // ProcedureBody::rechecked).
  std::vector<BodyVar> failed;
  // For a require_<det> scope, the determinism its goal must have; for a
  // require_switch_arms_<det> scope, the one its arms must be acceptable
  // in; for it and a require_complete_switch scope, the switch's variable.
  std::optional<parser::Determinism> required;
  std::optional<BodyVar> switchOn;
  // For a trace goal, its parameters.
  const parser::TraceGoal *trace{nullptr};
  // For a determinism cast, its kind and the variables it lists.
  std::optional<parser::PromiseSolutionsKind> promise;
  std::vector<BodyVar> promised;
  // For a disjunction, a switch, a determinism cast, a call, a function
  // application and a construction: the insts before it of the variables
  // bound outside it that it uses.
  std::vector<std::pair<BodyVar, const Inst *>> entry;
  // For a switch: its variable, whether it can fail because its cases
  // leave out functors the variable may have, and its cases, by functor.
  // For a deconstruction, whether the variable's inst before it allows
  // another functor, or its type has no known set of constructors.
  BodyVar switchVar{0};
  bool canFail{false};
  std::vector<SwitchCase> cases;
};

// A procedure's body, or an instance method's in one of its modes.
// Why a procedure's determinism is not inferred: it calls one that has no
// declared determinism and whose modes were not checked, so that none can
// be inferred for it either.
ENUM_CLASS(DeterminismUnchecked, None, UncheckedCallee)

struct ProcedureBody {
  const Procedure *procedure{nullptr};
  const MethodModes *method{nullptr};
  std::vector<BodyVarInfo> vars;
  std::vector<BodyVar> head;
  const Body *body{nullptr};
  // Whether common subexpression elimination changed the body, after
  // which mmc checks its modes again, and so knows the functor of a
  // switch's variable in each case, and of a variable after a
  // deconstruction or an assignment from one known.
  bool rechecked{false};
  // Whether mode analysis deleted an assignment, after which mmc
  // quantifies the body again, without the variables of the unifications
  // it replaced with fail.
  bool requantified{false};
  // The determinism inferred for the body, and for each of its goals; none
  // if mode analysis found errors, or if `unchecked`.
  std::optional<parser::Determinism> determinism;
  llvm::DenseMap<const Body *, parser::Determinism> goals;
  // The goals with no outputs and not impure, whose solutions are all the
  // same to the goals around them, so that only the first is wanted.
  std::set<const Body *> unseen;
  DeterminismUnchecked unchecked{DeterminismUnchecked::None};
  // Whether the body calls a loop predicate of a loop that nothing ends,
  // or a procedure without a determinism declaration whose body does: its
  // determinism is erroneous because of an error reported at the loop.
  bool callsUnending{false};
};

class DeterminismChecking {
public:
  // The bodies of the procedures that mode analysis checked, in the order
  // of ModeChecking's procedures, then the inferred ones, then instance
  // methods'.
  const std::deque<ProcedureBody> &bodies() const { return bodies_; }
  const ProcedureBody *BodyOf(const Procedure &procedure) const {
    return byProcedure_.lookup(&procedure);
  }
  // A procedure's declared determinism, or else the one inferred for it.
  std::optional<parser::Determinism> DeterminismOf(
      const Procedure &procedure) const {
    if (procedure.determinism) {
      return procedure.determinism;
    }
    auto it{inferred_.find(&procedure)};
    return it == inferred_.end() ? std::nullopt
                                 : std::make_optional(it->second);
  }

  // Whether a procedure of the module has neither clauses nor a foreign_proc
  // for C, where its predicate or function has them for another mode: it
  // has no solutions, as in mmc (see the register).
  bool IsEmpty(const Procedure &procedure) const {
    return empty_.contains(&procedure);
  }
  // Whether a procedure is a loop predicate of a loop that nothing ends,
  // which was reported, and which stays erroneous, as a procedure with a
  // mode error does, so that its callers' determinisms are not reported
  // too.
  bool IsUnending(const Procedure &procedure) const {
    return unending_.contains(&procedure);
  }

private:
  friend class BodyBuilder;
  friend class SwitchDetector;
  friend class DeterminismAnalyser;
  friend std::unique_ptr<DeterminismChecking> CheckDeterminism(
      const parser::TokenSequence &, TypeChecking &, ModeChecking &,
      parser::Messages &, bool, const parser::ParseTree *,
      const NameResolution *);
  friend void CheckEmptyProcedures(DeterminismChecking &, const ModeChecking &,
      const ModuleSymbols &, parser::Messages &);
  std::deque<Body> nodes_;
  // A call's modes with the other of two procedures that differ only in
  // cc-ness, which its context chose.
  std::deque<GoalModes> rechosen_;
  const ModeChecking *modes_{nullptr};
  std::deque<ProcedureBody> bodies_;
  llvm::DenseMap<const Procedure *, const ProcedureBody *> byProcedure_;
  // The determinisms inferred for the procedures declared without one.
  std::map<const Procedure *, parser::Determinism> inferred_;
  // The predicates and functions of a no_determinism_warning pragma, whose
  // declarations that could be tighter are not warned of.
  llvm::DenseSet<const Symbol *> quiet_;
  llvm::DenseSet<const Procedure *> empty_;
  llvm::DenseSet<const Procedure *> unending_;
};

// Whether mode analysis reaches the end of a goal, as in mmc.
bool Reached(const Body *goal);

// The procedure of an initialise or finalise directive's predicate that the
// runtime calls (reference manual, "Module initialisation"): a pure
// pred(io::di, io::uo) or an impure pred of no arguments, declared det or
// cc_multi. Null if the predicate has none.
const Procedure *InitialiseProcedure(
    const Symbol &, TypeChecking &, ModeChecking &);

// Prints a procedure's body, each goal with its position and its
// determinism, as determinism analysis sees it.
void DumpProcedureBody(llvm::raw_ostream &, const ProcedureBody &,
    const parser::TokenSequence &,
    llvm::function_ref<std::string(parser::CharBlock)> position);

// The bodies are analysed only with `analyse`: not after errors found
// before mode analysis, after which mmc stops. After mode errors, those of
// the other procedures are, as in mmc. The module's tree and its names give
// its no_determinism_warning pragmas.
std::unique_ptr<DeterminismChecking> CheckDeterminism(
    const parser::TokenSequence &, TypeChecking &, ModeChecking &,
    parser::Messages &, bool analyse = true,
    const parser::ParseTree *tree = nullptr,
    const NameResolution *resolution = nullptr);

} // namespace merkurius::semantics
#endif // MERKURIUS_SEMANTICS_CHECK_DETERMINISM_H_
