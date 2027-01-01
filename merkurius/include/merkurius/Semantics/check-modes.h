//===-- include/merkurius/Semantics/check-modes.h ---------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MERKURIUS_SEMANTICS_CHECK_MODES_H_
#define MERKURIUS_SEMANTICS_CHECK_MODES_H_

// Mode analysis (design document, "Semantic analysis", pass 4). It reads
// the module's inst and mode definitions and its predicates' and
// functions' mode declarations into procedures (reference manual,
// "Predicate and function mode declarations"), and reports the errors in
// them that mmc reports. Then it checks each procedure's clauses: it
// schedules each conjunction, delaying a goal that would give a mode error
// until the goals after it bind what it needs, classifies each unification
// and chooses a procedure for each call, checks the branches of
// disjunctions and if-then-elses from the same insts and merges their
// results, and keeps negations and conditions from binding what is used
// outside them (Overton, "Precise and Expressive Mode Systems for Typed
// Logic Programming Languages", 2003, chapter 3). A predicate's clauses
// are branches of a disjunction too. A lambda expression's body is
// checked as a clause is, and a higher-order term, and a call of one, by
// its higher-order inst (reference manual, "Higher-order insts and
// modes"). A call binds the callee's inst parameters to the insts of its
// arguments (reference manual, "Constrained polymorphic modes"; Overton,
// section 4.2). Only the first mode error of a procedure is reported, as
// by mmc.

#include "merkurius/Parser/message.h"
#include "merkurius/Parser/parse-tree.h"
#include "merkurius/Parser/token.h"
#include "merkurius/Semantics/check-types.h"
#include "merkurius/Semantics/insts.h"
#include "merkurius/Semantics/resolve-names.h"
#include "merkurius/Semantics/semantic-form.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include <deque>
#include <memory>
#include <optional>
#include <set>
#include <vector>

namespace merkurius::semantics {

// One mode of a predicate or function: from a mode declaration, a
// predicate or function declaration that combines types and modes, or,
// for a function without mode declarations, the default mode, with every
// argument in and the result out (reference manual, "Predicate and
// function mode declarations").
struct Procedure {
  const Symbol *symbol;
  unsigned number; // in the order of the declarations
  llvm::ArrayRef<ArgMode> modes; // a function's result last
  std::optional<parser::Determinism> determinism;
  // The name in the declaration; empty for a default mode.
  parser::CharBlock source;
  // The inst parameters of the declaration, by number (reference manual,
  // "Constrained polymorphic modes").
  llvm::ArrayRef<const Inst *> parameters{};
  // Whether its modes were inferred from a call (Overton, 3.4.2).
  bool inferred{false};
};

// What a unification does, by the insts of its sides: X = f(...) with X
// free constructs, and with X bound deconstructs, or tests if f's
// arguments are bound too; X = Y with one side free assigns, and with
// neither tests. A function application or a field access is a call.
// Of open terms (design document, "Open terms as built"): X = f(...) with X
// `any` is the WAM's get_structure, which binds X if it is an unbound variable
// and takes it apart if not; X = Y with neither free and one with an `any`
// part is a full unification, which may bind variables on either side.
ENUM_CLASS(UnifyKind, Construct, Deconstruct, Assign, Test, Call,
    GetStructure, Unify)

// The modes of a goal of a checked clause, by goal number.
struct GoalModes {
  UnifyKind unify{UnifyKind::Test};
  // For an assignment, the variable assigned.
  VarId assigned{0};
  // For a call or a function application: the procedure called; for a
  // higher-order term made from a predicate's or function's name, its
  // procedure.
  const Procedure *callee{nullptr};
  // Whether the call outputs to a fresh variable an argument that is
  // already bound, and tests the two (an implied mode).
  bool implied{false};
  // For a conjunction: its goals in execution order, those of the
  // conjunctions in it among them.
  llvm::ArrayRef<Goal> order{};
  // For a construction, deconstruction or test of X = f(...): f.
  InstFunctor functor{};
  // Whether it is a head unification of a predicate with several clauses,
  // HeadVar__N = X, which mmc's form does not have.
  bool head{false};
  // Whether it is a construction or an assignment of a variable that is
  // not used after it, which mmc deletes; whether it is a unification that
  // cannot succeed, which mmc replaces with fail.
  bool dead{false};
  bool fails{false};
  // For a get_structure, whether it can fail: unless its type has one
  // functor and every argument is free and takes an open value, it may meet
  // another functor, or bind or test a value.
  bool canFail{false};
  // Variables of open types made fresh unbound variables just before the
  // goal runs: a free argument of a construction not used again, or, when
  // no goal of a conjunction could run, one that a waiting goal waited for
  // (design document, "Open terms as built").
  llvm::ArrayRef<VarId> fresh{};
  // The insts of the goal's nonlocal variables before it ran, in the
  // order of the clause's nonlocals for it; empty for a goal not run.
  llvm::ArrayRef<const Inst *> before{};
  // For a higher-order call, the determinism of its term's inst, and the
  // modes of its arguments, after its closure; for a lambda expression,
  // its own, and its arguments' modes.
  parser::Determinism determinism{parser::Determinism::Det};
  llvm::ArrayRef<ArgMode> lambda{};
};

// A clause, as checked for one procedure.
struct ClauseModes {
  const ClauseTypes *clause;
  const Procedure *procedure;
  llvm::ArrayRef<GoalModes> goals; // by goal number
  // The insts of the head's variables at the end.
  llvm::ArrayRef<const Inst *> final;
};

// Why a procedure's clauses were not checked: they use what mode analysis
// does not check yet, or their predicate has errors of other kinds.
ENUM_CLASS(Unchecked, None, TypeErrors, ParallelConjunction, FieldClosure,
    TraceState, Atomic, Loop, InstParameters, InferredModes)

// An instance method's clauses, as checked in one of the method's modes.
struct MethodModes {
  const MethodDefinition *method{nullptr};
  const Procedure *procedure{nullptr};
  bool error{false};
  Unchecked unchecked{Unchecked::None};
  std::vector<ClauseModes> clauses;
};

struct LoopTranslation;
struct ModeCheckOptions;

class ModeChecking {
public:
  ModeChecking();
  ~ModeChecking();
  InstContext &insts() { return insts_; }
  // The operations on insts, with the module's types' constructors.
  InstOps &ops() { return *ops_; }
  // The module's types' constructors.
  InstTypes &constructors() { return *constructors_; }
  // The procedures of the module's predicates and functions, in the order
  // of their symbols.
  llvm::ArrayRef<Procedure> procedures() const { return procedures_; }
  // Those of a predicate or function of the module or of an interface it
  // loaded.
  llvm::ArrayRef<const Procedure *> ProceduresOf(const Symbol &) const;
  // The module's own inst definitions, with their bodies.
  llvm::ArrayRef<const Symbol *> instDefinitions() const { return instDefinitions_; }
  // A procedure's clauses as checked, unless it was not checked or has a
  // mode error; why it was not checked.
  llvm::ArrayRef<ClauseModes> ClausesOf(const Procedure &procedure) const {
    auto it{clauses_.find(&procedure)};
    return it == clauses_.end() ? llvm::ArrayRef<ClauseModes>{}
                                : llvm::ArrayRef<ClauseModes>{it->second};
  }
  Unchecked UncheckedReason(const Procedure &procedure) const {
    return unchecked_.lookup(&procedure);
  }
  bool HasError(const Procedure &procedure) const {
    return errors_.count(&procedure);
  }
  // The procedures inferred for calls of predicates without a `:- pred`
  // declaration, in the order they were made, with those rejected for a
  // mode error.
  const std::deque<Procedure> &inferred() const { return inferred_; }
  // The module's instance methods, by instance and method, in each mode.
  const std::deque<MethodModes> &methods() const { return methods_; }
  // The foreign_proc for C of one of the module's procedures, if it has
  // one; code generation then uses it instead of the clauses.
  const parser::ForeignProcPragma *ForeignProcOf(
      const Procedure &procedure) const {
    return foreignProcs_.lookup(&procedure);
  }
  // The procedure a foreign_export names, if it names one.
  const Procedure *ExportOf(const parser::ForeignExportPragma &pragma) const {
    return foreignExports_.lookup(&pragma);
  }
  // The procedure the modes of an obsolete_proc or type_spec pragma name,
  // the module's own or, for obsolete_proc, an imported module's, if they
  // name one.
  const Procedure *ProcedureOf(const parser::ProcSpec &spec) const {
    return pragmaProcedures_.lookup(&spec);
  }
  // The loops' translation that mode checking was given, if any.
  const LoopTranslation *loops() const { return loops_; }
  // Where the loop is, if `symbol` is a loop's loop or body predicate: the
  // clause that holds it and the loops it is in, as errors name it (design
  // document, "Loops", Errors): "in the clause for p(in, out): in the loop
  // at line 9".
  std::optional<std::string> InLoop(const Symbol &symbol) const;

private:
  friend class ModeChecker;
  friend class ProcedureChecker;
  friend std::unique_ptr<ModeChecking> CheckModes(const parser::ParseTree &,
      const parser::TokenSequence &, const SemanticForm &,
      const NameResolution &, TypeChecking &, parser::Messages &,
      const ModeCheckOptions &);
  common::Arena arena_;
  InstContext insts_;
  std::unique_ptr<InstTypes> constructors_;
  std::unique_ptr<InstOps> ops_;
  std::vector<Procedure> procedures_;
  llvm::DenseMap<const Symbol *, std::vector<const Procedure *>> bySymbol_;
  std::vector<const Symbol *> instDefinitions_;
  // Those of imported predicates and functions, and those of fields.
  std::deque<Procedure> imported_;
  llvm::DenseMap<const Procedure *, std::vector<ClauseModes>> clauses_;
  llvm::DenseMap<const Procedure *, Unchecked> unchecked_;
  llvm::DenseSet<const Procedure *> errors_;
  std::deque<MethodModes> methods_;
  llvm::DenseMap<const Procedure *, const parser::ForeignProcPragma *>
      foreignProcs_;
  llvm::DenseMap<const parser::ForeignExportPragma *, const Procedure *>
      foreignExports_;
  llvm::DenseMap<const parser::ProcSpec *, const Procedure *> pragmaProcedures_;
  // The predicates without a `:- pred` declaration, whose modes are
  // inferred from their calls, and the procedures inferred for them.
  llvm::DenseSet<const Symbol *> inferable_;
  std::deque<Procedure> inferred_;
  // The clauses of predicates with several, as checked: with head
  // unifications, as mmc checks them.
  std::deque<ClauseForm> forms_;
  std::deque<ClauseTypes> clauseTypes_;
  std::deque<Unify> unifies_;
  std::deque<Conj> conjs_;
  std::deque<Disj> disjs_;
  const LoopTranslation *loops_{nullptr};
};

// Prints a checked clause's goals in execution order, each with its
// position, and the head's final insts.
void DumpClauseModes(llvm::raw_ostream &, const ClauseModes &,
    const parser::TokenSequence &,
    llvm::function_ref<std::string(parser::CharBlock)> position);
// Prints a procedure's name and modes, as mmc does: p(in, out), or
// f(in) = out.
std::string ProcedureToString(const Procedure &);

struct ModeCheckOptions {
  // Infer the modes of predicates without mode declarations, rather than
  // report each (mmc's --infer-modes).
  bool inferModes{false};
  // At most this many passes of mode inference (mmc's
  // --mode-inference-iteration-limit).
  unsigned inferenceIterationLimit{30};
  // Keep a unique argument of a construction unique though the term is
  // used again too, and compare the uniqueness of values that are copied,
  // such as numbers, as of any other, as mmc does (-fmmc-uniqueness).
  bool mmcUniqueness{false};
  // Temporary (chunk 1 step 6, docs/INPROGRESS.md): with
  // -fstub-unimplemented, a predicate or function without clauses is not
  // reported, as the library's modules have those that code generation
  // builds in or that are not written yet. It goes with the option.
  bool stubUnimplemented{false};
  // The arguments, by predicate and position, whose modes are inferred
  // shared where the call's are unique: uniqueness checking found that
  // the unique mode first inferred was wrong for them (see
  // CheckUniqueness).
  std::set<std::pair<const Symbol *, unsigned>> sharedArguments;
  // The loops' translation, if any, so that an error in a loop's
  // predicates names the loop and the user's variables (design document,
  // "Loops", Errors).
  const LoopTranslation *loops{nullptr};
};

std::unique_ptr<ModeChecking> CheckModes(const parser::ParseTree &,
    const parser::TokenSequence &, const SemanticForm &,
    const NameResolution &, TypeChecking &, parser::Messages &,
    const ModeCheckOptions & = {});

} // namespace merkurius::semantics
#endif // MERKURIUS_SEMANTICS_CHECK_MODES_H_
