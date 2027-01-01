//===-- lib/CodeGen/Outlining.cpp - Outline nondeterministic code ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Rewrites the merk dialect's nondeterministic code, in regions, as the
// continuation passing code that lowering takes (design document, Lowering,
// "Nondeterministic code"): a nondet or multi procedure becomes a semidet
// one with no outputs that takes a continuation and its environment after
// its inputs, and gives each solution to the continuation; it succeeds if
// the continuation asks it to stop. The rest of the code after a nondet
// call or merk.each becomes a continuation procedure, whose environment
// holds the values it uses, in the frame of the code it came from; the
// generator of merk.commit becomes a procedure that stores its first
// solution in its environment and stops; the then part of merk.soft_ite
// becomes a continuation that records in its environment that the condition
// has a solution, which the else part is tried after only if it has none.
// The step of merk.aggregate becomes a continuation that keeps the
// accumulators in its environment, in the frame of the code it came from,
// and asks to stop when the step says not to go on; its generator becomes a
// procedure that gives its solutions to it.
//
//===----------------------------------------------------------------------===//

#include "merkurius/CodeGen/Lowering.h"
#include "merkurius/Dialect/Merk/IR/MerkDialect.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/MemoryBuffer.h"

namespace merkurius::codegen {
namespace {

// Where a solution goes: to a continuation and its environment, or, for
// merk.commit's, into the slots of an environment from `first` on.
struct Sink {
  mlir::Value cont;
  mlir::Value env;
  unsigned first{0};
  mlir::ArrayAttr layout;
};

class Outliner {
public:
  Outliner(mlir::ModuleOp module, llvm::ArrayRef<std::string> summaryDirs)
      : module_{module}, builder_{module.getContext()},
        summaryDirs_{summaryDirs} {}
  void Run();

private:
  void Rewrite(mlir::Region &, const Sink *succeed, const Sink *solution);
  void RewriteCall(merk::NondetCallOp, const Sink *succeed, const Sink *solution);
  void RewriteClosureCall(
      merk::NondetCallClosureOp, const Sink *succeed, const Sink *solution);
  void RewriteMethodCall(
      merk::NondetCallMethodOp, const Sink *succeed, const Sink *solution);
  Sink Continuation(mlir::Operation *call, mlir::Region &continuation,
      const Sink *succeed, const Sink *solution);
  void RewriteEach(merk::EachOp, const Sink *succeed, const Sink *solution);
  void RewriteSoftIte(merk::SoftIteOp, const Sink *succeed, const Sink *solution);
  void RewriteCommit(merk::CommitOp);
  void RewriteTry(merk::TryOp, const Sink *succeed, const Sink *solution);
  void RewriteAggregate(merk::AggregateOp);
  void Deliver(mlir::Operation *end, mlir::ValueRange values, const Sink &);
  merk::ProcOp Outline(mlir::Region &, llvm::ArrayRef<mlir::Type> slots,
      llvm::SmallVectorImpl<mlir::Value> &captures, mlir::ArrayAttr &layout,
      mlir::ValueRange slotValues = {});
  merk::ProcOp OutlineWith(
      mlir::Region &, mlir::ValueRange captures, mlir::ArrayAttr layout);
  mlir::Value MakeEnv(mlir::Location, mlir::ValueRange captures,
      mlir::ArrayAttr layout);
  const Sink *PassedOn(mlir::Region &continuation, const Sink *succeed,
      const Sink *solution);

  mlir::ModuleOp module_;
  mlir::OpBuilder builder_;
  llvm::ArrayRef<std::string> summaryDirs_;
  // The procedure being rewritten, which the procedures outlined from it
  // follow and are named after.
  merk::ProcOp proc_;
  llvm::StringMap<unsigned> outlined_;
};

// The merk.solution operations that give the solutions of a generator: not
// those of a merk.commit or merk.aggregate in it, but those of a merk.each's continuation, and
// those of a merk.soft_ite's then and else parts rather than its condition.
void Solutions(mlir::Region &region, llvm::SmallVectorImpl<merk::SolutionOp> &out) {
  for (mlir::Block &block : region) {
    for (mlir::Operation &op : block) {
      if (auto solution{mlir::dyn_cast<merk::SolutionOp>(op)}) {
        out.push_back(solution);
      } else if (auto each{mlir::dyn_cast<merk::EachOp>(op)}) {
        Solutions(each.getContinuation(), out);
      } else if (auto ite{mlir::dyn_cast<merk::SoftIteOp>(op)}) {
        Solutions(ite.getThenRegion(), out);
        Solutions(ite.getElseRegion(), out);
      } else if (!mlir::isa<merk::CommitOp, merk::AggregateOp>(op)) {
        for (mlir::Region &inner : op.getRegions()) {
          Solutions(inner, out);
        }
      }
    }
  }
}

// Leaves out of a generator's solutions the values that nothing uses: the
// arguments of merk.each's continuation, of merk.soft_ite's then part or of
// merk.aggregate's step, for a solution, that it does not use, and the
// results of merk.commit that nothing uses, which
// code generation gives for every variable the goal binds.
void Prune(mlir::Operation *op, mlir::Region &generator,
    llvm::ArrayRef<bool> dead) {
  llvm::SmallVector<merk::SolutionOp> solutions;
  Solutions(generator, solutions);
  for (merk::SolutionOp solution : solutions) {
    for (unsigned i = static_cast<unsigned>(dead.size()); i-- > 0;) {
      if (dead[i]) {
        solution.getValuesMutable().erase(i);
      }
    }
  }
}

// Whether nothing uses `value`, forgetting a note of its type.
bool Unused(mlir::Value value) {
  if (!llvm::all_of(value.getUsers(), [](mlir::Operation *user) {
        return mlir::isa<merk::RootTypeOp>(user);
      })) {
    return false;
  }
  for (mlir::Operation *user : llvm::make_early_inc_range(value.getUsers())) {
    user->erase();
  }
  return true;
}

// The type of the same value as `value` across conversions to and from a
// word that says what it is, or that a note of a word's type gives, if
// there is one.
mlir::Type TypedOf(mlir::Value value) {
  llvm::SetVector<mlir::Value> seen;
  seen.insert(value);
  for (std::size_t i = 0; i < seen.size(); ++i) {
    mlir::Value at{seen[i]};
    if (!IsPolymorphic(at.getType())) {
      return at.getType();
    }
    if (mlir::Operation *def{at.getDefiningOp()};
        def && mlir::isa<merk::ToWordOp, merk::FromWordOp>(def)) {
      seen.insert(def->getOperand(0));
    }
    for (mlir::Operation *user : at.getUsers()) {
      if (auto note{mlir::dyn_cast<merk::RootTypeOp>(user)};
          note && note.getDescribedAttr()) {
        return note.getDescribedAttr().getValue();
      }
      if (mlir::isa<merk::ToWordOp, merk::FromWordOp>(user)) {
        seen.insert(user->getResult(0));
      }
    }
  }
  return {};
}

// The note of a value's type, if it has one or is the same value at another
// type, across a conversion to or from a word.
merk::RootTypeOp NoteOf(mlir::Value value) {
  llvm::SetVector<mlir::Value> seen;
  seen.insert(value);
  for (std::size_t i = 0; i < seen.size(); ++i) {
    mlir::Value at{seen[i]};
    if (mlir::Operation *def{at.getDefiningOp()};
        def && mlir::isa<merk::ToWordOp, merk::FromWordOp>(def)) {
      seen.insert(def->getOperand(0));
    }
    for (mlir::Operation *user : at.getUsers()) {
      // Not one of a type, which has no type_infos.
      if (auto note{mlir::dyn_cast<merk::RootTypeOp>(user)};
          note && !note.getDescribedAttr()) {
        return note;
      }
      if (mlir::isa<merk::ToWordOp, merk::FromWordOp>(user)) {
        seen.insert(user->getResult(0));
      }
    }
  }
  return nullptr;
}

// Adds to `captures` the type_infos of each of them and of the values that
// will be in the environment's slots, available at `at`, so that the outlined
// code and a walk of the environment can say what they are.
void CaptureTypeInfos(llvm::SmallVectorImpl<mlir::Value> &captures,
    mlir::Operation *at, mlir::ValueRange slots = {}) {
  mlir::DominanceInfo dominance{at->getParentOfType<merk::ProcOp>()};
  llvm::SetVector<mlir::Value> all{captures.begin(), captures.end()};
  llvm::SmallVector<mlir::Value> described{captures.begin(), captures.end()};
  described.append(slots.begin(), slots.end());
  for (mlir::Value value : described) {
    merk::RootTypeOp note{NoteOf(value)};
    if (note &&
        llvm::all_of(note.getInfos(), [&](mlir::Value info) {
          return dominance.properlyDominates(info, at);
        })) {
      all.insert(note.getInfos().begin(), note.getInfos().end());
    }
  }
  captures.assign(all.begin(), all.end());
}

// Records on an environment where the type_infos of its slots are: for each
// slot after the captures, the captures' positions.
void DescribeSlots(mlir::Value env, mlir::ValueRange captures,
    mlir::ValueRange slots) {
  mlir::Builder builder{env.getContext()};
  llvm::SmallVector<mlir::Attribute> described;
  for (mlir::Value slot : slots) {
    llvm::SmallVector<std::int64_t> places;
    if (merk::RootTypeOp note{NoteOf(slot)}) {
      for (mlir::Value info : note.getInfos()) {
        auto found{llvm::find(captures, info)};
        if (found == captures.end()) {
          places.clear();
          break;
        }
        places.push_back(found - captures.begin());
      }
    }
    described.push_back(builder.getI64ArrayAttr(places));
  }
  env.getDefiningOp()->setAttr("slot_infos", builder.getArrayAttr(described));
}

void PruneUnused(mlir::ModuleOp module) {
  llvm::SmallVector<mlir::Operation *> ops;
  module.walk([&](mlir::Operation *op) {
    if (mlir::isa<merk::EachOp, merk::SoftIteOp, merk::CommitOp,
            merk::AggregateOp>(op)) {
      ops.push_back(op); // the inner ones first
    }
  });
  mlir::OpBuilder builder{module.getContext()};
  for (mlir::Operation *op : ops) {
    auto each{mlir::dyn_cast<merk::EachOp>(op)};
    auto ite{mlir::dyn_cast<merk::SoftIteOp>(op)};
    if (each || ite) {
      mlir::Block &continuation{
          each ? each.getContinuation().front() : ite.getThenRegion().front()};
      llvm::SmallVector<bool> dead;
      for (mlir::BlockArgument argument : continuation.getArguments()) {
        dead.push_back(Unused(argument));
      }
      Prune(op, each ? each.getGenerator() : ite.getCondition(), dead);
      for (unsigned i = continuation.getNumArguments(); i-- > 0;) {
        if (dead[i]) {
          continuation.eraseArgument(i);
        }
      }
      continue;
    }
    if (auto aggregate{mlir::dyn_cast<merk::AggregateOp>(op)}) {
      mlir::Block &step{aggregate.getStep().front()};
      unsigned given{step.getNumArguments() - aggregate.getNumResults()};
      llvm::SmallVector<bool> dead;
      for (unsigned i{0}; i < given; ++i) {
        dead.push_back(Unused(step.getArgument(i)));
      }
      Prune(op, aggregate.getGenerator(), dead);
      for (unsigned i = given; i-- > 0;) {
        if (dead[i]) {
          step.eraseArgument(i);
        }
      }
      continue;
    }
    auto commit{mlir::cast<merk::CommitOp>(op)};
    llvm::SmallVector<bool> dead;
    llvm::SmallVector<mlir::Type> types;
    llvm::SmallVector<mlir::Value> kept;
    for (mlir::OpResult result : commit.getResults()) {
      dead.push_back(Unused(result));
      if (!result.use_empty()) {
        types.push_back(result.getType());
        kept.push_back(result);
      }
    }
    if (kept.size() == commit.getNumResults()) {
      continue;
    }
    Prune(commit, commit.getGenerator(), dead);
    builder.setInsertionPoint(commit);
    auto pruned{merk::CommitOp::create(builder, commit.getLoc(), types)};
    pruned.getGenerator().takeBody(commit.getGenerator());
    for (auto [old, result] : llvm::zip_equal(kept, pruned.getResults())) {
      old.replaceAllUsesWith(result);
    }
    commit.erase();
  }
}

bool IsNondet(merk::ProcOp proc) {
  return proc.getDeterminism() == merk::Determinism::Nondet ||
      proc.getDeterminism() == merk::Determinism::Multi;
}

} // namespace

// Whether the operation may throw, by itself or by what it calls that is
// not a procedure of the module, whose calls MayThrow follows. A foreign
// call may if it says so (merk.foreign_call's may_throw). A generic unification or comparison may call a type's
// user-defined equality or comparison, which may throw (reference manual,
// "Foreign code attributes", will_not_throw_exception).
static bool ThrowsItself(mlir::Operation *op) {
  if (auto call{mlir::dyn_cast<merk::ForeignCallOp>(op)}) {
    return call.getMayThrow();
  }
  return mlir::isa<merk::ThrowOp, merk::ThrowIfOp, merk::CheckIndexOp,
      merk::CallClosureOp, merk::NondetCallClosureOp,
      merk::CallMethodOp, merk::NondetCallMethodOp, merk::CallContOp,
      merk::UnifyWordOp, merk::CompareWordOp, merk::ReceiveOp,
      merk::SelectOp>(op);
}

// The callee of a call of a procedure by name.
static llvm::StringRef CalleeOf(mlir::Operation *op) {
  if (auto call{mlir::dyn_cast<merk::CallOp>(op)}) {
    return call.getCallee();
  }
  if (auto call{mlir::dyn_cast<merk::NondetCallOp>(op)}) {
    return call.getCallee();
  }
  return {};
}

// What a procedure does that may throw: whether an operation of its own may,
// and the procedures it calls by name. What a try's goal does is caught, so
// only the try's parts count.
struct ThrowFacts {
  bool throws{false};
  llvm::SmallVector<llvm::StringRef> callees;
};

static void Scan(mlir::Region &region, ThrowFacts &facts);

static void Scan(mlir::Operation *op, ThrowFacts &facts) {
  if (ThrowsItself(op)) {
    facts.throws = true;
    return;
  }
  if (llvm::StringRef callee{CalleeOf(op)}; !callee.empty()) {
    facts.callees.push_back(callee);
  }
  if (auto attempt{mlir::dyn_cast<merk::TryOp>(op)}) {
    Scan(attempt.getSucceeded(), facts);
    Scan(attempt.getException(), facts);
    Scan(attempt.getFailed(), facts);
    return;
  }
  for (mlir::Region &region : op->getRegions()) {
    Scan(region, facts);
  }
}

static void Scan(mlir::Region &region, ThrowFacts &facts) {
  for (mlir::Block &block : region) {
    for (mlir::Operation &op : block) {
      Scan(&op, facts);
    }
  }
}

// The throw summaries of other modules (-throw-summary-dir), each a file
// <module>.merkthrow of lines "<procedure> throws" or "<procedure> calls"
// with the procedures of other modules that it may reach, which may throw
// in turn. A procedure is found by the longest of its name's prefixes up to
// a '.' that names a module with a file.
class Summaries {
public:
  explicit Summaries(llvm::ArrayRef<std::string> dirs) : dirs_{dirs} {}
  // The record of a procedure, or null if none is known.
  const ThrowFacts *Find(llvm::StringRef proc);

private:
  void Load(llvm::StringRef module);

  llvm::ArrayRef<std::string> dirs_;
  llvm::StringSet<> loaded_;
  llvm::StringMap<ThrowFacts> records_;
  // The names the records' callees refer to.
  llvm::StringSet<> names_;
};

void Summaries::Load(llvm::StringRef module) {
  if (!loaded_.insert(module).second) {
    return;
  }
  for (const std::string &dir : dirs_) {
    llvm::SmallString<256> path{dir};
    llvm::sys::path::append(path, module + ".merkthrow");
    llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> file{
        llvm::MemoryBuffer::getFile(path)};
    if (!file) {
      continue;
    }
    llvm::SmallVector<llvm::StringRef> lines;
    (*file)->getBuffer().split(lines, '\n', -1, false);
    for (llvm::StringRef line : lines) {
      llvm::SmallVector<llvm::StringRef> words;
      line.split(words, ' ', -1, false);
      if (words.size() < 2 || records_.count(words[0])) {
        continue;
      }
      ThrowFacts &facts{records_[words[0]]};
      facts.throws = words[1] == "throws";
      for (llvm::StringRef callee : llvm::ArrayRef(words).drop_front(2)) {
        facts.callees.push_back(names_.insert(callee).first->getKey());
      }
    }
    return;
  }
}

const ThrowFacts *Summaries::Find(llvm::StringRef proc) {
  for (std::size_t dot{proc.find('.')}; dot != llvm::StringRef::npos;
      dot = proc.find('.', dot + 1)) {
    Load(proc.take_front(dot));
  }
  auto it{records_.find(proc)};
  return it == records_.end() ? nullptr : &it->second;
}

// The procedures that may throw, of the module's and those of other modules
// its procedures reach: those with an operation that may throw, those of
// which nothing is known, and those that call one, to a fixpoint. A
// procedure declared but not defined is known by its module's summary.
static llvm::StringSet<> MayThrow(
    mlir::ModuleOp module, llvm::ArrayRef<std::string> summaryDirs) {
  Summaries summaries{summaryDirs};
  llvm::StringSet<> throws;
  llvm::StringMap<llvm::SmallVector<llvm::StringRef>> callers;
  llvm::SmallVector<llvm::StringRef> work;
  llvm::StringSet<> seen;
  llvm::StringMap<ThrowFacts> local;
  for (auto proc : module.getOps<merk::ProcOp>()) {
    if (!proc.getBody().empty()) {
      Scan(proc.getBody(), local[proc.getSymName()]);
    }
  }
  // Every procedure called, also those that only tries' goals call, which
  // the callers' facts leave out, so that RemoveTries can ask of each.
  llvm::SmallVector<llvm::StringRef> pending;
  for (auto &[name, facts] : local) {
    pending.push_back(name);
  }
  module.walk([&](mlir::Operation *op) {
    if (llvm::StringRef callee{CalleeOf(op)}; !callee.empty()) {
      pending.push_back(callee);
    }
  });
  while (!pending.empty()) {
    llvm::StringRef name{pending.pop_back_val()};
    if (!seen.insert(name).second) {
      continue;
    }
    auto it{local.find(name)};
    const ThrowFacts *facts{it != local.end() ? &it->second
                                               : summaries.Find(name)};
    if (!facts || facts->throws) {
      throws.insert(name);
      work.push_back(name);
      continue;
    }
    for (llvm::StringRef callee : facts->callees) {
      callers[callee].push_back(name);
      pending.push_back(callee);
    }
  }
  while (!work.empty()) {
    llvm::StringRef callee{work.pop_back_val()};
    for (llvm::StringRef caller : callers.lookup(callee)) {
      if (throws.insert(caller).second) {
        work.push_back(caller);
      }
    }
  }
  return throws;
}

// A try whose goal cannot throw is an if-then-else of the goal, which
// yields its outputs to the succeeded part, and the failed part: the
// runtime's entry, the environment and the exception part go.
static void RemoveTries(
    mlir::ModuleOp module, llvm::ArrayRef<std::string> summaryDirs) {
  llvm::SmallVector<merk::TryOp> tries;
  module.walk([&](merk::TryOp op) { tries.push_back(op); });
  if (tries.empty()) {
    return;
  }
  llvm::StringSet<> throws{MayThrow(module, summaryDirs)};
  // Innermost first, so that an outer goal no longer has the inner's.
  for (merk::TryOp attempt : llvm::reverse(tries)) {
    ThrowFacts goal;
    Scan(attempt.getGoal(), goal);
    if (goal.throws || llvm::any_of(goal.callees, [&](llvm::StringRef callee) {
          return throws.contains(callee);
        })) {
      continue;
    }
    mlir::OpBuilder builder{attempt};
    mlir::Location loc{attempt.getLoc()};
    auto ite{merk::IteOp::create(builder, loc, attempt.getResultTypes())};
    ite.getCondition().takeBody(attempt.getGoal());
    ite.getThenRegion().takeBody(attempt.getSucceeded());
    if (attempt.getCanFail()) {
      ite.getElseRegion().takeBody(attempt.getFailed());
    } else {
      builder.setInsertionPointToStart(&ite.getElseRegion().emplaceBlock());
      merk::FailOp::create(builder, loc);
    }
    attempt.replaceAllUsesWith(ite.getResults());
    attempt.erase();
  }
}

void Outliner::Run() {
  PruneUnused(module_);
  RemoveTries(module_, summaryDirs_);
  mlir::MLIRContext *context{module_.getContext()};
  mlir::Type cont{merk::ContType::get(context)};
  mlir::Type env{merk::EnvType::get(context)};
  // Every module rewrites the types of the nondet procedures it declares
  // as of those it defines, so that their calls agree.
  llvm::DenseMap<mlir::Operation *, Sink> sinks;
  for (auto proc : module_.getOps<merk::ProcOp>()) {
    if (!IsNondet(proc)) {
      continue;
    }
    llvm::SmallVector<mlir::Type> inputs{proc.getFunctionType().getInputs()};
    inputs.append({cont, env});
    proc.setFunctionType(mlir::FunctionType::get(context, inputs, {}));
    proc.setDeterminism(merk::Determinism::Semidet);
    if (!proc.getBody().empty()) {
      mlir::Block &entry{proc.getBody().front()};
      Sink sink;
      sink.cont = entry.addArgument(cont, proc.getLoc());
      sink.env = entry.addArgument(env, proc.getLoc());
      sinks[proc] = sink;
    }
  }
  for (auto proc : llvm::to_vector(module_.getOps<merk::ProcOp>())) {
    proc_ = proc;
    auto it{sinks.find(proc)};
    Rewrite(proc.getBody(), it == sinks.end() ? nullptr : &it->second, nullptr);
  }
}

void Outliner::Rewrite(
    mlir::Region &region, const Sink *succeed, const Sink *solution) {
  for (mlir::Block &block : region) {
    for (mlir::Operation &op : llvm::make_early_inc_range(block)) {
      if (auto end{mlir::dyn_cast<merk::SucceedOp>(op)}) {
        if (succeed) {
          Deliver(end, end.getOutputs(), *succeed);
        }
      } else if (auto end{mlir::dyn_cast<merk::SolutionOp>(op)}) {
        Deliver(end, end.getValues(), *solution);
      } else if (auto call{mlir::dyn_cast<merk::NondetCallOp>(op)}) {
        RewriteCall(call, succeed, solution);
      } else if (auto call{mlir::dyn_cast<merk::NondetCallClosureOp>(op)}) {
        RewriteClosureCall(call, succeed, solution);
      } else if (auto call{mlir::dyn_cast<merk::NondetCallMethodOp>(op)}) {
        RewriteMethodCall(call, succeed, solution);
      } else if (auto each{mlir::dyn_cast<merk::EachOp>(op)}) {
        RewriteEach(each, succeed, solution);
      } else if (auto ite{mlir::dyn_cast<merk::SoftIteOp>(op)}) {
        RewriteSoftIte(ite, succeed, solution);
      } else if (auto commit{mlir::dyn_cast<merk::CommitOp>(op)}) {
        RewriteCommit(commit);
      } else if (auto attempt{mlir::dyn_cast<merk::TryOp>(op)}) {
        RewriteTry(attempt, succeed, solution);
      } else if (auto aggregate{mlir::dyn_cast<merk::AggregateOp>(op)}) {
        RewriteAggregate(aggregate);
      } else {
        for (mlir::Region &inner : op.getRegions()) {
          Rewrite(inner, succeed, solution);
        }
      }
    }
  }
}

// The sink that a continuation that only gives its arguments, in order, as
// the solution passes them on to, which the call can then be given in its
// place.
const Sink *Outliner::PassedOn(mlir::Region &continuation, const Sink *succeed,
    const Sink *solution) {
  mlir::Block &block{continuation.front()};
  mlir::Operation *only{nullptr};
  for (mlir::Operation &op : block) {
    if (mlir::isa<merk::RootTypeOp>(op)) {
      continue;
    }
    if (only) {
      return nullptr;
    }
    only = &op;
  }
  const Sink *sink{nullptr};
  mlir::OperandRange values{only->getOperands()};
  if (mlir::isa<merk::SucceedOp>(only)) {
    sink = succeed;
  } else if (mlir::isa<merk::SolutionOp>(only)) {
    sink = solution;
  }
  if (!sink || !sink->cont ||
      !llvm::equal(values, block.getArguments(),
          [](mlir::Value v, mlir::BlockArgument a) { return v == a; })) {
    return nullptr;
  }
  return sink;
}

// The continuation and environment that a call is given for the rest of
// the code: its caller's, if the rest only gives its arguments as the
// solution, and otherwise the rest outlined, with an environment of what it
// uses in the caller's frame.
Sink Outliner::Continuation(mlir::Operation *call, mlir::Region &continuation,
    const Sink *succeed, const Sink *solution) {
  if (const Sink *sink{PassedOn(continuation, succeed, solution)}) {
    return *sink;
  }
  mlir::Location loc{call->getLoc()};
  Rewrite(continuation, succeed, solution);
  llvm::SmallVector<mlir::Value> captures;
  mlir::ArrayAttr layout;
  merk::ProcOp proc{Outline(continuation, {}, captures, layout)};
  builder_.setInsertionPoint(call);
  Sink sink;
  sink.env = MakeEnv(loc, captures, layout);
  sink.cont = merk::ContRefOp::create(builder_, loc,
      merk::ContType::get(builder_.getContext()), proc.getSymName());
  return sink;
}

void Outliner::RewriteCall(
    merk::NondetCallOp call, const Sink *succeed, const Sink *solution) {
  mlir::Location loc{call.getLoc()};
  Sink sink{Continuation(call, call.getContinuation(), succeed, solution)};
  builder_.setInsertionPoint(call);
  llvm::SmallVector<mlir::Value> inputs{call.getInputs()};
  inputs.append({sink.cont, sink.env});
  merk::CallOp::create(builder_, loc, mlir::TypeRange{}, call.getCallee(), inputs);
  merk::SucceedOp::create(builder_, loc, mlir::ValueRange{});
  call.erase();
}

// A semidet call of the closure's entry, which outlining has rewritten as
// it does every nondet procedure.
void Outliner::RewriteClosureCall(merk::NondetCallClosureOp call,
    const Sink *succeed, const Sink *solution) {
  mlir::Location loc{call.getLoc()};
  Sink sink{Continuation(call, call.getContinuation(), succeed, solution)};
  builder_.setInsertionPoint(call);
  llvm::SmallVector<mlir::Value> inputs{call.getInputs()};
  inputs.append({sink.cont, sink.env});
  merk::CallClosureOp::create(builder_, loc, mlir::TypeRange{},
      call.getClosure(), inputs, merk::Determinism::Semidet);
  merk::SucceedOp::create(builder_, loc, mlir::ValueRange{});
  call.erase();
}

// A semidet call of the instance's dispatch procedure, which outlining has
// rewritten as it does every nondet procedure.
void Outliner::RewriteMethodCall(merk::NondetCallMethodOp call,
    const Sink *succeed, const Sink *solution) {
  mlir::Location loc{call.getLoc()};
  Sink sink{Continuation(call, call.getContinuation(), succeed, solution)};
  builder_.setInsertionPoint(call);
  llvm::SmallVector<mlir::Value> inputs{call.getInputs()};
  inputs.append({sink.cont, sink.env});
  merk::CallMethodOp::create(builder_, loc, mlir::TypeRange{}, call.getInfo(),
      call.getMethod(), inputs, merk::Determinism::Semidet);
  merk::SucceedOp::create(builder_, loc, mlir::ValueRange{});
  call.erase();
}

void Outliner::RewriteEach(
    merk::EachOp each, const Sink *succeed, const Sink *solution) {
  mlir::Location loc{each.getLoc()};
  Sink inner;
  if (const Sink *sink{PassedOn(each.getContinuation(), succeed, solution)}) {
    inner = *sink;
  } else {
    Rewrite(each.getContinuation(), succeed, solution);
    llvm::SmallVector<mlir::Value> captures;
    mlir::ArrayAttr layout;
    merk::ProcOp proc{Outline(each.getContinuation(), {}, captures, layout)};
    builder_.setInsertionPoint(each);
    inner.env = MakeEnv(loc, captures, layout);
    inner.cont = merk::ContRefOp::create(builder_, loc,
        merk::ContType::get(builder_.getContext()), proc.getSymName());
  }
  // The generator runs in the place of merk.each, giving its solutions to
  // the continuation.
  Rewrite(each.getGenerator(), succeed, &inner);
  mlir::Block *block{each->getBlock()};
  block->getOperations().splice(each->getIterator(),
      each.getGenerator().front().getOperations());
  each.erase();
}

// The then part becomes a continuation whose environment has a slot after
// the values it uses, which it sets on entry: that the condition has a
// solution. The condition runs in the place of merk.soft_ite, giving its
// solutions to it, as the first branch of a disjunction whose second, run
// when the condition has no more, is the else part if the slot is not set.
void Outliner::RewriteSoftIte(
    merk::SoftIteOp ite, const Sink *succeed, const Sink *solution) {
  mlir::Location loc{ite.getLoc()};
  mlir::Type i1{builder_.getI1Type()};
  Rewrite(ite.getThenRegion(), succeed, solution);
  llvm::SmallVector<mlir::Value> captures;
  mlir::ArrayAttr layout;
  merk::ProcOp proc{Outline(ite.getThenRegion(), {i1}, captures, layout)};
  mlir::IntegerAttr found{
      builder_.getI32IntegerAttr(static_cast<int32_t>(captures.size()))};
  mlir::Block &entry{proc.getBody().front()};
  builder_.setInsertionPointToStart(&entry);
  merk::EnvSetOp::create(builder_, loc, entry.getArgument(0), found,
      mlir::arith::ConstantIntOp::create(builder_, loc, i1, 1), layout);
  builder_.setInsertionPoint(ite);
  Sink inner;
  inner.env = MakeEnv(loc, captures, layout);
  merk::EnvSetOp::create(builder_, loc, inner.env, found,
      mlir::arith::ConstantIntOp::create(builder_, loc, i1, 0), layout);
  inner.cont = merk::ContRefOp::create(builder_, loc,
      merk::ContType::get(builder_.getContext()), proc.getSymName());
  Rewrite(ite.getCondition(), succeed, &inner);
  Rewrite(ite.getElseRegion(), succeed, solution);
  builder_.setInsertionPoint(ite);
  auto disj{merk::DisjOp::create(builder_, loc, 2)};
  mlir::Block &first{disj.getBranches()[0].emplaceBlock()};
  first.getOperations().splice(
      first.end(), ite.getCondition().front().getOperations());
  mlir::Block &second{disj.getBranches()[1].emplaceBlock()};
  builder_.setInsertionPointToStart(&second);
  mlir::Value isSet{merk::EnvGetOp::create(builder_, loc, i1, inner.env, found,
      layout)};
  merk::GuardOp::create(builder_, loc,
      mlir::arith::XOrIOp::create(builder_, loc, isSet,
          mlir::arith::ConstantIntOp::create(builder_, loc, i1, 1)));
  second.getOperations().splice(
      second.end(), ite.getElseRegion().front().getOperations());
  ite.erase();
}

void Outliner::RewriteCommit(merk::CommitOp commit) {
  mlir::Location loc{commit.getLoc()};
  llvm::SmallVector<mlir::Value> captures;
  mlir::ArrayAttr layout;
  llvm::SmallVector<mlir::Type> results{commit.getResultTypes()};
  merk::ProcOp proc{Outline(
      commit.getGenerator(), results, captures, layout, commit.getResults())};
  Sink store;
  store.env = proc.getBody().front().getArgument(0);
  store.first = static_cast<unsigned>(captures.size());
  store.layout = layout;
  merk::ProcOp outer{proc_};
  proc_ = proc;
  Rewrite(proc.getBody(), nullptr, &store);
  proc_ = outer;
  builder_.setInsertionPoint(commit);
  mlir::Value env{MakeEnv(loc, captures, layout)};
  DescribeSlots(env, captures, commit.getResults());
  merk::CallOp::create(builder_, loc, mlir::TypeRange{}, proc.getSymName(),
      mlir::ValueRange{env});
  for (auto [i, result] : llvm::enumerate(commit.getResults())) {
    result.replaceAllUsesWith(merk::EnvGetOp::create(builder_, loc,
        result.getType(), env,
        builder_.getI32IntegerAttr(static_cast<int32_t>(store.first + i)),
        layout));
  }
  commit.erase();
}

// The index of an environment's slot.
static mlir::IntegerAttr Slot(mlir::OpBuilder &builder, std::size_t index) {
  return builder.getI32IntegerAttr(static_cast<int32_t>(index));
}

// The runtime's entry of a try (runtime/exception.cpp), declared as a det
// procedure: it takes a word it does not use and the goal's environment,
// whose first slot is the goal's code, and gives the words it gives back.
static llvm::StringRef TryEntry(mlir::ModuleOp module, bool canFail) {
  llvm::StringRef name{canFail ? "merk_try_semidet" : "merk_try_det"};
  if (!mlir::SymbolTable::lookupSymbolIn(module, name)) {
    mlir::MLIRContext *context{module.getContext()};
    mlir::OpBuilder builder{context};
    builder.setInsertionPointToEnd(module.getBody());
    mlir::Type word{merk::WordType::get(context)};
    llvm::SmallVector<mlir::Type> results(canFail ? 3 : 2, word);
    auto proc{merk::ProcOp::create(builder, module.getLoc(), name,
        builder.getFunctionType({word, merk::EnvType::get(context)}, results),
        merk::Determinism::Det)};
    proc.setPrivate();
  }
  return name;
}

static void MoveBlock(mlir::Block &block, mlir::Region &to) {
  to.push_back(block.getParent()->getBlocks().remove(&block));
}

// An if-then-else of `results` whose condition tests that the word holds
// `expected`, with the block `then` as its then part and no else part yet.
static merk::IteOp TestWord(mlir::OpBuilder &builder, mlir::Location loc,
    mlir::TypeRange results, mlir::Value word, std::int64_t expected,
    mlir::Block &then) {
  mlir::Type i64{builder.getI64Type()};
  auto ite{merk::IteOp::create(builder, loc, results)};
  mlir::OpBuilder::InsertionGuard guard{builder};
  builder.setInsertionPointToStart(&ite.getCondition().emplaceBlock());
  mlir::Value value{merk::FromWordOp::create(builder, loc, i64, word)};
  merk::GuardOp::create(builder, loc,
      mlir::arith::CmpIOp::create(builder, loc, mlir::arith::CmpIPredicate::eq,
          value, mlir::arith::ConstantIntOp::create(builder, loc, i64, expected)));
  merk::YieldOp::create(builder, loc, mlir::ValueRange{});
  MoveBlock(then, ite.getThenRegion());
  return ite;
}

// The goal becomes a procedure of an environment in the caller's frame,
// which serves as the closure that the runtime's entry calls: its first
// slot is the procedure's code, then come the values the goal uses, then
// a slot for each of its outputs, which it writes before it succeeds. What
// the entry gives back chooses the part: the succeeded part reads the
// outputs from their slots, and the exception part takes the univ.
void Outliner::RewriteTry(
    merk::TryOp attempt, const Sink *succeed, const Sink *solution) {
  mlir::MLIRContext *context{module_.getContext()};
  mlir::Location loc{attempt.getLoc()};
  bool canFail{attempt.getCanFail()};
  mlir::Block &succeeded{attempt.getSucceeded().front()};
  llvm::SetVector<mlir::Value> used;
  mlir::getUsedValuesDefinedAbove(attempt.getGoal(), used);
  llvm::SmallVector<mlir::Value> captures{used.begin(), used.end()};
  CaptureTypeInfos(captures, attempt,
      mlir::ValueRange{succeeded.getArguments()});
  // The code's slot, whose procedure is named once it is outlined.
  builder_.setInsertionPoint(attempt);
  auto code{merk::ContRefOp::create(builder_, loc,
      merk::ContType::get(context), proc_.getSymName())};
  captures.insert(captures.begin(), code);
  llvm::SmallVector<mlir::Attribute> types;
  for (mlir::Value capture : captures) {
    types.push_back(mlir::TypeAttr::get(capture.getType()));
  }
  for (mlir::Type type : succeeded.getArgumentTypes()) {
    types.push_back(mlir::TypeAttr::get(type));
  }
  mlir::ArrayAttr layout{mlir::ArrayAttr::get(context, types)};
  std::size_t base{captures.size()};
  merk::ProcOp goal{OutlineWith(attempt.getGoal(), captures, layout)};
  code.setCallee(goal.getSymName());
  mlir::Block &entry{goal.getBody().front()};
  mlir::Value env{entry.getArgument(0)};
  if (auto yield{mlir::dyn_cast<merk::YieldOp>(entry.getTerminator())}) {
    builder_.setInsertionPoint(yield);
    for (auto [i, value] : llvm::enumerate(yield.getValues())) {
      merk::EnvSetOp::create(
          builder_, loc, env, Slot(builder_, base + i), value, layout);
    }
    merk::SucceedOp::create(builder_, loc, mlir::ValueRange{});
    yield.erase();
  }
  merk::ProcOp outer{proc_};
  proc_ = goal;
  Rewrite(goal.getBody(), nullptr, nullptr);
  proc_ = outer;
  // The call of the entry, and the parts.
  builder_.setInsertionPoint(attempt);
  mlir::Value shared{MakeEnv(loc, captures, layout)};
  DescribeSlots(shared, captures, mlir::ValueRange{succeeded.getArguments()});
  mlir::Type word{merk::WordType::get(context)};
  mlir::Type i64{builder_.getI64Type()};
  llvm::SmallVector<mlir::Type> words(canFail ? 3 : 2, word);
  mlir::Value unused{merk::ToWordOp::create(builder_, loc, word,
      mlir::arith::ConstantIntOp::create(builder_, loc, i64, 0))};
  auto call{merk::CallOp::create(builder_, loc, words,
      TryEntry(module_, canFail), mlir::ValueRange{unused, shared})};
  mlir::Value exception{call.getResult(canFail ? 2 : 1)};
  mlir::TypeRange results{attempt.getResultTypes()};
  // The succeeded part reads the outputs from their slots.
  builder_.setInsertionPointToStart(&succeeded);
  for (auto [i, argument] : llvm::enumerate(succeeded.getArguments())) {
    argument.replaceAllUsesWith(merk::EnvGetOp::create(builder_, loc,
        argument.getType(), shared, Slot(builder_, base + i), layout));
  }
  succeeded.eraseArguments(0, succeeded.getNumArguments());
  mlir::Block &caught{attempt.getException().front()};
  // The exception's word, as the univ, before anything after the call can
  // collect.
  builder_.setInsertionPointAfter(call);
  caught.getArgument(0).replaceAllUsesWith(merk::FromWordOp::create(
      builder_, loc, caught.getArgument(0).getType(), exception));
  caught.eraseArgument(0);
  builder_.setInsertionPoint(attempt);
  // det: the exception's word is 0 if the goal succeeded. semidet: the
  // kind is 0 if it succeeded, 1 if it failed, 2 if it threw.
  mlir::Value kind{canFail ? call.getResult(0) : exception};
  merk::IteOp outerIte{TestWord(builder_, loc, results, kind, 0, succeeded)};
  if (!canFail) {
    MoveBlock(caught, outerIte.getElseRegion());
  } else {
    builder_.setInsertionPointToStart(&outerIte.getElseRegion().emplaceBlock());
    merk::IteOp inner{TestWord(
        builder_, loc, results, kind, 1, attempt.getFailed().front())};
    MoveBlock(caught, inner.getElseRegion());
    builder_.setInsertionPointAfter(inner);
    merk::YieldOp::create(builder_, loc, inner.getResults());
  }
  attempt.replaceAllUsesWith(outerIte.getResults());
  attempt.erase();
  // The parts may give solutions, or have constructs to outline.
  for (mlir::Region &region : outerIte->getRegions()) {
    Rewrite(region, succeed, solution);
  }
}

// The generator and the step share an environment: the values either uses
// from outside it, then a slot for each accumulator. The step becomes a
// continuation that takes a solution's values, reads the accumulators from
// their slots, and writes the new ones back; it fails, to have the
// generator go on, unless the step said not to. The generator becomes a
// procedure that gives its solutions to it, which fails when it has no more
// and succeeds when the step stopped it, and is called in the place of
// merk.aggregate in the condition of an if-then-else, so that either way the
// code after it reads the accumulators from their slots.
void Outliner::RewriteAggregate(merk::AggregateOp aggregate) {
  mlir::MLIRContext *context{module_.getContext()};
  mlir::Location loc{aggregate.getLoc()};
  mlir::Type i1{builder_.getI1Type()};
  Rewrite(aggregate.getStep(), nullptr, nullptr);
  llvm::SetVector<mlir::Value> used;
  mlir::getUsedValuesDefinedAbove(aggregate->getRegions(), used);
  llvm::SmallVector<mlir::Value> captures{used.begin(), used.end()};
  CaptureTypeInfos(captures, aggregate, aggregate.getInitial());
  llvm::SmallVector<mlir::Attribute> types;
  for (mlir::Value capture : captures) {
    types.push_back(mlir::TypeAttr::get(capture.getType()));
  }
  for (mlir::Type type : aggregate.getResultTypes()) {
    types.push_back(mlir::TypeAttr::get(type));
  }
  mlir::ArrayAttr layout{mlir::ArrayAttr::get(context, types)};
  // The accumulators' slots follow the captures'.
  std::size_t base{captures.size()};
  // The step: its accumulator arguments become reads of their slots.
  unsigned count{aggregate.getNumResults()};
  merk::ProcOp step{OutlineWith(aggregate.getStep(), captures, layout)};
  mlir::Block &entry{step.getBody().front()};
  mlir::Value env{entry.getArgument(0)};
  unsigned first{entry.getNumArguments() - count};
  for (unsigned i{0}; i < count; ++i) {
    mlir::BlockArgument argument{entry.getArgument(first + i)};
    argument.replaceAllUsesWith(merk::EnvGetOp::create(
        builder_, loc, argument.getType(), env, Slot(builder_, base + i), layout));
  }
  entry.eraseArguments(first, count);
  step.setFunctionType(mlir::FunctionType::get(context,
      entry.getArgumentTypes(), {}));
  auto yield{mlir::cast<merk::YieldOp>(entry.getTerminator())};
  builder_.setInsertionPoint(yield);
  for (auto [i, value] : llvm::enumerate(yield.getValues().drop_front())) {
    merk::EnvSetOp::create(builder_, loc, env, Slot(builder_, base + i), value, layout);
  }
  merk::GuardOp::create(builder_, loc,
      mlir::arith::XOrIOp::create(builder_, loc, yield.getValues().front(),
          mlir::arith::ConstantIntOp::create(builder_, loc, i1, 1)));
  merk::SucceedOp::create(builder_, loc, mlir::ValueRange{});
  yield.erase();
  // The generator, which gives its solutions to the step.
  merk::ProcOp generator{
      OutlineWith(aggregate.getGenerator(), captures, layout)};
  mlir::Block &start{generator.getBody().front()};
  builder_.setInsertionPointToStart(&start);
  Sink sink;
  sink.env = start.getArgument(0);
  sink.cont = merk::ContRefOp::create(builder_, loc,
      merk::ContType::get(context), step.getSymName());
  merk::ProcOp outer{proc_};
  proc_ = generator;
  Rewrite(generator.getBody(), nullptr, &sink);
  proc_ = outer;
  builder_.setInsertionPoint(aggregate);
  mlir::Value shared{MakeEnv(loc, captures, layout)};
  DescribeSlots(shared, captures, aggregate.getInitial());
  for (auto [i, value] : llvm::enumerate(aggregate.getInitial())) {
    merk::EnvSetOp::create(builder_, loc, shared, Slot(builder_, base + i), value, layout);
  }
  auto ite{merk::IteOp::create(builder_, loc, mlir::TypeRange{})};
  for (mlir::Region &region : ite->getRegions()) {
    builder_.setInsertionPointToStart(&region.emplaceBlock());
    merk::YieldOp::create(builder_, loc, mlir::ValueRange{});
  }
  builder_.setInsertionPointToStart(&ite.getCondition().front());
  merk::CallOp::create(builder_, loc, mlir::TypeRange{},
      generator.getSymName(), mlir::ValueRange{shared});
  builder_.setInsertionPointAfter(ite);
  for (auto [i, result] : llvm::enumerate(aggregate.getResults())) {
    result.replaceAllUsesWith(merk::EnvGetOp::create(
        builder_, loc, result.getType(), shared, Slot(builder_, base + i), layout));
  }
  aggregate.erase();
}

void Outliner::Deliver(
    mlir::Operation *end, mlir::ValueRange values, const Sink &sink) {
  mlir::Location loc{end->getLoc()};
  builder_.setInsertionPoint(end);
  if (sink.cont) {
    merk::CallContOp::create(builder_, loc, sink.cont, sink.env, values);
  } else {
    for (auto [i, value] : llvm::enumerate(values)) {
      merk::EnvSetOp::create(builder_, loc, sink.env,
          builder_.getI32IntegerAttr(static_cast<int32_t>(sink.first + i)),
          value, sink.layout);
    }
  }
  // It stops if the continuation asks it to; the stored solution is the
  // first, after which it stops.
  merk::SucceedOp::create(builder_, loc, mlir::ValueRange{});
  end->erase();
}

// A procedure of the region's code, which takes an environment of the
// values it uses from outside it, then of slots of the types `slots`, and
// then the region's arguments.
merk::ProcOp Outliner::Outline(mlir::Region &region,
    llvm::ArrayRef<mlir::Type> slots, llvm::SmallVectorImpl<mlir::Value> &captures,
    mlir::ArrayAttr &layout, mlir::ValueRange slotValues) {
  mlir::MLIRContext *context{module_.getContext()};
  mlir::Location loc{region.getParentOp()->getLoc()};
  llvm::SetVector<mlir::Value> used;
  mlir::getUsedValuesDefinedAbove(region, region, used);
  captures.assign(used.begin(), used.end());
  CaptureTypeInfos(captures, region.getParentOp(), slotValues);
  llvm::SmallVector<mlir::Attribute> types;
  for (mlir::Value capture : captures) {
    types.push_back(mlir::TypeAttr::get(capture.getType()));
  }
  for (mlir::Type slot : slots) {
    types.push_back(mlir::TypeAttr::get(slot));
  }
  layout = mlir::ArrayAttr::get(context, types);
  return OutlineWith(region, captures, layout);
}

// A procedure of the region's code, which takes an environment of the
// layout, whose first slots are the captures, and then the region's
// arguments.
merk::ProcOp Outliner::OutlineWith(
    mlir::Region &region, mlir::ValueRange captures, mlir::ArrayAttr layout) {
  mlir::MLIRContext *context{module_.getContext()};
  mlir::Location loc{region.getParentOp()->getLoc()};
  mlir::Type env{merk::EnvType::get(context)};
  llvm::SmallVector<mlir::Type> inputs{env};
  for (mlir::Type type : region.front().getArgumentTypes()) {
    inputs.push_back(type);
  }
  std::string name{(proc_.getSymName() + ".cont." +
      llvm::Twine(outlined_[proc_.getSymName()]++)).str()};
  builder_.setInsertionPointAfter(proc_);
  auto proc{merk::ProcOp::create(builder_, loc, name,
      mlir::FunctionType::get(context, inputs, {}), merk::Determinism::Semidet)};
  proc.setPrivate();
  proc.getBody().takeBody(region);
  mlir::Block &entry{proc.getBody().front()};
  mlir::Value envArgument{entry.insertArgument(0u, env, loc)};
  builder_.setInsertionPointToStart(&entry);
  llvm::SmallVector<mlir::Value> values;
  for (auto [i, capture] : llvm::enumerate(captures)) {
    mlir::Value value{merk::EnvGetOp::create(builder_, loc, capture.getType(),
        envArgument, builder_.getI32IntegerAttr(static_cast<int32_t>(i)),
        layout)};
    capture.replaceUsesWithIf(value, [&](mlir::OpOperand &use) {
      return proc->isProperAncestor(use.getOwner());
    });
    values.push_back(value);
  }
  // What the captures' types are, now that they are this procedure's.
  for (auto [capture, value] : llvm::zip_equal(captures, values)) {
    merk::RootTypeOp note{NoteOf(capture)};
    if (!note) {
      // A word of a value whose type says what it is, as a specialized
      // procedure's call passes a closure's captured value: a note of that
      // type, for the collector.
      if (mlir::isa<merk::WordType>(value.getType())) {
        if (mlir::Type type{TypedOf(capture)}) {
          merk::RootTypeOp::create(builder_, loc, value, mlir::ValueRange{},
              mlir::TypeAttr::get(type));
        }
      }
      continue;
    }
    llvm::SmallVector<mlir::Value> infos;
    for (mlir::Value info : note.getInfos()) {
      auto found{llvm::find(captures, info)};
      if (found == captures.end()) {
        infos.clear();
        break;
      }
      infos.push_back(values[found - captures.begin()]);
    }
    if (!infos.empty()) {
      merk::RootTypeOp::create(builder_, loc, value, infos);
    }
  }
  return proc;
}

mlir::Value Outliner::MakeEnv(
    mlir::Location loc, mlir::ValueRange captures, mlir::ArrayAttr layout) {
  return merk::EnvNewOp::create(builder_, loc,
      merk::EnvType::get(module_.getContext()), captures, layout);
}

void PruneSolutions(mlir::ModuleOp module) { PruneUnused(module); }

void OutlineNondeterminism(
    mlir::ModuleOp module, llvm::ArrayRef<std::string> summaryDirs) {
  Outliner{module, summaryDirs}.Run();
}

// For each procedure that other modules may call: "throws" if it may throw
// by itself or by a procedure of the module it reaches, and otherwise the
// procedures of other modules it reaches, which the reader follows
// (Summaries).
std::string ThrowSummary(mlir::ModuleOp module) {
  llvm::StringMap<ThrowFacts> local;
  for (auto proc : module.getOps<merk::ProcOp>()) {
    if (!proc.getBody().empty()) {
      Scan(proc.getBody(), local[proc.getSymName()]);
    }
  }
  std::vector<std::string> lines;
  for (auto proc : module.getOps<merk::ProcOp>()) {
    if (proc.isPrivate() || proc.getBody().empty()) {
      continue;
    }
    bool throws{false};
    llvm::SetVector<llvm::StringRef> external;
    llvm::StringSet<> seen;
    llvm::SmallVector<llvm::StringRef> work{proc.getSymName()};
    while (!work.empty() && !throws) {
      llvm::StringRef name{work.pop_back_val()};
      if (!seen.insert(name).second) {
        continue;
      }
      auto it{local.find(name)};
      if (it == local.end()) {
        external.insert(name);
        continue;
      }
      throws = it->second.throws;
      work.append(it->second.callees.begin(), it->second.callees.end());
    }
    std::string line{proc.getSymName().str()};
    if (throws) {
      line += " throws";
    } else {
      line += " calls";
      for (llvm::StringRef callee : external) {
        line += " " + callee.str();
      }
    }
    lines.push_back(std::move(line));
  }
  llvm::sort(lines);
  std::string text{"merkurius-throws 1\n"};
  for (const std::string &line : lines) {
    text += line + "\n";
  }
  return text;
}

} // namespace merkurius::codegen
