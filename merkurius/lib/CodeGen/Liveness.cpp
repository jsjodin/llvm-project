//===-- lib/CodeGen/Liveness.cpp - What is live at a safepoint ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Puts a merk.live before each operation at which a collection can happen,
// listing the values the collector must find there with their merk types,
// which lowering loses (docs/INPROGRESS.md, Statepoints and stack maps).
//
//===----------------------------------------------------------------------===//

#include "merkurius/CodeGen/MLIRGen.h"
#include "merkurius/CodeGen/Lowering.h"
#include "merkurius/Dialect/Merk/IR/MerkDialect.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/Regex.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"

namespace merkurius::codegen {
namespace {

using Live = llvm::SmallSetVector<mlir::Value, 8>;

// A value the collector follows.
bool IsRoot(mlir::Type type) {
  return mlir::isa<merk::TermType, merk::WordType, merk::StringType,
      merk::ArrayType, merk::ClosureType, merk::TypeInfoType,
      merk::TypeclassInfoType, merk::RefType>(type);
}

// An operation that makes a cell, which can start a collection. What it stores
// is live while it does.
// A type_info whose arguments are all static is a global, as lowering makes
// it, and allocates nothing.
bool IsStaticTypeInfo(mlir::Value value) {
  auto info{value.getDefiningOp<merk::TypeInfoOp>()};
  return info && llvm::all_of(info->getOperands(), IsStaticTypeInfo);
}

bool Allocates(mlir::Operation *op) {
  if (auto info{mlir::dyn_cast<merk::TypeInfoOp>(op)}) {
    return !IsStaticTypeInfo(info.getResult());
  }
  // A record by value is no cell (docs/INPROGRESS.md, Flat records).
  if (auto construct{mlir::dyn_cast<merk::ConstructOp>(op)}) {
    return mlir::isa<merk::TermType>(construct.getType());
  }
  // A get in polymorphic code, which boxes a record an array holds inline
  // (runtime/record.h).
  if (auto get{mlir::dyn_cast<merk::ArrayGetOp>(op)}) {
    return static_cast<bool>(get.getElementTypeInfo());
  }
  return mlir::isa<merk::ConstructOp, merk::ClosureOp, merk::TypeInfoOp,
      merk::TypeclassInfoOp, merk::ArrayNewOp, merk::ArrayCopyOp,
      merk::ArrayFromListOp, merk::ArrayResizeOp>(op);
}

// An operation that runs Merkurius code, which can collect.
// A receive goal's merk.select calls its matchers and the library in a
// loop (Lowering.cpp, LowerSelect).
bool Calls(mlir::Operation *op) {
  return mlir::isa<merk::CallOp, merk::CallClosureOp, merk::CallMethodOp,
      merk::CallContOp, merk::UnifyWordOp, merk::CompareWordOp,
      merk::SelectOp>(op);
}

void Union(Live &into, const Live &from) {
  into.insert(from.begin(), from.end());
}

class Marker {
public:
  explicit Marker(merk::ProcOp proc)
      : dominance_{proc},
        printed_{proc->getParentOfType<mlir::ModuleOp>()->hasAttr(
            "merk.no_root_types")} {
    llvm::SmallVector<merk::RootTypeOp> notes;
    proc.walk([&](merk::RootTypeOp note) { notes.push_back(note); });
    for (merk::RootTypeOp note : notes) {
      if (mlir::TypeAttr described{note.getDescribedAttr()}) {
        typed_.try_emplace(note.getValue(), described.getValue());
      } else {
        infos_[note.getValue()].assign(
            note.getInfos().begin(), note.getInfos().end());
      }
      note.erase();
    }
    // A polymorphic get's element, whose type_info the get has.
    proc.walk([&](merk::ArrayGetOp get) {
      if (mlir::Value info{get.getElementTypeInfo()}) {
        infos_.try_emplace(
            get.getElement(), llvm::SmallVector<mlir::Value>{info});
      }
    });
  }

  void Scan(mlir::Block &block, Live &live);

private:
  void ScanRegions(mlir::Operation *op, Live &live);
  void Mark(mlir::Operation *op, Live &live);

public:
  void MarkRegionCalls(mlir::Operation *op);

private:
  // Whether the type_infos are defined before `op`. A value can be made before
  // the code that finds its type_info.
  bool Available(llvm::ArrayRef<mlir::Value> infos, mlir::Operation *op);
  mlir::Value Described(mlir::Value value);
  // The type that says what a value Described gave is: its own, or the
  // one a note gives its word.
  mlir::Type TypeOf(mlir::Value described) const {
    mlir::Type noted{typed_.lookup(described)};
    return noted ? noted : described.getType();
  }

public:
  // What was made only to say a root's type and no safepoint needed: left
  // between a call and the return, it would stop a tail call.
  void EraseUnusedTypeInfos();

private:

  // The type_infos of each polymorphic value that has them.
  llvm::DenseMap<mlir::Value, llvm::SmallVector<mlir::Value, 2>> infos_;
  // The type of the value that each word with a note of it holds.
  llvm::DenseMap<mlir::Value, mlir::Type> typed_;
  mlir::DominanceInfo dominance_;
  // Read back from what -emit-merk printed, which has no notes.
  bool printed_;
};

// A value defined outside `op` that something inside it uses.
void UsesInside(mlir::Operation *op, Live &uses) {
  for (mlir::Region &region : op->getRegions()) {
    region.walk([&](mlir::Operation *inner) {
      for (mlir::Value operand : inner->getOperands()) {
        if (!op->isProperAncestor(operand.getParentBlock()->getParentOp()) &&
            operand.getParentBlock()->getParentOp() != op) {
          uses.insert(operand);
        }
      }
    });
  }
}

} // namespace

// Whether a value's type says all there is to know about it.
bool IsPolymorphic(mlir::Type type) {
  if (mlir::isa<merk::WordType>(type)) {
    return true;
  }
  if (auto array{mlir::dyn_cast<merk::ArrayType>(type)}) {
    return IsPolymorphic(array.getElement());
  }
  auto term{mlir::dyn_cast<merk::TermType>(type)};
  static const llvm::Regex variable{"[(, {]T[0-9]+[,)} ]|some \\["};
  return term && variable.match(term.getName());
}

namespace {

// The value that says what `value` is: of those that are it at another type
// across conversions to and from a word, as a callee's instance of a type is
// made the caller's, one with a type or a note that says (TypeOf). Only
// coercions that the code uses are followed, as MarkSafepoints erased the
// others.
mlir::Value Marker::Described(mlir::Value value) {
  llvm::SetVector<mlir::Value> seen;
  seen.insert(value);
  for (std::size_t i = 0; i < seen.size(); ++i) {
    mlir::Value at{seen[i]};
    if (!IsPolymorphic(at.getType()) || infos_.count(at) ||
        typed_.count(at)) {
      return at;
    }
    if (mlir::Operation *def{at.getDefiningOp()};
        def && mlir::isa<merk::ToWordOp, merk::FromWordOp>(def)) {
      seen.insert(def->getOperand(0));
    }
    for (mlir::Operation *user : at.getUsers()) {
      if (mlir::isa<merk::ToWordOp, merk::FromWordOp>(user)) {
        seen.insert(user->getResult(0));
      }
    }
  }
  return value;
}

void Marker::EraseUnusedTypeInfos() {
  llvm::SmallVector<mlir::Value> work;
  for (auto &entry : infos_) {
    work.append(entry.second.begin(), entry.second.end());
  }
  // A value can be on the list more than once, as two values' type_info or
  // an op's operand twice; one whose op is erased is gone.
  llvm::DenseSet<mlir::Value> erased;
  while (!work.empty()) {
    mlir::Value value{work.pop_back_val()};
    if (erased.contains(value)) {
      continue;
    }
    mlir::Operation *def{value.getDefiningOp()};
    if (!def || !value.use_empty() ||
        !mlir::isa<merk::TypeInfoWordOp, merk::TypeclassInfoWordOp,
            merk::TypeInfoOp>(def)) {
      continue;
    }
    work.append(def->operand_begin(), def->operand_end());
    erased.insert(def->result_begin(), def->result_end());
    def->erase();
  }
}

bool Marker::Available(llvm::ArrayRef<mlir::Value> infos, mlir::Operation *op) {
  return llvm::all_of(infos, [&](mlir::Value info) {
    return dominance_.properlyDominates(info, op);
  });
}

void Marker::Mark(mlir::Operation *op, Live &live) {
  llvm::SmallVector<mlir::Value> values;
  llvm::SmallVector<mlir::Attribute> types;
  llvm::SmallVector<std::int64_t> counts;
  mlir::Builder builder{op->getContext()};
  llvm::SmallSetVector<mlir::Value, 8> all{live.begin(), live.end()};
  // A select's matchers take its captured values at each of its calls, and
  // the library its type_infos, though neither may be used after.
  if (Allocates(op) || mlir::isa<merk::SelectOp>(op)) {
    all.insert(op->operand_begin(), op->operand_end());
  }
  // A call that is given an environment runs while it is in use, though it may
  // not be used after.
  if (Calls(op)) {
    for (mlir::Value operand : op->getOperands()) {
      if (mlir::isa<merk::EnvType>(operand.getType())) {
        all.insert(operand);
      }
    }
  }
  // What a root's type_infos are needs them live here, and so before here.
  llvm::SmallVector<mlir::Value> roots{all.begin(), all.end()};
  for (mlir::Value value : roots) {
    auto it{infos_.find(Described(value))};
    if (it != infos_.end() && Available(it->second, op)) {
      all.insert(it->second.begin(), it->second.end());
      live.insert(it->second.begin(), it->second.end());
    }
  }
  for (mlir::Value value : all) {
    if (value.getDefiningOp<merk::HoleOp>()) {
      continue; // Null, until the call fills it through the cell.
    }
    if (auto construct{value.getDefiningOp<merk::ConstructOp>()};
        construct && construct.getArguments().empty()) {
      // A constant, which needs no type_info: it can be made before what
      // gives its type, as a [] in a procedure with an existential type.
      continue;
    }
    if (IsRoot(value.getType())) {
      mlir::Value described{Described(value)};
      values.push_back(value);
      types.push_back(mlir::TypeAttr::get(TypeOf(described)));
      auto it{infos_.find(described)};
      if (it != infos_.end() && Available(it->second, op)) {
        values.append(it->second.begin(), it->second.end());
        counts.push_back(it->second.size());
      } else {
        if (IsPolymorphic(TypeOf(described)) && !printed_) {
          std::string text;
          llvm::raw_string_ostream os{text};
          os << "not yet implemented: a garbage collector root of type "
             << TypeOf(described) << " whose type_infos are not known, in "
             << op->getParentOfType<merk::ProcOp>().getSymName() << ": "
             << value;
          llvm::report_fatal_error(llvm::StringRef{text});
        }
        counts.push_back(0);
      }
    } else if (auto env{value.getDefiningOp<merk::EnvNewOp>()}) {
      // One of this frame, given by its layout. One that is an argument is
      // in the frame of a caller, which lists it.
      if (llvm::any_of(env.getLayout().getAsValueRange<mlir::TypeAttr>(),
              IsRoot)) {
        llvm::SmallVector<mlir::Type> layout{
            env.getLayout().getAsValueRange<mlir::TypeAttr>()};
        // A field with type_infos: the field's type, and for each type_info
        // the field it is in, as the width of an integer type, plus one.
        for (auto [field, type] : llvm::zip(env.getValues(), layout)) {
          if (auto construct{field.getDefiningOp<merk::ConstructOp>()};
              construct && construct.getArguments().empty()) {
            type = mlir::IntegerType::get(op->getContext(), 64); // a constant
            continue;
          }
          // A word of a value whose type says what it is, as a root's.
          mlir::Value at{Described(field)};
          if (!IsPolymorphic(TypeOf(at))) {
            type = TypeOf(at);
            continue;
          }
          auto it{infos_.find(at)};
          if (it == infos_.end()) {
            continue;
          }
          llvm::SmallVector<mlir::Type> described{type};
          for (mlir::Value info : it->second) {
            auto place{llvm::find(env.getValues(), info)};
            if (place == env.getValues().end()) {
              described.clear();
              break;
            }
            described.push_back(mlir::IntegerType::get(op->getContext(),
                static_cast<unsigned>(place - env.getValues().begin()) + 1));
          }
          if (!described.empty()) {
            type = mlir::TupleType::get(op->getContext(), described);
          }
        }
        // The slots after the captures, which outlining says the types of.
        if (auto slots{env->getAttrOfType<mlir::ArrayAttr>("slot_infos")}) {
          std::size_t first{env.getValues().size()};
          for (auto [k, attribute] : llvm::enumerate(slots)) {
            auto places{mlir::cast<mlir::ArrayAttr>(attribute)};
            if (places.empty()) {
              continue;
            }
            llvm::SmallVector<mlir::Type> described{layout[first + k]};
            for (mlir::Attribute place : places) {
              described.push_back(mlir::IntegerType::get(op->getContext(),
                  static_cast<unsigned>(
                      mlir::cast<mlir::IntegerAttr>(place).getInt()) +
                      1));
            }
            layout[first + k] = mlir::TupleType::get(op->getContext(), described);
          }
        }
        for (mlir::Type type : layout) {
          if (IsPolymorphic(type) && !printed_) {
            std::string text;
            llvm::raw_string_ostream os{text};
            os << "not yet implemented: an environment field of type " << type
               << " whose type_infos are not known, in "
               << op->getParentOfType<merk::ProcOp>().getSymName();
            llvm::report_fatal_error(llvm::StringRef{text});
          }
        }
        values.push_back(value);
        types.push_back(mlir::TypeAttr::get(
            mlir::TupleType::get(op->getContext(), layout)));
        counts.push_back(0);
      }
    }
  }
  mlir::OpBuilder before{op};
  auto marker{merk::LiveOp::create(
      before, op->getLoc(), values, builder.getArrayAttr(types))};
  marker->setAttr("info_counts", builder.getI64ArrayAttr(counts));
}

// Nothing collects during a region. Its calls say so, as the optimizer can
// inline the outlined region into a function that has safepoints.
void Marker::MarkRegionCalls(mlir::Operation *op) {
  op->walk([](mlir::Operation *inner) {
    if (Calls(inner)) {
      mlir::OpBuilder before{inner};
      auto live{merk::LiveOp::create(before, inner->getLoc(), mlir::ValueRange{},
          before.getArrayAttr({}))};
      live->setAttr("in_region", before.getUnitAttr());
    }
  });
}

void Marker::ScanRegions(mlir::Operation *op, Live &live) {
  Live after{live};
  if (auto ite{mlir::dyn_cast<merk::IteOp>(op)}) {
    Live thenLive{after};
    Scan(ite.getThenRegion().front(), thenLive);
    Live elseLive{after};
    Scan(ite.getElseRegion().front(), elseLive);
    live = after;
    Union(live, thenLive);
    Union(live, elseLive);
    Scan(ite.getCondition().front(), live);
    return;
  }
  if (mlir::isa<merk::SwitchOp>(op)) {
    for (mlir::Region &region : op->getRegions()) {
      Live caseLive{after};
      Scan(region.front(), caseLive);
      Union(live, caseLive);
    }
    return;
  }
  // Any other: what any of its regions uses is live in all of them, which is
  // more than need be, but only for constructs that outlining has mostly
  // taken away. OpenMP's regions have no safepoints (D2).
  Live uses;
  UsesInside(op, uses);
  Union(live, uses);
  // A target data region stays in its function, and the host runs it.
  if (mlir::isa<mlir::omp::OpenMPDialect>(op->getDialect()) &&
      !mlir::isa<mlir::omp::TargetDataOp>(op)) {
    MarkRegionCalls(op);
    return;
  }
  for (mlir::Region &region : op->getRegions()) {
    for (mlir::Block &block : region) {
      Live inner{after};
      Union(inner, uses);
      Scan(block, inner);
    }
  }
}

void Marker::Scan(mlir::Block &block, Live &live) {
  for (mlir::Operation &op :
      llvm::make_early_inc_range(llvm::reverse(block))) {
    if (mlir::isa<merk::LiveOp>(op)) {
      continue;
    }
    for (mlir::Value result : op.getResults()) {
      live.remove(result);
    }
    if (op.getNumRegions() != 0) {
      ScanRegions(&op, live);
    }
    if (Calls(&op) || Allocates(&op)) {
      Mark(&op, live);
    }
    live.insert(op.operand_begin(), op.operand_end());
  }
  for (mlir::BlockArgument argument : block.getArguments()) {
    live.remove(argument);
  }
}

} // namespace

namespace {
// Whether the op, or one in its regions, fails with nothing that declares
// it: a negation fails when its goal succeeds, and a switch with can_fail
// when no case has the value. merk.fail and merk.guard declare no effects,
// which makes the ops around them effectful, but these two can fail with
// pure regions. Such an op is a test, not dead, when nothing uses it.
bool FailsByItself(mlir::Operation *op) {
  return op
      ->walk([](mlir::Operation *inner) {
        auto switchOp{mlir::dyn_cast<merk::SwitchOp>(inner)};
        return mlir::isa<merk::NotOp>(inner) ||
                (switchOp && switchOp.getCanFail())
            ? mlir::WalkResult::interrupt()
            : mlir::WalkResult::advance();
      })
      .wasInterrupted();
}

bool Unused(mlir::Operation *op) {
  return mlir::isOpTriviallyDead(op) && !FailsByItself(op);
}
} // namespace

void EraseUnusedOps(mlir::Operation *root) {
  // On the list, and not yet erased: an op in the regions of one erased
  // goes with it.
  llvm::DenseSet<mlir::Operation *> pending;
  llvm::SmallVector<mlir::Operation *> work;
  root->walk([&](mlir::Operation *op) {
    if (op != root && Unused(op) && pending.insert(op).second) {
      work.push_back(op);
    }
  });
  while (!work.empty()) {
    mlir::Operation *op{work.pop_back_val()};
    if (!pending.erase(op)) {
      continue;
    }
    // What the op and those in its regions use from outside it, which may
    // be left unused.
    llvm::SmallVector<mlir::Operation *> defs;
    op->walk([&](mlir::Operation *inner) {
      if (inner != op) {
        pending.erase(inner);
      }
      for (mlir::Value operand : inner->getOperands()) {
        if (mlir::Operation *def{operand.getDefiningOp()};
            def && !op->isAncestor(def)) {
          defs.push_back(def);
        }
      }
    });
    op->erase();
    for (mlir::Operation *def : defs) {
      if (Unused(def) && pending.insert(def).second) {
        work.push_back(def);
      }
    }
  }
}

void MarkSafepoints(mlir::ModuleOp module) {
  // What says a root's type is what the code uses (Described), whatever
  // pass left a coercion unused.
  EraseUnusedOps(module);
  for (auto proc : module.getOps<merk::ProcOp>()) {
    if (proc.isExternal()) {
      continue;
    }
    Marker marker{proc};
    // A procedure that runs only on a parallel region's threads, as a block
    // of a parallel loop's iterations does, has no safepoints, as the
    // region has none (D2).
    if (proc->hasAttr(kInRegionAttrName)) {
      marker.MarkRegionCalls(proc);
      continue;
    }
    Live live;
    marker.Scan(proc.getBody().front(), live);
    marker.EraseUnusedTypeInfos();
  }
}

} // namespace merkurius::codegen
