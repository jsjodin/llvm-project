//===-- lib/Semantics/check-host-access.cpp -------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "merkurius/Semantics/check-host-access.h"
#include "merkurius/Semantics/symbols.h"
#include "merkurius/Semantics/types.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Frontend/OpenMP/OMP.h"
#include <optional>
#include <string>
#include <vector>

namespace merkurius::semantics {

using namespace parser::literals;

namespace {

// Where a procedure's host part first uses an argument's elements: the use
// itself, at the end of any chain of calls, and whether it writes them.
struct Use {
  std::string what; // "array.set", "a closure call", ...
  TokenRange where;
  // At the end of the chain: what uses them there.
  std::string root;
  const ProcedureBody *in;
  bool writes;
};

// What a variable is a version of: an argument of the procedure, by its
// position, or an array that a data region maps, by its number in mapped_.
struct Origin {
  bool region;
  unsigned index;
  bool operator==(const Origin &that) const {
    return region == that.region && index == that.index;
  }
};

// An array that a data region of the body being walked maps.
struct Mapped {
  const Body *scope;
  std::string name;
};

bool IsArray(const Type *type) {
  return type && type->kind == TypeKind::Named && type->constructor &&
      type->constructor->module == "array" && type->constructor->name == "array";
}

bool IsDataRegion(const Body &goal) {
  return goal.kind == BodyKind::Scope && goal.directive &&
      goal.directive->id == llvm::omp::OMPD_target_data;
}

// A scope whose goal runs on a device: a target region's.
bool IsTargetRegion(const Body &goal) {
  if (goal.kind != BodyKind::Scope || !goal.directive) {
    return false;
  }
  llvm::ArrayRef<llvm::omp::Directive> leaves{
      llvm::omp::getLeafConstructsOrSelf(goal.directive->id)};
  return !leaves.empty() && leaves.front() == llvm::omp::OMPD_target;
}

// The array operations, builtins, that read only an array's header, which
// the host keeps.
bool ReadsOnlyHeader(const Symbol &symbol) {
  if (symbol.module != "array") {
    return false;
  }
  return llvm::is_contained(
      {"size", "bounds", "min", "max", "in_bounds", "is_empty"},
      symbol.name);
}

// Whether a state variable's version, STATE_VARIABLE_name_N, or the variable
// itself is named `name`, as code generation finds a map's variable
// (MLIRGenOpenMP.cpp, IsStateVariableVersion).
bool NamesMapped(llvm::StringRef text, llvm::StringRef name) {
  if (text == name) {
    return true;
  }
  unsigned version;
  return text.consume_front("STATE_VARIABLE_") && text.consume_front(name) &&
      text.consume_front("_") && !text.getAsInteger(10, version);
}

class HostAccessChecker {
public:
  HostAccessChecker(const parser::TokenSequence &tokens, ModeChecking &modes,
      const DeterminismChecking &determinism, bool mmcUniqueness,
      parser::Messages &messages)
      : tokens_{tokens}, modes_{modes}, determinism_{determinism},
        insts_{modes.insts(), modes.constructors()},
        mmcUniqueness_{mmcUniqueness}, messages_{messages} {}

  void Check();

private:
  parser::CharBlock Source(TokenRange range) const {
    return {tokens_.tokens[range.first].spelling.begin(),
        tokens_.tokens[range.last].spelling.end()};
  }
  // Walks a body: its summary when `report` is false, its data regions'
  // errors when it is true.
  void WalkBody(const ProcedureBody &body, bool report);
  void Walk(const Body &goal);
  void WalkCall(const Body &goal, const Procedure *callee,
      llvm::ArrayRef<BodyVar> arguments);
  void WalkDataRegion(const Body &goal);
  // A use by the goal itself.
  Use Here(std::string what, const Body &goal, bool writes) const {
    return {what, goal.tokens, what, body_, writes};
  }
  // A goal uses the elements of `var`, if it is a version of something.
  void Used(BodyVar var, const Body &goal, const Use &use);
  void AddVersion(BodyVar var, Origin origin);
  void CopyVersions(BodyVar from, BodyVar to);
  bool Mentions(const Body &goal, BodyVar var) const;
  // A procedure of the module by its name, another's qualified.
  std::string Name(const Symbol &symbol, bool own = false) const {
    return (own || symbol.module.empty()
            ? symbol.name.str()
            : (symbol.module + "." + symbol.name).str());
  }

  const parser::TokenSequence &tokens_;
  const ModeChecking &modes_;
  const DeterminismChecking &determinism_;
  InstOps insts_;
  bool mmcUniqueness_;
  parser::Messages &messages_;

  // By body, where it uses each argument's elements on the host, if it does.
  llvm::DenseMap<const ProcedureBody *, std::vector<std::optional<Use>>>
      summaries_;
  // By body, for each output argument, the input arguments it may be a
  // version of: the same array, returned through an `in` argument as well
  // as a clobbered one.
  llvm::DenseMap<const ProcedureBody *,
      std::vector<llvm::SmallVector<unsigned, 1>>>
      aliases_;
  bool changed_{false};

  // The walk of one body.
  const ProcedureBody *body_{nullptr};
  bool report_{false};
  llvm::DenseMap<BodyVar, llvm::SmallVector<Origin, 1>> versions_;
  std::vector<Mapped> mapped_;
  // The variables bound so far, so that a target region's outputs are known.
  llvm::DenseSet<BodyVar> bound_;
  // Where an error was reported, and of which array, so that a goal of two
  // modes' bodies is reported once.
  llvm::DenseSet<std::pair<const char *, unsigned>> reported_;
};

void HostAccessChecker::AddVersion(BodyVar var, Origin origin) {
  auto &origins{versions_[var]};
  if (!llvm::is_contained(origins, origin)) {
    origins.push_back(origin);
  }
}

void HostAccessChecker::CopyVersions(BodyVar from, BodyVar to) {
  auto it{versions_.find(from)};
  if (it == versions_.end()) {
    return;
  }
  llvm::SmallVector<Origin, 1> origins{it->second};
  for (Origin origin : origins) {
    AddVersion(to, origin);
  }
}

bool HostAccessChecker::Mentions(const Body &goal, BodyVar var) const {
  if (goal.left == var || goal.var == var || goal.closure == var ||
      llvm::is_contained(goal.arguments, var) ||
      llvm::is_contained(goal.nonlocals, var)) {
    return true;
  }
  if (goal.lambda && Mentions(*goal.lambda, var)) {
    return true;
  }
  for (const SwitchCase &arm : goal.cases) {
    if (Mentions(*arm.goal, var)) {
      return true;
    }
  }
  return llvm::any_of(
      goal.goals, [&](const Body *inner) { return Mentions(*inner, var); });
}

void HostAccessChecker::Used(BodyVar var, const Body &goal, const Use &use) {
  auto it{versions_.find(var)};
  if (it == versions_.end()) {
    return;
  }
  for (Origin origin : it->second) {
    if (!origin.region) {
      auto summary{summaries_.find(body_)};
      if (summary != summaries_.end() &&
          origin.index < summary->second.size() &&
          !summary->second[origin.index]) {
        summary->second[origin.index] = use;
        changed_ = true;
      }
      continue;
    }
    if (!report_ ||
        !reported_.insert({Source(goal.tokens).begin(), origin.index})
             .second) {
      continue;
    }
    const Mapped &mapped{mapped_[origin.index]};
    const std::string &name{mapped.name};
    std::string verb{use.writes ? "writes" : "reads"};
    parser::Message &message{messages_.Say(Source(goal.tokens),
        "%s is mapped to the device by a target data region, but %s %s its elements on the host; use it in a target region, or end the data region before this goal"_err_en_US,
        name, use.what, verb)};
    message.Attach(Source(mapped.scope->tokens),
        "the target data region that maps %s is here"_because_en_US, name);
    if (use.in != body_ || use.where.first != goal.tokens.first) {
      message.Attach(Source(use.where), "%s %s them here"_because_en_US,
          use.root, verb);
    }
  }
}

void HostAccessChecker::WalkCall(const Body &goal, const Procedure *callee,
    llvm::ArrayRef<BodyVar> arguments) {
  // A foreign_proc of the module, which code generation uses instead of
  // any clauses: its C is not seen, so it uses the elements of the arrays
  // it is given, unless it promises not to.
  const parser::ForeignProcPragma *foreign{
      callee ? modes_.ForeignProcOf(*callee) : nullptr};
  bool promised{foreign &&
      llvm::is_contained(
          foreign->attributes, parser::ForeignProcAttribute::NoHostAccess)};
  const ProcedureBody *called{
      callee && !foreign ? determinism_.BodyOf(*callee) : nullptr};
  // The inputs that are versions of something, which the call's outputs
  // may be versions of in turn.
  llvm::SmallVector<BodyVar, 2> given;
  for (auto [i, var] : llvm::enumerate(arguments)) {
    const ArgMode *mode{callee && i < callee->modes.size() ? &callee->modes[i]
                                                           : nullptr};
    const Inst *initial{mode ? insts_.Plain(mode->initial) : nullptr};
    if (initial && insts_.IsFree(initial)) {
      continue; // an output
    }
    if (versions_.contains(var)) {
      given.push_back(var);
    }
    const Inst *final{mode ? insts_.Plain(mode->final) : nullptr};
    bool writes{final &&
        (final->uniqueness == Uniqueness::Clobbered ||
            final->uniqueness == Uniqueness::MostlyClobbered)};
    if (!callee) {
      Used(var, goal, Here("a call", goal, writes));
      continue;
    }
    if (called) {
      auto it{summaries_.find(called)};
      if (it != summaries_.end() && i < it->second.size() && it->second[i]) {
        const Use &inner{*it->second[i]};
        Used(var, goal,
            {Name(*callee->symbol, true), inner.where, inner.root, inner.in,
                inner.writes});
      }
      continue;
    }
    if (promised || ReadsOnlyHeader(*callee->symbol)) {
      continue;
    }
    Used(var, goal,
        Here(foreign ? "the foreign_proc of " + Name(*callee->symbol, true)
                     : Name(*callee->symbol),
            goal, writes));
  }
  // The outputs: versions of the inputs that a procedure of the module may
  // return, by its summary, and of every input that is a version for a
  // callee whose code is not seen, as a foreign_proc's.
  auto alias{called ? aliases_.find(called) : aliases_.end()};
  for (auto [i, var] : llvm::enumerate(arguments)) {
    const ArgMode *mode{callee && i < callee->modes.size() ? &callee->modes[i]
                                                           : nullptr};
    bool output{mode ? insts_.IsFree(insts_.Plain(mode->initial))
                     : !bound_.contains(var)};
    if (!output) {
      continue;
    }
    if (alias != aliases_.end()) {
      if (i < alias->second.size()) {
        for (unsigned input : alias->second[i]) {
          if (input < arguments.size()) {
            CopyVersions(arguments[input], var);
          }
        }
      }
    } else if (IsArray(body_->vars[var].type)) {
      for (BodyVar input : given) {
        CopyVersions(input, var);
      }
    }
    bound_.insert(var);
  }
}

void HostAccessChecker::WalkDataRegion(const Body &goal) {
  unsigned first{static_cast<unsigned>(mapped_.size())};
  for (const parser::OmpClause &clause : goal.directive->clauses) {
    const auto *map{std::get_if<const parser::OmpMapClause *>(&clause)};
    if (!map) {
      continue;
    }
    for (const parser::OmpMapObject *object : (*map)->objects) {
      llvm::StringRef name{object->variable->name};
      // Code generation reports a map it cannot find.
      auto index{static_cast<unsigned>(mapped_.size())};
      for (BodyVar var : goal.nonlocals) {
        // Code generation maps arrays only.
        if (bound_.contains(var) && IsArray(body_->vars[var].type) &&
            NamesMapped(body_->vars[var].name, name)) {
          AddVersion(var, {true, index});
        }
      }
      mapped_.push_back({&goal, name.str()});
    }
  }
  auto last{static_cast<unsigned>(mapped_.size())};
  if (report_ && mmcUniqueness_ && last > first &&
      reported_.insert({Source(goal.tokens).begin(), ~0u}).second) {
    messages_.Say(Source(goal.tokens),
        "with -fmmc-uniqueness an array may have aliases, which the check that the host does not use a mapped array does not follow"_warn_en_US);
  }
  for (const Body *inner : goal.goals) {
    Walk(*inner);
  }
  // After the region, its arrays are the host's again.
  for (auto &[var, origins] : versions_) {
    llvm::erase_if(origins, [&](const Origin &origin) {
      return origin.region && origin.index >= first && origin.index < last;
    });
  }
}

void HostAccessChecker::Walk(const Body &goal) {
  switch (goal.kind) {
  case BodyKind::Unify:
    switch (goal.unify) {
    case UnifyKind::Assign:
      CopyVersions(goal.left, goal.var);
      CopyVersions(goal.var, goal.left);
      bound_.insert(goal.left);
      bound_.insert(goal.var);
      break;
    case UnifyKind::Test:
    case UnifyKind::Unify:
      if (goal.isVar) {
        Used(goal.left, goal, Here("a unification", goal, false));
        Used(goal.var, goal, Here("a unification", goal, false));
      }
      break;
    case UnifyKind::Construct:
    case UnifyKind::GetStructure:
      for (BodyVar var : goal.arguments) {
        Used(var, goal,
            Here(goal.lambda ? "a closure that captures it" : "a term made of it",
                goal, false));
      }
      if (goal.lambda) {
        for (auto &[var, origins] : versions_) {
          if (!origins.empty() && Mentions(*goal.lambda, var)) {
            Used(var, goal,
                Here("a closure that captures it", goal, false));
          }
        }
      }
      bound_.insert(goal.left);
      break;
    case UnifyKind::Deconstruct:
      for (BodyVar var : goal.arguments) {
        bound_.insert(var);
      }
      break;
    case UnifyKind::Call: {
      llvm::SmallVector<BodyVar> arguments(
          goal.arguments.begin(), goal.arguments.end());
      arguments.push_back(goal.left);
      WalkCall(goal, goal.modes ? goal.modes->callee : nullptr, arguments);
      break;
    }
    }
    break;
  case BodyKind::Call:
    WalkCall(goal, goal.modes ? goal.modes->callee : nullptr, goal.arguments);
    break;
  case BodyKind::HOCall: {
    // The callee is not known: its array outputs may be versions of any
    // input that is one.
    llvm::SmallVector<BodyVar, 2> given;
    for (BodyVar var : goal.arguments) {
      if (bound_.contains(var)) {
        Used(var, goal, Here("a closure call", goal, false));
        if (versions_.contains(var)) {
          given.push_back(var);
        }
      }
    }
    for (BodyVar var : goal.arguments) {
      if (!bound_.contains(var) && IsArray(body_->vars[var].type)) {
        for (BodyVar input : given) {
          CopyVersions(input, var);
        }
      }
    }
    for (BodyVar var : goal.arguments) {
      bound_.insert(var);
    }
    break;
  }
  case BodyKind::Switch:
    for (const SwitchCase &arm : goal.cases) {
      Walk(*arm.goal);
    }
    break;
  case BodyKind::Scope:
    if (IsTargetRegion(goal)) {
      // On the device: its outputs are versions of what it was given.
      llvm::SmallVector<BodyVar> inputs, outputs;
      for (BodyVar var : goal.nonlocals) {
        (bound_.contains(var) ? inputs : outputs).push_back(var);
      }
      for (BodyVar output : outputs) {
        for (BodyVar input : inputs) {
          if (IsArray(body_->vars[output].type) &&
              body_->vars[input].type == body_->vars[output].type) {
            CopyVersions(input, output);
          }
        }
        bound_.insert(output);
      }
      break;
    }
    if (IsDataRegion(goal)) {
      WalkDataRegion(goal);
      break;
    }
    [[fallthrough]];
  default:
    for (const Body *inner : goal.goals) {
      Walk(*inner);
    }
    break;
  }
}

void HostAccessChecker::WalkBody(const ProcedureBody &body, bool report) {
  body_ = &body;
  report_ = report;
  versions_.clear();
  mapped_.clear();
  bound_.clear();
  const Procedure *procedure{body.procedure};
  for (auto [i, var] : llvm::enumerate(body.head)) {
    if (procedure && i < procedure->modes.size() &&
        insts_.IsFree(insts_.Plain(procedure->modes[i].initial))) {
      continue;
    }
    AddVersion(var, {false, static_cast<unsigned>(i)});
    bound_.insert(var);
  }
  Walk(*body.body);
  if (report) {
    return;
  }
  // The inputs each output may be a version of.
  auto alias{aliases_.find(&body)};
  if (alias == aliases_.end()) {
    return;
  }
  for (auto [i, var] : llvm::enumerate(body.head)) {
    auto it{versions_.find(var)};
    if (i >= alias->second.size() || it == versions_.end()) {
      continue;
    }
    for (Origin origin : it->second) {
      if (!origin.region && origin.index != i &&
          !llvm::is_contained(alias->second[i], origin.index)) {
        alias->second[i].push_back(origin.index);
        changed_ = true;
      }
    }
  }
}

void HostAccessChecker::Check() {
  for (const ProcedureBody &body : determinism_.bodies()) {
    if (body.body && !body.method) {
      summaries_[&body].resize(body.head.size());
      aliases_[&body].resize(body.head.size());
    }
  }
  // The summaries and aliases only grow, from none, so this ends.
  do {
    changed_ = false;
    for (const ProcedureBody &body : determinism_.bodies()) {
      if (body.body && !body.method) {
        WalkBody(body, false);
      }
    }
  } while (changed_);
  for (const ProcedureBody &body : determinism_.bodies()) {
    if (body.body) {
      WalkBody(body, true);
    }
  }
}

} // namespace

void CheckHostAccess(const parser::TokenSequence &tokens, ModeChecking &modes,
    const DeterminismChecking &determinism, bool mmcUniqueness,
    parser::Messages &messages) {
  // A procedure whose clauses have errors may have no body, which would look
  // like a foreign_proc's.
  if (messages.AnyFatalError()) {
    return;
  }
  HostAccessChecker{tokens, modes, determinism, mmcUniqueness, messages}
      .Check();
}

} // namespace merkurius::semantics
