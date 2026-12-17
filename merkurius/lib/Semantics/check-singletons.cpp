//===-- lib/Semantics/check-singletons.cpp --------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Singleton variables (design document, "Singleton variables"). mmc warns,
// unless --no-warn-singleton-variables:
//   "warning: variable `X' occurs only once in this scope."
//   "warning: variable `_X' occurs more than once in this scope."
// once for each such variable, at its occurrence, or its first.
//
// A scope is a variable as implicit quantification makes it (reference
// manual, "Implicit quantification"), counted in the source:
// - occurrences of one name in two goals parallel to each other, the
//   disjuncts of a disjunction, an if-then-else's condition and then part
//   and its else part, the parts of a try goal or an atomic goal, and the
//   arms of a receive goal, are two variables if the name occurs nowhere
//   else;
// - so are those in two lambda expressions or loops, whose bodies are
//   quantified as lambda expressions' are, if the name occurs outside
//   neither;
// - some or all Vars, and a lambda expression's arguments, make new variables
//   of their names within their scope; some at the top of a condition
//   reaches the then part too (manual, "Goals"). The quantifier's list is
//   not an occurrence; the other lists of variables, such as
//   promise_equivalent_solutions', are, as in mmc. Nor are the variables
//   that an OpenMP directive's clauses name.
// _ is a variable of its own each time, and state variables have warnings
// of their own. disable_warnings [singleton_vars] G leaves out the
// variables that occur in G.

#include "merkurius/Semantics/check-singletons.h"
#include "merkurius/Common/idioms.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include <optional>
#include <utility>
#include <vector>

namespace merkurius::semantics {
namespace {

using namespace parser::literals;

// A step down into a goal that may be parallel to others: the group of
// goals, numbered within the clause, and which of them.
struct Step {
  unsigned group;
  unsigned branch;
};

struct Occurrence {
  llvm::StringRef name;
  unsigned binder; // 0 for the clause, else the some or lambda making it
  parser::TokenRange tokens;
  llvm::SmallVector<Step, 4> path;
  bool suppressed;
};

// The names of the variables in a lambda expression's arguments, which are
// its own; a function's result is not (mmc).
struct HeadNames {
  llvm::SmallVector<llvm::StringRef, 4> names;
  bool Pre(const parser::Variable &variable) {
    if (variable.name != "_") {
      names.push_back(variable.name);
    }
    return false;
  }
  bool Pre(const parser::Lambda &) { return false; }
};

class SingletonChecker {
public:
  SingletonChecker(const parser::TokenSequence &tokens,
      parser::Messages &messages)
      : tokens_{tokens}, messages_{messages} {}

  bool Pre(const parser::FactOrRule &clause) {
    Clause(clause);
    return false;
  }
  bool Pre(const parser::DcgRule &clause) {
    Clause(clause);
    return false;
  }
  // Its predicates' clauses are made by expansion.
  bool Pre(const parser::ProcessDecl &) { return false; }
  // A directive's clauses name variables of the goal, as a quantifier's
  // list does; its tokens are the directive's own, not the file's.
  bool Pre(const parser::OmpDirective &) { return false; }

  bool Pre(const parser::Variable &variable) {
    if (inClause_ && variable.name != "_") {
      auto found{binders_.find(variable.name)};
      Occurrence occurrence{variable.name,
          found == binders_.end() ? 0 : found->second, variable.tokens,
          {path_.begin(), path_.end()}, suppressed_ > 0};
      occurrences_.push_back(std::move(occurrence));
    }
    return false;
  }

  bool Pre(const parser::Disjunction &x) {
    unsigned group{Group(false)};
    for (unsigned i{0}; i < x.goals.size(); ++i) {
      Branch(group, i, x.goals[i]);
    }
    return false;
  }
  bool Pre(const parser::DcgDisjunction &x) {
    unsigned group{Group(false)};
    for (unsigned i{0}; i < x.goals.size(); ++i) {
      Branch(group, i, x.goals[i]);
    }
    return false;
  }
  bool Pre(const parser::IfThenElse &x) {
    unsigned group{Group(false)};
    path_.push_back({group, 0});
    ConditionAndThen(x.condition, x.then);
    path_.pop_back();
    Branch(group, 1, x.otherwise);
    return false;
  }
  bool Pre(const parser::DcgIfThenElse &x) {
    unsigned group{Group(false)};
    path_.push_back({group, 0});
    ConditionAndThen(x.condition, x.then);
    path_.pop_back();
    if (x.otherwise) {
      Branch(group, 1, *x.otherwise);
    }
    return false;
  }
  bool Pre(const parser::TryGoal &x) {
    parser::Walk(x.io, *this);
    unsigned group{Group(false)};
    path_.push_back({group, 0});
    parser::Walk(x.goal, *this);
    parser::Walk(x.then, *this);
    path_.pop_back();
    unsigned branch{1};
    if (x.otherwise) {
      Branch(group, branch++, *x.otherwise);
    }
    for (const parser::CatchClause *clause : x.catches) {
      Branch(group, branch++, *clause);
    }
    if (x.catchAny) {
      Branch(group, branch++, *x.catchAny);
    }
    return false;
  }
  bool Pre(const parser::AtomicGoal &x) {
    parser::Walk(x.params, *this);
    unsigned group{Group(false)};
    for (unsigned i{0}; i < x.goals.size(); ++i) {
      Branch(group, i, x.goals[i]);
    }
    return false;
  }
  bool Pre(const parser::ReceiveGoal &x) {
    parser::Walk(x.params, *this);
    unsigned group{Group(false)};
    for (unsigned i{0}; i < x.arms.size(); ++i) {
      Branch(group, i, *x.arms[i]);
    }
    return false;
  }
  bool Pre(const parser::QuantifiedGoal &x) {
    auto saved{Bind(Names(x.vars))};
    parser::Walk(x.goal, *this);
    Unbind(saved);
    return false;
  }
  bool Pre(const parser::DcgQuantified &x) {
    auto saved{Bind(Names(x.vars))};
    parser::Walk(x.goal, *this);
    Unbind(saved);
    return false;
  }
  bool Pre(const parser::Lambda &x) {
    HeadNames head;
    parser::Walk(x.arguments, head);
    path_.push_back({Group(true), 0});
    auto saved{Bind(head.names)};
    x.ForEachField(
        [&](llvm::StringRef, const auto &field) { parser::Walk(field, *this); });
    Unbind(saved);
    path_.pop_back();
    return false;
  }
  bool Pre(const parser::LoopGoal &x) {
    path_.push_back({Group(true), 0});
    x.ForEachField(
        [&](llvm::StringRef, const auto &field) { parser::Walk(field, *this); });
    path_.pop_back();
    return false;
  }
  bool Pre(const parser::DisableWarnings &x) {
    bool off{llvm::is_contained(x.warnings, "singleton_vars")};
    suppressed_ += off;
    parser::Walk(x.goal, *this);
    suppressed_ -= off;
    return false;
  }

private:
  using Saved = llvm::SmallVector<std::pair<llvm::StringRef,
      std::optional<unsigned>>, 4>;

  template <typename T> void Clause(const T &clause) {
    inClause_ = true;
    clause.ForEachField(
        [&](llvm::StringRef, const auto &field) { parser::Walk(field, *this); });
    inClause_ = false;
    Report();
    occurrences_.clear();
    lambdas_.clear();
    binders_.clear();
    nextBinder_ = 1;
  }

  unsigned Group(bool lambda) {
    lambdas_.push_back(lambda);
    return lambdas_.size() - 1;
  }
  template <typename T>
  void Branch(unsigned group, unsigned branch, const T &goal) {
    path_.push_back({group, branch});
    parser::Walk(goal, *this);
    path_.pop_back();
  }
  // some at the top of a condition quantifies over the then part too.
  template <typename G, typename Q>
  void ConditionAndThenWith(const Q *quantified, const G &then) {
    auto saved{Bind(Names(quantified->vars))};
    parser::Walk(quantified->goal, *this);
    parser::Walk(then, *this);
    Unbind(saved);
  }
  void ConditionAndThen(const parser::Goal &condition,
      const parser::Goal &then) {
    const auto *quantified{
        std::get_if<const parser::QuantifiedGoal *>(&condition)};
    if (quantified && (*quantified)->quantifier == parser::Quantifier::Some) {
      ConditionAndThenWith(*quantified, then);
    } else {
      parser::Walk(condition, *this);
      parser::Walk(then, *this);
    }
  }
  void ConditionAndThen(const parser::DcgGoal &condition,
      const parser::DcgGoal &then) {
    const auto *quantified{
        std::get_if<const parser::DcgQuantified *>(&condition)};
    if (quantified && (*quantified)->quantifier == parser::Quantifier::Some) {
      ConditionAndThenWith(*quantified, then);
    } else {
      parser::Walk(condition, *this);
      parser::Walk(then, *this);
    }
  }

  static llvm::SmallVector<llvm::StringRef, 4> Names(
      llvm::ArrayRef<parser::DataTerm> vars) {
    llvm::SmallVector<llvm::StringRef, 4> names;
    for (const parser::DataTerm &term : vars) {
      if (const auto *variable{std::get_if<const parser::Variable *>(&term)};
          variable && (*variable)->name != "_") {
        names.push_back((*variable)->name);
      }
    }
    return names;
  }
  Saved Bind(llvm::ArrayRef<llvm::StringRef> names) {
    Saved saved;
    for (llvm::StringRef name : names) {
      auto found{binders_.find(name)};
      saved.push_back({name,
          found == binders_.end() ? std::nullopt
                                  : std::optional<unsigned>{found->second}});
      binders_[name] = nextBinder_++;
    }
    return saved;
  }
  void Unbind(const Saved &saved) {
    for (const auto &[name, old] : llvm::reverse(saved)) {
      if (old) {
        binders_[name] = *old;
      } else {
        binders_.erase(name);
      }
    }
  }

  void Report() {
    llvm::MapVector<std::pair<llvm::StringRef, unsigned>,
        llvm::SmallVector<const Occurrence *, 4>>
        vars;
    for (const Occurrence &occurrence : occurrences_) {
      vars[{occurrence.name, occurrence.binder}].push_back(&occurrence);
    }
    for (const auto &[key, occurrences] : vars) {
      Split(occurrences, 0);
    }
  }
  // The occurrences of one name, all below `depth` steps of their paths:
  // the variables they are, each reported.
  void Split(llvm::ArrayRef<const Occurrence *> occurrences, unsigned depth) {
    bool direct{llvm::any_of(occurrences,
        [&](const Occurrence *o) { return o->path.size() == depth; })};
    if (!direct) {
      unsigned group{occurrences.front()->path[depth].group};
      bool oneGroup{llvm::all_of(occurrences,
          [&](const Occurrence *o) { return o->path[depth].group == group; })};
      if (oneGroup && !lambdas_[group]) {
        SplitBy(occurrences, depth,
            [](const Step &step) { return step.branch; });
        return;
      }
      if (llvm::all_of(occurrences, [&](const Occurrence *o) {
            return lambdas_[o->path[depth].group];
          })) {
        SplitBy(occurrences, depth,
            [](const Step &step) { return step.group; });
        return;
      }
    }
    Warn(occurrences);
  }
  template <typename F>
  void SplitBy(llvm::ArrayRef<const Occurrence *> occurrences, unsigned depth,
      F key) {
    llvm::MapVector<unsigned, llvm::SmallVector<const Occurrence *, 4>> parts;
    for (const Occurrence *o : occurrences) {
      parts[key(o->path[depth])].push_back(o);
    }
    for (const auto &[part, members] : parts) {
      Split(members, depth + 1);
    }
  }
  void Warn(llvm::ArrayRef<const Occurrence *> occurrences) {
    if (llvm::any_of(
            occurrences, [](const Occurrence *o) { return o->suppressed; })) {
      return;
    }
    const Occurrence &first{*occurrences.front()};
    if (first.name.starts_with("_")) {
      if (occurrences.size() > 1) {
        messages_.Say(Source(first.tokens),
            "variable %s occurs more than once in this scope [-Wsingleton-variables]"_warn_en_US,
            first.name.str());
      }
    } else if (occurrences.size() == 1) {
      messages_.Say(Source(first.tokens),
          "variable %s occurs only once in this scope [-Wsingleton-variables]"_warn_en_US,
          first.name.str());
    }
  }

  parser::CharBlock Source(parser::TokenRange range) const {
    return {tokens_.tokens[range.first].spelling.begin(),
        tokens_.tokens[range.last].spelling.end()};
  }

  const parser::TokenSequence &tokens_;
  parser::Messages &messages_;
  bool inClause_{false};
  unsigned suppressed_{0};
  std::vector<Occurrence> occurrences_;
  llvm::SmallVector<Step, 8> path_;
  std::vector<bool> lambdas_; // by group: a lambda expression's or loop's
  llvm::StringMap<unsigned> binders_;
  unsigned nextBinder_{1};
};

} // namespace

void CheckSingletons(const parser::ParseTree &tree,
    const parser::TokenSequence &tokens, parser::Messages &messages) {
  SingletonChecker checker{tokens, messages};
  parser::Walk(tree, checker);
}

} // namespace merkurius::semantics
