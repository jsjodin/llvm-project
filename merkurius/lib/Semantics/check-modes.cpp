//===-- lib/Semantics/check-modes.cpp -------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "merkurius/Semantics/check-modes.h"
#include "merkurius/Common/idioms.h"
#include "merkurius/Semantics/translate-loops.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include <algorithm>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <string>

namespace merkurius::semantics {

using namespace parser::literals;

ModeChecking::ModeChecking() = default;
ModeChecking::~ModeChecking() = default;

llvm::ArrayRef<const Procedure *> ModeChecking::ProceduresOf(
    const Symbol &symbol) const {
  auto it{bySymbol_.find(&symbol)};
  return it == bySymbol_.end() ? llvm::ArrayRef<const Procedure *>{}
                               : llvm::ArrayRef<const Procedure *>{it->second};
}

namespace {

// Whether a goal is impure: it has an `impure' annotation in it, not inside
// a purity promise, a trace goal or a lambda, whose impurity does not leak
// (check-purity.cpp). Purity checking reports a missing annotation, so the
// annotations are the impure goals.
bool IsImpure(const Goal &goal) {
  return common::visit(
      common::visitors{
          [](const Conj *x) { return llvm::any_of(x->goals, IsImpure); },
          [](const Disj *x) { return llvm::any_of(x->goals, IsImpure); },
          [](const IfThenElse *x) {
            return IsImpure(x->condition) || IsImpure(x->then) ||
                IsImpure(x->otherwise);
          },
          [](const Not *x) { return IsImpure(x->goal); },
          [](const Scope *x) {
            const auto *origin{std::get_if<parser::Goal>(&x->origin)};
            switch (x->kind) {
            case ScopeKind::Purity:
              if (origin) {
                if (const auto *annotated{
                        std::get_if<const parser::PurityGoal *>(origin)}) {
                  return (*annotated)->purity == parser::Purity::Impure;
                }
              }
              return IsImpure(x->goal);
            case ScopeKind::PromisePurity:
              if (origin) {
                if (const auto *promise{
                        std::get_if<const parser::PromisePurity *>(origin)}) {
                  return (*promise)->purity == parser::Purity::Impure;
                }
              }
              return false;
            case ScopeKind::Trace:
              return false;
            default:
              return IsImpure(x->goal);
            }
          },
          [](const Atomic *x) {
            return llvm::any_of(x->alternatives,
                [](const AtomicAlternative &a) { return IsImpure(a.goal); });
          },
          [](const Loop *x) { return IsImpure(x->body); },
          [](const auto *) { return false; },
      },
      goal);
}

// The reserved inst and mode names (reference manual, "Insts, modes, and
// mode definitions").
bool ReservedInst(llvm::StringRef name) {
  return llvm::is_contained(
      {"=<", "any", "bound", "bound_unique", "clobbered", "clobbered_any",
          "free", "ground", "is", "mostly_clobbered", "mostly_unique",
          "mostly_unique_any", "not_reached", "unique", "unique_any"},
      name);
}

// Of the manual's reserved mode names, only >> and is, as in mmc, which
// accepts =, any_func, any_pred, func and pred as a mode's name (design
// document, "Where mmc and the manual disagree", "Reserved mode names").
bool ReservedMode(llvm::StringRef name) {
  return llvm::is_contained({">>", "is"}, name);
}

// Whether a symbol is a method of a type class, which its declaration
// owns.
static bool IsMethod(const Symbol &symbol) {
  return symbol.owner && symbol.owner->kind == SymbolKind::Typeclass;
}

std::string Text(const Symbol &symbol) {
  std::string text;
  llvm::raw_string_ostream os{text};
  os << symbol;
  return text;
}

// A procedure that is erroneous or failure never returns a solution, so
// nothing after a call of it is reached, as mode analysis knows (reference
// manual, "Replacing compile-time checking with run-time checking").
bool NoSolutions(parser::Determinism determinism) {
  return determinism == parser::Determinism::Erroneous ||
      determinism == parser::Determinism::Failure;
}

const char *Keyword(parser::PredOrFunc kind) {
  return kind == parser::PredOrFunc::Function ? "func" : "pred";
}

static ArgMode SubstituteInMode(InstContext &insts, const ArgMode &mode,
    llvm::function_ref<const Inst *(const Inst &)> replace) {
  return ArgMode{insts.Substitute(mode.initial, replace),
      insts.Substitute(mode.final, replace)};
}

// The constructors of a type, from its definition, for the inst
// operations.
class ConstructorTable : public InstTypes {
public:
  ConstructorTable(const NameResolution &resolution, TypeChecking &types)
      : resolution_{resolution}, types_{types} {}

  bool Constructors(
      const Type *type, std::vector<ConstructorTypes> &out) override {
    if (!type) {
      return false;
    }
    if (type->kind == TypeKind::Tuple) {
      out.push_back({{{}, "{}", static_cast<unsigned>(type->arguments.size()),
                         false},
          type->arguments});
      return true;
    }
    if (type->kind != TypeKind::Named ||
        !std::holds_alternative<const parser::DuTypeDefn *>(
            type->constructor->declaration)) {
      return false;
    }
    const Symbol &symbol{*type->constructor};
    const ModuleSymbols *symbols{symbol.module == resolution_.module().name()
            ? &resolution_.module()
            : resolution_.Module(symbol.module)};
    if (!symbols) {
      return false;
    }
    for (const Symbol *constructor : symbols->symbols()) {
      if (constructor->kind != SymbolKind::Constructor ||
          constructor->owner != &symbol) {
        continue;
      }
      const Signature *signature{types_.SignatureOf(*constructor)};
      if (!signature) {
        return false;
      }
      // An existentially quantified type variable stays one: a type has no
      // null parts.
      std::vector<const Type *> arguments;
      for (const Type *argument : signature->arguments.drop_back()) {
        arguments.push_back(types_.types().Substitute(
            argument, [&](unsigned var) -> const Type * {
              return var < type->arguments.size() ? type->arguments[var]
                                                  : types_.types().Variable(var);
            }));
      }
      out.push_back({{constructor->module, constructor->name,
                         constructor->arity, false},
          arena_.SaveArray(llvm::ArrayRef<const Type *>{arguments}),
          constructor});
    }
    return true;
  }

  bool MayHoldAny(const Type *type) override {
    llvm::DenseSet<const Type *> visiting;
    return MayHoldAny(type, visiting);
  }

private:
  // A type being looked at already, as a recursive type's argument is, is
  // taken to hold none: whether it does is decided by its other parts.
  bool MayHoldAny(const Type *type, llvm::DenseSet<const Type *> &visiting) {
    if (!type) {
      return true;
    }
    switch (type->kind) {
    case TypeKind::Named:
      break;
    case TypeKind::Tuple:
      return llvm::any_of(type->arguments,
          [&](const Type *argument) { return MayHoldAny(argument, visiting); });
    case TypeKind::HigherOrder:
      return false;
    default:
      return true; // a type variable
    }
    if (types_.types().IsOpenOrClosed(type) ||
        std::holds_alternative<const parser::SolverTypeDefn *>(
            type->constructor->declaration)) {
      return true;
    }
    if (!visiting.insert(type).second) {
      return false;
    }
    std::vector<ConstructorTypes> constructors;
    bool may{Constructors(type, constructors) &&
        llvm::any_of(constructors, [&](const ConstructorTypes &constructor) {
          return llvm::any_of(constructor.arguments, [&](const Type *argument) {
            return MayHoldAny(argument, visiting);
          });
        })};
    visiting.erase(type);
    return may;
  }

  const NameResolution &resolution_;
  TypeChecking &types_;
  common::Arena arena_;
};

} // namespace

class ModeChecker {
public:
  ModeChecker(ModeChecking &result, const NameResolution &resolution,
      TypeChecking &types, const parser::TokenSequence &tokens,
      parser::Messages &messages, const ModeCheckOptions &options)
      : result_{result}, insts_{result.insts_}, resolution_{resolution},
        types_{types}, tokens_{tokens}, messages_{messages}, options_{options},
        constructors_{resolution, types} {}

  void Run(const parser::ParseTree &);
  // A lambda expression's argument modes, a function's result last: an
  // argument without one is in, and a function's result out (reference
  // manual, "Creating higher-order terms"). None if they have inst
  // variables.
  std::optional<std::vector<ArgMode>> LambdaModes(const Lambda &);
  // The higher-order inst that the type of a constructor's argument
  // declares, as `job(pred(int::out, io::di, io::uo) is det)` does
  // (reference manual, "Combined higher-order types and insts"); null if
  // its type declares none.
  const Inst *DeclaredInst(const Symbol &constructor, std::size_t argument);
  // Whether a clause is one of a procedure's: it is if it is for every
  // mode, or for the procedure's; one whose modes are none of its
  // predicate's is reported, and is for every mode, as in mmc.
  bool ClauseOf(const ClauseForm &clause, const Procedure &procedure) const {
    if (!clause.modeSpecific()) {
      return true;
    }
    const Procedure *of{clauseProcedures_.lookup(&clause)};
    return !of || of == &procedure;
  }
  // Reports a loop, which mode analysis does not take yet, once.
  void LoopNotYet(const Loop &loop, parser::CharBlock at) {
    if (loops_.insert(&loop).second) {
      messages_.Say(at, "mode checking %s"_todo_en_US, "loops");
    }
  }

private:
  // The inst variables of a definition or a declaration as they are
  // converted. A definition's must be its parameters; a declaration's are
  // its inst parameters, numbered as they occur, each with one constraint,
  // ground if none is given (reference manual, "Constrained polymorphic
  // modes").
  struct InstScope {
    bool definition{false};
    llvm::ArrayRef<llvm::StringRef> parameters{};
    llvm::StringRef freeParameter{}; // the first that is not one
    std::vector<llvm::StringRef> names{};
    std::vector<const Inst *> constraints{}; // explicit ones, or null
    // Whether each variable's constraint is from the list after `<=`, and
    // the constraint its first occurrence has.
    std::vector<bool> listed{};
    std::vector<const Inst *> occurrence{};
    std::vector<const Inst *> made{};
    llvm::StringRef inconsistent{};
    unsigned id{0}; // a declaration's, numbered from 1
    bool wrongArity{false}; // a builtin inst with arguments it does not take
  };

  bool Own(const Symbol &symbol) const {
    return symbol.module == resolution_.module().name();
  }
  parser::CharBlock Source(parser::TokenRange range) const {
    return {tokensNow_->tokens[range.first].spelling.begin(),
        tokensNow_->tokens[range.last].spelling.end()};
  }
  parser::CharBlock Source(const parser::SymName &name) const {
    return Source(name.tokens);
  }

  const Inst *Convert(const parser::Inst &, InstScope &);
  ArgMode Convert(const parser::Mode &, InstScope &);
  void Collect(const parser::Inst &, InstScope &);
  void Collect(const parser::Mode &, InstScope &);
  const Inst *Parameter(llvm::StringRef name, InstScope &);
  const Symbol *Named(const parser::SymName &, SymbolKind, unsigned arity);
  void DefineInst(const Symbol &);
  std::optional<ArgMode> DefineMode(const Symbol &);
  void CheckInstCycles();

  struct Declared {
    std::vector<ArgMode> modes;
    std::optional<parser::Determinism> determinism;
    std::vector<const Inst *> parameters;
  };
  Declared ConvertDeclaration(llvm::ArrayRef<parser::Mode> arguments,
      std::optional<parser::Mode> result,
      std::optional<parser::Inst> withInst,
      std::optional<parser::Determinism>,
      llvm::ArrayRef<const parser::InstConstraint *> constraints,
      parser::CharBlock where);
  bool IsFunctionMode(const parser::ModeDecl &);
  const Symbol *ModeDeclTarget(const parser::ModeDecl &,
      const Symbol *typeclass, const ModuleSymbols &);
  std::vector<ArgMode> ErasedModes(llvm::ArrayRef<ArgMode>);
  // Adds a declared mode of a predicate or function, unless it has it already.
  void AddDeclared(const Symbol &, Declared, parser::CharBlock where,
      std::vector<Procedure> &procedures,
      std::vector<parser::CharBlock> &sources);
  void BuildProcedures(llvm::ArrayRef<parser::Item>, const ModuleSymbols &);
  void MatchForeignProcs(const parser::ParseTree &);
  void MatchPragmaProcs(const parser::ParseTree &);
  void MatchPragmaProc(const ModuleSymbols &, const parser::ProcSpec &,
      const parser::TokenSequence &);
  void MatchForeignExports(const parser::ParseTree &);
  void MatchClauses();
  void CheckHasClauses(const parser::ParseTree &);
  // What CheckInstForType keeps for one argument of a declaration.
  struct InstTypeWalk {
    const Symbol &symbol;
    unsigned argument; // from 1
    parser::CharBlock where;
    llvm::DenseSet<std::pair<const Inst *, const Type *>> seen{};
    // The named inst whose expansion is being walked, if any.
    const Symbol *expanding{nullptr};
  };
  // Whether a mismatch was found and reported, in the inst or within it.
  bool CheckInstForType(const Inst *, const Type *, InstTypeWalk &);
  void CheckForTypes(
      const Symbol &, llvm::ArrayRef<ArgMode>, parser::CharBlock where);

  ModeChecking &result_;
  InstContext &insts_;
  const NameResolution &resolution_;
  TypeChecking &types_;
  const parser::TokenSequence &tokens_;
  // Those of the items being read.
  const parser::TokenSequence *tokensNow_{&tokens_};
  parser::Messages &messages_;
  const ModeCheckOptions &options_;
  ConstructorTable constructors_;
  llvm::DenseSet<const Loop *> loops_; // reported as not checked yet
  // The procedure of each clause for one mode that has one.
  llvm::DenseMap<const ClauseForm *, const Procedure *> clauseProcedures_;
  // Whether the item converted is the module's own, whose errors are
  // reported.
  bool own_{true};

  enum class State { InProgress, Done };
  llvm::DenseMap<const Symbol *, State> instState_, modeState_;
  llvm::DenseMap<const Symbol *, ArgMode> modes_;
  // Definitions with an inst parameter that is not a parameter: mmc does
  // not define them.
  llvm::DenseSet<const Symbol *> bad_;
  // The type constructor an inst definition is for.
  llvm::DenseMap<const Symbol *, const Symbol *> forTypes_;
  // The mode definitions being expanded, outermost first.
  std::vector<const Symbol *> expanding_;
  llvm::DenseSet<const Symbol *> cyclic_;
  // The declarations' inst variable scopes so far.
  unsigned scopes_{0};
  // DeclaredInst's, by constructor and argument.
  llvm::DenseMap<std::pair<const Symbol *, std::size_t>, const Inst *>
      declaredInsts_;
};

//===----------------------------------------------------------------------===//
// Insts and modes
//===----------------------------------------------------------------------===//

const Symbol *ModeChecker::Named(
    const parser::SymName &name, SymbolKind kind, unsigned arity) {
  llvm::SmallVector<const Symbol *, 2> found;
  for (const Symbol *candidate : name.candidates) {
    if (candidate->kind == kind && candidate->arity == arity &&
        !llvm::is_contained(found, candidate)) {
      found.push_back(candidate);
    }
  }
  if (found.empty()) {
    return nullptr; // undefined, and reported
  }
  if (found.size() > 1 && own_) {
    // mmc: "ambiguity error: multiple possible matches for inst
    // `list_skel'/1".
    std::string list;
    llvm::interleave(
        found,
        [&](const Symbol *s) { list += s->module.str() + '.' + s->name.str(); },
        [&] { list += ", "; });
    messages_.Say(Source(name), "the %s name %s/%u is ambiguous: it may be %s"_err_en_US,
        kind == SymbolKind::Inst ? "inst" : "mode", name.name.str(), arity,
        list);
  }
  return found.front();
}

const Inst *ModeChecker::Parameter(llvm::StringRef name, InstScope &scope) {
  if (scope.definition) {
    const auto *it{llvm::find(scope.parameters, name)};
    if (it == scope.parameters.end()) {
      if (scope.freeParameter.empty()) {
        scope.freeParameter = name;
      }
      return insts_.Ground();
    }
    return insts_.Parameter(it - scope.parameters.begin(), name, nullptr);
  }
  auto it{llvm::find(scope.names, name)};
  std::size_t number{static_cast<std::size_t>(it - scope.names.begin())};
  if (it == scope.names.end()) {
    scope.names.push_back(name);
    scope.constraints.push_back(nullptr);
    scope.listed.push_back(false);
    scope.occurrence.push_back(nullptr);
  }
  // The variables collected before it may not be converted yet, as `A`
  // in `mode ok(in(A), out(I)) <= I =< ground`, whose constraints name
  // `I` first.
  while (number >= scope.made.size()) {
    std::size_t next{scope.made.size()};
    // Unconstrained means compatible with ground.
    const Inst *constraint{scope.constraints[next]};
    scope.made.push_back(insts_.Parameter(next, scope.names[next],
        constraint ? constraint : insts_.Ground(), scope.id));
  }
  return scope.made[number];
}

// The constraints a declaration gives its inst variables, before any is
// converted, so that each occurrence has its constraint.
void ModeChecker::Collect(const parser::Inst &inst, InstScope &scope) {
  common::visit(
      common::visitors{
          [&](const parser::InstVar *var) {
            auto it{llvm::find(scope.names, var->name)};
            std::size_t number{
                static_cast<std::size_t>(it - scope.names.begin())};
            if (it == scope.names.end()) {
              scope.names.push_back(var->name);
              scope.constraints.push_back(nullptr);
              scope.listed.push_back(false);
              scope.occurrence.push_back(nullptr);
            }
            const Inst *own{nullptr};
            if (var->constraint) {
              InstScope inner;
              own = Convert(*var->constraint, inner);
              if (!scope.constraints[number]) {
                scope.constraints[number] = own;
              } else if (scope.constraints[number] != own &&
                  scope.inconsistent.empty()) {
                scope.inconsistent = var->name;
              }
            }
            // Each occurrence of a declaration's inst variable has the same
            // constraint: its own, or the one after `<=`, or else ground,
            // as an unconstrained one is (reference manual, "Constrained
            // polymorphic modes"), so `in(I =< bound(yes)), out(I)` is
            // inconsistent, as in mmc.
            if (!scope.definition) {
              if (!own) {
                own = scope.listed[number] ? scope.constraints[number]
                                           : insts_.Ground();
              }
              if (!scope.occurrence[number]) {
                scope.occurrence[number] = own;
              } else if (scope.occurrence[number] != own &&
                  scope.inconsistent.empty()) {
                scope.inconsistent = var->name;
              }
            }
          },
          [&](const parser::BoundInst *bound) {
            for (const parser::BoundFunctor *functor : bound->functors) {
              for (const parser::Inst &argument : functor->arguments) {
                Collect(argument, scope);
              }
            }
          },
          [&](const parser::HigherOrderInst *higher) {
            for (const parser::Mode &mode : higher->arguments) {
              Collect(mode, scope);
            }
            if (higher->result) {
              Collect(*higher->result, scope);
            }
          },
          [&](const parser::NamedInst *named) {
            for (const parser::Inst &argument : named->arguments) {
              Collect(argument, scope);
            }
          },
          [](const parser::BuiltinInst *) {},
      },
      inst);
}

void ModeChecker::Collect(const parser::Mode &mode, InstScope &scope) {
  common::visit(
      common::visitors{
          [&](const parser::MappingMode *mapping) {
            Collect(mapping->initial, scope);
            Collect(mapping->final, scope);
          },
          [&](const parser::NamedMode *named) {
            for (const parser::Inst &argument : named->arguments) {
              Collect(argument, scope);
            }
          },
          [&](const parser::HigherOrderInst *higher) {
            Collect(parser::Inst{higher}, scope);
          },
      },
      mode);
}

const Inst *ModeChecker::Convert(const parser::Inst &inst, InstScope &scope) {
  return common::visit(
      common::visitors{
          [&](const parser::BuiltinInst *builtin) -> const Inst * {
            using K = parser::BuiltinInstKind;
            switch (builtin->kind) {
            case K::Free:
              return insts_.Free();
            case K::Ground:
              return insts_.Ground();
            case K::Unique:
              return insts_.Ground(Uniqueness::Unique);
            case K::MostlyUnique:
              return insts_.Ground(Uniqueness::MostlyUnique);
            case K::Clobbered:
              return insts_.Ground(Uniqueness::Clobbered);
            case K::MostlyClobbered:
              return insts_.Ground(Uniqueness::MostlyClobbered);
            case K::Any:
              return insts_.Any();
            case K::UniqueAny:
              return insts_.Any(Uniqueness::Unique);
            case K::MostlyUniqueAny:
              return insts_.Any(Uniqueness::MostlyUnique);
            case K::ClobberedAny:
              return insts_.Any(Uniqueness::Clobbered);
            case K::MostlyClobberedAny:
              return insts_.Any(Uniqueness::MostlyClobbered);
            case K::NotReached:
              return insts_.NotReached();
            }
            return insts_.Ground();
          },
          [&](const parser::InstVar *var) {
            return Parameter(var->name, scope);
          },
          [&](const parser::BoundInst *bound) {
            std::vector<BoundAlternative> alternatives;
            std::vector<std::vector<const Inst *>> arguments;
            for (const parser::BoundFunctor *functor : bound->functors) {
              arguments.emplace_back();
              for (const parser::Inst &argument : functor->arguments) {
                arguments.back().push_back(Convert(argument, scope));
              }
            }
            for (std::size_t i{0}; i < bound->functors.size(); ++i) {
              const parser::BoundFunctor &functor{*bound->functors[i]};
              InstFunctor f{common::visit(
                  common::visitors{
                      [&](const parser::SymName *name) {
                        return InstFunctor{
                            result_.arena_.Save(llvm::join(name->qualifiers, ".")),
                            name->name,
                            static_cast<unsigned>(functor.arguments.size()),
                            false};
                      },
                      [&](const parser::Literal *literal) {
                        return InstFunctor{{}, literal->text, 0, true};
                      },
                  },
                  functor.name)};
              alternatives.push_back({f, arguments[i]});
            }
            using U = parser::BoundUniqueness;
            return insts_.Bound(bound->uniqueness == U::Unique
                    ? Uniqueness::Unique
                    : bound->uniqueness == U::MostlyUnique
                    ? Uniqueness::MostlyUnique
                    : Uniqueness::Shared,
                alternatives);
          },
          [&](const parser::HigherOrderInst *higher) {
            std::vector<ArgMode> modes;
            for (const parser::Mode &mode : higher->arguments) {
              modes.push_back(Convert(mode, scope));
            }
            if (higher->result) {
              modes.push_back(Convert(*higher->result, scope));
            }
            return insts_.HigherOrder(
                higher->kind, higher->any, modes, higher->determinism);
          },
          [&](const parser::NamedInst *named) -> const Inst * {
            if (WrongBuiltinInstArity(*named->name, named->arguments.size())) {
              // Name resolution has reported it.
              scope.wrongArity = true;
              return insts_.Ground();
            }
            std::vector<const Inst *> arguments;
            for (const parser::Inst &argument : named->arguments) {
              arguments.push_back(Convert(argument, scope));
            }
            const Symbol *symbol{
                Named(*named->name, SymbolKind::Inst, arguments.size())};
            if (!symbol) {
              return insts_.Ground();
            }
            DefineInst(*symbol);
            if (bad_.count(symbol)) {
              if (own_) {
                messages_.Say(Source(*named->name),
                    "undefined inst %s/%u"_err_en_US, named->name->name.str(),
                    symbol->arity);
              }
              return insts_.Ground();
            }
            return insts_.Defined(*symbol, arguments);
          },
      },
      inst);
}

ArgMode ModeChecker::Convert(const parser::Mode &mode, InstScope &scope) {
  return common::visit(
      common::visitors{
          [&](const parser::MappingMode *mapping) {
            return ArgMode{Convert(mapping->initial, scope),
                Convert(mapping->final, scope)};
          },
          [&](const parser::NamedMode *named) {
            std::vector<const Inst *> arguments;
            for (const parser::Inst &argument : named->arguments) {
              arguments.push_back(Convert(argument, scope));
            }
            const Symbol *symbol{
                Named(*named->name, SymbolKind::Mode, arguments.size())};
            ArgMode error{insts_.Ground(), insts_.Ground()};
            if (!symbol) {
              return error;
            }
            std::optional<ArgMode> body{DefineMode(*symbol)};
            if (!body) {
              if (bad_.count(symbol) && own_) {
                messages_.Say(Source(*named->name),
                    "undefined mode %s/%u"_err_en_US, named->name->name.str(),
                    symbol->arity);
              }
              return error;
            }
            return SubstituteInMode(insts_, *body, [&](const Inst &parameter) {
              return parameter.number < arguments.size()
                  ? arguments[parameter.number]
                  : &parameter;
            });
          },
          [&](const parser::HigherOrderInst *higher) {
            // A higher-order inst used as a mode means in(Inst).
            const Inst *inst{Convert(parser::Inst{higher}, scope)};
            return ArgMode{inst, inst};
          },
      },
      mode);
}

std::optional<std::vector<ArgMode>> ModeChecker::LambdaModes(
    const Lambda &lambda) {
  InstScope scope;
  scope.id = ++scopes_;
  for (const std::optional<parser::Mode> &mode : lambda.modes) {
    if (mode) {
      Collect(*mode, scope);
    }
  }
  // Its inst variables are its own parameters, as a declaration's are.
  if (!scope.inconsistent.empty()) {
    return std::nullopt;
  }
  bool function{lambda.kind == parser::PredOrFunc::Function};
  std::vector<ArgMode> modes;
  for (std::size_t i{0}; i < lambda.arguments.size(); ++i) {
    if (i < lambda.modes.size() && lambda.modes[i]) {
      modes.push_back(Convert(*lambda.modes[i], scope));
    } else if (function && i + 1 == lambda.arguments.size()) {
      modes.push_back(ArgMode{insts_.Free(), insts_.Ground()});
    } else {
      modes.push_back(ArgMode{insts_.Ground(), insts_.Ground()});
    }
  }
  return modes;
}

const Inst *ModeChecker::DeclaredInst(
    const Symbol &constructor, std::size_t argument) {
  auto [it, inserted]{declaredInsts_.try_emplace({&constructor, argument})};
  if (!inserted) {
    return it->second;
  }
  const auto *declaration{
      std::get_if<const parser::Constructor *>(&constructor.declaration)};
  if (!declaration || argument >= (*declaration)->arguments.size()) {
    return nullptr;
  }
  const auto *higher{std::get_if<const parser::HigherOrderType *>(
      &(*declaration)->arguments[argument]->type)};
  if (!higher || !(*higher)->determinism) {
    return nullptr;
  }
  // Every argument has a mode where the type has a determinism; a
  // function's result too.
  std::vector<const parser::TypeAndMode *> parts{
      (*higher)->arguments.begin(), (*higher)->arguments.end()};
  if ((*higher)->result) {
    parts.push_back((*higher)->result);
  }
  InstScope scope;
  scope.id = ++scopes_;
  std::vector<ArgMode> modes;
  for (const parser::TypeAndMode *part : parts) {
    if (!part->mode) {
      return nullptr;
    }
    modes.push_back(Convert(*part->mode, scope));
  }
  const Inst *inst{insts_.HigherOrder(
      (*higher)->kind, false, modes, *(*higher)->determinism)};
  declaredInsts_[{&constructor, argument}] = inst;
  return inst;
}

void ModeChecker::DefineInst(const Symbol &symbol) {
  if (instState_.count(&symbol)) {
    return;
  }
  instState_[&symbol] = State::InProgress;
  const auto *defn{std::get_if<const parser::InstDefn *>(&symbol.declaration)};
  if (!defn) {
    instState_[&symbol] = State::Done;
    return;
  }
  bool saved{own_};
  own_ = Own(symbol);
  if ((*defn)->forType && !(*defn)->forType->name->candidates.empty()) {
    forTypes_[&symbol] = (*defn)->forType->name->candidates.front();
  }
  InstScope scope;
  scope.definition = true;
  scope.parameters = (*defn)->parameters;
  const Inst *body{Convert((*defn)->inst, scope)};
  if (!scope.freeParameter.empty()) {
    // mmc: "free inst parameter `J' on right hand side of inst
    // definition".
    if (own_) {
      messages_.Say(symbol.source,
          "inst parameter %s is not a parameter of the inst %s/%u"_err_en_US,
          scope.freeParameter.str(), symbol.name.str(), symbol.arity);
    }
    bad_.insert(&symbol);
  }
  if (scope.wrongArity) {
    // mmc then has the inst undefined.
    bad_.insert(&symbol);
  }
  insts_.SetBody(symbol, body);
  own_ = saved;
  instState_[&symbol] = State::Done;
}

std::optional<ArgMode> ModeChecker::DefineMode(const Symbol &symbol) {
  if (auto it{modeState_.find(&symbol)}; it != modeState_.end()) {
    if (it->second == State::Done) {
      auto found{modes_.find(&symbol)};
      return found == modes_.end() ? std::nullopt
                                   : std::optional<ArgMode>{found->second};
    }
    // It expands to itself: report it at the first of the cycle's
    // definitions, naming the next one.
    auto start{llvm::find(expanding_, &symbol)};
    std::vector<const Symbol *> cycle{start, expanding_.end()};
    if (llvm::none_of(cycle, [&](const Symbol *s) { return cyclic_.count(s); })) {
      cyclic_.insert(cycle.begin(), cycle.end());
      const Symbol &first{*cycle.front()};
      if (Own(first)) {
        // mmc: "mode name `m1'/0 expands to a mode containing itself
        // through `m2'/0".
        if (cycle.size() > 1) {
          messages_
              .Say(first.source,
                  "the mode %s/%u expands to a mode containing itself, through %s/%u"_err_en_US,
                  first.name.str(), first.arity, cycle[1]->name.str(),
                  cycle[1]->arity)
              .Attach(cycle[1]->source, "the definition of %s/%u is here"_because_en_US,
                  cycle[1]->name.str(), cycle[1]->arity);
        } else {
          messages_.Say(first.source,
              "the mode %s/%u expands to a mode containing itself"_err_en_US,
              first.name.str(), first.arity);
        }
      }
    }
    return std::nullopt;
  }
  const auto *defn{std::get_if<const parser::ModeDefn *>(&symbol.declaration)};
  if (!defn) {
    modeState_[&symbol] = State::Done;
    return std::nullopt;
  }
  modeState_[&symbol] = State::InProgress;
  expanding_.push_back(&symbol);
  bool saved{own_};
  own_ = Own(symbol);
  InstScope scope;
  scope.definition = true;
  scope.parameters = (*defn)->parameters;
  ArgMode body{Convert((*defn)->mode, scope)};
  if (!scope.freeParameter.empty()) {
    // mmc: "free inst parameter `I' on right hand side of mode
    // definition".
    if (own_) {
      messages_.Say(symbol.source,
          "inst parameter %s is not a parameter of the mode %s/%u"_err_en_US,
          scope.freeParameter.str(), symbol.name.str(), symbol.arity);
    }
    bad_.insert(&symbol);
  }
  if (scope.wrongArity) {
    bad_.insert(&symbol);
  }
  own_ = saved;
  expanding_.pop_back();
  modeState_[&symbol] = State::Done;
  if (bad_.count(&symbol) || cyclic_.count(&symbol)) {
    return std::nullopt;
  }
  modes_[&symbol] = body;
  return body;
}

// An inst definition that is a named inst, which is a named inst, and so
// on, back to itself, never reaches a body.
void ModeChecker::CheckInstCycles() {
  llvm::DenseSet<const Symbol *> reported;
  for (const Symbol *symbol : result_.instDefinitions_) {
    std::vector<const Symbol *> chain{symbol};
    const Inst *body{insts_.Body(*symbol)};
    bool cycle{false};
    while (body && body->kind == InstKind::Defined && body->symbol) {
      if (body->symbol == symbol) {
        cycle = true;
        break;
      }
      if (llvm::is_contained(chain, body->symbol)) {
        break; // a cycle that does not pass through this one
      }
      chain.push_back(body->symbol);
      DefineInst(*body->symbol);
      body = insts_.Body(*body->symbol);
    }
    if (!cycle ||
        llvm::any_of(chain, [&](const Symbol *s) { return reported.count(s); })) {
      continue;
    }
    reported.insert(chain.begin(), chain.end());
    // mmc: "inst name `a'/0 expands to an inst containing itself through
    // `b'/0".
    if (chain.size() > 1) {
      messages_
          .Say(symbol->source,
              "the inst %s/%u expands to an inst containing itself, through %s/%u"_err_en_US,
              symbol->name.str(), symbol->arity, chain[1]->name.str(),
              chain[1]->arity)
          .Attach(chain[1]->source, "the definition of %s/%u is here"_because_en_US,
              chain[1]->name.str(), chain[1]->arity);
    } else {
      messages_.Say(symbol->source,
          "the inst %s/%u expands to an inst containing itself"_err_en_US,
          symbol->name.str(), symbol->arity);
    }
  }
}

//===----------------------------------------------------------------------===//
// Procedures
//===----------------------------------------------------------------------===//

ModeChecker::Declared ModeChecker::ConvertDeclaration(
    llvm::ArrayRef<parser::Mode> arguments, std::optional<parser::Mode> result,
    std::optional<parser::Inst> withInst,
    std::optional<parser::Determinism> determinism,
    llvm::ArrayRef<const parser::InstConstraint *> constraints,
    parser::CharBlock where) {
  InstScope scope;
  scope.id = ++scopes_;
  for (const parser::InstConstraint *constraint : constraints) {
    InstScope inner;
    const Inst *inst{Convert(constraint->inst, inner)};
    // mmc keeps the first of a variable's constraints in the list, and
    // reports none that differ (see the design document's register).
    if (!llvm::is_contained(scope.names, constraint->var)) {
      scope.names.push_back(constraint->var);
      scope.constraints.push_back(inst);
      scope.listed.push_back(true);
      scope.occurrence.push_back(nullptr);
    }
  }
  for (const parser::Mode &mode : arguments) {
    Collect(mode, scope);
  }
  if (result) {
    Collect(*result, scope);
  }
  if (withInst) {
    Collect(*withInst, scope);
  }
  Declared declared;
  declared.determinism = determinism;
  for (const parser::Mode &mode : arguments) {
    declared.modes.push_back(Convert(mode, scope));
  }
  if (withInst) {
    // `with_inst` Inst adds the arguments of a higher-order inst
    // (reference manual, "Predicate and function mode declarations").
    const Inst *inst{Convert(*withInst, scope)};
    for (unsigned steps{0}; inst->kind == InstKind::Defined && steps < 100;
         ++steps) {
      inst = insts_.Expand(inst);
    }
    if (inst->kind == InstKind::HigherOrder) {
      declared.modes.insert(
          declared.modes.end(), inst->modes.begin(), inst->modes.end());
      if (!declared.determinism) {
        declared.determinism = inst->determinism;
      }
    }
  }
  if (result) {
    declared.modes.push_back(Convert(*result, scope));
  }
  declared.parameters = scope.made;
  if (!scope.inconsistent.empty()) {
    // mmc: "inconsistent constraints on inst variable I in predicate
    // declaration".
    messages_.Say(where,
        "the inst parameter %s has inconsistent constraints in this declaration"_err_en_US,
        scope.inconsistent.str());
  }
  return declared;
}

// Whether a mode declaration is a function's: it has a result, or its
// `with_inst` inst is a function's, which gives the result's mode, as in
// `:- mode f(in) `with_inst` foldl_func` (reference manual, "Predicate and
// function mode declarations").
bool ModeChecker::IsFunctionMode(const parser::ModeDecl &decl) {
  if (decl.result || !decl.withInst) {
    return decl.result.has_value();
  }
  InstScope scope;
  scope.id = ++scopes_;
  Collect(*decl.withInst, scope);
  const Inst *inst{Convert(*decl.withInst, scope)};
  for (unsigned steps{0}; inst->kind == InstKind::Defined && steps < 100;
       ++steps) {
    inst = insts_.Expand(inst);
  }
  return inst->kind == InstKind::HigherOrder &&
      inst->predOrFunc == parser::PredOrFunc::Function;
}

const Symbol *ModeChecker::ModeDeclTarget(const parser::ModeDecl &decl,
    const Symbol *typeclass, const ModuleSymbols &own) {
  bool function{IsFunctionMode(decl)};
  parser::PredOrFunc kind{function ? parser::PredOrFunc::Function
                                   : parser::PredOrFunc::Predicate};
  SymbolKind symbolKind{function ? SymbolKind::Function
                                 : SymbolKind::Predicate};
  unsigned arity{static_cast<unsigned>(decl.arguments.size())};
  std::string qualifier{llvm::join(decl.name->qualifiers, ".")};
  llvm::SmallVector<unsigned, 2> others;
  // A function of that arity, for a predicate mode, or the other way.
  bool otherKind{false};
  if (qualifier.empty() || qualifier == own.name()) {
    for (const Symbol *symbol : own.Lookup(decl.name->name)) {
      if (symbol->owner != typeclass) {
        continue;
      }
      if (symbol->kind == SymbolKind::Predicate ||
          symbol->kind == SymbolKind::Function) {
        otherKind |= symbol->kind != symbolKind && symbol->arity == arity;
      }
      if (symbol->kind != symbolKind) {
        continue;
      }
      // `with_inst` adds arguments the mode declaration does not list.
      if (symbol->arity == arity ||
          (decl.withInst && symbol->arity > arity)) {
        return symbol;
      }
      others.push_back(symbol->arity);
    }
  }
  // mmc: "`:- mode' declaration for predicate `q'/1 without corresponding
  // `:- pred' declaration. However, a predicate of that name does exist
  // with arity 1."
  std::string hint;
  if (!others.empty()) {
    hint = std::string{"; there is a "} + Keyword(kind) + " of that name with arity " +
        llvm::join(llvm::map_range(others,
                       [](unsigned a) { return std::to_string(a); }),
            " and ");
  }
  if (otherKind) {
    hint += function
        ? "; there is a pred of that name and arity, whose mode declaration has no result"
        : "; there is a func of that name and arity, whose mode declaration has a result, as in `:- mode f(in) = out'";
  }
  if (!own_) {
    return nullptr;
  }
  messages_.Say(Source(*decl.name),
      "mode declaration for %s %s/%u without a %s declaration%s"_err_en_US,
      Keyword(kind), decl.name->name.str(), arity, Keyword(kind), hint);
  return nullptr;
}

bool ModeChecker::CheckInstForType(
    const Inst *inst, const Type *type, InstTypeWalk &walk) {
  if (!type || type->kind != TypeKind::Named ||
      type->constructor->name == "<error>" ||
      !walk.seen.insert({inst, type}).second) {
    return false;
  }
  if (inst->kind == InstKind::Defined && inst->symbol) {
    const Symbol *forType{forTypes_.lookup(inst->symbol)};
    if (forType && forType != type->constructor) {
      // mmc: "the user defined inst `iy'/0 is declared to be
      // applicable only to values of type `list.list'/1, but here
      // it is applied to values of type `int'/0", after "in the
      // expansion of the user-defined inst `wrapped'/0" if within
      // one.
      std::string within;
      if (walk.expanding) {
        within = ", within the inst " + walk.expanding->module.str() + '.' +
            walk.expanding->name.str() + '/' +
            std::to_string(walk.expanding->arity) + ',';
      }
      messages_.Say(walk.where,
          "the inst %s.%s/%u is for values of type %s.%s/%u, but in argument %u of %s%s it is applied to values of type %s"_err_en_US,
          inst->symbol->module.str(), inst->symbol->name.str(),
          inst->symbol->arity, forType->module.str(), forType->name.str(),
          forType->arity, walk.argument, Text(walk.symbol), within,
          TypeToString(*type));
      return true;
    }
    const Symbol *saved{walk.expanding};
    if (!walk.expanding) {
      walk.expanding = inst->symbol;
    }
    bool found{CheckInstForType(insts_.Expand(inst), type, walk)};
    walk.expanding = saved;
    return found;
  }
  if (inst->kind != InstKind::Bound) {
    return false;
  }
  std::vector<ConstructorTypes> constructors;
  if (!constructors_.Constructors(type, constructors)) {
    return false;
  }
  for (const BoundAlternative &alternative : inst->functors) {
    for (const ConstructorTypes &constructor : constructors) {
      if (constructor.functor.name != alternative.functor.name ||
          constructor.functor.arity != alternative.functor.arity) {
        continue;
      }
      for (std::size_t j{0}; j < alternative.arguments.size(); ++j) {
        if (CheckInstForType(
                alternative.arguments[j], constructor.arguments[j], walk)) {
          return true;
        }
      }
    }
  }
  return false;
}

// An inst that is declared for one type constructor must be applied to
// values of that type (reference manual, "Insts, modes, and mode
// definitions"). mmc checks each argument's inst, and the insts within it
// as far as the argument's type gives their types, reporting the first
// mismatch of each argument.
void ModeChecker::CheckForTypes(const Symbol &symbol,
    llvm::ArrayRef<ArgMode> modes, parser::CharBlock where) {
  const Signature *signature{types_.SignatureOf(symbol)};
  if (!signature) {
    return;
  }
  llvm::ArrayRef<const Type *> arguments{signature->arguments};
  for (std::size_t i{0}; i < modes.size() && i < arguments.size(); ++i) {
    InstTypeWalk walk{symbol, static_cast<unsigned>(i + 1), where};
    for (const Inst *inst : {modes[i].initial, modes[i].final}) {
      if (CheckInstForType(inst, arguments[i], walk)) {
        break;
      }
    }
  }
}

void ModeChecker::Run(const parser::ParseTree &tree) {
  result_.constructors_ = std::make_unique<ConstructorTable>(resolution_, types_);
  result_.ops_ = std::make_unique<InstOps>(insts_, *result_.constructors_);
  result_.ops_->SetCopiesUnique(!options_.mmcUniqueness);
  const ModuleSymbols &own{resolution_.module()};
  for (const Symbol *symbol : own.symbols()) {
    if (symbol->kind == SymbolKind::Inst) {
      result_.instDefinitions_.push_back(symbol);
      if (ReservedInst(symbol->name)) {
        // As mmc reports it, without its name for the implementation.
        messages_.Say(symbol->source,
            "the inst name %s is reserved for the implementation"_err_en_US,
            symbol->name.str());
      }
      DefineInst(*symbol);
    } else if (symbol->kind == SymbolKind::Mode) {
      if (ReservedMode(symbol->name)) {
        messages_.Say(symbol->source,
            "the mode name %s is reserved for the implementation"_err_en_US,
            symbol->name.str());
      }
      DefineMode(*symbol);
    }
  }
  CheckInstCycles();

  // The procedures of the imported interfaces' predicates and functions,
  // for calls, and then the module's own.
  for (const ModuleInterface *interface : resolution_.interfaces()) {
    if (const ModuleSymbols *symbols{resolution_.Module(interface->name)}) {
      own_ = false;
      tokensNow_ = interface->tokens;
      BuildProcedures(interface->items, *symbols);
    }
  }
  own_ = true;
  tokensNow_ = &tokens_;
  BuildProcedures(tree.items, own);
  for (const Procedure &procedure : result_.procedures_) {
    result_.bySymbol_[procedure.symbol].push_back(&procedure);
  }
  MatchForeignProcs(tree);
  MatchPragmaProcs(tree);
  MatchForeignExports(tree);
  MatchClauses();
  CheckHasClauses(tree);
}

// Whether a declaration without modes has an argument written Type : Mode,
// which name resolution reported (IsColonForModes): the missing modes are
// that slip, not to report again.
static bool ColonForModes(const Symbol &symbol) {
  const auto *decl{std::get_if<const parser::PredDecl *>(&symbol.declaration)};
  if (!decl) {
    return false;
  }
  auto colon{[](const parser::TypeAndMode *argument) {
    const auto *named{
        argument ? std::get_if<const parser::NamedType *>(&argument->type)
                 : nullptr};
    return named && IsColonForModes(**named) &&
        (*named)->name->candidates.empty();
  }};
  return llvm::any_of((*decl)->arguments, colon) || colon((*decl)->result);
}

// A predicate or function of the module, not a method, needs clauses or a
// foreign_proc for C (mmc: "Error: no clauses for predicate `p'/1."). After
// an earlier error none is reported: a clause that did not desugar may have
// been for it, and the compilation fails anyway.
void ModeChecker::CheckHasClauses(const parser::ParseTree &tree) {
  if (options_.stubUnimplemented || messages_.AnyFatalError()) {
    return;
  }
  llvm::DenseSet<const Symbol *> defined;
  // A fact table's facts are in its file, which check-pragmas.cpp reports
  // as not yet implemented.
  for (const parser::Item &item : tree.items) {
    if (const auto *pragma{
            std::get_if<const parser::FactTablePragma *>(&item)}) {
      for (const Symbol *symbol :
          PragmaTargets(resolution_.module(), *(*pragma)->pred)) {
        defined.insert(symbol);
      }
    }
  }
  for (const ClauseTypes &clause : types_.clauses()) {
    if (!clause.method && clause.definition) {
      defined.insert(clause.definition);
    }
  }
  for (const Symbol *symbol : resolution_.module().symbols()) {
    if ((symbol->kind != SymbolKind::Predicate &&
            symbol->kind != SymbolKind::Function) ||
        symbol->owner || defined.contains(symbol)) {
      continue;
    }
    bool foreign{llvm::any_of(result_.bySymbol_.lookup(symbol),
        [&](const Procedure *procedure) {
          return result_.foreignProcs_.contains(procedure);
        })};
    if (!foreign) {
      messages_.Say(symbol->source, "%s has no clauses"_err_en_US,
          Text(*symbol));
    }
  }
}

// Each clause for one mode is of the procedure whose modes its head's
// arguments' are (reference manual, "Different clauses for different
// modes"), as a foreign_proc is.
void ModeChecker::MatchClauses() {
  for (const ClauseTypes &clause : types_.clauses()) {
    const ClauseForm &form{*clause.clause};
    // An instance's clause for one mode is reported by desugaring, and is
    // for every mode.
    if (!form.modeSpecific() || !clause.definition || clause.method) {
      continue;
    }
    llvm::SmallVector<parser::Mode> modes;
    for (const parser::Mode *mode : form.modes) {
      modes.push_back(*mode);
    }
    std::optional<parser::Mode> resultMode;
    if (form.kind == parser::PredOrFunc::Function) {
      resultMode = modes.pop_back_val();
    }
    Declared declared{ConvertDeclaration(modes, resultMode, std::nullopt,
        std::nullopt, {}, Source(form.tokens))};
    // As a duplicate declaration is.
    std::vector<ArgMode> erased{ErasedModes(declared.modes)};
    const Procedure *found{nullptr};
    for (const Procedure *procedure :
        result_.bySymbol_.lookup(clause.definition)) {
      if (ErasedModes(procedure->modes) == erased) {
        found = procedure;
      }
    }
    if (found) {
      clauseProcedures_[&form] = found;
    } else {
      // mmc: "mode annotation specifies undeclared mode `q(out, out)'."
      messages_.Say(Source(form.tokens),
          "this clause is for a mode %s does not have"_err_en_US,
          Text(*clause.definition));
    }
  }
}

// The procedures that obsolete_proc and type_spec pragmas name by their
// modes (reference manual, "Obsolescence", "Syntax and semantics of type
// specialization pragmas"): the module's own, and an imported module's
// obsolete ones, whose calls are warned of. Pragma checking reports a mode
// that names none.
void ModeChecker::MatchPragmaProcs(const parser::ParseTree &tree) {
  for (const parser::Item &item : tree.items) {
    const parser::PredSpec *spec{nullptr};
    if (const auto *pragma{
            std::get_if<const parser::ObsoletePragma *>(&item)}) {
      spec = &(*pragma)->pred;
    } else if (const auto *pragma{
                   std::get_if<const parser::TypeSpecPragma *>(&item)}) {
      spec = &(*pragma)->pred;
    } else if (const auto *pragma{
                   std::get_if<const parser::TablingPragma *>(&item)}) {
      spec = &(*pragma)->pred;
    }
    if (const auto *proc{
            spec ? std::get_if<const parser::ProcSpec *>(spec) : nullptr}) {
      MatchPragmaProc(resolution_.module(), **proc, tokens_);
    }
  }
  for (const ModuleInterface *module : resolution_.interfaces()) {
    const ModuleSymbols *symbols{resolution_.Module(module->name)};
    if (!symbols) {
      continue;
    }
    for (const parser::Item &item : module->items) {
      const auto *pragma{std::get_if<const parser::ObsoletePragma *>(&item)};
      if (const auto *proc{pragma
                  ? std::get_if<const parser::ProcSpec *>(&(*pragma)->pred)
                  : nullptr}) {
        MatchPragmaProc(*symbols, **proc, *module->tokens);
      }
    }
  }
}

void ModeChecker::MatchPragmaProc(const ModuleSymbols &symbols,
    const parser::ProcSpec &spec, const parser::TokenSequence &tokens) {
  SymbolKind kind{spec.kind == parser::PredOrFunc::Function
          ? SymbolKind::Function
          : SymbolKind::Predicate};
  const Symbol *symbol{nullptr};
  for (const Symbol *s : symbols.Lookup(spec.name->name)) {
    if (s->kind == kind && s->arity == spec.modes.size()) {
      symbol = s;
    }
  }
  if (!symbol) {
    return;
  }
  parser::CharBlock where{tokens.tokens[spec.tokens.first].spelling.begin(),
      tokens.tokens[spec.tokens.last].spelling.end()};
  Declared declared{ConvertDeclaration(
      spec.modes, spec.result, std::nullopt, std::nullopt, {}, where)};
  for (const Procedure *procedure : result_.bySymbol_.lookup(symbol)) {
    if (llvm::ArrayRef<ArgMode>{declared.modes} == procedure->modes) {
      result_.pragmaProcedures_[&spec] = procedure;
    }
  }
}

// Each foreign_proc for C is of the procedure whose modes its arguments'
// are (reference manual, "pragma foreign_proc"); C is the language merkc's
// foreign code is in.
void ModeChecker::MatchForeignProcs(const parser::ParseTree &tree) {
  const ModuleSymbols &own{resolution_.module()};
  for (const parser::Item &item : tree.items) {
    const auto *pragma{std::get_if<const parser::ForeignProcPragma *>(&item)};
    if (!pragma || (*pragma)->language != parser::ForeignLanguage::C) {
      continue;
    }
    const parser::ForeignProcPragma &proc{**pragma};
    SymbolKind kind{proc.kind == parser::PredOrFunc::Function
            ? SymbolKind::Function
            : SymbolKind::Predicate};
    const Symbol *symbol{nullptr};
    for (const Symbol *s : own.Lookup(proc.name->name)) {
      if (s->kind == kind && s->arity == proc.arguments.size()) {
        symbol = s;
      }
    }
    if (!symbol) {
      continue; // reported by purity checking
    }
    llvm::SmallVector<parser::Mode> modes;
    for (const parser::ForeignProcArg *argument : proc.arguments) {
      modes.push_back(argument->mode);
    }
    std::optional<parser::Mode> resultMode;
    if (proc.result) {
      resultMode = proc.result->mode;
    }
    Declared declared{ConvertDeclaration(modes, resultMode, std::nullopt,
        std::nullopt, {}, Source(proc.name->tokens))};
    const Procedure *found{nullptr};
    for (const Procedure *procedure : result_.bySymbol_.lookup(symbol)) {
      if (llvm::ArrayRef<ArgMode>{declared.modes} == procedure->modes) {
        found = procedure;
      }
    }
    if (!found) {
      // mmc: "`:- pragma foreign_proc' declaration for undeclared mode of
      // predicate `p'/2."
      messages_.Say(Source(proc.tokens),
          "this foreign_proc is for a mode %s does not have"_err_en_US,
          Text(*symbol));
      continue;
    }
    auto [it, inserted]{result_.foreignProcs_.try_emplace(found, &proc)};
    if (!inserted) {
      // mmc: "duplicate `:- pragma foreign_proc' declaration for this mode
      // of predicate `p'/2 in C."
      messages_.Say(Source(proc.tokens),
              "%s has two foreign_procs for C in this mode"_err_en_US,
              Text(*symbol))
          .Attach(Source(it->second->tokens),
              "the other foreign_proc is here"_because_en_US);
    }
  }
}

// Each foreign_export is of the procedure of the module's predicate or
// function whose modes it names (reference manual, "Calling Merkurius from
// foreign code"), whatever its language.
void ModeChecker::MatchForeignExports(const parser::ParseTree &tree) {
  const ModuleSymbols &own{resolution_.module()};
  for (const parser::Item &item : tree.items) {
    const auto *pragma{std::get_if<const parser::ForeignExportPragma *>(&item)};
    if (!pragma) {
      continue;
    }
    const parser::ProcSpec &spec{*(*pragma)->proc};
    SymbolKind kind{spec.kind == parser::PredOrFunc::Function
            ? SymbolKind::Function
            : SymbolKind::Predicate};
    const Symbol *symbol{nullptr};
    if (spec.name->qualifiers.empty() ||
        llvm::join(spec.name->qualifiers, ".") == own.name()) {
      for (const Symbol *s : own.Lookup(spec.name->name)) {
        if (s->kind == kind && s->arity == spec.modes.size()) {
          symbol = s;
        }
      }
    }
    std::string name;
    llvm::raw_string_ostream os{name};
    spec.name->PrintInline(os);
    if (!symbol) {
      // mmc: "`:- pragma foreign_export' declaration for undeclared
      // predicate `p'/1."
      messages_.Say(Source(spec.tokens),
          "`:- pragma foreign_export' names %s %s/%zu, which this module does not declare"_err_en_US,
          kind == SymbolKind::Function ? "function" : "predicate", name,
          spec.modes.size());
      continue;
    }
    llvm::SmallVector<parser::Mode> modes{spec.modes.begin(), spec.modes.end()};
    Declared declared{ConvertDeclaration(modes, spec.result, std::nullopt,
        std::nullopt, {}, Source(spec.tokens))};
    std::vector<ArgMode> erased{ErasedModes(declared.modes)};
    const Procedure *found{nullptr};
    for (const Procedure *procedure : result_.bySymbol_.lookup(symbol)) {
      if (ErasedModes(procedure->modes) == erased) {
        found = procedure;
      }
    }
    if (!found) {
      // mmc: "`:- pragma foreign_export' declaration for `p'/2 specifies
      // non-existent mode."
      messages_.Say(Source((*pragma)->tokens),
          "this foreign_export is for a mode %s does not have"_err_en_US,
          Text(*symbol));
      continue;
    }
    result_.foreignExports_[*pragma] = found;
  }
}

// As in mmc, modes are the same if they are with each inst variable replaced by
// its constraint, so in(I) is in.
std::vector<ArgMode> ModeChecker::ErasedModes(llvm::ArrayRef<ArgMode> modes) {
  std::vector<ArgMode> result;
  for (const ArgMode &mode : modes) {
    result.push_back(SubstituteInMode(insts_, mode, [](const Inst &parameter) {
      return parameter.constraint ? parameter.constraint : &parameter;
    }));
  }
  return result;
}

// Two modes may differ only in cc-ness, one multi and the other cc_multi,
// or one nondet and the other cc_nondet; determinism analysis picks one for
// each call by its context (reference manual, "Committed choice
// nondeterminism").
static bool CcTwins(std::optional<parser::Determinism> a,
    std::optional<parser::Determinism> b) {
  using D = parser::Determinism;
  if (!a || !b) {
    return false;
  }
  auto pair{[&](D x, D y) {
    return (*a == x && *b == y) || (*a == y && *b == x);
  }};
  return pair(D::Multi, D::CcMulti) || pair(D::Nondet, D::CcNondet);
}

void ModeChecker::AddDeclared(const Symbol &symbol, Declared declared,
    parser::CharBlock where, std::vector<Procedure> &procedures,
    std::vector<parser::CharBlock> &sources) {
  for (std::size_t i{0}; i < procedures.size(); ++i) {
    if (ErasedModes(procedures[i].modes) == ErasedModes(declared.modes) &&
        !CcTwins(procedures[i].determinism, declared.determinism)) {
      // mmc: "In mode declarations for predicate `p'/1: error:
      // duplicate mode declaration. Here is the conflicting mode
      // declaration."
      if (own_) {
        messages_
            .Say(sources[i], "%s has the same mode declared twice"_err_en_US,
                Text(symbol))
            .Attach(where,
                "the other declaration of the mode is here"_because_en_US);
      }
      return;
    }
  }
  if (own_) {
    CheckForTypes(symbol, declared.modes, where);
  }
  procedures.push_back(
      Procedure{&symbol, static_cast<unsigned>(procedures.size()),
          result_.arena_.SaveArray(llvm::ArrayRef<ArgMode>{declared.modes}),
          declared.determinism, where,
          result_.arena_.SaveArray(
              llvm::ArrayRef<const Inst *>{declared.parameters})});
  sources.push_back(where);
}

void ModeChecker::BuildProcedures(
    llvm::ArrayRef<parser::Item> items, const ModuleSymbols &symbols) {
  // The mode declarations of each predicate and function, with the
  // section each is in.
  struct ModeItem {
    const parser::ModeDecl *decl;
    bool interface;
  };
  llvm::DenseMap<const Symbol *, std::vector<ModeItem>> modeDecls;
  bool interface{true};
  for (const parser::Item &item : items) {
    if (const auto *section{std::get_if<const parser::SectionDecl *>(&item)}) {
      interface = (*section)->section == parser::Section::Interface;
    } else if (const auto *decl{std::get_if<const parser::ModeDecl *>(&item)}) {
      if (const Symbol * target{ModeDeclTarget(**decl, nullptr, symbols)}) {
        modeDecls[target].push_back({*decl, interface});
      }
    } else if (const auto *typeclass{
                   std::get_if<const parser::TypeclassDecl *>(&item)}) {
      const Symbol *symbol{nullptr};
      for (const Symbol *s : symbols.Lookup((*typeclass)->name->name)) {
        if (s->kind == SymbolKind::Typeclass &&
            s->arity == (*typeclass)->parameters.size()) {
          symbol = s;
        }
      }
      for (const parser::ClassMethod &method : (*typeclass)->methods) {
        if (const auto *decl{std::get_if<const parser::ModeDecl *>(&method)}) {
          if (const Symbol *
              target{
                  symbol ? ModeDeclTarget(**decl, symbol, symbols) : nullptr}) {
            modeDecls[target].push_back({*decl, interface});
          }
        }
      }
    }
  }

  for (const Symbol *symbol : symbols.symbols()) {
    if (symbol->kind != SymbolKind::Predicate &&
        symbol->kind != SymbolKind::Function) {
      continue;
    }
    const auto *decl{std::get_if<const parser::PredDecl *>(&symbol->declaration)};
    if (!decl) {
      if (!own_) {
      } else if (symbol->kind == SymbolKind::Function) {
        // A function without a declaration has the default mode, as in
        // mmc, where only a predicate's modes are inferred.
        std::vector<ArgMode> modes(symbol->arity,
            ArgMode{insts_.Ground(), insts_.Ground()});
        modes.push_back(ArgMode{insts_.Free(), insts_.Ground()});
        result_.procedures_.push_back(Procedure{symbol, 0,
            result_.arena_.SaveArray(llvm::ArrayRef<ArgMode>{modes}),
            parser::Determinism::Det, {}});
      } else {
        // Its modes are inferred from its calls (Overton, 3.4.2).
        result_.inferable_.insert(symbol);
      }
      continue;
    }
    std::vector<Procedure> procedures;
    std::vector<parser::CharBlock> sources;
    const parser::PredDecl &pred{**decl};
    bool combined{(pred.result ? pred.result->mode.has_value() : false) ||
        llvm::any_of(pred.arguments,
            [](const parser::TypeAndMode *a) { return a->mode.has_value(); }) ||
        pred.withInst ||
        (pred.arguments.empty() && !pred.result && pred.determinism)};
    if (combined) {
      std::vector<parser::Mode> arguments;
      for (const parser::TypeAndMode *argument : pred.arguments) {
        if (argument->mode) {
          arguments.push_back(*argument->mode);
        }
      }
      std::optional<parser::Mode> result;
      if (pred.result && pred.result->mode) {
        result = *pred.result->mode;
      }
      llvm::SmallVector<const parser::InstConstraint *, 2> constraints;
      for (const parser::Constraint &constraint : pred.universalConstraints) {
        if (const auto *inst{
                std::get_if<const parser::InstConstraint *>(&constraint)}) {
          constraints.push_back(*inst);
        }
      }
      Declared declared{ConvertDeclaration(arguments, result, pred.withInst,
          pred.determinism, constraints, symbol->source)};
      // A `with_inst` inst gives its determinism.
      if (own_ && (symbol->exported || IsMethod(*symbol)) &&
          !declared.determinism) {
        // mmc: "no determinism declaration for exported predicate `q'/1",
        // or "for type class method predicate `p'/2".
        messages_.Say(symbol->source,
            "the %s %s has no determinism declaration"_err_en_US,
            IsMethod(*symbol) ? "method" : "exported", Text(*symbol));
      }
      AddDeclared(
          *symbol, std::move(declared), symbol->source, procedures, sources);
    }
    for (const ModeItem &item : modeDecls.lookup(symbol)) {
      const parser::ModeDecl &mode{*item.decl};
      parser::CharBlock where{Source(*mode.name)};
      if (own_ && combined) {
        // mmc: "predicate `p'/1 has its predicate declaration combined
        // with a mode declaration, so it may not have a separate mode
        // declaration".
        messages_.Say(where,
            "%s has its modes in its %s declaration, so it may not have a separate mode declaration"_err_en_US,
            Text(*symbol), Keyword(pred.kind));
      }
      if (own_ && item.interface != symbol->exported) {
        // mmc: "mode declaration in the implementation section for
        // predicate `r'/1, whose predicate declaration is in the
        // interface".
        messages_.Say(where,
            "this mode declaration for %s is in the %s section, but its %s declaration is in the %s"_err_en_US,
            Text(*symbol),
            item.interface ? "interface" : "implementation", Keyword(pred.kind),
            symbol->exported ? "interface" : "implementation");
      }
      std::optional<parser::Mode> result;
      if (mode.result) {
        result = *mode.result;
      }
      Declared declared{ConvertDeclaration(mode.arguments, result,
          mode.withInst, mode.determinism, mode.constraints, where)};
      if (own_ && item.interface == symbol->exported &&
          (symbol->exported || IsMethod(*symbol)) && !declared.determinism) {
        // mmc: "no determinism declaration for exported predicate `p'/1",
        // or, for a method, "for type class method predicate `p'/2": each
        // mode of a method declares its determinism (reference manual,
        // "Typeclass declarations").
        messages_.Say(where,
            "the %s %s has no determinism declaration in this mode declaration"_err_en_US,
            IsMethod(*symbol) ? "method" : "exported", Text(*symbol));
      }
      AddDeclared(*symbol, std::move(declared), where, procedures, sources);
    }
    if (procedures.empty() && !combined && !modeDecls.count(symbol)) {
      if (symbol->kind == SymbolKind::Function) {
        // The default mode: every argument in, the result out, det unless
        // the declaration gives a determinism (reference manual,
        // "Determinism categories").
        std::vector<ArgMode> modes(symbol->arity,
            ArgMode{insts_.Ground(), insts_.Ground()});
        modes.push_back(ArgMode{insts_.Free(), insts_.Ground()});
        parser::Determinism determinism{
            pred.determinism.value_or(parser::Determinism::Det)};
        procedures.push_back(Procedure{symbol, 0,
            result_.arena_.SaveArray(llvm::ArrayRef<ArgMode>{modes}),
            determinism, {}});
      } else if (!own_ || ColonForModes(*symbol)) {
      } else if (symbol->exported) {
        // mmc: "no mode declaration for exported predicate `m.p'/1", even
        // with --infer-modes.
        messages_.Say(symbol->source,
            "the exported %s has no mode declaration"_err_en_US, Text(*symbol));
      } else if (!options_.inferModes) {
        // mmc: "no mode declaration for predicate `p'/1".
        messages_.Say(symbol->source, "%s has no mode declaration"_err_en_US,
            Text(*symbol));
      } else {
        // With -finfer-modes, as mmc's --infer-modes, its modes are
        // inferred from its calls, as an undeclared predicate's are.
        result_.inferable_.insert(symbol);
      }
    }
    if (own_) {
      result_.procedures_.insert(
          result_.procedures_.end(), procedures.begin(), procedures.end());
    } else {
      std::vector<const Procedure *> &list{result_.bySymbol_[symbol]};
      for (const Procedure &procedure : procedures) {
        list.push_back(&result_.imported_.emplace_back(procedure));
      }
    }
  }
}

//===----------------------------------------------------------------------===//
// Procedures' clauses
//===----------------------------------------------------------------------===//

std::string ProcedureToString(const Procedure &procedure) {
  std::string text{procedure.symbol->name.str()};
  bool function{procedure.symbol->kind == SymbolKind::Function};
  llvm::ArrayRef<ArgMode> arguments{procedure.modes};
  if (function && !arguments.empty()) {
    arguments = arguments.drop_back();
  }
  if (!arguments.empty()) {
    text += '(';
    llvm::interleave(
        arguments, [&](const ArgMode &mode) { text += ArgModeToString(mode); },
        [&] { text += ", "; });
    text += ')';
  }
  if (function && !procedure.modes.empty()) {
    text += " = " + ArgModeToString(procedure.modes.back());
  }
  return text;
}

namespace {

// A variable's name in messages: a program variable's own, a head
// variable's HeadVar__N, as in mmc, and the others' V_N.
std::string VarName(const ClauseForm &clause, VarId var) {
  const VarInfo &info{clause.vars[var]};
  if (info.kind == VarKind::Program) {
    return info.name.str();
  }
  if (info.kind == VarKind::State) {
    return info.name.str() + '!' + std::to_string(info.version);
  }
  if (const auto *it{llvm::find(clause.head, var)}; it != clause.head.end()) {
    return "HeadVar__" + std::to_string(it - clause.head.begin() + 1);
  }
  return "V_" + std::to_string(var);
}

std::string FunctorText(const Functor &functor) {
  switch (functor.kind) {
  case FunctorKind::Name:
    return functor.name->name.str();
  case FunctorKind::Cons:
    return "'[|]'";
  case FunctorKind::Nil:
    return "[]";
  case FunctorKind::Tuple:
    return "{}";
  case FunctorKind::Literal:
    return functor.literal->text.str();
  case FunctorKind::ImplementationLiteral:
    return "$" + functor.implementation->name.str();
  case FunctorKind::Coerce:
    return "coerce";
  case FunctorKind::Lambda:
    return "lambda expression";
  }
  return "";
}

std::string TermText(const ClauseForm &clause, const Unify &unify) {
  if (unify.isVar) {
    return VarName(clause, unify.var);
  }
  std::string text{FunctorText(unify.functor)};
  if (!unify.arguments.empty()) {
    text += '(';
    llvm::interleave(
        unify.arguments, [&](VarId var) { text += VarName(clause, var); },
        [&] { text += ", "; });
    text += ')';
  }
  return text;
}

parser::TokenRange TokensOf(const Goal &goal) {
  return std::visit([](const auto *g) { return g->tokens; }, goal);
}

unsigned NumberOf(const Goal &goal) {
  return std::visit([](const auto *g) { return g->number; }, goal);
}

} // namespace

class ProcedureChecker {
public:
  ProcedureChecker(ModeChecking &result, ModeChecker &declarations,
      const NameResolution &resolution, TypeChecking &types, InstOps &ops,
      const parser::TokenSequence &tokens, parser::Messages &messages,
      const ModeCheckOptions &options)
      : result_{result}, declarations_{declarations}, insts_{result.insts_},
        resolution_{resolution}, types_{types}, ops_{ops}, tokens_{tokens},
        out_{messages}, options_{options} {}

  void Run();

private:
  using InstMap = std::vector<const Inst *>;
  // The variables used after a goal: those of the goals still to be run in
  // the conjunctions around it, and the head's.
  using Live = std::vector<bool>;
  enum class Outcome { Ok, Error, Unsupported };
  struct Result {
    Outcome outcome{Outcome::Ok};
    parser::CharBlock where{};
    std::string text{};
    Unchecked why{Unchecked::None};
    // For an error, the variables whose insts would have to change for the
    // goal to run; all of the goal's if none.
    std::vector<VarId> waits{};
    std::vector<std::pair<parser::CharBlock, std::string>> notes{};
    // For an error, that no variable can make the goal run, as for a
    // lambda expression with a mode error in it; then `waits` is empty.
    bool never{false};
    // Whether the error is in a lambda expression.
    bool lambda{false};
    // Whether the goal would clobber a variable used after it, so that it
    // waits for the variable to be used no more.
    bool clobbers{false};
  };
  static Result Ok() { return {}; }
  static Result Unsupported(Unchecked why) {
    return {Outcome::Unsupported, {}, {}, why};
  }
  Result Error(
      const Goal &goal, std::string text, std::vector<VarId> waits = {}) {
    return {Outcome::Error, Source(TokensOf(goal)),
        InClause() + ": " + text,
        Unchecked::None, std::move(waits)};
  }

  parser::CharBlock Source(parser::TokenRange range) const {
    return {tokens_.tokens[range.first].spelling.begin(),
        tokens_.tokens[range.last].spelling.end()};
  }
  // The position of a goal: its first token.
  parser::CharBlock Start(parser::TokenRange range) const {
    return tokens_.tokens[range.first].spelling;
  }
  const Type *TypeOf(VarId var) const { return clause_->vars[var]; }
  std::string Name(VarId var) const { return VarName(*form_, var); }
  std::string InstText(const Inst *inst) const { return InstToString(*inst); }

  Result CheckClause(const ClauseTypes &, const Procedure &, ClauseModes &);
  void RunPass();
  std::vector<ArgMode> InferredModes(const Symbol &callee,
      llvm::ArrayRef<VarId> arguments, const InstMap &, const Live &);
  const Procedure *Infer(const Symbol &, llvm::ArrayRef<ArgMode>);
  std::string RejectedText(const Procedure &);
  std::optional<std::string> LocalError(
      const TranslatedLoop &, llvm::ArrayRef<VarId> waits);
  Result RejectedCall(const Goal &, const Symbol &callee,
      const Procedure &rejected, llvm::ArrayRef<VarId> arguments,
      const InstMap &);
  std::pair<Result, std::vector<ClauseModes>> CheckOwn(const Procedure &);
  void Record(const Procedure &, std::pair<Result, std::vector<ClauseModes>>);
  Result CheckProcedure(const Procedure &,
      llvm::ArrayRef<const ClauseTypes *>, std::vector<ClauseModes> &checked);
  std::string InClause() const;
  Result CheckClauses(llvm::ArrayRef<ClauseModes>);
  const ClauseTypes &WithHeadUnifications(const ClauseTypes &);
  const ClauseTypes &Failing(const ClauseTypes &);
  Result Check(const Goal &, InstMap &, const Live &);
  Result CheckLocked(const Goal &, InstMap &, const Live &);
  Result CheckGoal(const Goal &, InstMap &, const Live &);
  Result Disjunction(const Goal &, const Disj &, InstMap &, const Live &);
  Result IfThenElseGoal(
      const Goal &, const IfThenElse &, InstMap &, const Live &);
  Result Negation(const Goal &, const Not &, InstMap &, const Live &);
  Result Trace(const Goal &, const Scope &, InstMap &, const Live &);
  // A try goal's goal (desugar.cpp, DesugarTry), whose scope's variables
  // are the io(!S) states it may use; other io states are shared in it, so
  // that it cannot do I/O ("If no io parameter exists, GOAL may not perform
  // I/O"), as mmc's lambda expression of it captures them.
  Result TryGoal(const Goal &, const Scope &, InstMap &, const Live &);
  // The error for a negated context that a nonlocal with an any part
  // appears in, outside a purity promise.
  std::optional<Result> AnyInNegatedContext(const Goal &,
      llvm::ArrayRef<VarId> vars, const InstMap &, const char *context,
      const char *part);
  Result Merge(const Goal &, const char *what, llvm::ArrayRef<InstMap>,
      llvm::ArrayRef<parser::CharBlock> branches, InstMap &, const Live &);
  Result Mismatch(const char *what, const std::string &name,
      llvm::ArrayRef<const Inst *>, llvm::ArrayRef<parser::CharBlock> branches,
      const Type *, bool first = true);
  bool HeadLive(const Procedure &, std::size_t i) const;
  // Where a clause's head ends, at its `:-`, where mmc puts the clause as a
  // branch of the predicate's disjunction.
  parser::CharBlock HeadEnd(const ClauseForm &) const;
  // Records a goal of a single clause's body that unifies a head variable, if
  // it is one, as a head term.
  void MarkHeadTerm(const ClauseForm &form, const Goal &goal) {
    const auto *unify{std::get_if<const Unify *>(&goal)};
    if (unify && llvm::is_contained(form.head, (*unify)->left) &&
        form.vars[(*unify)->left].kind == VarKind::Fresh) {
      headTerms_.insert(*unify);
    }
  }
  // Whether a goal unifies a head variable, or the clause's argument that
  // stands for one, with a variable or a term, which may wait past an
  // impure goal, as in mmc: an impure procedure's outputs could not be
  // bound otherwise. A function application is a call there, which may
  // not.
  bool HeadVarUnification(const Goal &goal) const {
    const auto *unify{std::get_if<const Unify *>(&goal)};
    if (!unify) {
      return false;
    }
    const Symbol *symbol{clause_->symbols[(*unify)->number]};
    bool call{symbol && !(*unify)->isVar &&
        (symbol->kind == SymbolKind::Function ||
            symbol->kind == SymbolKind::Field ||
            symbol->kind == SymbolKind::FieldUpdate) &&
        symbol->arity == (*unify)->arguments.size()};
    if (call) {
      return false;
    }
    if (heads_.count(*unify) || headTerms_.count(*unify)) {
      return true;
    }
    return IsHeadVar((*unify)->left) ||
        ((*unify)->isVar && IsHeadVar((*unify)->var));
  }
  // A head variable, or, in a clause of a predicate with several, the
  // variable that stands for a term of its head, which a head unification
  // gives the head variable (WithHeadUnifications). mmc unifies the head
  // variable with the term itself, but with an argument that is a variable
  // of the clause, whose own unifications are then not of a head variable.
  bool IsHeadVar(VarId var) const {
    if (llvm::is_contained(form_->head, var)) {
      return true;
    }
    if (form_->vars[var].kind != VarKind::Fresh) {
      return false;
    }
    const auto *body{std::get_if<const Conj *>(&form_->body)};
    return body && llvm::any_of((*body)->goals, [&](const Goal &goal) {
      const auto *unify{std::get_if<const Unify *>(&goal)};
      return unify && heads_.count(*unify) && (*unify)->var == var;
    });
  }
  bool MoreSpecific(
      const Procedure &p, const Procedure &q, llvm::ArrayRef<VarId> arguments);
  Result Conjunction(const Goal &conj, llvm::ArrayRef<Goal>, InstMap &,
      const Live &);
  // A goal of a conjunction that cannot run yet.
  struct Waiting {
    Goal goal;
    std::vector<const Inst *> insts; // of its variables, when it waited
    Result error;
  };
  // Where the running of a conjunction's goals has got to.
  struct ConjunctionRun {
    llvm::ArrayRef<Goal> goals;
    const Live &live;
    InstMap &map;
    std::vector<Goal> order{};
    std::vector<Waiting> waiting{};
    std::deque<Goal> agenda{}; // those woken, to run next
    std::size_t next{0}; // the next goal in source order
    // The goals, by number, that wait for no variable and that a goal with
    // insts not reached woke; they are not retried at the end, as in mmc.
    std::set<unsigned> kept{};
    // Variables made fresh since the last goal ran, before the next.
    std::vector<VarId> fresh{};
    // The nonlocals of a conjunction other than the clause's body, which
    // the conjunction around it makes fresh, not this one: a negation or
    // a condition cannot bind them, nor one branch of a disjunction alone.
    std::set<VarId> outside{};
    // Whether a get_structure may take a free argument of a ground type out
    // of its field, as a last resort (GetStructure), and whether that was
    // tried since the last goal ran.
    bool groundOutputs{false};
    bool triedGroundOutputs{false};
  };
  std::vector<const Inst *> WaitSnapshot(
      const Goal &, const Result &error, const InstMap &);
  // Marks in `after` what `other` uses, unless it is `goal`.
  void MarkUsedByOther(const Goal &goal, const Goal &other, Live &after);
  Result RunWaitingGoal(const Goal &, ConjunctionRun &);
  void WakeChanged(ConjunctionRun &);
  VarId FirstWaitedVar(const Waiting &);
  bool Consequence(const Waiting &, const ConjunctionRun &);
  void RetryWithGroundOutputs(ConjunctionRun &);
  bool WaitsOnlyInside(const ConjunctionRun &);
  void WakeAll(ConjunctionRun &);
  Result CheckUnify(const Unify &, const Goal &, InstMap &, const Live &);
  // Open types (design document, "Open terms as built").
  bool CanBeFresh(VarId) const;
  bool MentionsOpen(const Type *) const;
  Result GetStructure(const Unify &, const Goal &, const InstFunctor &, bool,
      bool closed, InstMap &, const Live &);
  std::optional<VarId> FreshVariable(const ConjunctionRun &);
  // By goal number, the variables made fresh before it runs.
  std::vector<std::vector<VarId>> fresh_;
  Result CheckVarUnify(const Unify &, const Goal &, InstMap &, const Live &);
  Result CheckCall(const Goal &, const Symbol &, llvm::ArrayRef<VarId>,
      bool function, InstMap &, GoalModes &, const Live &);
  // The insts after a field access or update, that of the term and those
  // of the result and the value, as the unifications it stands for give
  // them, from those before it.
  const Inst *Declared(
      const Symbol *constructor, std::size_t argument, const Inst *);
  void FieldInsts(const Symbol &, llvm::ArrayRef<VarId> arguments,
      llvm::ArrayRef<const Inst *> before, InstMap &, const Live &);
  // An error if the modes clobber an argument that is used after the
  // call.
  std::optional<Result> Clobbers(const Goal &, llvm::ArrayRef<ArgMode>,
      llvm::ArrayRef<VarId> arguments, const Live &,
      llvm::function_ref<std::string(std::size_t)> where);
  Result CheckLambda(const Unify &, const Goal &, InstMap &, const Live &);
  Result CheckCoerce(const Unify &, const Goal &, InstMap &, const Live &);
  // s =< t, by the visible subtype definitions.
  bool IsSubtype(const Type *s, const Type *t, unsigned depth = 0);
  Result CheckClosure(const Unify &, const Goal &, const Symbol &, InstMap &);
  Result CheckHigherOrderCall(const Goal &, const HOCall &, InstMap &,
      const Live &);
  Result HigherOrderUnification(
      const Goal &, VarId, const std::string &other);
  // That the first of `waits`, which are not ground, is the nonlocal of a
  // lambda expression or an argument of a higher-order term.
  // `receive` is whether the lambda expression is a receive goal's.
  Result NonlocalError(const Goal &, const InstMap &, std::vector<VarId> waits,
      bool receive = false);
  static std::string ReceiveNote();
  // The first argument that does not fit its mode's initial inst, if any.
  // With `implied`, a bound argument fits an output too: the call outputs
  // to a fresh variable, which is then unified with it (an implied mode,
  // Overton 3.3.2). The argument may have free parts, of variables not
  // used again, which the unification binds, as in mmc.
  // A callee's modes with the inst parameters bound by the arguments.
  std::vector<ArgMode> Instantiate(llvm::ArrayRef<ArgMode>,
      llvm::ArrayRef<VarId> arguments, const InstMap &);
  std::optional<std::size_t> Misfit(llvm::ArrayRef<ArgMode>,
      llvm::ArrayRef<VarId>, const InstMap &, bool implied);
  // The error for the first argument that does not fit its mode, which
  // waits for it and for the first that does not fit an implied mode, as
  // in mmc; `where` names argument i.
  Result ArgumentError(const Goal &, llvm::ArrayRef<ArgMode>,
      llvm::ArrayRef<VarId>, const InstMap &,
      llvm::function_ref<std::string(std::size_t)> where);
  // The arguments' insts after a call in these modes.
  void Pass(llvm::ArrayRef<ArgMode>, llvm::ArrayRef<VarId>, InstMap &);
  // An expected inst as mmc prints it: ground for a higher-order function
  // as the default function inst.
  std::string Expected(const Inst *expected, const Inst *actual);
  // That argument i, `name`, has the wrong final inst.
  // `subject` is "argument 1, X," or "argument 1 of the higher-order
  // term".
  std::string FinalError(const std::string &subject, const Inst *final,
      const Inst *expected, const Type *);
  // Whether an argument of this mode is used after the call or clause.
  bool LiveAfter(const ArgMode &) const;
  llvm::ArrayRef<const Procedure *> ProceduresFor(const Symbol &);
  Result CheckFinal(llvm::ArrayRef<const Inst *> final, bool clauses);
  static void Flatten(const Goal &, std::vector<Goal> &);

  ModeChecking &result_;
  ModeChecker &declarations_;
  InstContext &insts_;
  const NameResolution &resolution_;
  TypeChecking &types_;
  InstOps &ops_;
  const parser::TokenSequence &tokens_;
  parser::Messages &out_;
  const ModeCheckOptions &options_;
  // The messages of the module's procedures, kept for the last pass of
  // mode inference.
  parser::Messages pending_;
  parser::Messages &messages_{pending_};

  // The clauses of each predicate and function, and of each instance
  // method.
  llvm::DenseMap<const Symbol *, std::vector<const ClauseTypes *>> byPredicate_;
  std::vector<const MethodDefinition *> methodOrder_;
  llvm::DenseMap<const MethodDefinition *, std::vector<const ClauseTypes *>>
      byMethod_;
  // Mode inference: whether a pass made a procedure or changed an
  // inferred one, how each inferred procedure's check ended in the pass
  // before, and the final insts of the one being checked.
  bool changed_{false};
  llvm::DenseMap<const Procedure *, Outcome> outcomes_;
  std::vector<const Inst *> inferredFinal_;
  // The error of each rejected inferred procedure, reported with that of a
  // call that no other mode can run: where, its text as a note gives it,
  // and the error alone, which a call of a loop's predicate gives instead.
  struct Rejection {
    parser::CharBlock where;
    std::string text;
    std::string error;
  };
  llvm::DenseMap<const Procedure *, Rejection> rejections_;
  // The loop whose loop predicate, or body predicate, a symbol is.
  const TranslatedLoop *LoopOf(const Symbol &symbol) const {
    return options_.loops ? options_.loops->Of(symbol) : nullptr;
  }
  const TranslatedLoop *BodyOf(const Symbol &symbol) const {
    return options_.loops ? options_.loops->OfBody(symbol) : nullptr;
  }

  // The clause being checked, and for which procedure.
  const ClauseTypes *clause_{nullptr};
  const ClauseForm *form_{nullptr};
  const Procedure *procedure_{nullptr};
  std::vector<GoalModes> goals_;
  // By goal number, the insts of its nonlocals before it last ran.
  std::vector<std::vector<const Inst *>> befores_;
  // The goal run last, where an error in the final insts is reported, as
  // in mmc.
  parser::CharBlock last_{};
  // By variable, how often a construction put it in a term, or an
  // assignment aliased it.
  std::vector<unsigned> touched_;
  // Whether a get_structure may take a free argument of a ground type out
  // of its field now, rather than wait for a goal to bind it: always outside
  // a conjunction, and in one only when no goal can run otherwise.
  bool groundOutputs_{true};
  // How often a goal that used each variable ran, which wakes only the
  // goals that would clobber it.
  std::vector<unsigned> freed_;
  // How often a goal checked left its insts not reached.
  unsigned unreachables_{0};
  // By variable, whether it is a nonlocal of a negation or of an
  // if-then-else whose condition is being checked, which may not bind it.
  enum class Lock { None, Negation, Condition, Trace };
  std::vector<Lock> locks_;
  // How many promise_pure, promise_semipure or promise_impure scopes the
  // goal being checked is in.
  unsigned promised_{0};
  // The head unifications of WithHeadUnifications.
  llvm::DenseSet<const Unify *> heads_;
  // In the clause being checked, each head variable that a head unification
  // gave to its argument, a variable free until then, and that argument,
  // which stands for it from then on, as mmc renames such an argument to
  // the head variable: the clause's final inst there is the argument's.
  llvm::DenseMap<VarId, VarId> renamed_;
  // A single clause's unifications of the fresh variables that stand for
  // its head's arguments with them, at the start of its body.
  llvm::DenseSet<const Unify *> headTerms_;
  // Warnings of the goals run, reported once the clause is checked.
  std::vector<std::pair<parser::CharBlock, std::string>> warnings_;
  // The instance method whose clauses are being checked, if any.
  const MethodDefinition *method_{nullptr};
  // The procedures of fields, made when first called.
  llvm::DenseMap<const Symbol *, const Procedure *> fields_;
};

void ProcedureChecker::Run() {
  for (const ClauseTypes &clause : types_.clauses()) {
    if (clause.method) {
      auto &own{byMethod_[clause.method]};
      if (own.empty()) {
        methodOrder_.push_back(clause.method);
      }
      own.push_back(&clause);
    } else if (clause.definition) {
      byPredicate_[clause.definition].push_back(&clause);
    }
  }
  // Mode inference (Overton, 3.4.2): a call of a predicate without a
  // `:- pred` declaration makes a procedure for it, whose final insts are
  // not_reached until its clauses are checked. The module is checked again
  // until no pass makes a procedure or changes one's final insts, or, as
  // in mmc, one finds a mode error in a procedure not inferred, and the
  // messages are those of the last pass.
  for (unsigned pass{1};; ++pass) {
    pending_.clear();
    result_.unchecked_.clear();
    result_.errors_.clear();
    result_.clauses_.clear();
    result_.methods_.clear();
    changed_ = false;
    RunPass();
    if (!changed_ ||
        llvm::any_of(result_.errors_,
            [](const Procedure *p) { return !p->inferred; }) ||
        llvm::any_of(result_.methods_,
            [](const MethodModes &method) { return method.error; })) {
      break;
    }
    if (pass >= options_.inferenceIterationLimit) {
      // mmc: "mode analysis iteration limit exceeded".
      const Procedure &first{result_.inferred_.front()};
      out_.Say(first.source,
          "mode inference did not reach a fixpoint in %u passes"_err_en_US,
          pass);
      break;
    }
  }
  out_.Annex(std::move(pending_));
}

void ProcedureChecker::RunPass() {
  for (const Procedure &procedure : result_.procedures_) {
    Record(procedure, CheckOwn(procedure));
  }
  // An instance's method clauses are checked in each of the method's
  // modes, as mmc does, with the instance's types.
  for (const MethodDefinition *method : methodOrder_) {
    method_ = method;
    for (const Procedure *procedure : result_.ProceduresOf(*method->method)) {
      MethodModes &modes{result_.methods_.emplace_back()};
      modes.method = method;
      modes.procedure = procedure;
      Result r{CheckProcedure(*procedure, byMethod_[method], modes.clauses)};
      if (r.outcome == Outcome::Unsupported) {
        modes.unchecked = r.why;
      }
      modes.error = r.outcome == Outcome::Error;
      if (r.outcome != Outcome::Ok) {
        modes.clauses.clear();
      }
    }
  }
  method_ = nullptr;
  // The inferred procedures, those that this pass makes included.
  for (std::size_t i{0}; i < result_.inferred_.size(); ++i) {
    Procedure &procedure{result_.inferred_[i]};
    inferredFinal_.clear();
    std::pair<Result, std::vector<ClauseModes>> checked{CheckOwn(procedure)};
    Outcome outcome{checked.first.outcome};
    if (outcome == Outcome::Ok && !inferredFinal_.empty()) {
      // Each argument that the call did not clobber gets its final inst
      // from the clauses, normalised.
      std::vector<ArgMode> modes{procedure.modes.begin(), procedure.modes.end()};
      for (std::size_t j{0}; j < modes.size(); ++j) {
        if (LiveAfter(modes[j])) {
          modes[j].final = inferredFinal_[j];
        }
      }
      if (!llvm::equal(modes, procedure.modes, [](const ArgMode &a, const ArgMode &b) {
            return a.initial == b.initial && a.final == b.final;
          })) {
        procedure.modes = result_.arena_.SaveArray(llvm::ArrayRef<ArgMode>{modes});
        changed_ = true;
      }
    }
    if (outcome != Outcome::Error) {
      rejections_.erase(&procedure);
    }
    auto [it, inserted]{outcomes_.try_emplace(&procedure, outcome)};
    if (!inserted && it->second != outcome) {
      it->second = outcome;
      changed_ = true;
    }
    Record(procedure, std::move(checked));
  }
}

// A procedure's own clauses, checked.
std::pair<ProcedureChecker::Result, std::vector<ClauseModes>>
ProcedureChecker::CheckOwn(const Procedure &procedure) {
  auto found{byPredicate_.find(procedure.symbol)};
  llvm::ArrayRef<const ClauseTypes *> own;
  llvm::SmallVector<const ClauseTypes *> ofProcedure;
  if (found != byPredicate_.end()) {
    for (const ClauseTypes *clause : found->second) {
      if (declarations_.ClauseOf(*clause->clause, procedure)) {
        ofProcedure.push_back(clause);
      }
    }
    // A procedure none of whose predicate's clauses is for its mode fails,
    // as in mmc, which infers it failure.
    if (ofProcedure.empty() && !found->second.empty()) {
      ofProcedure.push_back(&Failing(*found->second.front()));
    }
    own = ofProcedure;
  }
  std::vector<ClauseModes> checked;
  Result r{CheckProcedure(procedure, own, checked)};
  return {std::move(r), std::move(checked)};
}

void ProcedureChecker::Record(const Procedure &procedure,
    std::pair<Result, std::vector<ClauseModes>> checked) {
  const Result &r{checked.first};
  if (r.outcome == Outcome::Unsupported) {
    result_.unchecked_[&procedure] = r.why;
  } else if (r.outcome == Outcome::Error) {
    result_.errors_.insert(&procedure);
  } else {
    result_.clauses_[&procedure] = std::move(checked.second);
  }
}

// A procedure's clauses, checked: its first mode error is reported, as in
// mmc, and those it checked are in `checked`.
ProcedureChecker::Result ProcedureChecker::CheckProcedure(
    const Procedure &procedure, llvm::ArrayRef<const ClauseTypes *> own,
    std::vector<ClauseModes> &checked) {
  // mmc checks modes only after the types are right.
  if (llvm::any_of(own, [](const ClauseTypes *c) { return c->typeError; })) {
    return Unsupported(Unchecked::TypeErrors);
  }
  Result r{Ok()};
  for (std::size_t n{0}; n < own.size(); ++n) {
    const ClauseTypes *original{own[n]};
    const ClauseTypes *clause{
        own.size() > 1 ? &WithHeadUnifications(*original) : original};
    if (own.size() == 1) {
      const ClauseForm &form{*clause->clause};
      if (const auto *conj{std::get_if<const Conj *>(&form.body)}) {
        for (const Goal &goal : (*conj)->goals) {
          MarkHeadTerm(form, goal);
        }
      } else {
        MarkHeadTerm(form, form.body);
      }
    }
    ClauseModes modes{clause, &procedure, {}, {}};
    warnings_.clear();
    r = CheckClause(*clause, procedure, modes);
    if (r.outcome != Outcome::Unsupported) {
      for (const auto &[where, text] : warnings_) {
        messages_.Say(where, "%s"_warn_en_US, text);
      }
    }
    if (r.outcome != Outcome::Ok) {
      // The other clauses are still checked, as in mmc, for the modes
      // that their calls infer, but not reported.
      if (r.outcome == Outcome::Error && !result_.inferable_.empty()) {
        for (const ClauseTypes *other : own.drop_front(n + 1)) {
          ClauseModes ignored{nullptr, &procedure, {}, {}};
          CheckClause(own.size() > 1 ? WithHeadUnifications(*other) : *other,
              procedure, ignored);
        }
        warnings_.clear();
      }
      break;
    }
    checked.push_back(modes);
  }
  if (r.outcome == Outcome::Ok && !checked.empty()) {
    r = CheckClauses(checked);
  }
  if (r.outcome == Outcome::Error && procedure.inferred) {
    // mmc rejects the mode (REJECTED :- mode p(out(...)), with
    // --verbose-error-messages), and reports its error, at the
    // predicate's first clause, or one in a lambda expression at it, only
    // for a call that no other mode can run.
    llvm::StringRef text{r.text};
    text.consume_front(InClause() + ": ");
    std::string error{text.str()};
    if (const TranslatedLoop *loop{BodyOf(*procedure.symbol)}) {
      error = LocalError(*loop, r.waits).value_or(error);
    }
    // One in a loop's predicates is where it is in the loop's body.
    bool loop{LoopOf(*procedure.symbol) || BodyOf(*procedure.symbol)};
    rejections_[&procedure] = {
        r.lambda || loop ? r.where : Start(own.front()->clause->tokens),
        "in the clause for the inferred mode " + RejectedText(procedure) +
            ": " + error,
        error};
  } else if (r.outcome == Outcome::Error) {
    // Only the first mode error of a procedure, as in mmc.
    auto &message{messages_.Say(r.where, "%s"_err_en_US, r.text)};
    for (const auto &[where, text] : r.notes) {
      message.Attach(where, "%s"_because_en_US, text);
    }
  }
  return r;
}

// A rejected inferred mode as mmc writes it, with its final insts as
// `...`: p((ground >> ...), out(...)).
std::string ProcedureChecker::RejectedText(const Procedure &procedure) {
  std::string text{procedure.symbol->name.str()};
  if (!procedure.modes.empty()) {
    text += '(';
    llvm::interleave(
        procedure.modes,
        [&](const ArgMode &mode) {
          text += ops_.IsFree(mode.initial)
              ? std::string{"out(...)"}
              : "(" + InstText(mode.initial) + " >> ...)";
        },
        [&] { text += ", "; });
    text += ')';
  }
  return text;
}

// "in the clause for p(in, out)", or for an instance's method.
std::string ProcedureChecker::InClause() const {
  // mmc: "In clause for type class method implementation for `m(in,
  // out)'".
  return "in the clause for " +
      (method_ ? "the method " + ProcedureToString(*procedure_) +
                  " of instance " + method_->instanceText
               : ProcedureToString(*procedure_));
}

ProcedureChecker::Result ProcedureChecker::CheckClause(
    const ClauseTypes &clause, const Procedure &procedure, ClauseModes &out) {
  clause_ = &clause;
  form_ = clause.clause;
  procedure_ = &procedure;
  goals_.assign(form_->goals, GoalModes{});
  befores_.assign(form_->goals, {});
  fresh_.assign(form_->goals, {});
  touched_.assign(form_->vars.size(), 0);
  renamed_.clear();
  freed_.assign(form_->vars.size(), 0);
  locks_.assign(form_->vars.size(), Lock::None);
  last_ = Start(form_->tokens);
  InstMap map(form_->vars.size(), insts_.Free());
  Live live(form_->vars.size(), false);
  for (std::size_t i{0}; i < form_->head.size() && i < procedure.modes.size();
       ++i) {
    map[form_->head[i]] = procedure.modes[i].initial;
    live[form_->head[i]] = HeadLive(procedure, i);
  }
  Result r{Check(form_->body, map, live)};
  if (r.outcome != Outcome::Ok) {
    return r;
  }
  std::vector<const Inst *> final;
  for (VarId var : form_->head) {
    auto renamed{renamed_.find(var)};
    final.push_back(map[renamed == renamed_.end() ? var : renamed->second]);
  }
  out.final = result_.arena_.SaveArray(llvm::ArrayRef<const Inst *>{final});
  for (std::size_t i{0}; i < goals_.size(); ++i) {
    goals_[i].before =
        result_.arena_.SaveArray(llvm::ArrayRef<const Inst *>{befores_[i]});
    goals_[i].fresh =
        result_.arena_.SaveArray(llvm::ArrayRef<VarId>{fresh_[i]});
  }
  out.goals = result_.arena_.SaveArray(llvm::ArrayRef<GoalModes>{goals_});
  return Ok();
}

// A clause of a predicate with several, as mmc checks it: with new head
// variables, HeadVar__N, and a body that unifies each with the clause's
// argument, at the argument, and then runs the clause's body. The clause's
// arguments are then free at first, and used only until unified.
const ClauseTypes &ProcedureChecker::WithHeadUnifications(
    const ClauseTypes &clause) {
  common::Arena &arena{result_.arena_};
  const ClauseForm &form{*clause.clause};
  std::vector<VarInfo> vars{form.vars.begin(), form.vars.end()};
  std::vector<const Type *> types{clause.vars.begin(), clause.vars.end()};
  std::vector<llvm::ArrayRef<VarId>> nonlocals{
      form.nonlocals.begin(), form.nonlocals.end()};
  std::vector<VarId> head;
  std::vector<Goal> goals;
  for (VarId argument : form.head) {
    VarId var{static_cast<VarId>(vars.size())};
    TokenRange tokens{form.vars[argument].tokens};
    vars.push_back({VarKind::Fresh, {}, tokens});
    types.push_back(clause.vars[argument]);
    head.push_back(var);
    const Unify &unify{result_.unifies_.emplace_back(
        Unify{tokens, static_cast<unsigned>(nonlocals.size()), var, true,
            argument, Functor{}, {}})};
    heads_.insert(&unify);
    VarId both[]{var, argument};
    nonlocals.push_back(arena.SaveArray(llvm::ArrayRef<VarId>{both}));
    goals.push_back(&unify);
  }
  goals.push_back(form.body);
  const Conj &body{result_.conjs_.emplace_back(
      Conj{form.tokens, static_cast<unsigned>(nonlocals.size()), false,
          arena.SaveArray(llvm::ArrayRef<Goal>{goals})})};
  nonlocals.push_back(arena.SaveArray(llvm::ArrayRef<VarId>{head}));
  ClauseForm &copy{result_.forms_.emplace_back(form)};
  copy.head = arena.SaveArray(llvm::ArrayRef<VarId>{head});
  copy.body = &body;
  copy.vars = arena.SaveArray(llvm::ArrayRef<VarInfo>{vars});
  copy.goals = nonlocals.size();
  copy.nonlocals = arena.SaveArray(
      llvm::ArrayRef<llvm::ArrayRef<VarId>>{nonlocals});
  std::vector<const Symbol *> symbols{
      clause.symbols.begin(), clause.symbols.end()};
  symbols.resize(copy.goals, nullptr);
  std::vector<const parser::SymName *> names{
      clause.names.begin(), clause.names.end()};
  names.resize(copy.goals, nullptr);
  ClauseTypes &typed{result_.clauseTypes_.emplace_back(clause)};
  typed.clause = &copy;
  typed.vars = arena.SaveArray(llvm::ArrayRef<const Type *>{types});
  typed.symbols = arena.SaveArray(llvm::ArrayRef<const Symbol *>{symbols});
  typed.names =
      arena.SaveArray(llvm::ArrayRef<const parser::SymName *>{names});
  // The proofs of the declaration's existential constraints stand at the
  // goal number after the goals, which the head unifications now have.
  std::vector<GoalConstraint> constraints{
      clause.constraints.begin(), clause.constraints.end()};
  for (GoalConstraint &constraint : constraints) {
    if (constraint.goal == form.goals) {
      constraint.goal = copy.goals;
    }
  }
  typed.constraints =
      arena.SaveArray(llvm::ArrayRef<GoalConstraint>{constraints});
  return typed;
}

// A clause with the head of `clause` whose body is fail, the empty
// disjunction.
const ClauseTypes &ProcedureChecker::Failing(const ClauseTypes &clause) {
  common::Arena &arena{result_.arena_};
  const ClauseForm &form{*clause.clause};
  const Disj &fail{result_.disjs_.emplace_back(
      Disj{form.tokens, form.goals, llvm::ArrayRef<Goal>{}})};
  std::vector<llvm::ArrayRef<VarId>> nonlocals{
      form.nonlocals.begin(), form.nonlocals.end()};
  nonlocals.push_back({});
  ClauseForm &copy{result_.forms_.emplace_back(form)};
  copy.body = &fail;
  copy.goals = nonlocals.size();
  copy.nonlocals = arena.SaveArray(
      llvm::ArrayRef<llvm::ArrayRef<VarId>>{nonlocals});
  std::vector<const Symbol *> symbols{
      clause.symbols.begin(), clause.symbols.end()};
  symbols.resize(copy.goals, nullptr);
  std::vector<const parser::SymName *> names{
      clause.names.begin(), clause.names.end()};
  names.resize(copy.goals, nullptr);
  ClauseTypes &typed{result_.clauseTypes_.emplace_back(clause)};
  typed.clause = &copy;
  typed.symbols = arena.SaveArray(llvm::ArrayRef<const Symbol *>{symbols});
  typed.names =
      arena.SaveArray(llvm::ArrayRef<const parser::SymName *>{names});
  // Only the proofs of the declaration's existential constraints, which
  // stand at the goal number after the goals, are still the clause's.
  std::vector<GoalConstraint> constraints;
  for (const GoalConstraint &constraint : clause.constraints) {
    if (constraint.goal == form.goals) {
      constraints.push_back(constraint);
      constraints.back().goal = copy.goals;
    }
  }
  typed.constraints =
      arena.SaveArray(llvm::ArrayRef<GoalConstraint>{constraints});
  return typed;
}

// A head variable is used after the clause, unless its final inst is
// clobbered, as for di (Overton, 3.2.3).
bool ProcedureChecker::HeadLive(const Procedure &procedure, std::size_t i) const {
  return LiveAfter(procedure.modes[i]);
}

bool ProcedureChecker::LiveAfter(const ArgMode &mode) const {
  const Inst *final{mode.final};
  while (final->kind == InstKind::Defined) {
    final = insts_.Expand(final);
  }
  return !((final->kind == InstKind::Ground || final->kind == InstKind::Any) &&
      (final->uniqueness == Uniqueness::Clobbered ||
          final->uniqueness == Uniqueness::MostlyClobbered));
}

parser::CharBlock ProcedureChecker::HeadEnd(const ClauseForm &form) const {
  int depth{0};
  for (std::size_t i{form.tokens.first}; i <= form.tokens.last; ++i) {
    std::string spelling{tokens_.tokens[i].spelling.ToString()};
    if (spelling == "(" || spelling == "[" || spelling == "{") {
      ++depth;
    } else if (spelling == ")" || spelling == "]" || spelling == "}") {
      --depth;
    } else if (depth == 0 && (spelling == ":-" || spelling == "-->")) {
      return tokens_.tokens[i].spelling;
    }
  }
  return Start(form.tokens);
}

// A predicate's clauses are the branches of a disjunction, as in mmc: the
// head's insts at the end of each are merged, and must match the final
// insts of the procedure's modes. The clauses were checked in order, so
// the clause, and the goal run last, are the last clause's.
ProcedureChecker::Result ProcedureChecker::CheckClauses(
    llvm::ArrayRef<ClauseModes> clauses) {
  if (clauses.size() == 1) {
    return CheckFinal(clauses.front().final, false);
  }
  std::vector<const Inst *> merged;
  std::optional<Result> error;
  for (std::size_t i{0}; i < form_->head.size(); ++i) {
    const Type *type{TypeOf(form_->head[i])};
    const Inst *inst{insts_.NotReached()};
    for (const ClauseModes &clause : clauses) {
      inst = inst ? ops_.Merge(inst, clause.final[i], type) : nullptr;
    }
    if (!inst) {
      std::vector<const Inst *> insts;
      std::vector<parser::CharBlock> branches;
      for (const ClauseModes &clause : clauses) {
        insts.push_back(clause.final[i]);
        branches.push_back(HeadEnd(*clause.clause->clause));
      }
      if ((i < procedure_->modes.size() && HeadLive(*procedure_, i)) ||
          llvm::none_of(
              insts, [&](const Inst *inst) { return ops_.IsFree(inst); })) {
        // Each such argument, as in a disjunction.
        Result r{Mismatch("disjunction", "HeadVar__" + std::to_string(i + 1),
            insts, branches, type, !error)};
        if (!error) {
          error = std::move(r);
        } else {
          llvm::append_range(error->notes, r.notes);
        }
        continue;
      }
      inst = clauses.back().final[i];
    }
    merged.push_back(inst);
  }
  if (error) {
    return *error;
  }
  return CheckFinal(merged, true);
}

// The head's insts at the end must match the final insts of the
// procedure's modes.
ProcedureChecker::Result ProcedureChecker::CheckFinal(
    llvm::ArrayRef<const Inst *> final, bool clauses) {
  if (procedure_->inferred) {
    // An inferred procedure's final insts are those of its clauses,
    // normalised.
    inferredFinal_.clear();
    for (std::size_t i{0}; i < form_->head.size() && i < final.size(); ++i) {
      inferredFinal_.push_back(ops_.Normalise(final[i], TypeOf(form_->head[i])));
    }
    return Ok();
  }
  for (std::size_t i{0}; i < form_->head.size(); ++i) {
    VarId var{form_->head[i]};
    if (i >= procedure_->modes.size()) {
      continue;
    }
    const Inst *expected{procedure_->modes[i].final};
    const Type *type{TypeOf(var)};
    if (ops_.Matches(final[i], expected, type)) {
      continue;
    }
    return {Outcome::Error, last_,
        InClause() + ": " +
            FinalError("argument " + std::to_string(i + 1) + ", " +
                    (clauses ? "HeadVar__" + std::to_string(i + 1) : Name(var)) +
                    ",",
                final[i], expected, type)};
  }
  return Ok();
}

std::string ProcedureChecker::FinalError(const std::string &subject,
    const Inst *final, const Inst *expected, const Type *type) {
  // mmc: "argument 1 did not get sufficiently instantiated", "became too
  // instantiated", or "had the wrong instantiatedness", with "Final
  // instantiatedness of `X' was `free', expected final instantiatedness
  // was `ground'".
  // An expected inst with inst variables counts as one with free parts,
  // as in mmc.
  bool parameters{false};
  insts_.Substitute(expected, [&](const Inst &parameter) {
    parameters = true;
    return &parameter;
  });
  // And one that the expected inst matches, as ground for unique, as
  // one not instantiated enough.
  const char *how{ops_.HasFree(final, type) ? "did not get sufficiently instantiated"
          : parameters                     ? "became too instantiated"
          : ops_.Matches(expected, final, type)
          ? "did not get sufficiently instantiated"
          : ops_.HasFree(expected, type) ? "became too instantiated"
                                         : "had the wrong inst"};
  return "mode error: " + subject + " " + how + ": its final inst is " +
      InstText(final) + ", but " + Expected(expected, final) + " is expected";
}

std::string ProcedureChecker::Expected(
    const Inst *expected, const Inst *actual) {
  if (expected->kind == InstKind::Ground &&
      actual->kind == InstKind::HigherOrder &&
      actual->predOrFunc == parser::PredOrFunc::Function &&
      !actual->modes.empty()) {
    return InstText(ops_.DefaultFunction(actual->modes.size() - 1));
  }
  return InstText(expected);
}

void ProcedureChecker::Flatten(const Goal &goal, std::vector<Goal> &out) {
  if (const auto *conj{std::get_if<const Conj *>(&goal)};
      conj && !(*conj)->parallel) {
    for (const Goal &g : (*conj)->goals) {
      Flatten(g, out);
    }
  } else {
    out.push_back(goal);
  }
}

// Checks a goal; a unification or call that binds a locked variable that
// is free is a scope error, which waits for the variable to be bound
// outside.
ProcedureChecker::Result ProcedureChecker::Check(
    const Goal &goal, InstMap &map, const Live &live) {
  // The goal's last check is the one that counts.
  fresh_[NumberOf(goal)].clear();
  Result r{CheckLocked(goal, map, live)};
  if (r.outcome == Outcome::Ok &&
      llvm::any_of(
          map, [&](const Inst *inst) { return ops_.IsNotReached(inst); })) {
    ++unreachables_;
  }
  return r;
}

ProcedureChecker::Result ProcedureChecker::CheckLocked(
    const Goal &goal, InstMap &map, const Live &live) {
  if ((!std::holds_alternative<const Unify *>(goal) &&
          !std::holds_alternative<const Call *>(goal)) ||
      llvm::all_of(locks_, [](Lock lock) { return lock == Lock::None; })) {
    return CheckGoal(goal, map, live);
  }
  llvm::ArrayRef<VarId> vars{form_->nonlocals[NumberOf(goal)]};
  std::vector<const Inst *> before;
  for (VarId var : vars) {
    before.push_back(map[var]);
  }
  Result r{CheckGoal(goal, map, live)};
  if (r.outcome != Outcome::Ok) {
    return r;
  }
  for (std::size_t i{0}; i < vars.size(); ++i) {
    VarId var{vars[i]};
    // Only a free variable, as in mmc: a goal may bind the free parts of
    // a partially instantiated one.
    if (locks_[var] == Lock::None || !ops_.IsFree(before[i]) ||
        ops_.IsFree(map[var]) || ops_.IsNotReached(map[var])) {
      continue;
    }
    // mmc: "scope error: attempt to bind a non-local variable inside a
    // negation" (or "inside a trace goal"). "Variable `X' has instantiatedness `free', expected
    // instantiatedness was `unique(1)'."
    return Error(goal,
        "scope error: " + Name(var) + " is bound inside " +
            (locks_[var] == Lock::Negation
                    ? std::string{"a negation, but is not local to it"}
                    : locks_[var] == Lock::Trace
                    ? std::string{"a trace goal, but is not local to it"}
                    : std::string{"the condition of an if-then-else, but "
                                  "occurs outside the condition and the then "
                                  "part"}) +
            ": it has inst " + InstText(before[i]) + ", and would get " +
            InstText(map[var]),
        {var});
  }
  return r;
}

ProcedureChecker::Result ProcedureChecker::CheckGoal(
    const Goal &goal, InstMap &map, const Live &live) {
  // The insts before the goal, for determinism analysis; the run that
  // succeeds is the last.
  std::vector<const Inst *> &before{befores_[NumberOf(goal)]};
  before.clear();
  for (VarId var : form_->nonlocals[NumberOf(goal)]) {
    before.push_back(map[var]);
  }
  return common::visit(
      common::visitors{
          [&](const Conj *conj) -> Result {
            if (conj->parallel) {
              return Unsupported(Unchecked::ParallelConjunction);
            }
            // true counts as a goal run, as in mmc, except as the body of
            // a clause, and in a conjunction, which drops it.
            if (conj->goals.empty() && goal != form_->body) {
              last_ = Start(conj->tokens);
            }
            std::vector<Goal> goals;
            Flatten(goal, goals);
            return Conjunction(goal, goals, map, live);
          },
          [&](const Disj *disj) { return Disjunction(goal, *disj, map, live); },
          [&](const IfThenElse *ite) {
            return IfThenElseGoal(goal, *ite, map, live);
          },
          [&](const Not *negation) {
            return Negation(goal, *negation, map, live);
          },
          [&](const Unify *unify) { return CheckUnify(*unify, goal, map, live); },
          [&](const Call *call) -> Result {
            const Symbol *callee{clause_->symbols[call->number]};
            if (!callee || callee->kind != SymbolKind::Predicate ||
                callee->arity != call->arguments.size()) {
              return Unsupported(Unchecked::TypeErrors);
            }
            Result r{CheckCall(goal, *callee, call->arguments, false, map,
                goals_[call->number], live)};
            if (r.outcome == Outcome::Ok) {
              goals_[call->number].unify = UnifyKind::Call;
              last_ = Start(call->tokens);
            }
            return r;
          },
          [&](const HOCall *call) {
            return CheckHigherOrderCall(goal, *call, map, live);
          },
          [&](const Scope *scope) -> Result {
            switch (scope->kind) {
            case ScopeKind::Trace:
              return Trace(goal, *scope, map, live);
            case ScopeKind::TryGoal:
              return TryGoal(goal, *scope, map, live);
            case ScopeKind::PromisePurity: {
              ++promised_;
              Result r{Check(scope->goal, map, live)};
              --promised_;
              return r;
            }
            default:
              // The others change nothing about modes.
              return Check(scope->goal, map, live);
            }
          },
          [&](const Atomic *) { return Unsupported(Unchecked::Atomic); },
          [&](const Loop *loop) {
            declarations_.LoopNotYet(*loop, Source(loop->tokens));
            return Unsupported(Unchecked::Loop);
          },
      },
      goal);
}

ProcedureChecker::Result ProcedureChecker::TryGoal(const Goal &,
    const Scope &scope, InstMap &map, const Live &live) {
  InstMap inner{map};
  std::vector<VarId> shared;
  for (VarId var{0}; var < map.size(); ++var) {
    const Type *type{TypeOf(var)};
    if (type && type->kind == TypeKind::Named && type->constructor &&
        type->constructor->module == "io" && type->constructor->name == "state" &&
        !llvm::is_contained(scope.vars, var) && !ops_.IsFree(map[var])) {
      inner[var] = insts_.Share(map[var]);
      shared.push_back(var);
    }
  }
  Result r{Check(scope.goal, inner, live)};
  for (VarId var : shared) {
    inner[var] = map[var];
  }
  map = std::move(inner);
  return r;
}

// Each branch of a disjunction starts from the insts before it, and their
// results are merged (Overton, 3.1.4). fail, the empty disjunction, is not
// reached after.
ProcedureChecker::Result ProcedureChecker::Disjunction(
    const Goal &goal, const Disj &disj, InstMap &map, const Live &live) {
  if (disj.goals.empty()) {
    last_ = Start(disj.tokens);
    map.assign(map.size(), insts_.NotReached());
    return Ok();
  }
  std::vector<InstMap> maps;
  std::vector<parser::CharBlock> branches;
  for (const Goal &branch : disj.goals) {
    InstMap inner{map};
    Result r{Check(branch, inner, live)};
    if (r.outcome != Outcome::Ok) {
      return r;
    }
    maps.push_back(std::move(inner));
    branches.push_back(Start(TokensOf(branch)));
  }
  return Merge(goal, "disjunction", maps, branches, map, live);
}

// The condition may bind only what is local to it and the then part, which
// starts from its insts; the else part starts from the insts before the
// if-then-else, and the two are merged.
ProcedureChecker::Result ProcedureChecker::IfThenElseGoal(
    const Goal &goal, const IfThenElse &ite, InstMap &map, const Live &live) {
  std::vector<Lock> locks{locks_};
  for (VarId var : form_->nonlocals[ite.number]) {
    if (locks_[var] == Lock::None) {
      locks_[var] = Lock::Condition;
    }
  }
  Live after{live};
  for (VarId var : form_->nonlocals[NumberOf(ite.then)]) {
    after[var] = true;
  }
  InstMap then{map};
  Result r{Check(ite.condition, then, after)};
  locks_ = std::move(locks);
  if (r.outcome != Outcome::Ok) {
    return r;
  }
  llvm::ArrayRef<VarId> condition{form_->nonlocals[NumberOf(ite.condition)]};
  std::vector<VarId> vars;
  for (VarId var : form_->nonlocals[ite.number]) {
    if (llvm::is_contained(condition, var)) {
      vars.push_back(var);
    }
  }
  if (std::optional<Result> error{AnyInNegatedContext(
          goal, vars, map, "if-then-else", "condition")}) {
    return *error;
  }
  r = Check(ite.then, then, live);
  if (r.outcome != Outcome::Ok) {
    return r;
  }
  InstMap otherwise{map};
  r = Check(ite.otherwise, otherwise, live);
  if (r.outcome != Outcome::Ok) {
    return r;
  }
  return Merge(goal, "if-then-else", {then, otherwise},
      {Start(TokensOf(ite.then)), Start(TokensOf(ite.otherwise))}, map, live);
}

// A negation may bind only what is local to it, and binds nothing after.
ProcedureChecker::Result ProcedureChecker::Negation(const Goal &goal,
    const Not &negation, InstMap &map, const Live &live) {
  std::vector<Lock> locks{locks_};
  for (VarId var : form_->nonlocals[negation.number]) {
    if (locks_[var] == Lock::None) {
      locks_[var] = Lock::Negation;
    }
  }
  // Nothing after it is run if the negated goal succeeds, so nothing is
  // used after that goal but by its own goals, as in mmc, which takes it
  // as `if G then fail else true`; the values used after the negation are
  // needed on backtracking, which uniqueness checking sees to.
  InstMap inner{map};
  Result r{Check(negation.goal, inner, Live(live.size(), false))};
  locks_ = std::move(locks);
  if (r.outcome == Outcome::Ok) {
    if (std::optional<Result> error{AnyInNegatedContext(goal,
            form_->nonlocals[negation.number], map, "negation", "body")}) {
      return *error;
    }
    // mmc takes the negation of true, or of a conjunction of trues, as
    // fail, and so nothing after it is reached.
    std::vector<Goal> goals;
    Flatten(negation.goal, goals);
    if (goals.empty()) {
      map.assign(map.size(), insts_.NotReached());
    }
  }
  return r;
}

// A trace goal may not bind its nonlocals, since it may not be compiled in
// or not run (reference manual, "Trace goals"); it is checked whether or
// not its compile_time condition holds, as in mmc. The first version of
// its io(!S) state variable is a unique io state, and it must give back a
// unique one at the end, which is used after it: mmc gets the io state
// with io.unsafe_get_io_state and gives it back with
// io.unsafe_set_io_state, whose argument is di.
ProcedureChecker::Result ProcedureChecker::Trace(
    const Goal &goal, const Scope &scope, InstMap &map, const Live &live) {
  const auto *trace{std::get<const parser::TraceGoal *>(
      std::get<parser::Goal>(scope.origin))};
  llvm::SmallVector<std::pair<VarId, VarId>, 2> io;
  std::size_t next{0};
  for (const parser::TraceParam *param : trace->params) {
    if (!param->var) {
      continue;
    }
    if (param->kind == parser::TraceParamKind::State) {
      // Mutables are still to come (desugaring reports their
      // declarations).
      return Unsupported(Unchecked::TraceState);
    }
    io.emplace_back(scope.vars[next], scope.vars[next + 1]);
    next += 2;
  }
  std::vector<Lock> locks{locks_};
  for (VarId var : form_->nonlocals[scope.number]) {
    if (locks_[var] == Lock::None) {
      locks_[var] = Lock::Trace;
    }
  }
  Live after{live};
  for (auto [first, last] : io) {
    map[first] = insts_.Ground(Uniqueness::Unique);
    after[last] = true;
  }
  Result r{Check(scope.goal, map, after)};
  locks_ = std::move(locks);
  if (r.outcome != Outcome::Ok) {
    return r;
  }
  const Inst *unique{insts_.Ground(Uniqueness::Unique)};
  for (auto [first, last] : io) {
    const Type *type{TypeOf(last)};
    if (ops_.IsNotReached(map[last]) || ops_.Matches(map[last], unique, type)) {
      continue;
    }
    // mmc: "in argument 1 of call to predicate `io.unsafe_set_io_state'/1:
    // mode error: variable `STATE_VARIABLE_IO_5' has instantiatedness
    // `ground', expected instantiatedness was `unique'."
    return Error(goal,
        "mode error: the trace goal must give back a unique io state, but " +
            Name(last) + " has inst " + InstText(map[last]));
  }
  return r;
}

// Negation as failure is unsound if a negated goal may constrain a
// solver variable, so a nonlocal of a negation or of a condition whose
// inst has an any part needs a purity promise around the goal (reference
// manual, "Solver types and negated contexts"). The goal's own errors come
// first, as in mmc, whose promise_pure pragma and impure declarations do
// not count; neither does an any_pred closure (see the register).
// mmc: "purity error: negation should be inside a promise_purity scope
// because non-local variable `X' has inst `any' and appears in the body."
std::optional<ProcedureChecker::Result> ProcedureChecker::AnyInNegatedContext(
    const Goal &goal, llvm::ArrayRef<VarId> vars, const InstMap &map,
    const char *context, const char *part) {
  if (promised_ > 0) {
    return std::nullopt;
  }
  for (VarId var : vars) {
    if (ops_.HasAny(map[var], TypeOf(var))) {
      return Error(goal,
          std::string{"purity error: the "} + context +
              " must be inside a promise_purity scope, because nonlocal " +
              Name(var) + " has inst any and appears in its " + part);
    }
  }
  return std::nullopt;
}

// The branches' insts of the goal's nonlocals merged into `map`. A
// variable whose insts have no merge, because it is free in some branches
// and bound in others, or a part of it is, is an error, reported at the
// goal run last, with a note at each branch reached, as in mmc; but not a
// variable that is free in some branch and not used after. Each such
// variable is reported, as in mmc, those after the first in notes.
ProcedureChecker::Result ProcedureChecker::Merge(const Goal &goal,
    const char *what, llvm::ArrayRef<InstMap> maps,
    llvm::ArrayRef<parser::CharBlock> branches, InstMap &map,
    const Live &live) {
  std::optional<Result> error;
  for (VarId var : form_->nonlocals[NumberOf(goal)]) {
    const Type *type{TypeOf(var)};
    const Inst *merged{insts_.NotReached()};
    for (const InstMap &m : maps) {
      merged = merged ? ops_.Merge(merged, m[var], type) : nullptr;
    }
    if (!merged) {
      std::vector<const Inst *> insts;
      for (const InstMap &m : maps) {
        insts.push_back(m[var]);
      }
      if (live[var] || llvm::none_of(insts, [&](const Inst *inst) {
            return ops_.IsFree(inst);
          })) {
        // It waits for that variable, as in mmc.
        Result r{Mismatch(what, Name(var), insts, branches, type, !error)};
        if (!error) {
          error = std::move(r);
          error->waits = {var};
        } else {
          error->waits.push_back(var);
          llvm::append_range(error->notes, r.notes);
        }
        continue;
      }
      merged = maps.front()[var];
    }
    map[var] = merged;
  }
  if (error) {
    return *error;
  }
  if (llvm::none_of(maps, [&](const InstMap &m) {
        return llvm::none_of(
            m, [&](const Inst *inst) { return ops_.IsNotReached(inst); });
      })) {
    map.assign(map.size(), insts_.NotReached());
  }
  return Ok();
}

// mmc: "mode mismatch in disjunction. The variable `X' is ground in some
// branches but not others. In this branch, `X' is ground. In this branch,
// `X' is free." With three or more branches, where it is free in those
// where it is not ground: "The variable `X' is ground in 2 out of 3
// branches. In this branch, `X' is free."
ProcedureChecker::Result ProcedureChecker::Mismatch(const char *what,
    const std::string &name, llvm::ArrayRef<const Inst *> insts,
    llvm::ArrayRef<parser::CharBlock> branches, const Type *type, bool first) {
  bool ground{llvm::any_of(
      insts, [&](const Inst *inst) { return ops_.IsGround(inst, type); })};
  std::string mismatch{name +
      (ground ? " is ground in some branches but not others"
              : " has insts in its branches that do not merge")};
  Result r{Outcome::Error, last_,
      InClause() + ": mode mismatch in the " + what + ": " + mismatch};
  if (!first) {
    // A variable after the first, in notes of the first's error.
    r.notes.emplace_back(last_, "and " + mismatch);
  }
  // Of three or more branches, counting those not reached, where it is
  // ground in all but one, and free in that one, only that one has a note,
  // as in mmc ("ground in 2 out of 3 branches"). A branch not reached
  // never has one.
  bool brief{insts.size() >= 3 &&
      llvm::count_if(insts, [&](const Inst *inst) {
        return !ops_.IsGround(inst, type);
      }) == 1 &&
      llvm::any_of(insts, [&](const Inst *inst) { return ops_.IsFree(inst); })};
  for (std::size_t i{0}; i < insts.size(); ++i) {
    if (!ops_.IsNotReached(insts[i]) &&
        (!brief || !ops_.IsGround(insts[i], type))) {
      r.notes.emplace_back(branches[i],
          "in this branch, " + name + " has inst " + InstText(insts[i]));
    }
  }
  return r;
}

// The insts of the variables a goal waits for, and how often each was put in a
// term free; mmc wakes a goal only when these change.
std::vector<const Inst *> ProcedureChecker::WaitSnapshot(
    const Goal &goal, const Result &error, const InstMap &map) {
  std::vector<const Inst *> insts;
  if (error.never) {
    return insts;
  }
  llvm::ArrayRef<VarId> vars{error.waits};
  if (vars.empty()) {
    vars = form_->nonlocals[NumberOf(goal)];
  }
  for (VarId var : vars) {
    insts.push_back(map[var]);
    insts.push_back(reinterpret_cast<const Inst *>(
        static_cast<std::uintptr_t>(touched_[var])));
    if (error.clobbers) {
      insts.push_back(reinterpret_cast<const Inst *>(
          static_cast<std::uintptr_t>(freed_[var])));
    }
  }
  return insts;
}

void ProcedureChecker::MarkUsedByOther(
    const Goal &goal, const Goal &other, Live &after) {
  if (NumberOf(other) != NumberOf(goal)) {
    for (VarId var : form_->nonlocals[NumberOf(other)]) {
      after[var] = true;
    }
  }
}

// Runs a goal if it can; its error if not.
ProcedureChecker::Result ProcedureChecker::RunWaitingGoal(
    const Goal &goal, ConjunctionRun &state) {
  // What the goals not run yet use is live after this one.
  Live after{state.live};
  for (std::size_t i{state.next}; i < state.goals.size(); ++i) {
    MarkUsedByOther(goal, state.goals[i], after);
  }
  for (const Waiting &w : state.waiting) {
    MarkUsedByOther(goal, w.goal, after);
  }
  for (const Goal &w : state.agenda) {
    MarkUsedByOther(goal, w, after);
  }
  InstMap trial{state.map};
  parser::CharBlock last{last_};
  std::size_t warnings{warnings_.size()};
  std::vector<unsigned> touched{touched_}, freed{freed_};
  unsigned unreachables{unreachables_};
  Result r{Check(goal, trial, after)};
  if (r.outcome != Outcome::Ok) {
    last_ = last;
    warnings_.resize(warnings);
    touched_ = std::move(touched);
    freed_ = std::move(freed);
    unreachables_ = unreachables;
    return r;
  }
  state.map = std::move(trial);
  state.order.push_back(goal);
  std::vector<VarId> &fresh{fresh_[NumberOf(goal)]};
  fresh.insert(fresh.begin(), state.fresh.begin(), state.fresh.end());
  state.fresh.clear();
  // After a goal that cannot succeed, nothing is reached, and every
  // goal's mode is right (Overton, 3.1.4).
  if (llvm::any_of(state.map,
          [&](const Inst *inst) { return ops_.IsNotReached(inst); })) {
    state.map.assign(state.map.size(), insts_.NotReached());
  }
  return r;
}

// Puts the waiting goals whose variables changed first on the agenda.
void ProcedureChecker::WakeChanged(ConjunctionRun &state) {
  std::vector<Waiting> still;
  std::vector<Goal> woken;
  for (Waiting &w : state.waiting) {
    if (WaitSnapshot(w.goal, w.error, state.map) == w.insts) {
      still.push_back(std::move(w));
    } else {
      woken.push_back(w.goal);
    }
  }
  state.waiting = std::move(still);
  state.agenda.insert(state.agenda.begin(), woken.begin(), woken.end());
}

// Lets a get_structure take a ground argument out of its field, which fails
// if that is unbound, and retries the waiting goals.
void ProcedureChecker::RetryWithGroundOutputs(ConjunctionRun &state) {
  state.groundOutputs = true;
  state.triedGroundOutputs = true;
  std::vector<Waiting> still;
  for (Waiting &w : state.waiting) {
    if (state.kept.count(NumberOf(w.goal))) {
      still.push_back(std::move(w));
    } else {
      state.agenda.push_back(w.goal);
    }
  }
  state.waiting = std::move(still);
}

// Whether a waiting goal waits only for variables that are its own, not
// among its nonlocals, so that no other goal can bind them.
bool ProcedureChecker::WaitsOnlyInside(const ConjunctionRun &state) {
  return llvm::any_of(state.waiting, [&](const Waiting &w) {
    llvm::ArrayRef<VarId> nonlocals{form_->nonlocals[NumberOf(w.goal)]};
    return !w.error.never && !w.error.waits.empty() &&
        llvm::none_of(w.error.waits,
            [&](VarId var) { return llvm::is_contained(nonlocals, var); });
  });
}

// Whether a waiting goal waits only for free variables that another waiting
// goal has but does not wait for, so that it would bind them.
bool ProcedureChecker::Consequence(
    const Waiting &w, const ConjunctionRun &state) {
  if (w.error.never || w.error.waits.empty()) {
    return false;
  }
  for (VarId var : w.error.waits) {
    if (!ops_.IsFree(state.map[var])) {
      return false;
    }
    bool bound{llvm::any_of(state.waiting, [&](const Waiting &other) {
      return &other != &w && !other.error.never &&
          !other.error.waits.empty() &&
          llvm::is_contained(form_->nonlocals[NumberOf(other.goal)], var) &&
          !llvm::is_contained(other.error.waits, var);
    })};
    if (!bound) {
      return false;
    }
  }
  return true;
}

// The first variable a goal waits for, or the greatest there is if none.
VarId ProcedureChecker::FirstWaitedVar(const Waiting &w) {
  llvm::ArrayRef<VarId> vars{w.error.waits};
  if (vars.empty() && !w.error.never) {
    vars = form_->nonlocals[NumberOf(w.goal)];
  }
  return vars.empty() ? std::numeric_limits<VarId>::max()
                      : *std::min_element(vars.begin(), vars.end());
}

// After a goal in which some insts were not reached, as in a branch, condition
// or negation that cannot succeed, every waiting goal is woken, as if each of
// its variables had changed, as in mmc: in the order of the first variable each
// waits for, those that wait for none last.
void ProcedureChecker::WakeAll(ConjunctionRun &state) {
  std::stable_sort(state.waiting.begin(), state.waiting.end(),
      [&](const Waiting &a, const Waiting &b) {
        return FirstWaitedVar(a) < FirstWaitedVar(b);
      });
  std::vector<Goal> woken;
  for (const Waiting &w : state.waiting) {
    woken.push_back(w.goal);
    if (w.error.never) {
      state.kept.insert(NumberOf(w.goal));
    }
  }
  state.waiting.clear();
  state.agenda.insert(state.agenda.begin(), woken.begin(), woken.end());
}

// The goals of a conjunction run in source order, except that one that
// would be a mode error waits. When a goal runs, the waiting goals whose
// variables it changed are woken: they run next, in the order they
// waited, before the other goals woken earlier, and one that still cannot
// run waits again, after the others (Overton, 3.4). If goals are left
// waiting, the error of the first is reported, as in mmc. No goal moves
// across an impure one (reference manual, "Impurity"): before it, the
// waiting goals run, with fresh variables if need be, as at the end, or
// they are the error; and while it waits, no later goal starts.
ProcedureChecker::Result ProcedureChecker::Conjunction(const Goal &conj,
    llvm::ArrayRef<Goal> goals, InstMap &map, const Live &live) {
  ConjunctionRun state{goals, live, map};
  if (conj != form_->body) {
    state.outside.insert(form_->nonlocals[NumberOf(conj)].begin(),
        form_->nonlocals[NumberOf(conj)].end());
  }
  // When no goal is left to run, the waiting goals are all retried once,
  // since goals that ran may have left their variables unused, as in mmc.
  bool progress{false};
  // The impure goal that waiting goals could not run before, if any.
  std::optional<Goal> barrierGoal;
  while (true) {
    Goal goal;
    // Head variables' unifications may wait past an impure goal.
    bool beforeImpure{state.next < goals.size() && IsImpure(goals[state.next])};
    bool blocking{llvm::any_of(state.waiting,
        [&](const Waiting &w) { return !HeadVarUnification(w.goal); })};
    bool impureWaits{llvm::any_of(
        state.waiting, [](const Waiting &w) { return IsImpure(w.goal); })};
    bool barrier{(beforeImpure && blocking) || impureWaits};
    if (!state.agenda.empty()) {
      goal = state.agenda.front();
      state.agenda.pop_front();
    } else if (state.next < goals.size() && !barrier) {
      goal = goals[state.next++];
    } else if (progress && !state.waiting.empty()) {
      progress = false;
      std::vector<Waiting> still;
      for (Waiting &w : state.waiting) {
        if (state.kept.count(NumberOf(w.goal))) {
          still.push_back(std::move(w));
        } else {
          state.agenda.push_back(w.goal);
        }
      }
      state.waiting = std::move(still);
      continue;
    } else if (!state.triedGroundOutputs && WaitsOnlyInside(state)) {
      // A goal that waits only for variables of its own, as a condition's
      // get_structure for a ground element, which no goal of this
      // conjunction can bind and a fresh variable cannot help, takes its
      // ground outputs before a variable is made fresh: else the fresh
      // variable would be one that the goal could have bound, as the
      // output EH in `( if LH = [X | EH0] then EH = EH0 else ... )`, making
      // the goal's assignment of it a binding, which can fail.
      RetryWithGroundOutputs(state);
      continue;
    } else if (std::optional<VarId> var{FreshVariable(state)}) {
      // No goal can run: a variable of an open type that one waits for
      // becomes a fresh unbound variable, and the goals that wait for it
      // are woken (design document, "Open terms", Checking rules).
      map[*var] = insts_.Any();
      state.fresh.push_back(*var);
      ++touched_[*var];
      WakeChanged(state);
      continue;
    } else if (!state.triedGroundOutputs && !state.waiting.empty()) {
      // Still none: a get_structure may take a ground argument out of its
      // field, which fails if that is unbound.
      RetryWithGroundOutputs(state);
      continue;
    } else {
      if (barrier && state.next < goals.size() && IsImpure(goals[state.next])) {
        barrierGoal = goals[state.next];
      }
      break;
    }
    unsigned unreachables{unreachables_};
    bool groundOutputs{groundOutputs_};
    groundOutputs_ = state.groundOutputs;
    Result r{RunWaitingGoal(goal, state)};
    groundOutputs_ = groundOutputs;
    if (r.outcome == Outcome::Unsupported) {
      return r;
    }
    if (r.outcome == Outcome::Error) {
      std::vector<const Inst *> insts{WaitSnapshot(goal, r, map)};
      state.waiting.push_back({goal, std::move(insts), std::move(r)});
      continue;
    }
    progress = true;
    state.groundOutputs = false;
    state.triedGroundOutputs = false;
    // A goal that would clobber a variable this one used may now find it
    // not used again, as in mmc, even if its inst is the same.
    for (VarId var : form_->nonlocals[NumberOf(goal)]) {
      ++freed_[var];
    }
    // After a goal that cannot succeed, the others are not checked, and
    // the goal is the last run, as in mmc.
    if (!map.empty() && ops_.IsNotReached(map.front())) {
      state.waiting.clear();
      break;
    }
    if (unreachables_ != unreachables) {
      WakeAll(state);
    } else {
      WakeChanged(state);
    }
  }
  if (!state.waiting.empty()) {
    // A head unification waits until the goals do, but its error is
    // reported only if no other goal waits, as in mmc, a single clause's
    // too.
    // Nor is a goal's that waits only for free variables that another
    // waiting goal would bind, one that has them but does not wait for
    // them: its error follows from the other's, as io.nl's of a free !IO
    // after an io.write of a term with holes, which waited again behind it
    // when the term was bound.
    auto reportable{[&](const Waiting &w) {
      const auto *unify{std::get_if<const Unify *>(&w.goal)};
      return !unify || (!heads_.count(*unify) && !headTerms_.count(*unify));
    }};
    auto first{llvm::find_if(state.waiting, [&](const Waiting &w) {
      return reportable(w) && !Consequence(w, state);
    })};
    if (first == state.waiting.end()) {
      first = llvm::find_if(state.waiting, reportable);
    }
    Result r{
        (first != state.waiting.end() ? *first : state.waiting.front()).error};
    if (barrierGoal) {
      // mmc: "The goal could not be reordered, because it was followed by
      // an impure goal. This is the location of the impure goal."
      r.notes.emplace_back(Source(TokensOf(*barrierGoal)),
          "the goal could not be reordered, because it was followed by this "
          "impure goal");
    }
    // The conjunction, as a goal of another, waits for what any of its
    // goals waits for.
    std::vector<VarId> waits;
    for (const Waiting &w : state.waiting) {
      llvm::ArrayRef<VarId> vars{w.error.waits};
      if (w.error.never) {
        continue;
      }
      if (vars.empty()) {
        vars = form_->nonlocals[NumberOf(w.goal)];
      }
      for (VarId var : vars) {
        if (!llvm::is_contained(waits, var)) {
          waits.push_back(var);
        }
      }
    }
    r.waits = std::move(waits);
    r.never = llvm::all_of(
        state.waiting, [](const Waiting &w) { return w.error.never; });
    return r;
  }
  goals_[NumberOf(conj)].order =
      result_.arena_.SaveArray(llvm::ArrayRef<Goal>{state.order});
  return Ok();
}

ProcedureChecker::Result ProcedureChecker::CheckVarUnify(
    const Unify &unify, const Goal &goal, InstMap &map, const Live &live) {
  VarId x{unify.left}, y{unify.var};
  const Type *type{TypeOf(x)};
  const Inst *a{map[x]}, *b{map[y]};
  GoalModes &modes{goals_[unify.number]};
  modes.head = heads_.count(&unify);
  bool xFree{ops_.IsFree(a)}, yFree{ops_.IsFree(b)};
  if (xFree && yFree) {
    // Two free variables may be aliased only if one is not used again.
    // mmc: "mode error in unification of `X' and `Y'. Variable `X' has
    // instantiatedness `free', variable `Y' has instantiatedness `free'."
    if (live[x] && live[y]) {
      return Error(goal,
          "mode error in the unification of " + Name(x) + " and " + Name(y) +
              ", which are both free",
          {x, y});
    }
    modes.unify = UnifyKind::Assign;
    modes.assigned = live[x] ? x : y;
    modes.dead = true;
    // That wakes the goals that wait for either, which may now find it
    // not used again, as in mmc.
    ++touched_[x];
    ++touched_[y];
    return Ok();
  }
  if (xFree || yFree) {
    VarId to{xFree ? x : y}, from{xFree ? y : x};
    // A term with free parts would alias them, unless one side is not
    // used again. mmc: "mode error in unification of `V13' and `V1'.
    // Variable `V13' has instantiatedness `free', variable `V1' has
    // instantiatedness `unique('[|]'(free, free))'."
    if (live[x] && live[y] && ops_.HasFree(map[from], type)) {
      return Error(goal,
          "mode error in the unification of " + Name(x) + " and " + Name(y) +
              ": " + Name(x) + " has inst " + InstText(a) + ", and " +
              Name(y) + " has inst " + InstText(b),
          {x, y});
    }
    // Both stay; a value used by both is shared, as one assigned to a
    // variable not used again is not, since mmc deletes the assignment. A
    // head variable given to its argument is not used again either, but
    // through the argument, if sharing would lose its uniqueness, as with
    // `ui`: its final inst is then the argument's (renamed_). mmc keeps
    // them apart, so a multi-clause predicate's `ui` argument is ground in
    // its clauses ("Unique-input modes", in the register).
    const Inst *shared{insts_.Share(map[from])};
    bool renames{modes.head && from == x && !renamed_.count(x) &&
        !options_.mmcUniqueness && !ops_.Matches(shared, map[from], type)};
    if (renames) {
      renamed_[x] = y;
    }
    const Inst *value{live[from] && live[to] && !renames ? shared : map[from]};
    map[to] = value;
    map[from] = value;
    modes.unify = UnifyKind::Assign;
    modes.assigned = to;
    modes.dead = !live[to];
    return Ok();
  }
  if (type && type->kind == TypeKind::HigherOrder) {
    return HigherOrderUnification(goal, x, Name(y));
  }
  const Inst *unified{ops_.Unify(a, b, type)};
  if (!unified || (ops_.HasFree(a, type) && ops_.HasFree(b, type))) {
    return Error(goal,
        "mode error in the unification of " + Name(x) + " and " + Name(y) +
            ": " + Name(x) + " has inst " + InstText(a) + ", and " + Name(y) +
            " has inst " + InstText(b),
        {x, y});
  }
  if (ops_.IsNotReached(unified) && !ops_.IsNotReached(a) &&
      !ops_.IsNotReached(b)) {
    // mmc: "warning: unification of `X' and `Y' cannot succeed".
    modes.fails = true;
    warnings_.emplace_back(Source(unify.tokens),
        "the unification of " + Name(x) + " and " + Name(y) +
            " cannot succeed: " + Name(x) + " has inst " + InstText(a) +
            ", and " + Name(y) + " has inst " + InstText(b));
  }
  // Two references used after are shared (Overton, definition 3.2.19),
  // and an open term always is.
  if ((live[x] && live[y]) || MentionsOpen(type)) {
    unified = insts_.Share(unified);
  }
  map[x] = unified;
  map[y] = unified;
  // Of a type with open terms in it, a full unification; of a solver type,
  // a test, as before.
  modes.unify = MentionsOpen(type) && (ops_.HasAny(a, type) || ops_.HasAny(b, type))
      ? UnifyKind::Unify
      : UnifyKind::Test;
  return Ok();
}

// Whether a variable can be made a fresh unbound variable: whether it has
// an open type, or is closed(T), which is a variable or a box inside an open
// term (design document, "Open terms as built").
bool ProcedureChecker::CanBeFresh(VarId var) const {
  return types_.types().IsOpenOrClosed(TypeOf(var));
}

// Whether a type has open(_) or closed(_) in it.
bool ProcedureChecker::MentionsOpen(const Type *type) const {
  return types_.types().MentionsOpen(type);
}

// X = f(Y1, ..., Yn) with X `any`, of an open type: the WAM's get_structure
// (design document, "Open terms", Operations). If X is an unbound variable,
// it is bound to a new cell, whose free arguments become fresh variables;
// if it is bound to f, the free arguments are assigned its fields and the
// others unified with them. A free argument is then `any`, unless its type
// is ground: closed(T)'s own argument, which is ground, or a ground value
// that the open twin of a constructor takes where it has an open one,
// which must be ground for the unification to succeed. Either can fail: an
// unbound X has no ground value to give it, and closed(T) may be unbound
// inside an open term. X is then bound to f, with its arguments' insts.
//
// Such an argument waits for a goal of the conjunction to bind it, and is
// taken out of the field only when no goal can run otherwise. So in
// X = [1 | _] the 1 is constructed first, and unified with X's head, which
// binds it if it is unbound, rather than taken out of the head and tested.
//
// X may also be bound already, with a part that is not ground where the
// argument's type is, as A in `L = [A, A, _], L = [9 | _]`: the same, but
// X is known to have the functor when `known` says so.
ProcedureChecker::Result ProcedureChecker::GetStructure(const Unify &unify,
    const Goal &goal, const InstFunctor &functor, bool known, bool closed,
    InstMap &map, const Live &live) {
  GoalModes &modes{goals_[unify.number]};
  // The type whose constructors X may have: T for open(T).
  const Type *type{TypeOf(unify.left)};
  if (type->constructor == types_.types().open()) {
    type = type->arguments.front();
  }
  const std::vector<ConstructorTypes> *constructors{
      ops_.ConstructorsOf(type)};
  modes.canFail = !known && (!constructors || constructors->size() != 1);
  if (!groundOutputs_) {
    for (VarId var : unify.arguments) {
      if (ops_.IsFree(map[var]) && (closed || !CanBeFresh(var))) {
        return Error(goal,
            "mode error in the unification of " + Name(unify.left) + " and " +
                TermText(*form_, unify) + ": " + Name(var) +
                " is free and of a ground type",
            {var});
      }
    }
  }
  std::vector<const Inst *> after;
  for (VarId var : unify.arguments) {
    const Inst *inst{map[var]};
    if (ops_.IsFree(inst)) {
      bool open{CanBeFresh(var) && !closed};
      modes.canFail |= !open;
      inst = open ? insts_.Any() : insts_.Ground();
    } else {
      modes.canFail = true;
    }
    map[var] = live[var] ? insts_.Share(inst) : inst;
    // An open term is shared, and so is all of it.
    after.push_back(insts_.Share(map[var]));
    ++touched_[var];
  }
  map[unify.left] = insts_.Bound(Uniqueness::Shared, {{functor, after}});
  modes.unify = UnifyKind::GetStructure;
  modes.functor = functor;
  last_ = Start(unify.tokens);
  return Ok();
}

// When no goal of a conjunction can run, the variable to make a fresh
// unbound variable: a free one of an open type that a waiting goal waits
// for, the first goal's first, and one that no waiting construction would
// make if it can, so that a hole is the variable rather than the term
// around it (design document, "Open terms", Checking rules). A variable a
// waiting assignment aliases to one that is made is made too, as L in
// `L : dl = [1 | D] - D`, whose annotation is an assignment of the term's
// variable: made a hole, L would make each cell a get_structure, which
// can fail. Not one that the conjunction around this one has
// (ConjunctionRun::outside), or that a waiting assignment aliases to one,
// which would make that one a hole too: the goal then waits, and the
// conjunction around chooses. Two waiting constructions of one variable with
// one constructor, as `L1 - L2 = [1 | D] - D` makes, are a construction and
// a deconstruction: the one with fewer arguments that others make takes the
// other's values apart once it runs, so its arguments are avoided too, and
// D, not L1, is the hole.
std::optional<VarId> ProcedureChecker::FreshVariable(
    const ConjunctionRun &state) {
  std::set<VarId> made;
  std::vector<std::pair<VarId, VarId>> aliases;
  std::map<VarId, std::vector<const Unify *>> constructions;
  for (const Waiting &w : state.waiting) {
    if (const auto *unify{std::get_if<const Unify *>(&w.goal)}) {
      if ((*unify)->isVar) {
        aliases.emplace_back((*unify)->left, (*unify)->var);
      } else {
        made.insert((*unify)->left);
        constructions[(*unify)->left].push_back(*unify);
      }
    }
  }
  std::set<VarId> outside{state.outside};
  for (bool grew{true}; grew;) {
    grew = false;
    for (auto [x, y] : aliases) {
      if (made.count(x) != made.count(y)) {
        made.insert(x);
        made.insert(y);
        grew = true;
      }
      if (outside.count(x) != outside.count(y)) {
        outside.insert(x);
        outside.insert(y);
        grew = true;
      }
    }
  }
  std::set<VarId> deconstructed;
  for (const auto &[left, unifies] : constructions) {
    if (unifies.size() < 2) {
      continue;
    }
    auto madeArguments{[&](const Unify *u) {
      return llvm::count_if(
          u->arguments, [&](VarId var) { return made.count(var) > 0; });
    }};
    long most{0};
    for (const Unify *u : unifies) {
      most = std::max<long>(most, madeArguments(u));
    }
    const Symbol *symbol{clause_->symbols[unifies.front()->number]};
    for (const Unify *u : unifies) {
      if (symbol && clause_->symbols[u->number] == symbol &&
          u->arguments.size() == unifies.front()->arguments.size() &&
          madeArguments(u) < most) {
        deconstructed.insert(u->arguments.begin(), u->arguments.end());
      }
    }
  }
  for (bool avoid : {true, false}) {
    for (const Waiting &w : state.waiting) {
      if (w.error.never) {
        continue;
      }
      llvm::ArrayRef<VarId> vars{w.error.waits};
      if (vars.empty()) {
        vars = form_->nonlocals[NumberOf(w.goal)];
      }
      for (VarId var : vars) {
        if (ops_.IsFree(state.map[var]) && CanBeFresh(var) &&
            !outside.count(var) &&
            !(avoid && (made.count(var) || deconstructed.count(var)))) {
          return var;
        }
      }
    }
  }
  return std::nullopt;
}

ProcedureChecker::Result ProcedureChecker::CheckUnify(
    const Unify &unify, const Goal &goal, InstMap &map, const Live &live) {
  Result r{unify.isVar ? CheckVarUnify(unify, goal, map, live) : Ok()};
  if (unify.isVar) {
    if (r.outcome == Outcome::Ok) {
      last_ = Start(unify.tokens);
    }
    return r;
  }
  GoalModes &modes{goals_[unify.number]};
  VarId x{unify.left};
  const Type *type{TypeOf(x)};
  InstFunctor functor{{}, {}, static_cast<unsigned>(unify.arguments.size()),
      false};
  const Symbol *symbol{clause_->symbols[unify.number]};
  switch (unify.functor.kind) {
  case FunctorKind::Lambda:
    r = CheckLambda(unify, goal, map, live);
    modes.dead = !live[x];
    return r;
  case FunctorKind::Coerce:
    return CheckCoerce(unify, goal, map, live);
  case FunctorKind::Literal:
    functor.name = unify.functor.literal->text;
    functor.literal = true;
    break;
  case FunctorKind::ImplementationLiteral:
    functor.name = unify.functor.implementation->name;
    functor.literal = true;
    break;
  case FunctorKind::Tuple:
    functor.name = "{}";
    // Or a constructor {}, if that is what the type checker chose.
    if (symbol) {
      functor.module = symbol->module;
    }
    break;
  default:
    if (!symbol) {
      // A character constant.
      functor.name = unify.functor.name->name;
      break;
    }
    if ((symbol->kind == SymbolKind::Function &&
            unify.arguments.size() < symbol->arity) ||
        (symbol->kind == SymbolKind::Predicate &&
            unify.arguments.size() <= symbol->arity)) {
      r = CheckClosure(unify, goal, *symbol, map);
      modes.dead = !live[x];
      return r;
    }
    if (symbol->kind == SymbolKind::Function ||
        symbol->kind == SymbolKind::Field ||
        symbol->kind == SymbolKind::FieldUpdate) {
      if (symbol->arity != unify.arguments.size()) {
        return Unsupported(Unchecked::FieldClosure);
      }
      std::vector<VarId> arguments{
          unify.arguments.begin(), unify.arguments.end()};
      arguments.push_back(x);
      std::vector<const Inst *> before;
      for (VarId var : arguments) {
        before.push_back(map[var]);
      }
      r = CheckCall(goal, *symbol, arguments, true, map, modes, live);
      if (r.outcome == Outcome::Ok) {
        if (symbol->kind != SymbolKind::Function && !modes.implied) {
          FieldInsts(*symbol, arguments, before, map, live);
        }
        modes.unify = UnifyKind::Call;
        last_ = Start(unify.tokens);
      }
      return r;
    }
    if (symbol->kind != SymbolKind::Constructor ||
        symbol->arity != unify.arguments.size()) {
      return Unsupported(Unchecked::TypeErrors);
    }
    functor.module = symbol->module;
    functor.name = symbol->name;
    break;
  }
  std::vector<const Inst *> arguments;
  for (VarId var : unify.arguments) {
    arguments.push_back(map[var]);
  }
  const Inst *a{map[x]};
  bool closed{symbol && symbol->kind == SymbolKind::Constructor &&
      types_.types().closed() &&
      symbol->owner == types_.types().closed()};
  if (!ops_.IsFree(a) && a->kind == InstKind::Any && type &&
      (CanBeFresh(x) || closed)) {
    return GetStructure(unify, goal, functor, false, closed, map, live);
  }
  if (ops_.IsFree(a) && closed && !unify.arguments.empty() &&
      !ops_.IsGround(arguments.front(), TypeOf(unify.arguments.front()))) {
    // closed(T) holds a ground value (design document, "Open terms as built").
    VarId var{unify.arguments.front()};
    return Error(goal,
        "mode error in the unification of " + Name(x) + " and " +
            TermText(*form_, unify) + ": closed(T) holds a ground value, but " +
            Name(var) + " has inst " + InstText(arguments.front()),
        {var});
  }
  if (ops_.IsFree(a) && symbol && symbol->kind == SymbolKind::Constructor) {
    // An argument whose type declares a higher-order inst must have it
    // (reference manual, "Combined higher-order types and insts"); a free
    // one waits until it is bound. mmc: "mode error in unification of
    // `HeadVar__1' and `bad.job(V_2)'".
    for (std::size_t i{0}; i < unify.arguments.size(); ++i) {
      const Inst *declared{declarations_.DeclaredInst(*symbol, i)};
      VarId var{unify.arguments[i]};
      if (declared && !ops_.Matches(arguments[i], declared, TypeOf(var))) {
        return Error(goal,
            "mode error in the unification of " + Name(x) + " and " +
                TermText(*form_, unify) + ": " + Name(var) + " has inst " +
                InstText(arguments[i]) + ", but the type of argument " +
                std::to_string(i + 1) + " of " + symbol->name.str() +
                " declares inst " + InstText(declared),
            {var});
      }
    }
  }
  if (ops_.IsFree(a)) {
    // A construction. An argument with free parts that is used again
    // would be aliased to the new term's, which mode analysis does not
    // follow, so it waits, unless the term is not used again, as in mmc.
    // A free argument of an open type that is used again waits even then:
    // made a hole here, it would make the goal that constructs it a
    // get_structure, which can fail (FreshVariable).
    // The term's copy of an argument used again is shared, and so are the
    // copies of an argument that the term has more than one of, as in mmc.
    // If the term is used again too, the argument is then shared as well,
    // since the two are one value; mmc keeps the argument's inst
    // (-fmmc-uniqueness), so that a destructive update of it changes the
    // term.
    std::vector<const Inst *> shared;
    std::vector<VarId> waits;
    for (std::size_t i{0}; i < unify.arguments.size(); ++i) {
      VarId var{unify.arguments[i]};
      if (ops_.HasFree(arguments[i], TypeOf(var)) && live[var] &&
          (live[x] || (ops_.IsFree(arguments[i]) && CanBeFresh(var)))) {
        waits.push_back(var);
      }
      bool repeated{llvm::count(unify.arguments, var) > 1};
      shared.push_back(live[var] || repeated ? insts_.Share(arguments[i])
                                             : arguments[i]);
    }
    const Inst *term{insts_.Bound(Uniqueness::Unique, {{functor, shared}})};
    if (!waits.empty()) {
      // Binding X would make it a deconstruction instead.
      waits.push_back(x);
      // mmc: "mode error in unification of `L' and `list.[H | V_6]'.
      // Variable `L' has instantiatedness `free', term `list.[H | V_6]'
      // has instantiatedness `named inst list.'[|]'(free, unique([]))'."
      return Error(goal,
          "mode error in the unification of " + Name(x) + " and " +
              TermText(*form_, unify) + ": " + Name(x) + " has inst " +
              InstText(a) + ", and " + TermText(*form_, unify) +
              " has inst " + InstText(term),
          std::move(waits));
    }
    // A free argument of an open type, not used again, is a hole: a fresh
    // unbound variable, made before the construction (design document, "Open
    // terms as built").
    bool holes{false};
    for (std::size_t i{0}; i < unify.arguments.size(); ++i) {
      VarId var{unify.arguments[i]};
      if (ops_.IsFree(arguments[i]) && CanBeFresh(var)) {
        if (!llvm::is_contained(fresh_[unify.number], var)) {
          fresh_[unify.number].push_back(var);
        }
        arguments[i] = insts_.Any();
        shared[i] = insts_.Any();
        map[var] = insts_.Any();
        holes = true;
      }
    }
    if (holes) {
      term = insts_.Bound(Uniqueness::Unique, {{functor, shared}});
    }
    // An open term is never unique, as the trail may refer to its cells
    // (design document, "Open terms", Checking rules).
    if (CanBeFresh(x)) {
      term = insts_.Share(term);
    }
    for (std::size_t i{0}; i < unify.arguments.size(); ++i) {
      // An argument is now part of the term, which wakes the goals that
      // wait for it, though its inst is the same, as in mmc.
      ++touched_[unify.arguments[i]];
    }
    map[x] = term;
    if (!options_.mmcUniqueness && live[x]) {
      for (VarId var : unify.arguments) {
        if (live[var]) {
          map[var] = insts_.Share(map[var]);
        }
      }
    }
    modes.unify = UnifyKind::Construct;
    modes.functor = functor;
    modes.dead = !live[x];
    last_ = Start(unify.tokens);
    return Ok();
  }
  // X bound, with a part that is not ground where the argument's type is:
  // the part may be an unbound variable, which a bound argument binds and
  // which cannot give a free one a ground value. That is get_structure, not
  // a test of the part's word.
  if (type && CanBeFresh(x) && a->kind == InstKind::Bound) {
    if (std::optional<std::vector<const Inst *>> parts{
            ops_.Arguments(a, functor, type)}) {
      for (std::size_t i{0}; i < parts->size(); ++i) {
        VarId var{unify.arguments[i]};
        if (!CanBeFresh(var) && !ops_.IsGround((*parts)[i], TypeOf(var))) {
          bool known{a->functors.size() == 1 &&
              a->functors.front().functor.name == functor.name &&
              a->functors.front().functor.arity == functor.arity};
          return GetStructure(unify, goal, functor, known, closed, map, live);
        }
      }
    }
  }
  // A deconstruction, or a test if the arguments are bound too. X keeps
  // its uniqueness; a part that both X and its variable use after is
  // shared (Overton, definition 3.2.20).
  const Inst *term{insts_.Bound(Uniqueness::Unique, {{functor, arguments}})};
  const Inst *unified{ops_.Unify(a, term, type)};
  std::optional<std::vector<const Inst *>> parts;
  if (unified) {
    parts = ops_.Arguments(unified, functor, type);
  }
  std::optional<std::vector<const Inst *>> before{
      ops_.Arguments(a, functor, type)};
  bool error{!unified};
  std::vector<VarId> waits;
  for (std::size_t i{0}; before && i < arguments.size(); ++i) {
    // Free in both is an alias of two free variables.
    if (ops_.IsFree((*before)[i]) && ops_.IsFree(arguments[i]) &&
        live[unify.arguments[i]] && live[x]) {
      error = true;
      waits.push_back(unify.arguments[i]);
    }
  }
  // Binding X's arguments, or X, can make it run.
  waits.push_back(x);
  if (error) {
    return Error(goal,
        "mode error in the unification of " + Name(x) + " and " +
            TermText(*form_, unify) + ": " + Name(x) + " has inst " +
            InstText(a) + ", and " + TermText(*form_, unify) + " has inst " +
            InstText(term),
        std::move(waits));
  }
  // An argument bound where X's is too is a test of the two, below, which
  // for a higher-order type is a unification of higher-order terms, as
  // in `[F] = [G]`. mmc: "in list element #0: In unification of `G' with
  // `V_34': mode error: attempt at higher-order unification."
  for (std::size_t i{0}; before && i < arguments.size(); ++i) {
    VarId var{unify.arguments[i]};
    const Type *argumentType{TypeOf(var)};
    if (argumentType && argumentType->kind == TypeKind::HigherOrder &&
        !ops_.IsFree(arguments[i]) && !ops_.IsFree((*before)[i])) {
      return HigherOrderUnification(
          goal, var, "argument " + std::to_string(i + 1) + " of " + Name(x));
    }
  }
  if (ops_.IsNotReached(unified) && !ops_.IsNotReached(a)) {
    // mmc: "warning: unification of `V3' and m.c cannot succeed. `V3' has
    // instantiatedness `unique(a)'."
    modes.fails = true;
    warnings_.emplace_back(Source(unify.tokens),
        "the unification of " + Name(x) + " and " + TermText(*form_, unify) +
            " cannot succeed: " + Name(x) + " has inst " + InstText(a));
  }
  bool test{true}, sharing{false};
  for (std::size_t i{0}; i < unify.arguments.size(); ++i) {
    VarId var{unify.arguments[i]};
    test &= !ops_.IsFree(arguments[i]);
    if (parts && live[x] && live[var]) {
      const Inst *part{insts_.Share((*parts)[i])};
      sharing |= part != (*parts)[i];
      (*parts)[i] = part;
    }
    map[var] = parts ? Declared(symbol, i, (*parts)[i]) : insts_.NotReached();
  }
  // An argument bound where X's is too is tested against a fresh variable
  // for X's, as in mmc, so X learns only the functor there, not the
  // argument's inst: after `M = 1, S = c(M)`, S is still `c(ground)`.
  const Inst *learned{unified};
  if (parts && before && !ops_.IsNotReached(unified)) {
    std::vector<const Inst *> known{arguments};
    bool fresh{false};
    for (std::size_t i{0}; i < known.size() && i < before->size(); ++i) {
      if (!ops_.IsFree(known[i]) && !ops_.IsFree((*before)[i])) {
        known[i] = insts_.Free();
        fresh = true;
      }
    }
    if (fresh) {
      if (const Inst *narrowed{ops_.Unify(
              a, insts_.Bound(Uniqueness::Unique, {{functor, known}}), type)}) {
        learned = narrowed;
      }
    }
  }
  if (sharing) {
    std::optional<std::vector<const Inst *>> own{
        ops_.Arguments(learned, functor, type)};
    for (std::size_t i{0}; own && i < own->size(); ++i) {
      if (live[x] && live[unify.arguments[i]]) {
        (*own)[i] = insts_.Share((*own)[i]);
      }
    }
    if (const Inst *shared{own ? ops_.Unify(learned,
                                     insts_.Bound(Uniqueness::Unique,
                                         {{functor, *own}}),
                                     type)
                               : nullptr}) {
      learned = shared;
    }
  }
  map[x] = learned;
  modes.unify = test ? UnifyKind::Test : UnifyKind::Deconstruct;
  modes.functor = functor;
  last_ = Start(unify.tokens);
  return Ok();
}

// A ground argument extracted from a term, of a type that declares a
// higher-order inst, has that inst (reference manual, "Combined
// higher-order types and insts").
const Inst *ProcedureChecker::Declared(
    const Symbol *constructor, std::size_t argument, const Inst *inst) {
  if (!constructor ||
      (constructor->kind != SymbolKind::Constructor &&
          constructor->kind != SymbolKind::Field) ||
      ops_.Plain(inst)->kind != InstKind::Ground) {
    return inst;
  }
  const Inst *declared{declarations_.DeclaredInst(*constructor, argument)};
  return declared ? declared : inst;
}

// A field access is a deconstruction of the term by the field's constructor
// and an assignment of the field's argument, and an update a construction
// from the term's other arguments and the value too (reference manual,
// "Field access functions"), so they keep uniqueness as those do: the
// result of an access is the field's part of the term's inst, and of an
// update a unique term of the term's other parts and the value's inst. A
// part that the term and the result both have, the term being used after,
// is shared in both (Overton, definition 3.2.20), and so is the value if it
// is used after; as for a construction, mmc keeps its inst
// (-fmmc-uniqueness).
void ProcedureChecker::FieldInsts(const Symbol &symbol,
    llvm::ArrayRef<VarId> arguments, llvm::ArrayRef<const Inst *> before,
    InstMap &map, const Live &live) {
  const auto *constructor{
      std::get<const parser::Constructor *>(symbol.declaration)};
  llvm::StringRef label{symbol.name};
  bool update{symbol.kind == SymbolKind::FieldUpdate};
  if (update) {
    label.consume_back(" :=");
  }
  unsigned arity{static_cast<unsigned>(constructor->arguments.size())};
  unsigned index{0};
  while (!constructor->arguments[index]->field ||
      constructor->arguments[index]->field->name != label) {
    ++index;
  }
  InstFunctor functor{symbol.module, constructor->name->name, arity, false};
  VarId term{arguments.front()}, result{arguments.back()};
  const Type *type{TypeOf(term)};
  const Inst *unified{ops_.Unify(before.front(),
      insts_.Bound(Uniqueness::Unique,
          {{functor, std::vector<const Inst *>(arity, insts_.Free())}}),
      type)};
  std::optional<std::vector<const Inst *>> parts;
  if (unified) {
    parts = ops_.Arguments(unified, functor, type);
  }
  if (!parts || ops_.IsNotReached(unified)) {
    return;
  }
  // What the term and the result share.
  std::vector<bool> shared(arity, false);
  if (live[term]) {
    if (update) {
      shared.assign(arity, true);
      shared[index] = false;
    } else {
      shared[index] = live[result];
    }
  }
  std::vector<const Inst *> kept{*parts};
  for (unsigned i{0}; i < arity; ++i) {
    if (shared[i]) {
      kept[i] = insts_.Share(kept[i]);
    }
  }
  if (const Inst *learned{ops_.Unify(unified,
          insts_.Bound(Uniqueness::Unique, {{functor, kept}}), type)}) {
    map[term] = learned;
  }
  if (!update) {
    map[result] = Declared(&symbol, index, kept[index]);
    return;
  }
  VarId value{arguments[1]};
  std::vector<const Inst *> fields{kept};
  fields[index] = live[value] ? insts_.Share(before[1]) : before[1];
  map[result] = insts_.Bound(Uniqueness::Unique, {{functor, fields}});
  map[value] = !options_.mmcUniqueness && live[result] && live[value]
      ? insts_.Share(before[1])
      : before[1];
}

llvm::ArrayRef<const Procedure *> ProcedureChecker::ProceduresFor(
    const Symbol &symbol) {
  if (symbol.kind != SymbolKind::Field &&
      symbol.kind != SymbolKind::FieldUpdate) {
    return result_.ProceduresOf(symbol);
  }
  // A field's function is in(Term) = out, and its update function
  // in(Term), in(Value) = out (reference manual, "Field access
  // functions"). Each fails if the term's constructor is not the field's,
  // so it is semidet when the type has others.
  const Procedure *&procedure{fields_[&symbol]};
  if (!procedure) {
    const auto *type{
        std::get_if<const parser::DuTypeDefn *>(&symbol.owner->declaration)};
    parser::Determinism determinism{type && (*type)->constructors.size() == 1
            ? parser::Determinism::Det
            : parser::Determinism::Semidet};
    ArgMode in{insts_.Ground(), insts_.Ground()},
        out{insts_.Free(), insts_.Ground()};
    std::vector<ArgMode> modes{in};
    if (symbol.kind == SymbolKind::FieldUpdate) {
      modes.push_back(in);
    }
    modes.push_back(out);
    procedure = &result_.imported_.emplace_back(Procedure{&symbol, 0,
        result_.arena_.SaveArray(llvm::ArrayRef<ArgMode>{modes}),
        determinism, {}});
    result_.bySymbol_[&symbol].push_back(procedure);
  }
  return result_.ProceduresOf(symbol);
}

// A call runs the procedure of its callee whose initial insts the
// arguments' insts match; of several, the one whose initial insts match
// those of the others (Overton, 3.3.3).
// Whether each argument's initial inst in `p` matches that in `q`.
bool ProcedureChecker::MoreSpecific(
    const Procedure &p, const Procedure &q, llvm::ArrayRef<VarId> arguments) {
  for (std::size_t i{0}; i < arguments.size(); ++i) {
    if (!ops_.Matches(
            p.modes[i].initial, q.modes[i].initial, TypeOf(arguments[i]))) {
      return false;
    }
  }
  return true;
}

// How an error names argument i of a call to `what`, of which there are
// `count`.
static std::string CallArgumentText(
    std::size_t i, bool function, std::size_t count, const std::string &what) {
  bool result{function && i + 1 == count};
  return (result ? std::string{"the result"}
                 : "argument " + std::to_string(i + 1)) +
      " of the call to " + what;
}

ProcedureChecker::Result ProcedureChecker::CheckCall(const Goal &goal,
    const Symbol &callee, llvm::ArrayRef<VarId> arguments, bool function,
    InstMap &map, GoalModes &modes, const Live &live) {
  bool inferable{result_.inferable_.count(&callee) > 0};
  if (inferable &&
      llvm::any_of(arguments, [&](VarId var) { return ops_.IsNotReached(map[var]); })) {
    // Unreachable: no procedure is made for it.
    return Ok();
  }
  if (const TranslatedLoop *loop{LoopOf(callee)}) {
    // A shared variable of a loop must be bound before it (design
    // document, "Loops", Variables).
    for (unsigned i : loop->shared) {
      if (i < arguments.size() && ops_.IsFree(map[arguments[i]])) {
        VarId var{arguments[i]};
        return Error(goal,
            Name(var) + " is shared by the iterations of the loop at line " +
                std::to_string(loop->line) +
                ", since it occurs around it, so it must be bound before " +
                "the loop; to give a value out of a loop, use fromto(First, " +
                "In, Out, " + Name(var) + ") or a state variable",
            {var});
      }
    }
  }
  llvm::ArrayRef<const Procedure *> procedures{ProceduresFor(callee)};
  if (procedures.empty() && !inferable) {
    // Its missing mode declaration was reported.
    return Unsupported(Unchecked::InferredModes);
  }
  // Each procedure's modes with its inst parameters bound by the
  // arguments (Overton, figure 4.3).
  std::map<const Procedure *, std::vector<ArgMode>> instantiated;
  for (const Procedure *procedure : procedures) {
    instantiated[procedure] = Instantiate(procedure->modes, arguments, map);
  }
  std::vector<const Procedure *> candidates;
  bool implied{false};
  for (bool allowImplied : {false, true}) {
    for (const Procedure *procedure : procedures) {
      // An inferred mode that would clobber a variable used after is not
      // that of the call, which gets one of its own, as in mmc.
      // Nor is a rejected one.
      if (procedure->modes.size() == arguments.size() &&
          !Misfit(instantiated[procedure], arguments, map, allowImplied) &&
          !(inferable &&
              (Clobbers(goal, instantiated[procedure], arguments, live,
                   [](std::size_t) { return std::string{}; }) ||
                  rejections_.count(procedure)))) {
        candidates.push_back(procedure);
      }
    }
    if (!candidates.empty()) {
      implied = allowImplied;
      break;
    }
  }
  // A mode that would clobber an argument used after it does not match,
  // if another does, as in mmc: append(["a"], L1, L2), with L1 used
  // after, is append(in, in, out), not append(di, di, uo).
  if (candidates.size() > 1) {
    std::vector<const Procedure *> keeping;
    for (const Procedure *p : candidates) {
      if (!Clobbers(goal, instantiated[p], arguments, live,
              [](std::size_t) { return std::string{}; })) {
        keeping.push_back(p);
      }
    }
    if (!keeping.empty()) {
      candidates = std::move(keeping);
    }
  }
  const Procedure *chosen{nullptr};
  for (const Procedure *p : candidates) {
    if (llvm::none_of(candidates, [&](const Procedure *q) {
          return q != p && MoreSpecific(*q, *p, arguments) &&
              !MoreSpecific(*p, *q, arguments);
        })) {
      chosen = p;
      break;
    }
  }
  if (inferable && !chosen) {
    // A call whose insts, normalised, are those of a rejected mode is a
    // call of it, as in mmc.
    std::vector<ArgMode> inferred{InferredModes(callee, arguments, map, live)};
    if (auto rejected{llvm::find_if(procedures,
            [&](const Procedure *p) {
              return rejections_.count(p) &&
                  llvm::equal(p->modes, inferred,
                      [](const ArgMode &a, const ArgMode &b) {
                        return InstToString(*a.initial) ==
                            InstToString(*b.initial);
                      });
            })};
        rejected != procedures.end()) {
      return RejectedCall(goal, callee, **rejected, arguments, map);
    }
    chosen = Infer(callee, inferred);
    instantiated[chosen] = chosen->modes.vec();
    implied = false;
  }
  if (inferable) {
    auto outcome{outcomes_.find(chosen)};
    if (outcome != outcomes_.end() && outcome->second == Outcome::Unsupported) {
      // Its clauses use what mode analysis does not check yet.
      return Unsupported(Unchecked::InferredModes);
    }
  }
  std::string what{std::string{function ? "func " : "pred "} +
      callee.module.str() + '.' + callee.name.str() + '/' +
      std::to_string(callee.arity)};
  if (!chosen) {
    if (procedures.size() == 1 &&
        procedures.front()->modes.size() == arguments.size()) {
      // An argument used after that the procedure would clobber is the
      // error, before one whose inst does not match, as in mmc. A free one
      // has no value to clobber: it is used after only by a waiting goal
      // that would bind it, so its inst is the error.
      if (std::optional<Result> error{Clobbers(goal,
              instantiated[procedures.front()], arguments, live,
              [&](std::size_t i) {
                return CallArgumentText(i, function, arguments.size(), what);
              })};
          error && !ops_.IsFree(map[error->waits.front()])) {
        return *error;
      }
      // mmc: "in argument 1 of call to predicate `m.w'/2: mode error:
      // variable `Y' has instantiatedness `free', expected instantiatedness
      // was `ground'".
      return ArgumentError(goal, instantiated[procedures.front()], arguments,
          map, [&](std::size_t i) {
            return CallArgumentText(i, function, arguments.size(), what);
          });
    }
    // mmc: "in call to function `int.+'/2: mode error: arguments `Y, V_4'
    // and the return value `X' have the following insts: free, unique(1),
    // free which does not match any of the modes for function `int.+'/2."
    std::string names, insts;
    std::vector<VarId> waits;
    for (std::size_t i{0}; i < arguments.size(); ++i) {
      bool result{function && i + 1 == arguments.size()};
      if (ops_.IsFree(map[arguments[i]]) ||
          ops_.HasFree(map[arguments[i]], TypeOf(arguments[i]))) {
        waits.push_back(arguments[i]);
      }
      if (i) {
        names += result ? " and the result " : ", ";
        insts += ", ";
      } else if (result) {
        names += "the result ";
      }
      names += Name(arguments[i]);
      insts += InstText(map[arguments[i]]);
    }
    return Error(goal,
        "mode error in the call to " + what + ": the arguments " + names +
            " have insts " + insts + ", which match none of its modes",
        std::move(waits));
  }
  if (std::optional<Result> error{Clobbers(
          goal, instantiated[chosen], arguments, live, [&](std::size_t i) {
            return CallArgumentText(i, function, arguments.size(), what);
          })}) {
    return *error;
  }
  Pass(instantiated[chosen], arguments, map);
  if (chosen->inferred && !outcomes_.count(chosen)) {
    // The goals after a call of an inferred procedure not checked yet are
    // not reached in this pass, as in mmc, even with final insts known,
    // as for di.
    for (VarId var : arguments) {
      map[var] = insts_.NotReached();
    }
  }
  if (chosen->determinism && NoSolutions(*chosen->determinism)) {
    map.assign(map.size(), insts_.NotReached());
  }
  modes.callee = chosen;
  modes.implied = implied;
  return Ok();
}

// A new procedure for a call of a predicate whose modes are inferred
// (Overton, 3.4.2): its initial insts are the arguments', normalised, and
// its final insts not_reached until its clauses are checked, but for a
// unique argument not used after, which it clobbers, as mmc does, so di.
// An argument that uniqueness checking found must not be unique is shared
// instead, so in.
std::vector<ArgMode> ProcedureChecker::InferredModes(const Symbol &callee,
    llvm::ArrayRef<VarId> arguments, const InstMap &map, const Live &live) {
  std::vector<ArgMode> modes;
  for (unsigned i{0}; i < arguments.size(); ++i) {
    VarId var{arguments[i]};
    const Inst *initial{ops_.Normalise(map[var], TypeOf(var))};
    const Inst *final{insts_.NotReached()};
    if (initial->kind == InstKind::Ground &&
        initial->uniqueness < Uniqueness::Shared &&
        options_.sharedArguments.count({&callee, i})) {
      initial = insts_.Ground(Uniqueness::Shared);
    } else if (!live[var] && initial->kind == InstKind::Ground) {
      if (initial->uniqueness == Uniqueness::Unique) {
        final = insts_.Ground(Uniqueness::Clobbered);
      } else if (initial->uniqueness == Uniqueness::MostlyUnique) {
        final = insts_.Ground(Uniqueness::MostlyClobbered);
      }
    }
    modes.push_back({initial, final});
  }
  return modes;
}

const Procedure *ProcedureChecker::Infer(
    const Symbol &callee, llvm::ArrayRef<ArgMode> modes) {
  std::vector<const Procedure *> &list{result_.bySymbol_[&callee]};
  Procedure &procedure{result_.inferred_.emplace_back(Procedure{&callee,
      static_cast<unsigned>(list.size()),
      result_.arena_.SaveArray(modes), std::nullopt, callee.source})};
  procedure.inferred = true;
  list.push_back(&procedure);
  changed_ = true;
  return &procedure;
}

// A call whose inferred mode was rejected waits for other insts, as in
// mmc with --infer-modes; if none come: "in call to predicate `m.p'/1:
// mode error: argument `Y' has the following inst: free which does not
// match any of the valid modes for the callee, because of the following
// error", with the procedure's error after it.
ProcedureChecker::Result ProcedureChecker::RejectedCall(const Goal &goal,
    const Symbol &callee, const Procedure &rejected,
    llvm::ArrayRef<VarId> arguments, const InstMap &map) {
  std::string names, insts;
  std::vector<VarId> waits;
  for (std::size_t i{0}; i < arguments.size(); ++i) {
    VarId var{arguments[i]};
    if (ops_.IsFree(map[var]) || ops_.HasFree(map[var], TypeOf(var))) {
      waits.push_back(var);
    }
    names += (i ? ", " : "") + Name(var);
    insts += (i ? ", " : "") + InstText(map[var]);
  }
  bool one{arguments.size() == 1};
  Result r{Error(goal,
      "mode error in the call to pred " + callee.module.str() + '.' +
          callee.name.str() + '/' + std::to_string(callee.arity) +
          (one ? ": the argument " : ": the arguments ") + names +
          (one ? " has inst " : " have insts ") + insts +
          (one ? ", which matches" : ", which match") +
          " none of its valid modes, because its inferred mode " +
          RejectedText(rejected) + " has a mode error",
      std::move(waits))};
  const Rejection &rejection{rejections_.find(&rejected)->second};
  if (const TranslatedLoop *loop{LoopOf(callee)}) {
    // The error in the loop, where it is, not its translation's.
    r.where = rejection.where;
    r.text = InClause() + ": in the loop at line " +
        std::to_string(loop->line) + ": " + rejection.error;
  } else if (BodyOf(callee)) {
    r.where = rejection.where;
    r.text = InClause() + ": " + rejection.error;
  } else {
    r.notes.push_back({rejection.where, rejection.text});
  }
  return r;
}

// The error for a local variable of a loop's body that a body predicate's
// error waits for, and that has the name of a variable of another loop,
// whose value it was most likely meant to be (design document, "Loops",
// Errors).
std::optional<std::string> ProcedureChecker::LocalError(
    const TranslatedLoop &loop, llvm::ArrayRef<VarId> waits) {
  for (VarId var : waits) {
    for (const auto &[local, line] : loop.namesakes) {
      if (local == var) {
        return Name(var) + " is local to each iteration of the loop at line " +
            std::to_string(line) +
            "; to give a value out of a loop, use fromto(First, In, Out, " +
            Name(var) + ") or a state variable";
      }
    }
  }
  return std::nullopt;
}

// mmc: "in argument 2 of call to predicate `io.write_int'/3: unique-mode
// error: the called procedure would clobber its argument, but variable
// `IO0' is still live."
std::optional<ProcedureChecker::Result> ProcedureChecker::Clobbers(
    const Goal &goal, llvm::ArrayRef<ArgMode> modes,
    llvm::ArrayRef<VarId> arguments, const Live &live,
    llvm::function_ref<std::string(std::size_t)> where) {
  for (std::size_t i{0}; i < arguments.size() && i < modes.size(); ++i) {
    VarId var{arguments[i]};
    if (live[var] && !LiveAfter(modes[i])) {
      Result r{Error(goal,
          "unique-mode error in " + where(i) +
              ": the called procedure would clobber its argument, but " +
              Name(var) + " is still live",
          {var})};
      r.clobbers = true;
      return r;
    }
  }
  return std::nullopt;
}

std::vector<ArgMode> ProcedureChecker::Instantiate(llvm::ArrayRef<ArgMode> modes,
    llvm::ArrayRef<VarId> arguments, const InstMap &map) {
  std::vector<const Inst *> actual;
  std::vector<const Type *> types;
  for (VarId var : arguments) {
    actual.push_back(map[var]);
    types.push_back(TypeOf(var));
  }
  return ops_.Instantiate(modes, actual, types, procedure_->parameters);
}

std::optional<std::size_t> ProcedureChecker::Misfit(
    llvm::ArrayRef<ArgMode> modes, llvm::ArrayRef<VarId> arguments,
    const InstMap &map, bool implied) {
  for (std::size_t i{0}; i < arguments.size(); ++i) {
    VarId var{arguments[i]};
    const ArgMode &mode{modes[i]};
    if (ops_.Matches(map[var], mode.initial, TypeOf(var))) {
      continue;
    }
    if (!implied || !ops_.IsFree(mode.initial) || ops_.IsFree(map[var]) ||
        !ops_.Unify(map[var], mode.final, TypeOf(var))) {
      return i;
    }
  }
  return std::nullopt;
}

ProcedureChecker::Result ProcedureChecker::ArgumentError(const Goal &goal,
    llvm::ArrayRef<ArgMode> modes, llvm::ArrayRef<VarId> arguments,
    const InstMap &map, llvm::function_ref<std::string(std::size_t)> where) {
  // mmc: "in argument 1 of call to predicate `m.w'/2: mode error: variable
  // `Y' has instantiatedness `free', expected instantiatedness was
  // `ground'". A bound argument for a free one is not the error, as an
  // implied mode, as in mmc.
  std::optional<std::size_t> implied{Misfit(modes, arguments, map, true)};
  std::size_t i{implied ? *implied : *Misfit(modes, arguments, map, false)};
  VarId var{arguments[i]};
  std::vector<VarId> waits{var};
  if (std::optional<std::size_t> j{Misfit(modes, arguments, map, false)};
      j && arguments[*j] != var) {
    waits.push_back(arguments[*j]);
  }
  Result r{Error(goal,
      "mode error in " + where(i) + ": " + Name(var) + " has inst " +
          InstText(map[var]) + ", but " + Expected(modes[i].initial, map[var]) +
          " is expected",
      std::move(waits))};
  // A term with holes where a ground one is expected, as one given to
  // io.write (design document, "Open terms as built", The library module).
  if (ops_.HasAny(map[var], TypeOf(var)) &&
      !ops_.HasAny(modes[i].initial, TypeOf(var))) {
    r.notes.emplace_back(Source(TokensOf(goal)),
        Name(var) + " may hold unbound variables of an open type; "
                    "open.from_open gives its value once it is ground, and "
                    "open.write prints it as it is");
  }
  return r;
}

void ProcedureChecker::Pass(llvm::ArrayRef<ArgMode> modes,
    llvm::ArrayRef<VarId> arguments, InstMap &map) {
  for (std::size_t i{0}; i < arguments.size(); ++i) {
    VarId var{arguments[i]};
    const ArgMode &mode{modes[i]};
    if (ops_.IsFree(mode.initial) && ops_.IsFree(map[var])) {
      map[var] = mode.final;
    } else if (const Inst *unified{
                   ops_.Unify(map[var], mode.final, TypeOf(var))}) {
      map[var] = unified;
    } else {
      map[var] = mode.final;
    }
  }
}

// mmc: "In unification of `F' with `G': mode error: attempt at
// higher-order unification. Cannot unify two terms of type `((func int) =
// int)'." (reference manual, "Builtin higher-order insts and modes").
ProcedureChecker::Result ProcedureChecker::HigherOrderUnification(
    const Goal &goal, VarId x, const std::string &other) {
  return Error(goal,
      "mode error in the unification of " + Name(x) + " and " + other +
          ": attempt at higher-order unification: two terms of type " +
          TypeToString(*TypeOf(x)) + " cannot be unified",
      {x});
}

// mmc: "mode error: variable `Z' has instantiatedness `free', expected
// instantiatedness for non-local variables of lambda goals is `ground'."
ProcedureChecker::Result ProcedureChecker::NonlocalError(const Goal &goal,
    const InstMap &map, std::vector<VarId> waits, bool receive) {
  VarId var{waits.front()};
  return Error(goal,
      "mode error: " + Name(var) + " has inst " + InstText(map[var]) +
          (receive ? ReceiveNote()
                   : ", but the nonlocal variables of a lambda expression "
                     "must be ground"),
      std::move(waits));
}

// A pattern of a receive goal tests its variables that occur outside the
// goal (design document, "The receive goal").
std::string ProcedureChecker::ReceiveNote() {
  return ", but a variable of a receive goal's pattern that occurs outside "
         "the goal is tested, so it must be ground before the goal";
}

bool ProcedureChecker::IsSubtype(const Type *s, const Type *t, unsigned depth) {
  if (s == t) {
    return true;
  }
  if (!s || !t || depth > 64 || s->kind != TypeKind::Named ||
      t->kind != TypeKind::Named) {
    return false;
  }
  if (s->constructor == t->constructor) {
    for (auto [x, y] : llvm::zip(s->arguments, t->arguments)) {
      if (!IsSubtype(x, y, depth + 1)) {
        return false;
      }
    }
    return true;
  }
  const Type *super{types_.SupertypeOf(*s->constructor)};
  if (!super) {
    return false;
  }
  return IsSubtype(types_.types().Substitute(super,
                       [&](unsigned var) {
                         return var < s->arguments.size() ? s->arguments[var]
                                                          : nullptr;
                       }),
      t, depth + 1);
}

// Y = coerce(X) waits for X to be bound, and gives Y the inst of X's
// value in Y's type, or is a mode error (reference manual, "Type
// conversions"). It is an assignment otherwise: X keeps its inst, shared
// if X is used after. With Y bound, as in mmc, the converted value is
// unified with it.
ProcedureChecker::Result ProcedureChecker::CheckCoerce(
    const Unify &unify, const Goal &goal, InstMap &map, const Live &live) {
  VarId x{unify.arguments[0]}, y{unify.left};
  const Type *from{TypeOf(x)}, *to{TypeOf(y)};
  if (ops_.HasFree(map[x], from)) {
    // mmc: "in coerce expression: mode error: the argument term has
    // instantiatedness `free', but it must have a ground inst."
    return Error(goal,
        "mode error in the coerce expression: its argument " + Name(x) +
            " has inst " + InstText(map[x]) + ", but it must be bound",
        {x});
  }
  CoerceFailure failure;
  const Inst *value{ops_.Coerce(map[x], from, to,
      [&](const Type *s, const Type *t) { return IsSubtype(s, t); },
      failure)};
  if (!value) {
    // mmc: "in coerce expression: mode error: in the argument term: in
    // the first argument of function symbol `p': cannot convert the
    // subterm from type `m.fruit' to `m.citrus' because its
    // instantiatedness includes the function symbol `apple'."
    static const char *const ordinals[]{"first", "second", "third", "fourth",
        "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"};
    std::string where;
    for (auto [functor, j] : failure.path) {
      std::string argument{functor.arity == 1 ? "the argument"
              : j < std::size(ordinals)
              ? std::string{"the "} + ordinals[j] + " argument"
              : "argument " + std::to_string(j + 1)};
      where += "in " + argument + " of function symbol " +
          functor.name.str() + ": ";
    }
    std::string why{failure.functor
            ? "its inst includes the function symbol " +
                failure.functor->name.str()
            : "it has inst " + InstText(failure.inst) +
                (ops_.IsGround(failure.inst, failure.from)
                        ? ", and " + TypeToString(*failure.from) +
                            " is not a subtype of " +
                            TypeToString(*failure.to)
                        : "")};
    return Error(goal,
        "mode error in the coerce expression: " + where +
            "cannot convert the " +
            (where.empty() ? "argument " + Name(x) : std::string{"subterm"}) +
            " from type " + TypeToString(*failure.from) + " to " +
            TypeToString(*failure.to) + ", because " + why);
  }
  GoalModes &modes{goals_[unify.number]};
  if (live[x]) {
    map[x] = insts_.Share(map[x]);
    value = insts_.Share(value);
  }
  if (ops_.IsFree(map[y])) {
    map[y] = value;
    modes.unify = UnifyKind::Construct;
  } else {
    const Inst *unified{ops_.Unify(map[y], value, to)};
    if (!unified) {
      return Error(goal,
          "mode error in the unification of " + Name(y) +
              " and the coerce expression: " + Name(y) + " has inst " +
              InstText(map[y]) + ", and the coerce expression has inst " +
              InstText(value),
          {y});
    }
    if (ops_.IsNotReached(unified) && !ops_.IsNotReached(map[y]) &&
        !ops_.IsNotReached(value)) {
      // mmc: "in coerce expression: warning: unification of `Y' and `V_4'
      // cannot succeed."
      warnings_.emplace_back(Source(unify.tokens),
          "the unification of " + Name(y) +
              " and the coerce expression cannot succeed: " + Name(y) +
              " has inst " + InstText(map[y]) +
              ", and the coerce expression has inst " + InstText(value));
    }
    map[y] = unified;
    modes.unify = UnifyKind::Test;
  }
  last_ = Start(unify.tokens);
  return Ok();
}

// A lambda expression's nonlocals must be bound, and ground unless it is an
// any_pred or any_func, and it waits for them to be. Its body is then
// checked as a clause is, from its arguments' initial insts and the
// nonlocals' insts, and its arguments' final insts must match their
// modes, or the lambda expression has a mode error, at
// the goal in it or at the lambda expression, as in mmc. The term gets the
// higher-order inst of the lambda's modes, and the nonlocals are shared
// with it.
ProcedureChecker::Result ProcedureChecker::CheckLambda(
    const Unify &unify, const Goal &goal, InstMap &map, const Live &live) {
  const Lambda &lambda{*unify.functor.lambda};
  VarId x{unify.left};
  if (!ops_.IsFree(map[x])) {
    return HigherOrderUnification(goal, x, "a lambda expression");
  }
  std::optional<std::vector<ArgMode>> modes{
      declarations_.LambdaModes(lambda)};
  if (!modes) {
    return Unsupported(Unchecked::InstParameters);
  }
  // An any_pred or any_func lambda's nonlocals need only be bound, and
  // may be any; a pred or func lambda's may not contain any.
  std::vector<VarId> nonlocals, waits, anys;
  for (VarId var : form_->nonlocals[unify.number]) {
    if (var != x) {
      nonlocals.push_back(var);
      if (ops_.HasFree(map[var], TypeOf(var))) {
        waits.push_back(var);
      } else if (!lambda.any && ops_.HasAny(map[var], TypeOf(var))) {
        anys.push_back(var);
      }
    }
  }
  if (!waits.empty()) {
    return NonlocalError(goal, map, std::move(waits), lambda.receive != nullptr);
  }
  if (!anys.empty()) {
    // mmc: "purity error: lambda is `ground' but contains the following
    // non-local variables whose insts contain `any': X."
    std::string names;
    for (VarId var : anys) {
      names += (names.empty() ? "" : ", ") + Name(var);
    }
    if (lambda.receive) {
      return Error(goal,
          "mode error: " + names + " has an inst that contains any" +
              ReceiveNote());
    }
    return Error(goal,
        "purity error: the lambda expression is ground, but these nonlocals "
        "have insts that contain any: " + names);
  }
  // Inside, a nonlocal is shared, as the closure may be called more than
  // once, and not live, as in mmc, so that clobbering one is the error of
  // its inst, not of its liveness.
  InstMap inner{map};
  Live inside(live.size(), false);
  for (VarId var : nonlocals) {
    inner[var] = insts_.Share(map[var]);
  }
  for (std::size_t i{0}; i < lambda.arguments.size(); ++i) {
    inner[lambda.arguments[i]] = (*modes)[i].initial;
    inside[lambda.arguments[i]] = LiveAfter((*modes)[i]);
  }
  Result r{Check(lambda.body, inner, inside)};
  if (r.outcome == Outcome::Ok) {
    for (std::size_t i{0}; i < lambda.arguments.size(); ++i) {
      VarId var{lambda.arguments[i]};
      if (!ops_.Matches(inner[var], (*modes)[i].final, TypeOf(var))) {
        // mmc names the argument LambdaHeadVar__1.
        r = Error(goal,
            FinalError("argument " + std::to_string(i + 1) +
                    ", LambdaHeadVar__" + std::to_string(i + 1) + ",",
                inner[var], (*modes)[i].final, TypeOf(var)));
        break;
      }
    }
  }
  if (r.outcome == Outcome::Error) {
    // Nothing can make it run, as in mmc ("waiting on { }").
    r.waits.clear();
    r.never = true;
    r.lambda = true;
  }
  if (r.outcome != Outcome::Ok) {
    return r;
  }
  for (VarId var : nonlocals) {
    map[var] = insts_.Share(map[var]);
  }
  map[x] = insts_.HigherOrder(lambda.kind, lambda.any, *modes,
      lambda.determinism.value_or(parser::Determinism::Det),
      Uniqueness::Unique);
  GoalModes &g{goals_[unify.number]};
  g.unify = UnifyKind::Construct;
  g.determinism = lambda.determinism.value_or(parser::Determinism::Det);
  g.lambda = result_.arena_.SaveArray(llvm::ArrayRef<ArgMode>{*modes});
  last_ = Start(unify.tokens);
  return Ok();
}

// A higher-order term made from a predicate's or function's name and its
// first arguments, of one of its procedures (reference manual, "Creating
// higher-order terms"): of a predicate or function with several, the one
// that the insts of the arguments of higher-order types match, as in mmc.
// The arguments are then passed as a call's are, must be ground, and are
// shared with the term.
ProcedureChecker::Result ProcedureChecker::CheckClosure(
    const Unify &unify, const Goal &goal, const Symbol &symbol, InstMap &map) {
  VarId x{unify.left};
  llvm::ArrayRef<VarId> arguments{unify.arguments};
  if (!ops_.IsFree(map[x])) {
    return HigherOrderUnification(goal, x, "a higher-order term");
  }
  llvm::ArrayRef<const Procedure *> procedures{ProceduresFor(symbol)};
  if (procedures.empty()) {
    return Unsupported(Unchecked::InferredModes);
  }
  bool function{symbol.kind == SymbolKind::Function};
  std::string what{std::string{function ? "func " : "pred "} +
      symbol.module.str() + '.' + symbol.name.str() + '/' +
      std::to_string(symbol.arity)};
  const Procedure *chosen{procedures.front()};
  if (procedures.size() > 1) {
    std::vector<VarId> higher;
    for (VarId var : arguments) {
      if (TypeOf(var) && TypeOf(var)->kind == TypeKind::HigherOrder) {
        higher.push_back(var);
      }
    }
    std::vector<const Procedure *> candidates;
    for (const Procedure *p : procedures) {
      bool fits{true};
      for (std::size_t i{0}; i < arguments.size(); ++i) {
        VarId var{arguments[i]};
        if (llvm::is_contained(higher, var) &&
            !ops_.Matches(map[var], p->modes[i].initial, TypeOf(var))) {
          fits = false;
        }
      }
      if (fits) {
        candidates.push_back(p);
      }
    }
    if (candidates.size() != 1) {
      // mmc: "mode error in unification of `P' and higher-order term
      // based on multi-moded predicate `m.app'/2. The modes of the
      // argument variables match more than one of the called predicate's
      // modes." With none, "The mode of the argument variable does not
      // match any of the called predicate's modes", or "The modes of the
      // argument variables do not".
      return Error(goal,
          "mode error in the unification of " + Name(x) +
              " and a higher-order term based on the multi-moded " + what +
              ": " +
              (!candidates.empty() ? "the modes of the argument variables "
                                     "match more than one of its modes"
                      : arguments.size() == 1
                      ? "the mode of the argument variable does not match "
                        "any of its modes"
                      : "the modes of the argument variables do not match "
                        "any of its modes"),
          std::move(higher));
    }
    chosen = candidates.front();
  }
  if (!chosen->determinism) {
    // mmc: "Error: the predicate `m.p' has no declared determinism, so a
    // curried call to it may not be used as a lambda expression."
    return Error(goal,
        "the " + what +
            " has no declared determinism, so a curried call to it may not "
            "be used as a lambda expression");
  }
  // mmc makes the term a lambda expression that calls the procedure, with
  // the remaining arguments in the procedure's own modes, so they are
  // passed from their initial insts, and must get their final insts,
  // with the inst parameters that the curried arguments bound.
  std::vector<const Inst *> actual;
  std::vector<const Type *> types;
  for (std::size_t i{0}; i < chosen->modes.size(); ++i) {
    actual.push_back(
        i < arguments.size() ? map[arguments[i]] : chosen->modes[i].initial);
    types.push_back(i < arguments.size() ? TypeOf(arguments[i]) : nullptr);
  }
  std::vector<ArgMode> modes{ops_.Instantiate(chosen->modes, actual, types)};
  for (std::size_t i{arguments.size()}; i < modes.size(); ++i) {
    const ArgMode &own{chosen->modes[i]};
    const Inst *final{ops_.IsFree(own.initial)
            ? modes[i].final
            : ops_.Unify(own.initial, modes[i].final, nullptr)};
    std::string subject{"argument " + std::to_string(i - arguments.size() + 1) +
        " of the higher-order term"};
    Result r{Ok()};
    if (!ops_.Matches(own.initial, modes[i].initial, nullptr)) {
      // mmc reports this at the call in the lambda expression.
      r = Error(goal,
          "mode error in argument " + std::to_string(i + 1) +
              " of the call to " + what + ": " + subject + " has inst " +
              InstText(own.initial) + ", but " +
              Expected(modes[i].initial, own.initial) + " is expected");
    } else if (!final || !ops_.Matches(final, own.final, nullptr)) {
      r = Error(goal,
          FinalError(subject, final ? final : modes[i].final, own.final,
              nullptr));
    }
    if (r.outcome == Outcome::Error) {
      r.waits.clear();
      r.never = true;
      return r;
    }
  }
  bool implied{false};
  if (Misfit(modes, arguments, map, false)) {
    if (Misfit(modes, arguments, map, true)) {
      return ArgumentError(goal, modes, arguments, map, [&](std::size_t i) {
        return "argument " + std::to_string(i + 1) + " of the call to " + what;
      });
    }
    implied = true;
  }
  // The arguments are then the nonlocals of a lambda expression, and must
  // be ground, as in mmc.
  std::vector<VarId> waits;
  for (VarId var : arguments) {
    if (!ops_.IsGround(map[var], TypeOf(var))) {
      waits.push_back(var);
    }
  }
  if (!waits.empty()) {
    return NonlocalError(goal, map, std::move(waits));
  }
  Pass(modes, arguments, map);
  for (VarId var : arguments) {
    map[var] = insts_.Share(map[var]);
  }
  map[x] = insts_.HigherOrder(
      function ? parser::PredOrFunc::Function : parser::PredOrFunc::Predicate,
      false, chosen->modes.drop_front(arguments.size()), *chosen->determinism,
      Uniqueness::Unique);
  GoalModes &g{goals_[unify.number]};
  g.unify = UnifyKind::Construct;
  g.callee = chosen;
  g.implied = implied;
  last_ = Start(unify.tokens);
  return Ok();
}

// A call of a higher-order term, in the modes of its higher-order inst, or
// for a function without one, of the default inst (reference manual,
// "Calling higher-order terms" and "Default insts for functions"). Its
// arguments are passed as a call's are.
ProcedureChecker::Result ProcedureChecker::CheckHigherOrderCall(
    const Goal &goal, const HOCall &call, InstMap &map, const Live &live) {
  bool function{call.kind == parser::PredOrFunc::Function};
  std::size_t arity{call.arguments.size() - (function ? 1 : 0)};
  const char *kind{function ? "function" : "predicate"};
  const Inst *inst{ops_.Plain(map[call.closure])};
  if (function && inst->kind == InstKind::Ground) {
    inst = ops_.DefaultFunction(arity);
  }
  if (inst->kind != InstKind::HigherOrder || inst->predOrFunc != call.kind ||
      inst->modes.size() != call.arguments.size()) {
    // mmc: "in argument 1 (i.e. the predicate term) of higher-order
    // predicate call: mode error: variable `P' has instantiatedness
    // `ground', expecting higher-order pred inst of arity 1."
    return Error(goal,
        std::string{"mode error in argument 1 (the "} + kind +
            " term) of the higher-order " + kind +
            " call: " + Name(call.closure) + " has inst " +
            InstText(map[call.closure]) + ", but a higher-order " +
            (function ? "func" : "pred") + " inst of arity " +
            std::to_string(arity) + " is expected",
        {call.closure});
  }
  // mmc takes an inst variable of the term's inst to be the procedure's
  // own of the same number, if it has one, whatever its name, so that it
  // is not bound by the arguments (see the design document's register).
  std::vector<ArgMode> own;
  for (const ArgMode &mode : inst->modes) {
    own.push_back(SubstituteInMode(insts_, mode, [&](const Inst &parameter) {
      for (const Inst *mine : procedure_->parameters) {
        if (mine->number == parameter.number) {
          return mine;
        }
      }
      return &parameter;
    }));
  }
  std::vector<ArgMode> modes{Instantiate(own, call.arguments, map)};
  bool implied{false};
  if (Misfit(modes, call.arguments, map, false)) {
    if (Misfit(modes, call.arguments, map, true)) {
      // mmc: "in argument 2 (i.e. argument 1 of the called predicate) of
      // higher-order predicate call".
      return ArgumentError(
          goal, modes, call.arguments, map, [&](std::size_t i) {
            bool result{function && i + 1 == call.arguments.size()};
            return "argument " + std::to_string(i + 2) + " (" +
                (result ? std::string{"the result of the called function"}
                        : "argument " + std::to_string(i + 1) +
                            " of the called " + kind) +
                ") of the higher-order " + kind + " call";
          });
    }
    implied = true;
  }
  if (std::optional<Result> error{
          Clobbers(goal, modes, call.arguments, live, [&](std::size_t i) {
            return "argument " + std::to_string(i + 2) +
                " of the higher-order " + kind + " call";
          })}) {
    return *error;
  }
  Pass(modes, call.arguments, map);
  if (NoSolutions(inst->determinism)) {
    map.assign(map.size(), insts_.NotReached());
  }
  GoalModes &g{goals_[call.number]};
  g.unify = UnifyKind::Call;
  g.implied = implied;
  g.determinism = inst->determinism;
  g.lambda = result_.arena_.SaveArray(llvm::ArrayRef<ArgMode>{modes});
  last_ = Start(call.tokens);
  return Ok();
}


// Writes a clause's goals with their modes, as -fdebug-dump-modes does.
class ClauseModesDumper {
public:
  ClauseModesDumper(llvm::raw_ostream &os, const ClauseModes &modes,
      const parser::TokenSequence &tokens,
      llvm::function_ref<std::string(parser::CharBlock)> position)
      : os_{os}, modes_{modes}, form_{*modes.clause->clause}, tokens_{tokens},
        position_{position} {}

  void Dump(const Goal &goal, unsigned depth) {
    const GoalModes &g{modes_.goals[NumberOf(goal)]};
    std::string indent(2 * depth, ' ');
    for (VarId var : g.fresh) {
      os_ << indent << "    fresh " << VarName(form_, var) << '\n';
    }
    common::visit(
        common::visitors{
            [&](const Conj *) {
              for (const Goal &inner : g.order) {
                Dump(inner, depth);
              }
            },
            [&](const Disj *disj) {
              os_ << indent << "    " << At(disj->tokens)
                  << (disj->goals.empty() ? " fail\n" : " disjunction\n");
              for (const Goal &branch : disj->goals) {
                Part("branch", branch, depth);
              }
            },
            [&](const IfThenElse *ite) {
              os_ << indent << "    " << At(ite->tokens) << " if-then-else\n";
              Part("if", ite->condition, depth);
              Part("then", ite->then, depth);
              Part("else", ite->otherwise, depth);
            },
            [&](const Not *negation) {
              os_ << indent << "    " << At(negation->tokens) << " not\n";
              Dump(negation->goal, depth + 1);
            },
            [&](const Scope *scope) { Dump(scope->goal, depth); },
            [&](const Unify *unify) {
              os_ << indent << "    " << At(unify->tokens) << ' ';
              switch (g.unify) {
              case UnifyKind::Assign:
                os_ << "assign " << VarName(form_, g.assigned) << " := "
                    << VarName(form_,
                           g.assigned == unify->left ? unify->var
                                                     : unify->left);
                break;
              case UnifyKind::Call:
                os_ << "call " << *g.callee->symbol << " mode "
                    << g.callee->number << (g.implied ? " implied" : "") << ": "
                    << VarName(form_, unify->left) << " = "
                    << TermText(form_, *unify);
                break;
              default:
                os_ << llvm::StringRef{EnumToString(g.unify)}.lower() << ' '
                    << VarName(form_, unify->left) << " = "
                    << TermText(form_, *unify);
                if (g.callee) {
                  os_ << ", closure of " << *g.callee->symbol << " mode "
                      << g.callee->number << (g.implied ? " implied" : "");
                }
              }
              os_ << '\n';
              if (const Lambda * lambda{unify->functor.lambda}) {
                Dump(lambda->body, depth + 1);
              }
            },
            [&](const HOCall *call) {
              os_ << indent << "    " << At(call->tokens)
                  << " higher-order call" << (g.implied ? " implied" : "")
                  << ": ";
              llvm::ArrayRef<VarId> arguments{call->arguments};
              if (call->kind == parser::PredOrFunc::Function) {
                os_ << VarName(form_, arguments.back()) << " = ";
                arguments = arguments.drop_back();
              }
              os_ << VarName(form_, call->closure) << '(';
              llvm::interleave(
                  arguments, os_,
                  [&](VarId var) { os_ << VarName(form_, var); }, ", ");
              os_ << ")\n";
            },
            [&](const Call *call) {
              os_ << indent << "    " << At(call->tokens) << " call "
                  << *g.callee->symbol << " mode " << g.callee->number
                  << (g.implied ? " implied" : "") << ": " << call->name->name
                  << '(';
              llvm::interleave(
                  call->arguments, os_,
                  [&](VarId var) { os_ << VarName(form_, var); }, ", ");
              os_ << ")\n";
            },
            [&](const auto *) { os_ << indent << "    (not checked)\n"; },
        },
        goal);
  }

private:
  std::string At(parser::TokenRange range) const {
    return position_(tokens_.tokens[range.first].spelling);
  }

  // A named part of a goal at `depth`, such as a condition.
  void Part(const char *name, const Goal &inner, unsigned depth) {
    os_ << std::string(2 * depth, ' ') << "      " << name << '\n';
    Dump(inner, depth + 2);
  }

  llvm::raw_ostream &os_;
  const ClauseModes &modes_;
  const ClauseForm &form_;
  const parser::TokenSequence &tokens_;
  llvm::function_ref<std::string(parser::CharBlock)> position_;
};

void DumpClauseModes(llvm::raw_ostream &os, const ClauseModes &modes,
    const parser::TokenSequence &tokens,
    llvm::function_ref<std::string(parser::CharBlock)> position) {
  const ClauseForm &form{*modes.clause->clause};
  ClauseModesDumper{os, modes, tokens, position}.Dump(form.body, 0);
  os << "    final:";
  for (std::size_t i{0}; i < form.head.size() && i < modes.final.size(); ++i) {
    os << ' ' << VarName(form, form.head[i]) << ' '
       << InstToString(*modes.final[i]) << (i + 1 < form.head.size() ? "," : "");
  }
  os << '\n';
}

std::optional<std::string> ModeChecking::InLoop(const Symbol &symbol) const {
  const TranslatedLoop *loop{nullptr};
  if (loops_) {
    loop = loops_->Of(symbol) ? loops_->Of(symbol) : loops_->OfBody(symbol);
  }
  if (!loop || !loop->enclosing) {
    return std::nullopt;
  }
  std::string where{": in the loop at line " + std::to_string(loop->line)};
  if (std::optional<std::string> outer{InLoop(*loop->enclosing)}) {
    return *outer + where;
  }
  // The clause's procedure, if it has one; else the predicate.
  llvm::ArrayRef<const Procedure *> procedures{ProceduresOf(*loop->enclosing)};
  return "in the clause for " +
      (procedures.size() == 1 ? ProcedureToString(*procedures.front())
                              : loop->enclosing->name.str() + "/" +
              std::to_string(loop->enclosing->arity)) +
      where;
}

std::unique_ptr<ModeChecking> CheckModes(const parser::ParseTree &tree,
    const parser::TokenSequence &tokens, const SemanticForm &,
    const NameResolution &resolution, TypeChecking &types,
    parser::Messages &messages, const ModeCheckOptions &options) {
  auto result{std::make_unique<ModeChecking>()};
  result->loops_ = options.loops;
  ModeChecker declarations{
      *result, resolution, types, tokens, messages, options};
  declarations.Run(tree);
  ProcedureChecker{*result, declarations, resolution, types, result->ops(),
      tokens, messages, options}
      .Run();
  return result;
}

} // namespace merkurius::semantics
