//===-- lib/Semantics/resolve-names.cpp -----------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Name resolution. Each module's symbols are collected from its items
// first, so that a name may be used before its declaration; then every
// name is looked up in the scope of the section it is in:
//
// - A module's implementation sees all its own symbols, and the exported
//   symbols of every module it imports or uses, with builtin among them.
// - Its interface sees only what it exports, and the modules its
//   interface section imports or uses (reference manual, "The module
//   system": entities used in the interface must be imported there).
// - An imported module's declarations are resolved in its own interface's
//   scope.
//
// A name qualified by a module refers to that module's symbols, if the
// module is visible; an unqualified name to those of every module imported
// with import_module, the module itself, and, for a type, the primitive
// types. A module imported with use_module is visible only qualified.

#include "merkurius/Semantics/resolve-names.h"
#include "merkurius/Common/idioms.h"
#include "merkurius/Parser/source.h"
#include "merkurius/Semantics/insts.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Path.h"
#include <cstring>
#include <optional>
#include <string>
#include <utility>

namespace merkurius::semantics {

using namespace parser::literals;

NameResolution::NameResolution() = default;
NameResolution::~NameResolution() = default;

const ModuleSymbols *NameResolution::Module(llvm::StringRef name) const {
  for (const auto &[module, symbols] : imported_) {
    if (symbols->name() == name) {
      return symbols.get();
    }
  }
  return nullptr;
}

const parser::SymName *NameResolution::FunctorName(const Unify &unify) const {
  if (unify.functor.kind == FunctorKind::Name) {
    return unify.functor.name;
  }
  auto it{functors_.find(&unify)};
  return it == functors_.end() ? nullptr : it->second;
}

const parser::SymName *NameResolution::ListName(
    const LoopIterator &iterator) const {
  auto it{lists_.find(&iterator)};
  return it == lists_.end() ? nullptr : it->second;
}

namespace {

std::string FullName(const parser::SymName &name) {
  std::string result{llvm::join(name.qualifiers, ".")};
  if (!result.empty()) {
    result += '.';
  }
  return result + name.name.str();
}

// A module visible in a scope.
struct Visible {
  const ModuleSymbols *symbols;
  bool qualifiedOnly; // imported with use_module
  bool exportedOnly; // an imported module, or the module in its interface
};
using Visibility = std::vector<Visible>;

bool Names(const Visible &visible, llvm::StringRef qualifier) {
  llvm::StringRef module{visible.symbols->name()};
  return module == qualifier ||
      (module.ends_with(qualifier) &&
          module[module.size() - qualifier.size() - 1] == '.');
}

const char *Describe(NameUse use) {
  switch (use) {
  case NameUse::Type:
    return "type";
  case NameUse::Inst:
    return "inst";
  case NameUse::Mode:
    return "mode";
  case NameUse::Typeclass:
    return "type class";
  case NameUse::Call:
    return "predicate";
  case NameUse::DataTerm:
    return "symbol";
  case NameUse::Definition:
    return "predicate or function";
  }
  return "name";
}

} // namespace

class Resolver {
public:
  Resolver(NameResolution &result, ModuleLoader &loader,
      parser::Messages &messages)
      : result_{result}, loader_{loader}, messages_{messages} {}

  void Run(const parser::ParseTree &, const parser::TokenSequence &,
      const SemanticForm &);

private:
  const Symbol *DeclareType(ModuleSymbols &, const parser::SymName &,
      std::size_t arity, Declaration, bool exported,
      const parser::TokenSequence &);
  const parser::NamedType *ColonForModes(
      const parser::TypeAndMode &, const Visibility &);
  void DeclarePredicate(ModuleSymbols &, const parser::PredDecl &,
      const Symbol *owner, bool exported, const parser::TokenSequence &);
  // Collects a module's symbols from its items.
  void Declare(ModuleSymbols &, const parser::Item &, bool exported,
      const parser::TokenSequence &);
  // Declares the predicates and functions whose arity their `with_type`
  // gives, in the module's scope.
  void DeclareWithTypes(ModuleSymbols &, const Visibility &);
  // Whether a declaration of the module's own repeats one of its earlier
  // ones, which it reports, as mmc does: a predicate or function declared
  // twice, a method among them, and a type, inst or mode defined twice. A
  // type's abstract declaration, or a foreign type, goes with its
  // definition, if they agree on whether it is a solver type.
  bool Duplicate(const ModuleSymbols &, SymbolKind, llvm::StringRef name,
      unsigned arity, Declaration, parser::CharBlock source,
      const Symbol *owner = nullptr);
  // Whether a type's abstract declaration and its definition disagree on
  // whether it is a solver type, which it reports at the declaration.
  bool IncompatibleSolver(const Symbol &, const Declaration &,
      parser::CharBlock source, const std::string &type);
  std::optional<unsigned> WithTypeArity(
      const parser::Type &, const Visibility &, int depth);
  struct Pending {
    ModuleSymbols *symbols;
    const parser::PredDecl *decl;
    bool exported;
    const Symbol *owner;
    const parser::TokenSequence *tokens;
  };
  std::vector<Pending> pending_;
  // The 'spawn$Kind' declarations of process declarations, here and in the
  // interfaces, by which a call of spawn_Kind_on is known as remote spawn.
  llvm::DenseSet<const parser::PredDecl *> spawnDecls_;
  // The 'spawn_at$Kind' declarations of process declarations, here and in
  // the interfaces, with their kinds.
  llvm::DenseMap<const parser::PredDecl *, const parser::ProcessDecl *>
      spawnAtKinds_;
  // The variables of the clause being resolved that a goal before, in the
  // same conjunction or one around it, unifies with process.gpu(N): a place
  // known to be a GPU. A disjunct, a negation, a condition and a lambda
  // body bind them only inside themselves.
  llvm::SmallVector<VarId> gpuPlaces_;
  // Reports a spawn, which desugaring made a call of 'spawn_at$Kind', of a
  // kind that runs only on the host at a place known to be a GPU, which
  // would be a software error at run time (parser::ProcessDecl).
  void CheckSpawnPlace(const Call &);
  // Whether a call of the undefined name is spawn_Kind_on for a process
  // kind that `scope` sees, which is remote spawn.
  bool IsRemoteSpawn(const parser::SymName &, NameUse, unsigned arity,
      const Visibility &scope) const;
  // Reports an import of the submodule `module` by the module `importer`
  // that the reference manual forbids ("Visibility rules"): without
  // importing all its ancestors, which `imported` has; or of a submodule its
  // parent's implementation section declares, by a module outside the
  // parent.
  void CheckImportedSubmodule(llvm::StringRef module, llvm::StringRef importer,
      const llvm::StringSet<> &imported, parser::CharBlock where);
  // The scope of an imported module's interface.
  Visibility InterfaceScope(const ModuleInterface &);
  // The scope of an ancestor's implementation section, for its
  // declarations that its descendants see.
  Visibility ImplementationScope(const ModuleInterface &);
  // Adds to `scope` what the descendants of the ancestors of the module
  // named `name` see of them (reference manual, "Visibility rules"): all
  // their symbols, and the interfaces of the modules they import and use.
  void AddAncestors(Visibility &scope, llvm::StringRef name);
  // The module's own implementation scope, which its own children see.
  const Visibility *ownImplementation_{nullptr};
  // Resolves the names of the equivalences an imported module hides behind
  // abstract types, in the scope of its implementation section.
  void ResolveHidden(const ModuleInterface &);
  ModuleSymbols &Symbols(const ModuleInterface &);

  // Resolves the names in an item.
  void ResolveItem(const parser::Item &, const Visibility &, const Visibility *outer,
      bool local, const parser::TokenSequence &);
  void ResolveClause(const ClauseForm &, const Visibility &);
  // A method clause's name is its type class's method, if it has one.
  void ResolveMethodClause(const MethodClause &, const Visibility &);
  void ResolveGoals(llvm::ArrayRef<Goal>, const Visibility &);
  void ResolveGoal(const Goal &, const Visibility &);
  // Resolves the type, inst, mode and class names below `x`.
  template <typename T>
  void ResolveBelow(
      const T &x, const Visibility &scope, const Visibility *outer = nullptr);

  // Looks the name up, records what it finds, and reports it if it finds
  // nothing. `outer` is the implementation's scope when `scope` is the
  // interface's, for a better message.
  void Resolve(const parser::SymName &, NameUse, unsigned arity,
      const Visibility &scope, const Visibility *outer = nullptr);
  llvm::SmallVector<const Symbol *, 4> Lookup(const parser::SymName &,
      NameUse, unsigned arity, const Visibility &, bool anyArity = false,
      bool qualifiedOnly = false) const;
  // Adds the symbols named in one visible module that the use accepts.
  static void LookupIn(const Visible &, const parser::SymName &, NameUse,
      unsigned arity, bool anyArity, llvm::SmallVectorImpl<const Symbol *> &);
  static bool Accepts(const Symbol &, NameUse, unsigned arity, bool anyArity);
  void Undefined(const parser::SymName &, NameUse, unsigned arity,
      const Visibility &, const Visibility *outer);

  parser::CharBlock Source(const parser::SymName &name) const {
    return {tokens_->tokens[name.tokens.first].spelling.begin(),
        tokens_->tokens[name.tokens.last].spelling.end()};
  }

  NameResolution &result_;
  // The names that desugaring made in other modules, which are resolved
  // whether or not the module imports theirs (SemanticForm::implicitNames).
  llvm::DenseSet<const parser::SymName *> implicit_;
  ModuleLoader &loader_;
  parser::Messages &messages_;
  const parser::TokenSequence *tokens_{nullptr}; // of the names resolved
  bool local_{false}; // resolving the module's own names
  bool reportUndefined_{true}; // false for a mode declaration's name
  const ModuleSymbols *own_{nullptr}; // the module whose names these are
};

namespace {
parser::CharBlock NameSource(
    const parser::TokenSequence &tokens, const parser::SymName &name) {
  return parser::CharBlock{tokens.tokens[name.tokens.first].spelling.begin(),
      tokens.tokens[name.tokens.last].spelling.end()};
}

// An item's source up to the end of its first line, which names it without
// underlining a whole clause.
parser::CharBlock ItemStart(
    const parser::TokenSequence &tokens, const parser::Item &item) {
  parser::TokenRange range{
      common::visit([](const auto *x) { return x->tokens; }, item)};
  const char *begin{tokens.tokens[range.first].spelling.begin()};
  const char *end{tokens.tokens[range.last].spelling.end()};
  if (const void *newline{std::memchr(begin, '\n', end - begin)}) {
    end = static_cast<const char *>(newline);
  }
  return parser::CharBlock{begin, end};
}

// mmc: "module must start with a `:- module' declaration", and "module `m'
// should start with either an `:- interface' or an `:- implementation'
// declaration". Each module starts with its `:- module` declaration, and its
// items are in its interface or implementation section (reference manual,
// "The module system"). Items in no section are read as the
// implementation's, as mmc does.
void CheckModuleStart(parser::Messages &messages,
    const parser::TokenSequence &tokens,
    llvm::ArrayRef<parser::Item> items, llvm::StringRef name) {
  if (items.empty()) {
    return;
  }
  const parser::ModuleDecl *module{nullptr};
  for (const parser::Item &item : items) {
    if (const auto *decl{std::get_if<const parser::ModuleDecl *>(&item)}) {
      module = *decl;
      break;
    }
  }
  if (!module) {
    // The name mmc expects of the file: its stem, if that is a name.
    llvm::StringRef stem{
        tokens.file ? llvm::sys::path::stem(tokens.file->path()) : ""};
    bool named{!stem.empty() && llvm::isLower(stem.front()) &&
        llvm::all_of(stem, [](char c) { return llvm::isAlnum(c) || c == '_'; })};
    if (named) {
      messages.Say(ItemStart(tokens, items.front()),
          "this file has no ':- module' declaration; a module must start with one that names it, such as ':- module %s.'"_err_en_US,
          stem);
    } else {
      messages.Say(ItemStart(tokens, items.front()),
          "this file has no ':- module' declaration; a module must start with one that names it"_err_en_US);
    }
    return;
  }
  if (!std::holds_alternative<const parser::ModuleDecl *>(items.front())) {
    messages
        .Say(ItemStart(tokens, items.front()),
            "this comes before the ':- module' declaration; a module must start with it"_err_en_US)
        .Attach(NameSource(tokens, *module->name),
            "module %s is declared here"_because_en_US, name);
    return;
  }
  if (items.size() < 2 ||
      std::holds_alternative<const parser::SectionDecl *>(items[1]) ||
      std::holds_alternative<const parser::EndModuleDecl *>(items[1])) {
    return;
  }
  messages
      .Say(ItemStart(tokens, items[1]),
          "this is in neither section of module %s; begin the section it belongs to with ':- interface.', for what other modules may use, or ':- implementation.', for the rest"_err_en_US,
          name)
      .Attach(NameSource(tokens, *module->name),
          "module %s is declared here, and its first section must follow"_because_en_US,
          name);
}

// The names that an item defines: its type, constructors, fields, inst,
// mode, type class, methods, predicate or function.
void DefinedNames(const parser::Item &item,
    llvm::SmallVectorImpl<const parser::SymName *> &names) {
  std::visit(
      common::visitors{
          [&](const parser::DuTypeDefn *defn) {
            names.push_back(defn->name);
            for (const parser::Constructor *constructor : defn->constructors) {
              names.push_back(constructor->name);
              for (const parser::ConstructorArg *argument :
                  constructor->arguments) {
                if (argument->field) {
                  names.push_back(argument->field);
                }
              }
            }
          },
          [&](const parser::EquivalenceTypeDefn *defn) {
            names.push_back(defn->name);
          },
          [&](const parser::AbstractTypeDecl *decl) {
            names.push_back(decl->name);
          },
          [&](const parser::SolverTypeDefn *defn) {
            names.push_back(defn->name);
          },
          [&](const parser::InstDefn *defn) { names.push_back(defn->name); },
          [&](const parser::ModeDefn *defn) { names.push_back(defn->name); },
          [&](const parser::PredDecl *decl) { names.push_back(decl->name); },
          [&](const parser::ModeDecl *decl) { names.push_back(decl->name); },
          [&](const parser::TypeclassDecl *decl) {
            names.push_back(decl->name);
            for (const parser::ClassMethod &method : decl->methods) {
              std::visit(
                  [&](const auto *m) { names.push_back(m->name); }, method);
            }
          },
          [](const auto *) {},
      },
      item);
}

// The pragma that `item` is, if it is one that may not be in the interface
// section, and its tokens. The reference manual says so only of
// foreign_export_enum ("Using Mercury enumerations in foreign code"); mmc
// reports each of these as "`:- pragma inline' declaration in module
// interface", and accepts there the termination pragmas, obsolete,
// type_spec, foreign_type, foreign_import_module and source_file (design
// document, "Where mmc and the manual disagree").
std::optional<std::pair<std::string, parser::TokenRange>>
ImplementationOnlyPragma(const parser::Item &item) {
  using Result = std::optional<std::pair<std::string, parser::TokenRange>>;
  return common::visit(
      common::visitors{
          [](const parser::PredPragma *pragma) -> Result {
            switch (pragma->kind) {
            case parser::PredPragmaKind::Terminates:
            case parser::PredPragmaKind::DoesNotTerminate:
            case parser::PredPragmaKind::CheckTermination:
              return std::nullopt;
            default:
              return std::pair{
                  common::SnakeName(parser::EnumToString(pragma->kind)),
                  pragma->tokens};
            }
          },
          [](const parser::TablingPragma *pragma) -> Result {
            return std::pair{
                common::SnakeName(parser::EnumToString(pragma->method)),
                pragma->tokens};
          },
          [](const parser::FactTablePragma *pragma) -> Result {
            return std::pair{std::string{"fact_table"}, pragma->tokens};
          },
          [](const parser::RequireFeatureSetPragma *pragma) -> Result {
            return std::pair{std::string{"require_feature_set"},
                pragma->tokens};
          },
          [](const parser::ForeignDeclPragma *pragma) -> Result {
            return std::pair{std::string{"foreign_decl"}, pragma->tokens};
          },
          [](const parser::ForeignCodePragma *pragma) -> Result {
            return std::pair{std::string{"foreign_code"}, pragma->tokens};
          },
          [](const parser::ForeignProcPragma *pragma) -> Result {
            return std::pair{std::string{"foreign_proc"}, pragma->tokens};
          },
          [](const parser::ForeignEnumPragma *pragma) -> Result {
            return std::pair{std::string{"foreign_enum"}, pragma->tokens};
          },
          [](const parser::ForeignExportEnumPragma *pragma) -> Result {
            return std::pair{std::string{"foreign_export_enum"},
                pragma->tokens};
          },
          [](const parser::ForeignExportPragma *pragma) -> Result {
            return std::pair{std::string{"foreign_export"}, pragma->tokens};
          },
          [](const auto *) -> Result { return std::nullopt; },
      },
      item);
}

bool IsTypeDefinition(const Declaration &declaration) {
  return std::holds_alternative<const parser::DuTypeDefn *>(declaration) ||
      std::holds_alternative<const parser::EquivalenceTypeDefn *>(
          declaration) ||
      std::holds_alternative<const parser::SolverTypeDefn *>(declaration);
}

// The kind of a type's definition, as mmc names it when it is incompatible
// with a declaration.
const char *DefinitionKind(const Declaration &declaration) {
  if (std::holds_alternative<const parser::DuTypeDefn *>(declaration)) {
    return "a discriminated union type";
  }
  if (std::holds_alternative<const parser::EquivalenceTypeDefn *>(
          declaration)) {
    return "an equivalence type";
  }
  if (std::holds_alternative<const parser::SolverTypeDefn *>(declaration)) {
    return "a solver type";
  }
  return "a foreign type";
}
} // namespace

// A type, unless it is a duplicate, whose constructors are then not the
// type's.
const Symbol *Resolver::DeclareType(ModuleSymbols &symbols,
    const parser::SymName &name, std::size_t arity, Declaration declaration,
    bool exported, const parser::TokenSequence &tokens) {
  if (Duplicate(symbols, SymbolKind::Type, name.name, arity, declaration,
          NameSource(tokens, name))) {
    return nullptr; // its constructors are not the type's
  }
  return &symbols.Add(SymbolKind::Type, name.name, arity, declaration,
      NameSource(tokens, name), exported);
}

void Resolver::DeclarePredicate(ModuleSymbols &symbols,
    const parser::PredDecl &decl, const Symbol *owner, bool exported,
    const parser::TokenSequence &tokens) {
  if (decl.withType) {
    // Its arity depends on its type's, which is known once the module's
    // types are.
    pending_.push_back({&symbols, &decl, exported, owner, &tokens});
    return;
  }
  SymbolKind kind{decl.kind == parser::PredOrFunc::Function
          ? SymbolKind::Function
          : SymbolKind::Predicate};
  if (Duplicate(symbols, kind, decl.name->name, decl.arguments.size(), &decl,
          NameSource(tokens, *decl.name), owner)) {
    return;
  }
  symbols.Add(decl.kind == parser::PredOrFunc::Function ? SymbolKind::Function
                                                        : SymbolKind::Predicate,
      decl.name->name, decl.arguments.size(), &decl,
      NameSource(tokens, *decl.name), exported, owner);
}

void Resolver::Declare(ModuleSymbols &symbols, const parser::Item &item,
    bool exported, const parser::TokenSequence &tokens) {
  std::visit(
      common::visitors{
          [&](const parser::DuTypeDefn *defn) {
            const Symbol *owned{DeclareType(symbols, *defn->name,
                defn->parameters.size(), defn, exported, tokens)};
            if (!owned) {
              return;
            }
            const Symbol &owner{*owned};
            // "It is an error for two fields in the same type to have the
            // same label" (reference manual, "Discriminated unions").
            llvm::StringMap<parser::CharBlock> labels;
            for (const parser::Constructor *constructor : defn->constructors) {
              symbols.Add(SymbolKind::Constructor, constructor->name->name,
                  constructor->arguments.size(), constructor,
                  NameSource(tokens, *constructor->name), exported, &owner);
              for (const parser::ConstructorArg *argument :
                  constructor->arguments) {
                if (!argument->field) {
                  continue;
                }
                parser::CharBlock source{NameSource(tokens, *argument->field)};
                auto [first, added]{
                    labels.try_emplace(argument->field->name, source)};
                if (!added) {
                  if (&symbols == own_) {
                    std::string text;
                    llvm::raw_string_ostream os{text};
                    os << owner;
                    messages_
                        .Say(source,
                            "field %s occurs more than once in %s"_err_en_US,
                            argument->field->name.str(), os.str())
                        .Attach(first->second,
                            "it first occurs here"_because_en_US);
                  }
                } else {
                  symbols.Add(SymbolKind::Field, argument->field->name, 1,
                      constructor, source, exported, &owner);
                  symbols.Add(SymbolKind::FieldUpdate,
                      (argument->field->name + " :=").str(), 2, constructor,
                      source, exported, &owner);
                }
              }
            }
          },
          [&](const parser::EquivalenceTypeDefn *defn) {
            DeclareType(symbols, *defn->name, defn->parameters.size(), defn,
                exported, tokens);
          },
          [&](const parser::AbstractTypeDecl *decl) {
            DeclareType(symbols, *decl->name, decl->parameters.size(), decl,
                exported, tokens);
          },
          [&](const parser::ForeignTypePragma *pragma) {
            DeclareType(symbols, *pragma->name, pragma->parameters.size(),
                pragma, exported, tokens);
          },
          [&](const parser::SolverTypeDefn *defn) {
            if (exported && &symbols == own_) {
              // mmc: "a solver type such as `t'/0 may be defined (as
              // opposed to declared) only in the implementation section."
              messages_.Say(NameSource(tokens, *defn->name),
                  "the solver type %s/%zu may be defined only in the implementation section; the interface may declare it abstractly"_err_en_US,
                  defn->name->name.str(), defn->parameters.size());
            }
            DeclareType(symbols, *defn->name, defn->parameters.size(), defn,
                exported, tokens);
          },
          [&](const parser::PredDecl *decl) {
            DeclarePredicate(symbols, *decl, nullptr, exported, tokens);
          },
          [&](const parser::ProcessDecl *decl) {
            // Its predicates are items of their own (ExpandProcesses).
            if (decl->spawnDecl) {
              spawnDecls_.insert(decl->spawnDecl);
            }
            if (decl->spawnAtDecl) {
              spawnAtKinds_[decl->spawnAtDecl] = decl;
            }
          },
          [&](const parser::InstDefn *defn) {
            if (!Duplicate(symbols, SymbolKind::Inst, defn->name->name,
                    defn->parameters.size(), defn,
                    NameSource(tokens, *defn->name))) {
              symbols.Add(SymbolKind::Inst, defn->name->name,
                  defn->parameters.size(), defn,
                  NameSource(tokens, *defn->name), exported);
            }
          },
          [&](const parser::ModeDefn *defn) {
            if (!Duplicate(symbols, SymbolKind::Mode, defn->name->name,
                    defn->parameters.size(), defn,
                    NameSource(tokens, *defn->name))) {
              symbols.Add(SymbolKind::Mode, defn->name->name,
                  defn->parameters.size(), defn,
                  NameSource(tokens, *defn->name), exported);
            }
          },
          [&](const parser::TypeclassDecl *decl) {
            const Symbol &owner{symbols.Add(SymbolKind::Typeclass,
                decl->name->name, decl->parameters.size(), decl,
                NameSource(tokens, *decl->name), exported)};
            for (const parser::ClassMethod &method : decl->methods) {
              if (const auto *pred{
                      std::get_if<const parser::PredDecl *>(&method)}) {
                DeclarePredicate(symbols, **pred, &owner, exported, tokens);
              }
            }
          },
          [](const auto *) {},
      },
      item);
}

bool Resolver::Duplicate(const ModuleSymbols &symbols, SymbolKind kind,
    llvm::StringRef name, unsigned arity, Declaration declaration,
    parser::CharBlock source, const Symbol *owner) {
  if (&symbols != own_) {
    return false; // an imported module's are its own business
  }
  for (const Symbol *symbol : symbols.Lookup(name)) {
    if (symbol->kind != kind || symbol->arity != arity) {
      continue;
    }
    std::string text;
    llvm::raw_string_ostream os{text};
    os << *symbol;
    // The later in the source is the duplicate: a declaration with
    // `with_type` is declared after the others.
    parser::CharBlock first{symbol->source}, second{source};
    if (second.begin() < first.begin()) {
      std::swap(first, second);
    }
    switch (kind) {
    case SymbolKind::Predicate:
    case SymbolKind::Function:
      if (!std::holds_alternative<const parser::PredDecl *>(
              symbol->declaration)) {
        continue;
      }
      if (owner && symbol->owner == owner) {
        return true; // a type class defined twice, which is reported
      }
      // A process kind declared twice, which its predicate's duplicate
      // reports, also declares its spawn predicates twice, whose names no
      // program writes (parser::ProcessDecl).
      if (name.starts_with(parser::kSpawnPrefix) ||
          name.starts_with(parser::kSpawnAtPrefix) ||
          name.starts_with(parser::kServePrefix)) {
        return true;
      }
      // mmc: "pred `m.p'/1 multiply defined".
      messages_
          .Say(second, "%s is declared more than once"_err_en_US, os.str())
          .Attach(first, "it is first declared here"_because_en_US);
      return true;
    case SymbolKind::Type:
      if (IncompatibleSolver(*symbol, declaration, source, os.str())) {
        return false;
      }
      if (IsTypeDefinition(declaration) &&
          IsTypeDefinition(symbol->declaration)) {
        bool solver{std::holds_alternative<const parser::SolverTypeDefn *>(
            declaration)};
        if (solver !=
            std::holds_alternative<const parser::SolverTypeDefn *>(
                symbol->declaration)) {
          // mmc: "this definition of `t'/0 is incompatible with the solver
          // type definition", at the other.
          parser::CharBlock other{solver ? symbol->source : source};
          parser::CharBlock defn{solver ? source : symbol->source};
          messages_
              .Say(other,
                  "%s is defined both as a solver type and as another type"_err_en_US,
                  os.str())
              .Attach(defn, "the solver type is defined here"_because_en_US);
          return true;
        }
        bool equivalence{std::holds_alternative<
            const parser::EquivalenceTypeDefn *>(declaration)};
        if (equivalence !=
            std::holds_alternative<const parser::EquivalenceTypeDefn *>(
                symbol->declaration)) {
          // mmc: "this definition of `t'/0 is incompatible with the
          // equivalence type definition", at the other.
          parser::CharBlock union_{equivalence ? symbol->source : source};
          parser::CharBlock other{equivalence ? source : symbol->source};
          messages_
              .Say(union_,
                  "%s is defined both as a discriminated union type and as an equivalence type"_err_en_US,
                  os.str())
              .Attach(other, "the equivalence is defined here"_because_en_US);
        } else {
          // mmc: "duplicate discriminated union type definition".
          messages_
              .Say(second, "%s is defined more than once"_err_en_US, os.str())
              .Attach(first, "it is first defined here"_because_en_US);
        }
        return true;
      }
      if (std::holds_alternative<const parser::AbstractTypeDecl *>(
              declaration) &&
          std::holds_alternative<const parser::AbstractTypeDecl *>(
              symbol->declaration)) {
        // mmc: "duplicate abstract type declaration".
        messages_
            .Say(second, "%s is declared abstractly more than once"_warn_en_US,
                os.str())
            .Attach(first, "it is first declared here"_because_en_US);
        return true;
      }
      return false;
    case SymbolKind::Inst:
    case SymbolKind::Mode:
      // mmc: "duplicate inst definition", "duplicate mode definition".
      messages_.Say(second, "%s is defined more than once"_err_en_US, os.str())
          .Attach(first, "it is first defined here"_because_en_US);
      return true;
    default:
      return false;
    }
  }
  return false;
}

bool Resolver::IncompatibleSolver(const Symbol &symbol,
    const Declaration &declaration, parser::CharBlock source,
    const std::string &type) {
  const auto *const *abstract{
      std::get_if<const parser::AbstractTypeDecl *>(&symbol.declaration)};
  const Declaration *defn{&declaration};
  parser::CharBlock declSource{symbol.source}, defnSource{source};
  if (!abstract) {
    abstract = std::get_if<const parser::AbstractTypeDecl *>(&declaration);
    defn = &symbol.declaration;
    std::swap(declSource, defnSource);
  }
  if (!abstract ||
      !(IsTypeDefinition(*defn) ||
          std::holds_alternative<const parser::ForeignTypePragma *>(*defn))) {
    return false;
  }
  bool solver{std::holds_alternative<const parser::SolverTypeDefn *>(*defn)};
  if ((*abstract)->solver == solver) {
    return false;
  }
  // mmc: "this solver type declaration of `t'/0 is incompatible with the
  // discriminated union type definition in the implementation section",
  // "this declaration of `t'/0 is incompatible with the solver type
  // definition".
  messages_
      .Say(declSource,
          solver
              ? "the declaration of %s is not of a solver type, but its definition is"_err_en_US
              : "the declaration of %s is of a solver type, but its definition is of %s"_err_en_US,
          type, DefinitionKind(*defn))
      .Attach(defnSource, "the definition is here"_because_en_US);
  return true;
}

namespace {
// Adds a module to a scope; one already visible there is visible the less
// restricted way of the two.
void AddVisible(Visibility &scope, const Visible &visible) {
  for (Visible &v : scope) {
    if (v.symbols == visible.symbols) {
      v.qualifiedOnly &= visible.qualifiedOnly;
      v.exportedOnly &= visible.exportedOnly;
      return;
    }
  }
  scope.push_back(visible);
}
} // namespace

ModuleSymbols &Resolver::Symbols(const ModuleInterface &module) {
  // A module that imports the module compiled sees its own symbols.
  if (&module == loader_.Self()) {
    return *result_.module_;
  }
  if (auto it{result_.imported_.find(&module)};
      it != result_.imported_.end()) {
    return *it->second;
  }
  auto owned{std::make_unique<ModuleSymbols>(module.name, module.tokens)};
  ModuleSymbols &symbols{*owned};
  result_.imported_[&module] = std::move(owned);
  for (const parser::Item &item : module.items) {
    Declare(symbols, item, true, *module.tokens);
  }
  // An ancestor's implementation declarations, which only its descendants
  // see: an abstract type's definition is the symbol's declaration, as in
  // the module's own compile.
  for (const parser::Item &item : module.implementationItems) {
    Declare(symbols, item, false, *module.tokens);
  }
  DeclareWithTypes(symbols,
      module.ancestor ? ImplementationScope(module) : InterfaceScope(module));
  return symbols;
}

void Resolver::DeclareWithTypes(
    ModuleSymbols &symbols, const Visibility &scope) {
  std::vector<Pending> rest;
  for (const Pending &p : pending_) {
    if (p.symbols != &symbols) {
      rest.push_back(p);
      continue;
    }
    const parser::PredDecl &decl{*p.decl};
    unsigned arity(decl.arguments.size());
    std::optional<unsigned> added{WithTypeArity(*decl.withType, scope, 0)};
    if (!added) {
      messages_.Say(parser::CharBlock{
                        p.tokens->tokens[decl.tokens.first].spelling.begin(),
                        p.tokens->tokens[decl.tokens.last].spelling.end()},
          "the type of %s must be a %s type"_err_en_US, decl.name->name.str(),
          decl.kind == parser::PredOrFunc::Function ? "func" : "pred");
    }
    SymbolKind kind{decl.kind == parser::PredOrFunc::Function
            ? SymbolKind::Function
            : SymbolKind::Predicate};
    parser::CharBlock source{
        p.tokens->tokens[decl.name->tokens.first].spelling.begin(),
        p.tokens->tokens[decl.name->tokens.last].spelling.end()};
    if (Duplicate(symbols, kind, decl.name->name, arity + added.value_or(0),
            &decl, source, p.owner)) {
      continue;
    }
    symbols.Add(kind, decl.name->name, arity + added.value_or(0), &decl,
        source, p.exported, p.owner);
  }
  pending_ = std::move(rest);
}

// The number of arguments of the higher-order type `type` is, through
// equivalences, or nothing if it is not one.
std::optional<unsigned> Resolver::WithTypeArity(
    const parser::Type &type, const Visibility &scope, int depth) {
  if (const auto *higher{std::get_if<const parser::HigherOrderType *>(&type)}) {
    return (*higher)->arguments.size();
  }
  const auto *named{std::get_if<const parser::NamedType *>(&type)};
  if (!named || depth > 50) {
    return std::nullopt;
  }
  for (const Symbol *symbol : Lookup(*(*named)->name, NameUse::Type,
           (*named)->arguments.size(), scope)) {
    const auto *defn{
        std::get_if<const parser::EquivalenceTypeDefn *>(&symbol->declaration)};
    if (!defn) {
      continue;
    }
    // The equivalence's names are in its own module's scope.
    for (const ModuleInterface *module : loader_.modules()) {
      if (module->name == symbol->module) {
        return WithTypeArity((*defn)->type, InterfaceScope(*module), depth + 1);
      }
    }
    return WithTypeArity((*defn)->type, scope, depth + 1);
  }
  return std::nullopt;
}

namespace {
// The first type of `module`'s implementation section that a type names,
// unqualified or qualified by the module, if it names one.
struct ImplementationTypeFinder {
  const ModuleInterface &module;
  const parser::SymName *found{nullptr};
  void Post(const parser::NamedType &type) {
    const parser::SymName &name{*type.name};
    if (found || (!name.qualifiers.empty() &&
                     llvm::join(name.qualifiers, ".") != module.name)) {
      return;
    }
    if (module.implementationTypes.contains(
            TypeKey(name, type.arguments.size()))) {
      found = &name;
    }
  }
};
} // namespace

void Resolver::ResolveHidden(const ModuleInterface &module) {
  Visibility scope{InterfaceScope(module)};
  for (const ModuleInterface *imported : module.hiddenImports) {
    scope.push_back({&Symbols(*imported), false, true});
  }
  ModuleSymbols &symbols{Symbols(module)};
  own_ = &symbols;
  tokens_ = module.tokens;
  local_ = false;
  for (const parser::EquivalenceTypeDefn *defn : module.hidden) {
    ImplementationTypeFinder finder{module};
    parser::Walk(defn->type, finder);
    if (finder.found) {
      messages_.Say(Source(*finder.found),
          "not yet implemented: module %s's abstract type %s/%zu is an equivalence of %s, a type of its implementation section, which importing modules cannot see"_err_en_US,
          module.name, defn->name->name.str(), defn->parameters.size(),
          finder.found->name.str());
      continue;
    }
    ResolveBelow(*defn, scope, nullptr);
    for (const Symbol *symbol : symbols.Lookup(defn->name->name)) {
      if (symbol->kind == SymbolKind::Type &&
          symbol->arity == defn->parameters.size()) {
        result_.hidden_[symbol] = defn;
      }
    }
  }
}

Visibility Resolver::InterfaceScope(const ModuleInterface &module) {
  Visibility scope{{&Symbols(module), false, true}};
  for (const ModuleInterface *imported : module.imports) {
    AddVisible(scope, {&Symbols(*imported), false, true});
  }
  for (const ModuleInterface *used : module.uses) {
    AddVisible(scope, {&Symbols(*used), true, true});
  }
  AddAncestors(scope, module.name);
  return scope;
}

Visibility Resolver::ImplementationScope(const ModuleInterface &module) {
  Visibility scope{InterfaceScope(module)};
  scope.front().exportedOnly = false;
  for (const ModuleInterface *imported : module.implementationImports) {
    AddVisible(scope, {&Symbols(*imported), false, true});
  }
  for (const ModuleInterface *used : module.implementationUses) {
    AddVisible(scope, {&Symbols(*used), true, true});
  }
  return scope;
}

// Whether the module named `module` is `ancestor` or one of its
// descendants.
static bool WithinModule(llvm::StringRef module, llvm::StringRef ancestor) {
  return module == ancestor ||
      (module.starts_with(ancestor) && module[ancestor.size()] == '.');
}

void Resolver::CheckImportedSubmodule(llvm::StringRef module,
    llvm::StringRef importer, const llvm::StringSet<> &imported,
    parser::CharBlock where) {
  std::vector<std::string> ancestors{AncestorNames(module)};
  for (const std::string &ancestor : ancestors) {
    // A module's own ancestors are visible to it without an import.
    if (!WithinModule(importer, ancestor) && !imported.contains(ancestor)) {
      messages_.Say(where,
          "module %s is imported without its parent module %s, which must be imported too"_err_en_US,
          module.str(), ancestor);
      return;
    }
  }
  if (ancestors.empty()) {
    return;
  }
  const std::string &parent{ancestors.back()};
  const ModuleInterface *loaded{loader_.Find(parent)};
  if (loaded && loaded != loader_.Self() &&
      loaded->implementationChildren.contains(module) &&
      !WithinModule(importer, parent)) {
    messages_.Say(where,
        "module %s is declared in the implementation section of module %s, so only %s and its submodules may import it"_err_en_US,
        module.str(), parent, parent);
  }
}

void Resolver::AddAncestors(Visibility &scope, llvm::StringRef name) {
  std::vector<std::string> ancestors{AncestorNames(name)};
  for (auto it{ancestors.rbegin()}; it != ancestors.rend(); ++it) {
    const ModuleInterface *ancestor{loader_.Find(*it)};
    if (!ancestor) {
      continue;
    }
    if (ancestor == loader_.Self()) {
      // The module compiled, which is complete once its own scopes are.
      if (ownImplementation_) {
        for (const Visible &visible : *ownImplementation_) {
          AddVisible(scope, visible);
        }
      }
      continue;
    }
    AddVisible(scope, {&Symbols(*ancestor), false, false});
    for (const auto *list :
        {&ancestor->imports, &ancestor->implementationImports}) {
      for (const ModuleInterface *imported : *list) {
        AddVisible(scope, {&Symbols(*imported), false, true});
      }
    }
    for (const auto *list : {&ancestor->uses, &ancestor->implementationUses}) {
      for (const ModuleInterface *used : *list) {
        AddVisible(scope, {&Symbols(*used), true, true});
      }
    }
  }
}

namespace {
bool IsKind(
    const Symbol &symbol, SymbolKind kind, unsigned arity, bool anyArity) {
  return symbol.kind == kind && (anyArity || symbol.arity == arity);
}
} // namespace

bool Resolver::Accepts(
    const Symbol &symbol, NameUse use, unsigned arity, bool anyArity) {
  switch (use) {
  case NameUse::Type:
    return IsKind(symbol, SymbolKind::Type, arity, anyArity);
  case NameUse::Inst:
    return IsKind(symbol, SymbolKind::Inst, arity, anyArity);
  case NameUse::Mode:
    return IsKind(symbol, SymbolKind::Mode, arity, anyArity);
  case NameUse::Typeclass:
    return IsKind(symbol, SymbolKind::Typeclass, arity, anyArity);
  case NameUse::Call:
    return IsKind(symbol, SymbolKind::Predicate, arity, anyArity);
  case NameUse::Definition:
    return IsKind(symbol, SymbolKind::Predicate, arity, anyArity) ||
        IsKind(symbol, SymbolKind::Function, arity, anyArity);
  case NameUse::DataTerm:
    // f(X1, ..., Xn) constructs, calls a function of arity n, selects or
    // updates a field, or makes a closure of a predicate or function with
    // more arguments (reference manual, "Higher-order").
    if (anyArity) {
      return symbol.kind != SymbolKind::Type && symbol.kind != SymbolKind::Inst &&
          symbol.kind != SymbolKind::Mode &&
          symbol.kind != SymbolKind::Typeclass;
    }
    switch (symbol.kind) {
    case SymbolKind::Constructor:
    case SymbolKind::Field:
    case SymbolKind::FieldUpdate:
      return symbol.arity == arity;
    case SymbolKind::Function:
    case SymbolKind::Predicate:
      return symbol.arity >= arity;
    default:
      return false;
    }
  }
  return false;
}

void Resolver::LookupIn(const Visible &visible, const parser::SymName &name,
    NameUse use, unsigned arity, bool anyArity,
    llvm::SmallVectorImpl<const Symbol *> &found) {
  for (const Symbol *symbol : visible.symbols->Lookup(name.name)) {
    if ((!visible.exportedOnly || symbol->exported) &&
        Accepts(*symbol, use, arity, anyArity)) {
      found.push_back(symbol);
    }
  }
}

llvm::SmallVector<const Symbol *, 4> Resolver::Lookup(
    const parser::SymName &name, NameUse use, unsigned arity,
    const Visibility &scope, bool anyArity, bool qualifiedOnly) const {
  llvm::SmallVector<const Symbol *, 4> found;
  std::string qualifier{llvm::join(name.qualifiers, ".")};
  for (const Visible &visible : scope) {
    if (!qualifier.empty()) {
      if (Names(visible, qualifier)) {
        LookupIn(visible, name, use, arity, anyArity, found);
      }
    } else if (visible.qualifiedOnly == qualifiedOnly) {
      LookupIn(visible, name, use, arity, anyArity, found);
    }
  }
  if (qualifier.empty() && !qualifiedOnly && use == NameUse::Type) {
    LookupIn(Visible{result_.primitive_.get(), false, false}, name, use, arity,
        anyArity, found);
  }
  if (found.empty() && implicit_.contains(&name)) {
    if (const ModuleSymbols *module{result_.Module(qualifier)}) {
      LookupIn(Visible{module, true, true}, name, use, arity, anyArity, found);
    }
  }
  // A field access function that the field's module declares is used
  // instead of the generated one (reference manual, "User-supplied field
  // access function declarations"); its clauses are the generated ones
  // (desugar.cpp, FieldAccessClauses).
  llvm::erase_if(found, [&](const Symbol *field) {
    return (field->kind == SymbolKind::Field ||
               field->kind == SymbolKind::FieldUpdate) &&
        llvm::any_of(found, [&](const Symbol *function) {
          return function->kind == SymbolKind::Function &&
              function->module == field->module &&
              function->name == field->name && function->arity == field->arity;
        });
  });
  return found;
}

void Resolver::Resolve(const parser::SymName &name, NameUse use,
    unsigned arity, const Visibility &scope, const Visibility *outer) {
  llvm::SmallVector<const Symbol *, 4> found{Lookup(name, use, arity, scope)};
  // 'new f'(...) constructs with an existentially typed constructor f/n
  // (reference manual, "Existentially typed data types"), which may be
  // qualified, as m.'new f'.
  const Symbol *plain{nullptr};
  if (found.empty() && use == NameUse::DataTerm && name.name.starts_with("new ")) {
    parser::SymName constructor{name};
    constructor.name = name.name.drop_front(4);
    for (const Symbol *symbol : Lookup(constructor, use, arity, scope)) {
      if (symbol->kind != SymbolKind::Constructor) {
        continue;
      }
      const auto *decl{
          std::get_if<const parser::Constructor *>(&symbol->declaration)};
      if (decl && !(*decl)->existentialVars.empty()) {
        found.push_back(symbol);
      } else {
        plain = symbol;
      }
    }
  }
  if (found.empty() && reportUndefined_ &&
      !(use == NameUse::DataTerm && IsCharConstant(name, arity))) {
    if (plain && plain->owner) {
      // mmc: "undefined symbol `new plain'/1. Invalid use of `new' on a
      // constructor of type `m.plain'/0 which is not existentially typed."
      messages_
          .Say(Source(name), "undefined %s %s/%u"_err_en_US, Describe(use),
              FullName(name), arity)
          .Attach(Source(name),
              "`new' is only for existentially typed constructors, and %s/%u of type %s.%s/%u is not one"_because_en_US,
              plain->name.str(), arity, plain->owner->module.str(),
              plain->owner->name.str(), plain->owner->arity);
    } else {
      Undefined(name, use, arity, scope, outer);
    }
  }
  llvm::ArrayRef<const Symbol *> candidates{
      result_.arena_.SaveArray(llvm::ArrayRef<const Symbol *>{found})};
  name.candidates = candidates;
  if (local_) {
    result_.names_.push_back(ResolvedName{&name, use, arity, candidates});
  }
}

bool IsCharConstant(const parser::SymName &name, unsigned arity) {
  // One code point: one byte that does not continue a UTF-8 sequence.
  return arity == 0 && name.qualifiers.empty() && !name.name.empty() &&
      llvm::count_if(name.name, [](char c) {
        return (static_cast<unsigned char>(c) & 0xc0) != 0x80;
      }) == 1;
}

bool IsColonForModes(const parser::NamedType &type) {
  return type.name->qualifiers.empty() && type.name->name == ":" &&
      type.arguments.size() == 2;
}

bool Resolver::IsRemoteSpawn(const parser::SymName &name, NameUse use,
    unsigned arity, const Visibility &scope) const {
  llvm::StringRef kind{name.name};
  if (use != NameUse::Call || arity == 0 || !kind.consume_front("spawn_") ||
      !kind.consume_back("_on")) {
    return false;
  }
  std::string qualifier{llvm::join(name.qualifiers, ".")};
  std::string spawn{parser::kSpawnPrefix.str() + kind.str()};
  for (const Visible &visible : scope) {
    if (!qualifier.empty() && !Names(visible, qualifier)) {
      continue;
    }
    for (const Symbol *symbol : visible.symbols->Lookup(spawn)) {
      const auto *decl{
          std::get_if<const parser::PredDecl *>(&symbol->declaration)};
      if (symbol->kind == SymbolKind::Predicate && symbol->arity == arity - 1 &&
          decl && spawnDecls_.contains(*decl)) {
        return true;
      }
    }
  }
  return false;
}

void Resolver::Undefined(const parser::SymName &name, NameUse use,
    unsigned arity, const Visibility &scope, const Visibility *outer) {
  // spawn(Place, Kind(Arguments), Mailbox, !IO), which desugaring made a
  // call of 'spawn_at$Kind' (parser::ProcessDecl), names no kind of that
  // many arguments that receives one message type.
  if (llvm::StringRef kind{name.name};
      use == NameUse::Call && kind.consume_front(parser::kSpawnAtPrefix)) {
    std::string full{kind.str()};
    if (!name.qualifiers.empty()) {
      full = llvm::join(name.qualifiers, ".") + "." + full;
    }
    messages_.Say(Source(name),
        "spawn's second argument must be a process kind applied to its "
        "arguments, but %s/%u is not a process kind that receives one "
        "message type"_err_en_US,
        full, arity - 4);
    return;
  }
  // The functions between a solver type and its representation (reference
  // manual, "Solver type definitions"), which the compiler is to define.
  static constexpr llvm::StringLiteral representations[]{
      "representation of ground ", "representation of any ",
      "representation to ground ", "representation to any "};
  if (use == NameUse::DataTerm && arity == 1 &&
      llvm::any_of(representations, [&](llvm::StringRef prefix) {
        return name.name.starts_with(prefix);
      })) {
    messages_.Say(Source(name), "%s (%s/%u)"_todo_en_US,
        "the representation functions of solver types", FullName(name), arity);
    return;
  }
  // spawn_Kind_on (design document, "Remote spawn") needs remote spawn.
  if (IsRemoteSpawn(name, use, arity, scope)) {
    messages_.Say(Source(name), "%s (%s/%u)"_todo_en_US,
        "spawning a process kind on another node", FullName(name), arity);
    return;
  }
  // mmc: "undefined predicate `p'/1", "undefined symbol `f'/1", "undefined
  // type `t'/0".
  parser::Message &message{messages_.Say(Source(name),
      "undefined %s %s/%u"_err_en_US, Describe(use), FullName(name), arity)};
  std::string qualifier{llvm::join(name.qualifiers, ".")};
  if (!qualifier.empty() &&
      llvm::none_of(scope, [&](const Visible &v) { return Names(v, qualifier); })) {
    bool elsewhere{outer &&
        llvm::any_of(*outer, [&](const Visible &v) { return Names(v, qualifier); })};
    message.Attach(Source(name),
        elsewhere ? "the module %s has not been imported in the interface section"_because_en_US
                  : "the module %s has not been imported"_because_en_US,
        qualifier);
    return;
  }
  if (qualifier.empty() && (name.name == "[|]" || name.name == "[]")) {
    message.Attach(Source(name),
        "the module list has not been imported"_because_en_US);
    return;
  }
  if (qualifier.empty()) {
    auto used{Lookup(name, use, arity, scope, false, true)};
    if (!used.empty()) {
      // mmc: "That symbol is defined in module `string', which does not
      // have an `:- import_module' declaration."
      message.Attach(Source(name),
          "%s is in module %s, which is imported with use_module, so it must be written %s.%s"_because_en_US,
          name.name.str(), used.front()->module.str(),
          used.front()->module.str(), name.name.str());
      return;
    }
  }
  if (outer) {
    if (auto hidden{Lookup(name, use, arity, *outer)}; !hidden.empty()) {
      // mmc: "the type `foo'/0 is not exported, and thus it may not be
      // used in the interface", "(The module `list' has not been imported
      // in the interface.)"
      if (hidden.front()->module == own_->name()) {
        message.Attach(Source(name),
            "%s/%u is not exported, so it may not be used in the interface section"_because_en_US,
            name.name.str(), arity);
      } else {
        message.Attach(Source(name),
            "the module %s has not been imported in the interface section"_because_en_US,
            hidden.front()->module.str());
      }
      return;
    }
  }
  auto others{Lookup(name, use, arity, scope, true)};
  if (!others.empty()) {
    std::string list;
    llvm::raw_string_ostream os{list};
    llvm::interleave(
        others, os, [&](const Symbol *symbol) { os << *symbol; }, ", ");
    message.Attach(Source(name), "there is %s"_because_en_US, list);
  }
}

// An argument of a declaration written Type : Mode, which is the type
// ':'(Type, Mode), when no type ':'/2 is visible: a slip for Type :: Mode.
// Reported as that, at the colon, rather than as the undefined types ':'/2
// and Mode, and as a predicate without modes (check-modes.cpp, which leaves
// the colon's name without candidates to see it).
const parser::NamedType *Resolver::ColonForModes(
    const parser::TypeAndMode &argument, const Visibility &scope) {
  const auto *named{std::get_if<const parser::NamedType *>(&argument.type)};
  if (argument.mode || !named || !IsColonForModes(**named) ||
      !Lookup(*(*named)->name, NameUse::Type, 2, scope).empty()) {
    return nullptr;
  }
  if (reportUndefined_) {
    messages_.Say(Source(*(*named)->name),
        "undefined type ':'/2: an argument's type and its mode are separated by '::', not ':'"_err_en_US);
  }
  return *named;
}

template <typename T>
void Resolver::ResolveBelow(const T &x, const Visibility &scope, const Visibility *outer) {
  struct Visitor {
    Resolver &resolver;
    const Visibility &scope;
    const Visibility *outer;
    bool Pre(const parser::FactOrRule &) { return false; }
    bool Pre(const parser::DcgRule &) { return false; }
    // An argument written Type : Mode, for Type :: Mode, is reported once,
    // and only its Type is resolved (ColonForModes).
    bool Pre(const parser::TypeAndMode &argument) {
      const parser::NamedType *colon{resolver.ColonForModes(argument, scope)};
      if (!colon) {
        return true;
      }
      parser::Walk(colon->arguments[0], *this);
      return false;
    }
    void Post(const parser::NamedType &type) {
      resolver.Resolve(
          *type.name, NameUse::Type, type.arguments.size(), scope, outer);
    }
    bool Pre(const parser::NamedInst &inst) {
      // mmc: "the builtin inst `ground' should only be used with arity
      // zero", and nothing about its arguments.
      if (auto arities{WrongBuiltinInstArity(*inst.name, inst.arguments.size())}) {
        if (resolver.reportUndefined_) {
          resolver.messages_.Say(resolver.Source(*inst.name),
              "the builtin inst %s should only be used with arity %s"_err_en_US,
              inst.name->name.str(), arities->str());
        }
        return false;
      }
      return true;
    }
    void Post(const parser::NamedInst &inst) {
      resolver.Resolve(
          *inst.name, NameUse::Inst, inst.arguments.size(), scope, outer);
    }
    void Post(const parser::NamedMode &mode) {
      resolver.Resolve(
          *mode.name, NameUse::Mode, mode.arguments.size(), scope, outer);
    }
    void Post(const parser::ClassConstraint &constraint) {
      resolver.Resolve(*constraint.name, NameUse::Typeclass,
          constraint.arguments.size(), scope, outer);
    }
  } visitor{*this, scope, outer};
  parser::Walk(x, visitor);
}

void Resolver::ResolveItem(const parser::Item &item, const Visibility &scope,
    const Visibility *outer, bool local, const parser::TokenSequence &tokens) {
  tokens_ = &tokens;
  local_ = local;
  std::visit(
      common::visitors{
          [&](const parser::ModeDecl *decl) {
            // A mode declaration is for a predicate or function of the
            // module's own; mode checking reports one without a
            // declaration, as mmc does.
            Visibility own{{own_, false, false}};
            reportUndefined_ = false;
            Resolve(*decl->name, NameUse::Definition, decl->arguments.size(),
                own);
            reportUndefined_ = true;
            ResolveBelow(*decl, scope, outer);
          },
          [&](const parser::InstDefn *defn) {
            if (defn->forType) {
              Resolve(*defn->forType->name, NameUse::Type,
                  defn->forType->arity, scope, outer);
            }
            ResolveBelow(*defn, scope, outer);
          },
          [&](const parser::InstanceDecl *decl) {
            Resolve(*decl->name, NameUse::Typeclass, decl->types.size(), scope,
                outer);
            ResolveBelow(*decl, scope, outer);
          },
          [&](const parser::FactOrRule *) {},
          [&](const parser::DcgRule *) {},
          [&](const parser::ImportDecl *) {},
          [&](const auto *x) { ResolveBelow(*x, scope, outer); },
      },
      item);
}

void Resolver::ResolveClause(const ClauseForm &clause, const Visibility &scope) {
  unsigned arity(clause.head.size());
  if (clause.kind == parser::PredOrFunc::Function) {
    --arity;
  }
  Visibility own{{own_, false, false}};
  Resolve(*clause.name, NameUse::Definition, arity, own);
  // The modes of a clause for one mode.
  for (const parser::Mode *mode : clause.modes) {
    ResolveBelow(*mode, scope);
  }
  for (const TypeQualification &qualification : clause.typeQualifications) {
    ResolveBelow(qualification.type, scope);
  }
  gpuPlaces_.clear();
  ResolveGoal(clause.body, scope);
}

void Resolver::ResolveMethodClause(
    const MethodClause &method, const Visibility &scope) {
  const ClauseForm &clause{*method.clause};
  unsigned arity(clause.head.size());
  SymbolKind kind{SymbolKind::Predicate};
  if (clause.kind == parser::PredOrFunc::Function) {
    --arity;
    kind = SymbolKind::Function;
  }
  // Type checking reports a method that the type class does not have.
  llvm::SmallVector<const Symbol *, 1> found;
  for (const Symbol *typeclass : method.instance->name->candidates) {
    const ModuleSymbols *symbols{typeclass->module == own_->name()
            ? own_
            : result_.Module(typeclass->module)};
    if (!symbols) {
      continue;
    }
    for (const Symbol *symbol : symbols->Lookup(clause.name->name)) {
      if (symbol->owner == typeclass && symbol->kind == kind &&
          symbol->arity == arity) {
        found.push_back(symbol);
      }
    }
  }
  llvm::ArrayRef<const Symbol *> candidates{
      result_.arena_.SaveArray(llvm::ArrayRef<const Symbol *>{found})};
  clause.name->candidates = candidates;
  result_.names_.push_back(
      ResolvedName{clause.name, NameUse::Definition, arity, candidates});
  if (found.empty()) {
    return; // not checked, so neither are its names
  }
  for (const TypeQualification &qualification : clause.typeQualifications) {
    ResolveBelow(qualification.type, scope);
  }
  ResolveGoal(clause.body, scope);
}

void Resolver::ResolveGoals(
    llvm::ArrayRef<Goal> goals, const Visibility &scope) {
  for (const Goal &goal : goals) {
    ResolveGoal(goal, scope);
  }
}

void Resolver::ResolveGoal(const Goal &goal, const Visibility &scope) {
  std::visit(
      common::visitors{
          [&](const Conj *conj) { ResolveGoals(conj->goals, scope); },
          [&](const Disj *disj) {
            for (const Goal &disjunct : disj->goals) {
              std::size_t known{gpuPlaces_.size()};
              ResolveGoal(disjunct, scope);
              gpuPlaces_.truncate(known);
            }
          },
          [&](const IfThenElse *ite) {
            // The condition's bindings hold in the then branch.
            std::size_t known{gpuPlaces_.size()};
            ResolveGoal(ite->condition, scope);
            ResolveGoal(ite->then, scope);
            gpuPlaces_.truncate(known);
            ResolveGoal(ite->otherwise, scope);
            gpuPlaces_.truncate(known);
          },
          [&](const Not *negation) {
            std::size_t known{gpuPlaces_.size()};
            ResolveGoal(negation->goal, scope);
            gpuPlaces_.truncate(known);
          },
          [&](const Unify *unify) {
            if (unify->isVar) {
              return;
            }
            if (unify->functor.kind == FunctorKind::Name) {
              const parser::SymName &name{*unify->functor.name};
              Resolve(name, NameUse::DataTerm, unify->arguments.size(), scope);
              if (name.candidates.size() == 1 &&
                  name.candidates.front()->kind == SymbolKind::Constructor &&
                  name.candidates.front()->module == "process" &&
                  name.candidates.front()->name == "gpu" &&
                  unify->arguments.size() == 1) {
                gpuPlaces_.push_back(unify->left);
              }
            } else if (unify->functor.kind == FunctorKind::Cons ||
                unify->functor.kind == FunctorKind::Nil) {
              // List syntax names the list module's constructors, which
              // must be visible (mmc: "undefined symbol `[|]'/2").
              bool cons{unify->functor.kind == FunctorKind::Cons};
              const parser::SymName &name{*result_.arena_.Make<parser::SymName>(
                  parser::SymName{unify->tokens, {}, cons ? "[|]" : "[]"})};
              result_.functors_[unify] = &name;
              Resolve(name, NameUse::DataTerm, cons ? 2 : 0, scope);
            } else if (unify->functor.kind == FunctorKind::Tuple) {
              // A tuple, or a constructor '{}' if one is visible.
              const parser::SymName &name{*result_.arena_.Make<parser::SymName>(
                  parser::SymName{unify->tokens, {}, "{}"})};
              llvm::SmallVector<const Symbol *, 4> found{Lookup(
                  name, NameUse::DataTerm, unify->arguments.size(), scope)};
              if (!found.empty()) {
                name.candidates = result_.arena_.SaveArray(
                    llvm::ArrayRef<const Symbol *>{found});
                result_.functors_[unify] = &name;
              }
            } else if (const Lambda * lambda{unify->functor.lambda}) {
              for (const std::optional<parser::Mode> &mode : lambda->modes) {
                if (mode) {
                  ResolveBelow(*mode, scope);
                }
              }
              std::size_t known{gpuPlaces_.size()};
              ResolveGoal(lambda->body, scope);
              gpuPlaces_.truncate(known);
            }
          },
          [&](const Call *call) {
            // An event is not a predicate.
            if (!call->event) {
              Resolve(*call->name, NameUse::Call, call->arguments.size(), scope);
              CheckSpawnPlace(*call);
            }
          },
          [&](const HOCall *) {},
          [&](const Scope *s) { ResolveGoal(s->goal, scope); },
          [&](const Atomic *atomic) {
            for (const AtomicAlternative &alternative : atomic->alternatives) {
              ResolveGoal(alternative.goal, scope);
            }
          },
          [&](const Loop *loop) {
            // foreach names the list type, which must be visible, as list
            // syntax names its constructors.
            for (const LoopIterator &iterator : loop->iterators) {
              if (iterator.kind == parser::LoopIteratorKind::Foreach) {
                const parser::SymName &name{
                    *result_.arena_.Make<parser::SymName>(
                        parser::SymName{iterator.tokens, {}, "[|]"})};
                result_.lists_[&iterator] = &name;
                reportUndefined_ = false;
                Resolve(name, NameUse::DataTerm, 2, scope);
                reportUndefined_ = true;
                if (name.candidates.empty()) {
                  messages_.Say(Source(name),
                      "%s needs the list module, which is not imported"_err_en_US,
                      Source(name).ToString());
                }
              }
            }
            ResolveGoal(loop->body, scope);
          },
      },
      goal);
}

void Resolver::CheckSpawnPlace(const Call &call) {
  if (call.name->candidates.size() != 1 || call.arguments.empty() ||
      !llvm::is_contained(gpuPlaces_, call.arguments.front())) {
    return;
  }
  const auto *decl{std::get_if<const parser::PredDecl *>(
      &call.name->candidates.front()->declaration)};
  if (!decl) {
    return;
  }
  auto found{spawnAtKinds_.find(*decl)};
  if (found == spawnAtKinds_.end() || found->second->onGpu) {
    return;
  }
  const parser::ProcessDecl &kind{*found->second};
  std::string name{kind.name.str()};
  if (llvm::StringRef module{call.name->candidates.front()->module};
      !module.empty()) {
    name = module.str() + "." + name;
  }
  messages_.Say(Source(*call.name),
      "the process kind %s/%zu runs only on the host, but is spawned at a GPU; declare it with 'on gpu', or spawn it at host"_err_en_US,
      name, kind.arguments.size());
}

void Resolver::Run(const parser::ParseTree &tree,
    const parser::TokenSequence &tokens, const SemanticForm &form) {
  implicit_.insert(form.implicitNames.begin(), form.implicitNames.end());
  result_.primitive_ = std::make_unique<ModuleSymbols>("");
  for (const char *name : PrimitiveTypeNames()) {
    result_.primitive_->Add(SymbolKind::Type, name, 0, std::monostate{},
        parser::CharBlock{}, true);
  }
  // The module's own symbols, and the modules each section imports.
  std::string name;
  for (const parser::Item &item : tree.items) {
    if (const auto *module{std::get_if<const parser::ModuleDecl *>(&item)}) {
      name = FullName(*(*module)->name);
      break;
    }
  }
  CheckModuleStart(messages_, tokens, tree.items, name);
  result_.module_ = std::make_unique<ModuleSymbols>(name, &tokens);
  ModuleSymbols &own{*result_.module_};
  own_ = &own;
  Visibility interface{{&own, false, true}}, implementation{{&own, false, false}};
  ownImplementation_ = &implementation;
  // The modules the module imports or uses, in either section, for the
  // checks of imported submodules.
  llvm::StringSet<> imported;
  for (const parser::Item &item : tree.items) {
    if (const auto *decl{std::get_if<const parser::ImportDecl *>(&item)};
        decl && (*decl)->kind != parser::ImportKind::IncludeModule) {
      for (const parser::SymName *module : (*decl)->modules) {
        imported.insert(FullName(*module));
      }
    }
  }
  bool inInterface{false}, named{false};
  for (const parser::Item &item : tree.items) {
    if (const auto *module{std::get_if<const parser::ModuleDecl *>(&item)}) {
      if (named) {
        // Its items would otherwise be read as the parent's.
        ReportNestedSubmodule(messages_, NameSource(tokens, *(*module)->name),
            name, *(*module)->name, inInterface);
        break;
      }
      named = true;
    } else if (const auto *end{
                   std::get_if<const parser::EndModuleDecl *>(&item)}) {
      // mmc: "Error: this `:- end_module' declaration for `other' is not
      // for the module at whose end it appears, which is `m'." The name
      // need not be fully qualified (reference manual, "Nested
      // submodules"): it may be the module's last components.
      std::string ended{FullName(*(*end)->name)};
      if (ended != name && !llvm::StringRef{name}.ends_with("." + ended)) {
        messages_.Say(NameSource(tokens, *(*end)->name),
            "this end_module declaration names %s, but it ends module %s"_err_en_US,
            FullName(*(*end)->name), name);
      }
    } else if (const auto *section{
                   std::get_if<const parser::SectionDecl *>(&item)}) {
      inInterface = (*section)->section == parser::Section::Interface;
    } else if (inInterface &&
        (std::holds_alternative<const parser::FactOrRule *>(item) ||
            std::holds_alternative<const parser::DcgRule *>(item))) {
      // mmc: "Error: clause for predicate `p'/1 in module interface."
      parser::TokenRange range{common::visit(
          [](const auto *x) { return x->tokens; }, item)};
      messages_.Say(
          parser::CharBlock{tokens.tokens[range.first].spelling.begin(),
              tokens.tokens[range.last].spelling.end()},
          "a clause may not be in the interface section"_err_en_US);
    } else if (const auto *decl{
                   std::get_if<const parser::ImportDecl *>(&item)}) {
      if ((*decl)->kind == parser::ImportKind::IncludeModule) {
        result_.hasSubmodules_ = true;
        continue;
      }
      bool use{(*decl)->kind == parser::ImportKind::UseModule};
      for (const parser::SymName *module : (*decl)->modules) {
        CheckImportedSubmodule(
            FullName(*module), name, imported, NameSource(tokens, *module));
        if (const ModuleInterface * loaded{loader_.Find(FullName(*module))}) {
          Visible visible{&Symbols(*loaded), use, true};
          AddVisible(implementation, visible);
          if (inInterface) {
            AddVisible(interface, visible);
          }
        }
      }
    } else {
      // mmc: "module qualifier in definition does not match preceding
      // `:- module' declaration". A qualifier names the module, fully or
      // by its last components.
      llvm::SmallVector<const parser::SymName *, 8> defined;
      DefinedNames(item, defined);
      for (const parser::SymName *each : defined) {
        if (each && !each->qualifiers.empty()) {
          std::string qualifier{llvm::join(each->qualifiers, ".")};
          llvm::StringRef module{name};
          if (module != qualifier && !module.ends_with("." + qualifier)) {
            messages_.Say(NameSource(tokens, *each),
                "the module qualifier %s does not name this module, %s"_err_en_US,
                qualifier, name);
          }
        }
      }
      Declare(own, item, inInterface, tokens);
    }
  }
  if (name != "builtin") {
    if (const ModuleInterface * builtin{loader_.Find("builtin")}) {
      Visible visible{&Symbols(*builtin), false, true};
      AddVisible(implementation, visible);
      AddVisible(interface, visible);
    }
  }
  // A submodule sees its ancestors in both its sections.
  AddAncestors(implementation, name);
  AddAncestors(interface, name);
  DeclareWithTypes(own, implementation);
  // A clause for a predicate or function without a declaration declares
  // it, local to the module, since types are inferred for it.
  for (const ClauseForm *clause : form.clauses) {
    unsigned arity(clause->head.size());
    SymbolKind kind{SymbolKind::Predicate};
    if (clause->kind == parser::PredOrFunc::Function) {
      --arity;
      kind = SymbolKind::Function;
    }
    if (llvm::none_of(own.Lookup(clause->name->name), [&](const Symbol *s) {
          return s->kind == kind && s->arity == arity;
        })) {
      own.Add(kind, clause->name->name, arity, std::monostate{},
          parser::CharBlock{tokens.tokens[clause->name->tokens.first]
                                .spelling.begin(),
              tokens.tokens[clause->name->tokens.last].spelling.end()},
          false);
    }
  }
  // The imported interfaces' names, each in its own scope, and those of
  // the ancestors' implementation declarations.
  for (const ModuleInterface *module : loader_.modules()) {
    result_.interfaces_.push_back(module);
    Visibility scope{InterfaceScope(*module)};
    own_ = &Symbols(*module);
    for (const parser::Item &item : module->items) {
      ResolveItem(item, scope, nullptr, false, *module->tokens);
      if (const auto *decl{std::get_if<const parser::InstanceDecl *>(&item)}) {
        result_.instances_.push_back({*decl, module->tokens, false, true});
      }
    }
    if (module->ancestor) {
      Visibility implementationScope{ImplementationScope(*module)};
      for (const parser::Item &item : module->implementationItems) {
        ResolveItem(item, implementationScope, nullptr, false, *module->tokens);
        if (const auto *decl{
                std::get_if<const parser::InstanceDecl *>(&item)}) {
          result_.instances_.push_back({*decl, module->tokens, false, true});
        }
      }
    }
  }
  for (const ModuleInterface *module : loader_.modules()) {
    if (!module->hidden.empty()) {
      ResolveHidden(*module);
    }
  }
  // The module's own names.
  own_ = &own;
  inInterface = false;
  for (const parser::Item &item : tree.items) {
    if (const auto *section{std::get_if<const parser::SectionDecl *>(&item)}) {
      inInterface = (*section)->section == parser::Section::Interface;
    } else {
      ResolveItem(item, inInterface ? interface : implementation,
          inInterface ? &implementation : nullptr, true, tokens);
      if (auto pragma{inInterface ? ImplementationOnlyPragma(item)
                                  : std::nullopt}) {
        // mmc: "Error: `:- pragma inline' declaration in module interface."
        messages_.Say(
            parser::CharBlock{
                tokens.tokens[pragma->second.first].spelling.begin(),
                tokens.tokens[pragma->second.last].spelling.end()},
            "`:- pragma %s' may not be in the interface section"_err_en_US,
            pragma->first);
      }
      if (const auto *decl{
              std::get_if<const parser::InitialiseDecl *>(&item)};
          decl && inInterface) {
        // mmc: "Error: `:- initialise' declaration in module interface."
        messages_.Say(
            parser::CharBlock{
                tokens.tokens[(*decl)->tokens.first].spelling.begin(),
                tokens.tokens[(*decl)->tokens.last].spelling.end()},
            "`:- %s' may not be in the interface section"_err_en_US,
            (*decl)->kind == parser::InitialiseKind::Initialise ? "initialise"
                                                                : "finalise");
      }
      if (const auto *decl{std::get_if<const parser::InstanceDecl *>(&item)}) {
        result_.instances_.push_back({*decl, &tokens, true, inInterface});
      } else if (const auto *decl{
                     std::get_if<const parser::TypeclassDecl *>(&item)}) {
        for (const Symbol *symbol : own.Lookup((*decl)->name->name)) {
          if (symbol->kind == SymbolKind::Typeclass &&
              symbol->arity == (*decl)->parameters.size()) {
            result_.typeclasses_.push_back({*decl, symbol, inInterface});
          }
        }
      }
    }
  }
  tokens_ = &tokens;
  local_ = true;
  for (const ClauseForm *clause : form.clauses) {
    ResolveClause(*clause, implementation);
  }
  for (const MethodClause &method : form.methods) {
    ResolveMethodClause(method, implementation);
  }
}

std::unique_ptr<NameResolution> ResolveNames(const parser::ParseTree &tree,
    const parser::TokenSequence &tokens, const SemanticForm &form,
    ModuleLoader &loader, parser::Messages &messages) {
  auto result{std::make_unique<NameResolution>()};
  Resolver{*result, loader, messages}.Run(tree, tokens, form);
  return result;
}

} // namespace merkurius::semantics
