//===-- lib/Semantics/symbols.cpp -----------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "merkurius/Semantics/symbols.h"
#include "llvm/ADT/StringExtras.h"

namespace merkurius::semantics {

llvm::ArrayRef<const char *> PrimitiveTypeNames() {
  static constexpr const char *names[]{"int", "int8", "int16", "int32",
      "int64", "uint", "uint8", "uint16", "uint32", "uint64", "float",
      "float32", "float16", "bfloat16", "character", "string"};
  return names;
}

const Symbol &ModuleSymbols::Add(SymbolKind kind, llvm::StringRef name,
    unsigned arity, Declaration declaration, parser::CharBlock source,
    bool exported, const Symbol *owner) {
  std::vector<const Symbol *> &same{byName_[name]};
  for (const Symbol *symbol : same) {
    // Constructors and fields of different types are different symbols:
    // types of one module may share constructors (reference manual,
    // "Discriminated unions").
    if (symbol->kind == kind && symbol->arity == arity &&
        symbol->owner == owner) {
      // A type's or type class's abstract declaration in the interface
      // and its definition in the implementation are one symbol.
      // The symbol's declaration, and its source, are the definition's.
      auto &existing{const_cast<Symbol &>(*symbol)};
      existing.exported |= exported;
      const auto *typeclass{
          std::get_if<const parser::TypeclassDecl *>(&existing.declaration)};
      if (std::holds_alternative<const parser::AbstractTypeDecl *>(
              existing.declaration) ||
          (typeclass && (*typeclass)->abstract)) {
        existing.declaration = declaration;
        existing.source = source;
      }
      return existing;
    }
  }
  auto &symbol{*owned_.emplace_back(std::make_unique<Symbol>(Symbol{kind,
      name_, names_.save(name), arity, declaration, source, exported, owner,
      tokens_}))};
  same.push_back(&symbol);
  order_.push_back(&symbol);
  return symbol;
}

llvm::ArrayRef<const Symbol *> ModuleSymbols::Lookup(
    llvm::StringRef name) const {
  auto it{byName_.find(name)};
  return it == byName_.end() ? llvm::ArrayRef<const Symbol *>{}
                             : llvm::ArrayRef<const Symbol *>{it->second};
}

llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const Symbol &symbol) {
  static constexpr const char *kinds[]{"type", "constructor", "field",
      "field update", "pred", "func", "inst", "mode", "typeclass"};
  os << kinds[static_cast<int>(symbol.kind)] << ' ';
  if (!symbol.module.empty()) {
    os << symbol.module << '.';
  }
  // A name that is not an identifier is quoted, as Merkurius writes it.
  llvm::StringRef name{symbol.name};
  bool plain{!name.empty() && llvm::isLower(name.front()) &&
      llvm::all_of(name, [](char c) { return llvm::isAlnum(c) || c == '_'; })};
  if (plain) {
    os << name;
  } else {
    os << '\'' << name << '\'';
  }
  return os << '/' << symbol.arity;
}

llvm::SmallVector<const Symbol *, 1> PragmaTargets(const ModuleSymbols &own,
    const parser::PredNameArity &pred, std::string *arities) {
  llvm::SmallVector<const Symbol *, 1> targets;
  unsigned arity{pred.nameArity->arity};
  for (const Symbol *symbol : own.Lookup(pred.nameArity->name->name)) {
    if (symbol->kind != SymbolKind::Predicate &&
        symbol->kind != SymbolKind::Function) {
      continue;
    }
    parser::PredOrFunc kind{symbol->kind == SymbolKind::Function
            ? parser::PredOrFunc::Function
            : parser::PredOrFunc::Predicate};
    if (pred.kind && *pred.kind != kind) {
      continue;
    }
    if (symbol->arity != arity) {
      if (arities) {
        *arities +=
            (arities->empty() ? "" : ", ") + std::to_string(symbol->arity);
      }
      continue;
    }
    targets.push_back(symbol);
  }
  return targets;
}

} // namespace merkurius::semantics
