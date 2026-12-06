//===-- lib/Parser/convert-processes.cpp ------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The converter's rule for process declarations, an extension (design
// document, "Processes and mailboxes"), and the predicates each expands to,
// made as the terms they would be written as and converted as items:
//
//   :- process counter(int) receives counter_msg.
//
//   :- pred counter(int::in, process.mailbox(counter_msg)::in,
//       io.io::di, io.io::uo) is det.
//   :- pred 'spawn$counter'(int::in, process.mailbox(counter_msg)::out,
//       io.io::di, io.io::uo) is det.
//   'spawn$counter'(A1, Mailbox, IO0, IO) :-
//       process.spawn((pred(Self::in, Self0::di, Self1::uo) is det :-
//           m.counter(A1, Self, Self0, Self1)), Mailbox, IO0, IO).
//   :- pred 'spawn_at$counter'(process.place::in, int::in,
//       process.mailbox(counter_msg)::out, io.io::di, io.io::uo) is det.
//   'spawn_at$counter'(Place, A1, Mailbox, IO0, IO) :-
//       ( Place = process.host,
//           m.'spawn$counter'(A1, Mailbox, IO0, IO)
//       ; Place = process.gpu(GPU),
//           process.spawn_host_kind_at_gpu(GPU, "process.spawn",
//               "counter", Mailbox, IO0, IO)
//       ; Place = process.at(Node, Inner),
//           process.spawn_at_node(Node, Inner, "process.spawn", "m",
//               "counter", {A1},
//               (pred(P::in, M::out, S0::di, S1::uo) is det :-
//                   m.'spawn_at$counter'(P, A1, M, S0, S1)),
//               Mailbox, IO0, IO)
//       ).
//   :- pred 'serve$counter'(io.io::di, io.io::uo) is det.
//   'serve$counter'(IO0, IO) :-
//       process.serve_kind("m", "counter",
//           (pred(Place::in, Arguments::in, Mailbox::out, S0::di, S1::uo)
//                   is det :-
//               Arguments = {A1},
//               m.'spawn_at$counter'(Place, A1, Mailbox, S0, S1)),
//           IO0, IO).
//   :- initialise 'serve$counter'/2.
//
// The last three serve spawns from other nodes of a job (docs/INPROGRESS.md,
// Nodes, step 3), and are made only in the module that has the kind's
// clauses; a kind without arguments has process.no_arguments for the
// tuple.
//
// where m is the module. For a kind declared on gpu, the clause's
// second branch spawns it on the GPU instead (docs/INPROGRESS.md, GPU
// processes without omp target, step 4c):
//
//           process.spawn_kernel(GPU, "process.spawn", "m", "counter",
//               process.gpu_words({A1}), Mailbox, IO0, IO)
//
// where code generation makes the words of the tuple of the kind's
// arguments, and a kind without arguments has process.no_gpu_words.
//
// A program does not call them by these names, which an unquoted name cannot
// spell: a call spawn(Place, counter(A1), Mailbox, !IO), with the kind
// written out, is a call of 'spawn_at$counter' (desugar.cpp), as the
// software errors at run time say, by "process.spawn". The names are
// qualified, so that the expansion means the same whatever else the module
// declares; the module must import io and process, as the kind's clauses use
// them.

#include "convert-rules.h"
#include "merkurius/Parser/convert.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include <string>

namespace merkurius::parser {

namespace {

// Makes the terms of a declaration's expansion in the item's arena, each
// with the declaration's tokens, so that an error in one is reported at the
// declaration.
class TermMaker {
public:
  TermMaker(TermArena &arena, TokenRange tokens)
      : arena_{arena}, tokens_{tokens} {}

  const NameTerm *Name(llvm::StringRef name) {
    return arena_.Make<NameTerm>(tokens_, arena_.Save(name));
  }
  const Term *Compound(llvm::StringRef functor,
      llvm::ArrayRef<const Term *> arguments,
      CompoundForm form = CompoundForm::Canonical) {
    if (arguments.empty()) {
      return Name(functor);
    }
    return arena_.Make<CompoundTerm>(
        tokens_, Name(functor), arena_.Save(arguments), form);
  }
  const Term *Infix(llvm::StringRef op, const Term *left, const Term *right) {
    return Compound(op, {left, right}, CompoundForm::Infix);
  }
  const Term *Prefix(llvm::StringRef op, const Term *operand) {
    return Compound(op, {operand}, CompoundForm::Prefix);
  }
  const Term *String(llvm::StringRef value) {
    return arena_.Make<StringTerm>(tokens_, arena_.Save(value));
  }
  const Term *Integer(std::uint64_t value) {
    return arena_.Make<IntegerTerm>(tokens_,
        arena_.Save(llvm::ArrayRef<std::uint64_t>{value}), false, false,
        IntegerSize::Default);
  }
  const Term *Tuple(llvm::ArrayRef<const Term *> elements) {
    return arena_.Make<TupleTerm>(tokens_, arena_.Save(elements));
  }
  const Term *Variable(llvm::StringRef name, unsigned number) {
    return arena_.Make<VariableTerm>(tokens_, arena_.Save(name), number);
  }
  // Type::Mode.
  const Term *Moded(const Term *type, llvm::StringRef mode) {
    return Infix("::", type, Name(mode));
  }
  // The term qualified by the module `qualifiers`, the outermost first:
  // a.b.t as '.'('.'(a, b), t), as the reader reads it.
  const Term *Qualified(
      llvm::ArrayRef<llvm::StringRef> qualifiers, const Term *term) {
    if (qualifiers.empty()) {
      return term;
    }
    const Term *module{Name(qualifiers.front())};
    for (llvm::StringRef qualifier : qualifiers.drop_front()) {
      module = Infix(".", module, Name(qualifier));
    }
    return Infix(".", module, term);
  }
  const Term *IoType() { return Qualified({"io"}, Name("io")); }
  const Term *MailboxType(const Term *message) {
    return Qualified({"process"}, Compound("mailbox", {message}));
  }

private:
  TermArena &arena_;
  TokenRange tokens_;
};

// :- pred Name(Arguments) is det.
const Term &PredDeclTerm(
    TermMaker &make, llvm::StringRef name, llvm::ArrayRef<const Term *> args) {
  return *make.Prefix(":-",
      make.Prefix("pred",
          make.Infix("is", make.Compound(name, args), make.Name("det"))));
}

// The kind's predicate: its arguments, a mailbox for each message type, and
// the io state.
const PredDecl *KindDecl(TermMaker &make, llvm::StringRef name,
    llvm::ArrayRef<const Term *> arguments,
    llvm::ArrayRef<const Term *> received, ConvertState &state) {
  llvm::SmallVector<const Term *, 8> args;
  for (const Term *argument : arguments) {
    args.push_back(make.Moded(argument, "in"));
  }
  for (const Term *message : received) {
    args.push_back(make.Moded(make.MailboxType(message), "in"));
  }
  args.push_back(make.Moded(make.IoType(), "di"));
  args.push_back(make.Moded(make.IoType(), "uo"));
  std::optional<Item> item{ConvertItem(PredDeclTerm(make, name, args), state)};
  return item ? std::get<const PredDecl *>(*item) : nullptr;
}

// The declaration of 'spawn$Kind', for a kind that receives one message type.
const PredDecl *SpawnDecl(TermMaker &make, llvm::StringRef spawnName,
    llvm::ArrayRef<const Term *> arguments, const Term *message,
    ConvertState &state) {
  llvm::SmallVector<const Term *, 8> args;
  for (const Term *argument : arguments) {
    args.push_back(make.Moded(argument, "in"));
  }
  args.push_back(make.Moded(make.MailboxType(message), "out"));
  args.push_back(make.Moded(make.IoType(), "di"));
  args.push_back(make.Moded(make.IoType(), "uo"));
  std::optional<Item> item{
      ConvertItem(PredDeclTerm(make, spawnName, args), state)};
  return item ? std::get<const PredDecl *>(*item) : nullptr;
}

// The module's name and qualifiers, the outermost first.
llvm::SmallVector<llvm::StringRef, 4> ModuleQualifiers(ConvertState &state) {
  llvm::SmallVector<llvm::StringRef, 4> module;
  if (state.module) {
    module.append(
        state.module->qualifiers.begin(), state.module->qualifiers.end());
    module.push_back(state.module->name);
  }
  return module;
}

// Converts a clause made for the declaration, whose variables, `count` of
// them, are its own.
const FactOrRule *ConvertClause(
    const Term *clause, unsigned count, ConvertState &state) {
  const Term *item{state.item};
  unsigned variables{state.variables};
  state.item = clause;
  state.variables = count;
  std::optional<Item> converted{ConvertItem(*clause, state)};
  state.item = item;
  state.variables = variables;
  return converted ? std::get<const FactOrRule *>(*converted) : nullptr;
}

// The clause of 'spawn$Kind', which spawns a process that calls the kind's
// predicate, module-qualified, with the arguments and its mailbox.
const FactOrRule *SpawnClause(TermMaker &make, llvm::StringRef name,
    llvm::StringRef spawnName, std::size_t arity, ConvertState &state) {
  auto count{static_cast<unsigned>(arity)};
  llvm::SmallVector<const Term *, 8> head, call;
  for (unsigned i{0}; i < count; ++i) {
    const Term *variable{make.Variable("A" + std::to_string(i + 1), i)};
    head.push_back(variable);
    call.push_back(variable);
  }
  const Term *mailbox{make.Variable("Mailbox", count)};
  const Term *io0{make.Variable("IO0", count + 1)};
  const Term *io{make.Variable("IO", count + 2)};
  const Term *self{make.Variable("Self", count + 3)};
  const Term *self0{make.Variable("Self0", count + 4)};
  const Term *self1{make.Variable("Self1", count + 5)};
  head.append({mailbox, io0, io});
  call.append({self, self0, self1});
  llvm::SmallVector<llvm::StringRef, 4> module{ModuleQualifiers(state)};
  const Term *lambda{make.Infix(":-",
      make.Infix("is",
          make.Compound("pred",
              {make.Moded(self, "in"), make.Moded(self0, "di"),
                  make.Moded(self1, "uo")}),
          make.Name("det")),
      make.Qualified(module, make.Compound(name, call)))};
  const Term *body{make.Qualified(
      {"process"}, make.Compound("spawn", {lambda, mailbox, io0, io}))};
  const Term *clause{make.Infix(":-", make.Compound(spawnName, head), body)};
  return ConvertClause(clause, count + 6, state);
}

// The declaration of 'spawn_at$Kind', which takes the place first.
const PredDecl *SpawnAtDecl(TermMaker &make, llvm::StringRef spawnAtName,
    llvm::ArrayRef<const Term *> arguments, const Term *message,
    ConvertState &state) {
  llvm::SmallVector<const Term *, 8> args;
  args.push_back(
      make.Moded(make.Qualified({"process"}, make.Name("place")), "in"));
  for (const Term *argument : arguments) {
    args.push_back(make.Moded(argument, "in"));
  }
  args.push_back(make.Moded(make.MailboxType(message), "out"));
  args.push_back(make.Moded(make.IoType(), "di"));
  args.push_back(make.Moded(make.IoType(), "uo"));
  std::optional<Item> item{
      ConvertItem(PredDeclTerm(make, spawnAtName, args), state)};
  return item ? std::get<const PredDecl *>(*item) : nullptr;
}

// A kind's arguments as one value: their tuple, or process.no_arguments.
const Term *ArgumentsTuple(
    TermMaker &make, llvm::ArrayRef<const Term *> arguments) {
  if (arguments.empty()) {
    return make.Qualified({"process"}, make.Name("no_arguments"));
  }
  return make.Tuple(arguments);
}

// The clause of 'spawn_at$Kind': at the host, 'spawn$Kind'; at a GPU, the
// kind's kernel for a kind that runs on a GPU, and otherwise a software error.
const FactOrRule *SpawnAtClause(TermMaker &make, llvm::StringRef name,
    llvm::StringRef spawnName, llvm::StringRef spawnAtName, std::size_t arity,
    bool onGpu, ConvertState &state) {
  auto count{static_cast<unsigned>(arity)};
  const Term *place{make.Variable("Place", 0)};
  llvm::SmallVector<const Term *, 8> head{place}, call;
  for (unsigned i{0}; i < count; ++i) {
    const Term *variable{make.Variable("A" + std::to_string(i + 1), i + 1)};
    head.push_back(variable);
    call.push_back(variable);
  }
  const Term *mailbox{make.Variable("Mailbox", count + 1)};
  const Term *io0{make.Variable("IO0", count + 2)};
  const Term *io{make.Variable("IO", count + 3)};
  const Term *gpu{make.Variable("GPU", count + 4)};
  head.append({mailbox, io0, io});
  call.append({mailbox, io0, io});
  llvm::SmallVector<llvm::StringRef, 4> module{ModuleQualifiers(state)};
  std::string moduleName{llvm::join(module, ".")};
  // What a software error at run time names: the call that the program
  // wrote.
  std::string spawnAt{"process.spawn"};
  const Term *atHost{make.Infix(",",
      make.Infix("=", place, make.Qualified({"process"}, make.Name("host"))),
      make.Qualified(module, make.Compound(spawnName, call)))};
  const Term *spawnAtGpu;
  if (onGpu) {
    const Term *words{count == 0
            ? make.Qualified({"process"}, make.Name("no_gpu_words"))
            : make.Qualified({"process"},
                  make.Compound("gpu_words",
                      {make.Tuple(llvm::ArrayRef(call).take_front(count))}))};
    spawnAtGpu = make.Qualified({"process"},
        make.Compound("spawn_kernel",
            {gpu, make.String(spawnAt), make.String(moduleName),
                make.String(name), words, mailbox, io0, io}));
  } else {
    spawnAtGpu = make.Qualified({"process"},
        make.Compound("spawn_host_kind_at_gpu",
            {gpu, make.String(spawnAt), make.String(name), mailbox, io0, io}));
  }
  const Term *atGpu{make.Infix(",",
      make.Infix(
          "=", place, make.Qualified({"process"}, make.Compound("gpu", {gpu}))),
      spawnAtGpu)};
  // At another node's place: the kind's spawn there, or at this node's,
  // the spawn at the place, which the closure makes.
  const Term *node{make.Variable("Node", count + 5)};
  const Term *inner{make.Variable("Inner", count + 6)};
  const Term *p{make.Variable("P", count + 7)};
  const Term *m{make.Variable("M", count + 8)};
  const Term *s0{make.Variable("S0", count + 9)};
  const Term *s1{make.Variable("S1", count + 10)};
  llvm::SmallVector<const Term *, 8> again{p};
  again.append(call.begin(), call.begin() + count);
  again.append({m, s0, s1});
  const Term *spawnHere{make.Infix(":-",
      make.Infix("is",
          make.Compound("pred",
              {make.Moded(p, "in"), make.Moded(m, "out"),
                  make.Moded(s0, "di"), make.Moded(s1, "uo")}),
          make.Name("det")),
      make.Qualified(module, make.Compound(spawnAtName, again)))};
  const Term *atNode{make.Infix(",",
      make.Infix("=", place,
          make.Qualified({"process"}, make.Compound("at", {node, inner}))),
      make.Qualified({"process"},
          make.Compound("spawn_at_node",
              {node, inner, make.String(spawnAt), make.String(moduleName),
                  make.String(name),
                  ArgumentsTuple(make, llvm::ArrayRef(call).take_front(count)),
                  spawnHere, mailbox, io0, io})))};
  const Term *clause{make.Infix(":-", make.Compound(spawnAtName, head),
      make.Infix(";", atHost, make.Infix(";", atGpu, atNode)))};
  return ConvertClause(clause, count + 11, state);
}

// :- pred 'serve$Kind'(io.io::di, io.io::uo) is det.
const PredDecl *ServeDecl(
    TermMaker &make, llvm::StringRef serveName, ConvertState &state) {
  std::optional<Item> item{ConvertItem(
      PredDeclTerm(make, serveName,
          {make.Moded(make.IoType(), "di"), make.Moded(make.IoType(), "uo")}),
      state)};
  return item ? std::get<const PredDecl *>(*item) : nullptr;
}

// The clause of 'serve$Kind', which starts the kind's server, with a closure
// that spawns the kind at a place from its arguments' tuple.
const FactOrRule *ServeClause(TermMaker &make, llvm::StringRef name,
    llvm::StringRef spawnAtName, llvm::StringRef serveName, std::size_t arity,
    ConvertState &state) {
  auto count{static_cast<unsigned>(arity)};
  const Term *io0{make.Variable("IO0", 0)};
  const Term *io{make.Variable("IO", 1)};
  const Term *place{make.Variable("Place", 2)};
  const Term *arguments{make.Variable("Arguments", 3)};
  const Term *mailbox{make.Variable("Mailbox", 4)};
  const Term *s0{make.Variable("S0", 5)};
  const Term *s1{make.Variable("S1", 6)};
  llvm::SmallVector<const Term *, 8> elements, call{place};
  for (unsigned i{0}; i < count; ++i) {
    elements.push_back(make.Variable("A" + std::to_string(i + 1), 7 + i));
  }
  call.append(elements.begin(), elements.end());
  call.append({mailbox, s0, s1});
  llvm::SmallVector<llvm::StringRef, 4> module{ModuleQualifiers(state)};
  std::string moduleName{llvm::join(module, ".")};
  const Term *lambda{make.Infix(":-",
      make.Infix("is",
          make.Compound("pred",
              {make.Moded(place, "in"), make.Moded(arguments, "in"),
                  make.Moded(mailbox, "out"), make.Moded(s0, "di"),
                  make.Moded(s1, "uo")}),
          make.Name("det")),
      make.Infix(",",
          make.Infix("=", arguments, ArgumentsTuple(make, elements)),
          make.Qualified(module, make.Compound(spawnAtName, call))))};
  const Term *body{make.Qualified({"process"},
      make.Compound("serve_kind",
          {make.String(moduleName), make.String(name), lambda, io0, io}))};
  const Term *clause{
      make.Infix(":-", make.Compound(serveName, {io0, io}), body)};
  return ConvertClause(clause, 7 + count, state);
}

// :- initialise 'serve$Kind'/2.
const InitialiseDecl *ServeInitialise(
    TermMaker &make, llvm::StringRef serveName, ConvertState &state) {
  std::optional<Item> item{ConvertItem(
      *make.Prefix(":-",
          make.Prefix("initialise",
              make.Infix("/", make.Name(serveName), make.Integer(2)))),
      state)};
  return item ? std::get<const InitialiseDecl *>(*item) : nullptr;
}

// The types of `terms`, or none after an error, which is reported.
std::optional<llvm::ArrayRef<Type>> ConvertTypes(
    llvm::ArrayRef<const Term *> terms, ConvertState &state) {
  llvm::SmallVector<Type, 4> types;
  bool ok{true};
  for (const Term *term : terms) {
    if (std::optional<Type> converted{Apply(type, *term, state)}) {
      types.push_back(*converted);
    } else {
      ok = false;
    }
  }
  if (!ok) {
    return std::nullopt;
  }
  return state.arena.SaveArray(llvm::ArrayRef<Type>{types});
}

} // namespace

std::optional<const ProcessDecl *> ProcessRule::Convert(
    const Term &t, ConvertState &state) const {
  // Without -fprocess-declarations, process is not an operator, and
  // :- process(...) is no declaration, as in mmc.
  if (!state.processDeclarations || !state.terms) {
    SayExpected(state, t, "a declaration");
    return std::nullopt;
  }
  const Term *body{
      &StripParentheses(*llvm::cast<CompoundTerm>(t).arguments()[0])};
  bool ok{true}, onGpu{false};
  if (const CompoundTerm *on{AsCompound(*body, "on", 2)}) {
    const Term &place{StripParentheses(*on->arguments()[1])};
    if (!llvm::isa<NameTerm>(place) || FunctorName(place) != "gpu") {
      SayExpected(state, place, "gpu, the place where the process kind runs");
      ok = false;
    }
    onGpu = true;
    body = &StripParentheses(*on->arguments()[0]);
  }
  const CompoundTerm *receives{AsCompound(*body, "receives", 2)};
  if (!receives) {
    SayExpected(state, *body,
        "a process kind, followed by receives and its message types");
    return std::nullopt;
  }
  const Term &kind{StripParentheses(*receives->arguments()[0])};
  const auto *kindCompound{llvm::dyn_cast<CompoundTerm>(&kind)};
  if (!llvm::isa<NameTerm>(kind) &&
      !(kindCompound && kindCompound->form() == CompoundForm::Canonical)) {
    SayExpected(state, kind,
        "a process kind, a name with its argument types, not module-qualified");
    return std::nullopt;
  }
  llvm::ArrayRef<const Term *> argumentTerms;
  if (kindCompound) {
    argumentTerms = kindCompound->arguments();
  }
  // Several message types are separated by ','.
  llvm::SmallVector<const Term *, 2> received;
  const Term *rest{receives->arguments()[1]};
  while (const CompoundTerm *comma{AsCompound(*rest, ",", 2)}) {
    received.push_back(comma->arguments()[0]);
    rest = comma->arguments()[1];
  }
  received.push_back(rest);
  std::optional<llvm::ArrayRef<Type>> arguments{
      ConvertTypes(argumentTerms, state)};
  std::optional<llvm::ArrayRef<Type>> messages{ConvertTypes(received, state)};
  if (!ok || !arguments || !messages) {
    return std::nullopt;
  }
  llvm::StringRef name{state.arena.Save(FunctorName(kind))};
  std::string spawnName{kSpawnPrefix.str() + name.str()};
  TermMaker make{*state.terms, t.tokens()};
  const PredDecl *kindDecl{
      KindDecl(make, name, argumentTerms, received, state)};
  std::string spawnAtName{kSpawnAtPrefix.str() + name.str()};
  std::string serveName{kServePrefix.str() + name.str()};
  const PredDecl *spawnDecl{nullptr}, *spawnAtDecl{nullptr},
      *serveDecl{nullptr};
  const FactOrRule *spawnClause{nullptr}, *spawnAtClause{nullptr},
      *serveClause{nullptr};
  const InitialiseDecl *serveInitialise{nullptr};
  if (received.size() == 1) {
    spawnDecl = SpawnDecl(make, spawnName, argumentTerms, received[0], state);
    spawnClause =
        SpawnClause(make, name, spawnName, argumentTerms.size(), state);
    spawnAtDecl =
        SpawnAtDecl(make, spawnAtName, argumentTerms, received[0], state);
    spawnAtClause = SpawnAtClause(
        make, name, spawnName, spawnAtName, argumentTerms.size(), onGpu, state);
    serveDecl = ServeDecl(make, serveName, state);
    serveClause = ServeClause(
        make, name, spawnAtName, serveName, argumentTerms.size(), state);
    serveInitialise = ServeInitialise(make, serveName, state);
  }
  if (!kindDecl ||
      (received.size() == 1 &&
          (!spawnDecl || !spawnClause || !spawnAtDecl || !spawnAtClause ||
              !serveDecl || !serveClause || !serveInitialise))) {
    return std::nullopt;
  }
  return state.arena.Make<ProcessDecl>(t.tokens(), name, *arguments, *messages,
      onGpu, kindDecl, spawnDecl, spawnClause, spawnAtDecl, spawnAtClause,
      serveDecl, serveClause, serveInitialise);
}

} // namespace merkurius::parser
