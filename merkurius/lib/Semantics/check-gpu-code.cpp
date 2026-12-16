//===-- lib/Semantics/check-gpu-code.cpp ----------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "merkurius/Semantics/check-gpu-code.h"
#include "merkurius/Parser/parse-tree.h"
#include "merkurius/Semantics/symbols.h"
#include "merkurius/Semantics/types.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Frontend/OpenMP/OMP.h"
#include <optional>
#include <string>
#include <vector>

namespace merkurius::semantics {

using namespace parser::literals;

namespace {

bool IsNamed(const Type &type, llvm::StringRef module, llvm::StringRef name) {
  return type.kind == TypeKind::Named && type.constructor->module == module &&
      type.constructor->name == name;
}

// Whether a type has open terms in it other than as `reported`, the message
// type of the process kind whose body this is, if its declaration was
// reported.
bool MentionsOpenElsewhere(
    const TypeContext &types, const Type *type, const Type *reported) {
  if (!type || type == reported) {
    return false;
  }
  return types.IsOpenOrClosed(type) ||
      llvm::any_of(type->arguments,
          [&](const Type *t) {
            return MentionsOpenElsewhere(types, t, reported);
          }) ||
      MentionsOpenElsewhere(types, type->result, reported);
}

// The first variable of a goal, not counting the goals in it, whose type
// has open terms in it; none if none does. A kind's message type that its
// declaration was reported for does not count, so that its receives do not
// repeat the error.
std::optional<BodyVar> OpenVariable(const TypeContext &types,
    const ProcedureBody &body, const Body &goal, const Type *reported) {
  llvm::SmallVector<BodyVar, 8> vars;
  if (goal.kind == BodyKind::Unify) {
    vars.push_back(goal.left);
    if (goal.isVar) {
      vars.push_back(goal.var);
    }
  }
  if (goal.kind == BodyKind::HOCall) {
    vars.push_back(goal.closure);
  }
  vars.append(goal.arguments.begin(), goal.arguments.end());
  for (BodyVar var : vars) {
    if (MentionsOpenElsewhere(types, body.vars[var].type, reported)) {
      return var;
    }
  }
  return std::nullopt;
}

// A primitive type whose values are one scalar.
bool IsScalar(const Type &type) {
  if (type.kind != TypeKind::Named || !type.constructor->module.empty()) {
    return false;
  }
  llvm::StringRef name{type.constructor->name};
  return name == "int" || name == "uint" || name == "int8" || name == "int16" ||
      name == "int32" || name == "int64" || name == "uint8" ||
      name == "uint16" || name == "uint32" || name == "uint64" ||
      name == "float" || name == "float32" || name == "float16" ||
      name == "bfloat16" || name == "char" || name == "character";
}

bool IsString(const Type &type) {
  return type.kind == TypeKind::Named && type.constructor->module.empty() &&
      type.constructor->name == "string";
}

bool HasVariable(const Type &type) {
  if (type.kind == TypeKind::Variable || type.kind == TypeKind::Existential) {
    return true;
  }
  if (type.result && HasVariable(*type.result)) {
    return true;
  }
  for (const Type *argument : type.arguments) {
    if (HasVariable(*argument)) {
      return true;
    }
  }
  return false;
}

// Where code of the module runs on a GPU: called from a target region; in
// a GPU process's code, on the process's lane; in the body of a distribute
// loop of a GPU process, on a worker team's first wave; and in the body of
// a loop that runs across a team's threads, a parallel do's or a distribute
// parallel do's. Each body is checked once in each.
enum class Context : unsigned { Region, Process, Team, Thread };

class GpuCodeChecker {
public:
  GpuCodeChecker(const parser::TokenSequence &tokens, const ModeChecking &modes,
      const DeterminismChecking &determinism, InstTypes &constructors,
      const TypeContext &types, parser::Messages &messages)
      : tokens_{tokens}, modes_{modes}, determinism_{determinism},
        constructors_{constructors}, types_{types}, messages_{messages} {}

  void Check(const parser::ParseTree &tree);

private:
  parser::CharBlock Source(TokenRange range) const {
    return {tokens_.tokens[range.first].spelling.begin(),
        tokens_.tokens[range.last].spelling.end()};
  }
  // Why a value of the type is not flat, or none if it is. A type variable
  // is flat here: the type it stands for is checked where it is known. An
  // array of mailboxes is flat as a value the code makes, which keeps the
  // handles it was given, but not as a `message`, which a copy could not
  // take whole.
  std::optional<std::string> NotFlat(const Type &, bool message = false);
  // Why a value of the type is not of a fixed size and flat, or none.
  std::optional<std::string> NotFixed(
      const Type &, llvm::SmallVectorImpl<const Type *> &enclosing);
  bool IsEnumeration(const Type &);
  // Whether an array of the type holds its values inline, as flat records,
  // by code generation's rule (lib/CodeGen/Records.h); `path` has the types
  // whose fields are being checked.
  bool IsRecord(const Type &, llvm::SmallVectorImpl<const Type *> &path);
  bool IsRecordField(const Type &, llvm::SmallVectorImpl<const Type *> &path);
  bool IsInlineElement(const Type &);
  std::optional<std::string> NotFixedHeader(const Type &);
  bool IsBlock(const Type &);

  // A body of the module's that runs on a GPU, in the context.
  void Visit(const ProcedureBody &, Context);
  void Walk(const ProcedureBody &, const Body &, Context);
  void CheckValue(const ProcedureBody &, const Body &, BodyVar);
  void CheckMessage(TokenRange where, const Type *message);
  // A GPU process kind's declared message type: open terms are host-only,
  // and otherwise it must be flat.
  void CheckKindMessage(
      const ProcedureBody &, TokenRange where, const Type *message);
  void Call(
      const ProcedureBody &, const Body &, const Procedure *callee, Context);
  void FindLive();
  void CheckProcessLoops();
  bool Visited(const ProcedureBody &body, Context context) const {
    return visited_.contains({&body, static_cast<unsigned>(context)});
  }

  const parser::TokenSequence &tokens_;
  const ModeChecking &modes_;
  const DeterminismChecking &determinism_;
  InstTypes &constructors_;
  const TypeContext &types_;
  parser::Messages &messages_;
  // By body, the contexts it was visited in.
  llvm::DenseSet<std::pair<const ProcedureBody *, unsigned>> visited_;
  // The variables already checked, by body, so each is reported once.
  llvm::DenseSet<std::pair<const ProcedureBody *, BodyVar>> checked_;
  std::vector<std::pair<const ProcedureBody *, Context>> pending_;
  // Where a message was reported, so that a goal reached twice, as in the
  // bodies of two modes of one procedure, is reported once.
  llvm::DenseSet<const char *> reported_;
  // By a GPU process kind's body, its declared message type, if it has open
  // terms in it, which was reported at the declaration.
  llvm::DenseMap<const ProcedureBody *, const Type *> openMessages_;
  // The mailboxes of the GPU kinds' processes themselves, by body.
  llvm::DenseSet<std::pair<const ProcedureBody *, BodyVar>> selves_;
  // The bodies that the module's entry points reach (FindLive).
  llvm::DenseSet<const ProcedureBody *> live_;
};

bool GpuCodeChecker::IsEnumeration(const Type &type) {
  std::vector<ConstructorTypes> constructors;
  if (!constructors_.Constructors(&type, constructors)) {
    return false;
  }
  for (const ConstructorTypes &constructor : constructors) {
    if (!constructor.arguments.empty()) {
      return false;
    }
  }
  return true;
}

// A type of one constructor of two or more fields, none existentially
// typed, of no type parameters, whose constructors are seen here, each
// field a scalar, an enumeration, a notag of one of those, or such a record:
// as RecordRule::IsRecord decides from the type's merk.type_def, whose
// fields are its declaration's, so a type with parameters is none.
bool GpuCodeChecker::IsRecord(
    const Type &type, llvm::SmallVectorImpl<const Type *> &path) {
  if (type.kind != TypeKind::Named || !type.arguments.empty() ||
      IsScalar(type) || IsString(type)) {
    return false;
  }
  for (const Type *outer : path) {
    if (outer->constructor == type.constructor) {
      return false;
    }
  }
  std::vector<ConstructorTypes> constructors;
  if (!constructors_.Constructors(&type, constructors) ||
      constructors.size() != 1 || constructors.front().arguments.size() < 2) {
    return false;
  }
  path.push_back(&type);
  bool record{llvm::all_of(constructors.front().arguments,
      [&](const Type *field) { return IsRecordField(*field, path); })};
  path.pop_back();
  return record;
}

bool GpuCodeChecker::IsRecordField(
    const Type &field, llvm::SmallVectorImpl<const Type *> &path) {
  if (HasVariable(field)) {
    return false;
  }
  if (IsScalar(field)) {
    return true;
  }
  if (field.kind != TypeKind::Named || !field.arguments.empty() ||
      IsString(field)) {
    return false;
  }
  std::vector<ConstructorTypes> constructors;
  if (!constructors_.Constructors(&field, constructors)) {
    return false;
  }
  if (llvm::all_of(constructors, [](const ConstructorTypes &constructor) {
        return constructor.arguments.empty();
      })) {
    return true;
  }
  // A notag: its argument, a number or a word, not a record's cell.
  if (constructors.size() == 1 && constructors.front().arguments.size() == 1) {
    for (const Type *outer : path) {
      if (outer->constructor == field.constructor) {
        return false;
      }
    }
    path.push_back(&field);
    const Type &argument{*constructors.front().arguments.front()};
    bool flat{
        IsRecordField(argument, path) && !IsRecord(argument, path)};
    path.pop_back();
    return flat;
  }
  return IsRecord(field, path);
}

// An array's element that it holds as a scalar, in a word or narrower, or
// inline as a flat record.
bool GpuCodeChecker::IsInlineElement(const Type &element) {
  if (IsScalar(element) || IsEnumeration(element)) {
    return true;
  }
  llvm::SmallVector<const Type *, 4> path;
  return IsRecord(element, path);
}

// Whether two types are the same, by their structure.
static bool SameType(const Type &s, const Type &t) {
  if (&s == &t) {
    return true;
  }
  if (s.kind != t.kind || s.var != t.var || s.constructor != t.constructor ||
      s.arguments.size() != t.arguments.size() || !s.result != !t.result ||
      (s.result && !SameType(*s.result, *t.result))) {
    return false;
  }
  for (auto [a, b] : llvm::zip(s.arguments, t.arguments)) {
    if (!SameType(*a, *b)) {
      return false;
    }
  }
  return true;
}

// Whether a type is one of another's arguments, or a part of one.
static bool PartOf(const Type &part, const Type &whole) {
  for (const Type *argument : whole.arguments) {
    if (SameType(part, *argument) || PartOf(part, *argument)) {
      return true;
    }
  }
  return false;
}

std::optional<std::string> GpuCodeChecker::NotFixed(
    const Type &type, llvm::SmallVectorImpl<const Type *> &enclosing) {
  if (type.kind == TypeKind::Variable) {
    return std::nullopt;
  }
  if (type.kind == TypeKind::Existential) {
    return "it has an existentially quantified type";
  }
  if (type.kind == TypeKind::HigherOrder) {
    return std::string{TypeToString(type)} + " is a higher-order type";
  }
  if (IsScalar(type) || IsNamed(type, "process", "mailbox")) {
    return std::nullopt;
  }
  if (IsString(type) || IsNamed(type, "array", "array")) {
    return std::string{TypeToString(type)} +
        " has no fixed size, which only a whole message may have";
  }
  if (type.kind == TypeKind::Tuple) {
    for (const Type *element : type.arguments) {
      if (auto why{NotFixed(*element, enclosing)}) {
        return why;
      }
    }
    return std::nullopt;
  }
  // A type in its own constructors, unless it is a part of the enclosing
  // type's arguments, as each receive_arms(A, B) of a receive goal's arms
  // (desugar.cpp, DesugarReceive) has a smaller one as B, ending at
  // receive_none: then the nesting ends. list(T) in list(T) does not, nor a
  // type that grows, as t(list(T)) in t(T).
  for (const Type *outer : enclosing) {
    if (outer->constructor == type.constructor && !PartOf(type, *outer)) {
      return std::string{TypeToString(type)} + " is recursive";
    }
  }
  std::vector<ConstructorTypes> constructors;
  if (!constructors_.Constructors(&type, constructors)) {
    return std::string{TypeToString(type)} +
        " is abstract or primitive here, so its representation is unknown";
  }
  enclosing.push_back(&type);
  std::optional<std::string> why;
  for (const ConstructorTypes &constructor : constructors) {
    for (const Type *argument : constructor.arguments) {
      // An existentially quantified variable of the constructor: the type
      // has no variable of its own once it is ground.
      if (!HasVariable(type) && HasVariable(*argument)) {
        why = std::string{TypeToString(type)} +
            " has an existentially typed constructor";
      } else {
        why = NotFixed(*argument, enclosing);
      }
      if (why) {
        break;
      }
    }
    if (why) {
      break;
    }
  }
  enclosing.pop_back();
  return why;
}

std::optional<std::string> GpuCodeChecker::NotFlat(
    const Type &type, bool message) {
  if (IsString(type)) {
    return std::nullopt;
  }
  // What a receive gives: a whole message, or a timeout.
  if (IsNamed(type, "process", "received")) {
    return NotFlat(*type.arguments.front(), message);
  }
  if (IsNamed(type, "array", "array")) {
    const Type &element{*type.arguments.front()};
    if (element.kind == TypeKind::Variable || IsInlineElement(element)) {
      return std::nullopt;
    }
    if (!message && IsNamed(element, "process", "mailbox")) {
      return std::nullopt;
    }
    return std::string{TypeToString(type)} +
        "'s elements are not scalars, enumerations or flat records";
  }
  if (std::optional<std::string> why{NotFixedHeader(type)}; !why) {
    return std::nullopt;
  }
  llvm::SmallVector<const Type *, 4> enclosing;
  return NotFixed(type, enclosing);
}

// Whether a whole value is a fixed part followed by one block: a type with
// constructors, each of whose fields is of a fixed size and flat but for its
// last, which may be a string or an array of scalars or enumerations, as
// `edges(int, array(uint8))`. Why not, or none.
std::optional<std::string> GpuCodeChecker::NotFixedHeader(const Type &type) {
  if (type.kind != TypeKind::Named || HasVariable(type)) {
    return "not a type with constructors";
  }
  std::vector<ConstructorTypes> constructors;
  if (!constructors_.Constructors(&type, constructors)) {
    return "not a type with constructors";
  }
  llvm::SmallVector<const Type *, 4> enclosing{&type};
  for (const ConstructorTypes &constructor : constructors) {
    for (std::size_t i{0}; i < constructor.arguments.size(); ++i) {
      const Type &field{*constructor.arguments[i]};
      // An existentially quantified variable of the constructor, as
      // NotFixed finds.
      if (HasVariable(field)) {
        return std::string{TypeToString(type)} +
            " has an existentially typed constructor";
      }
      if (i + 1 == constructor.arguments.size() && IsBlock(field)) {
        continue;
      }
      if (auto why{NotFixed(field, enclosing)}) {
        return why;
      }
    }
  }
  return std::nullopt;
}

// A string, or an array of scalars, enumerations or flat records: one block.
bool GpuCodeChecker::IsBlock(const Type &type) {
  if (IsString(type)) {
    return true;
  }
  if (!IsNamed(type, "array", "array")) {
    return false;
  }
  return IsInlineElement(*type.arguments.front());
}

void GpuCodeChecker::CheckValue(
    const ProcedureBody &body, const Body &goal, BodyVar var) {
  if (!checked_.insert({&body, var}).second) {
    return;
  }
  const Type *type{body.vars[var].type};
  if (!type || IsNamed(*type, "io", "state")) {
    return;
  }
  if (std::optional<std::string> why{NotFlat(*type)};
      why && reported_.insert(Source(goal.tokens).begin()).second) {
    // A variable that the compiler made is named as a value.
    llvm::StringRef name{body.vars[var].name};
    std::string what{name.starts_with("V_") || name.starts_with("HeadVar__") ||
                name.starts_with("STATE_VARIABLE_")
            ? std::string{"a value"}
            : name.str()};
    messages_.Say(Source(goal.tokens),
        "code of a process kind that runs on a GPU must make only flat values, but this makes %s of type %s: %s"_err_en_US,
        what, TypeToString(*type), *why);
  }
}

void GpuCodeChecker::CheckMessage(TokenRange where, const Type *message) {
  if (!message) {
    return;
  }
  if (std::optional<std::string> why{NotFlat(*message, true)};
      why && reported_.insert(Source(where).begin()).second) {
    messages_.Say(Source(where),
        "a message that code running on a GPU sends or receives must be flat, but this one is of type %s: %s"_err_en_US,
        TypeToString(*message), *why);
  }
}

void GpuCodeChecker::CheckKindMessage(
    const ProcedureBody &body, TokenRange where, const Type *message) {
  if (!types_.MentionsOpen(message)) {
    CheckMessage(where, message);
    return;
  }
  openMessages_[&body] = message;
  if (reported_.insert(Source(where).begin()).second) {
    messages_.Say(Source(where),
        "open terms are host-only, so a process kind that runs on a GPU may not receive messages of type %s"_err_en_US,
        TypeToString(*message));
  }
}

// Whether a call spawns a process: one of process's spawn predicates, or
// the spawn$ and spawn_at$ predicates that a process declaration makes for
// its kind (convert-processes.cpp).
static bool IsSpawn(const Symbol &symbol) {
  return (symbol.module == "process" && symbol.name.starts_with("spawn")) ||
      symbol.name.starts_with(parser::kSpawnPrefix) ||
      symbol.name.starts_with(parser::kSpawnAtPrefix);
}

void GpuCodeChecker::Call(const ProcedureBody &body, const Body &goal,
    const Procedure *callee, Context context) {
  bool process{context != Context::Region};
  if (!callee) {
    return;
  }
  const Symbol &symbol{*callee->symbol};
  // A target region is code on a GPU, so a spawn in it is a GPU spawning,
  // the same with a GPU or without one, where the region runs on the host
  // (design document, "Send and receive in a target region"). A GPU process
  // cannot spawn yet (docs/INPROGRESS.md, Spawning from a GPU process).
  // The spawn is not followed, as its predicates make closures and places.
  if (IsSpawn(symbol)) {
    if (reported_.insert(Source(goal.tokens).begin()).second) {
      if (process) {
        messages_.Say(Source(goal.tokens),
            "a process kind that runs on a GPU cannot spawn a process yet; spawn it from a process on the host"_err_en_US);
      } else {
        messages_.Say(Source(goal.tokens),
            "a target region runs on a GPU, which cannot spawn a process; spawn it before the region, or run the region's work as a process kind declared on gpu"_err_en_US);
      }
    }
    return;
  }
  bool send{
      symbol.module == "process" && symbol.name == "send" && symbol.arity == 4};
  bool receive{symbol.module == "process" && symbol.name == "receive" &&
      symbol.arity == 6};
  bool any{symbol.module == "process" && symbol.name == "any"};
  if (send && goal.arguments.size() >= 2) {
    CheckMessage(goal.tokens, body.vars[goal.arguments[1]].type);
  }
  // A receive goal's case: its mailbox(M)'s messages, unless it is the
  // kind's own mailbox, whose messages are checked at its declaration.
  if (symbol.module == "process" && symbol.name == "selecting_matching" &&
      !goal.arguments.empty() &&
      !selves_.contains({&body, goal.arguments[0]})) {
    const Type *mailbox{body.vars[goal.arguments[0]].type};
    if (mailbox && mailbox->arguments.size() == 1) {
      CheckMessage(goal.tokens, mailbox->arguments.front());
    }
  }
  // A kind's own mailbox's messages are checked at the kind's declaration.
  if (receive && goal.arguments.size() >= 4 &&
      !selves_.contains({&body, goal.arguments[0]})) {
    // received(T): its argument is the message's type.
    const Type *received{body.vars[goal.arguments[3]].type};
    if (received && received->arguments.size() == 1) {
      CheckMessage(goal.tokens, received->arguments.front());
    }
  }
  const ProcedureBody *called{determinism_.BodyOf(*callee)};
  // The values that a procedure of the module makes are checked in its
  // body, where they are made.
  if (process && !called) {
    for (auto [i, var] : llvm::enumerate(goal.arguments)) {
      // any's closure, the receive's selector, which code generation
      // removes (MLIRGenOpenMP.cpp, ReceiveInTarget).
      if ((receive && i == 1) || any) {
        checked_.insert({&body, var});
        continue;
      }
      CheckValue(body, goal, var);
    }
    if (goal.kind == BodyKind::Unify) {
      if (any) {
        checked_.insert({&body, goal.left});
      } else {
        CheckValue(body, goal, goal.left);
      }
    }
  }
  if (called) {
    if (!Visited(*called, context)) {
      pending_.push_back({called, context});
    }
  }
}

// The context of a GPU process's code under the loop directive, which its
// calls run in: a teams distribute loop's body on a team's first wave, and a
// parallel do's or a teams distribute parallel do's across a team's threads.
static Context InnerContext(Context context, llvm::omp::Directive id) {
  if (context == Context::Region) {
    return context;
  }
  if (id == llvm::omp::OMPD_teams_distribute) {
    return Context::Team;
  }
  if (id == llvm::omp::OMPD_teams_distribute_parallel_do ||
      id == llvm::omp::OMPD_parallel_do) {
    return Context::Thread;
  }
  return context;
}

void GpuCodeChecker::Walk(
    const ProcedureBody &body, const Body &goal, Context context) {
  bool process{context != Context::Region};
  // Open terms are host-only (design document, "Open terms as built"): a device
  // has no trail, and its messages are flat.
  if (goal.kind == BodyKind::Unify || goal.kind == BodyKind::Call ||
      goal.kind == BodyKind::HOCall) {
    if (std::optional<BodyVar> var{
            OpenVariable(types_, body, goal, openMessages_.lookup(&body))};
        var && reported_.insert(Source(goal.tokens).begin()).second) {
      messages_.Say(Source(goal.tokens),
          "open terms are host-only, so code that runs on a GPU may not use a value of type %s"_err_en_US,
          TypeToString(*body.vars[*var].type));
    }
  }
  switch (goal.kind) {
  case BodyKind::Unify:
    if (goal.unify == UnifyKind::Call) {
      Call(body, goal, goal.modes ? goal.modes->callee : nullptr, context);
    } else if (process && goal.unify == UnifyKind::Construct) {
      CheckValue(body, goal, goal.left);
    }
    if (goal.lambda) {
      Walk(body, *goal.lambda, context);
    }
    break;
  case BodyKind::Call:
    Call(body, goal, goal.modes ? goal.modes->callee : nullptr, context);
    break;
  case BodyKind::HOCall:
    if (process) {
      CheckValue(body, goal, goal.closure);
    }
    break;
  case BodyKind::Switch:
    for (const SwitchCase &arm : goal.cases) {
      Walk(body, *arm.goal, context);
    }
    break;
  default: {
    Context inner{goal.kind == BodyKind::Scope && goal.directive
            ? InnerContext(context, goal.directive->id)
            : context};
    for (const Body *g : goal.goals) {
      Walk(body, *g, inner);
    }
    break;
  }
  }
}

// The variables of a body that its sends and receives cover: the
// receives' selectors, any's closures, which code generation removes
// (MLIRGenOpenMP.cpp, ReceiveInTarget), so that the process makes none;
// and the messages sent and received, whose types are checked as messages.
// Of a receive goal, the selector that desugaring builds, of
// process.new_selector and a process.selecting_matching case for each
// mailbox, whose closures are of the mailboxes' matchers: code generation
// makes the receive a merk.receive of the matchers, which calls them
// directly (MLIRGenCalls.cpp, FormReceive), so that the process makes
// neither the selector nor the closures.
static void FindCovered(
    const Body &goal, llvm::SmallVectorImpl<BodyVar> &covered) {
  if ((goal.kind == BodyKind::Call ||
          (goal.kind == BodyKind::Unify && goal.unify == UnifyKind::Call)) &&
      goal.modes && goal.modes->callee) {
    const Symbol &symbol{*goal.modes->callee->symbol};
    if (symbol.module == "process" && symbol.name == "receive_goal" &&
        symbol.arity == 5 && !goal.arguments.empty()) {
      covered.push_back(goal.arguments[0]);
    }
    if (symbol.module == "process" &&
        (symbol.name == "selecting_matching" ||
            symbol.name == "new_selector")) {
      // All but a case's mailbox: its matcher's closure, the cases before
      // it, and the selector it gives.
      for (auto [i, var] : llvm::enumerate(goal.arguments)) {
        if (symbol.name == "new_selector" || i != 0) {
          covered.push_back(var);
        }
      }
      if (goal.kind == BodyKind::Unify) {
        covered.push_back(goal.left);
      }
    }
    if (symbol.module == "process" && symbol.name == "receive" &&
        symbol.arity == 6 && goal.arguments.size() >= 4) {
      covered.push_back(goal.arguments[1]);
      covered.push_back(goal.arguments[3]);
    }
    if (symbol.module == "process" && symbol.name == "send" &&
        symbol.arity == 4 && goal.arguments.size() >= 2) {
      covered.push_back(goal.arguments[1]);
    }
    // A spawn is an error of its own (Call): not its closure or place too.
    if (IsSpawn(symbol)) {
      covered.append(goal.arguments.begin(), goal.arguments.end());
    }
  }
  if (goal.lambda) {
    FindCovered(*goal.lambda, covered);
  }
  for (const SwitchCase &arm : goal.cases) {
    FindCovered(*arm.goal, covered);
  }
  for (const Body *inner : goal.goals) {
    FindCovered(*inner, covered);
  }
}

void GpuCodeChecker::Visit(const ProcedureBody &body, Context context) {
  if (!visited_.insert({&body, static_cast<unsigned>(context)}).second ||
      !body.body) {
    return;
  }
  if (context != Context::Region) {
    llvm::SmallVector<BodyVar> covered;
    FindCovered(*body.body, covered);
    for (BodyVar var : covered) {
      checked_.insert({&body, var});
    }
  }
  Walk(body, *body.body, context);
}

// The target regions of a body, and what they call: their messages.
void FindRegions(const Body &goal, llvm::SmallVectorImpl<const Body *> &out) {
  if (goal.kind == BodyKind::Scope && goal.directive) {
    llvm::ArrayRef<llvm::omp::Directive> leaves{
        llvm::omp::getLeafConstructsOrSelf(goal.directive->id)};
    if (!leaves.empty() && leaves.front() == llvm::omp::OMPD_target) {
      out.push_back(&goal);
      return;
    }
  }
  if (goal.lambda) {
    FindRegions(*goal.lambda, out);
  }
  for (const SwitchCase &arm : goal.cases) {
    FindRegions(*arm.goal, out);
  }
  for (const Body *inner : goal.goals) {
    FindRegions(*inner, out);
  }
}

void GpuCodeChecker::Check(const parser::ParseTree &tree) {
  for (const parser::Item &item : tree.items) {
    const auto *decl{std::get_if<const parser::ProcessDecl *>(&item)};
    if (!decl || !(*decl)->onGpu) {
      continue;
    }
    for (const Procedure &procedure : modes_.procedures()) {
      const auto *declared{std::get_if<const parser::PredDecl *>(
          &procedure.symbol->declaration)};
      if (!declared || *declared != (*decl)->kindDecl) {
        continue;
      }
      if (const ProcedureBody *body{determinism_.BodyOf(procedure)}) {
        // What its own mailbox, before the I/O states, receives is its
        // messages.
        if (body->head.size() >= 3) {
          BodyVar self{body->head[body->head.size() - 3]};
          const Type *type{body->vars[self].type};
          if (type && IsNamed(*type, "process", "mailbox")) {
            CheckKindMessage(*body, (*decl)->tokens, type->arguments.front());
            selves_.insert({body, self});
          }
        }
        pending_.push_back({body, Context::Process});
      }
    }
  }
  for (const ProcedureBody &body : determinism_.bodies()) {
    if (!body.body) {
      continue;
    }
    llvm::SmallVector<const Body *> regions;
    FindRegions(*body.body, regions);
    for (const Body *region : regions) {
      Walk(body, *region, Context::Region);
    }
  }
  while (!pending_.empty()) {
    auto [body, context] = pending_.back();
    pending_.pop_back();
    Visit(*body, context);
  }
  FindLive();
  CheckProcessLoops();
}

// The procedures that a goal calls, or makes a closure of.
static void FindCallees(
    const Body &goal, llvm::SmallVectorImpl<const Procedure *> &out) {
  if (goal.modes && goal.modes->callee) {
    out.push_back(goal.modes->callee);
  }
  if (goal.lambda) {
    FindCallees(*goal.lambda, out);
  }
  for (const SwitchCase &arm : goal.cases) {
    FindCallees(*arm.goal, out);
  }
  for (const Body *inner : goal.goals) {
    FindCallees(*inner, out);
  }
}

// The bodies that the module's entry points reach by calls and closures:
// its exported procedures, main among them, and its instance methods,
// which dictionaries call. A call that mode analysis replaced with fail,
// as in a branch whose condition cannot succeed, reaches nothing.
void GpuCodeChecker::FindLive() {
  llvm::SmallVector<const ProcedureBody *> work;
  for (const ProcedureBody &body : determinism_.bodies()) {
    if ((body.method || !body.procedure ||
            body.procedure->symbol->exported) &&
        live_.insert(&body).second) {
      work.push_back(&body);
    }
  }
  llvm::SmallVector<const Procedure *> callees;
  while (!work.empty()) {
    const ProcedureBody *body{work.pop_back_val()};
    if (!body->body) {
      continue;
    }
    callees.clear();
    FindCallees(*body->body, callees);
    for (const Procedure *callee : callees) {
      const ProcedureBody *called{determinism_.BodyOf(*callee)};
      if (called && live_.insert(called).second) {
        work.push_back(called);
      }
    }
  }
}

// The goals of a body under a directive, each with whether it is in a target
// region.
void FindDirectives(const Body &goal, bool inRegion,
    llvm::SmallVectorImpl<std::pair<const Body *, bool>> &out) {
  if (goal.kind == BodyKind::Scope && goal.directive) {
    out.push_back({&goal, inRegion});
    llvm::ArrayRef<llvm::omp::Directive> leaves{
        llvm::omp::getLeafConstructsOrSelf(goal.directive->id)};
    inRegion = inRegion ||
        (!leaves.empty() && leaves.front() == llvm::omp::OMPD_target);
  }
  if (goal.lambda) {
    FindDirectives(*goal.lambda, inRegion, out);
  }
  for (const SwitchCase &arm : goal.cases) {
    FindDirectives(*arm.goal, inRegion, out);
  }
  for (const Body *inner : goal.goals) {
    FindDirectives(*inner, inRegion, out);
  }
}

// The loops of a GPU process (docs/INPROGRESS.md, GPU processes that run
// loops): under teams distribute parallel do, a loop runs across the
// process's teams' threads; under teams distribute, across its teams, a
// worker team's first wave running an iteration's body, in which a loop
// under parallel do runs across the team's threads. Their code is that of a
// process kind that runs on a GPU. In a target region they would be
// OpenMP's, which is not implemented. On the host, as in a kind spawned
// there, they are parallel do loops. A GPU process's code has no other
// directive, as its kernel is compiled without OpenMP: no teams region of
// its own, whose code every team would run, sending its messages and
// updating its arrays once a team. OpenMP binds distribute to the teams
// region around it, so distribute alone, outside a target region, is an
// error that names the teams form. A loop across a GPU process's teams in
// a predicate that no entry point reaches is not reported: specializing a
// program on its constants leaves such predicates.
void GpuCodeChecker::CheckProcessLoops() {
  for (const ProcedureBody &body : determinism_.bodies()) {
    if (!body.body) {
      continue;
    }
    bool region{Visited(body, Context::Region)};
    bool process{Visited(body, Context::Process)};
    bool team{Visited(body, Context::Team)};
    bool thread{Visited(body, Context::Thread)};
    llvm::SmallVector<std::pair<const Body *, bool>> directives;
    FindDirectives(*body.body, /*inRegion=*/false, directives);
    for (auto [directive, inRegion] : directives) {
      parser::CharBlock where{Source(directive->tokens)};
      llvm::omp::Directive id{directive->directive->id};
      std::string name{parser::EnumToString(id)};
      bool distribute{parser::IsProcessTeamsLoop(id)};
      // An atomic update is the same wherever it runs.
      if (id == llvm::omp::OMPD_atomic) {
        continue;
      }
      if (!inRegion &&
          (id == llvm::omp::OMPD_distribute_parallel_do ||
              id == llvm::omp::OMPD_distribute)) {
        if (reported_.insert(where.begin()).second) {
          messages_.Say(where,
              "a %s loop must be in a teams region; a loop across a GPU "
              "process's teams is written teams %s"_err_en_US,
              name, name);
        }
        continue;
      }
      if (!distribute && id != llvm::omp::OMPD_parallel_do) {
        if (!inRegion && (process || team || thread) &&
            reported_.insert(where.begin()).second) {
          messages_.Say(where,
              "a process kind that runs on a GPU runs its loops across its "
              "teams under teams distribute parallel do, or under teams "
              "distribute with parallel do loops in their bodies, and its "
              "code has no %s directive"_err_en_US,
              name);
        }
        continue;
      }
      if (!distribute) {
        // A parallel do of a region's code, or of the host's, is OpenMP's.
        if (inRegion || (!process && !thread) ||
            !reported_.insert(where.begin()).second) {
          continue;
        }
        if (process) {
          messages_.Say(where,
              "a parallel do loop in a GPU process's code runs across a "
              "team's threads, so it must be in the body of a teams distribute "
              "loop, or in a predicate of the module that such a body "
              "calls"_err_en_US);
        } else {
          messages_.Say(where,
              "a parallel do loop in a GPU process's code cannot be in the "
              "body of another loop that runs across a team's "
              "threads"_err_en_US);
        }
        continue;
      }
      if (!reported_.insert(where.begin()).second) {
        continue;
      }
      if (inRegion || region) {
        // OpenMP's distribute under target teams, which differs.
        messages_.Say(where,
            "not yet implemented: a %s loop in a target region; in a GPU "
            "process's code it runs across the process's teams"_err_en_US,
            name);
      } else if (team || thread) {
        messages_.Say(where,
            "a %s loop runs across the teams of a GPU process, so it cannot "
            "be in the body of another loop"_err_en_US,
            name);
      } else if (!process && live_.contains(&body)) {
        messages_.Say(where,
            "a %s loop runs across the teams of a GPU process, so it must be "
            "in the code of a process kind declared on gpu, or in a "
            "predicate of the module that such a kind calls"_err_en_US,
            name);
      }
    }
  }
}

} // namespace

void CheckGpuCode(const parser::ParseTree &tree,
    const parser::TokenSequence &tokens, const ModeChecking &modes,
    const DeterminismChecking &determinism, InstTypes &constructors,
    const TypeContext &types, parser::Messages &messages) {
  GpuCodeChecker{tokens, modes, determinism, constructors, types, messages}
      .Check(tree);
}

} // namespace merkurius::semantics
