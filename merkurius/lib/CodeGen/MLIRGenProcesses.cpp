//===-- lib/CodeGen/MLIRGenProcesses.cpp - GPU processes' kernels ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Process kinds that run on a GPU (docs/INPROGRESS.md, GPU processes without
// omp target, step 4b, and GPU processes that run loops, one kernel for a
// GPU's processes). The device's compile of them (-fprocess-kernels) makes a
// start for each, which calls the kind's predicate, and
// merk_process_dispatch, which starts a kind by its number, and the image's
// one kernel, merk_place, with the registers it may take: each of its waves
// runs a process, which it starts by merk_process_dispatch. The
// host's compile embeds the image, one for each GPU, and registers it with
// the runtime at start-up, with the kinds' names in the order that numbers
// them.
//
//===----------------------------------------------------------------------===//

#include "MLIRGenImpl.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/BinaryFormat/MsgPackDocument.h"
#include "llvm/Object/ELFObjectFile.h"
#include "llvm/Support/MemoryBuffer.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

namespace merkurius::codegen {

using namespace parser::literals;
using semantics::Procedure;

namespace mlirgen {

namespace {
// A mailbox handle's cell, as the kernel takes it: its five words
// (FlatCell).
constexpr unsigned kMailboxWords{5};
// The words that a loop across a GPU process's teams gives its body, in the
// process's control block: runtime/place.h's kProcessLoopWords.
constexpr unsigned kProcessLoopWords{32};
// The most reductions of such a loop: runtime/place.h's
// kProcessLoopReductions.
constexpr unsigned kProcessLoopReductions{8};
// The threads of each team of the kernel: runtime/place.h's
// kPlaceTeamThreads.
constexpr unsigned kPlaceTeamThreads{256};

} // namespace

// The image's one kernel, merk_place(table), whose waves run its processes
// (runtime/place.h, device.cpp's merk_device_place), launched by the host's
// runtime in teams of kPlaceTeamThreads threads. It is the compile's, not
// the start object's, so that its attributes, which the backend's attributor
// carries to every function it calls, bound each lane's registers for the
// waves a SIMD that the options give, which the driver chooses for the GPU
// unless the program asks.
void MerkGenerator::GeneratePlaceKernel() {
  mlir::Location loc{builder_.getUnknownLoc()};
  mlir::OpBuilder::InsertionGuard guard{builder_};
  builder_.setInsertionPointToEnd(module_.getBody());
  auto pointer{mlir::LLVM::LLVMPointerType::get(&context_)};
  auto voidType{mlir::LLVM::LLVMVoidType::get(&context_)};
  auto type{mlir::LLVM::LLVMFunctionType::get(voidType, {pointer})};
  auto place{module_.lookupSymbol<mlir::LLVM::LLVMFuncOp>("merk_device_place")};
  if (!place) {
    place = mlir::LLVM::LLVMFuncOp::create(
        builder_, loc, "merk_device_place", type);
    place.setConvergent(true);
  }
  auto kernel{
      mlir::LLVM::LLVMFuncOp::create(builder_, loc, "merk_place", type)};
  kernel.setCConv(mlir::LLVM::cconv::CConv::AMDGPU_KERNEL);
  kernel.setVisibility_(mlir::LLVM::Visibility::Protected);
  kernel.setConvergent(true);
  kernel.setNoUnwind(true);
  unsigned waves{target_.options().processWaves};
  llvm::SmallVector<mlir::Attribute> passthrough{builder_.getArrayAttr(
      {builder_.getStringAttr("amdgpu-flat-work-group-size"),
          builder_.getStringAttr(std::to_string(kPlaceTeamThreads) + "," +
              std::to_string(kPlaceTeamThreads))})};
  if (waves) {
    passthrough.push_back(
        builder_.getArrayAttr({builder_.getStringAttr("amdgpu-waves-per-eu"),
            builder_.getStringAttr(std::to_string(waves))}));
  }
  // The AMDGPU attributor gives it to every function only the kernel
  // reaches (propagateNoCalleeSavedRegisters).
  if (target_.options().processNoCalleeSaved) {
    passthrough.push_back(
        builder_.getStringAttr("no_callee_saved_registers"));
  }
  kernel.setPassthroughAttr(builder_.getArrayAttr(passthrough));
  mlir::Block *entry{kernel.addEntryBlock(builder_)};
  builder_.setInsertionPointToStart(entry);
  mlir::LLVM::CallOp::create(
      builder_, loc, place, mlir::ValueRange{entry->getArgument(0)});
  mlir::LLVM::ReturnOp::create(builder_, loc, mlir::ValueRange{});
}

void MerkGenerator::CollectGpuKinds() {
  for (const parser::Item &item : tree_.items) {
    if (const auto *decl{std::get_if<const parser::ProcessDecl *>(&item)};
        decl && (*decl)->onGpu) {
      gpuKinds_.push_back(*decl);
    }
  }
}

// The procedure of a kind's predicate: its arguments, a mailbox for each
// message type, and the io state.
const Procedure *MerkGenerator::KindProcedure(const parser::ProcessDecl &decl) {
  std::size_t arity{decl.arguments.size() + decl.receives.size() + 2};
  for (const Procedure &procedure : modes_.procedures()) {
    const semantics::Symbol &symbol{*procedure.symbol};
    if (symbol.module == moduleName_ &&
        symbol.kind == semantics::SymbolKind::Predicate &&
        symbol.name == decl.name && symbol.arity == arity) {
      return &procedure;
    }
  }
  return nullptr;
}

namespace {
// The word of `words`, a generic pointer, at `index`.
mlir::Value LoadWord(mlir::OpBuilder &builder, mlir::Location loc,
    mlir::Value words, std::int32_t index) {
  auto i64{builder.getI64Type()};
  mlir::Value address{mlir::LLVM::GEPOp::create(builder, loc, words.getType(),
      i64, words, llvm::ArrayRef<mlir::LLVM::GEPArg>{index})};
  return mlir::LLVM::LoadOp::create(builder, loc, i64, address);
}

// Stores `word`, an i64, at `index` of `words`, a generic pointer.
void StoreWord(mlir::OpBuilder &builder, mlir::Location loc, mlir::Value words,
    std::int32_t index, mlir::Value word) {
  auto i64{builder.getI64Type()};
  mlir::Value address{mlir::LLVM::GEPOp::create(builder, loc, words.getType(),
      i64, words, llvm::ArrayRef<mlir::LLVM::GEPArg>{index})};
  mlir::LLVM::StoreOp::create(builder, loc, word, address);
}

// A value as the i64 of its word.
mlir::Value WordBits(
    mlir::OpBuilder &builder, mlir::Location loc, mlir::Value value) {
  return merk::FromWordOp::create(builder, loc, builder.getI64Type(),
      merk::ToWordOp::create(
          builder, loc, merk::WordType::get(builder.getContext()), value));
}

// The value of the type whose word's bits are the i64 `bits`.
mlir::Value FromWordBits(mlir::OpBuilder &builder, mlir::Location loc,
    mlir::Type type, mlir::Value bits) {
  return merk::FromWordOp::create(builder, loc, type,
      merk::ToWordOp::create(
          builder, loc, merk::WordType::get(builder.getContext()), bits));
}
} // namespace

void MerkGenerator::GenerateProcessStarts() {
  if (!target_.options().processKernels) {
    return;
  }
  GeneratePlaceKernel();
  llvm::SmallVector<merk::ProcOp> starts;
  for (const parser::ProcessDecl *decl : gpuKinds_) {
    starts.push_back(GenerateProcessStart(*decl));
  }
  // merk_process_dispatch(kind, words): the start of the kind with the
  // number, by the kinds' order in the module, which the host's runtime
  // finds by their names (RegisterProcessImages). Every image has it, as its
  // kernel calls it (process-start.cpp), even one of a module without kinds
  // that run on a GPU, which the host's compile leaves out.
  mlir::Location loc{builder_.getUnknownLoc()};
  auto i64{builder_.getI64Type()};
  mlir::OpBuilder::InsertionGuard guard{builder_};
  builder_.setInsertionPointToEnd(module_.getBody());
  auto dispatch{merk::ProcOp::create(builder_, loc, "merk_process_dispatch",
      builder_.getFunctionType({i64, i64}, {}), merk::Determinism::Det)};
  dispatch->setAttr(kProcessRootAttrName, builder_.getUnitAttr());
  mlir::Block *entry{dispatch.addEntryBlock()};
  builder_.setInsertionPointToStart(entry);
  if (llvm::none_of(starts, [](merk::ProcOp start) { return bool(start); })) {
    merk::SucceedOp::create(builder_, loc, mlir::ValueRange{});
    return;
  }
  llvm::SmallVector<mlir::Attribute> cases;
  llvm::SmallVector<merk::ProcOp> called;
  for (auto [number, start] : llvm::enumerate(starts)) {
    if (start) {
      cases.push_back(
          builder_.getArrayAttr({builder_.getI64IntegerAttr(number)}));
      called.push_back(start);
    }
  }
  auto op{merk::SwitchOp::create(builder_, loc, mlir::TypeRange{},
      entry->getArgument(0), builder_.getArrayAttr(cases), /*canFail=*/false)};
  for (auto [region, start] : llvm::zip_equal(op.getCaseRegions(), called)) {
    builder_.setInsertionPointToStart(&region.emplaceBlock());
    merk::CallOp::create(builder_, loc, mlir::TypeRange{}, start.getSymName(),
        mlir::ValueRange{entry->getArgument(1)});
    merk::YieldOp::create(builder_, loc, mlir::ValueRange{});
  }
  builder_.setInsertionPointAfter(op);
  merk::SucceedOp::create(builder_, loc, mlir::ValueRange{});
}

// How a GPU process kind's argument of a type is given to its kernel, in
// words (design document, "Processes and mailboxes"): an integer, a float or
// an enumeration in one, as its word's bits; a mailbox in its handle's five
// (FlatCell); and a type of one constructor with no hidden fields, a record,
// a tuple or a notag, in its fields' words in turn. The host's gpu_words
// (GpuWords) and the kind's start (GenerateProcessStart) both follow it, so
// they agree. The number of words, or none for a type it does not take.
// `path` has the types whose fields are being counted, whose own term in a
// field makes a recursive type.
std::optional<unsigned> MerkGenerator::KindWords(
    mlir::Type type, llvm::StringSet<> &path) {
  if (mlir::isa<mlir::IntegerType, mlir::FloatType>(type) ||
      (mlir::isa<merk::TermType>(type) && WordMessage(type))) {
    return 1;
  }
  auto term{mlir::dyn_cast<merk::TermType>(type)};
  if (!term) {
    return std::nullopt;
  }
  if (term.getName().starts_with("process.mailbox(")) {
    return kMailboxWords;
  }
  std::optional<merk::ConstructorAttr> constructor{OnlyConstructor(type)};
  if (!constructor || !path.insert(term.getName()).second) {
    return std::nullopt;
  }
  unsigned words{0};
  for (mlir::Type field : constructor->getFields()) {
    std::optional<unsigned> count{KindWords(field, path)};
    if (!count) {
      return std::nullopt;
    }
    words += *count;
  }
  path.erase(term.getName());
  return words;
}

// The constructor of a type of one constructor with fields and no hidden
// ones, from the module's merk.type_defs.
std::optional<merk::ConstructorAttr> MerkGenerator::OnlyConstructor(
    mlir::Type type) {
  auto term{mlir::dyn_cast<merk::TermType>(type)};
  if (!term) {
    return std::nullopt;
  }
  for (auto def : module_.getOps<merk::TypeDefOp>()) {
    if (def.getName() != term.getName()) {
      continue;
    }
    if (def.getConstructors().size() != 1) {
      return std::nullopt;
    }
    auto constructor{
        mlir::cast<merk::ConstructorAttr>(def.getConstructors()[0])};
    if (constructor.getHidden() != 0 || constructor.getFields().empty()) {
      return std::nullopt;
    }
    return constructor;
  }
  return std::nullopt;
}

// What is not yet implemented of a kind's argument of a type that KindWords
// does not take.
std::string MerkGenerator::KindArgumentNotYet(const semantics::Type &type) {
  return "a process kind that runs on a GPU and takes a value of type " +
      semantics::TypeToString(type) +
      ": its kernel takes integers, floats, characters, enumerations, "
      "mailboxes, and records and tuples of them";
}

// The words of `value`, by KindWords, which takes its type.
void MerkGenerator::PutKindWords(mlir::Value value,
    llvm::SmallVectorImpl<mlir::Value> &words, mlir::Location loc) {
  mlir::Type type{value.getType()};
  if (mlir::isa<mlir::IntegerType, mlir::FloatType>(type) ||
      WordMessage(type)) {
    words.push_back(WordBits(builder_, loc, value));
    return;
  }
  if (mlir::cast<merk::TermType>(type).getName().starts_with(
          "process.mailbox(")) {
    // The handle's cell, untagged (FlatCell).
    auto ptr{mlir::LLVM::LLVMPointerType::get(&context_)};
    mlir::Value cell{
        mlir::UnrealizedConversionCastOp::create(builder_, loc, ptr, value)
            .getResult(0)};
    for (std::int32_t i{0}; i < static_cast<std::int32_t>(kMailboxWords); ++i) {
      words.push_back(LoadWord(builder_, loc, cell, i));
    }
    return;
  }
  merk::ConstructorAttr constructor{*OnlyConstructor(type)};
  auto fields{merk::DeconstructOp::create(builder_, loc,
      constructor.getFields(), value,
      merk::FunctorAttr::get(&context_, constructor.getName(),
          static_cast<unsigned>(constructor.getFields().size())))};
  for (mlir::Value field : fields.getResults()) {
    PutKindWords(field, words, loc);
  }
}

// process.gpu_words({A1, ..., An}), which a process declaration's
// 'spawn_at$Kind' gives spawn_kernel (convert-processes.cpp): the tuple's
// words, by KindWords, in an array of ints.
bool MerkGenerator::GpuWords(const Body &goal,
    llvm::ArrayRef<BodyVar> arguments, const ProcedureBody &body) {
  parser::CharBlock at{Where(goal.tokens)};
  mlir::Location loc{Location(goal.tokens)};
  mlir::Value tuple{ValueOf(arguments[0])};
  std::optional<Represented> array{Represent(body.vars[arguments[1]].type)};
  if (!tuple || !array) {
    return false;
  }
  // The first argument that it does not take, at the process declaration.
  for (const semantics::Type *type : body.vars[arguments[0]].type->arguments) {
    std::optional<Represented> represented{Represent(type)};
    llvm::StringSet<> path;
    if (!represented || represented->dummy ||
        !KindWords(represented->type, path)) {
      NotYet(at, KindArgumentNotYet(*type));
      return true;
    }
  }
  llvm::SmallVector<mlir::Value> words;
  PutKindWords(tuple, words, loc);
  auto i64{builder_.getI64Type()};
  mlir::Value made{merk::ArrayNewOp::create(builder_, loc, array->type,
      IntegerConstant(i64, static_cast<std::int64_t>(words.size()), loc),
      IntegerConstant(i64, 0, loc),
      ElementTypeInfo(
          body.vars[arguments[1]].type, array->type, loc, goal.tokens))};
  for (auto [index, word] : llvm::enumerate(words)) {
    made = ArrayWithElement(made,
        IntegerConstant(i64, static_cast<std::int64_t>(index), loc), word,
        mlir::Value{}, loc);
  }
  values_[arguments[1]] = made;
  return true;
}

// The value of the type from the words at `next` on, by KindWords. A
// mailbox's handle goes in a cell of the process's arena (`alloc`), which
// goes when the process does.
mlir::Value MerkGenerator::TakeKindWords(mlir::Type type, mlir::Value words,
    std::int32_t &next, mlir::LLVM::LLVMFuncOp alloc, mlir::Location loc) {
  auto i64{builder_.getI64Type()};
  if (auto integer{mlir::dyn_cast<mlir::IntegerType>(type)}) {
    mlir::Value value{LoadWord(builder_, loc, words, next++)};
    if (integer.getWidth() < 64) {
      value = mlir::arith::TruncIOp::create(builder_, loc, integer, value);
    }
    return value;
  }
  if (auto floating{mlir::dyn_cast<mlir::FloatType>(type)}) {
    // The float's bits, in the low bits of its word.
    mlir::Value value{LoadWord(builder_, loc, words, next++)};
    auto bits{builder_.getIntegerType(floating.getWidth())};
    if (floating.getWidth() < 64) {
      value = mlir::arith::TruncIOp::create(builder_, loc, bits, value);
    }
    return mlir::arith::BitcastOp::create(builder_, loc, floating, value);
  }
  if (WordMessage(type)) {
    return FromWordBits(
        builder_, loc, type, LoadWord(builder_, loc, words, next++));
  }
  if (mlir::cast<merk::TermType>(type).getName().starts_with(
          "process.mailbox(")) {
    auto generic{mlir::LLVM::LLVMPointerType::get(
        &context_, target_.addressSpaces().generic)};
    mlir::Value cell{mlir::LLVM::CallOp::create(builder_, loc, alloc,
        mlir::ValueRange{IntegerConstant(i64, 8 * kMailboxWords, loc)})
            .getResult()};
    for (std::int32_t i{0}; i < static_cast<std::int32_t>(kMailboxWords); ++i) {
      mlir::Value address{mlir::LLVM::GEPOp::create(builder_, loc, generic, i64,
          cell, llvm::ArrayRef<mlir::LLVM::GEPArg>{i})};
      mlir::LLVM::StoreOp::create(
          builder_, loc, LoadWord(builder_, loc, words, next++), address);
    }
    return mlir::UnrealizedConversionCastOp::create(builder_, loc, type, cell)
        .getResult(0);
  }
  merk::ConstructorAttr constructor{*OnlyConstructor(type)};
  llvm::SmallVector<mlir::Value> fields;
  for (mlir::Type field : constructor.getFields()) {
    fields.push_back(TakeKindWords(field, words, next, alloc, loc));
  }
  return merk::ConstructOp::create(builder_, loc, type,
      merk::FunctorAttr::get(&context_, constructor.getName(),
          static_cast<unsigned>(fields.size())),
      fields);
}

// The start of a kind, merk_process_<kind>(words), which takes the address
// of the process's argument words, the kind's arguments and then its
// mailbox's handle, and calls the kind's predicate. The arguments are those
// KindWords takes, and the kind is not polymorphic (decision D3). A
// mailbox's handle is in a cell of the process's arena (merk_device_alloc),
// not in the start's frame: then its call of the predicate is a tail call
// (Lowering.cpp, DropTailCallsFromEscapingFrames), and the start's frame is
// not below the process's for all its life. A handle that the process sends
// is copied. Null for a kind it cannot start, which it reported.
merk::ProcOp MerkGenerator::GenerateProcessStart(
    const parser::ProcessDecl &decl) {
  parser::CharBlock at{Where(decl.tokens)};
  mlir::Location loc{Location(at)};
  const Procedure *procedure{KindProcedure(decl)};
  // A kind whose predicate code generation left out has been reported.
  merk::ProcOp kind{procedure ? procs_.lookup(procedure) : nullptr};
  if (!kind || kind.isExternal()) {
    return nullptr;
  }
  const semantics::Signature *signature{types_.SignatureOf(*procedure->symbol)};
  if (!signature) {
    return nullptr;
  }
  if (signature->typeVars != 0) {
    messages_.Say(at, "code generation for %s"_todo_en_US,
        "a process kind that runs on a GPU and is polymorphic");
    return nullptr;
  }
  // The kind's arguments and its mailbox; the io state has no value.
  llvm::SmallVector<mlir::Type> values;
  bool ok{true};
  for (const semantics::Type *type :
      signature->arguments.take_front(decl.arguments.size() + 1)) {
    std::optional<Represented> represented{Represent(type)};
    llvm::StringSet<> path;
    if (!represented || represented->dummy ||
        !KindWords(represented->type, path)) {
      messages_.Say(at, "code generation for %s"_todo_en_US,
          KindArgumentNotYet(*type));
      ok = false;
      continue;
    }
    values.push_back(represented->type);
  }
  if (!ok) {
    return nullptr;
  }
  auto i64{builder_.getI64Type()};
  mlir::OpBuilder::InsertionGuard guard{builder_};
  builder_.setInsertionPointToEnd(module_.getBody());
  auto start{
      merk::ProcOp::create(builder_, loc, ("merk_process_" + decl.name).str(),
          builder_.getFunctionType({i64}, {}), merk::Determinism::Det)};
  start.setPrivate();
  mlir::Block *entry{start.addEntryBlock()};
  builder_.setInsertionPointToStart(entry);
  auto generic{mlir::LLVM::LLVMPointerType::get(
      &context_, target_.addressSpaces().generic)};
  // The device runtime's allocation in the process's arena, as lowering
  // declares it for a device's cells.
  auto alloc{module_.lookupSymbol<mlir::LLVM::LLVMFuncOp>("merk_device_alloc")};
  if (!alloc) {
    mlir::OpBuilder::InsertionGuard declare{builder_};
    builder_.setInsertionPointToEnd(module_.getBody());
    alloc = mlir::LLVM::LLVMFuncOp::create(builder_, loc, "merk_device_alloc",
        mlir::LLVM::LLVMFunctionType::get(generic, {i64}));
    alloc.setNoUnwind(true);
  }
  mlir::Value words{mlir::LLVM::IntToPtrOp::create(
      builder_, loc, generic, entry->getArgument(0))};
  std::int32_t next{0};
  llvm::SmallVector<mlir::Value> arguments;
  for (mlir::Type type : values) {
    arguments.push_back(TakeKindWords(type, words, next, alloc, loc));
  }
  merk::CallOp::create(
      builder_, loc, mlir::TypeRange{}, kind.getSymName(), arguments);
  merk::SucceedOp::create(builder_, loc, mlir::ValueRange{});
  return start;
}

// A loop that a GPU process runs across its teams (docs/INPROGRESS.md, GPU
// processes that run loops), of the kind:
// - Under distribute parallel do, in the process's code, its threads': the
//   process's wave computes the bounds and the trip count, puts the body
//   procedure's inputs, but the counter, in the words of its control block,
//   a word each, and calls merk_device_process_loop with the loop's number,
//   which starts its worker teams on the iterations and returns when they
//   have run them all. Each worker thread runs its iterations through
//   merk_process_loop (GenerateProcessLoops).
// - Under distribute, the teams': the same, through
//   merk_device_process_distribute, each team's first wave running the
//   iterations' bodies, with no reductions, as OpenMP's distribute has none.
// - Under parallel do, in the body of a distribute loop, the team's threads:
//   the team's first wave puts the words in the team's local memory, through
//   merk_device_team_values, and calls merk_device_team_loop, and each thread
//   of the team runs its iterations through merk_team_loop.
// By the directive's promise, an array that the body updates in place gives
// each iteration its own elements, so after the loop it is the array given,
// as for a parallel do.
void MerkGenerator::ProcessLoop(const ParallelLoop &loop, ProcessLoopKind kind,
    const ProcedureBody &body, mlir::Location loc) {
  for (const Body *g : loop.goals) {
    if (g != loop.trip && g != loop.call) {
      Goal(*g, body);
    }
  }
  if (failed_) {
    return;
  }
  BodyVar big{loop.trip->goals.front()->arguments[0]};
  BodyVar small{loop.trip->goals.front()->arguments[1]};
  std::int64_t step{loop.translated->step};
  mlir::Value lower{ValueOf(step > 0 ? small : big)};
  mlir::Value upper{ValueOf(step > 0 ? big : small)};
  llvm::SmallVector<const semantics::Type *> types;
  for (BodyVar argument : loop.bodyCall->arguments) {
    types.push_back(loop.loopBody.vars[argument].type);
  }
  merk::ProcOp proc{ProcFor(loop.bodyProcedure, types, loop.at)};
  if (!proc) {
    return;
  }
  if (const auto *hidden{
          polymorphism_.lookup(determinism_.BodyOf(loop.bodyProcedure))};
      hidden && !hidden->hidden.empty()) {
    NotYet(loop.at,
        "loops across a GPU process's teams in polymorphic "
        "procedures");
    return;
  }
  // The body procedure's inputs: the counter, and the values the loop
  // procedure was called with for its other arguments.
  ProcessLoopCase entry{proc.getSymName().str(), {}, {}, 0, {}, kind};
  llvm::SmallVector<mlir::Value> words;
  // The reductions' values before the loop, in the order of their inputs.
  llvm::SmallVector<mlir::Value> before;
  llvm::SmallVector<const LoopReduction *> reduced;
  bool counted{false};
  for (auto [argument, mode] :
      llvm::zip(loop.bodyCall->arguments, loop.bodyProcedure.modes)) {
    std::optional<Represented> represented{
        Represent(loop.loopBody.vars[argument].type)};
    if (!represented || represented->dummy || IsOutput(mode)) {
      continue;
    }
    auto position{llvm::find(loop.loopBody.head, argument)};
    if (position == loop.loopBody.head.end()) {
      NotYet(loop.at,
          "parallel do loops whose body takes a value the loop computes");
      return;
    }
    std::size_t k(position - loop.loopBody.head.begin());
    const LoopReduction *reduction{nullptr};
    for (const LoopReduction &r : loop.reductions) {
      if (r.value->in == k) {
        reduction = &r;
      }
    }
    if (k == 0) {
      entry.counter = static_cast<unsigned>(entry.inputs.size());
      counted = true;
    } else if (reduction) {
      entry.reductions.push_back({static_cast<unsigned>(entry.inputs.size()),
          reduction->output, reduction->op, reduction->type});
      before.push_back(ValueOf(loop.call->arguments[k]));
      reduced.push_back(reduction);
    } else if (std::optional<merk::ConstructorAttr> record{
                   LoopRecord(represented->type)}) {
      // A flat record, in a word for each field (LoopRecord).
      auto fields{merk::DeconstructOp::create(builder_, loc,
          record->getFields(), ValueOf(loop.call->arguments[k]),
          merk::FunctorAttr::get(&context_, record->getName(),
              static_cast<unsigned>(record->getFields().size())))};
      words.append(fields.getResults().begin(), fields.getResults().end());
    } else {
      words.push_back(ValueOf(loop.call->arguments[k]));
    }
    entry.inputs.push_back(represented->type);
  }
  if (entry.reductions.size() != loop.reductions.size()) {
    NotYet(loop.at,
        "reductions in a loop across a GPU process's teams whose body does "
        "not take the reduction's value");
    return;
  }
  if (kind == ProcessLoopKind::Teams && !entry.reductions.empty()) {
    NotYet(loop.at, "reductions of teams distribute loops in GPU processes");
    return;
  }
  if (loop.groupPrivate) {
    groupPrivateLoops_.push_back(
        {proc.getSymName().str(), *loop.groupPrivate, loop.at});
  }
  if (entry.reductions.size() > kProcessLoopReductions) {
    NotYet(loop.at,
        "loops across a GPU process's teams with more than 8 reductions");
    return;
  }
  if (!counted || !entry.inputs[entry.counter].isInteger(64)) {
    NotYet(loop.at,
        "loops across a GPU process's teams whose body does not "
        "take the counter as an int");
    return;
  }
  // Under schedule(dynamic), the threads claim iterations from the word
  // after the loop's words, which the process sets to 0 before each run.
  if (loop.schedule.kind == LoopSchedule::Kind::Dynamic) {
    if (loop.schedule.chunkValue) {
      NotYet(loop.at,
          "a chunk size that is a variable in a loop across a GPU "
          "process's teams");
      return;
    }
    entry.claimChunk = loop.schedule.chunk.value_or(1);
    entry.claims = static_cast<unsigned>(words.size());
  } else if (loop.schedule.chunk || loop.schedule.chunkValue) {
    NotYet(loop.at,
        "schedule(static) with a chunk size in a loop across a GPU "
        "process's teams");
    return;
  }
  unsigned most{kProcessLoopWords - (entry.claimChunk ? 1 : 0)};
  if (words.size() > most) {
    NotYet(loop.at,
        "loops across a GPU process's teams whose body takes more than " +
            std::to_string(most) + " values besides the counter" +
            (entry.claimChunk ? " under schedule(dynamic)" : ""));
    return;
  }
  for (mlir::Type result : proc.getFunctionType().getResults()) {
    entry.results.push_back(result);
  }
  auto i64{builder_.getI64Type()};
  auto generic{mlir::LLVM::LLVMPointerType::get(
      &context_, target_.addressSpaces().generic)};
  bool team{kind == ProcessLoopKind::Team};
  if (!words.empty() || entry.claimChunk) {
    mlir::Value values{
        merk::ForeignCallOp::create(builder_, loc, mlir::TypeRange{generic},
            team ? "merk_device_team_values" : "merk_device_loop_values",
            mlir::ValueRange{}, /*can_fail=*/false)
            .getResult(0)};
    for (auto [index, value] : llvm::enumerate(words)) {
      mlir::Value word{merk::FromWordOp::create(builder_, loc, i64,
          merk::ToWordOp::create(
              builder_, loc, merk::WordType::get(&context_), value))};
      mlir::Value address{
          mlir::LLVM::GEPOp::create(builder_, loc, generic, i64, values,
              llvm::ArrayRef<mlir::LLVM::GEPArg>{
                  static_cast<std::int32_t>(index)})};
      mlir::LLVM::StoreOp::create(builder_, loc, word, address);
    }
    if (entry.claimChunk) {
      StoreWord(builder_, loc, values, static_cast<std::int32_t>(entry.claims),
          IntegerConstant(i64, 0, loc));
    }
  }
  // The reductions' values before the loop, which the runtime combines with
  // the worker teams' partial results into their results.
  mlir::Value results;
  if (!before.empty()) {
    results =
        merk::ForeignCallOp::create(builder_, loc, mlir::TypeRange{generic},
            team ? "merk_device_team_results" : "merk_device_loop_results",
            mlir::ValueRange{}, /*can_fail=*/false)
            .getResult(0);
    for (auto [index, value] : llvm::enumerate(before)) {
      StoreWord(builder_, loc, results, static_cast<std::int32_t>(index),
          WordBits(builder_, loc, value));
    }
  }
  // The trip count: from lower to upper by the step, inclusive, or none.
  mlir::Value distance{step > 0
          ? mlir::arith::SubIOp::create(builder_, loc, upper, lower)
          : mlir::arith::SubIOp::create(builder_, loc, lower, upper)};
  mlir::Value zero{IntegerConstant(i64, 0, loc)};
  mlir::Value trips{mlir::arith::AddIOp::create(builder_, loc,
      mlir::arith::DivSIOp::create(builder_, loc, distance,
          IntegerConstant(i64, step > 0 ? step : -step, loc)),
      IntegerConstant(i64, 1, loc))};
  mlir::Value none{mlir::arith::CmpIOp::create(
      builder_, loc, mlir::arith::CmpIPredicate::slt, distance, zero)};
  mlir::Value count{
      mlir::arith::SelectOp::create(builder_, loc, none, zero, trips)};
  mlir::Value number{IntegerConstant(
      i64, static_cast<std::int64_t>(processLoops_.size()), loc)};
  if (kind == ProcessLoopKind::Teams) {
    merk::ForeignCallOp::create(builder_, loc, mlir::TypeRange{},
        "merk_device_process_distribute",
        mlir::ValueRange{number, lower, IntegerConstant(i64, step, loc), count},
        /*can_fail=*/false);
  } else {
    merk::ForeignCallOp::create(builder_, loc, mlir::TypeRange{},
        team ? "merk_device_team_loop" : "merk_device_process_loop",
        mlir::ValueRange{number, lower, IntegerConstant(i64, step, loc), count,
            IntegerConstant(
                i64, static_cast<std::int64_t>(before.size()), loc)},
        /*can_fail=*/false);
  }
  processLoops_.push_back(std::move(entry));
  for (const semantics::TranslatedLoop::Threaded &value :
      loop.translated->threaded) {
    values_[loop.call->arguments[value.after]] =
        ValueOf(loop.call->arguments[value.in]);
  }
  for (auto [index, reduction] : llvm::enumerate(reduced)) {
    values_[loop.call->arguments[reduction->value->after]] =
        FromWordBits(builder_, loc, reduction->type,
            LoadWord(builder_, loc, results, static_cast<std::int32_t>(index)));
  }
}

// The procedures that the device's runtime calls for the loops that GPU
// processes run across their teams (ProcessLoop), each a switch over the
// module's loops by their number. Every image of GPU processes has them, as
// the runtime calls them, even with no loops.
// - merk_process_loop(loop, start, rounds, stride, count, first, step,
//   values, partials), which each thread of a process's worker teams calls
//   once for each loop under distribute parallel do, for its share of the
//   iterations, and each team's first wave once for each loop under
//   distribute: the loop's rounds (ProcessLoopRounds), with the values from
//   the control block's words, at `values`, and the thread's partial
//   results, at `partials`, which it stores back after the last round.
// - merk_team_loop, the same for the loops under parallel do in the bodies
//   of distribute loops, with the values from the team's local memory, which
//   each thread of the team calls. A function of its own, so that the
//   kernel's calls, which run a team loop from a distribute loop's body, do
//   not recurse, which would make the kernel's stack dynamic.
// - merk_process_loop_start(loop, partials): the reductions' identities.
// - merk_process_loop_reduce(loop, into, from): the partial results at
//   `from` combined into those at `into`, by each reduction's operator.
void MerkGenerator::GenerateProcessLoops() {
  if (!target_.options().processKernels) {
    return;
  }
  mlir::Location loc{builder_.getUnknownLoc()};
  auto i64{builder_.getI64Type()};
  auto generic{mlir::LLVM::LLVMPointerType::get(
      &context_, target_.addressSpaces().generic)};
  mlir::OpBuilder::InsertionGuard guard{builder_};
  // 0 and 3 run loops, merk_process_loop and merk_team_loop.
  for (unsigned which{0}; which < 4; ++which) {
    builder_.setInsertionPointToEnd(module_.getBody());
    llvm::StringRef name{which == 0 ? "merk_process_loop"
            : which == 1            ? "merk_process_loop_start"
            : which == 2            ? "merk_process_loop_reduce"
                                    : "merk_team_loop"};
    bool runs{which == 0 || which == 3};
    // The partial results come as pointers, not words, so that, inlined
    // into the runtime's combine, they can stay in registers.
    llvm::SmallVector<mlir::Type> parameters{i64};
    parameters.append(
        runs ? 8 : which, runs ? mlir::Type{i64} : mlir::Type{generic});
    auto proc{merk::ProcOp::create(builder_, loc, name,
        builder_.getFunctionType(parameters, {}), merk::Determinism::Det)};
    proc->setAttr(kProcessRootAttrName, builder_.getUnitAttr());
    mlir::Block *entry{proc.addEntryBlock()};
    builder_.setInsertionPointToStart(entry);
    // The loops that the procedure has a case for, by their numbers.
    llvm::SmallVector<std::size_t> numbers;
    for (auto [number, loop] : llvm::enumerate(processLoops_)) {
      if (!runs || (which == 3) == (loop.kind == ProcessLoopKind::Team)) {
        numbers.push_back(number);
      }
    }
    if (numbers.empty()) {
      merk::SucceedOp::create(builder_, loc, mlir::ValueRange{});
      continue;
    }
    llvm::SmallVector<mlir::Attribute> cases;
    for (std::size_t number : numbers) {
      cases.push_back(builder_.getArrayAttr(
          {builder_.getI64IntegerAttr(static_cast<std::int64_t>(number))}));
    }
    auto op{merk::SwitchOp::create(builder_, loc, mlir::TypeRange{},
        entry->getArgument(0), builder_.getArrayAttr(cases),
        /*canFail=*/false)};
    for (auto [region, number] :
        llvm::zip_equal(op.getCaseRegions(), numbers)) {
      const ProcessLoopCase &loop{processLoops_[number]};
      builder_.setInsertionPointToStart(&region.emplaceBlock());
      if (runs) {
        ProcessLoopShare(loop, entry, generic, loc);
      } else if (which == 1) {
        mlir::Value partials{entry->getArgument(1)};
        for (auto [index, reduction] : llvm::enumerate(loop.reductions)) {
          StoreWord(builder_, loc, partials, static_cast<std::int32_t>(index),
              WordBits(builder_, loc,
                  ReductionIdentity(reduction.op, reduction.type, loc)));
        }
      } else {
        mlir::Value into{entry->getArgument(1)};
        mlir::Value from{entry->getArgument(2)};
        for (auto [index, reduction] : llvm::enumerate(loop.reductions)) {
          auto at{static_cast<std::int32_t>(index)};
          mlir::Value a{FromWordBits(builder_, loc, reduction.type,
              LoadWord(builder_, loc, into, at))};
          mlir::Value b{FromWordBits(builder_, loc, reduction.type,
              LoadWord(builder_, loc, from, at))};
          StoreWord(builder_, loc, into, at,
              WordBits(
                  builder_, loc, ReductionCombine(reduction.op, a, b, loc)));
        }
      }
      merk::YieldOp::create(builder_, loc, mlir::ValueRange{});
    }
    builder_.setInsertionPointAfter(op);
    merk::SucceedOp::create(builder_, loc, mlir::ValueRange{});
  }
}

// A thread's share of the loop, in merk_process_loop's case for it, whose
// arguments `entry` has (GenerateProcessLoops): the loop's words and the
// thread's partial results loaded once, its rounds, and the partial results
// stored back.
void MerkGenerator::ProcessLoopShare(const ProcessLoopCase &loop,
    mlir::Block *entry, mlir::Type generic, mlir::Location loc) {
  mlir::Value values{mlir::LLVM::IntToPtrOp::create(
      builder_, loc, generic, entry->getArgument(7))};
  mlir::Value partials{mlir::LLVM::IntToPtrOp::create(
      builder_, loc, generic, entry->getArgument(8))};
  // The rounds' arguments: the rounds, the first iteration, the stride, the
  // count, the first counter and the step, then the body's inputs but the
  // counter and the reductions' values, then those.
  llvm::SmallVector<mlir::Value> arguments{entry->getArgument(2),
      entry->getArgument(1), entry->getArgument(3), entry->getArgument(4),
      entry->getArgument(5), entry->getArgument(6)};
  // Every thread reads the same words, but through memory, so each is
  // marked uniform for the target: an array the loop updates atomically
  // then has its address in scalar registers, and the backend can combine
  // a wave's operations on one element (TargetInfo's
  // AtomicAddressSpace).
  std::int32_t next{0};
  for (auto [index, type] : llvm::enumerate(loop.inputs)) {
    if (index == loop.counter || IsReductionInput(loop, index)) {
      continue;
    }
    // A flat record's fields, a word each (ProcessLoop), which the rounds
    // take as they take scalars, making the record for each call of the
    // body (ProcessLoopRounds).
    if (std::optional<merk::ConstructorAttr> record{LoopRecord(type)}) {
      for (mlir::Type field : record->getFields()) {
        mlir::Value word{target_.Uniform(
            builder_, loc, LoadWord(builder_, loc, values, next++))};
        arguments.push_back(FromWordBits(builder_, loc, field, word));
      }
      continue;
    }
    mlir::Value word{
        target_.Uniform(builder_, loc, LoadWord(builder_, loc, values, next++))};
    arguments.push_back(FromWordBits(builder_, loc, type, word));
  }
  for (auto [index, reduction] : llvm::enumerate(loop.reductions)) {
    arguments.push_back(FromWordBits(builder_, loc, reduction.type,
        LoadWord(builder_, loc, partials, static_cast<std::int32_t>(index))));
  }
  // Under schedule(dynamic), the rounds take the address of the word the
  // threads claim iterations from instead of their number: the same in
  // every thread, so that the backend can combine a wave's claims.
  merk::ProcOp rounds;
  if (loop.claimChunk) {
    auto i64{builder_.getI64Type()};
    arguments[0] = target_.Uniform(builder_, loc,
        mlir::arith::AddIOp::create(builder_, loc, entry->getArgument(7),
            IntegerConstant(i64,
                static_cast<std::int64_t>(loop.claims) * target_.WordBits() / 8,
                loc)));
    rounds = ProcessLoopClaims(loop, loc);
  } else {
    rounds = ProcessLoopRounds(loop, /*chunk=*/false, loc);
  }
  auto call{merk::CallOp::create(builder_, loc,
      rounds.getFunctionType().getResults(), rounds.getSymName(), arguments)};
  for (auto [index, result] : llvm::enumerate(call.getResults())) {
    StoreWord(builder_, loc, partials, static_cast<std::int32_t>(index),
        WordBits(builder_, loc, result));
  }
}

// A type of one constructor, with no hidden fields, of two or more fields
// that are all integers or floats: a flat record, which lowering keeps by
// value (Records.h), so a loop's body takes it in a word for each field
// and taking it apart and making it again costs no cell. As one word, the
// record is boxed in a cell for each run of the loop: under parallel do in
// a distribute loop's body, the team's first wave made it with the GPU's
// malloc in every iteration of the distribute loop, and freed it only as
// the process ended, 31 ms of a 32.6 ms step of SERGHEI's valley flood
// (docs/EXPERIMENTS.md, 2c).
std::optional<merk::ConstructorAttr> MerkGenerator::LoopRecord(
    mlir::Type type) {
  auto term{mlir::dyn_cast<merk::TermType>(type)};
  if (!term) {
    return std::nullopt;
  }
  for (auto def : module_.getOps<merk::TypeDefOp>()) {
    if (def.getName() != term.getName()) {
      continue;
    }
    if (def.getConstructors().size() != 1) {
      return std::nullopt;
    }
    auto constructor{
        mlir::cast<merk::ConstructorAttr>(def.getConstructors()[0])};
    llvm::ArrayRef<mlir::Type> fields{constructor.getFields()};
    if (constructor.getHidden() != 0 || fields.size() < 2 ||
        !llvm::all_of(fields, [](mlir::Type field) {
          return mlir::isa<mlir::IntegerType, mlir::FloatType>(field);
        })) {
      return std::nullopt;
    }
    return constructor;
  }
  return std::nullopt;
}

// Whether the body's input at `index` is a reduction's value.
bool MerkGenerator::IsReductionInput(
    const ProcessLoopCase &loop, std::size_t index) {
  return llvm::any_of(loop.reductions,
      [&](const ProcessLoopReduction &r) { return r.input == index; });
}

// The rounds of a thread's share of the loop, a procedure of their own that
// calls itself for the next round, which becomes a loop:
//
//   rounds(Rounds, I, Stride, Count, First, Step, Values..., Partials...) =
//     if Rounds > 0 then
//       Next = (if I < Count then the body's reductions' next values, with
//         the counter First + I * Step, else Partials),
//       a barrier across the team,
//       rounds(Rounds - 1, I + Stride, ..., Next...)
//     else Partials
//
// Every thread of a team goes round as often, so all reach each barrier. A
// distribute loop's rounds, which a team's first wave runs alone, have none,
// nor do a chunk's (`chunk`), the iterations that a thread claimed under
// schedule(dynamic) (ProcessLoopClaims), which it runs with a stride of 1.
merk::ProcOp MerkGenerator::ProcessLoopRounds(
    const ProcessLoopCase &loop, bool chunk, mlir::Location loc) {
  auto i64{builder_.getI64Type()};
  llvm::SmallVector<mlir::Type> parameters(6, i64);
  llvm::SmallVector<mlir::Type> results;
  for (auto [index, type] : llvm::enumerate(loop.inputs)) {
    if (index == loop.counter || IsReductionInput(loop, index)) {
      continue;
    }
    if (std::optional<merk::ConstructorAttr> record{LoopRecord(type)}) {
      parameters.append(record->getFields().begin(), record->getFields().end());
    } else {
      parameters.push_back(type);
    }
  }
  for (const ProcessLoopReduction &reduction : loop.reductions) {
    parameters.push_back(reduction.type);
    results.push_back(reduction.type);
  }
  // A loop of the kind's code and of its variant for its words calls the
  // same body, with the same rounds.
  std::string name{loop.body + (chunk ? "$chunk" : "$rounds")};
  if (auto made{module_.lookupSymbol<merk::ProcOp>(name)}) {
    return made;
  }
  mlir::OpBuilder::InsertionGuard guard{builder_};
  builder_.setInsertionPointToEnd(module_.getBody());
  auto proc{merk::ProcOp::create(builder_, loc, name,
      builder_.getFunctionType(parameters, results), merk::Determinism::Det)};
  proc.setPrivate();
  mlir::Block *entry{proc.addEntryBlock()};
  builder_.setInsertionPointToStart(entry);
  mlir::Value remaining{entry->getArgument(0)};
  mlir::Value i{entry->getArgument(1)};
  mlir::Value stride{entry->getArgument(2)};
  mlir::Value count{entry->getArgument(3)};
  mlir::Value first{entry->getArgument(4)};
  mlir::Value step{entry->getArgument(5)};
  std::size_t words{parameters.size() - 6 - loop.reductions.size()};
  auto values{entry->getArguments().slice(6, words)};
  auto partials{entry->getArguments().slice(6 + words)};
  mlir::Value zero{IntegerConstant(i64, 0, loc)};
  auto more{merk::IteOp::create(builder_, loc, results)};
  builder_.setInsertionPointToStart(&more.getCondition().emplaceBlock());
  merk::GuardOp::create(builder_, loc,
      mlir::arith::CmpIOp::create(
          builder_, loc, mlir::arith::CmpIPredicate::sgt, remaining, zero));
  merk::YieldOp::create(builder_, loc, mlir::ValueRange{});
  builder_.setInsertionPointToStart(&more.getThenRegion().emplaceBlock());
  // This round's iteration, if the thread has one.
  auto iteration{merk::IteOp::create(builder_, loc, results)};
  {
    mlir::OpBuilder::InsertionGuard roundGuard{builder_};
    builder_.setInsertionPointToStart(&iteration.getCondition().emplaceBlock());
    merk::GuardOp::create(builder_, loc,
        mlir::arith::CmpIOp::create(
            builder_, loc, mlir::arith::CmpIPredicate::slt, i, count));
    merk::YieldOp::create(builder_, loc, mlir::ValueRange{});
    builder_.setInsertionPointToStart(
        &iteration.getThenRegion().emplaceBlock());
    llvm::SmallVector<mlir::Value> inputs;
    std::size_t nextValue{0};
    for (auto [index, type] : llvm::enumerate(loop.inputs)) {
      if (index == loop.counter) {
        inputs.push_back(mlir::arith::AddIOp::create(builder_, loc, first,
            mlir::arith::MulIOp::create(builder_, loc, i, step)));
        continue;
      }
      auto reduction{llvm::find_if(loop.reductions,
          [&](const ProcessLoopReduction &r) { return r.input == index; })};
      if (reduction != loop.reductions.end()) {
        inputs.push_back(partials[reduction - loop.reductions.begin()]);
        continue;
      }
      // A flat record, from its fields (ProcessLoopShare).
      if (std::optional<merk::ConstructorAttr> record{LoopRecord(type)}) {
        std::size_t fields{record->getFields().size()};
        inputs.push_back(merk::ConstructOp::create(builder_, loc, type,
            merk::FunctorAttr::get(
                &context_, record->getName(), static_cast<unsigned>(fields)),
            values.slice(nextValue, fields)));
        nextValue += fields;
        continue;
      }
      inputs.push_back(values[nextValue++]);
    }
    auto body{
        merk::CallOp::create(builder_, loc, loop.results, loop.body, inputs)};
    llvm::SmallVector<mlir::Value> next;
    for (const ProcessLoopReduction &reduction : loop.reductions) {
      next.push_back(body->getResult(reduction.output));
    }
    merk::YieldOp::create(builder_, loc, next);
    builder_.setInsertionPointToStart(
        &iteration.getElseRegion().emplaceBlock());
    merk::YieldOp::create(builder_, loc, partials);
  }
  if (loop.kind != ProcessLoopKind::Teams && !chunk) {
    merk::ForeignCallOp::create(builder_, loc, mlir::TypeRange{},
        "merk_device_sync_threads", mlir::ValueRange{}, /*can_fail=*/false);
  }
  llvm::SmallVector<mlir::Value> arguments{
      mlir::arith::SubIOp::create(
          builder_, loc, remaining, IntegerConstant(i64, 1, loc)),
      mlir::arith::AddIOp::create(builder_, loc, i, stride), stride, count,
      first, step};
  arguments.append(values.begin(), values.end());
  arguments.append(
      iteration.getResults().begin(), iteration.getResults().end());
  auto again{merk::CallOp::create(builder_, loc, results, name, arguments)};
  merk::YieldOp::create(builder_, loc, again.getResults());
  builder_.setInsertionPointToStart(&more.getElseRegion().emplaceBlock());
  merk::YieldOp::create(builder_, loc, partials);
  builder_.setInsertionPointAfter(more);
  merk::SucceedOp::create(builder_, loc, more.getResults());
  return proc;
}

// A thread's share of a loop under schedule(dynamic), a procedure of its own
// that calls itself for the next claim, which becomes a loop:
//
//   claims(Claims, _, _, Count, First, Step, Values..., Partials...) =
//     J = the word at Claims, atomically increased by Chunk,
//     if J < Count then
//       claims(Claims, ..., chunk(Chunk, J, 1, Count, First, Step,
//         Values..., Partials...))
//     else Partials
//
// with the rounds of a chunk (ProcessLoopRounds), which have no barrier: a
// thread goes on as soon as its iterations end, which suits a loop whose
// iterations take uneven times, as UTS's that push each node's children.
// The word is the one after the loop's words, which the process set to 0
// (ProcessLoop): in its control block, or in the team's local memory for a
// loop under parallel do in a distribute loop's body. Every thread of a wave
// claims from the same word, so the backend makes their claims one atomic
// operation, which gives the wave's lanes consecutive iterations, as the
// static schedule's rounds do.
merk::ProcOp MerkGenerator::ProcessLoopClaims(
    const ProcessLoopCase &loop, mlir::Location loc) {
  merk::ProcOp chunk{ProcessLoopRounds(loop, /*chunk=*/true, loc)};
  mlir::FunctionType type{chunk.getFunctionType()};
  std::string name{loop.body + "$claims"};
  if (auto made{module_.lookupSymbol<merk::ProcOp>(name)}) {
    return made;
  }
  mlir::OpBuilder::InsertionGuard guard{builder_};
  builder_.setInsertionPointToEnd(module_.getBody());
  auto proc{merk::ProcOp::create(
      builder_, loc, name, type, merk::Determinism::Det)};
  proc.setPrivate();
  mlir::Block *entry{proc.addEntryBlock()};
  builder_.setInsertionPointToStart(entry);
  auto i64{builder_.getI64Type()};
  mlir::Value claims{entry->getArgument(0)};
  mlir::Value count{entry->getArgument(3)};
  std::size_t words{type.getNumInputs() - 6 - loop.reductions.size()};
  auto values{entry->getArguments().slice(6, words)};
  auto partials{entry->getArguments().slice(6 + words)};
  // The word's address: generic, then in the address space it is in.
  bool team{loop.kind == ProcessLoopKind::Team};
  mlir::Value address{mlir::LLVM::IntToPtrOp::create(builder_, loc,
      mlir::LLVM::LLVMPointerType::get(
          &context_, target_.addressSpaces().generic),
      claims)};
  unsigned space{
      team ? target_.addressSpaces().shared : target_.AtomicAddressSpace()};
  if (space != target_.addressSpaces().generic) {
    address = mlir::LLVM::AddrSpaceCastOp::create(builder_, loc,
        mlir::LLVM::LLVMPointerType::get(&context_, space), address);
  }
  mlir::Value size{IntegerConstant(i64, loop.claimChunk, loc)};
  mlir::Value j{mlir::LLVM::AtomicRMWOp::create(builder_, loc,
      mlir::LLVM::AtomicBinOp::add, address, size,
      mlir::LLVM::AtomicOrdering::monotonic, team ? "workgroup" : "agent")};
  auto more{merk::IteOp::create(builder_, loc, type.getResults())};
  builder_.setInsertionPointToStart(&more.getCondition().emplaceBlock());
  merk::GuardOp::create(builder_, loc,
      mlir::arith::CmpIOp::create(
          builder_, loc, mlir::arith::CmpIPredicate::slt, j, count));
  merk::YieldOp::create(builder_, loc, mlir::ValueRange{});
  builder_.setInsertionPointToStart(&more.getThenRegion().emplaceBlock());
  llvm::SmallVector<mlir::Value> arguments{
      size, j, IntegerConstant(i64, 1, loc), count, entry->getArgument(4),
      entry->getArgument(5)};
  arguments.append(values.begin(), values.end());
  arguments.append(partials.begin(), partials.end());
  auto ran{merk::CallOp::create(builder_, loc, type.getResults(),
      chunk.getSymName(), arguments)};
  llvm::SmallVector<mlir::Value> next{entry->getArguments().take_front(6)};
  next.append(values.begin(), values.end());
  next.append(ran.getResults().begin(), ran.getResults().end());
  auto again{merk::CallOp::create(builder_, loc, type.getResults(), name, next)};
  merk::YieldOp::create(builder_, loc, again.getResults());
  builder_.setInsertionPointToStart(&more.getElseRegion().emplaceBlock());
  merk::YieldOp::create(builder_, loc, partials);
  builder_.setInsertionPointAfter(more);
  merk::SucceedOp::create(builder_, loc, more.getResults());
  return proc;
}

// Whether the kind's code, or a procedure of the module that it calls, has a
// loop under distribute parallel do or distribute, as check-gpu-code follows
// them.
bool MerkGenerator::KindRunsLoops(const parser::ProcessDecl &decl) {
  const Procedure *procedure{KindProcedure(decl)};
  if (!procedure) {
    return false;
  }
  llvm::DenseSet<const ProcedureBody *> visited;
  llvm::SmallVector<const ProcedureBody *> pending;
  llvm::SmallVector<const Body *> goals;
  if (const ProcedureBody *body{determinism_.BodyOf(*procedure)}) {
    pending.push_back(body);
  }
  while (!pending.empty()) {
    const ProcedureBody *body{pending.pop_back_val()};
    if (!visited.insert(body).second || !body->body) {
      continue;
    }
    goals.assign({body->body});
    while (!goals.empty()) {
      const Body *goal{goals.pop_back_val()};
      if (goal->kind == BodyKind::Scope && goal->directive &&
          parser::IsProcessTeamsLoop(goal->directive->id)) {
        return true;
      }
      if ((goal->kind == BodyKind::Call ||
              (goal->kind == BodyKind::Unify &&
                  goal->unify == semantics::UnifyKind::Call)) &&
          goal->modes && goal->modes->callee &&
          goal->modes->callee->symbol->module == moduleName_) {
        if (const ProcedureBody *called{
                determinism_.BodyOf(*goal->modes->callee)}) {
          pending.push_back(called);
        }
      }
      if (goal->lambda) {
        goals.push_back(goal->lambda);
      }
      for (const semantics::SwitchCase &arm : goal->cases) {
        goals.push_back(arm.goal);
      }
      goals.append(goal->goals.begin(), goal->goals.end());
    }
  }
  return false;
}

// The bodies of the module's procedures that the goal calls, as
// KindRunsLoops follows them, and, if `distributes`, its goals under
// distribute, which are not followed into.
void MerkGenerator::CalledBodies(const Body &goal,
    llvm::SmallVectorImpl<const ProcedureBody *> &called,
    llvm::SmallVectorImpl<const Body *> *distributes) {
  llvm::SmallVector<const Body *> goals{&goal};
  while (!goals.empty()) {
    const Body *g{goals.pop_back_val()};
    if (distributes && g->kind == BodyKind::Scope && g->directive &&
        g->directive->id == llvm::omp::Directive::OMPD_teams_distribute) {
      distributes->push_back(g);
      continue;
    }
    if ((g->kind == BodyKind::Call ||
            (g->kind == BodyKind::Unify &&
                g->unify == semantics::UnifyKind::Call)) &&
        g->modes && g->modes->callee &&
        g->modes->callee->symbol->module == moduleName_) {
      if (const ProcedureBody *body{determinism_.BodyOf(*g->modes->callee)}) {
        called.push_back(body);
      }
    }
    if (g->lambda) {
      goals.push_back(g->lambda);
    }
    for (const semantics::SwitchCase &arm : g->cases) {
      goals.push_back(arm.goal);
    }
    goals.append(g->goals.begin(), g->goals.end());
  }
}

// In a device's compile of GPU processes, the bodies that the goals of the
// kinds' distribute loops reach, whose parallel do loops run across a team's
// threads (ProcessLoop), as check-gpu-code follows them.
void MerkGenerator::CollectTeamBodies() {
  if (!target_.options().processKernels) {
    return;
  }
  llvm::SmallVector<const ProcedureBody *> pending;
  for (const parser::ProcessDecl *decl : gpuKinds_) {
    if (const Procedure *procedure{KindProcedure(*decl)}) {
      if (const ProcedureBody *body{determinism_.BodyOf(*procedure)}) {
        pending.push_back(body);
      }
    }
  }
  llvm::DenseSet<const ProcedureBody *> reached;
  llvm::SmallVector<const Body *> distributes;
  while (!pending.empty()) {
    const ProcedureBody *body{pending.pop_back_val()};
    if (body->body && reached.insert(body).second) {
      CalledBodies(*body->body, pending, &distributes);
    }
  }
  for (const Body *distribute : distributes) {
    CalledBodies(*distribute, pending, nullptr);
  }
  while (!pending.empty()) {
    const ProcedureBody *body{pending.pop_back_val()};
    if (body->body && teamBodies_.insert(body).second) {
      CalledBodies(*body->body, pending, nullptr);
    }
  }
}

// A global of the module with `bytes`, constant and internal.
static mlir::LLVM::GlobalOp BytesGlobal(mlir::OpBuilder &builder,
    mlir::Location loc, llvm::StringRef name, llvm::StringRef bytes,
    std::uint64_t alignment) {
  auto type{mlir::LLVM::LLVMArrayType::get(
      builder.getI8Type(), static_cast<unsigned>(bytes.size()))};
  auto global{mlir::LLVM::GlobalOp::create(builder, loc, type,
      /*isConstant=*/true, mlir::LLVM::Linkage::Internal, name,
      builder.getStringAttr(bytes))};
  global.setAlignment(alignment);
  return global;
}

// The bytes of stack a lane that the calls of the image's kernel take at
// most, outside any recursion, from its AMDGPU metadata, if its stack is
// not fixed, which the runtime checks against the stack that it launches the
// kernel with (runtime/gpu-processes.cpp); or 0 for a kernel whose stack
// size is fixed, which the plugin launches with its own. An image without
// the metadata, which the runtime cannot load either, has 0 too.
static std::uint64_t StackFrames(llvm::StringRef image) {
  llvm::Expected<std::unique_ptr<llvm::object::ObjectFile>> object{
      llvm::object::ObjectFile::createObjectFile(
          llvm::MemoryBufferRef{image, "image"})};
  if (!object) {
    llvm::consumeError(object.takeError());
    return 0;
  }
  auto *elf{llvm::dyn_cast<llvm::object::ELF64LEObjectFile>(object->get())};
  if (!elf) {
    return 0;
  }
  const auto &file{elf->getELFFile()};
  auto headers{file.program_headers()};
  if (!headers) {
    llvm::consumeError(headers.takeError());
    return 0;
  }
  for (const auto &header : *headers) {
    if (header.p_type != llvm::ELF::PT_NOTE) {
      continue;
    }
    llvm::Error error{llvm::Error::success()};
    for (const auto &note : file.notes(header, error)) {
      if (note.getName() != "AMDGPU" ||
          note.getType() != llvm::ELF::NT_AMDGPU_METADATA) {
        continue;
      }
      auto desc{note.getDesc(header.p_align)};
      llvm::msgpack::Document document;
      if (!document.readFromBlob(
              llvm::StringRef{
                  reinterpret_cast<const char *>(desc.data()), desc.size()},
              /*Multi=*/false)) {
        continue;
      }
      llvm::msgpack::DocNode &kernels{
          document.getRoot().getMap(true)["amdhsa.kernels"]};
      if (!kernels.isArray()) {
        continue;
      }
      for (llvm::msgpack::DocNode &kernel : kernels.getArray()) {
        if (!kernel.isMap()) {
          continue;
        }
        llvm::msgpack::MapDocNode &fields{kernel.getMap()};
        llvm::msgpack::DocNode &name{fields[".name"]};
        if (!name.isString() || name.getString() != "merk_place") {
          continue;
        }
        llvm::msgpack::DocNode &dynamic{fields[".uses_dynamic_stack"]};
        llvm::msgpack::DocNode &frames{fields[".private_segment_fixed_size"]};
        if (dynamic.getKind() != llvm::msgpack::Type::Boolean ||
            !dynamic.getBool() ||
            frames.getKind() != llvm::msgpack::Type::UInt) {
          llvm::consumeError(std::move(error));
          return 0;
        }
        std::uint64_t bytes{frames.getUInt()};
        llvm::consumeError(std::move(error));
        return bytes;
      }
    }
    llvm::consumeError(std::move(error));
  }
  return 0;
}

// The host's compile of a module with kinds that run on a GPU embeds the
// image of their kernels for each GPU that -fembed-process-image= names,
// as gpu:file, and registers each at start-up, with the module's name, the
// GPU's and its kinds' names, in their order, separated by spaces, and the
// stack its kernel's calls take (StackFrames), in a
// procedure that a constructor calls, as message types are registered. The
// runtime loads an image when a process is first spawned on a GPU of its kind
// (step 4c). False after reporting an image that cannot be read.
bool MerkGenerator::RegisterProcessImages() {
  if (gpuKinds_.empty() || target_.options().IsDevice() ||
      target_.options().processImages.empty()) {
    return true;
  }
  mlir::Location loc{builder_.getUnknownLoc()};
  struct Image {
    std::string gpu;
    std::unique_ptr<llvm::MemoryBuffer> bytes;
  };
  llvm::SmallVector<Image> images;
  for (llvm::StringRef option : target_.options().processImages) {
    auto [gpu, file]{option.split(':')};
    if (gpu.empty() || file.empty()) {
      mlir::emitError(loc) << "-fembed-process-image=" << option
                           << ": expected the GPU and the image's file, as "
                              "gfx1030:file";
      return false;
    }
    llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> bytes{
        llvm::MemoryBuffer::getFile(file, /*IsText=*/false,
            /*RequiresNullTerminator=*/false)};
    if (!bytes) {
      mlir::emitError(loc) << "cannot read the GPU processes' image " << file
                           << ": " << bytes.getError().message();
      return false;
    }
    images.push_back({gpu.str(), std::move(*bytes)});
  }
  mlir::OpBuilder::InsertionGuard guard{builder_};
  builder_.setInsertionPointToEnd(module_.getBody());
  std::string prefix{moduleName_.str() + ".merk_process_image"};
  // C strings, and the image aligned as an ELF file's headers must be.
  mlir::LLVM::GlobalOp name{BytesGlobal(builder_, loc, prefix + ".module",
      (moduleName_ + llvm::StringRef("\0", 1)).str(), 1)};
  std::string kindNames;
  for (const parser::ProcessDecl *decl : gpuKinds_) {
    kindNames += (kindNames.empty() ? "" : " ") + decl->name.str();
  }
  mlir::LLVM::GlobalOp kinds{BytesGlobal(
      builder_, loc, prefix + ".kinds", kindNames + std::string(1, '\0'), 1)};
  // For each kind, in the same order, 1 if it runs loops across teams, so
  // that its spawn gives it worker teams, else 0.
  std::string loopFlags;
  for (const parser::ProcessDecl *decl : gpuKinds_) {
    loopFlags += KindRunsLoops(*decl) ? '1' : '0';
  }
  mlir::LLVM::GlobalOp loops{BytesGlobal(
      builder_, loc, prefix + ".loops", loopFlags + std::string(1, '\0'), 1)};
  llvm::SmallVector<std::pair<mlir::LLVM::GlobalOp, mlir::LLVM::GlobalOp>>
      globals;
  for (const Image &image : images) {
    std::string stem{prefix + "." + image.gpu};
    globals.push_back({BytesGlobal(builder_, loc, stem + ".gpu",
                           image.gpu + std::string(1, '\0'), 1),
        BytesGlobal(builder_, loc, stem, image.bytes->getBuffer(), 16)});
  }
  std::string procName{moduleName_.str() + ".merk_register_process_images"};
  auto proc{merk::ProcOp::create(builder_, loc, procName,
      builder_.getFunctionType({}, {}), merk::Determinism::Det)};
  proc.setPrivate();
  builder_.setInsertionPointToStart(proc.addEntryBlock());
  auto i64{builder_.getI64Type()};
  for (auto [image, globalPair] : llvm::zip_equal(images, globals)) {
    auto [gpu, bytes]{globalPair};
    merk::ForeignCallOp::create(builder_, loc, mlir::TypeRange{},
        "merk_register_process_image",
        mlir::ValueRange{mlir::LLVM::AddressOfOp::create(builder_, loc, name),
            mlir::LLVM::AddressOfOp::create(builder_, loc, gpu),
            mlir::LLVM::AddressOfOp::create(builder_, loc, bytes),
            IntegerConstant(i64,
                static_cast<std::int64_t>(image.bytes->getBufferSize()), loc),
            mlir::LLVM::AddressOfOp::create(builder_, loc, kinds),
            IntegerConstant(i64,
                static_cast<std::int64_t>(
                    StackFrames(image.bytes->getBuffer())),
                loc),
            mlir::LLVM::AddressOfOp::create(builder_, loc, loops)},
        /*can_fail=*/false);
  }
  merk::SucceedOp::create(builder_, loc, mlir::ValueRange{});
  builder_.setInsertionPointToEnd(module_.getBody());
  merk::ConstructorOp::create(builder_, loc, procName);
  return true;
}

} // namespace mlirgen
} // namespace merkurius::codegen
