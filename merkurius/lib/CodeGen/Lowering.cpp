//===-- lib/CodeGen/Lowering.cpp ------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "merkurius/CodeGen/Lowering.h"
#include "RecordPhis.h"
#include "Records.h"
#include "merkurius/CodeGen/DeviceLibrary.h"
#include "merkurius/CodeGen/MLIRGen.h"
#include "merkurius/Dialect/Merk/IR/MerkDialect.h"
#include "merkurius/Dialect/Mrt/IR/MrtDialect.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Linker/Linker.h"
#include "llvm/Object/OffloadBinary.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/StandardInstrumentations.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FileUtilities.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Transforms/Utils/ModuleUtils.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/Dialect/OpenMP/Transforms/Passes.h"
#include "mlir/Dialect/OpenMP/Utils/Utils.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/OpenMP/OpenMPToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Target/LLVMIR/LLVMTranslationInterface.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/RegionUtils.h"
#include <functional>

namespace merkurius::codegen {

static constexpr llvm::StringLiteral kWordOfBits{"merk.word_of_bits"};

namespace {

// The runtime's function that reports an uncaught exception and exits.
constexpr llvm::StringLiteral kThrowSymbol{"merk_library_error"};
constexpr llvm::StringLiteral kHeapAddressSymbol{"merk.heap_address"};
constexpr llvm::StringLiteral kTrailAddressSymbol{"merk.trail_address"};
// The library's procedures that a receive goal's loop on the host calls
// (LowerSelect): process.select_resolve and process.select_closed.
constexpr llvm::StringLiteral kSelectResolve{"process.select_resolve_4_0"};
constexpr llvm::StringLiteral kSelectClosed{"process.select_closed_0_0"};
constexpr llvm::StringLiteral kSelectMailboxClosed{
    "process.select_mailbox_closed_0_0"};
// process.any's procedure, a plain receive's matcher that takes every
// message, which the loop does not call.
constexpr llvm::StringLiteral kAnyMatcher{"process.any_2_0"};
// Where MerkTrail keeps the entries in use and the number of live marks
// (runtime/trail.h).
constexpr std::int32_t kTrailTopOffset{8};
constexpr std::int32_t kTrailMarksOffset{24};
constexpr std::int32_t kTrailLiveOffset{32};
constexpr std::int32_t kTrailMarkCapacityOffset{40};
constexpr unsigned kHeapAddressSpace{1};

// Whether a procedure of this determinism returns a success flag (design
// document, "Calling convention").
bool CanFail(merk::Determinism determinism) {
  return determinism == merk::Determinism::Semidet ||
      determinism == merk::Determinism::Failure ||
      determinism == merk::Determinism::CcNondet;
}

// The layout of a type defined by constructors (design document, "Type
// representation"), chosen from its merk.type_def. Cells are headerless.
// A type of constants only is a word, each constant its number. A type of
// one constructor of one argument is the argument. Any other is a word
// that is a constant, a small integer shifted past the primary tag, or a
// pointer to a cell of a constructor's arguments, with a 3-bit primary tag
// for the constructor: tag 0 is the constants' if there are any, and when
// the constructors with arguments outnumber the tags left, the last tag is
// shared, and the cell's first word is a secondary tag.
struct TermLayout {
  enum class Kind { Enum, NoTag, Cells } kind{Kind::Cells};
  // Its LLVM type: a word for an Enum, the argument's for a NoTag, and a
  // pointer for Cells.
  mlir::Type type;
  struct Functor {
    std::string name;
    // The number of its cell's fields, of which the first `hidden` are an
    // existentially typed constructor's type_infos and typeclass_infos
    // (Merk_ConstructorAttr).
    unsigned arity;
    unsigned hidden{0};
    // How many of those are type_infos; the rest are typeclass_infos.
    unsigned hiddenTypeInfos{0};
    // A constant's word, or a cell's primary tag and secondary tag.
    std::int64_t value{0};
    unsigned tag{0};
    std::optional<std::int64_t> secondary;
    llvm::SmallVector<mlir::Type> fields;
  };
  std::vector<Functor> functors;
  bool constants{false};
  // The tag that constructors share, if they do.
  std::optional<unsigned> shared;

  const Functor *Find(merk::FunctorAttr functor) const {
    for (const Functor &f : functors) {
      if (f.name == functor.getName() &&
          f.arity - f.hidden == functor.getArity()) {
        return &f;
      }
    }
    return nullptr;
  }
};

// In a GPU process's image, the section of static cells and strings, which
// merk_device_free leaves alone, as it finds by the section's __start_ and
// __stop_ symbols (runtime/device/device.cpp).
constexpr llvm::StringLiteral kStaticSection{"merk_static"};

constexpr unsigned kTagBits{3};
constexpr unsigned kTags{1u << kTagBits};

// A value known at compile time, which a static cell's field can hold
// (design document, "Type representation", ground terms): an integer or
// float constant, a string's bytes, a constant's word among cells, or a
// static cell, tagged. `key` names it, so that equal cells are one.
struct StaticValue {
  enum class Kind { Integer, Float, String, Word, Cell } kind;
  mlir::Type type;
  mlir::Attribute value;
  mlir::LLVM::GlobalOp cell;
  unsigned tag{0};
  std::string key;
};

// Whether a type constructor's type_infos have the number of their arguments
// in word 1: a tuple's and a higher-order type's.
static bool VariableArity(llvm::StringRef constructor) {
  return constructor.starts_with("{}") || constructor.starts_with("pred/") ||
      constructor.starts_with("func/");
}

// A call in tail position of a procedure of another type than its caller's,
// on a target without the tail calling convention (CallCode).
constexpr llvm::StringLiteral kTailOfOtherTypeAttrName{
    "merk.tail_of_other_type"};

// Lowering is its rewriter's listener, to note the root types of the values
// that calls make (notifyOperationReplaced).
class Lowerer : public mlir::RewriterBase::Listener {
public:
  Lowerer(mlir::ModuleOp module, const TargetInfo &target,
      llvm::StringRef clang = {})
      : module_{module}, rewriter_{module.getContext()},
        cconv_{target.HasTailCallConvention() ? mlir::LLVM::CConv::Tail
                                              : mlir::LLVM::CConv::C},
        registers_{target.Results()}, target_{target}, clang_{clang} {
    auto offload{mlir::dyn_cast<mlir::omp::OffloadModuleInterface>(
        module.getOperation())};
    kernels_ = target.options().processKernels;
    device_ = kernels_ ||
        (mlir::omp::isOpenMPModule(module) && offload &&
            offload.getIsTargetDevice());
    rewriter_.setListener(this);
  }
  llvm::LogicalResult Lower();
  // Notes on the call that makes a lowered op's result of a monomorphic root
  // type what that type is (kResultTypesAttrName). The optimizer can keep
  // such a value live past a safepoint where no bundle lists it, as when it
  // sinks a call that only reads its bits after an allocation; the
  // statepoint pass then has its type from the call.
  void notifyOperationReplaced(
      mlir::Operation *op, mlir::ValueRange values) override;

private:
  // A pointer the collector will follow, or a word that may be one: its
  // address space tells the statepoint rewrite which pointers are roots
  // (docs/INPROGRESS.md, Heap pointers in an address space of their own). A
  // device has no collector, and there the number means something else.
  mlir::LLVM::LLVMPointerType HeapPointer() const {
    return mlir::LLVM::LLVMPointerType::get(
        mlir::ModuleOp{module_}.getContext(), device_ ? 0 : kHeapAddressSpace);
  }
  // A word that may hold a term is a heap pointer, so that the rewrite sees
  // it; an integer or a float in one is an inttoptr of its bits, which the
  // rewrite takes as its own base. A device has no collector.
  mlir::Type WordPointerOrInteger(mlir::MLIRContext *context) const {
    return device_ ? mlir::Type{mlir::IntegerType::get(context, 64)}
                   : mlir::Type{HeapPointer()};
  }
  // The heap pointer to something static, whose address is a constant.
  mlir::Value ToHeap(mlir::Value address, mlir::Location loc) {
    return device_ ? address
                   : mlir::LLVM::AddrSpaceCastOp::create(
                         rewriter_, loc, HeapPointer(), address)
                         .getResult();
  }
  // A pointer as C takes it, compiled with the module's foreign code or
  // known to the optimizer by its name, as strcmp is.
  mlir::Value ToC(mlir::Value operand, mlir::Location loc) {
    // Its type may still be merk's, from an operation not lowered yet.
    mlir::Value value{LoweredValue(operand, loc)};
    auto type{mlir::dyn_cast<mlir::LLVM::LLVMPointerType>(value.getType())};
    if (!type || type.getAddressSpace() != kHeapAddressSpace || device_) {
      return value;
    }
    return mlir::LLVM::AddrSpaceCastOp::create(rewriter_, loc,
        mlir::LLVM::LLVMPointerType::get(module_.getContext()), value);
  }
  mlir::Type CType(mlir::Type type) const {
    return type == mlir::Type{HeapPointer()}
        ? mlir::LLVM::LLVMPointerType::get(type.getContext())
        : type;
  }
  // A merk type's LLVM type: a string is a pointer to its bytes, an array a
  // pointer to its size and elements, and a term its layout's.
  mlir::Type Convert(mlir::Type type) const {
    if (mlir::isa<merk::StringType, merk::ArrayType, merk::TypeInfoType,
            merk::TypeclassInfoType, merk::ClosureType, merk::RefType>(type)) {
      return HeapPointer();
    }
    if (mlir::isa<merk::ContType, merk::EnvType>(type)) {
      return mlir::LLVM::LLVMPointerType::get(type.getContext());
    }
    if (mlir::isa<merk::WordType>(type)) {
      return WordPointerOrInteger(type.getContext());
    }
    if (auto term{mlir::dyn_cast<merk::TermType>(type)}) {
      auto it{layouts_.find(term.getName())};
      return it == layouts_.end() ? mlir::Type{HeapPointer()} : it->second.type;
    }
    if (auto record{mlir::dyn_cast<merk::RecordType>(type)}) {
      if (auto it{records_.find(record.getName())}; it != records_.end()) {
        return it->second;
      }
      return unions_.find(record.getName())->second.type;
    }
    return type;
  }
  llvm::SmallVector<mlir::Type> Convert(mlir::TypeRange types) const {
    return llvm::map_to_vector(
        types, [this](mlir::Type t) { return Convert(t); });
  }
  // A procedure's outputs as one LLVM value: none, the output, or a struct
  // of them, after the success flag of one that can fail (design document,
  // "Calling convention").
  mlir::Type ResultType(mlir::MLIRContext *context, mlir::TypeRange outputs,
      bool canFail = false) const {
    llvm::SmallVector<mlir::Type> types;
    if (canFail) {
      types.push_back(mlir::IntegerType::get(context, 1));
    }
    types.append(Convert(outputs));
    if (types.empty()) {
      return mlir::LLVM::LLVMVoidType::get(context);
    }
    if (types.size() == 1) {
      return types.front();
    }
    return mlir::LLVM::LLVMStructType::getLiteral(context, types);
  }
  // The layouts of the module's merk.type_defs, which are then erased.
  llvm::LogicalResult Layouts();
  // Which terms are flat records, by value, and their structs
  // (docs/INPROGRESS.md, Flat records, step 1).
  mlir::Type FieldStorage(mlir::Type field);
  void ChooseRecords();
  mlir::LLVM::LLVMStructType RecordStruct(
      llvm::StringRef name, const llvm::StringSet<> &chosen);
  merk::FunctorAttr RecordFunctor(llvm::StringRef name) const;
  void BoxOperands(
      mlir::Operation *, bool atDefinition = false, bool unionsOnly = false);
  void LowerRecordOp(mlir::Operation *, merk::RecordType);
  // Flat unions (docs/INPROGRESS.md, Flat records, flat unions): their
  // structs, boxing and unboxing them, and their operations.
  void UnionStruct(llvm::StringRef name);
  bool IsUnion(mlir::Type type) const {
    auto record{mlir::dyn_cast<merk::RecordType>(type)};
    return record && unions_.contains(record.getName());
  }
  mlir::Value BoxUnion(mlir::Value value, mlir::Location);
  mlir::Value UnboxUnion(mlir::Value term, mlir::Location);
  void LowerUnionOp(mlir::Operation *, merk::RecordType);
  mlir::Value ToFieldStorage(
      mlir::Value value, mlir::Type storage, mlir::Location loc);
  llvm::SmallVector<mlir::Type> RecordsOf(mlir::TypeRange) const;
  void UnboxResults(mlir::Operation *, bool unionsOnly = false);
  // Makes every value of a record's term a merk.record, boxing it into its
  // cell where a word or a cell is wanted, and unboxing it back.
  llvm::LogicalResult MakeRecords();
  mlir::Type RecordOf(mlir::Type type) const {
    auto term{mlir::dyn_cast<merk::TermType>(type)};
    if (!term ||
        !(records_.contains(term.getName()) ||
            unions_.contains(term.getName()))) {
      return type;
    }
    return merk::RecordType::get(type.getContext(), term.getName());
  }
  // A record's fields, by value: a nested record's a merk.record.
  llvm::SmallVector<mlir::Type> RecordFields(llvm::StringRef name) const;
  mlir::Value Box(mlir::Value record, mlir::Location);
  mlir::Value Unbox(mlir::Value term, mlir::Location);
  const TermLayout *LayoutOf(mlir::Type type) const {
    auto term{mlir::dyn_cast<merk::TermType>(type)};
    if (!term) {
      return nullptr;
    }
    auto it{layouts_.find(term.getName())};
    return it == layouts_.end() ? nullptr : &it->second;
  }
  mlir::Type ResolveLayoutType(llvm::StringRef name, llvm::StringSet<> &seen);
  // Lowers the operations on terms to mrt's, while their operands still
  // have merk's types, which give their layouts: switches on terms are
  // recorded with theirs, for Flatten, which makes them mrt's too. A
  // construction of a ground term known at compile time is a static cell.
  llvm::LogicalResult LowerTerms();
  mlir::Value LoweredValue(mlir::Value, mlir::Location);
  mlir::Value WordsEqual(mlir::Value a, mlir::Value b, mlir::Location);
  // The static value that `value` is, if it is one.
  std::optional<StaticValue> StaticOf(mlir::Value value);
  // A static cell of a functor and its fields, one for each cell's contents,
  // whatever their types, since a cell is never updated.
  mlir::LLVM::GlobalOp StaticCell(const TermLayout::Functor &,
      llvm::ArrayRef<StaticValue> fields, mlir::Location);
  // A static value in a global's initializer, at the rewriter's insertion
  // point.
  mlir::Value Materialize(const StaticValue &, mlir::Location);
  // The address that many bytes from `address`.
  mlir::Value OffsetBytes(
      mlir::Value address, std::int64_t bytes, mlir::Location);
  // Lowers mrt's operations to the LLVM dialect's.
  void LowerMrt();
  void LowerAlloc(mrt::AllocOp);
  llvm::LogicalResult LowerFree(merk::FreeOp);
  // A call of merk_device_free with the cell, array or string of `value`,
  // the lowered value of a merk value of the type, unless it is a constant.
  llvm::LogicalResult FreeValue(
      mlir::Value value, mlir::Type type, mlir::Operation *op);
  // The thread's heap pointer and limit (runtime/heap.h).
  // A switch on a word: `to` by their values, or else to `otherwise`.
  void SwitchOn(mlir::Value value,
      llvm::ArrayRef<std::pair<std::int64_t, mlir::Block *>> to,
      mlir::Block *otherwise, mlir::Location);
  // The branches of a switch on a term to the blocks of its functors, in
  // the order of `functors`, or else `otherwise`, at the rewriter's
  // insertion point.
  void Dispatch(mlir::Value term, const TermLayout &,
      llvm::ArrayRef<std::pair<const TermLayout::Functor *, mlir::Block *>>,
      mlir::Block *otherwise, mlir::Block *before, mlir::Location);
  void LowerProc(merk::ProcOp);
  void LowerSucceed(merk::SucceedOp);
  void LowerConstant(merk::ConstantOp);
  void LowerToWord(merk::ToWordOp);
  void LowerFromWord(merk::FromWordOp);
  void LowerTypeInfo(merk::TypeInfoOp);
  // The method tables, as constant arrays of the procedures' addresses.
  void LowerInstances();
  llvm::LogicalResult LowerTypeclassInfo(merk::TypeclassInfoOp);
  // A method's call, through its typeclass_info's table.
  mlir::Value CallMethod(merk::CallMethodOp, bool *tail = nullptr);
  // The word of a typeclass_info's cell.
  void LowerTypeclassInfoWord(merk::TypeclassInfoWordOp);
  // A closure's cell, a captured value from it, and a call through it.
  void LowerClosure(merk::ClosureOp);
  mlir::LLVM::GlobalOp ClosureLayout(mlir::ArrayAttr, mlir::Location);
  llvm::DenseMap<mlir::Attribute, mlir::LLVM::GlobalOp> closureLayouts_;
  llvm::DenseMap<mlir::Attribute, mlir::LLVM::GlobalOp> closureFieldCells_;
  void LowerClosureWord(merk::ClosureWordOp);
  mlir::Value CallClosure(merk::CallClosureOp, bool *tail = nullptr);
  // Outlined nondeterministic code's continuations and their environments
  // (design document, Lowering, "Nondeterministic code").
  mlir::Value CallCont(merk::CallContOp, bool *tail = nullptr);
  void LowerContRef(merk::ContRefOp);
  mlir::LLVM::LLVMStructType EnvType(mlir::ArrayAttr layout);
  void LowerEnvNew(merk::EnvNewOp);
  void LowerEnvGet(merk::EnvGetOp);
  void LowerEnvSet(merk::EnvSetOp);
  void LowerRefStore(merk::RefStoreOp);
  // The merk.live of a safepoint, before it, past what lowering put there.
  merk::LiveOp LiveBefore(mlir::Operation *);
  // Makes it the call's deopt bundle. Null: not a marked safepoint.
  void AttachLive(merk::LiveOp, mlir::LLVM::CallOp);
  llvm::DenseMap<mlir::Type, std::int64_t> liveTypes_;
  // A call of the code at `code`, with `first`, a pointer, and then `rest`.
  mlir::Value CallPointer(mlir::Operation *call, mlir::Value code,
      mlir::Value first, mlir::ValueRange rest, bool canFail, bool *tail);
  // The procedure's succeed that a call ends, if it is a tail call: only
  // conversions between values and words come between them, and each output
  // is the call's result at its place through conversions that give back
  // its bits, as their LLVM types are the same. `between` gets those
  // conversions, which go with the call.
  merk::SucceedOp TailSucceed(mlir::Operation *call,
      llvm::SmallVectorImpl<mlir::Operation *> &between);
  llvm::LogicalResult LowerTypeCtors();
  bool OpenSame(mlir::Type, llvm::StringSet<> &assumed);
  mlir::LLVM::GlobalOp RttiTable(mlir::Type, mlir::Location,
      llvm::function_ref<mlir::Value(mlir::Value)> make);
  mlir::LLVM::GlobalOp I16Table(
      llvm::ArrayRef<std::int64_t> values, mlir::Location);
  mlir::Value FieldTypeValue(mlir::Attribute type,
      llvm::DenseMap<mlir::Attribute, mlir::LLVM::GlobalOp> &cells);
  // The aggregate with the value at the position.
  mlir::Value InsertAt(mlir::Value aggregate,
      llvm::ArrayRef<std::int64_t> position, mlir::Value value, mlir::Location);
  // Sets the next field of an aggregate being built, and moves on `position`.
  void AppendField(mlir::Value &aggregate, std::int64_t &position,
      mlir::Value value, mlir::Location);
  void LowerTypeInfoWord(merk::TypeInfoWordOp);
  // Calls the entry at `offset` in the descriptor of `op`'s type_info, its
  // first operand, on its other two.
  mlir::Value CallDescriptorEntry(mlir::Operation *op, std::int32_t offset,
      mlir::Type result);
  llvm::LogicalResult LowerUnifyWord(merk::UnifyWordOp);
  llvm::LogicalResult LowerCompareWord(merk::CompareWordOp);
  void LowerStringCompare(merk::StringCompareOp);
  void LowerCompareTypeInfo(merk::CompareTypeInfoOp);
  void LowerStringEqual(merk::StringEqualOp);
  void LowerForeignCall(merk::ForeignCallOp);
  // The open terms' runtime calls that have an inline fast path, on the
  // host: false for any other call.
  bool LowerOpenCall(merk::ForeignCallOp);
  void LowerOpenDeref(merk::ForeignCallOp, mlir::Value word);
  void LowerOpenBind(
      merk::ForeignCallOp, mlir::Value variable, mlir::Value value);
  void LowerOpenCell(merk::ForeignCallOp, mlir::Value word);
  void LowerTrailMarks(merk::ForeignCallOp);
  void LowerTrailMark(merk::ForeignCallOp);
  void LowerTrailRelease(merk::ForeignCallOp, mlir::Value mark);
  void LowerEntry(merk::EntryOp);
  void LowerConstructors();
  std::optional<std::string> LowerInitialisers();
  mlir::Value CallRuntime(llvm::StringRef name, mlir::Type result,
      mlir::ValueRange arguments, mlir::Location);
  mlir::Value InitialElement(mlir::Value init, mlir::Location);
  // An optional operand of an operation, by its group, or none.
  template <typename Op>
  static mlir::Value OptionalOperand(Op op, unsigned group) {
    auto operands{op.getODSOperands(group)};
    return operands.empty() ? mlir::Value{} : operands.front();
  }
  void LowerArray(mlir::Operation *);
  // Before the runtime's allocation of a group-private array: tells the
  // runtime that the next array is one (merk_device_group_next), and marks
  // the image as having them (merk_device_group_private).
  void GroupPrivateNext(mlir::IntegerAttr fallback, mlir::Location);
  bool groupPrivate_{false};
  void LowerArrayElementRef(merk::ArrayElementRefOp);
  // Each merk.array_element_ref's element width, found before any type is
  // converted.
  llvm::DenseMap<mlir::Operation *, std::int64_t> elementRefWidths_;
  // The struct of the records an array operation's array holds inline, or
  // null (docs/INPROGRESS.md, Flat records, step 2).
  mlir::LLVM::LLVMStructType ArrayRecord(mlir::Operation *op) const;
  // Record I of an array of records, after its two header words.
  mlir::Value RecordAddress(mlir::Value array, mlir::Value index,
      mlir::LLVM::LLVMStructType record, mlir::Location);
  // A stack slot holding a record, whose padding is 0, for the runtime to
  // copy from; or null for none.
  mlir::Value RecordSlot(mlir::Operation *op, mlir::Value value,
      mlir::LLVM::LLVMStructType record, mlir::Location);
  // A polymorphic merk.array_get's word: a record the array holds inline
  // boxed by the runtime, by the type_info, any other element as
  // merk.array_load reads it.
  mlir::Value PolymorphicElement(mlir::Operation *op, mlir::Value array,
      mlir::Value index, mlir::Value typeInfo, mlir::Location);
  // A polymorphic merk.array_set's store of a word: into a record the array
  // holds inline unboxed by the runtime, which allocates nothing, and into
  // any other element as merk.array_store writes it.
  void PolymorphicStore(mlir::Operation *op, mlir::Value array,
      mlir::Value index, mlir::Value word, mlir::Value typeInfo,
      mlir::Location);
  // The width's code of an array of the element type (runtime/array.h), or
  // none for one whose arrays' headers alone say: a type variable's, and
  // another module's abstract type's, whose layout this module does not see.
  std::optional<std::int64_t> ArrayWidth(mlir::Type element) const;
  // runtime/array.h's kArrayRecords, the code of an array of records inline.
  static constexpr std::int64_t kArrayRecordsCode{4};
  // The width's code an array operation makes its array with, for an
  // element type whose width lowering knows, or a word's for an empty array
  // with no `typeInfo`; the runtime makes one of a type_info's elements.
  mlir::Value MadeArrayWidth(
      mlir::Operation *, mlir::Value typeInfo, mlir::Location);
  // An array's header, and from it its size.
  mlir::Value ArrayHeader(mlir::Value array, mlir::Location);
  mlir::Value ArraySizeOf(mlir::Value array, mlir::Location);
  // Its words, its header's and its elements', as merk.array_words has them.
  mlir::Value ArrayWords(mlir::Value array, mlir::Location);
  // The width of the elements of a merk.array_get's array, by its result,
  // or a merk.array_set's, by its result, the array; their operands may be
  // lowered already.
  std::optional<std::int64_t> ElementWidth(mlir::Operation *op) const {
    mlir::Type result{op->getResult(0).getType()};
    auto array{mlir::dyn_cast<merk::ArrayType>(result)};
    return ArrayWidth(array ? array.getElement() : result);
  }
  // The functions that read and write an element of an array whose width
  // only its header says, as a word, inlined where they are called.
  mlir::LLVM::LLVMFuncOp ArrayElementFunc(bool store);
  // An array element's word, from its value, and its value, from the word.
  mlir::Value ToBits(mlir::Value, mlir::Location);
  mlir::Value ToWord(mlir::Value, mlir::Location);
  mlir::Value FromWord(mlir::Value word, mlir::Type, mlir::Location);
  // The address of an array's element, for the width's code.
  mlir::Value ElementAddress(
      mlir::Value array, mlir::Value index, std::int64_t width, mlir::Location);
  // A function of the runtime library, declared once.
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<bool>> foreignWords_;
  // What a note says a procedure's word argument holds, kept for LowerProc
  // from before MarkSafepoints, which reads the notes and erases them.
  llvm::DenseMap<mlir::Value, mlir::Type> notedArguments_;
  void LowerMathToCalls(bool all);
  // The libm functions LowerMathToCalls calls, which the device link
  // resolves from LLVM libc's libm.
  llvm::StringSet<> libmFunctions_;
  mlir::LLVM::LLVMFuncOp RuntimeFunc(llvm::StringRef name, mlir::Type result,
      llvm::ArrayRef<mlir::Type> arguments, bool noreturn = false);
  // Makes the if-then-elses, switches, negations, tests and calls that can
  // fail of a procedure branches between blocks.
  void Flatten(mlir::LLVM::LLVMFuncOp);
  // Flattens a block, whose goals that fail go to `fail`.
  void Flatten(mlir::Block *, mlir::Block *fail);
  void EndRaise(mlir::Block *current, mlir::Block *next, mlir::Location loc);
  // Whether the runtime can free what each merk.select takes, as it must,
  // since the merk.free pass does not see it; reports where not.
  bool CheckSelects();
  // A merk.select as a loop; the block after it, which takes its word.
  mlir::Block *LowerSelect(merk::SelectOp, mlir::Block *fail);
  merk::ForeignCallOp RuntimeForeignCall(llvm::StringRef callee,
      mlir::TypeRange results, mlir::ValueRange inputs, bool canFail,
      mlir::Location);
  // Flattens the regions of an OpenMP construct, whose goals are det.
  void FlattenRegions(mlir::Operation *);
  // OpenMP's passes after lowering, as Flang runs them: procedures called
  // from a target region become declare target, and a device compile keeps
  // only those and the target regions.
  llvm::LogicalResult FilterProcs();
  bool RejectDeviceMessages();
  llvm::LogicalResult LowerOpenMP();
  // A compile of GPU processes' kernels keeps only what the kernels reach.
  llvm::LogicalResult FilterKernelProcs();
  void MarkKernelFunctions();
  // Reports a call of a function that the device does not have.
  llvm::LogicalResult CheckDeviceCalls();
  mlir::Block *SplitAfter(mlir::Operation *);
  mlir::Block *Inline(mlir::Region &, mlir::Block *before);
  void Exit(mlir::Block *, mlir::Block *after);
  mlir::Block *After(mlir::Operation *);
  mlir::Block *Continue(mlir::Block *after);
  // Lowers a call; for a callee that can fail, returns its success flag.
  // A call in tail position returns, and sets `tail`.
  mlir::Value Call(merk::CallOp, bool *tail = nullptr);
  // A call, of `func` or else the function `pointer` points to, of type
  // `funcType`, with the inputs. The results are as Call's.
  mlir::Value CallCode(mlir::Operation *call, mlir::LLVM::LLVMFuncOp func,
      mlir::Value pointer, mlir::LLVM::LLVMFunctionType funcType,
      llvm::SmallVector<mlir::Value> arguments, bool canFail, bool inMemory,
      bool *tail);
  // A procedure's result: its success flag, if it has one, and outputs.
  mlir::Value Result(mlir::Location, mlir::Type, std::optional<bool> flag,
      mlir::ValueRange outputs);
  mlir::LLVM::GlobalOp StringGlobal(llvm::StringRef, mlir::Location);
  mlir::LLVM::LLVMFuncOp ThrowFunc();
  mlir::LLVM::LLVMFuncOp HeapAddressFunc();
  mlir::LLVM::LLVMFuncOp TrailAddressFunc();
  // A stand-in for the address of a thread-local variable of the runtime,
  // which ExpandHeapAddresses replaces.
  mlir::LLVM::LLVMFuncOp ThreadAddressFunc(llvm::StringRef symbol);
  bool CanFail(llvm::StringRef proc) const { return canFail_.contains(proc); }
  // Whether a procedure's outputs, after its success flag if it can fail,
  // need more registers than the target returns results in, so that it
  // returns them in memory, through a pointer before its inputs.
  bool InMemory(mlir::TypeRange outputs, bool canFail) const;
  bool InMemory(llvm::StringRef proc) const { return inMemory_.contains(proc); }
  // The struct of a procedure's outputs in memory, and the address of one.
  mlir::LLVM::LLVMStructType OutputsType(mlir::TypeRange outputs);
  mlir::Value OutputAddress(mlir::Value outputs, mlir::LLVM::LLVMStructType,
      unsigned i, mlir::Location);
  // An alloca at the start of the function, or of the OpenMP region that
  // holds `op`, which is outlined into a function of its own: each thread
  // needs its own, as Flang and ClangIR place allocas.
  mlir::Value Alloca(mlir::Operation *op, mlir::Type, mlir::Location);

  mlir::ModuleOp module_;
  mlir::IRRewriter rewriter_;
  llvm::StringMap<mlir::LLVM::LLVMFuncOp> funcs_;
  // The global of each string constant's bytes.
  llvm::StringMap<mlir::LLVM::GlobalOp> strings_;
  // The procedures that can fail, and those that return their outputs in
  // memory.
  llvm::StringSet<> canFail_;
  llvm::StringSet<> inMemory_;
  // Where a goal that fails goes, at the operation Flatten is at, and at
  // the top of its procedure: a call is a tail call only where they are
  // the same.
  mlir::Block *fail_{nullptr};
  mlir::Block *topFail_{nullptr};
  mlir::LLVM::LLVMFuncOp throw_;
  mlir::LLVM::LLVMFuncOp arrayLoad_, arrayStore_;
  // Whether this is a device's compile: OpenMP's, or of GPU processes'
  // kernels (kernels_).
  bool device_{false};
  bool kernels_{false};
  const TargetInfo &target_;
  // What compiles a device's foreign code.
  std::string clang_;
  // The procedures' calling convention, the target's (design document,
  // "Calling convention").
  mlir::LLVM::CConv cconv_;
  TargetInfo::ResultRegisters registers_;
  llvm::StringMap<TermLayout> layouts_;
  // The types exported abstractly, which other modules pass as pointers.
  llvm::StringSet<> abstract_;
  // Which terms are flat records (Records.h), read from the merk.type_defs
  // before Layouts erases them.
  std::optional<RecordRule> recordRule_;
  llvm::StringMap<mlir::LLVM::LLVMStructType> records_;
  // A flat union's struct: its constructor's number, then each
  // constructor's fields in turn, from `first[i]` for constructor i.
  struct UnionLayout {
    mlir::LLVM::LLVMStructType type;
    llvm::SmallVector<unsigned> first;
  };
  llvm::StringMap<UnionLayout> unions_;
  // A record's layout as a switch on it sees it, which has one case.
  llvm::StringMap<TermLayout> recordLayouts_;
  llvm::DenseMap<mlir::Operation *, const TermLayout *> termSwitches_;
  // The tag of [|] in the list of each merk.array_from_list, by LowerTerms.
  llvm::DenseMap<mlir::Operation *, unsigned> listTags_;
  // A word that is no secondary tag, which a test of one reads instead of a
  // constant's cell, which it has none.
  mlir::LLVM::GlobalOp noSecondary_;
  // How many merk.rtti tables have been made, which numbers their names.
  unsigned rttiTables_{0};
  // The static values that LowerTerms has made, and the static cells by
  // their keys.
  llvm::DenseMap<mlir::Value, StaticValue> statics_;
  llvm::StringMap<mlir::LLVM::GlobalOp> staticCells_;
  // The type_infos known at compile time, for those made of them.
  struct StaticTypeInfo {
    mlir::LLVM::GlobalOp global;
    std::int64_t tag;
    // In a template, the place of a type variable among a root's type_infos.
    std::int64_t variable{-1};
  };
  // The address of a static type_info, with its tag.
  mlir::Value TypeInfoAddress(const StaticTypeInfo &, mlir::Location);
  // The constant cell of a type_info with arguments, shared by its key.
  mlir::LLVM::GlobalOp StaticTypeInfoCell(mlir::LLVM::GlobalOp descriptor,
      llvm::StringRef key, bool variableArity,
      llvm::ArrayRef<StaticTypeInfo> known, mlir::Location);
  // The static type_info of a monomorphic type's name; none for a type with
  // a type variable, or a higher-order one.
  std::optional<StaticTypeInfo> RootTypeInfo(
      llvm::StringRef, llvm::SmallVectorImpl<std::string> &variables,
      mlir::Location);
  // What the stack maps' type indices mean (docs/INPROGRESS.md, Statepoints
  // and stack maps).
  void EmitRootTable();
  // A type's index, which a layout's fields can add to.
  std::int64_t RootTypeIndex(mlir::Type, llvm::SmallVectorImpl<mlir::Type> &);
  // A monomorphic root type's index, or none.
  std::optional<std::int64_t> MonomorphicRootIndex(mlir::Type);
  // That a field at the offset from a tagged pointer of the type is of the
  // field's type, for the statepoint pass (kFieldTypes).
  void NoteFieldType(mlir::Type term, mlir::Type field, std::int64_t offset);
  // Type index, offset, field's type index, for each field noted.
  llvm::SetVector<std::tuple<std::int64_t, std::int64_t, std::int64_t>>
      fieldTypes_;
  // The root types a bundle or an environment's layout has.
  llvm::DenseSet<mlir::Type> listedTypes_;
  llvm::DenseMap<mlir::Value, StaticTypeInfo> staticTypeInfos_;
  llvm::StringMap<mlir::LLVM::GlobalOp> typeInfoCells_;
};

llvm::LogicalResult Lowerer::Layouts() {
  mlir::MLIRContext *context{module_.getContext()};
  auto word{mlir::IntegerType::get(context, 64)};
  llvm::SmallVector<std::pair<std::string, mlir::Location>> abstract;
  recordRule_.emplace(module_);
  for (auto def : llvm::make_early_inc_range(module_.getOps<merk::TypeDefOp>())) {
    if (def.getAbstract()) {
      abstract.push_back({def.getName().str(), def.getLoc()});
      abstract_.insert(def.getName());
    }
    TermLayout layout;
    unsigned constants{0}, cells{0};
    for (auto constructor :
        def.getConstructors().getAsRange<merk::ConstructorAttr>()) {
      (constructor.getFields().empty() ? constants : cells) += 1;
    }
    layout.constants = constants != 0;
    // An open layout leaves primary tag 7 to variables (runtime/open.h,
    // CellTag with kOpenTags), and shifts an enumeration's constants, as
    // OpenEncodingOf does for the descriptor kinds Enum and Dummy.
    bool open{def.getOpen()};
    unsigned tags{open ? kTags - 1 : kTags};
    if (cells == 0) {
      layout.kind = TermLayout::Kind::Enum;
      layout.type = word;
    } else if (constants == 0 && cells == 1 &&
        def.getConstructors().size() == 1 &&
        mlir::cast<merk::ConstructorAttr>(def.getConstructors()[0])
                .getFields()
                .size() == 1) {
      layout.kind = TermLayout::Kind::NoTag;
    } else {
      layout.type = HeapPointer();
    }
    // Tag 0 is the constants', if there are any; when the constructors
    // with arguments need more tags than are left, the last is shared.
    unsigned first{layout.constants ? 1u : 0u};
    unsigned available{tags - first};
    unsigned constant{0}, cell{0};
    for (auto constructor :
        def.getConstructors().getAsRange<merk::ConstructorAttr>()) {
      TermLayout::Functor functor;
      functor.name = constructor.getName().str();
      functor.fields.assign(
          constructor.getFields().begin(), constructor.getFields().end());
      functor.arity = functor.fields.size();
      functor.hidden = constructor.getHidden();
      functor.hiddenTypeInfos = static_cast<unsigned>(llvm::count_if(
          constructor.getFields().take_front(functor.hidden),
          [](mlir::Type type) { return mlir::isa<merk::TypeInfoType>(type); }));
      if (functor.arity == 0) {
        functor.value = layout.kind == TermLayout::Kind::Enum && !open
            ? constant
            : static_cast<std::int64_t>(constant) << kTagBits;
        ++constant;
      } else if (cells <= available || cell + 1 < available) {
        functor.tag = first + cell++;
      } else {
        functor.tag = tags - 1;
        functor.secondary = cell++ - (available - 1);
        layout.shared = functor.tag;
      }
      layout.functors.push_back(std::move(functor));
    }
    layouts_[def.getName()] = std::move(layout);
    rewriter_.eraseOp(def);
  }
  for (auto &entry : layouts_) {
    llvm::StringSet<> seen;
    ResolveLayoutType(entry.getKey(), seen);
  }
  // Other modules pass the values of a type exported abstractly as pointers,
  // since they cannot see its layout, so it must pass as a pointer does: a
  // notag of a float, which goes in a float register, or of a narrower
  // integer, cannot yet.
  bool passable{true};
  for (auto &[name, loc] : abstract) {
    mlir::Type type{layouts_.find(name)->second.type};
    if (!mlir::isa<mlir::LLVM::LLVMPointerType>(type) && type != word) {
      std::string text;
      llvm::raw_string_ostream os{text};
      type.print(os);
      mlir::emitError(loc,
          "not yet implemented: a type exported abstractly whose values are " +
              text + ", which other modules pass as pointers");
      passable = false;
    }
  }
  return llvm::success(passable);
}

// A type of one constructor of one argument is its argument's type, a chain of
// them the last's, and a cycle of them, which has no values but infinite ones, a
// pointer. `seen` has the types on the chain so far.
mlir::Type Lowerer::ResolveLayoutType(
    llvm::StringRef name, llvm::StringSet<> &seen) {
  TermLayout &layout{layouts_.find(name)->second};
  if (layout.type) {
    return layout.type;
  }
  if (!seen.insert(name).second) {
    return HeapPointer();
  }
  mlir::Type field{layout.functors.front().fields.front()};
  auto term{mlir::dyn_cast<merk::TermType>(field)};
  layout.type = term && layouts_.count(term.getName())
      ? ResolveLayoutType(term.getName(), seen)
      : Convert(field);
  return layout.type;
}

void Lowerer::ChooseRecords() {
  llvm::StringSet<> chosen;
  for (auto &entry : layouts_) {
    if (recordRule_->IsRecord(entry.getKey())) {
      chosen.insert(entry.getKey());
    }
  }
  for (auto &entry : chosen) {
    RecordStruct(entry.getKey(), chosen);
  }
  for (auto &entry : layouts_) {
    if (recordRule_->IsUnion(entry.getKey())) {
      UnionStruct(entry.getKey());
    }
  }
}

// A union's fields are as a record holds them, a record's struct inline;
// no union is a field (Records.h).
void Lowerer::UnionStruct(llvm::StringRef name) {
  UnionLayout &layout{unions_[name]};
  llvm::SmallVector<mlir::Type> slots{rewriter_.getI64Type()};
  for (const TermLayout::Functor &functor :
      layouts_.find(name)->second.functors) {
    layout.first.push_back(slots.size());
    for (mlir::Type field : functor.fields) {
      auto term{mlir::dyn_cast<merk::TermType>(field)};
      auto record{term ? records_.find(term.getName()) : records_.end()};
      slots.push_back(record != records_.end() ? mlir::Type{record->second}
                                               : FieldStorage(field));
    }
  }
  layout.type =
      mlir::LLVM::LLVMStructType::getLiteral(module_.getContext(), slots);
}

// A flat field's type in a record's struct, as C holds it: an enumeration
// in 4 bytes, as an array holds it and as C's enum is, and a notag as its
// argument (docs/INPROGRESS.md, Flat records, step 2).
mlir::Type Lowerer::FieldStorage(mlir::Type field) {
  if (auto term{mlir::dyn_cast<merk::TermType>(field)}) {
    const TermLayout &layout{layouts_.find(term.getName())->second};
    if (layout.kind == TermLayout::Kind::Enum) {
      return rewriter_.getI32Type();
    }
    if (layout.kind == TermLayout::Kind::NoTag) {
      return FieldStorage(layout.functors.front().fields.front());
    }
  }
  return Convert(field);
}

// A record's struct: its fields' LLVM types, a nested record's struct.
mlir::LLVM::LLVMStructType Lowerer::RecordStruct(
    llvm::StringRef name, const llvm::StringSet<> &chosen) {
  if (auto it{records_.find(name)}; it != records_.end()) {
    return it->second;
  }
  llvm::SmallVector<mlir::Type> fields;
  for (mlir::Type field : layouts_.find(name)->second.functors.front().fields) {
    auto term{mlir::dyn_cast<merk::TermType>(field)};
    fields.push_back(term && chosen.contains(term.getName())
            ? mlir::Type{RecordStruct(term.getName(), chosen)}
            : FieldStorage(field));
  }
  auto type{
      mlir::LLVM::LLVMStructType::getLiteral(module_.getContext(), fields)};
  records_[name] = type;
  return type;
}

llvm::SmallVector<mlir::Type> Lowerer::RecordFields(
    llvm::StringRef name) const {
  return llvm::map_to_vector(
      layouts_.find(name)->second.functors.front().fields,
      [this](mlir::Type field) { return RecordOf(field); });
}

merk::FunctorAttr Lowerer::RecordFunctor(llvm::StringRef name) const {
  const TermLayout::Functor &functor{
      layouts_.find(name)->second.functors.front()};
  return merk::FunctorAttr::get(
      mlir::ModuleOp{module_}.getContext(), functor.name, functor.arity);
}

// The record's cell, with its nested records' cells in it, each made by
// merk.construct, so that safepoints see them.
mlir::Value Lowerer::Box(mlir::Value record, mlir::Location loc) {
  if (IsUnion(record.getType())) {
    return BoxUnion(record, loc);
  }
  llvm::StringRef name{
      mlir::cast<merk::RecordType>(record.getType()).getName()};
  merk::FunctorAttr functor{RecordFunctor(name)};
  auto parts{merk::DeconstructOp::create(
      rewriter_, loc, RecordFields(name), record, functor)};
  llvm::SmallVector<mlir::Value> fields;
  for (mlir::Value field : parts.getFields()) {
    fields.push_back(
        mlir::isa<merk::RecordType>(field.getType()) ? Box(field, loc) : field);
  }
  return merk::ConstructOp::create(rewriter_, loc,
      merk::TermType::get(module_.getContext(), name), functor, fields);
}

mlir::Value Lowerer::Unbox(mlir::Value term, mlir::Location loc) {
  llvm::StringRef name{mlir::cast<merk::TermType>(term.getType()).getName()};
  if (unions_.contains(name)) {
    return UnboxUnion(term, loc);
  }
  merk::FunctorAttr functor{RecordFunctor(name)};
  const TermLayout::Functor &layout{
      layouts_.find(name)->second.functors.front()};
  auto parts{merk::DeconstructOp::create(
      rewriter_, loc, mlir::TypeRange{layout.fields}, term, functor)};
  llvm::SmallVector<mlir::Value> fields;
  for (mlir::Value field : parts.getFields()) {
    fields.push_back(RecordOf(field.getType()) != field.getType()
            ? Unbox(field, loc)
            : field);
  }
  return merk::ConstructOp::create(rewriter_, loc,
      merk::RecordType::get(module_.getContext(), name), functor, fields);
}

// A union's cell, by a switch on its value with a case for each
// constructor, each of which constructs the cell, a record field's cell in
// it, so that safepoints see them.
mlir::Value Lowerer::BoxUnion(mlir::Value value, mlir::Location loc) {
  mlir::MLIRContext *context{module_.getContext()};
  llvm::StringRef name{mlir::cast<merk::RecordType>(value.getType()).getName()};
  const TermLayout &layout{layouts_.find(name)->second};
  auto term{merk::TermType::get(context, name)};
  llvm::SmallVector<merk::FunctorAttr> functors;
  llvm::SmallVector<mlir::Attribute> cases;
  for (const TermLayout::Functor &functor : layout.functors) {
    functors.push_back(
        merk::FunctorAttr::get(context, functor.name, functor.arity));
    cases.push_back(rewriter_.getArrayAttr({functors.back()}));
  }
  auto switchOp{merk::SwitchOp::create(rewriter_, loc, mlir::TypeRange{term},
      value, rewriter_.getArrayAttr(cases), /*canFail=*/false)};
  mlir::OpBuilder::InsertionGuard guard{rewriter_};
  for (auto [i, functor] : llvm::enumerate(layout.functors)) {
    rewriter_.createBlock(&switchOp.getCaseRegions()[i]);
    llvm::SmallVector<mlir::Value> fields;
    if (functor.arity != 0) {
      auto parts{merk::DeconstructOp::create(
          rewriter_, loc, RecordsOf(functor.fields), value, functors[i])};
      for (mlir::Value field : parts.getFields()) {
        fields.push_back(mlir::isa<merk::RecordType>(field.getType())
                ? Box(field, loc)
                : field);
      }
    }
    mlir::Value cell{
        merk::ConstructOp::create(rewriter_, loc, term, functors[i], fields)};
    merk::YieldOp::create(rewriter_, loc, mlir::ValueRange{cell});
  }
  return switchOp.getResult(0);
}

// A union's value, by a switch on its cell.
mlir::Value Lowerer::UnboxUnion(mlir::Value term, mlir::Location loc) {
  mlir::MLIRContext *context{module_.getContext()};
  llvm::StringRef name{mlir::cast<merk::TermType>(term.getType()).getName()};
  const TermLayout &layout{layouts_.find(name)->second};
  auto record{merk::RecordType::get(context, name)};
  llvm::SmallVector<merk::FunctorAttr> functors;
  llvm::SmallVector<mlir::Attribute> cases;
  for (const TermLayout::Functor &functor : layout.functors) {
    functors.push_back(
        merk::FunctorAttr::get(context, functor.name, functor.arity));
    cases.push_back(rewriter_.getArrayAttr({functors.back()}));
  }
  auto switchOp{merk::SwitchOp::create(rewriter_, loc, mlir::TypeRange{record},
      term, rewriter_.getArrayAttr(cases), /*canFail=*/false)};
  mlir::OpBuilder::InsertionGuard guard{rewriter_};
  for (auto [i, functor] : llvm::enumerate(layout.functors)) {
    rewriter_.createBlock(&switchOp.getCaseRegions()[i]);
    llvm::SmallVector<mlir::Value> fields;
    if (functor.arity != 0) {
      auto parts{merk::DeconstructOp::create(
          rewriter_, loc, mlir::TypeRange{functor.fields}, term, functors[i])};
      for (mlir::Value field : parts.getFields()) {
        fields.push_back(RecordOf(field.getType()) != field.getType()
                ? Unbox(field, loc)
                : field);
      }
    }
    mlir::Value value{
        merk::ConstructOp::create(rewriter_, loc, record, functors[i], fields)};
    merk::YieldOp::create(rewriter_, loc, mlir::ValueRange{value});
  }
  return switchOp.getResult(0);
}

// The operation's operands that are records, boxed before it, or where
// each is defined: a cast to a pointer for a target region's map takes the
// cell out of what liveness follows, so no allocation may come between it
// and the region, as none does between MLIRGen's casts and the region.
void Lowerer::BoxOperands(
    mlir::Operation *op, bool atDefinition, bool unionsOnly) {
  for (mlir::OpOperand &operand : op->getOpOperands()) {
    if (unionsOnly ? IsUnion(operand.get().getType())
                   : mlir::isa<merk::RecordType>(operand.get().getType())) {
      if (atDefinition) {
        rewriter_.setInsertionPointAfterValue(operand.get());
      } else {
        rewriter_.setInsertionPoint(op);
      }
      operand.set(Box(operand.get(), op->getLoc()));
    }
  }
}

// The operation's results that are records, given as cells and unboxed.
void Lowerer::UnboxResults(mlir::Operation *op, bool unionsOnly) {
  rewriter_.setInsertionPointAfter(op);
  for (mlir::OpResult result : op->getResults()) {
    auto record{mlir::dyn_cast<merk::RecordType>(result.getType())};
    if (!record || (unionsOnly && !IsUnion(record))) {
      continue;
    }
    result.setType(merk::TermType::get(module_.getContext(), record.getName()));
    llvm::SmallVector<mlir::OpOperand *> uses{
        llvm::make_pointer_range(result.getUses())};
    mlir::Value value{Unbox(result, op->getLoc())};
    for (mlir::OpOperand *use : uses) {
      use->set(value);
    }
  }
}

llvm::SmallVector<mlir::Type> Lowerer::RecordsOf(mlir::TypeRange types) const {
  return llvm::map_to_vector(
      types, [this](mlir::Type type) { return RecordOf(type); });
}

llvm::LogicalResult Lowerer::MakeRecords() {
  ChooseRecords();
  if (records_.empty() && unions_.empty()) {
    return llvm::success();
  }
  module_.walk([&](mlir::Operation *op) {
    for (mlir::OpResult result : op->getResults()) {
      result.setType(RecordOf(result.getType()));
    }
    for (mlir::Region &region : op->getRegions()) {
      for (mlir::Block &block : region) {
        for (mlir::BlockArgument argument : block.getArguments()) {
          argument.setType(RecordOf(argument.getType()));
        }
      }
    }
    if (auto proc{mlir::dyn_cast<merk::ProcOp>(op)}) {
      mlir::FunctionType type{proc.getFunctionType()};
      proc->setAttr(proc.getFunctionTypeAttrName(),
          mlir::TypeAttr::get(mlir::FunctionType::get(module_.getContext(),
              RecordsOf(type.getInputs()), RecordsOf(type.getResults()))));
    }
    if (mlir::isa<merk::EnvNewOp, merk::EnvGetOp, merk::EnvSetOp>(op)) {
      auto layout{op->getAttrOfType<mlir::ArrayAttr>("layout")};
      op->setAttr("layout",
          rewriter_.getTypeArrayAttr(RecordsOf(
              llvm::to_vector(layout.getAsValueRange<mlir::TypeAttr>()))));
    }
  });
  // Where a cell or a word is wanted.
  llvm::SmallVector<mlir::Operation *> ops;
  module_.walk([&](mlir::Operation *op) { ops.push_back(op); });
  bool ok{true};
  for (mlir::Operation *op : ops) {
    if (auto construct{mlir::dyn_cast<merk::ConstructOp>(op)}) {
      if (mlir::isa<merk::TermType>(construct.getType())) {
        BoxOperands(op);
      }
    } else if (mlir::isa<merk::DeconstructOp>(op)) {
      if (mlir::isa<merk::TermType>(op->getOperand(0).getType())) {
        UnboxResults(op);
      }
    } else if (auto note{mlir::dyn_cast<merk::RootTypeOp>(op)}) {
      if (mlir::isa<merk::RecordType>(note.getValue().getType())) {
        rewriter_.eraseOp(op);
      }
    } else if (mlir::isa<merk::ToWordOp>(op)) {
      BoxOperands(op);
    } else if (mlir::isa<merk::ArrayNewOp, merk::ArrayGetOp, merk::ArraySetOp,
                   merk::ArrayFillOp, merk::ArrayResizeOp>(op)) {
      // An array holds a union's cells, where a record's are inline.
      BoxOperands(op, /*atDefinition=*/false, /*unionsOnly=*/true);
      UnboxResults(op, /*unionsOnly=*/true);
    } else if (mlir::isa<merk::FromWordOp>(op)) {
      UnboxResults(op);
    } else if (mlir::isa<merk::ForeignCallOp>(op)) {
      BoxOperands(op);
      UnboxResults(op);
    } else if (mlir::isa<mlir::UnrealizedConversionCastOp>(op)) {
      BoxOperands(op, /*atDefinition=*/true);
      UnboxResults(op);
    } else if (!mlir::isa<merk::MerkDialect>(op->getDialect()) &&
        // What a call the device's filter removed gave, which lowering
        // gives the type the value lowers to.
        !mlir::isa<mlir::ub::PoisonOp>(op) &&
        (llvm::any_of(op->getOperandTypes(), llvm::IsaPred<merk::RecordType>) ||
            llvm::any_of(
                op->getResultTypes(), llvm::IsaPred<merk::RecordType>))) {
      op->emitOpError("not yet implemented: a flat record's value here");
      ok = false;
    }
  }
  return llvm::success(ok);
}

std::optional<StaticValue> Lowerer::StaticOf(mlir::Value value) {
  if (auto it{statics_.find(value)}; it != statics_.end()) {
    return it->second;
  }
  auto constant{value.getDefiningOp<merk::ConstantOp>()};
  if (!constant) {
    return std::nullopt;
  }
  StaticValue result;
  result.type = Convert(constant.getType());
  result.value = constant.getValue();
  if (auto integer{mlir::dyn_cast<mlir::IntegerAttr>(result.value)}) {
    result.kind = StaticValue::Kind::Integer;
    result.key = "i" + std::to_string(integer.getType().getIntOrFloatBitWidth()) +
        ":" + std::to_string(integer.getValue().getSExtValue());
  } else if (auto real{mlir::dyn_cast<mlir::FloatAttr>(result.value)}) {
    result.kind = StaticValue::Kind::Float;
    // By its type too, as a float32's bits are a float's too, and a
    // float16's a bfloat16's.
    std::string type;
    llvm::raw_string_ostream{type} << real.getType();
    result.key = type + ":" +
        std::to_string(real.getValue().bitcastToAPInt().getZExtValue());
  } else {
    llvm::StringRef string{mlir::cast<mlir::StringAttr>(result.value).getValue()};
    result.kind = StaticValue::Kind::String;
    result.key = "s" + std::to_string(string.size()) + ":" + string.str();
  }
  return result;
}

mlir::Value Lowerer::Materialize(const StaticValue &value, mlir::Location loc) {
  auto ptr{mlir::LLVM::LLVMPointerType::get(module_.getContext())};
  switch (value.kind) {
  case StaticValue::Kind::Integer:
  case StaticValue::Kind::Float:
    return mlir::LLVM::ConstantOp::create(rewriter_, loc, value.type,
        mlir::cast<mlir::TypedAttr>(value.value));
  case StaticValue::Kind::String:
    return mlir::LLVM::AddressOfOp::create(rewriter_, loc,
        StringGlobal(mlir::cast<mlir::StringAttr>(value.value).getValue(), loc));
  case StaticValue::Kind::Word: {
    std::int64_t word{mlir::cast<mlir::IntegerAttr>(value.value).getInt()};
    if (word == 0) {
      return mlir::LLVM::ZeroOp::create(rewriter_, loc, ptr);
    }
    mlir::Value integer{mlir::LLVM::ConstantOp::create(
        rewriter_, loc, rewriter_.getI64Type(), word)};
    return mlir::LLVM::IntToPtrOp::create(rewriter_, loc, ptr, integer);
  }
  case StaticValue::Kind::Cell: {
    mlir::Value address{
        mlir::LLVM::AddressOfOp::create(rewriter_, loc, value.cell)};
    if (value.tag == 0) {
      return address;
    }
    return mlir::LLVM::GEPOp::create(rewriter_, loc, ptr, rewriter_.getI8Type(),
        address,
        llvm::ArrayRef<mlir::LLVM::GEPArg>{static_cast<std::int32_t>(value.tag)});
  }
  }
  llvm_unreachable("a static value of no kind");
}

mlir::LLVM::GlobalOp Lowerer::StaticCell(const TermLayout::Functor &functor,
    llvm::ArrayRef<StaticValue> fields, mlir::Location loc) {
  std::string key{functor.secondary
          ? "(" + std::to_string(*functor.secondary) + ";"
          : std::string{"("}};
  for (const StaticValue &field : fields) {
    key += field.key + ",";
  }
  key += ")";
  mlir::LLVM::GlobalOp &cell{staticCells_[key]};
  if (cell) {
    return cell;
  }
  // A struct of the cell's words: a field narrower than a word is its
  // whole word, zero-extended, as a store of it writes it.
  mlir::MLIRContext *context{module_.getContext()};
  auto i64{rewriter_.getI64Type()};
  llvm::SmallVector<mlir::Type> words;
  llvm::SmallVector<StaticValue> values;
  if (functor.secondary) {
    StaticValue secondary;
    secondary.kind = StaticValue::Kind::Integer;
    secondary.type = i64;
    secondary.value = rewriter_.getI64IntegerAttr(*functor.secondary);
    values.push_back(secondary);
  }
  values.append(fields.begin(), fields.end());
  for (StaticValue &value : values) {
    auto integer{mlir::dyn_cast<mlir::IntegerType>(value.type)};
    if (integer && integer.getWidth() < 64) {
      value.value = rewriter_.getIntegerAttr(i64,
          mlir::cast<mlir::IntegerAttr>(value.value).getValue().zext(64));
      value.type = i64;
    }
    // A narrow float's bits, zero-extended, so that two of them are two
    // words and not one.
    auto real{mlir::dyn_cast<mlir::FloatType>(value.type)};
    if (real && real.getWidth() < 64) {
      value.kind = StaticValue::Kind::Integer;
      value.value = rewriter_.getIntegerAttr(i64,
          mlir::cast<mlir::FloatAttr>(value.value)
              .getValue()
              .bitcastToAPInt()
              .zext(64));
      value.type = i64;
    }
    // A pointer in static data is its address.
    if (mlir::isa<mlir::LLVM::LLVMPointerType>(value.type)) {
      value.type = mlir::LLVM::LLVMPointerType::get(context);
    }
    words.push_back(value.type);
  }
  auto cellType{mlir::LLVM::LLVMStructType::getLiteral(context, words)};
  mlir::OpBuilder::InsertionGuard guard{rewriter_};
  rewriter_.setInsertionPointToStart(module_.getBody());
  cell = mlir::LLVM::GlobalOp::create(rewriter_, loc, cellType,
      /*isConstant=*/true, mlir::LLVM::Linkage::Private,
      "merk.term." + std::to_string(staticCells_.size() - 1), mlir::Attribute{},
      /*alignment=*/8);
  cell.setUnnamedAddr(mlir::LLVM::UnnamedAddr::Global);
  if (kernels_) {
    cell.setSection(kStaticSection);
  }
  rewriter_.createBlock(&cell.getInitializerRegion());
  mlir::Value init{mlir::LLVM::ZeroOp::create(rewriter_, loc, cellType)};
  for (auto [i, value] : llvm::enumerate(values)) {
    init = mlir::LLVM::InsertValueOp::create(rewriter_, loc, init,
        Materialize(value, loc),
        llvm::SmallVector<std::int64_t>{static_cast<std::int64_t>(i)});
  }
  mlir::LLVM::ReturnOp::create(rewriter_, loc, init);
  return cell;
}

// A value as its LLVM type, through a cast while it is still merk's, which goes
// once it is lowered.
mlir::Value Lowerer::LoweredValue(mlir::Value value, mlir::Location loc) {
  mlir::Type type{Convert(value.getType())};
  if (type == value.getType()) {
    return value;
  }
  return mlir::UnrealizedConversionCastOp::create(rewriter_, loc, type, value)
      .getResult(0);
}

mlir::Value Lowerer::WordsEqual(
    mlir::Value a, mlir::Value b, mlir::Location loc) {
  return mlir::LLVM::ICmpOp::create(
      rewriter_, loc, mlir::LLVM::ICmpPredicate::eq, a, b);
}

// An operation on a record by value: a construction builds its struct, a
// deconstruction reads its fields, a test of its one functor is true, and a
// switch on it, which has one case, goes to that case.
// A field's value as its struct holds it: an enumeration's word truncated.
mlir::Value Lowerer::ToFieldStorage(
    mlir::Value value, mlir::Type storage, mlir::Location loc) {
  if (value.getType() == storage) {
    return value;
  }
  return mlir::LLVM::TruncOp::create(rewriter_, loc, storage, value);
}

void Lowerer::LowerRecordOp(mlir::Operation *op, merk::RecordType record) {
  mlir::Location loc{op->getLoc()};
  auto type{records_.find(record.getName())->second};
  if (auto construct{mlir::dyn_cast<merk::ConstructOp>(op)}) {
    mlir::Value value{mlir::LLVM::UndefOp::create(rewriter_, loc, type)};
    for (auto [i, argument] : llvm::enumerate(construct.getArguments())) {
      value = mlir::LLVM::InsertValueOp::create(rewriter_, loc, value,
          ToFieldStorage(LoweredValue(argument, loc), type.getBody()[i], loc),
          llvm::ArrayRef<std::int64_t>{static_cast<std::int64_t>(i)});
    }
    rewriter_.replaceOp(op, value);
    return;
  }
  if (auto switchOp{mlir::dyn_cast<merk::SwitchOp>(op)}) {
    auto it{recordLayouts_.find(record.getName())};
    if (it == recordLayouts_.end()) {
      TermLayout layout{layouts_.find(record.getName())->second};
      layout.kind = TermLayout::Kind::NoTag;
      layout.type = type;
      it = recordLayouts_.insert({record.getName(), std::move(layout)}).first;
    }
    termSwitches_[op] = &it->second;
    return;
  }
  if (mlir::isa<merk::HasFunctorOp>(op)) {
    rewriter_.replaceOp(op,
        mlir::LLVM::ConstantOp::create(rewriter_, loc, rewriter_.getI1Type(), 1)
            .getResult());
    return;
  }
  auto deconstruct{mlir::cast<merk::DeconstructOp>(op)};
  mlir::Value value{LoweredValue(deconstruct.getTerm(), loc)};
  llvm::SmallVector<mlir::Value> fields;
  for (std::int64_t i{0}; i < static_cast<std::int64_t>(type.getBody().size());
      ++i) {
    mlir::Value field{mlir::LLVM::ExtractValueOp::create(
        rewriter_, loc, value, llvm::ArrayRef<std::int64_t>{i})};
    mlir::Type wanted{Convert(deconstruct->getResult(i).getType())};
    if (field.getType() != wanted) {
      // An enumeration's 4 bytes, zero-extended into its word.
      field = mlir::LLVM::ZExtOp::create(rewriter_, loc, wanted, field);
    }
    fields.push_back(field);
  }
  rewriter_.replaceOp(op, fields);
}

// A constructor's number in its type's order, a union's tag.
static std::int64_t ConstructorNumber(
    const TermLayout &layout, merk::FunctorAttr functor) {
  return layout.Find(functor) - layout.functors.data();
}

// An operation on a union by value: a construction inserts its
// constructor's number and fields into a zero struct, a deconstruction
// extracts its constructor's slots, a test of a functor compares the
// number, and a switch becomes a switch on the number.
void Lowerer::LowerUnionOp(mlir::Operation *op, merk::RecordType record) {
  mlir::Location loc{op->getLoc()};
  const UnionLayout &layout{unions_.find(record.getName())->second};
  const TermLayout &term{layouts_.find(record.getName())->second};
  auto i64{rewriter_.getI64Type()};
  if (auto switchOp{mlir::dyn_cast<merk::SwitchOp>(op)}) {
    mlir::Value tag{mlir::LLVM::ExtractValueOp::create(rewriter_, loc,
        LoweredValue(switchOp.getValue(), loc),
        llvm::ArrayRef<std::int64_t>{0})};
    llvm::SmallVector<mlir::Attribute> cases;
    for (mlir::Attribute c : switchOp.getCases()) {
      llvm::SmallVector<mlir::Attribute> numbers;
      for (mlir::Attribute functor : mlir::cast<mlir::ArrayAttr>(c)) {
        numbers.push_back(rewriter_.getI64IntegerAttr(
            ConstructorNumber(term, mlir::cast<merk::FunctorAttr>(functor))));
      }
      cases.push_back(rewriter_.getArrayAttr(numbers));
    }
    switchOp.getValueMutable().assign(tag);
    switchOp.setCasesAttr(rewriter_.getArrayAttr(cases));
    return;
  }
  if (auto test{mlir::dyn_cast<merk::HasFunctorOp>(op)}) {
    mlir::Value tag{mlir::LLVM::ExtractValueOp::create(rewriter_, loc,
        LoweredValue(test.getTerm(), loc), llvm::ArrayRef<std::int64_t>{0})};
    mlir::Value wanted{mlir::LLVM::ConstantOp::create(
        rewriter_, loc, i64, ConstructorNumber(term, test.getFunctor()))};
    rewriter_.replaceOp(op, WordsEqual(tag, wanted, loc));
    return;
  }
  if (auto construct{mlir::dyn_cast<merk::ConstructOp>(op)}) {
    std::int64_t n{ConstructorNumber(term, construct.getFunctor())};
    mlir::Value value{mlir::LLVM::ZeroOp::create(rewriter_, loc, layout.type)};
    value = mlir::LLVM::InsertValueOp::create(rewriter_, loc, value,
        mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, n),
        llvm::ArrayRef<std::int64_t>{0});
    for (auto [i, argument] : llvm::enumerate(construct.getArguments())) {
      std::int64_t slot{layout.first[n] + static_cast<std::int64_t>(i)};
      value = mlir::LLVM::InsertValueOp::create(rewriter_, loc, value,
          ToFieldStorage(
              LoweredValue(argument, loc), layout.type.getBody()[slot], loc),
          llvm::ArrayRef<std::int64_t>{slot});
    }
    rewriter_.replaceOp(op, value);
    return;
  }
  auto deconstruct{mlir::cast<merk::DeconstructOp>(op)};
  std::int64_t n{ConstructorNumber(term, deconstruct.getFunctor())};
  mlir::Value value{LoweredValue(deconstruct.getTerm(), loc)};
  llvm::SmallVector<mlir::Value> fields;
  for (auto [i, result] : llvm::enumerate(deconstruct.getFields())) {
    std::int64_t slot{layout.first[n] + static_cast<std::int64_t>(i)};
    mlir::Value field{mlir::LLVM::ExtractValueOp::create(
        rewriter_, loc, value, llvm::ArrayRef<std::int64_t>{slot})};
    mlir::Type wanted{Convert(result.getType())};
    if (field.getType() != wanted) {
      // An enumeration's 4 bytes, zero-extended into its word.
      field = mlir::LLVM::ZExtOp::create(rewriter_, loc, wanted, field);
    }
    fields.push_back(field);
  }
  rewriter_.replaceOp(op, fields);
}

llvm::LogicalResult Lowerer::LowerTerms() {
  auto ptr{HeapPointer()};
  auto i64{rewriter_.getI64Type()};
  // Each with its term's type, which lowering the operation that makes the
  // term changes.
  llvm::SmallVector<std::pair<mlir::Operation *, mlir::Type>> ops;
  module_.walk([&](mlir::Operation *op) {
    if (mlir::isa<merk::ConstructOp, merk::DeconstructOp, merk::HasFunctorOp,
            merk::SwitchOp, merk::FieldRefOp, merk::ArrayFromListOp>(op)) {
      mlir::Type type{mlir::isa<merk::ConstructOp>(op)
              ? op->getResult(0).getType()
              : op->getOperand(0).getType()};
      // Not a switch on an integer.
      if (mlir::isa<merk::TermType, merk::RecordType>(type)) {
        ops.push_back({op, type});
      }
    }
  });
  for (auto [op, type] : ops) {
    mlir::Location loc{op->getLoc()};
    rewriter_.setInsertionPoint(op);
    if (auto record{mlir::dyn_cast<merk::RecordType>(type)}) {
      if (unions_.contains(record.getName())) {
        LowerUnionOp(op, record);
      } else {
        LowerRecordOp(op, record);
      }
      continue;
    }
    const TermLayout *layout{LayoutOf(type)};
    if (!layout) {
      return op->emitOpError("is on a type with no merk.type_def");
    }
    if (auto switchOp{mlir::dyn_cast<merk::SwitchOp>(op)}) {
      for (mlir::Attribute c : switchOp.getCases()) {
        for (mlir::Attribute functor : mlir::cast<mlir::ArrayAttr>(c)) {
          if (!layout->Find(mlir::cast<merk::FunctorAttr>(functor))) {
            return op->emitOpError("has a functor its type does not have");
          }
        }
      }
      termSwitches_[op] = layout;
      continue;
    }
    if (mlir::isa<merk::ArrayFromListOp>(op)) {
      // The runtime follows the list's cells by the tag of [|], each its
      // head and its tail.
      const TermLayout::Functor *cons{nullptr};
      for (const TermLayout::Functor &f : layout->functors) {
        if (f.name == "[|]" && f.arity == 2) {
          cons = &f;
        }
      }
      if (layout->kind != TermLayout::Kind::Cells || !cons || cons->secondary) {
        return op->emitOpError("is on a type that is not a list");
      }
      listTags_[op] = cons->tag;
      continue;
    }
    const TermLayout::Functor *functor{
        layout->Find(mlir::cast<merk::FunctorAttr>(op->getAttr("functor")))};
    if (!functor) {
      return op->emitOpError("has a functor its type does not have");
    }
    unsigned skip{functor->secondary ? 1u : 0u};
    if (auto ref{mlir::dyn_cast<merk::FieldRefOp>(op)}) {
      // The term's pointer and the hole's offset from it, past the tag
      // (design document, Lowering, "GC metadata and safepoints"): a variant
      // that was given a pointer into a cell could not have it relocated.
      mlir::Value offset{mlir::LLVM::ConstantOp::create(rewriter_, loc, i64,
          8 * static_cast<std::int64_t>(ref.getIndex() + skip) -
              static_cast<std::int64_t>(functor->tag))};
      rewriter_.replaceOp(
          op, mlir::ValueRange{LoweredValue(op->getOperand(0), loc), offset});
      continue;
    }
    if (auto construct{mlir::dyn_cast<merk::ConstructOp>(op)}) {
      mlir::Value result;
      std::optional<StaticValue> known;
      if (layout->kind == TermLayout::Kind::Enum) {
        result =
            mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, functor->value);
        known = StaticValue{StaticValue::Kind::Integer, i64,
            rewriter_.getI64IntegerAttr(functor->value), {}, 0,
            "i64:" + std::to_string(functor->value)};
      } else if (layout->kind == TermLayout::Kind::NoTag) {
        mlir::Value argument{construct.getArguments().front()};
        result = LoweredValue(argument, loc);
        known = StaticOf(argument);
      } else if (functor->arity == 0) {
        mlir::Value word{
            mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, functor->value)};
        result = mlir::LLVM::IntToPtrOp::create(rewriter_, loc, ptr, word);
        known = StaticValue{StaticValue::Kind::Word, ptr,
            rewriter_.getI64IntegerAttr(functor->value), {}, 0,
            "w:" + std::to_string(functor->value)};
      } else {
        // A ground term known at compile time is a static cell, which is
        // never allocated (decision D6).
        llvm::SmallVector<StaticValue> fields;
        for (auto [argument, field] :
            llvm::zip(construct.getArguments(), functor->fields)) {
          std::optional<StaticValue> value{StaticOf(argument)};
          if (!value || value->type != Convert(field)) {
            break;
          }
          fields.push_back(*value);
        }
        if (fields.size() == functor->arity) {
          mlir::LLVM::GlobalOp cell{StaticCell(*functor, fields, loc)};
          result = ToHeap(
              mlir::LLVM::AddressOfOp::create(rewriter_, loc, cell), loc);
          known = StaticValue{StaticValue::Kind::Cell, ptr, {}, cell,
              functor->tag,
              "@" + cell.getSymName().str() + "+" +
                  std::to_string(functor->tag)};
        } else {
          result = mrt::AllocOp::create(
              rewriter_, loc, ptr, functor->arity + skip);
          if (functor->secondary) {
            mrt::FieldStoreOp::create(rewriter_, loc,
                mlir::LLVM::ConstantOp::create(
                    rewriter_, loc, i64, *functor->secondary),
                result, 0);
          }
          for (auto [i, argument] : llvm::enumerate(construct.getArguments())) {
            mrt::FieldStoreOp::create(
                rewriter_, loc, LoweredValue(argument, loc), result, i + skip);
          }
        }
        if (functor->tag != 0) {
          result = mrt::TagOp::create(rewriter_, loc, result, functor->tag);
        }
      }
      if (known) {
        statics_[result] = *known;
      }
      rewriter_.replaceOp(op, result);
      continue;
    }
    mlir::Value term{LoweredValue(op->getOperand(0), loc)};
    if (auto deconstruct{mlir::dyn_cast<merk::DeconstructOp>(op)}) {
      llvm::SmallVector<mlir::Value> fields;
      if (layout->kind == TermLayout::Kind::NoTag) {
        fields.push_back(term);
      } else {
        mlir::Value cell{term};
        if (functor->tag != 0) {
          cell = mrt::UntagOp::create(rewriter_, loc, term, functor->tag);
        }
        for (auto [i, field] : llvm::enumerate(functor->fields)) {
          fields.push_back(mrt::FieldLoadOp::create(
              rewriter_, loc, Convert(field), cell, i + skip));
          NoteFieldType(type, field,
              8 * static_cast<std::int64_t>(i + skip) -
                  static_cast<std::int64_t>(functor->tag));
        }
      }
      rewriter_.replaceOp(op, fields);
      continue;
    }
    mlir::Value has;
    if (layout->kind == TermLayout::Kind::Enum) {
      has = WordsEqual(term,
          mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, functor->value),
          loc);
    } else if (layout->kind == TermLayout::Kind::NoTag) {
      has = mlir::LLVM::ConstantOp::create(
          rewriter_, loc, rewriter_.getI1Type(), 1);
    } else if (functor->arity == 0) {
      has = WordsEqual(
          mlir::LLVM::PtrToIntOp::create(rewriter_, loc, i64, term),
          mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, functor->value),
          loc);
    } else {
      has = WordsEqual(mrt::PrimaryTagOp::create(rewriter_, loc, term),
          mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, functor->tag),
          loc);
      if (functor->secondary) {
        // A constant has no cell to read a secondary tag from: the test
        // reads a word that is none instead.
        if (!noSecondary_) {
          mlir::OpBuilder::InsertionGuard guard{rewriter_};
          rewriter_.setInsertionPointToStart(module_.getBody());
          noSecondary_ = mlir::LLVM::GlobalOp::create(rewriter_, loc, i64,
              /*isConstant=*/true, mlir::LLVM::Linkage::Internal,
              "merk_no_secondary_tag", rewriter_.getI64IntegerAttr(-1));
        }
        mlir::Value address{mlir::LLVM::SelectOp::create(rewriter_, loc, has,
            mrt::UntagOp::create(rewriter_, loc, term, functor->tag),
            ToHeap(mlir::LLVM::AddressOfOp::create(rewriter_, loc, noSecondary_),
                loc))};
        mlir::Value secondary{
            mrt::FieldLoadOp::create(rewriter_, loc, i64, address, 0)};
        has = mlir::LLVM::AndOp::create(rewriter_, loc, has,
            WordsEqual(secondary,
                mlir::LLVM::ConstantOp::create(
                    rewriter_, loc, i64, *functor->secondary),
                loc));
      }
    }
    rewriter_.replaceOp(op, has);
  }
  // The values are the operations', which lowering goes on to replace.
  statics_.clear();
  return llvm::success();
}

void Lowerer::SwitchOn(mlir::Value value,
    llvm::ArrayRef<std::pair<std::int64_t, mlir::Block *>> to,
    mlir::Block *otherwise, mlir::Location loc) {
  llvm::SmallVector<llvm::APInt> values;
  llvm::SmallVector<mlir::Block *> destinations;
  for (auto [v, block] : to) {
    values.push_back(llvm::APInt{64, static_cast<std::uint64_t>(v)});
    destinations.push_back(block);
  }
  llvm::SmallVector<mlir::ValueRange> operands(values.size());
  mlir::LLVM::SwitchOp::create(rewriter_, loc, value, otherwise,
      mlir::ValueRange{}, values, destinations, operands);
}

void Lowerer::Dispatch(mlir::Value term, const TermLayout &layout,
    llvm::ArrayRef<std::pair<const TermLayout::Functor *, mlir::Block *>> cases,
    mlir::Block *otherwise, mlir::Block *before, mlir::Location loc) {
  auto i64{rewriter_.getI64Type()};
  if (term.getType() != layout.type) {
    term = mlir::UnrealizedConversionCastOp::create(
        rewriter_, loc, layout.type, term)
               .getResult(0);
  }
  if (layout.kind == TermLayout::Kind::NoTag) {
    mlir::LLVM::BrOp::create(
        rewriter_, loc, cases.empty() ? otherwise : cases.front().second);
    return;
  }
  llvm::SmallVector<std::pair<std::int64_t, mlir::Block *>> constants,
      secondaries, primaries;
  for (auto [functor, block] : cases) {
    if (functor->arity == 0) {
      constants.push_back({functor->value, block});
    } else if (functor->secondary) {
      secondaries.push_back({*functor->secondary, block});
    } else {
      primaries.push_back({functor->tag, block});
    }
  }
  if (layout.kind == TermLayout::Kind::Enum) {
    SwitchOn(term, constants, otherwise, loc);
    return;
  }
  mlir::Block *here{rewriter_.getInsertionBlock()};
  mlir::Block::iterator point{rewriter_.getInsertionPoint()};
  mlir::Value tag{mrt::PrimaryTagOp::create(rewriter_, loc, term)};
  mlir::Value word{mlir::LLVM::PtrToIntOp::create(rewriter_, loc, i64, term)};
  point = rewriter_.getInsertionPoint();
  // The constants by their words, and the constructors that share a tag
  // by their secondary tags.
  unsigned typeConstants{static_cast<unsigned>(llvm::count_if(
      layout.functors, [](const auto &f) { return f.arity == 0; }))};
  if (typeConstants == 1 && !constants.empty()) {
    // Tag 0 is the type's only constant.
    primaries.push_back({0, constants.front().second});
  } else if (!constants.empty()) {
    mlir::Block *block{rewriter_.createBlock(before)};
    SwitchOn(word, constants, otherwise, loc);
    primaries.push_back({0, block});
  }
  if (!secondaries.empty()) {
    mlir::Block *block{rewriter_.createBlock(before)};
    mlir::Value secondary{mrt::FieldLoadOp::create(rewriter_, loc, i64,
        mrt::UntagOp::create(rewriter_, loc, term, *layout.shared), 0)};
    SwitchOn(secondary, secondaries, otherwise, loc);
    primaries.push_back({*layout.shared, block});
  }
  rewriter_.setInsertionPoint(here, point);
  SwitchOn(tag, primaries, otherwise, loc);
}

// The bytes an environment's field of the LLVM type takes, and its
// alignment, as the data layout lays out the environment's struct: a
// record's struct, its fields' (docs/INPROGRESS.md, Flat records).
static std::pair<std::int64_t, std::int64_t> SizeAndAlignment(mlir::Type type) {
  if (auto record{mlir::dyn_cast<mlir::LLVM::LLVMStructType>(type)}) {
    std::int64_t size{0}, align{1};
    for (mlir::Type field : record.getBody()) {
      auto [fieldSize, fieldAlign]{SizeAndAlignment(field)};
      size = llvm::alignTo(size, fieldAlign) + fieldSize;
      align = std::max(align, fieldAlign);
    }
    return {llvm::alignTo(size, align), align};
  }
  if (auto integer{mlir::dyn_cast<mlir::IntegerType>(type)}) {
    std::int64_t size{static_cast<std::int64_t>(
        llvm::PowerOf2Ceil((integer.getWidth() + 7) / 8))};
    return {size, size};
  }
  if (auto real{mlir::dyn_cast<mlir::FloatType>(type)}) {
    return {real.getWidth() / 8, real.getWidth() / 8};
  }
  return {8, 8};
}

// The registers a value takes: a record's, its fields', each a register,
// as the backends return a struct's fields.
static void CountRegisters(
    mlir::Type type, bool shared, unsigned &integers, unsigned &floats) {
  if (auto record{mlir::dyn_cast<mlir::LLVM::LLVMStructType>(type)}) {
    for (mlir::Type field : record.getBody()) {
      CountRegisters(field, shared, integers, floats);
    }
  } else if (mlir::isa<mlir::FloatType>(type) && !shared) {
    ++floats;
  } else {
    ++integers;
  }
}

bool Lowerer::InMemory(mlir::TypeRange outputs, bool canFail) const {
  unsigned integers{canFail}, floats{0};
  for (mlir::Type type : Convert(outputs)) {
    CountRegisters(type, registers_.shared, integers, floats);
  }
  return integers > registers_.integers || floats > registers_.floats;
}

mlir::LLVM::LLVMStructType Lowerer::OutputsType(mlir::TypeRange outputs) {
  return mlir::LLVM::LLVMStructType::getLiteral(
      module_.getContext(), Convert(outputs));
}

mlir::Value Lowerer::OutputAddress(mlir::Value outputs,
    mlir::LLVM::LLVMStructType type, unsigned i, mlir::Location loc) {
  return mlir::LLVM::GEPOp::create(rewriter_, loc,
      mlir::LLVM::LLVMPointerType::get(module_.getContext()), type, outputs,
      llvm::ArrayRef<mlir::LLVM::GEPArg>{0, static_cast<int32_t>(i)});
}

mlir::Value Lowerer::Alloca(
    mlir::Operation *op, mlir::Type type, mlir::Location loc) {
  mlir::OpBuilder::InsertionGuard guard{rewriter_};
  mlir::Block *allocas{
      &op->getParentOfType<mlir::LLVM::LLVMFuncOp>().getBody().front()};
  if (auto region{op->getParentOfType<mlir::omp::OutlineableOpenMPOpInterface>()}) {
    allocas = region.getAllocaBlock();
  }
  rewriter_.setInsertionPointToStart(allocas);
  mlir::Value one{mlir::LLVM::ConstantOp::create(
      rewriter_, loc, rewriter_.getI64Type(), rewriter_.getI64IntegerAttr(1))};
  // On a GPU the stack is an address space of its own, as in Slot.
  unsigned addressSpace{target_.allocaAddressSpace()};
  auto pointer{mlir::LLVM::LLVMPointerType::get(module_.getContext())};
  mlir::Value slot{mlir::LLVM::AllocaOp::create(rewriter_, loc,
      mlir::LLVM::LLVMPointerType::get(module_.getContext(), addressSpace),
      type, one)};
  if (addressSpace != 0) {
    slot = mlir::LLVM::AddrSpaceCastOp::create(rewriter_, loc, pointer, slot);
  }
  return slot;
}

void Lowerer::LowerProc(merk::ProcOp proc) {
  mlir::MLIRContext *context{proc.getContext()};
  mlir::FunctionType type{proc.getFunctionType()};
  bool canFail{codegen::CanFail(proc.getDeterminism())};
  if (canFail) {
    canFail_.insert(proc.getSymName());
  }
  bool inMemory{InMemory(type.getResults(), canFail)};
  llvm::SmallVector<mlir::Type> inputs{Convert(type.getInputs())};
  auto pointer{mlir::LLVM::LLVMPointerType::get(context)};
  if (inMemory) {
    inMemory_.insert(proc.getSymName());
    inputs.insert(inputs.begin(), pointer);
  }
  auto funcType{mlir::LLVM::LLVMFunctionType::get(
      inMemory ? ResultType(context, {}, canFail)
               : ResultType(context, type.getResults(), canFail),
      inputs)};
  // A procedure defined here and not exported is local to the module; one
  // declared is defined in another.
  mlir::LLVM::Linkage linkage{!proc.isExternal() && proc.isPrivate()
          ? mlir::LLVM::Linkage::Internal
          : mlir::LLVM::Linkage::External};
  rewriter_.setInsertionPoint(proc);
  auto func{mlir::LLVM::LLVMFuncOp::create(rewriter_, proc.getLoc(),
      proc.getSymName(), funcType, linkage, /*dsoLocal=*/false,
      cconv_)};
  // What omp-mark-declare-target found, for the passes after lowering.
  // What reached a copy of the library's procedure, for LowerOpenMP's errors.
  for (llvm::StringRef name : {kReachedFromAttrName, kReachedAtAttrName}) {
    if (mlir::Attribute reached{proc->getDiscardableAttr(name)}) {
      func->setDiscardableAttr(name, reached);
    }
  }
  if (mlir::Attribute declare{proc->getDiscardableAttr("omp.declare_target")}) {
    func->setDiscardableAttr("omp.declare_target", declare);
  }
  // A predicate's or function's inline or no_inline pragma.
  if (proc->hasAttr(kInlineAttrName)) {
    func.setAlwaysInline(true);
  } else if (proc->hasAttr(kNoInlineAttrName)) {
    func.setNoInline(true);
  }
  // The procedure that starts a module's GPU processes, which the device's
  // runtime calls from C++ (device.cpp).
  if (proc->hasAttr(kProcessRootAttrName)) {
    func.setCConv(mlir::LLVM::CConv::C);
  }
  // Each argument's type, for a root the optimizer keeps live across a
  // safepoint where liveness found it dead, as a load of a field sunk past
  // a call: a phi of an argument and a value of no bundle's (Statepoints).
  // Translation keeps no attribute of ours on an argument, so they go as
  // the function's, "argument:index ...", which TranslateToLLVMIR makes the
  // arguments' before the optimizer can remove any.
  {
    std::string types;
    for (auto [i, declared] : llvm::enumerate(type.getInputs())) {
      mlir::Type input{declared};
      // A word the procedure makes a value of one type, as a unify or
      // compare entry does, is of that type; else one that a note says
      // holds a value of a type, as a word passed on does (NoteWordType).
      if (mlir::isa<merk::WordType>(input) && !proc.isExternal()) {
        mlir::Value argument{proc.getBody().front().getArgument(i)};
        for (mlir::Operation *user : argument.getUsers()) {
          if (mlir::isa<merk::FromWordOp>(user)) {
            input = user->getResult(0).getType();
            break;
          }
        }
        if (mlir::isa<merk::WordType>(input)) {
          if (mlir::Type noted{notedArguments_.lookup(argument)}) {
            input = noted;
          }
        }
      }
      if (std::optional<std::int64_t> index{MonomorphicRootIndex(input)}) {
        types += (types.empty() ? "" : " ") +
            std::to_string(i + (inMemory ? 1 : 0)) + ":" +
            std::to_string(*index);
      }
    }
    if (!types.empty()) {
      func->setAttr("passthrough",
          rewriter_.getArrayAttr({rewriter_.getArrayAttr(
              {rewriter_.getStringAttr(kRootTypeAttrName),
                  rewriter_.getStringAttr(types)})}));
    }
  }
  rewriter_.inlineRegionBefore(
      proc.getBody(), func.getBody(), func.getBody().end());
  for (mlir::Block &block : func.getBody()) {
    for (mlir::BlockArgument argument : block.getArguments()) {
      argument.setType(Convert(argument.getType()));
    }
  }
  if (inMemory && !func.isExternal()) {
    func.getBody().front().insertArgument(0u, pointer, proc.getLoc());
  }
  funcs_[proc.getSymName()] = func;
  rewriter_.eraseOp(proc);
}

void Lowerer::LowerSucceed(merk::SucceedOp succeed) {
  rewriter_.setInsertionPoint(succeed);
  auto func{succeed->getParentOfType<mlir::LLVM::LLVMFuncOp>()};
  bool canFail{CanFail(func.getSymName())};
  mlir::ValueRange outputs{succeed.getOutputs()};
  if (InMemory(func.getSymName())) {
    mlir::Location loc{succeed.getLoc()};
    auto type{OutputsType(outputs.getTypes())};
    for (auto [i, output] : llvm::enumerate(outputs)) {
      mlir::LLVM::StoreOp::create(rewriter_, loc, output,
          OutputAddress(func.getArgument(0), type, i, loc));
    }
    outputs = {};
  }
  if (!canFail && outputs.empty()) {
    rewriter_.replaceOpWithNewOp<mlir::LLVM::ReturnOp>(succeed, outputs);
    return;
  }
  mlir::Value result{Result(succeed.getLoc(),
      func.getFunctionType().getReturnType(),
      canFail ? std::optional<bool>{true} : std::nullopt, outputs)};
  rewriter_.replaceOpWithNewOp<mlir::LLVM::ReturnOp>(succeed, result);
}

void Lowerer::LowerConstant(merk::ConstantOp constant) {
  mlir::Location loc{constant.getLoc()};
  auto string{mlir::dyn_cast<mlir::StringAttr>(constant.getValue())};
  if (!string) {
    rewriter_.setInsertionPoint(constant);
    rewriter_.replaceOpWithNewOp<mlir::LLVM::ConstantOp>(
        constant, constant.getType(), constant.getValue());
    return;
  }
  mlir::LLVM::GlobalOp global{StringGlobal(string.getValue(), loc)};
  rewriter_.setInsertionPoint(constant);
  rewriter_.replaceOp(constant,
      ToHeap(mlir::LLVM::AddressOfOp::create(rewriter_, loc, global), loc));
}

void Lowerer::LowerToWord(merk::ToWordOp op) {
  mlir::Location loc{op.getLoc()};
  rewriter_.setInsertionPoint(op);
  mlir::Value value{op.getValue()};
  mlir::Type type{Convert(value.getType())};
  if (type != value.getType()) {
    value = mlir::UnrealizedConversionCastOp::create(
        rewriter_, loc, type, value)
                .getResult(0);
  }
  rewriter_.replaceOp(op, ToWord(value, loc));
}

void Lowerer::LowerFromWord(merk::FromWordOp op) {
  mlir::Location loc{op.getLoc()};
  rewriter_.setInsertionPoint(op);
  // Its operand may already be the LLVM type, which getWord cannot return.
  mlir::Type type{Convert(op.getType())};
  mlir::Value value{FromWord(op->getOperand(0), type, loc)};
  if (type != op.getType()) {
    value = mlir::UnrealizedConversionCastOp::create(
        rewriter_, loc, op.getType(), value)
                .getResult(0);
  }
  rewriter_.replaceOp(op, value);
}

mlir::Value Lowerer::InsertAt(mlir::Value aggregate,
    llvm::ArrayRef<std::int64_t> position, mlir::Value value,
    mlir::Location loc) {
  return mlir::LLVM::InsertValueOp::create(
      rewriter_, loc, aggregate, value, position);
}

void Lowerer::AppendField(mlir::Value &aggregate, std::int64_t &position,
    mlir::Value value, mlir::Location loc) {
  aggregate = InsertAt(aggregate, {position++}, value, loc);
}

mlir::Value Lowerer::TypeInfoAddress(
    const StaticTypeInfo &info, mlir::Location loc) {
  if (info.variable >= 0) {
    // A field type's tag for a type parameter (runtime/descriptor.h).
    mlir::Value word{mlir::LLVM::ConstantOp::create(rewriter_, loc,
        rewriter_.getI64Type(), (info.variable << 3) | 2)};
    return mlir::LLVM::IntToPtrOp::create(
        rewriter_, loc, mlir::LLVM::LLVMPointerType::get(module_.getContext()), word);
  }
  mlir::Value base{
      mlir::LLVM::AddressOfOp::create(rewriter_, loc, info.global)};
  if (info.tag == 0) {
    return base;
  }
  return mlir::LLVM::GEPOp::create(rewriter_, loc,
      mlir::LLVM::LLVMPointerType::get(module_.getContext()),
      rewriter_.getI8Type(), base,
      llvm::ArrayRef<mlir::LLVM::GEPArg>{static_cast<std::int32_t>(info.tag)});
}

mlir::LLVM::GlobalOp Lowerer::StaticTypeInfoCell(
    mlir::LLVM::GlobalOp descriptor, llvm::StringRef key, bool variableArity,
    llvm::ArrayRef<StaticTypeInfo> known, mlir::Location loc) {
  mlir::LLVM::GlobalOp &cell{typeInfoCells_[key]};
  if (cell) {
    return cell;
  }
  mlir::MLIRContext *context{module_.getContext()};
  auto ptr{mlir::LLVM::LLVMPointerType::get(context)};
  auto i64{rewriter_.getI64Type()};
  llvm::SmallVector<mlir::Type> words{ptr};
  if (variableArity) {
    words.push_back(i64);
  }
  words.append(known.size(), ptr);
  auto cellType{mlir::LLVM::LLVMStructType::getLiteral(context, words)};
  mlir::OpBuilder::InsertionGuard guard{rewriter_};
  rewriter_.setInsertionPointToStart(module_.getBody());
  cell = mlir::LLVM::GlobalOp::create(rewriter_, loc, cellType,
      /*isConstant=*/true, mlir::LLVM::Linkage::Private,
      "merk.type_info." + std::to_string(typeInfoCells_.size() - 1),
      mlir::Attribute{}, /*alignment=*/8);
  rewriter_.createBlock(&cell.getInitializerRegion());
  mlir::Value init{mlir::LLVM::ZeroOp::create(rewriter_, loc, cellType)};
  std::int64_t position{0};
  AppendField(init, position,
      TypeInfoAddress(StaticTypeInfo{descriptor, 0}, loc), loc);
  if (variableArity) {
    AppendField(init, position,
        mlir::LLVM::ConstantOp::create(
            rewriter_, loc, i64, static_cast<std::int64_t>(known.size())),
        loc);
  }
  for (const StaticTypeInfo &argument : known) {
    AppendField(init, position, TypeInfoAddress(argument, loc), loc);
  }
  mlir::LLVM::ReturnOp::create(rewriter_, loc, init);
  return cell;
}

// The arguments of a type's name, split at its top level.
static llvm::SmallVector<llvm::StringRef> SplitTypeArguments(llvm::StringRef text) {
  llvm::SmallVector<llvm::StringRef> arguments;
  int depth{0};
  std::size_t start{0};
  for (std::size_t i = 0; i < text.size(); ++i) {
    char c{text[i]};
    depth += c == '(' || c == '{' || c == '[';
    depth -= c == ')' || c == '}' || c == ']';
    if (c == ',' && depth == 0) {
      arguments.push_back(text.slice(start, i).trim());
      start = i + 1;
    }
  }
  if (start < text.size()) {
    arguments.push_back(text.substr(start).trim());
  }
  return arguments;
}

// The name of an array's type as semantics::TypeToString prints it, from the
// type of its elements, for RootTypeInfo. The one type variable an array of
// words can have is T0.
static std::string ArrayRootName(mlir::Type type) {
  if (auto array{mlir::dyn_cast<merk::ArrayType>(type)}) {
    return "array.array(" + ArrayRootName(array.getElement()) + ")";
  }
  if (auto term{mlir::dyn_cast<merk::TermType>(type)}) {
    return term.getName().str();
  }
  if (mlir::isa<merk::WordType>(type)) {
    return "T0";
  }
  if (mlir::isa<merk::StringType>(type)) {
    return "string";
  }
  if (mlir::isa<merk::ClosureType>(type)) {
    return "pred";
  }
  if (mlir::isa<mlir::Float32Type>(type)) {
    return "float32";
  }
  if (mlir::isa<mlir::Float16Type>(type)) {
    return "float16";
  }
  if (mlir::isa<mlir::BFloat16Type>(type)) {
    return "bfloat16";
  }
  return mlir::isa<mlir::FloatType>(type) ? "float" : "int";
}

std::optional<Lowerer::StaticTypeInfo> Lowerer::RootTypeInfo(
    llvm::StringRef name, llvm::SmallVectorImpl<std::string> &variables,
    mlir::Location loc) {
  name = name.trim();
  // A type variable, once, or a type a goal gave, which is its own each time.
  bool variable{name.size() > 1 && name[0] == 'T' &&
      llvm::all_of(name.drop_front(), llvm::isDigit)};
  if (variable || name.starts_with("(some [")) {
    auto place{variable ? llvm::find(variables, name) : variables.end()};
    if (place == variables.end()) {
      variables.push_back(name.str());
      place = variables.end() - 1;
    }
    return StaticTypeInfo{nullptr, 0, place - variables.begin()};
  }
  llvm::StringRef base{name};
  llvm::SmallVector<llvm::StringRef> arguments;
  // A higher-order type, as semantics::TypeToString prints one.
  llvm::StringRef closure{name};
  if (closure.starts_with("(") && closure.ends_with(")")) {
    closure = closure.drop_front().drop_back();
  }
  closure.consume_front("impure ") || closure.consume_front("semipure ");
  bool isFunc{closure.starts_with("func") &&
      (closure.size() == 4 || closure[4] == '(' || closure[4] == ' ')};
  bool isPred{closure.starts_with("pred") &&
      (closure.size() == 4 || closure[4] == '(')};
  if (isFunc || isPred) {
    base = closure.take_front(4);
    closure = closure.drop_front(4);
    if (closure.starts_with("(")) {
      int depth{0};
      std::size_t end{0};
      for (; end < closure.size(); ++end) {
        depth += closure[end] == '(' || closure[end] == '{';
        depth -= closure[end] == ')' || closure[end] == '}';
        if (depth == 0) {
          break;
        }
      }
      arguments = SplitTypeArguments(closure.slice(1, end));
      closure = closure.drop_front(end + 1).ltrim();
    }
    if (isFunc && closure.consume_front("=")) {
      arguments.push_back(closure.trim());
    }
  } else if (name.starts_with("{") && name.ends_with("}")) {
    base = "{}";
    arguments = SplitTypeArguments(name.drop_front().drop_back());
  } else if (std::size_t open{name.find('(')}; open != llvm::StringRef::npos) {
    if (!name.ends_with(")")) {
      return std::nullopt;
    }
    base = name.take_front(open);
    arguments = SplitTypeArguments(name.slice(open + 1, name.size() - 1));
  }
  std::string constructor{
      base.str() + "/" + std::to_string(arguments.size())};
  std::string symbol{"merk.type_ctor." + constructor};
  auto descriptor{module_.lookupSymbol<mlir::LLVM::GlobalOp>(symbol)};
  if (!descriptor) {
    return std::nullopt;
  }
  if (arguments.empty()) {
    return StaticTypeInfo{descriptor, 0};
  }
  std::string key{symbol};
  llvm::SmallVector<StaticTypeInfo> known;
  for (llvm::StringRef argument : arguments) {
    std::optional<StaticTypeInfo> info{RootTypeInfo(argument, variables, loc)};
    if (!info) {
      return std::nullopt;
    }
    known.push_back(*info);
    key += "," + (info->variable >= 0
            ? "T" + std::to_string(info->variable)
            : info->global.getSymName().str());
  }
  return StaticTypeInfo{StaticTypeInfoCell(descriptor, key,
                            VariableArity(constructor), known, loc),
      1};
}

std::optional<std::int64_t> Lowerer::MonomorphicRootIndex(mlir::Type type) {
  if (device_ ||
      !mlir::isa<merk::TermType, merk::StringType, merk::ArrayType,
          merk::ClosureType>(type) ||
      IsPolymorphic(type)) {
    return std::nullopt;
  }
  return liveTypes_.try_emplace(type, liveTypes_.size()).first->second;
}

void Lowerer::notifyOperationReplaced(
    mlir::Operation *op, mlir::ValueRange values) {
  if (device_ || !mlir::isa_and_present<merk::MerkDialect>(op->getDialect())) {
    return;
  }
  for (auto [result, value] : llvm::zip(op->getResults(), values)) {
    std::optional<std::int64_t> index{
        value ? MonomorphicRootIndex(result.getType()) : std::nullopt};
    if (!index) {
      continue;
    }
    mlir::Operation *made{value.getDefiningOp()};
    while (auto cast{
        mlir::dyn_cast_or_null<mlir::UnrealizedConversionCastOp>(made)}) {
      if (cast->getNumOperands() != 1) {
        break;
      }
      made = cast->getOperand(0).getDefiningOp();
    }
    std::int64_t position{0};
    if (auto field{mlir::dyn_cast_or_null<mlir::LLVM::ExtractValueOp>(made)};
        field && field.getPosition().size() == 1) {
      position = field.getPosition()[0];
      made = field.getContainer().getDefiningOp();
    }
    auto call{mlir::dyn_cast_or_null<mlir::LLVM::CallOp>(made)};
    if (!call) {
      continue;
    }
    std::string note{std::to_string(position) + ":" + std::to_string(*index)};
    if (auto old{call->getAttrOfType<mlir::StringAttr>(kResultTypesAttrName)}) {
      note = old.getValue().str() + " " + note;
    }
    call->setAttr(kResultTypesAttrName, rewriter_.getStringAttr(note));
  }
}

void Lowerer::NoteFieldType(
    mlir::Type term, mlir::Type field, std::int64_t offset) {
  std::optional<std::int64_t> cell{MonomorphicRootIndex(term)};
  std::optional<std::int64_t> value{MonomorphicRootIndex(field)};
  if (cell && value) {
    fieldTypes_.insert({*cell, offset, *value});
  }
}

std::int64_t Lowerer::RootTypeIndex(
    mlir::Type type, llvm::SmallVectorImpl<mlir::Type> &types) {
  auto [it, added]{liveTypes_.try_emplace(type, liveTypes_.size())};
  if (added) {
    types.push_back(type);
  }
  listedTypes_.insert(type);
  return it->second;
}

void Lowerer::EmitRootTable() {
  // A module read back from -emit-mlir has its table already, and none of
  // the merk types that this one would be made of: an empty table beside it
  // would leave the functions' root type indices pointing past its end.
  if (module_.lookupSymbol(kRootTable)) {
    return;
  }
  if (!fieldTypes_.empty()) {
    llvm::SmallVector<std::int64_t> entries;
    for (auto [cell, offset, field] : fieldTypes_) {
      entries.append({cell, offset, field});
    }
    module_->setAttr(kFieldTypes, rewriter_.getDenseI64ArrayAttr(entries));
  }
  mlir::Location loc{module_.getLoc()};
  mlir::MLIRContext *context{module_.getContext()};
  auto ptr{mlir::LLVM::LLVMPointerType::get(context)};
  auto i64{rewriter_.getI64Type()};
  mlir::OpBuilder::InsertionGuard guard{rewriter_};
  llvm::SmallVector<mlir::Type> types(liveTypes_.size());
  for (auto [type, index] : liveTypes_) {
    types[index] = type;
  }
  struct Entry {
    std::int64_t kind;
    std::optional<StaticTypeInfo> info;
    mlir::LLVM::GlobalOp layout;
  };
  llvm::SmallVector<Entry> entries;
  for (std::size_t i = 0; i < types.size(); ++i) {
    mlir::Type type{types[i]};
    Entry entry{kRootUnresolved, std::nullopt, nullptr};
    if (auto term{mlir::dyn_cast<merk::TermType>(type)}) {
      llvm::SmallVector<std::string> variables;
      entry.info = RootTypeInfo(term.getName(), variables, loc);
      // A type only an argument or a field has, for the statepoint pass's
      // types of roots no bundle lists, which the runtime cannot describe,
      // stays unresolved; one a bundle lists must be described.
      if (!entry.info && !listedTypes_.contains(type)) {
        entries.push_back(entry);
        continue;
      }
      if (!entry.info) {
        std::string text{"not yet implemented: a garbage collector root of "
                         "type " + term.getName().str() +
            ", which the runtime cannot describe"};
        llvm::report_fatal_error(llvm::StringRef{text});
      }
      entry.kind = !entry.info     ? kRootUnresolved
          : variables.empty() ? kRootTerm
                              : kRootPolymorphicTerm;
    } else if (mlir::isa<merk::WordType>(type)) {
      entry.kind = kRootWord;
    } else if (mlir::isa<mlir::IntegerType, mlir::FloatType>(type)) {
      entry.kind = kRootBits; // In a word, and not a pointer.
    } else if (mlir::isa<merk::TypeInfoType>(type)) {
      entry.kind = kRootTypeInfo;
    } else if (mlir::isa<merk::TypeclassInfoType>(type)) {
      entry.kind = kRootTypeclassInfo;
    } else if (mlir::isa<merk::RefType>(type)) {
      entry.kind = kRootRef;
    } else if (mlir::isa<merk::ClosureType>(type)) {
      entry.kind = kRootClosure;
    } else if (mlir::isa<merk::StringType>(type)) {
      entry.kind = kRootString;
    } else if (auto array{mlir::dyn_cast<merk::ArrayType>(type)}) {
      entry.kind = kRootArray; // Of words that are not pointers.
      if (!mlir::isa<mlir::IntegerType, mlir::FloatType>(array.getElement())) {
        // An array of what can point to the heap: walked by its type_info,
        // as a term is, which goes from the element's type.
        std::string name{ArrayRootName(array)};
        llvm::SmallVector<std::string> variables;
        entry.info = RootTypeInfo(name, variables, loc);
        if (!entry.info) {
          std::string text{"not yet implemented: a garbage collector root of "
                           "type " + name + ", which the runtime cannot describe"};
          llvm::report_fatal_error(llvm::StringRef{text});
        }
        entry.kind = variables.empty() ? kRootTerm : kRootPolymorphicTerm;
      }
    } else if (auto tuple{mlir::dyn_cast<mlir::TupleType>(type)}) {
      entry.kind = kRootEnvironment;
      // The number of fields, and for each its type index, its byte offset,
      // and how many type_infos it has and their fields' offsets.
      llvm::SmallVector<std::int64_t> offsets;
      std::int64_t offset{0};
      llvm::SmallVector<mlir::Type> fields;
      for (mlir::Type field : tuple.getTypes()) {
        auto described{mlir::dyn_cast<mlir::TupleType>(field)};
        fields.push_back(described ? described.getType(0) : field);
        auto [size, align]{SizeAndAlignment(Convert(fields.back()))};
        offset = llvm::alignTo(offset, align);
        offsets.push_back(offset);
        offset += size;
      }
      llvm::SmallVector<std::int64_t> words{
          static_cast<std::int64_t>(tuple.size())};
      for (auto [k, field] : llvm::enumerate(tuple.getTypes())) {
        mlir::Type type{fields[k]};
        bool root{mlir::isa<merk::TermType, merk::WordType, merk::StringType,
            merk::ArrayType, merk::ClosureType, merk::TypeInfoType,
            merk::TypeclassInfoType, merk::RefType>(type)};
        words.push_back(root ? RootTypeIndex(type, types) : -1);
        words.push_back(offsets[k]);
        auto described{mlir::dyn_cast<mlir::TupleType>(field)};
        words.push_back(described ? described.size() - 1 : 0);
        for (unsigned info = 1; described && info < described.size(); ++info) {
          words.push_back(offsets[mlir::cast<mlir::IntegerType>(
                                      described.getType(info))
                                      .getWidth() -
              1]);
        }
      }
      auto layoutType{mlir::LLVM::LLVMArrayType::get(i64, words.size())};
      rewriter_.setInsertionPointToStart(module_.getBody());
      entry.layout = mlir::LLVM::GlobalOp::create(rewriter_, loc, layoutType,
          /*isConstant=*/true, mlir::LLVM::Linkage::Private,
          "merk.root_layout." + std::to_string(i),
          rewriter_.getI64ArrayAttr(words), /*alignment=*/8);
    }
    entries.push_back(entry);
  }
  rewriter_.setInsertionPointToStart(module_.getBody());
  auto stackMaps{mlir::LLVM::GlobalOp::create(rewriter_, loc,
      rewriter_.getI8Type(), /*isConstant=*/true,
      mlir::LLVM::Linkage::External, "__LLVM_StackMaps", mlir::Attribute{})};
  llvm::SmallVector<mlir::Type> words{ptr, i64};
  for (std::size_t i = 0; i < entries.size(); ++i) {
    words.push_back(i64);
    words.push_back(ptr);
  }
  auto tableType{mlir::LLVM::LLVMStructType::getLiteral(context, words)};
  auto table{mlir::LLVM::GlobalOp::create(rewriter_, loc, tableType,
      /*isConstant=*/true, mlir::LLVM::Linkage::Private, kRootTable,
      mlir::Attribute{}, /*alignment=*/8)};
  table.setSection(llvm::StringRef{"merk_root_types"});
  rewriter_.createBlock(&table.getInitializerRegion());
  mlir::Value init{mlir::LLVM::ZeroOp::create(rewriter_, loc, tableType)};
  std::int64_t position{0};
  AppendField(init, position,
      mlir::LLVM::AddressOfOp::create(rewriter_, loc, stackMaps), loc);
  AppendField(init, position,
      mlir::LLVM::ConstantOp::create(rewriter_, loc, i64,
          static_cast<std::int64_t>(entries.size())),
      loc);
  for (const Entry &entry : entries) {
    AppendField(init, position,
        mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, entry.kind), loc);
    mlir::Value pointer{mlir::LLVM::ZeroOp::create(rewriter_, loc, ptr)};
    if (entry.info) {
      pointer = TypeInfoAddress(*entry.info, loc);
    } else if (entry.layout) {
      pointer = mlir::LLVM::AddressOfOp::create(rewriter_, loc, entry.layout);
    }
    AppendField(init, position, pointer, loc);
  }
  mlir::LLVM::ReturnOp::create(rewriter_, loc, init);
}

void Lowerer::LowerTypeInfo(merk::TypeInfoOp op) {
  mlir::Location loc{op.getLoc()};
  auto ptr{mlir::LLVM::LLVMPointerType::get(op.getContext())};
  auto i64{rewriter_.getI64Type()};
  llvm::StringRef constructor{op.getConstructor()};
  std::size_t arguments{op.getArguments().size()};
  std::string symbol{"merk.type_ctor." + constructor.str()};
  auto descriptor{module_.lookupSymbol<mlir::LLVM::GlobalOp>(symbol)};
  assert(descriptor && "LowerTypeCtors checks that each has its descriptor");
  rewriter_.setInsertionPoint(op);
  if (arguments == 0) {
    StaticTypeInfo info{descriptor, 0};
    mlir::Value value{ToHeap(TypeInfoAddress(info, loc), loc)};
    // The value that replaces it is what its users look up.
    staticTypeInfos_[value] = info;
    rewriter_.replaceOp(op, value);
    return;
  }
  // A tuple's constructor has no one arity: the cell says how many.
  bool variableArity{VariableArity(constructor)};
  bool isStatic{true};
  std::string key{symbol};
  llvm::SmallVector<StaticTypeInfo> known;
  for (mlir::Value argument : op.getArguments()) {
    auto it{staticTypeInfos_.find(argument)};
    if (it == staticTypeInfos_.end()) {
      isStatic = false;
      break;
    }
    known.push_back(it->second);
    key += "," + it->second.global.getSymName().str();
  }
  if (isStatic) {
    mlir::LLVM::GlobalOp cell{
        StaticTypeInfoCell(descriptor, key, variableArity, known, loc)};
    StaticTypeInfo info{cell, 1};
    mlir::Value value{ToHeap(TypeInfoAddress(info, loc), loc)};
    staticTypeInfos_[value] = info;
    rewriter_.replaceOp(op, value);
    return;
  }
  std::int64_t word{0};
  mlir::Value new_{mrt::AllocOp::create(rewriter_, loc, HeapPointer(),
      static_cast<std::int64_t>(arguments + (variableArity ? 2 : 1)))};
  mrt::FieldStoreOp::create(rewriter_, loc,
      TypeInfoAddress(StaticTypeInfo{descriptor, 0}, loc), new_, word++);
  if (variableArity) {
    mrt::FieldStoreOp::create(rewriter_, loc,
        mlir::LLVM::ConstantOp::create(
            rewriter_, loc, i64, static_cast<std::int64_t>(arguments)),
        new_, word++);
  }
  for (mlir::Value argument : op.getArguments()) {
    mrt::FieldStoreOp::create(rewriter_, loc, argument, new_, word++);
  }
  rewriter_.replaceOpWithNewOp<mrt::TagOp>(op, HeapPointer(), new_, 1);
}

void Lowerer::LowerInstances() {
  auto ptr{mlir::LLVM::LLVMPointerType::get(module_.getContext())};
  for (auto op :
      llvm::make_early_inc_range(module_.getOps<merk::InstanceOp>())) {
    mlir::Location loc{op.getLoc()};
    rewriter_.setInsertionPoint(op);
    std::optional<mlir::ArrayAttr> methods{op.getMethods()};
    // On a device nothing dispatches, since a method call is an error there,
    // and the procedures are not compiled for it.
    if (!methods || device_) {
      mlir::LLVM::GlobalOp::create(rewriter_, loc,
          mlir::LLVM::LLVMArrayType::get(ptr, 0), /*isConstant=*/true,
          mlir::LLVM::Linkage::External, op.getSymName(), mlir::Attribute{},
          /*alignment=*/8);
      rewriter_.eraseOp(op);
      continue;
    }
    // The shape's word, then the methods.
    auto type{mlir::LLVM::LLVMArrayType::get(ptr, 1 + methods->size())};
    auto global{mlir::LLVM::GlobalOp::create(rewriter_, loc, type,
        /*isConstant=*/true,
        op.getVisibility() == mlir::SymbolTable::Visibility::Private
            ? mlir::LLVM::Linkage::Private
            : mlir::LLVM::Linkage::External,
        op.getSymName(), mlir::Attribute{}, /*alignment=*/8)};
    rewriter_.createBlock(&global.getInitializerRegion());
    mlir::Value init{mlir::LLVM::UndefOp::create(rewriter_, loc, type)};
    assert(op.getShape() && op.getShape()->size() == 3 && "a table's shape");
    llvm::ArrayRef<std::int64_t> shape{*op.getShape()};
    mlir::Value shapeBits{mlir::LLVM::ConstantOp::create(rewriter_, loc,
        rewriter_.getI64Type(),
        shape[0] | (shape[1] << 16) | (shape[2] << 32))};
    mlir::Value shapeWord{
        mlir::LLVM::IntToPtrOp::create(rewriter_, loc, ptr, shapeBits)};
    init = mlir::LLVM::InsertValueOp::create(rewriter_, loc, init, shapeWord,
        llvm::SmallVector<std::int64_t>{0});
    for (auto [i, method] : llvm::enumerate(*methods)) {
      llvm::StringRef name{mlir::cast<mlir::FlatSymbolRefAttr>(method).getValue()};
      init = mlir::LLVM::InsertValueOp::create(rewriter_, loc, init,
          mlir::LLVM::AddressOfOp::create(
              rewriter_, loc, funcs_.lookup(name)),
          llvm::SmallVector<std::int64_t>{static_cast<std::int64_t>(1 + i)});
    }
    mlir::LLVM::ReturnOp::create(rewriter_, loc, init);
    rewriter_.setInsertionPoint(global);
    rewriter_.eraseOp(op);
  }
}

llvm::LogicalResult Lowerer::LowerTypeclassInfo(merk::TypeclassInfoOp op) {
  mlir::Location loc{op.getLoc()};
  auto ptr{mlir::LLVM::LLVMPointerType::get(op.getContext())};
  auto table{module_.lookupSymbol<mlir::LLVM::GlobalOp>(op.getInstance())};
  if (!table) {
    return op.emitOpError("names no method table");
  }
  rewriter_.setInsertionPoint(op);
  bool isStatic{true};
  std::string key{op.getInstance().str()};
  llvm::SmallVector<StaticTypeInfo> known;
  for (mlir::Value argument : op.getArguments()) {
    auto it{staticTypeInfos_.find(argument)};
    if (it == staticTypeInfos_.end()) {
      isStatic = false;
      break;
    }
    known.push_back(it->second);
    key += "," + it->second.global.getSymName().str() + "+" +
        std::to_string(it->second.tag);
  }
  std::size_t arguments{op.getArguments().size()};
  if (isStatic) {
    mlir::LLVM::GlobalOp &cell{typeInfoCells_[key]};
    if (!cell) {
      llvm::SmallVector<mlir::Type> words(arguments + 1, ptr);
      auto cellType{
          mlir::LLVM::LLVMStructType::getLiteral(op.getContext(), words)};
      mlir::OpBuilder::InsertionGuard guard{rewriter_};
      rewriter_.setInsertionPointToStart(module_.getBody());
      cell = mlir::LLVM::GlobalOp::create(rewriter_, loc, cellType,
          /*isConstant=*/true, mlir::LLVM::Linkage::Private,
          "merk.typeclass_info." + std::to_string(typeInfoCells_.size() - 1),
          mlir::Attribute{}, /*alignment=*/8);
      rewriter_.createBlock(&cell.getInitializerRegion());
      mlir::Value init{mlir::LLVM::ZeroOp::create(rewriter_, loc, cellType)};
      std::int64_t position{0};
      init = mlir::LLVM::InsertValueOp::create(rewriter_, loc, init,
          mlir::LLVM::AddressOfOp::create(rewriter_, loc, table),
          llvm::SmallVector<std::int64_t>{position++});
      for (const StaticTypeInfo &argument : known) {
        init = mlir::LLVM::InsertValueOp::create(rewriter_, loc, init,
            TypeInfoAddress(argument, loc),
            llvm::SmallVector<std::int64_t>{position++});
      }
      mlir::LLVM::ReturnOp::create(rewriter_, loc, init);
    }
    StaticTypeInfo info{cell, 0};
    mlir::Value value{ToHeap(TypeInfoAddress(info, loc), loc)};
    staticTypeInfos_[value] = info;
    rewriter_.replaceOp(op, value);
    return llvm::success();
  }
  std::int64_t word{0};
  mlir::Value new_{mrt::AllocOp::create(rewriter_, loc, HeapPointer(),
      static_cast<std::int64_t>(arguments + 1))};
  mrt::FieldStoreOp::create(rewriter_, loc,
      mlir::LLVM::AddressOfOp::create(rewriter_, loc, table), new_, word++);
  for (mlir::Value argument : op.getArguments()) {
    mrt::FieldStoreOp::create(rewriter_, loc, argument, new_, word++);
  }
  rewriter_.replaceOp(op, new_);
  return llvm::success();
}

void Lowerer::LowerTypeclassInfoWord(merk::TypeclassInfoWordOp op) {
  mlir::Location loc{op.getLoc()};
  rewriter_.setInsertionPoint(op);
  auto ptr{HeapPointer()};
  mlir::Value address{mlir::LLVM::GEPOp::create(rewriter_, loc, ptr,
      rewriter_.getI8Type(), op->getOperand(0),
      llvm::ArrayRef<mlir::LLVM::GEPArg>{
          static_cast<std::int32_t>(8 * op.getWord())})};
  rewriter_.replaceOpWithNewOp<mlir::LLVM::LoadOp>(op, ptr, address, 8);
}

// A closure's cell: its entry's code, the number of values it captured, and
// those values (design document, Lowering, "Closures").
// The number of captures and a word for each, which runtime/descriptor.h's
// ClosureLayout reads. One for each distinct content.
mlir::LLVM::GlobalOp Lowerer::ClosureLayout(
    mlir::ArrayAttr captures, mlir::Location loc) {
  if (mlir::LLVM::GlobalOp known{closureLayouts_.lookup(captures)}) {
    return known;
  }
  auto ptr{mlir::LLVM::LLVMPointerType::get(module_.getContext())};
  auto i64{rewriter_.getI64Type()};
  llvm::SmallVector<mlir::Type> words{i64};
  words.append(captures.size(), ptr);
  auto type{mlir::LLVM::LLVMStructType::getLiteral(module_.getContext(), words)};
  mlir::LLVM::GlobalOp layout{RttiTable(type, loc, [&](mlir::Value init) {
    std::int64_t position{0};
    AppendField(init, position,
        mlir::LLVM::ConstantOp::create(rewriter_, loc, i64,
            static_cast<std::int64_t>(captures.size())),
        loc);
    for (mlir::Attribute capture : captures) {
      mlir::Value word;
      if (auto mark{mlir::dyn_cast<mlir::StringAttr>(capture)}) {
        // runtime/descriptor.h's kCaptureTypeInfo and kCaptureTypeclassInfo.
        assert(mark.getValue() == "type_info" ||
            mark.getValue() == "typeclass_info");
        std::int64_t value{mark.getValue() == "type_info" ? 8 : 16};
        mlir::Value bits{
            mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, value)};
        word = mlir::LLVM::IntToPtrOp::create(rewriter_, loc, ptr, bits);
      } else {
        word = FieldTypeValue(capture, closureFieldCells_);
      }
      AppendField(init, position, word, loc);
    }
    return init;
  })};
  closureLayouts_[captures] = layout;
  return layout;
}

void Lowerer::LowerClosure(merk::ClosureOp op) {
  mlir::Location loc{op.getLoc()};
  rewriter_.setInsertionPoint(op);
  auto ptr{mlir::LLVM::LLVMPointerType::get(op.getContext())};
  std::int64_t captured{static_cast<std::int64_t>(op.getCaptured().size())};
  mlir::Value cell{
      mrt::AllocOp::create(rewriter_, loc, HeapPointer(), captured + 2)};
  mlir::Value layout;
  if (mlir::ArrayAttr captures{op.getCapturesAttr()}) {
    layout = mlir::LLVM::AddressOfOp::create(
        rewriter_, loc, ClosureLayout(captures, loc));
  } else {
    layout = mlir::LLVM::ZeroOp::create(rewriter_, loc, ptr);
  }
  std::int64_t word{0};
  mrt::FieldStoreOp::create(rewriter_, loc,
      mlir::LLVM::AddressOfOp::create(
          rewriter_, loc, funcs_.lookup(op.getEntry())),
      cell, word++);
  mrt::FieldStoreOp::create(rewriter_, loc, layout, cell, word++);
  for (mlir::Value value : op->getOperands()) {
    mlir::Type type{Convert(value.getType())};
    if (type != value.getType()) {
      value = mlir::UnrealizedConversionCastOp::create(rewriter_, loc, type, value)
                  .getResult(0);
    }
    mrt::FieldStoreOp::create(rewriter_, loc, value, cell, word++);
  }
  rewriter_.replaceOp(op, cell);
}

void Lowerer::LowerClosureWord(merk::ClosureWordOp op) {
  mlir::Location loc{op.getLoc()};
  rewriter_.setInsertionPoint(op);
  auto ptr{HeapPointer()};
  mlir::Value address{mlir::LLVM::GEPOp::create(rewriter_, loc, ptr,
      rewriter_.getI8Type(), op->getOperand(0),
      llvm::ArrayRef<mlir::LLVM::GEPArg>{
          static_cast<std::int32_t>(8 * (op.getIndex() + 2))})};
  rewriter_.replaceOpWithNewOp<mlir::LLVM::LoadOp>(
      op, Convert(op.getType()), address, 8);
}

// runtime/descriptor.h's kFlat, kOpenSame and kClosed.
constexpr std::int64_t kFlatDescriptor{1};
constexpr std::int64_t kOpenSameDescriptor{2};
constexpr std::int64_t kClosedDescriptor{4};
constexpr std::int64_t kUserEqualityDescriptor{8};

// The descriptors' kinds, as runtime/write.cpp reads them: a term's is its
// layout's.
static std::optional<unsigned> DescriptorKind(llvm::StringRef kind) {
  static constexpr llvm::StringLiteral kinds[]{"int", "uint", "int8", "int16",
      "int32", "int64", "uint8", "uint16", "uint32", "uint64", "float", "char",
      "string", "array", "dummy", "void", "enum", "notag", "cells", "tuple",
      "closure", "open", "float32", "float16", "bfloat16"};
  for (auto [i, name] : llvm::enumerate(kinds)) {
    if (kind == name) {
      return i;
    }
  }
  return std::nullopt;
}

// Each is { i8 kind, i8 flags, i16 arity, i32 functor count, ptr module,
// ptr name, ptr unify, ptr compare, ptr functors, [8 x i16] byTag,
// ptr constants, ptr shared }, and a functor { ptr name, i32 arity, i8 tag,
// i8 hidden, i8 hiddenTypeInfos, i32 secondary, i64 constant, ptr fields } (design document, "Type
// descriptors", and runtime/write.cpp, which reads them).
// A private constant global, whose initializer is made by `make`, which is given
// the zero value and returns the value.
mlir::LLVM::GlobalOp Lowerer::RttiTable(mlir::Type type, mlir::Location loc,
    llvm::function_ref<mlir::Value(mlir::Value)> make) {
  mlir::OpBuilder::InsertionGuard guard{rewriter_};
  rewriter_.setInsertionPointToStart(module_.getBody());
  auto global{mlir::LLVM::GlobalOp::create(rewriter_, loc, type,
      /*isConstant=*/true, mlir::LLVM::Linkage::Private,
      "merk.rtti." + std::to_string(rttiTables_++), mlir::Attribute{},
      /*alignment=*/8)};
  rewriter_.createBlock(&global.getInitializerRegion());
  mlir::Value zero{mlir::LLVM::ZeroOp::create(rewriter_, loc, type)};
  mlir::LLVM::ReturnOp::create(rewriter_, loc, make(zero));
  return global;
}

mlir::LLVM::GlobalOp Lowerer::I16Table(
    llvm::ArrayRef<std::int64_t> values, mlir::Location loc) {
  auto i16{rewriter_.getI16Type()};
  return RttiTable(mlir::LLVM::LLVMArrayType::get(i16, values.size()), loc,
      [&](mlir::Value init) {
        for (auto [i, value] : llvm::enumerate(values)) {
          init = mlir::LLVM::InsertValueOp::create(rewriter_, loc, init,
              mlir::LLVM::ConstantOp::create(rewriter_, loc, i16,
                  rewriter_.getI16IntegerAttr(
                      static_cast<std::int16_t>(value))),
              llvm::SmallVector<std::int64_t>{static_cast<std::int64_t>(i)});
        }
        return init;
      });
}

// A field's type, in an initializer: a type parameter's number, tagged, or a
// descriptor, or a static cell of one and its arguments' types, tagged, or
// where an existentially typed constructor's cell has the type_info of an
// existentially quantified type variable: its hidden field, and the word of
// it if that is a typeclass_info, tagged 3 (runtime/write.cpp). `cells` has
// the cells made so far.
mlir::Value Lowerer::FieldTypeValue(mlir::Attribute type,
    llvm::DenseMap<mlir::Attribute, mlir::LLVM::GlobalOp> &cells) {
  auto ptr{mlir::LLVM::LLVMPointerType::get(module_.getContext())};
  auto i64{rewriter_.getI64Type()};
  mlir::Location loc{rewriter_.getUnknownLoc()};
  if (auto number{mlir::dyn_cast<mlir::IntegerAttr>(type)}) {
    mlir::Value word{mlir::LLVM::ConstantOp::create(
        rewriter_, loc, i64, (number.getInt() << kTagBits) | 2)};
    return mlir::LLVM::IntToPtrOp::create(rewriter_, loc, ptr, word);
  }
  if (auto hidden{mlir::dyn_cast<mlir::DenseI64ArrayAttr>(type)}) {
    std::int64_t place{hidden[0] | (hidden[1] << 16)};
    mlir::Value word{mlir::LLVM::ConstantOp::create(
        rewriter_, loc, i64, (place << kTagBits) | 3)};
    return mlir::LLVM::IntToPtrOp::create(rewriter_, loc, ptr, word);
  }
  auto parts{mlir::cast<mlir::ArrayAttr>(type)};
  std::string constructor{
      mlir::cast<mlir::StringAttr>(parts[0]).getValue().str()};
  std::string symbol{"merk.type_ctor." + constructor};
  if (parts.size() == 1) {
    return mlir::LLVM::AddressOfOp::create(rewriter_, loc, ptr, symbol);
  }
  // One cell for each type, however many fields have it.
  mlir::LLVM::GlobalOp cell{cells.lookup(type)};
  if (!cell) {
    std::size_t arguments{parts.size() - 1};
    bool variableArity{VariableArity(constructor)};
    llvm::SmallVector<mlir::Type> words{ptr};
    if (variableArity) {
      words.push_back(i64);
    }
    words.append(arguments, ptr);
    auto cellType{
        mlir::LLVM::LLVMStructType::getLiteral(module_.getContext(), words)};
    cell = RttiTable(cellType, loc, [&](mlir::Value init) {
      std::int64_t position{0};
      AppendField(init, position,
          mlir::LLVM::AddressOfOp::create(rewriter_, loc, ptr, symbol), loc);
      if (variableArity) {
        AppendField(init, position,
            mlir::LLVM::ConstantOp::create(
                rewriter_, loc, i64, static_cast<std::int64_t>(arguments)),
            loc);
      }
      for (mlir::Attribute argument : parts.getValue().drop_front()) {
        AppendField(init, position, FieldTypeValue(argument, cells), loc);
      }
      return init;
    });
    cells[type] = cell;
  }
  mlir::Value base{mlir::LLVM::AddressOfOp::create(rewriter_, loc, cell)};
  return mlir::LLVM::GEPOp::create(rewriter_, loc, ptr, rewriter_.getI8Type(),
      base, llvm::ArrayRef<mlir::LLVM::GEPArg>{1});
}

// Whether a field's or a term's type has the same open layout as ordinary
// layout, if the type parameters' do (runtime/open.h, kOpenSame): a type
// parameter's word, or a term whose layout is a pointer to cells that keep
// their tags, with no hidden fields, whose fields' types do. A type is
// assumed to while its own fields are checked, so a recursive type does.
// Not an enum, whose constants are shifted, nor a raw field, which is boxed
// or shifted, nor closed(T), which is boxed, nor a type whose layout this
// module does not see. Answering no for a type whose layouts coincide only
// makes to_open copy it.
bool Lowerer::OpenSame(mlir::Type type, llvm::StringSet<> &assumed) {
  if (mlir::isa<merk::WordType>(type)) {
    return true;
  }
  auto term{mlir::dyn_cast<merk::TermType>(type)};
  if (!term) {
    return false;
  }
  llvm::StringRef name{term.getName()};
  if (name.starts_with("open.closed(")) {
    return false;
  }
  if (!assumed.insert(name).second) {
    return true;
  }
  auto it{layouts_.find(name)};
  if (it == layouts_.end() || it->second.kind == TermLayout::Kind::Enum) {
    return false;
  }
  for (const TermLayout::Functor &functor : it->second.functors) {
    if (functor.hidden != 0 ||
        (functor.arity != 0 && functor.tag == kTags - 1)) {
      return false;
    }
    for (mlir::Type field : functor.fields) {
      if (!OpenSame(field, assumed)) {
        return false;
      }
    }
  }
  return true;
}

llvm::LogicalResult Lowerer::LowerTypeCtors() {
  mlir::MLIRContext *context{module_.getContext()};
  auto ptr{mlir::LLVM::LLVMPointerType::get(context)};
  auto i8{rewriter_.getI8Type()};
  auto i16{rewriter_.getI16Type()};
  auto i32{rewriter_.getI32Type()};
  auto type{mlir::LLVM::LLVMStructType::getLiteral(context,
      {i8, i8, i16, i32, ptr, ptr, ptr, ptr, ptr,
          mlir::LLVM::LLVMArrayType::get(i16, kTags), ptr, ptr})};
  auto i64{rewriter_.getI64Type()};
  auto functorType{mlir::LLVM::LLVMStructType::getLiteral(
      context, {ptr, i32, i8, i8, i8, i32, i64, ptr})};
  llvm::DenseMap<mlir::Attribute, mlir::LLVM::GlobalOp> fieldCells;
  for (auto op :
      llvm::make_early_inc_range(module_.getOps<merk::TypeCtorOp>())) {
    mlir::Location loc{op.getLoc()};
    std::string symbol{"merk.type_ctor." + op.getConstructor().str()};
    llvm::StringRef linkage{op.getLinkage()};
    mlir::OpBuilder::InsertionGuard guard{rewriter_};
    rewriter_.setInsertionPointToStart(module_.getBody());
    if (linkage == "declaration") {
      mlir::LLVM::GlobalOp::create(rewriter_, loc, type, /*isConstant=*/true,
          mlir::LLVM::Linkage::External, symbol, mlir::Attribute{},
          /*alignment=*/8);
      rewriter_.eraseOp(op);
      continue;
    }
    llvm::StringRef kindName{op.getKind()};
    if (kindName == "term") {
      const TermLayout *layout{
          op.getTerm() ? LayoutOf(*op.getTerm()) : nullptr};
      if (!layout) {
        return op.emitOpError("has no term with a merk.type_def");
      }
      kindName = layout->kind == TermLayout::Kind::Enum ? "enum"
          : layout->kind == TermLayout::Kind::NoTag     ? "notag"
                                                        : "cells";
    }
    std::optional<unsigned> kind{DescriptorKind(kindName)};
    if (!kind) {
      return op.emitOpError("has an unknown kind");
    }
    // A record's, or a flat field's of a term type, by the rule ChooseRecords
    // follows (Records.h), so that the runtime agrees on what an array holds
    // inline (runtime/descriptor.h, kFlat).
    std::int64_t flags{0};
    if (op.getKind() == "term") {
      if (recordRule_->IsFlatField(*op.getTerm())) {
        flags |= kFlatDescriptor;
      }
    }
    // The open layout (runtime/open.h): closed(T)'s is a box, and a type's
    // may be its ordinary one.
    bool closed{op.getConstructor() == "open.closed/1"};
    if (closed) {
      flags |= kClosedDescriptor;
    }
    if (op->hasAttr("user_equality")) {
      flags |= kUserEqualityDescriptor;
    }
    llvm::StringSet<> assumed;
    if (!closed && (kindName == "dummy" ||
                       (op.getTerm() && OpenSame(*op.getTerm(), assumed)))) {
      flags |= kOpenSameDescriptor;
    }
    mlir::LLVM::GlobalOp moduleName{StringGlobal(op.getModule(), loc)};
    mlir::LLVM::GlobalOp name{StringGlobal(op.getName(), loc)};
    rewriter_.setInsertionPointToStart(module_.getBody());
    auto global{mlir::LLVM::GlobalOp::create(rewriter_, loc, type,
        /*isConstant=*/true,
        linkage == "external"       ? mlir::LLVM::Linkage::External
            : linkage == "internal" ? mlir::LLVM::Linkage::Internal
                                    : mlir::LLVM::Linkage::LinkonceODR,
        symbol, mlir::Attribute{}, /*alignment=*/8)};
    rewriter_.createBlock(&global.getInitializerRegion());
    mlir::Value init{mlir::LLVM::ZeroOp::create(rewriter_, loc, type)};
    std::int64_t position{0};
    AppendField(init, position,
        mlir::LLVM::ConstantOp::create(rewriter_, loc, i8, *kind), loc);
    AppendField(init, position,
        mlir::LLVM::ConstantOp::create(rewriter_, loc, i8, flags), loc);
    AppendField(init, position,
        mlir::LLVM::ConstantOp::create(rewriter_, loc, i16, op.getArity()),
        loc);
    llvm::ArrayRef<mlir::Attribute> functors;
    if (op.getFunctors()) {
      functors = op.getFunctors()->getValue();
    }
    AppendField(init, position,
        mlir::LLVM::ConstantOp::create(
            rewriter_, loc, i32, static_cast<std::int32_t>(functors.size())),
        loc);
    AppendField(init, position,
        mlir::LLVM::AddressOfOp::create(rewriter_, loc, moduleName), loc);
    AppendField(init, position,
        mlir::LLVM::AddressOfOp::create(rewriter_, loc, name), loc);
    if (op.getUnify()) {
      AppendField(init, position,
          mlir::LLVM::AddressOfOp::create(rewriter_, loc, ptr, *op.getUnify()),
          loc);
    }
    if (op.getCompare()) {
      AppendField(init, position,
          mlir::LLVM::AddressOfOp::create(
              rewriter_, loc, ptr, *op.getCompare()),
          loc);
    }
    position = 8;
    const TermLayout *layout{op.getTerm() ? LayoutOf(*op.getTerm()) : nullptr};
    // By the word, or a functor's tag, its constant's number or its secondary
    // tag, to its position in the order declared (runtime/write.cpp).
    constexpr std::int64_t kConstantTag{0xffff}, kSharedTag{0xfffe};
    llvm::SmallVector<std::int64_t, kTags> byTag(kTags, kConstantTag);
    llvm::SmallVector<std::int64_t> constants, shared;
    mlir::LLVM::GlobalOp functorTable;
    if (!functors.empty()) {
      if (layout && layout->functors.size() != functors.size()) {
        return op.emitOpError("has other functors than its term");
      }
      llvm::SmallVector<mlir::LLVM::GlobalOp> names, fields;
      for (mlir::Attribute attribute : functors) {
        auto parts{mlir::cast<mlir::ArrayAttr>(attribute)};
        names.push_back(StringGlobal(
            mlir::cast<mlir::StringAttr>(parts[0]).getValue(), loc));
        llvm::ArrayRef<mlir::Attribute> types{parts.getValue().drop_front()};
        fields.push_back(types.empty()
                ? mlir::LLVM::GlobalOp{}
                : RttiTable(mlir::LLVM::LLVMArrayType::get(ptr, types.size()),
                      loc, [&](mlir::Value init) {
                        for (auto [i, type] : llvm::enumerate(types)) {
                          init = mlir::LLVM::InsertValueOp::create(rewriter_,
                              loc, init, FieldTypeValue(type, fieldCells),
                              llvm::SmallVector<std::int64_t>{
                                  static_cast<std::int64_t>(i)});
                        }
                        return init;
                      }));
      }
      functorTable = RttiTable(
          mlir::LLVM::LLVMArrayType::get(functorType, functors.size()), loc,
          [&](mlir::Value init) {
            for (auto [i, attribute] : llvm::enumerate(functors)) {
              const TermLayout::Functor *functor{
                  layout ? &layout->functors[i] : nullptr};
              std::int64_t index{static_cast<std::int64_t>(i)};
              std::size_t arity{
                  mlir::cast<mlir::ArrayAttr>(attribute).size() - 1};
              init = InsertAt(init, {index, 0},
                  mlir::LLVM::AddressOfOp::create(rewriter_, loc, names[i]),
                  loc);
              init = InsertAt(init, {index, 1},
                  mlir::LLVM::ConstantOp::create(
                      rewriter_, loc, i32, static_cast<std::int32_t>(arity)),
                  loc);
              init = InsertAt(init, {index, 2},
                  mlir::LLVM::ConstantOp::create(rewriter_, loc, i8,
                      functor ? static_cast<std::int32_t>(functor->tag) : 0),
                  loc);
              init = InsertAt(init, {index, 3},
                  mlir::LLVM::ConstantOp::create(rewriter_, loc, i8,
                      functor ? static_cast<std::int32_t>(functor->hidden) : 0),
                  loc);
              init = InsertAt(init, {index, 4},
                  mlir::LLVM::ConstantOp::create(rewriter_, loc, i8,
                      functor ? static_cast<std::int32_t>(functor->hiddenTypeInfos)
                              : 0),
                  loc);
              init = InsertAt(init, {index, 5},
                  mlir::LLVM::ConstantOp::create(rewriter_, loc, i32,
                      functor && functor->secondary
                          ? static_cast<std::int32_t>(*functor->secondary)
                          : -1),
                  loc);
              init = InsertAt(init, {index, 6},
                  mlir::LLVM::ConstantOp::create(
                      rewriter_, loc, i64, functor ? functor->value : 0),
                  loc);
              if (fields[i]) {
                init = InsertAt(init, {index, 7},
                    mlir::LLVM::AddressOfOp::create(rewriter_, loc, fields[i]),
                    loc);
              }
            }
            return init;
          });
      if (layout && layout->kind == TermLayout::Kind::Cells) {
        for (auto [i, functor] : llvm::enumerate(layout->functors)) {
          if (functor.arity == 0) {
            constants.push_back(i);
          } else if (functor.secondary) {
            byTag[functor.tag] = kSharedTag;
            shared.resize(*functor.secondary + 1);
            shared[*functor.secondary] = i;
          } else {
            byTag[functor.tag] = i;
          }
        }
      }
    }
    if (functorTable) {
      AppendField(init, position,
          mlir::LLVM::AddressOfOp::create(rewriter_, loc, functorTable), loc);
    } else {
      ++position;
    }
    for (auto [i, value] : llvm::enumerate(byTag)) {
      init = mlir::LLVM::InsertValueOp::create(rewriter_, loc, init,
          mlir::LLVM::ConstantOp::create(rewriter_, loc, i16,
              rewriter_.getI16IntegerAttr(static_cast<std::int16_t>(value))),
          llvm::SmallVector<std::int64_t>{9, static_cast<std::int64_t>(i)});
    }
    position = 10;
    if (!constants.empty()) {
      AppendField(init, position,
          mlir::LLVM::AddressOfOp::create(
              rewriter_, loc, I16Table(constants, loc)),
          loc);
    } else {
      ++position;
    }
    if (!shared.empty()) {
      AppendField(init, position,
          mlir::LLVM::AddressOfOp::create(
              rewriter_, loc, I16Table(shared, loc)),
          loc);
    }
    mlir::LLVM::ReturnOp::create(rewriter_, loc, init);
    rewriter_.eraseOp(op);
  }
  llvm::SmallVector<merk::TypeInfoOp> infos;
  module_.walk([&](merk::TypeInfoOp op) { infos.push_back(op); });
  for (merk::TypeInfoOp op : infos) {
    if (!module_.lookupSymbol<mlir::LLVM::GlobalOp>(
            "merk.type_ctor." + op.getConstructor().str())) {
      return op.emitOpError("has no merk.type_ctor");
    }
  }
  return llvm::success();
}

void Lowerer::LowerTypeInfoWord(merk::TypeInfoWordOp op) {
  mlir::Location loc{op.getLoc()};
  rewriter_.setInsertionPoint(op);
  auto ptr{HeapPointer()};
  mlir::Value address{mlir::LLVM::GEPOp::create(rewriter_, loc, ptr,
      rewriter_.getI8Type(), op->getOperand(0),
      llvm::ArrayRef<mlir::LLVM::GEPArg>{
          static_cast<std::int32_t>(8 * op.getWord() - 1)})};
  rewriter_.replaceOpWithNewOp<mlir::LLVM::LoadOp>(op, ptr, address, 8);
}

mlir::Value Lowerer::CallDescriptorEntry(
    mlir::Operation *op, std::int32_t offset, mlir::Type result) {
  mlir::Location loc{op->getLoc()};
  rewriter_.setInsertionPoint(op);
  merk::LiveOp live{LiveBefore(op)};
  auto ptr{mlir::LLVM::LLVMPointerType::get(op->getContext())};
  auto heap{HeapPointer()};
  auto i64{rewriter_.getI64Type()};
  mlir::Value info{op->getOperand(0)};
  // The descriptor: the type_info with tag 0, and a cell's first word with
  // tag 1.
  mlir::Value word{mlir::LLVM::PtrToIntOp::create(rewriter_, loc, i64, info)};
  mlir::Value isDescriptor{mlir::LLVM::ICmpOp::create(rewriter_, loc,
      mlir::LLVM::ICmpPredicate::eq,
      mlir::LLVM::AndOp::create(rewriter_, loc, word,
          mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, kTags - 1)),
      mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, 0))};
  mlir::Block *before{rewriter_.getInsertionBlock()};
  mlir::Block *join{rewriter_.splitBlock(before, rewriter_.getInsertionPoint())};
  mlir::Value descriptor{join->addArgument(heap, loc)};
  mlir::Block *cell{rewriter_.createBlock(join)};
  mlir::Value first{mlir::LLVM::LoadOp::create(rewriter_, loc, heap,
      mlir::LLVM::GEPOp::create(rewriter_, loc, heap, rewriter_.getI8Type(), info,
          llvm::ArrayRef<mlir::LLVM::GEPArg>{-1}),
      8)};
  mlir::LLVM::BrOp::create(rewriter_, loc, mlir::ValueRange{first}, join);
  rewriter_.setInsertionPointToEnd(before);
  mlir::LLVM::CondBrOp::create(rewriter_, loc, isDescriptor, join,
      mlir::ValueRange{info}, cell, mlir::ValueRange{});
  rewriter_.setInsertionPointToStart(join);
  mlir::Value entry{mlir::LLVM::LoadOp::create(rewriter_, loc, ptr,
      mlir::LLVM::GEPOp::create(rewriter_, loc, heap, rewriter_.getI8Type(),
          descriptor, llvm::ArrayRef<mlir::LLVM::GEPArg>{offset}),
      8)};
  mlir::Type wordType{WordPointerOrInteger(op->getContext())};
  auto type{mlir::LLVM::LLVMFunctionType::get(
      result, {heap, wordType, wordType})};
  auto call{mlir::LLVM::CallOp::create(rewriter_, loc, type,
      mlir::ValueRange{entry, info, op->getOperand(1), op->getOperand(2)})};
  call.setCConv(cconv_);
  AttachLive(live, call);
  return call.getResult();
}

llvm::LogicalResult Lowerer::LowerUnifyWord(merk::UnifyWordOp op) {
  if (device_) {
    return op.emitOpError("compares values of a type variable, which cannot "
                          "be done ")
        << DevicePlace(module_) << " yet";
  }
  // Past the header's word, the module's and the name's.
  mlir::Value result{CallDescriptorEntry(op, 24, rewriter_.getI1Type())};
  rewriter_.replaceOp(op, result);
  return llvm::success();
}

llvm::LogicalResult Lowerer::LowerCompareWord(merk::CompareWordOp op) {
  if (device_) {
    return op.emitOpError("compares values of a type variable, which cannot "
                          "be done ")
        << DevicePlace(module_) << " yet";
  }
  // Past the unify entry too.
  mlir::Value result{CallDescriptorEntry(op, 32, Convert(op.getType()))};
  rewriter_.replaceOp(op, result);
  return llvm::success();
}

void Lowerer::LowerStringCompare(merk::StringCompareOp op) {
  rewriter_.setInsertionPoint(op);
  auto ptr{mlir::LLVM::LLVMPointerType::get(op.getContext())};
  auto i32{rewriter_.getI32Type()};
  auto call{mlir::LLVM::CallOp::create(rewriter_, op.getLoc(),
      RuntimeFunc("strcmp", i32, {ptr, ptr}),
      mlir::ValueRange{ToC(op->getOperand(0), op.getLoc()),
          ToC(op->getOperand(1), op.getLoc())})};
  rewriter_.replaceOp(op, call.getResult());
}

void Lowerer::LowerCompareTypeInfo(merk::CompareTypeInfoOp op) {
  rewriter_.setInsertionPoint(op);
  auto ptr{HeapPointer()};
  auto i32{rewriter_.getI32Type()};
  auto call{mlir::LLVM::CallOp::create(rewriter_, op.getLoc(),
      RuntimeFunc("merk_compare_type_infos", i32, {ptr, ptr}),
      mlir::ValueRange{op->getOperand(0), op->getOperand(1)})};
  rewriter_.replaceOp(op, call.getResult());
}

void Lowerer::LowerStringEqual(merk::StringEqualOp op) {
  mlir::Location loc{op.getLoc()};
  rewriter_.setInsertionPoint(op);
  auto ptr{mlir::LLVM::LLVMPointerType::get(op.getContext())};
  auto i32{rewriter_.getI32Type()};
  auto call{mlir::LLVM::CallOp::create(rewriter_, loc,
      RuntimeFunc("strcmp", i32, {ptr, ptr}),
      mlir::ValueRange{ToC(op->getOperand(0), op.getLoc()),
          ToC(op->getOperand(1), op.getLoc())})};
  rewriter_.replaceOpWithNewOp<mlir::LLVM::ICmpOp>(op,
      mlir::LLVM::ICmpPredicate::eq, call.getResult(),
      mlir::LLVM::ConstantOp::create(rewriter_, loc, i32, 0));
}

// A foreign_proc's C function returns its only output, or else stores its
// outputs through pointers after its inputs. A send that moves its message
// calls the send's _moving function (merk.foreign_call, `moves`).
bool Lowerer::LowerOpenCall(merk::ForeignCallOp call) {
  llvm::StringRef name{call.getCallee()};
  if (device_ ||
      !llvm::is_contained(
          llvm::ArrayRef<llvm::StringRef>{"merk_open_deref", "merk_open_bind",
              "merk_open_new_var", "merk_open_box", "merk_open_unbox",
              "merk_open_trail_marks", "merk_open_trail_release",
              "merk_open_trail_mark"},
          name)) {
    return false;
  }
  mlir::Location loc{call.getLoc()};
  rewriter_.setInsertionPoint(call);
  llvm::SmallVector<mlir::Value> inputs;
  for (mlir::Value input : call.getInputs()) {
    inputs.push_back(LoweredValue(input, loc));
  }
  if (name == "merk_open_deref") {
    LowerOpenDeref(call, inputs[0]);
  } else if (name == "merk_open_bind") {
    LowerOpenBind(call, inputs[0], inputs[1]);
  } else if (name == "merk_open_trail_mark") {
    LowerTrailMark(call);
  } else if (name == "merk_open_trail_marks") {
    LowerTrailMarks(call);
  } else if (name == "merk_open_trail_release") {
    LowerTrailRelease(call, inputs[0]);
  } else if (name == "merk_open_unbox") {
    // A box's word, at its address: its tag is 0.
    auto i64{rewriter_.getI64Type()};
    mlir::Value bits{
        mlir::LLVM::LoadOp::create(rewriter_, loc, i64, inputs[0], 8)};
    rewriter_.replaceOp(call,
        mlir::LLVM::IntToPtrOp::create(rewriter_, loc, HeapPointer(), bits)
            .getResult());
  } else {
    LowerOpenCell(call, inputs.empty() ? mlir::Value{} : inputs[0]);
  }
  return true;
}

// merk_open_deref: the chain from a word, followed while it is a variable's
// reference, tag 7, to a bound one, until a value or an unbound variable,
// whose cell refers to itself. One step is inline, which is all of a chain
// of a variable bound to a value; the runtime follows a longer one. With no
// loop, the code has no loop check (AddLoopChecks).
void Lowerer::LowerOpenDeref(merk::ForeignCallOp call, mlir::Value word) {
  mlir::Location loc{call.getLoc()};
  auto i64{rewriter_.getI64Type()};
  auto heap{HeapPointer()};
  mlir::Block *before{call->getBlock()};
  mlir::Block *after{rewriter_.splitBlock(before, call->getIterator())};
  mlir::Value result{after->addArgument(heap, loc)};
  rewriter_.replaceAllUsesWith(call.getResult(0), result);
  rewriter_.eraseOp(call);
  mlir::Block *follow{rewriter_.createBlock(after)};
  mlir::Block *step{rewriter_.createBlock(after)};
  mlir::Block *slow{rewriter_.createBlock(after)};
  rewriter_.setInsertionPointToEnd(before);
  mlir::Value tag{mlir::LLVM::AndOp::create(rewriter_, loc,
      mlir::LLVM::PtrToIntOp::create(rewriter_, loc, i64, word),
      mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, kTags - 1))};
  mlir::Value variable{
      mlir::LLVM::ICmpOp::create(rewriter_, loc, mlir::LLVM::ICmpPredicate::eq,
          tag, mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, kTags - 1))};
  mlir::LLVM::CondBrOp::create(rewriter_, loc, variable, follow,
      mlir::ValueRange{}, after, mlir::ValueRange{word},
      std::make_pair(1u, 2000u));
  rewriter_.setInsertionPointToStart(follow);
  mlir::Value next{mlir::LLVM::LoadOp::create(rewriter_, loc, heap,
      mlir::LLVM::GEPOp::create(rewriter_, loc, heap, rewriter_.getI8Type(),
          word,
          llvm::ArrayRef<mlir::LLVM::GEPArg>{
              -static_cast<std::int32_t>(kTags - 1)}),
      8)};
  mlir::Value unbound{mlir::LLVM::ICmpOp::create(
      rewriter_, loc, mlir::LLVM::ICmpPredicate::eq, next, word)};
  mlir::LLVM::CondBrOp::create(rewriter_, loc, unbound, after,
      mlir::ValueRange{word}, step, mlir::ValueRange{});
  rewriter_.setInsertionPointToStart(step);
  mlir::Value nextTag{mlir::LLVM::AndOp::create(rewriter_, loc,
      mlir::LLVM::PtrToIntOp::create(rewriter_, loc, i64, next),
      mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, kTags - 1))};
  mlir::Value chained{mlir::LLVM::ICmpOp::create(rewriter_, loc,
      mlir::LLVM::ICmpPredicate::eq, nextTag,
      mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, kTags - 1))};
  mlir::LLVM::CondBrOp::create(rewriter_, loc, chained, slow,
      mlir::ValueRange{}, after, mlir::ValueRange{next},
      std::make_pair(1u, 2000u));
  rewriter_.setInsertionPointToStart(slow);
  // Heap pointers in and out, where C has words, as the ABI passes both
  // alike: an integer would be merged with the tag test's, and live past a
  // safepoint as one no stack map lists (CodeGen/open-construct.m at -O2,
  // collecting at every allocation).
  mlir::Value followed{mlir::LLVM::CallOp::create(rewriter_, loc,
      RuntimeFunc("merk_open_deref", heap, {heap}), mlir::ValueRange{next})
                           .getResult()};
  mlir::LLVM::BrOp::create(rewriter_, loc, mlir::ValueRange{followed}, after);
}

// merk_open_bind: the variable's cell is overwritten, and the runtime is
// called only to trail it, when an open choice point or try goal is live.
void Lowerer::LowerOpenBind(
    merk::ForeignCallOp call, mlir::Value variable, mlir::Value value) {
  mlir::Location loc{call.getLoc()};
  auto i64{rewriter_.getI64Type()};
  auto ptr{mlir::LLVM::LLVMPointerType::get(module_.getContext())};
  auto heap{HeapPointer()};
  mlir::Block *before{call->getBlock()};
  mlir::Block *after{rewriter_.splitBlock(before, call->getIterator())};
  rewriter_.eraseOp(call);
  mlir::Block *check{rewriter_.createBlock(after)};
  mlir::Block *store{rewriter_.createBlock(after)};
  mlir::Block *slow{rewriter_.createBlock(after)};
  rewriter_.setInsertionPointToEnd(before);
  mlir::Value trail{mlir::LLVM::LoadOp::create(rewriter_, loc, ptr,
      mlir::LLVM::CallOp::create(
          rewriter_, loc, TrailAddressFunc(), mlir::ValueRange{})
          .getResult(),
      8)};
  mlir::Value none{
      mlir::LLVM::ICmpOp::create(rewriter_, loc, mlir::LLVM::ICmpPredicate::eq,
          trail, mlir::LLVM::ZeroOp::create(rewriter_, loc, ptr))};
  mlir::LLVM::CondBrOp::create(rewriter_, loc, none, store, mlir::ValueRange{},
      check, mlir::ValueRange{});
  rewriter_.setInsertionPointToStart(check);
  mlir::Value live{mlir::LLVM::LoadOp::create(rewriter_, loc, i64,
      mlir::LLVM::GEPOp::create(rewriter_, loc, ptr, rewriter_.getI8Type(),
          trail, llvm::ArrayRef<mlir::LLVM::GEPArg>{kTrailLiveOffset}),
      8)};
  mlir::Value untrailed{
      mlir::LLVM::ICmpOp::create(rewriter_, loc, mlir::LLVM::ICmpPredicate::eq,
          live, mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, 0))};
  mlir::LLVM::CondBrOp::create(rewriter_, loc, untrailed, store,
      mlir::ValueRange{}, slow, mlir::ValueRange{});
  rewriter_.setInsertionPointToStart(store);
  mlir::LLVM::StoreOp::create(rewriter_, loc, value,
      mlir::LLVM::GEPOp::create(rewriter_, loc, heap, rewriter_.getI8Type(),
          variable,
          llvm::ArrayRef<mlir::LLVM::GEPArg>{
              -static_cast<std::int32_t>(kTags - 1)}),
      8);
  mlir::LLVM::BrOp::create(rewriter_, loc, mlir::ValueRange{}, after);
  rewriter_.setInsertionPointToStart(slow);
  auto void_{mlir::LLVM::LLVMVoidType::get(module_.getContext())};
  // Heap pointers, as merk_open_deref's (LowerOpenDeref).
  mlir::LLVM::CallOp::create(rewriter_, loc,
      RuntimeFunc("merk_open_bind", void_, {heap, heap}),
      mlir::ValueRange{variable, value});
  mlir::LLVM::BrOp::create(rewriter_, loc, mlir::ValueRange{}, after);
}

// merk_open_trail_marks: the live marks, 0 if the thread has no trail.
void Lowerer::LowerTrailMarks(merk::ForeignCallOp call) {
  mlir::Location loc{call.getLoc()};
  auto i64{rewriter_.getI64Type()};
  auto ptr{mlir::LLVM::LLVMPointerType::get(module_.getContext())};
  mlir::Block *before{call->getBlock()};
  mlir::Block *after{rewriter_.splitBlock(before, call->getIterator())};
  mlir::Value result{after->addArgument(i64, loc)};
  rewriter_.replaceAllUsesWith(call.getResult(0), result);
  rewriter_.eraseOp(call);
  mlir::Block *some{rewriter_.createBlock(after)};
  rewriter_.setInsertionPointToEnd(before);
  mlir::Value trail{mlir::LLVM::LoadOp::create(rewriter_, loc, ptr,
      mlir::LLVM::CallOp::create(
          rewriter_, loc, TrailAddressFunc(), mlir::ValueRange{})
          .getResult(),
      8)};
  mlir::Value none{
      mlir::LLVM::ICmpOp::create(rewriter_, loc, mlir::LLVM::ICmpPredicate::eq,
          trail, mlir::LLVM::ZeroOp::create(rewriter_, loc, ptr))};
  mlir::LLVM::CondBrOp::create(rewriter_, loc, none, after,
      mlir::ValueRange{mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, 0)},
      some, mlir::ValueRange{});
  rewriter_.setInsertionPointToStart(some);
  mlir::Value live{mlir::LLVM::LoadOp::create(rewriter_, loc, i64,
      mlir::LLVM::GEPOp::create(rewriter_, loc, ptr, rewriter_.getI8Type(),
          trail, llvm::ArrayRef<mlir::LLVM::GEPArg>{kTrailLiveOffset}),
      8)};
  mlir::LLVM::BrOp::create(rewriter_, loc, mlir::ValueRange{live}, after);
}

// merk_open_trail_mark: the trail's top in the next mark, which is the
// result; the runtime makes the trail or grows the marks when there is no
// room.
void Lowerer::LowerTrailMark(merk::ForeignCallOp call) {
  mlir::Location loc{call.getLoc()};
  auto i64{rewriter_.getI64Type()};
  auto ptr{mlir::LLVM::LLVMPointerType::get(module_.getContext())};
  auto i8{rewriter_.getI8Type()};
  mlir::Block *before{call->getBlock()};
  mlir::Block *after{rewriter_.splitBlock(before, call->getIterator())};
  mlir::Value result{after->addArgument(i64, loc)};
  rewriter_.replaceAllUsesWith(call.getResult(0), result);
  rewriter_.eraseOp(call);
  mlir::Block *check{rewriter_.createBlock(after)};
  mlir::Block *fast{rewriter_.createBlock(after)};
  mlir::Block *slow{rewriter_.createBlock(after)};
  rewriter_.setInsertionPointToEnd(before);
  mlir::Value trail{mlir::LLVM::LoadOp::create(rewriter_, loc, ptr,
      mlir::LLVM::CallOp::create(
          rewriter_, loc, TrailAddressFunc(), mlir::ValueRange{})
          .getResult(),
      8)};
  mlir::Value none{
      mlir::LLVM::ICmpOp::create(rewriter_, loc, mlir::LLVM::ICmpPredicate::eq,
          trail, mlir::LLVM::ZeroOp::create(rewriter_, loc, ptr))};
  mlir::LLVM::CondBrOp::create(rewriter_, loc, none, slow, mlir::ValueRange{},
      check, mlir::ValueRange{}, std::make_pair(1u, 2000u));
  rewriter_.setInsertionPointToStart(check);
  mlir::Value liveAddress{mlir::LLVM::GEPOp::create(rewriter_, loc, ptr, i8,
      trail, llvm::ArrayRef<mlir::LLVM::GEPArg>{kTrailLiveOffset})};
  mlir::Value live{
      mlir::LLVM::LoadOp::create(rewriter_, loc, i64, liveAddress, 8)};
  mlir::Value capacity{mlir::LLVM::LoadOp::create(rewriter_, loc, i64,
      mlir::LLVM::GEPOp::create(rewriter_, loc, ptr, i8, trail,
          llvm::ArrayRef<mlir::LLVM::GEPArg>{kTrailMarkCapacityOffset}),
      8)};
  mlir::Value full{mlir::LLVM::ICmpOp::create(
      rewriter_, loc, mlir::LLVM::ICmpPredicate::eq, live, capacity)};
  mlir::LLVM::CondBrOp::create(rewriter_, loc, full, slow, mlir::ValueRange{},
      fast, mlir::ValueRange{}, std::make_pair(1u, 2000u));
  rewriter_.setInsertionPointToStart(fast);
  mlir::Value marks{mlir::LLVM::LoadOp::create(rewriter_, loc, ptr,
      mlir::LLVM::GEPOp::create(rewriter_, loc, ptr, i8, trail,
          llvm::ArrayRef<mlir::LLVM::GEPArg>{kTrailMarksOffset}),
      8)};
  mlir::Value top{mlir::LLVM::LoadOp::create(rewriter_, loc, i64,
      mlir::LLVM::GEPOp::create(rewriter_, loc, ptr, i8, trail,
          llvm::ArrayRef<mlir::LLVM::GEPArg>{kTrailTopOffset}),
      8)};
  mlir::LLVM::StoreOp::create(rewriter_, loc, top,
      mlir::LLVM::GEPOp::create(rewriter_, loc, ptr, i64, marks,
          llvm::ArrayRef<mlir::LLVM::GEPArg>{live}),
      8);
  mlir::LLVM::StoreOp::create(rewriter_, loc,
      mlir::LLVM::AddOp::create(rewriter_, loc, live,
          mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, 1)),
      liveAddress, 8);
  mlir::LLVM::BrOp::create(rewriter_, loc, mlir::ValueRange{live}, after);
  rewriter_.setInsertionPointToStart(slow);
  mlir::Value made{mlir::LLVM::CallOp::create(rewriter_, loc,
      RuntimeFunc("merk_open_trail_mark", i64, {}), mlir::ValueRange{})
                       .getResult()};
  mlir::LLVM::BrOp::create(rewriter_, loc, mlir::ValueRange{made}, after);
}

// merk_open_trail_release: the marks from `mark` on are gone, and the trail
// is emptied with the last; nothing if fewer are live.
void Lowerer::LowerTrailRelease(merk::ForeignCallOp call, mlir::Value mark) {
  mlir::Location loc{call.getLoc()};
  auto i64{rewriter_.getI64Type()};
  auto ptr{mlir::LLVM::LLVMPointerType::get(module_.getContext())};
  mlir::Block *before{call->getBlock()};
  mlir::Block *after{rewriter_.splitBlock(before, call->getIterator())};
  rewriter_.eraseOp(call);
  mlir::Block *check{rewriter_.createBlock(after)};
  mlir::Block *release{rewriter_.createBlock(after)};
  mlir::Block *empty{rewriter_.createBlock(after)};
  rewriter_.setInsertionPointToEnd(before);
  mlir::Value trail{mlir::LLVM::LoadOp::create(rewriter_, loc, ptr,
      mlir::LLVM::CallOp::create(
          rewriter_, loc, TrailAddressFunc(), mlir::ValueRange{})
          .getResult(),
      8)};
  mlir::Value none{
      mlir::LLVM::ICmpOp::create(rewriter_, loc, mlir::LLVM::ICmpPredicate::eq,
          trail, mlir::LLVM::ZeroOp::create(rewriter_, loc, ptr))};
  mlir::LLVM::CondBrOp::create(rewriter_, loc, none, after, mlir::ValueRange{},
      check, mlir::ValueRange{});
  rewriter_.setInsertionPointToStart(check);
  mlir::Value liveAddress{
      mlir::LLVM::GEPOp::create(rewriter_, loc, ptr, rewriter_.getI8Type(),
          trail, llvm::ArrayRef<mlir::LLVM::GEPArg>{kTrailLiveOffset})};
  mlir::Value live{
      mlir::LLVM::LoadOp::create(rewriter_, loc, i64, liveAddress, 8)};
  mlir::Value more{mlir::LLVM::ICmpOp::create(
      rewriter_, loc, mlir::LLVM::ICmpPredicate::ugt, live, mark)};
  mlir::LLVM::CondBrOp::create(rewriter_, loc, more, release,
      mlir::ValueRange{}, after, mlir::ValueRange{});
  rewriter_.setInsertionPointToStart(release);
  mlir::LLVM::StoreOp::create(rewriter_, loc, mark, liveAddress, 8);
  mlir::Value last{
      mlir::LLVM::ICmpOp::create(rewriter_, loc, mlir::LLVM::ICmpPredicate::eq,
          mark, mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, 0))};
  mlir::LLVM::CondBrOp::create(rewriter_, loc, last, empty, mlir::ValueRange{},
      after, mlir::ValueRange{});
  rewriter_.setInsertionPointToStart(empty);
  mlir::LLVM::StoreOp::create(rewriter_, loc,
      mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, 0),
      mlir::LLVM::GEPOp::create(rewriter_, loc, ptr, rewriter_.getI8Type(),
          trail, llvm::ArrayRef<mlir::LLVM::GEPArg>{kTrailTopOffset}),
      8);
  mlir::LLVM::BrOp::create(rewriter_, loc, mlir::ValueRange{}, after);
}

// merk_open_new_var and merk_open_box: a one-word cell from the thread's
// heap, as an allocation's fast path, which refers to itself, tagged 7, or
// holds the word. The runtime makes it when the chunk is full; its own
// allocations never collect, so neither call is a safepoint.
void Lowerer::LowerOpenCell(merk::ForeignCallOp call, mlir::Value word) {
  mlir::Location loc{call.getLoc()};
  auto i64{rewriter_.getI64Type()};
  auto ptr{mlir::LLVM::LLVMPointerType::get(module_.getContext())};
  auto heap{HeapPointer()};
  std::string name{call.getCallee().str()};
  mlir::Block *before{call->getBlock()};
  mlir::Block *after{rewriter_.splitBlock(before, call->getIterator())};
  mlir::Value result{after->addArgument(heap, loc)};
  rewriter_.replaceAllUsesWith(call.getResult(0), result);
  rewriter_.eraseOp(call);
  mlir::Block *fast{rewriter_.createBlock(after)};
  mlir::Block *slow{rewriter_.createBlock(after)};
  rewriter_.setInsertionPointToEnd(before);
  auto heapType{
      mlir::LLVM::LLVMStructType::getLiteral(module_.getContext(), {ptr, ptr})};
  mlir::Value state{mlir::LLVM::CallOp::create(
      rewriter_, loc, HeapAddressFunc(), mlir::ValueRange{})
                        .getResult()};
  mlir::Value next{mlir::LLVM::LoadOp::create(rewriter_, loc, heap, state, 8)};
  mlir::Value end{mlir::LLVM::GEPOp::create(rewriter_, loc, heap,
      rewriter_.getI8Type(), next, llvm::ArrayRef<mlir::LLVM::GEPArg>{8})};
  mlir::Value limit{mlir::LLVM::LoadOp::create(rewriter_, loc, heap,
      mlir::LLVM::GEPOp::create(rewriter_, loc, ptr, heapType, state,
          llvm::ArrayRef<mlir::LLVM::GEPArg>{0, 1}),
      8)};
  mlir::Value fits{mlir::LLVM::ICmpOp::create(
      rewriter_, loc, mlir::LLVM::ICmpPredicate::ule, end, limit)};
  mlir::LLVM::CondBrOp::create(rewriter_, loc, fits, fast, mlir::ValueRange{},
      slow, mlir::ValueRange{}, std::make_pair(2000u, 1u));
  rewriter_.setInsertionPointToStart(fast);
  mlir::LLVM::StoreOp::create(rewriter_, loc, end, state, 8);
  mlir::Value cell{next};
  if (!word) {
    cell = mlir::LLVM::GEPOp::create(rewriter_, loc, heap,
        rewriter_.getI8Type(), next,
        llvm::ArrayRef<mlir::LLVM::GEPArg>{
            static_cast<std::int32_t>(kTags - 1)});
    word = cell;
  }
  mlir::LLVM::StoreOp::create(rewriter_, loc, word, next, 8);
  mlir::LLVM::BrOp::create(rewriter_, loc, mlir::ValueRange{cell}, after);
  rewriter_.setInsertionPointToStart(slow);
  // Heap pointers, as merk_open_deref's (LowerOpenDeref).
  llvm::SmallVector<mlir::Type> types;
  llvm::SmallVector<mlir::Value> arguments;
  if (name == "merk_open_box") {
    types.push_back(heap);
    arguments.push_back(word);
  }
  mlir::Value made{mlir::LLVM::CallOp::create(
      rewriter_, loc, RuntimeFunc(name, heap, types), arguments)
                       .getResult()};
  mlir::LLVM::BrOp::create(rewriter_, loc, mlir::ValueRange{made}, after);
}

void Lowerer::LowerForeignCall(merk::ForeignCallOp call) {
  if (LowerOpenCall(call)) {
    return;
  }
  mlir::MLIRContext *context{call.getContext()};
  mlir::Location loc{call.getLoc()};
  llvm::SmallVector<mlir::Type> outputs{Convert(call.getOutputs().getTypes())};
  // The success flag of one that can fail is C's int, which it returns.
  bool canFail{call.getCanFail()};
  if (canFail) {
    outputs.erase(outputs.begin());
  }
  bool byPointer{canFail ? !outputs.empty() : outputs.size() > 1};
  mlir::Type flagType{rewriter_.getI32Type()};
  auto pointer{mlir::LLVM::LLVMPointerType::get(context)};
  std::string callee{call.getCallee().str()};
  if (call.getMoves()) {
    callee += "_moving";
  }
  mlir::LLVM::LLVMFuncOp &func{funcs_[callee]};
  // C's MR_Word is an integer, so a word crosses as one.
  const llvm::SmallVector<bool> &wordInputs{foreignWords_[call]};
  auto i64{rewriter_.getI64Type()};
  bool wordOutput{!canFail && !byPointer && outputs.size() == 1 &&
      mlir::isa<merk::WordType>(call.getOutputs().back().getType())};
  if (!func) {
    llvm::SmallVector<mlir::Type> inputs;
    for (auto [i, input] : llvm::enumerate(Convert(call.getInputs().getTypes()))) {
      inputs.push_back(wordInputs[i] ? mlir::Type{i64} : CType(input));
    }
    if (byPointer) {
      inputs.append(outputs.size(), pointer);
    }
    mlir::Type result{canFail   ? flagType
            : wordOutput          ? mlir::Type{i64}
            : outputs.size() == 1 ? CType(outputs.front())
                                  : mlir::LLVM::LLVMVoidType::get(context)};
    mlir::OpBuilder::InsertionGuard guard{rewriter_};
    rewriter_.setInsertionPointToEnd(module_.getBody());
    func = mlir::LLVM::LLVMFuncOp::create(rewriter_, loc, callee,
        mlir::LLVM::LLVMFunctionType::get(result, inputs));
  }
  rewriter_.setInsertionPoint(call);
  llvm::SmallVector<mlir::Value> arguments;
  for (auto [i, input] : llvm::enumerate(call.getInputs())) {
    arguments.push_back(
        wordInputs[i] ? ToBits(input, loc) : ToC(input, loc));
  }
  llvm::SmallVector<mlir::Value> slots;
  if (byPointer) {
    for (mlir::Type type : outputs) {
      slots.push_back(Alloca(call, type, loc));
    }
    arguments.append(slots);
  }
  rewriter_.setInsertionPoint(call);
  auto llvmCall{mlir::LLVM::CallOp::create(rewriter_, loc, func, arguments)};
  llvm::SmallVector<mlir::Value> values;
  if (canFail) {
    values.push_back(mlir::LLVM::ICmpOp::create(rewriter_, loc,
        mlir::LLVM::ICmpPredicate::ne, llvmCall.getResult(),
        mlir::LLVM::ConstantOp::create(rewriter_, loc, flagType,
            rewriter_.getI32IntegerAttr(0))));
  } else if (!byPointer) {
    if (wordOutput && !device_) {
      mlir::Value heap{mlir::LLVM::IntToPtrOp::create(
          rewriter_, loc, outputs.front(), llvmCall.getResult())};
      rewriter_.replaceOp(call, heap);
      return;
    }
    // A heap pointer cannot be cast into its address space at run time.
    if (!outputs.empty() && outputs.front() != CType(outputs.front())) {
      mlir::Value bits{mlir::LLVM::PtrToIntOp::create(rewriter_, loc,
          rewriter_.getI64Type(), llvmCall.getResult())};
      mlir::Value heap{mlir::LLVM::IntToPtrOp::create(
          rewriter_, loc, outputs.front(), bits)};
      rewriter_.replaceOp(call, heap);
      return;
    }
    rewriter_.replaceOp(call, llvmCall.getResults());
    return;
  }
  for (auto [slot, type] : llvm::zip(slots, outputs)) {
    values.push_back(mlir::LLVM::LoadOp::create(rewriter_, loc, type, slot));
  }
  rewriter_.replaceOp(call, values);
}

// merk_main, a C function that calls the main procedure.
mlir::LLVM::GlobalOp Lowerer::StringGlobal(llvm::StringRef value, mlir::Location loc) {
  // A string is a constant global of its bytes and a NUL.
  mlir::LLVM::GlobalOp &global{strings_[value]};
  if (!global) {
    mlir::OpBuilder::InsertionGuard guard{rewriter_};
    rewriter_.setInsertionPointToStart(module_.getBody());
    std::string bytes{value};
    bytes.push_back('\0');
    auto type{mlir::LLVM::LLVMArrayType::get(
        rewriter_.getI8Type(), bytes.size())};
    global = mlir::LLVM::GlobalOp::create(rewriter_, loc, type,
        /*isConstant=*/true, mlir::LLVM::Linkage::Private,
        "merk.str." + std::to_string(strings_.size() - 1),
        rewriter_.getStringAttr(bytes));
    global.setUnnamedAddr(mlir::LLVM::UnnamedAddr::Global);
    if (kernels_) {
      global.setSection(kStaticSection);
    }
  }
  return global;
}

mlir::Value Lowerer::Result(mlir::Location loc, mlir::Type type,
    std::optional<bool> flag, mlir::ValueRange outputs) {
  if (!flag && outputs.size() == 1) {
    return outputs.front();
  }
  if (flag && outputs.empty()) {
    return mlir::LLVM::ConstantOp::create(rewriter_, loc,
        rewriter_.getI1Type(), rewriter_.getBoolAttr(*flag));
  }
  mlir::Value result{mlir::LLVM::UndefOp::create(rewriter_, loc, type)};
  int64_t i{0};
  if (flag) {
    mlir::Value value{mlir::LLVM::ConstantOp::create(rewriter_, loc,
        rewriter_.getI1Type(), rewriter_.getBoolAttr(*flag))};
    result = mlir::LLVM::InsertValueOp::create(
        rewriter_, loc, result, value, llvm::ArrayRef<int64_t>{i++});
  }
  for (mlir::Value output : outputs) {
    result = mlir::LLVM::InsertValueOp::create(
        rewriter_, loc, result, output, llvm::ArrayRef<int64_t>{i++});
  }
  return result;
}

mlir::Value Lowerer::Call(merk::CallOp call, bool *tail) {
  rewriter_.setInsertionPoint(call);
  llvm::SmallVector<mlir::Value> arguments{call.getInputs()};
  return CallCode(call, funcs_.lookup(call.getCallee()), nullptr, nullptr,
      arguments, CanFail(call.getCallee()), InMemory(call.getCallee()), tail);
}

mlir::Value Lowerer::CallMethod(merk::CallMethodOp call, bool *tail) {
  mlir::Location loc{call.getLoc()};
  rewriter_.setInsertionPoint(call);
  mlir::MLIRContext *context{call.getContext()};
  auto ptr{mlir::LLVM::LLVMPointerType::get(context)};
  // The table is the cell's first word; its first word is its shape.
  mlir::Value info{call->getOperand(0)};
  mlir::Value table{mlir::LLVM::LoadOp::create(rewriter_, loc, ptr, info, 8)};
  mlir::Value slot{mlir::LLVM::GEPOp::create(rewriter_, loc, ptr,
      rewriter_.getI8Type(), table,
      llvm::ArrayRef<mlir::LLVM::GEPArg>{
          static_cast<std::int32_t>(8 * (1 + call.getMethod()))})};
  mlir::Value code{mlir::LLVM::LoadOp::create(rewriter_, loc, ptr, slot, 8)};
  return CallPointer(call, code, info, call.getInputs(),
      codegen::CanFail(call.getDeterminism()), tail);
}

mlir::Value Lowerer::CallClosure(merk::CallClosureOp call, bool *tail) {
  mlir::Location loc{call.getLoc()};
  rewriter_.setInsertionPoint(call);
  auto ptr{mlir::LLVM::LLVMPointerType::get(call.getContext())};
  // The entry's code is the cell's first word.
  mlir::Value closure{call->getOperand(0)};
  mlir::Value code{mlir::LLVM::LoadOp::create(rewriter_, loc, ptr, closure, 8)};
  return CallPointer(call, code, closure, call.getInputs(),
      codegen::CanFail(call.getDeterminism()), tail);
}

// A continuation takes its environment, then the solution's values, and
// returns whether to stop, as a semidet procedure's success. The operands
// are taken by place, as those that are the procedure's arguments are
// pointers already.
mlir::Value Lowerer::CallCont(merk::CallContOp call, bool *tail) {
  rewriter_.setInsertionPoint(call);
  return CallPointer(call, call->getOperand(0), call->getOperand(1),
      call->getOperands().drop_front(2), true, tail);
}

void Lowerer::LowerContRef(merk::ContRefOp op) {
  rewriter_.setInsertionPoint(op);
  mlir::LLVM::LLVMFuncOp func{funcs_.lookup(op.getCallee())};
  rewriter_.replaceOpWithNewOp<mlir::LLVM::AddressOfOp>(op, func);
}

// An environment is a struct of its layout in the frame's allocas.
mlir::LLVM::LLVMStructType Lowerer::EnvType(mlir::ArrayAttr layout) {
  llvm::SmallVector<mlir::Type> types;
  for (mlir::Attribute type : layout) {
    types.push_back(Convert(mlir::cast<mlir::TypeAttr>(type).getValue()));
  }
  return mlir::LLVM::LLVMStructType::getLiteral(module_.getContext(), types);
}

void Lowerer::LowerEnvNew(merk::EnvNewOp op) {
  mlir::Location loc{op.getLoc()};
  auto type{EnvType(op.getLayout())};
  mlir::Value env{Alloca(op, type, loc)};
  rewriter_.setInsertionPoint(op);
  for (auto [i, value] : llvm::enumerate(op.getValues())) {
    mlir::LLVM::StoreOp::create(
        rewriter_, loc, value, OutputAddress(env, type, i, loc));
  }
  // A collection finds the slots of a live environment, and null says that
  // merk.env_set has not filled one yet.
  for (unsigned i = op.getValues().size(); i < type.getBody().size(); ++i) {
    auto pointer{mlir::dyn_cast<mlir::LLVM::LLVMPointerType>(type.getBody()[i])};
    if (pointer && pointer.getAddressSpace() == kHeapAddressSpace) {
      mlir::LLVM::StoreOp::create(rewriter_, loc,
          mlir::LLVM::ZeroOp::create(rewriter_, loc, pointer),
          OutputAddress(env, type, i, loc));
    }
  }
  rewriter_.replaceOp(op, env);
}

void Lowerer::LowerEnvGet(merk::EnvGetOp op) {
  mlir::Location loc{op.getLoc()};
  rewriter_.setInsertionPoint(op);
  auto type{EnvType(op.getLayout())};
  rewriter_.replaceOpWithNewOp<mlir::LLVM::LoadOp>(op,
      type.getBody()[op.getIndex()],
      OutputAddress(op->getOperand(0), type, op.getIndex(), loc));
}

void Lowerer::LowerEnvSet(merk::EnvSetOp op) {
  mlir::Location loc{op.getLoc()};
  rewriter_.setInsertionPoint(op);
  auto type{EnvType(op.getLayout())};
  rewriter_.replaceOpWithNewOp<mlir::LLVM::StoreOp>(op, op.getValue(),
      OutputAddress(op->getOperand(0), type, op.getIndex(), loc));
}

static bool IsNarrowInteger(mlir::Type type) {
  auto integer{mlir::dyn_cast<mlir::IntegerType>(type)};
  return integer && integer.getWidth() < 64;
}

// A narrow integer's or float's, which a field holds as its whole word,
// zero-extended from its bits.
static bool IsNarrow(mlir::Type type) {
  auto real{mlir::dyn_cast<mlir::FloatType>(type)};
  return IsNarrowInteger(type) || (real && real.getWidth() < 64);
}

// A narrow value of the type from the word a field holds it in.
static mlir::Value FromFieldWord(mlir::OpBuilder &builder, mlir::Location loc,
    mlir::Type type, mlir::Value word) {
  auto real{mlir::dyn_cast<mlir::FloatType>(type)};
  if (!real) {
    return mlir::LLVM::TruncOp::create(builder, loc, type, word);
  }
  mlir::Value bits{mlir::LLVM::TruncOp::create(
      builder, loc, builder.getIntegerType(real.getWidth()), word)};
  return mlir::LLVM::BitcastOp::create(builder, loc, type, bits);
}

// Fills a hole, as merk.construct would have stored the value there. The
// store is into a cell just made, which a collection may have moved since:
// the hole's address is derived from the cell's pointer, here, after any
// safepoint.
void Lowerer::LowerRefStore(merk::RefStoreOp op) {
  mlir::Location loc{op.getLoc()};
  rewriter_.setInsertionPoint(op);
  mlir::Value value{LoweredValue(op->getOperand(0), loc)};
  if (IsNarrow(value.getType())) {
    value = ToBits(value, loc);
  }
  mlir::Value cell{LoweredValue(op->getOperand(1), loc)};
  mlir::Value address{mlir::LLVM::GEPOp::create(rewriter_, loc, cell.getType(),
      rewriter_.getI8Type(), cell, mlir::ValueRange{op->getOperand(2)})};
  mlir::LLVM::StoreOp::create(rewriter_, loc, value, address, 8);
  rewriter_.eraseOp(op);
}

merk::LiveOp Lowerer::LiveBefore(mlir::Operation *op) {
  for (mlir::Operation *before{op->getPrevNode()}; before;
      before = before->getPrevNode()) {
    if (auto live{mlir::dyn_cast<merk::LiveOp>(before)}) {
      return live;
    }
    if (!mlir::isa_and_present<mlir::LLVM::LLVMDialect, mrt::MrtDialect>(
            before->getDialect()) &&
        !mlir::isa<mlir::UnrealizedConversionCastOp>(before)) {
      break;
    }
  }
  return nullptr;
}

void Lowerer::AttachLive(merk::LiveOp live, mlir::LLVM::CallOp call) {
  if (!live) {
    return;
  }
  mlir::OpBuilder::InsertionGuard guard{rewriter_};
  rewriter_.setInsertionPoint(call);
  mlir::Location loc{call.getLoc()};
  llvm::SmallVector<mlir::Value> bundle;
  if (live->hasAttr("in_region")) {
    bundle.push_back(mlir::LLVM::ConstantOp::create(
        rewriter_, loc, rewriter_.getI64Type(), kInRegion));
  }
  auto counts{live->getAttrOfType<mlir::ArrayAttr>("info_counts")};
  std::size_t position{0};
  for (auto [k, attr] : llvm::enumerate(live.getTypes())) {
    mlir::Value value{live.getValues()[position++]};
    std::int64_t count{
        counts ? mlir::cast<mlir::IntegerAttr>(counts[k]).getInt() : 0};
    mlir::OperandRange infos{live.getValues().slice(position, count)};
    position += count;
    mlir::Type type{mlir::cast<mlir::TypeAttr>(attr).getValue()};
    if (!mlir::isa<mlir::TupleType>(type) &&
        !mlir::isa<mlir::LLVM::LLVMPointerType>(Convert(value.getType()))) {
      continue;
    }
    // An index in this module's table of root types (EmitRootTable), with
    // the number of the root's type_infos, which follow it, above it.
    std::int64_t index{
        liveTypes_.try_emplace(type, liveTypes_.size()).first->second};
    listedTypes_.insert(type);
    bundle.push_back(mlir::LLVM::ConstantOp::create(rewriter_, loc,
        rewriter_.getI64Type(), index | (count << 32)));
    bundle.push_back(LoweredValue(value, loc));
    for (mlir::Value info : infos) {
      bundle.push_back(LoweredValue(info, loc));
    }
  }
  call.getOpBundleOperandsMutable().join().append(bundle);
  call.setOpBundleSizes({static_cast<std::int32_t>(bundle.size())});
  call.setOpBundleTagsAttr(
      rewriter_.getArrayAttr({rewriter_.getStringAttr("deopt")}));
  rewriter_.eraseOp(live);
}

mlir::Value Lowerer::CallPointer(mlir::Operation *call, mlir::Value code,
    mlir::Value first, mlir::ValueRange rest, bool canFail, bool *tail) {
  mlir::MLIRContext *context{call->getContext()};
  auto ptr{mlir::LLVM::LLVMPointerType::get(context)};
  bool inMemory{InMemory(call->getResultTypes(), canFail)};
  llvm::SmallVector<mlir::Value> arguments{first};
  arguments.append(rest.begin(), rest.end());
  llvm::SmallVector<mlir::Type> inputs;
  if (inMemory) {
    inputs.push_back(ptr);
  }
  inputs.push_back(Convert(first.getType()));
  llvm::SmallVector<mlir::Type> converted{Convert(rest.getTypes())};
  inputs.append(converted.begin(), converted.end());
  auto funcType{mlir::LLVM::LLVMFunctionType::get(
      inMemory ? ResultType(context, {}, canFail)
               : ResultType(context, call->getResultTypes(), canFail),
      inputs)};
  return CallCode(call, nullptr, code, funcType, arguments, canFail, inMemory, tail);
}

mlir::Value Lowerer::CallCode(mlir::Operation *call, mlir::LLVM::LLVMFuncOp func,
    mlir::Value pointer, mlir::LLVM::LLVMFunctionType funcType,
    llvm::SmallVector<mlir::Value> arguments, bool canFail, bool inMemory,
    bool *tail) {
  mlir::Location loc{call->getLoc()};
  // A call in tail position, whose solution is the procedure's, is a
  // tail call (design document, "Calling convention").
  llvm::SmallVector<mlir::Operation *> between;
  merk::SucceedOp succeed{TailSucceed(call, between)};
  auto caller{call->getParentOfType<mlir::LLVM::LLVMFuncOp>()};
  // Only where failing returns from the procedure: in a disjunction's
  // branch, it goes to the next branch. A call passing an environment in
  // the caller's frame needs the frame after the call. Without the tail
  // calling convention, as on an AMD GPU, LLVM takes a musttail call only
  // between procedures of the same type. A direct call of a procedure of
  // another type is marked, and returns its results as a tail call does;
  // UnifyTailCallTypes gives the procedures that such calls join one type
  // and makes the calls musttail. Any other is an ordinary call, which uses
  // the stack.
  bool inTailPosition{succeed && CanFail(caller.getSymName()) == canFail &&
      fail_ == topFail_ &&
      llvm::none_of(call->getOperands(), [](mlir::Value operand) {
        if (auto cast{operand.getDefiningOp<mlir::LLVM::AddrSpaceCastOp>()}) {
          operand = cast.getArg();
        }
        return operand.getDefiningOp<merk::EnvNewOp>() ||
            operand.getDefiningOp<mlir::LLVM::AllocaOp>();
      })};
  bool sameType{cconv_ == mlir::LLVM::CConv::Tail ||
      caller.getFunctionType() == (func ? func.getFunctionType() : funcType)};
  bool mustTail{inTailPosition && sameType};
  bool isTail{inTailPosition && (sameType || func)};
  // A callee's outputs in memory are where the caller's go, for a tail
  // call, whose caller has the same outputs, and otherwise in a slot.
  mlir::Value outputs;
  auto outputsType{OutputsType(call->getResultTypes())};
  if (inMemory) {
    outputs = isTail ? caller.getArgument(0)
                     : Alloca(call, outputsType, loc);
    arguments.insert(arguments.begin(), outputs);
  }
  mlir::LLVM::CallOp llvmCall;
  if (func) {
    llvmCall = mlir::LLVM::CallOp::create(rewriter_, loc, func, arguments);
  } else {
    arguments.insert(arguments.begin(), pointer);
    llvmCall = mlir::LLVM::CallOp::create(rewriter_, loc, funcType, arguments);
  }
  llvmCall.setCConv(cconv_);
  AttachLive(LiveBefore(call), llvmCall);
  mlir::Value result{
      llvmCall.getNumResults() ? llvmCall.getResult() : mlir::Value{}};
  if (isTail) {
    if (mustTail) {
      llvmCall.setTailCallKind(mlir::LLVM::TailCallKind::MustTail);
    } else {
      llvmCall->setAttr(kTailOfOtherTypeAttrName, rewriter_.getUnitAttr());
    }
    rewriter_.setInsertionPoint(succeed);
    rewriter_.replaceOpWithNewOp<mlir::LLVM::ReturnOp>(
        succeed, result ? mlir::ValueRange{result} : mlir::ValueRange{});
    // The call's results have no uses but the conversions' and the return's.
    for (mlir::Operation *op : llvm::reverse(between)) {
      rewriter_.eraseOp(op);
    }
    rewriter_.eraseOp(call);
    if (tail) {
      *tail = true;
    }
    return nullptr;
  }
  llvm::SmallVector<mlir::Value> values;
  if (inMemory) {
    for (auto [i, type] : llvm::enumerate(outputsType.getBody())) {
      values.push_back(mlir::LLVM::LoadOp::create(rewriter_, loc, type,
          OutputAddress(outputs, outputsType, i, loc)));
    }
    rewriter_.replaceOp(call, values);
    return canFail ? result : nullptr;
  }
  std::size_t count{call->getNumResults()};
  if (!canFail && count <= 1) {
    values.append(llvmCall->result_begin(), llvmCall->result_end());
  } else {
    for (unsigned i = 0; i < count; ++i) {
      values.push_back(mlir::LLVM::ExtractValueOp::create(rewriter_, loc,
          result, llvm::ArrayRef<int64_t>{static_cast<int64_t>(i + canFail)}));
    }
  }
  rewriter_.replaceOp(call, values);
  if (!canFail) {
    return nullptr;
  }
  return count ? mlir::Value{mlir::LLVM::ExtractValueOp::create(
                       rewriter_, loc, result, llvm::ArrayRef<int64_t>{0})}
                 : result;
}

merk::SucceedOp Lowerer::TailSucceed(mlir::Operation *call,
    llvm::SmallVectorImpl<mlir::Operation *> &between) {
  mlir::Operation *op{call->getNextNode()};
  while (op && mlir::isa<merk::ToWordOp, merk::FromWordOp>(op)) {
    between.push_back(op);
    op = op->getNextNode();
  }
  auto succeed{mlir::dyn_cast_or_null<merk::SucceedOp>(op)};
  if (!succeed || succeed.getOutputs().size() != call->getNumResults()) {
    return nullptr;
  }
  for (auto [output, result] :
      llvm::zip(succeed.getOutputs(), call->getResults())) {
    // A word that came from a value of the same bits gives back the value.
    mlir::Value value{output};
    while (value != result) {
      mlir::Operation *from{value.getDefiningOp()};
      if (!from || !llvm::is_contained(between, from)) {
        return nullptr;
      }
      value = from->getOperand(0);
    }
    if (Convert(output.getType()) != Convert(result.getType())) {
      return nullptr;
    }
  }
  // Nothing else uses what goes with the call.
  llvm::SmallVector<mlir::Operation *> defining{between.begin(), between.end()};
  defining.push_back(call);
  for (mlir::Operation *def : defining) {
    for (mlir::Operation *user : def->getUsers()) {
      if (user != succeed && !llvm::is_contained(between, user)) {
        return nullptr;
      }
    }
  }
  return succeed;
}

// A merk.foreign_call of the device's runtime, made while flattening, after
// foreignWords_ was filled: on a device, no input crosses as a word.
merk::ForeignCallOp Lowerer::RuntimeForeignCall(llvm::StringRef callee,
    mlir::TypeRange results, mlir::ValueRange inputs, bool canFail,
    mlir::Location loc) {
  auto call{merk::ForeignCallOp::create(
      rewriter_, loc, results, callee, inputs, canFail)};
  foreignWords_[call] = llvm::SmallVector<bool>(inputs.size(), false);
  return call;
}

// A GPU process's select whose matchers give the arms by type gives its
// messages to the receive goal's cases, where the merk.free pass frees them
// with what the matchers made of them (ExpandReceiveAsSelect,
// FuseReceiveSwitch; Frees.cpp, VisitSelect); one whose result is used
// otherwise is reported. A select that gives only the matchers' words, as
// when a matcher's result is not its arms (TypedSelectEntry), frees each
// copied message that it selects (LowerSelect), as nothing else can: that
// is right for a flat record, whose matcher takes its value out of the
// block, and a word, which holds none; a message that holds blocks, an
// array or a term of cells, may be in what the matcher gives, so it is
// reported.
bool Lowerer::CheckSelects() {
  bool ok{true};
  module_.walk([&](merk::SelectOp select) {
    // A typed select gives its messages, which the free pass frees once
    // the receive goal's cases are done with them, where they can be named.
    if (!select.getMessages().empty()) {
      if (select->hasAttr("merk.unfused")) {
        select.emitOpError("not yet implemented: this use of a receive "
                           "goal's result in a GPU process");
        ok = false;
      }
      return;
    }
    for (auto [kind, type] :
        llvm::zip(select.getRingKinds(), select.getMessageTypes())) {
      mlir::Type message{mlir::cast<mlir::TypeAttr>(type).getValue()};
      if (kind == 1 ||
          (kind == 2 && !mlir::isa<merk::RecordType>(RecordOf(message)))) {
        select.emitOpError("not yet implemented: selecting messages that "
                           "hold arrays or cells in a GPU process");
        ok = false;
        return;
      }
    }
  });
  return ok;
}

// The runtime's function of a receive goal's loop: the host's or a
// device's (LowerSelect).
static std::string SelectRuntime(bool host, llvm::StringRef name) {
  return ((host ? "merk_select_" : "merk_device_select_") + name).str();
}

static mlir::Value I64Constant(
    mlir::OpBuilder &builder, mlir::Location loc, std::int64_t value) {
  return mlir::LLVM::ConstantOp::create(
      builder, loc, builder.getI64Type(), builder.getI64IntegerAttr(value));
}

// A receive goal's merk.select (ExpandReceiveAsSelect) as a loop over the
// runtime's candidates: the runtime gives the next message to try and its
// case, which the case's matcher, called directly, selects or not; the
// runtime takes or skips it. The loop ends with the word a matcher gave,
// or goes to `fail` at the timeout. A matcher's call is flattened as any
// call that can fail, with failure going to its case's skip. No closure is
// made, and nothing is called through a pointer, which on a GPU would make
// the kernel assume the most registers.
//
// On a device (device.cpp, Select), the runtime also ends the loop once
// every mailbox is closed, and a selected copied record is freed here. On
// the host (mailbox.cpp, HostSelect), every mailbox closed is the library's
// error, and what a monitor left is made a message by the library, after
// which the runtime offers it again. The host's calls are safepoints with
// what is live at the select, the matchers' captured values among them
// (MarkSafepoints).
mlir::Block *Lowerer::LowerSelect(merk::SelectOp select, mlir::Block *fail) {
  mlir::MLIRContext *context{select.getContext()};
  mlir::Location loc{select.getLoc()};
  auto i64{rewriter_.getI64Type()};
  auto word{merk::WordType::get(context)};
  auto pointer{mlir::LLVM::LLVMPointerType::get(context)};
  bool host{!device_};
  merk::LiveOp live{host ? LiveBefore(select) : merk::LiveOp{}};
  mlir::Block *after{SplitAfter(select)};
  mlir::Type resultType{select.getWord().getType()};
  mlir::Value selected{after->addArgument(Convert(resultType), loc)};
  rewriter_.replaceAllUsesWith(select.getWord(), selected);
  // A typed select's messages (merk.select): each case's, null when
  // another is selected. A flat record by value is no block of the free
  // pass's: it is freed here, once its matcher has taken its value out, and
  // given on as zero.
  auto messages{select.getMessages()};
  for (mlir::Value message : messages) {
    mlir::Value argument{after->addArgument(Convert(message.getType()), loc)};
    rewriter_.replaceAllUsesWith(message, argument);
  }
  // The state, and each mailbox, first written first. On the host the state
  // is no heap pointer, which the collector would follow.
  rewriter_.setInsertionPoint(select);
  mlir::Value state{RuntimeForeignCall(SelectRuntime(host, "begin"),
      {host ? mlir::Type{i64} : mlir::Type{word}}, {select.getMilliseconds()},
      false, loc)
          .getResult(0)};
  std::size_t count{select.getMatchers().size()};
  auto infos{select.getMessageInfos()};
  auto mailboxes{select.getMailboxes()};
  // On the host, a plain receive of any takes the oldest message in one
  // call (runtime/mailbox.cpp, merk_select_first), which makes the mailbox
  // the state's case; anything else it leaves to the loop.
  auto firstMatcher{
      mlir::dyn_cast<mlir::FlatSymbolRefAttr>(select.getMatchers()[0])};
  bool first{host && select.getPlain() && count == 1 && firstMatcher &&
      firstMatcher.getValue() == kAnyMatcher};
  mlir::Value firstWhich;
  if (first) {
    firstWhich = RuntimeForeignCall(SelectRuntime(host, "first"), {i64},
        {state, mailboxes[0]}, false, loc)
                     .getResult(0);
  }
  for (std::size_t i{0}; i < count && !first; ++i) {
    // A mailbox is process.mailbox's cell of five words (MLIRGenOpenMP.cpp,
    // FlatCell), which the runtime reads.
    if (host) {
      RuntimeForeignCall(SelectRuntime(host, "case"), {},
          {state, mailboxes[i]}, false, loc);
      continue;
    }
    std::int64_t kind{select.getRingKinds()[i]};
    mlir::Value info{kind == 2
            ? infos[i]
            : mlir::Value{mlir::LLVM::ZeroOp::create(rewriter_, loc, pointer)}};
    RuntimeForeignCall(SelectRuntime(host, "case"), {},
        {state, mailboxes[i],
            mlir::LLVM::ConstantOp::create(
                rewriter_, loc, i64, rewriter_.getI64IntegerAttr(kind)),
            info},
        false, loc);
  }
  mlir::Block *loop{rewriter_.createBlock(after)};
  rewriter_.setInsertionPoint(select);
  if (first) {
    mlir::Block *taken{rewriter_.createBlock(loop)};
    rewriter_.setInsertionPoint(select);
    mlir::LLVM::CondBrOp::create(rewriter_, loc,
        mlir::LLVM::ICmpOp::create(rewriter_, loc,
            mlir::LLVM::ICmpPredicate::eq, firstWhich,
            I64Constant(rewriter_, loc, 0)),
        taken, loop);
    rewriter_.setInsertionPointToStart(taken);
    mlir::LLVM::BrOp::create(rewriter_, loc,
        mlir::ValueRange{mlir::LLVM::LoadOp::create(rewriter_, loc,
            Convert(word),
            mlir::LLVM::IntToPtrOp::create(rewriter_, loc, pointer, state))},
        after);
  } else {
    mlir::LLVM::BrOp::create(rewriter_, loc, mlir::ValueRange{}, loop);
  }
  // The next candidate, or the end.
  rewriter_.setInsertionPointToStart(loop);
  // The case's number, or negative at the end; the message is the state's
  // first word, so that nothing takes a slot in the procedure's frame.
  mlir::Value which{
      RuntimeForeignCall(SelectRuntime(host, "next"), {i64}, {state}, false, loc)
          .getResult(0)};
  // Each case's block, which calls its matcher, and its skip.
  llvm::SmallVector<mlir::Block *> tries, skips;
  for (std::size_t i{0}; i < count; ++i) {
    tries.push_back(rewriter_.createBlock(after));
    skips.push_back(rewriter_.createBlock(after));
  }
  // Dispatch on the case: a test of each but the last, which is what is
  // left.
  mlir::Block *dispatch{rewriter_.createBlock(tries.front())};
  mlir::Value message{mlir::LLVM::LoadOp::create(rewriter_, loc,
      Convert(word),
      mlir::LLVM::IntToPtrOp::create(rewriter_, loc, pointer,
          host ? state : ToBits(state, loc)))};
  // On the host, what is not a case: the timeout, every mailbox closed, or
  // what a monitor left, for its case's type_info.
  llvm::SmallVector<mlir::Block *> others;
  mlir::Block *negative{fail};
  if (host) {
    negative = rewriter_.createBlock(dispatch);
    mlir::Block *notTimeout{rewriter_.createBlock(dispatch)};
    mlir::Block *closed{rewriter_.createBlock(dispatch)};
    mlir::Block *down{rewriter_.createBlock(dispatch)};
    rewriter_.setInsertionPointToEnd(negative);
    mlir::LLVM::CondBrOp::create(rewriter_, loc,
        mlir::LLVM::ICmpOp::create(rewriter_, loc,
            mlir::LLVM::ICmpPredicate::eq, which, I64Constant(rewriter_, loc, -1)),
        fail, notTimeout);
    rewriter_.setInsertionPointToEnd(notTimeout);
    mlir::LLVM::CondBrOp::create(rewriter_, loc,
        mlir::LLVM::ICmpOp::create(rewriter_, loc,
            mlir::LLVM::ICmpPredicate::eq, which, I64Constant(rewriter_, loc, -2)),
        closed, down);
    rewriter_.setInsertionPointToEnd(closed);
    if (live) {
      rewriter_.clone(*live);
    }
    merk::CallOp::create(rewriter_, loc, mlir::TypeRange{},
        select.getPlain() ? kSelectMailboxClosed : kSelectClosed,
        mlir::ValueRange{});
    mlir::LLVM::UnreachableOp::create(rewriter_, loc);
    others.push_back(closed);
    // -3 less the case: the case's type_info makes the message, which the
    // runtime offers again.
    mlir::Block *test{down};
    for (std::size_t i{0}; i < count; ++i) {
      mlir::Block *resolve{rewriter_.createBlock(dispatch)};
      mlir::Block *otherwise{
          i + 1 < count ? rewriter_.createBlock(dispatch) : nullptr};
      rewriter_.setInsertionPointToEnd(test);
      if (otherwise) {
        mlir::LLVM::CondBrOp::create(rewriter_, loc,
            mlir::LLVM::ICmpOp::create(rewriter_, loc,
                mlir::LLVM::ICmpPredicate::eq, which,
                I64Constant(rewriter_, loc, -3 - static_cast<std::int64_t>(i))),
            resolve, otherwise);
      } else {
        mlir::LLVM::BrOp::create(rewriter_, loc, mlir::ValueRange{}, resolve);
      }
      rewriter_.setInsertionPointToEnd(resolve);
      if (live) {
        rewriter_.clone(*live);
      }
      merk::CallOp::create(rewriter_, loc, mlir::TypeRange{word},
          kSelectResolve, mlir::ValueRange{infos[i], state});
      mlir::LLVM::BrOp::create(rewriter_, loc, mlir::ValueRange{}, loop);
      others.push_back(resolve);
      test = otherwise;
    }
  }
  rewriter_.setInsertionPointToEnd(loop);
  mlir::LLVM::CondBrOp::create(rewriter_, loc,
      mlir::LLVM::ICmpOp::create(rewriter_, loc, mlir::LLVM::ICmpPredicate::slt,
          which, I64Constant(rewriter_, loc, 0)),
      negative, dispatch);
  mlir::Block *test{dispatch};
  for (std::size_t i{0}; i + 1 < count; ++i) {
    rewriter_.setInsertionPointToEnd(test);
    mlir::Value is{mlir::LLVM::ICmpOp::create(rewriter_, loc,
        mlir::LLVM::ICmpPredicate::eq, which,
        I64Constant(rewriter_, loc, static_cast<std::int64_t>(i)))};
    mlir::Block *otherwise{
        i + 2 < count ? rewriter_.createBlock(tries[i + 1]) : tries[i + 1]};
    rewriter_.setInsertionPointToEnd(test);
    mlir::LLVM::CondBrOp::create(rewriter_, loc, is, tries[i], otherwise);
    test = otherwise;
  }
  if (count == 1) {
    rewriter_.setInsertionPointToEnd(dispatch);
    mlir::LLVM::BrOp::create(rewriter_, loc, mlir::ValueRange{}, tries[0]);
  }
  mlir::OperandRange captured{select.getCaptured()};
  std::size_t at{0};
  for (std::size_t i{0}; i < count; ++i) {
    auto matcher{
        mlir::dyn_cast<mlir::FlatSymbolRefAttr>(select.getMatchers()[i])};
    auto count{static_cast<std::size_t>(select.getCapturedCounts()[i])};
    rewriter_.setInsertionPointToStart(tries[i]);
    llvm::SmallVector<mlir::Value> inputs{captured.slice(at, count)};
    at += count;
    // any's case takes the message, with nothing to call.
    if (matcher && matcher.getValue() == kAnyMatcher) {
      RuntimeForeignCall(SelectRuntime(host, "take"), {}, {state}, false, loc);
      mlir::LLVM::BrOp::create(rewriter_, loc, mlir::ValueRange{message}, after);
      rewriter_.setInsertionPointToStart(skips[i]);
      mlir::LLVM::UnreachableOp::create(rewriter_, loc);
      continue;
    }
    if (live) {
      rewriter_.clone(*live);
    }
    // A closure's case calls the closure, its one captured value.
    mlir::Operation *call;
    if (!matcher) {
      call = merk::CallClosureOp::create(rewriter_, loc, mlir::TypeRange{word},
          inputs.front(), mlir::ValueRange{message},
          merk::Determinism::Semidet);
    } else {
      inputs.push_back(message);
      call = merk::CallOp::create(rewriter_, loc, mlir::TypeRange{resultType},
          matcher.getValue(), inputs);
    }
    // A copied record's block, whose value the matcher took out, is freed
    // once it is selected; a constant has none. CheckSelects found that it
    // is a record, whose term has a layout, so this cannot fail; a typed
    // select's message is one if lowering made its type a record.
    bool record{!messages.empty() &&
        mlir::isa<merk::RecordType>(messages[i].getType())};
    if (!host && select.getRingKinds()[i] == 2 &&
        (messages.empty() || record)) {
      mlir::Type type{
          mlir::cast<mlir::TypeAttr>(select.getMessageTypes()[i]).getValue()};
      (void)FreeValue(mlir::LLVM::IntToPtrOp::create(
                          rewriter_, loc, HeapPointer(), ToBits(message, loc)),
          type, call);
    }
    RuntimeForeignCall(SelectRuntime(host, "take"), {}, {state}, false, loc);
    llvm::SmallVector<mlir::Value> given{call->getResult(0)};
    for (auto [j, other] : llvm::enumerate(messages)) {
      mlir::Type type{Convert(other.getType())};
      if (j != i || mlir::isa<merk::RecordType>(other.getType())) {
        given.push_back(mlir::LLVM::ZeroOp::create(rewriter_, loc, type));
      } else if (mlir::isa<mlir::LLVM::LLVMPointerType>(type)) {
        given.push_back(mlir::LLVM::IntToPtrOp::create(
            rewriter_, loc, type, ToBits(message, loc)));
      } else {
        given.push_back(message);
      }
    }
    mlir::LLVM::BrOp::create(rewriter_, loc, given, after);
    rewriter_.setInsertionPointToStart(skips[i]);
    RuntimeForeignCall(SelectRuntime(host, "skip"), {}, {state}, false, loc);
    mlir::LLVM::BrOp::create(rewriter_, loc, mlir::ValueRange{}, loop);
  }
  rewriter_.eraseOp(select);
  for (std::size_t i{0}; i < count; ++i) {
    Flatten(tries[i], skips[i]);
  }
  for (mlir::Block *other : others) {
    Flatten(other, fail);
  }
  return after;
}

// Splits the block after `op`, and returns the block of the operations
// after it.
mlir::Block *Lowerer::SplitAfter(mlir::Operation *op) {
  return rewriter_.splitBlock(op->getBlock(), std::next(op->getIterator()));
}

// Inlines a region of a structured operation's one block before `before`.
mlir::Block *Lowerer::Inline(mlir::Region &region, mlir::Block *before) {
  mlir::Block *block{&region.front()};
  rewriter_.inlineRegionBefore(region, *before->getParent(), before->getIterator());
  for (mlir::BlockArgument argument : block->getArguments()) {
    argument.setType(Convert(argument.getType()));
  }
  return block;
}

// Ends a branch, whose block ends with a yield, by going to `after` with
// the yielded values, or by succeeding there if all `after` does is
// succeed, after converting values to words and back, so that a call before
// is in tail position.
void Lowerer::Exit(mlir::Block *block, mlir::Block *after) {
  auto yield{mlir::dyn_cast<merk::YieldOp>(block->back())};
  if (!yield) {
    return; // it fails, or succeeds
  }
  rewriter_.setInsertionPoint(yield);
  mlir::Operation *last{&after->front()};
  while (mlir::isa<merk::ToWordOp, merk::FromWordOp, mlir::arith::ConstantOp>(
      last)) {
    last = last->getNextNode();
  }
  if (mlir::isa<merk::SucceedOp>(last)) {
    mlir::IRMapping mapping;
    mapping.map(after->getArguments(), yield.getValues());
    for (mlir::Operation &op : *after) {
      rewriter_.clone(op, mapping);
      if (&op == last) {
        break;
      }
    }
  } else {
    mlir::LLVM::BrOp::create(rewriter_, yield.getLoc(), yield.getValues(), after);
  }
  rewriter_.eraseOp(yield);
}

// The block after a structured operation, whose results become its
// arguments.
mlir::Block *Lowerer::After(mlir::Operation *op) {
  mlir::Block *after{SplitAfter(op)};
  for (mlir::Value result : op->getResults()) {
    result.replaceAllUsesWith(
        after->addArgument(Convert(result.getType()), op->getLoc()));
  }
  return after;
}

// Erases the block after a structured operation if every branch has
// succeeded or failed on its own, and returns the block to go on with.
mlir::Block *Lowerer::Continue(mlir::Block *after) {
  if (after->hasNoPredecessors()) {
    rewriter_.eraseBlock(after);
    return nullptr;
  }
  return after;
}

// Ends a block that calls a function that does not return. In a parallel
// or teams region, whose loop must run on every way out of the region for
// the region to be combined with it, as a parallel do's bounds' goals are
// (MLIRGenOpenMP.cpp, GenerateParallelLoop), it goes on to the block after
// the check, so that the loop's block stays the region's only exit; the
// call still ends the path. Elsewhere it is unreachable.
void Lowerer::EndRaise(
    mlir::Block *current, mlir::Block *next, mlir::Location loc) {
  if (mlir::isa<mlir::omp::ParallelOp, mlir::omp::TeamsOp>(
          current->getParentOp())) {
    mlir::LLVM::BrOp::create(rewriter_, loc, next);
  } else {
    mlir::LLVM::UnreachableOp::create(rewriter_, loc);
  }
}

void Lowerer::Flatten(mlir::Block *block, mlir::Block *fail) {
  for (mlir::Block *current{block}; current;) {
    mlir::Block *next{nullptr};
    for (mlir::Operation &op : llvm::make_early_inc_range(*current)) {
      mlir::Location loc{op.getLoc()};
      fail_ = fail;
      if (auto guard{mlir::dyn_cast<merk::GuardOp>(op)}) {
        next = SplitAfter(guard);
        rewriter_.setInsertionPoint(guard);
        rewriter_.replaceOpWithNewOp<mlir::LLVM::CondBrOp>(
            guard, guard.getCondition(), next, fail);
        break;
      }
      if (mlir::isa<merk::FailOp>(op)) {
        rewriter_.setInsertionPoint(&op);
        rewriter_.replaceOpWithNewOp<mlir::LLVM::BrOp>(&op, fail);
        break;
      }
      if (auto throwIf{mlir::dyn_cast<merk::ThrowIfOp>(op)}) {
        next = SplitAfter(throwIf);
        mlir::Block *raise{rewriter_.createBlock(next)};
        // On a device too, the runtime reports it (device.cpp) rather than
        // the code trap: llvm.trap is not nocallback, so it would keep the
        // functions above it from being norecurse, and give a GPU process
        // kernel that calls one a dynamic stack.
        mlir::Value exception{mlir::LLVM::AddressOfOp::create(
            rewriter_, loc, StringGlobal(throwIf.getException(), loc))};
        if (mlir::Value typeInfo{throwIf.getTypeInfo()}; typeInfo && !device_) {
          // The text names a type, which the runtime writes there.
          auto ptr{mlir::LLVM::LLVMPointerType::get(rewriter_.getContext())};
          mlir::Value info{ToC(typeInfo, loc)};
          mlir::LLVM::CallOp::create(rewriter_, loc,
              RuntimeFunc("merk_library_error_typed",
                  mlir::LLVM::LLVMVoidType::get(rewriter_.getContext()),
                  {ptr, info.getType()}, /*noreturn=*/true),
              mlir::ValueRange{exception, info});
        } else {
          mlir::LLVM::CallOp::create(
              rewriter_, loc, ThrowFunc(), mlir::ValueRange{exception});
        }
        EndRaise(current, next, loc);
        rewriter_.setInsertionPoint(throwIf);
        rewriter_.replaceOpWithNewOp<mlir::LLVM::CondBrOp>(
            throwIf, throwIf.getCondition(), raise, next);
        break;
      }
      if (auto check{mlir::dyn_cast<merk::CheckIndexOp>(op)}) {
        // As an unsigned comparison, a negative index is out of range too.
        next = SplitAfter(check);
        rewriter_.setInsertionPoint(check);
        // The array's size is in its header; the array may still be
        // merk's, from an operation not lowered yet.
        mlir::Value array{check->getOperand(0)}, index{check->getOperand(1)};
        mlir::Value size{ArraySizeOf(array, loc)};
        mlir::Value in{mlir::LLVM::ICmpOp::create(
            rewriter_, loc, mlir::LLVM::ICmpPredicate::ult, index, size)};
        mlir::Block *raise{rewriter_.createBlock(next)};
        // On a device too, as a throw (above).
        auto ptr{mlir::LLVM::LLVMPointerType::get(rewriter_.getContext())};
        auto i64{rewriter_.getI64Type()};
        mlir::Value what{mlir::LLVM::AddressOfOp::create(
            rewriter_, loc, StringGlobal(check.getWhat(), loc))};
        mlir::Value max{mlir::LLVM::SubOp::create(rewriter_, loc, size,
            mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, 1))};
        mlir::LLVM::CallOp::create(rewriter_, loc,
            RuntimeFunc(device_ ? "merk_device_index_out_of_bounds"
                                : "merk_index_out_of_bounds",
                mlir::LLVM::LLVMVoidType::get(rewriter_.getContext()),
                {ptr, i64, i64}, /*noreturn=*/true),
            mlir::ValueRange{what, index, max});
        EndRaise(current, next, loc);
        rewriter_.setInsertionPoint(check);
        rewriter_.replaceOpWithNewOp<mlir::LLVM::CondBrOp>(
            check, in, next, raise);
        break;
      }
      if (auto select{mlir::dyn_cast<merk::SelectOp>(op)}) {
        next = LowerSelect(select, fail);
        break;
      }
      if (auto call{mlir::dyn_cast<merk::CallOp>(op)}) {
        bool tail{false};
        if (mlir::Value succeeded{Call(call, &tail)}) {
          // The callee can fail: go on if it succeeded.
          next = SplitAfter(succeeded.getDefiningOp());
          rewriter_.setInsertionPointToEnd(current);
          mlir::LLVM::CondBrOp::create(rewriter_, loc, succeeded, next, fail);
          break;
        }
        if (tail) {
          break; // it returns
        }
        continue;
      }
      if (auto call{mlir::dyn_cast<merk::CallMethodOp>(op)}) {
        bool tail{false};
        if (mlir::Value succeeded{CallMethod(call, &tail)}) {
          next = SplitAfter(succeeded.getDefiningOp());
          rewriter_.setInsertionPointToEnd(current);
          mlir::LLVM::CondBrOp::create(rewriter_, loc, succeeded, next, fail);
          break;
        }
        if (tail) {
          break; // it returns
        }
        continue;
      }
      if (auto call{mlir::dyn_cast<merk::CallContOp>(op)}) {
        bool tail{false};
        if (mlir::Value succeeded{CallCont(call, &tail)}) {
          next = SplitAfter(succeeded.getDefiningOp());
          rewriter_.setInsertionPointToEnd(current);
          mlir::LLVM::CondBrOp::create(rewriter_, loc, succeeded, next, fail);
          break;
        }
        if (tail) {
          break; // it returns
        }
        continue;
      }
      if (auto disj{mlir::dyn_cast<merk::DisjOp>(op)}) {
        // Each branch in turn: one that fails goes to the next, and the
        // last to where the disjunction's failure goes.
        mlir::Block *anchor{SplitAfter(disj)};
        llvm::SmallVector<mlir::Block *> branches;
        for (mlir::Region &region : disj.getBranches()) {
          branches.push_back(Inline(region, anchor));
        }
        rewriter_.setInsertionPoint(disj);
        rewriter_.replaceOpWithNewOp<mlir::LLVM::BrOp>(disj, branches.front());
        rewriter_.eraseBlock(anchor);
        for (auto [i, branch] : llvm::enumerate(branches)) {
          Flatten(branch, i + 1 < branches.size() ? branches[i + 1] : fail);
        }
        break;
      }
      if (auto call{mlir::dyn_cast<merk::CallClosureOp>(op)}) {
        bool tail{false};
        if (mlir::Value succeeded{CallClosure(call, &tail)}) {
          next = SplitAfter(succeeded.getDefiningOp());
          rewriter_.setInsertionPointToEnd(current);
          mlir::LLVM::CondBrOp::create(rewriter_, loc, succeeded, next, fail);
          break;
        }
        if (tail) {
          break; // it returns
        }
        continue;
      }
      if (mlir::isa<mlir::omp::OpenMPDialect>(op.getDialect())) {
        FlattenRegions(&op);
        continue;
      }
      if (auto ite{mlir::dyn_cast<merk::IteOp>(op)}) {
        mlir::Block *after{After(ite)};
        mlir::Block *condition{Inline(ite.getCondition(), after)};
        mlir::Block *then{Inline(ite.getThenRegion(), after)};
        mlir::Block *otherwise{Inline(ite.getElseRegion(), after)};
        rewriter_.setInsertionPoint(ite);
        mlir::LLVM::BrOp::create(rewriter_, loc, condition);
        rewriter_.eraseOp(ite);
        if (auto yield{mlir::dyn_cast<merk::YieldOp>(condition->back())}) {
          rewriter_.setInsertionPoint(yield);
          rewriter_.replaceOpWithNewOp<mlir::LLVM::BrOp>(
              yield, yield.getValues(), then);
        }
        Exit(then, after);
        Exit(otherwise, after);
        Flatten(condition, otherwise);
        Flatten(then, fail);
        Flatten(otherwise, fail);
        next = Continue(after);
        break;
      }
      if (auto switchOp{mlir::dyn_cast<merk::SwitchOp>(op)}) {
        mlir::Block *after{After(switchOp)};
        llvm::SmallVector<mlir::Block *> blocks;
        for (mlir::Region &region : switchOp.getCaseRegions()) {
          blocks.push_back(Inline(region, after));
        }
        mlir::Block *otherwise{fail};
        if (!switchOp.getCanFail()) {
          otherwise = rewriter_.createBlock(after);
          mlir::LLVM::UnreachableOp::create(rewriter_, loc);
        }
        if (const TermLayout *layout{termSwitches_.lookup(switchOp)}) {
          llvm::SmallVector<std::pair<const TermLayout::Functor *, mlir::Block *>>
              cases;
          for (auto [c, block] : llvm::zip(switchOp.getCases(), blocks)) {
            for (mlir::Attribute functor : mlir::cast<mlir::ArrayAttr>(c)) {
              cases.push_back(
                  {layout->Find(mlir::cast<merk::FunctorAttr>(functor)), block});
            }
          }
          rewriter_.setInsertionPoint(switchOp);
          Dispatch(switchOp.getValue(), *layout, cases, otherwise, after, loc);
          rewriter_.eraseOp(switchOp);
          for (mlir::Block *block : blocks) {
            Exit(block, after);
          }
          for (mlir::Block *block : blocks) {
            Flatten(block, fail);
          }
          next = Continue(after);
          break;
        }
        llvm::SmallVector<llvm::APInt> values;
        llvm::SmallVector<mlir::Block *> destinations;
        for (auto [c, block] : llvm::zip(switchOp.getCases(), blocks)) {
          for (mlir::Attribute constant : mlir::cast<mlir::ArrayAttr>(c)) {
            values.push_back(mlir::cast<mlir::IntegerAttr>(constant).getValue());
            destinations.push_back(block);
          }
        }
        rewriter_.setInsertionPoint(switchOp);
        llvm::SmallVector<mlir::ValueRange> operands(values.size());
        mlir::LLVM::SwitchOp::create(rewriter_, loc, switchOp.getValue(),
            otherwise, mlir::ValueRange{}, values, destinations, operands);
        rewriter_.eraseOp(switchOp);
        for (mlir::Block *block : blocks) {
          Exit(block, after);
        }
        for (mlir::Block *block : blocks) {
          Flatten(block, fail);
        }
        next = Continue(after);
        break;
      }
      if (auto notOp{mlir::dyn_cast<merk::NotOp>(op)}) {
        mlir::Block *after{After(notOp)};
        mlir::Block *goal{Inline(notOp.getGoal(), after)};
        rewriter_.setInsertionPoint(notOp);
        rewriter_.replaceOpWithNewOp<mlir::LLVM::BrOp>(notOp, goal);
        // If the goal succeeds, the negation fails; if it fails, the
        // negation succeeds.
        if (auto yield{mlir::dyn_cast<merk::YieldOp>(goal->back())}) {
          rewriter_.setInsertionPoint(yield);
          rewriter_.replaceOpWithNewOp<mlir::LLVM::BrOp>(yield, fail);
        }
        Flatten(goal, after);
        next = Continue(after);
        break;
      }
    }
    current = next;
  }
}

void Lowerer::FlattenRegions(mlir::Operation *op) {
  for (mlir::Region &region : op->getRegions()) {
    if (region.empty()) {
      continue;
    }
    mlir::OpBuilder::InsertionGuard guard{rewriter_};
    mlir::Block *fail{rewriter_.createBlock(&region, region.end())};
    mlir::LLVM::UnreachableOp::create(rewriter_, op->getLoc());
    Flatten(&region.front(), fail);
    if (fail->hasNoPredecessors()) {
      rewriter_.eraseBlock(fail);
    }
  }
}

void Lowerer::Flatten(mlir::LLVM::LLVMFuncOp func) {
  if (func.isExternal()) {
    return;
  }
  // Where a goal that fails goes at the top: a semidet procedure returns
  // false; a det one cannot fail.
  mlir::Location loc{func.getLoc()};
  mlir::Block *fail{rewriter_.createBlock(&func.getBody(), func.getBody().end())};
  topFail_ = fail;
  if (CanFail(func.getSymName())) {
    mlir::Type type{func.getFunctionType().getReturnType()};
    llvm::SmallVector<mlir::Value> outputs;
    if (auto structType{mlir::dyn_cast<mlir::LLVM::LLVMStructType>(type)}) {
      for (mlir::Type output : structType.getBody().drop_front()) {
        outputs.push_back(mlir::LLVM::UndefOp::create(rewriter_, loc, output));
      }
    }
    mlir::LLVM::ReturnOp::create(
        rewriter_, loc, Result(loc, type, false, outputs));
  } else {
    mlir::LLVM::UnreachableOp::create(rewriter_, loc);
  }
  Flatten(&func.getBody().front(), fail);
  if (fail->hasNoPredecessors()) {
    rewriter_.eraseBlock(fail);
  }
}

// The math operations of the library's functions (MLIRGen's MathBuiltin)
// that a GPU's backend does not expand, as calls of libm's functions, of
// float's or of float32's, sin or sinf, which the device link resolves from
// LLVM libc's libm, as the library's C called them. The host's backend
// makes the same calls of LLVM's intrinsics. sqrt, floor, ceil, trunc and
// fma stay intrinsics, which the backend expands as Clang's do. Without
// `all`, as on the host, only the operations that LLVM has no intrinsic
// for: cbrt, which the host's libm has.
void Lowerer::LowerMathToCalls(bool all) {
  llvm::SmallVector<mlir::Operation *> ops;
  module_.walk([&](mlir::Operation *op) {
    if (!all && !mlir::isa<mlir::math::CbrtOp>(op)) {
      return;
    }
    if (mlir::isa<mlir::math::MathDialect>(op->getDialect()) &&
        !mlir::isa<mlir::math::SqrtOp, mlir::math::FloorOp,
            mlir::math::CeilOp, mlir::math::TruncOp, mlir::math::FmaOp>(op)) {
      ops.push_back(op);
    }
  });
  for (mlir::Operation *op : ops) {
    llvm::StringRef base{
        llvm::TypeSwitch<mlir::Operation *, llvm::StringRef>(op)
            .Case([](mlir::math::PowFOp) { return "pow"; })
            .Case([](mlir::math::ExpOp) { return "exp"; })
            .Case([](mlir::math::LogOp) { return "log"; })
            .Case([](mlir::math::Log10Op) { return "log10"; })
            .Case([](mlir::math::Log2Op) { return "log2"; })
            .Case([](mlir::math::SinOp) { return "sin"; })
            .Case([](mlir::math::CosOp) { return "cos"; })
            .Case([](mlir::math::TanOp) { return "tan"; })
            .Case([](mlir::math::AsinOp) { return "asin"; })
            .Case([](mlir::math::AcosOp) { return "acos"; })
            .Case([](mlir::math::AtanOp) { return "atan"; })
            .Case([](mlir::math::Atan2Op) { return "atan2"; })
            .Case([](mlir::math::SinhOp) { return "sinh"; })
            .Case([](mlir::math::CoshOp) { return "cosh"; })
            .Case([](mlir::math::TanhOp) { return "tanh"; })
            .Case([](mlir::math::CbrtOp) { return "cbrt"; })
            .Default([](mlir::Operation *) { return ""; })};
    mlir::Type type{op->getResult(0).getType()};
    if (base.empty() || !(type.isF32() || type.isF64())) {
      continue; // MathToLLVM's, or an error there.
    }
    std::string name{base.str() + (type.isF32() ? "f" : "")};
    libmFunctions_.insert(name);
    llvm::SmallVector<mlir::Type> arguments(op->getNumOperands(), type);
    mlir::LLVM::LLVMFuncOp callee{RuntimeFunc(name, type, arguments)};
    rewriter_.setInsertionPoint(op);
    rewriter_.replaceOp(op,
        mlir::LLVM::CallOp::create(
            rewriter_, op->getLoc(), callee, op->getOperands())
            .getResults());
  }
}

mlir::LLVM::LLVMFuncOp Lowerer::RuntimeFunc(llvm::StringRef name,
    mlir::Type result, llvm::ArrayRef<mlir::Type> arguments, bool noreturn) {
  if (auto func{module_.lookupSymbol<mlir::LLVM::LLVMFuncOp>(name)}) {
    return func;
  }
  mlir::OpBuilder::InsertionGuard guard{rewriter_};
  rewriter_.setInsertionPointToEnd(module_.getBody());
  auto func{mlir::LLVM::LLVMFuncOp::create(rewriter_, module_.getLoc(), name,
      mlir::LLVM::LLVMFunctionType::get(result, arguments))};
  func.setNoUnwind(true);
  if (noreturn) {
    func->setAttr("passthrough",
        rewriter_.getArrayAttr({rewriter_.getStringAttr("noreturn")}));
  }
  return func;
}

// An element's word: an integer extended, a float's bits, a pointer's
// address.
// A value's bits as an integer: the whole word of a narrow one.
mlir::Value Lowerer::ToBits(mlir::Value value, mlir::Location loc) {
  auto i64{rewriter_.getI64Type()};
  // Its type may still be merk's, from an operation not lowered yet.
  mlir::Type type{Convert(value.getType())};
  if (type == i64) {
    return value;
  }
  if (mlir::isa<mlir::IntegerType>(type)) {
    return mlir::LLVM::ZExtOp::create(rewriter_, loc, i64, value);
  }
  if (mlir::isa<mlir::LLVM::LLVMPointerType>(type)) {
    return mlir::LLVM::PtrToIntOp::create(
        rewriter_, loc, i64, LoweredValue(value, loc));
  }
  // A narrow float's bits, as an integer of its width, extended.
  if (auto real{mlir::dyn_cast<mlir::FloatType>(type)};
      real && real.getWidth() < 64) {
    mlir::Value bits{mlir::LLVM::BitcastOp::create(rewriter_, loc,
        rewriter_.getIntegerType(real.getWidth()), value)};
    return mlir::LLVM::ZExtOp::create(rewriter_, loc, i64, bits);
  }
  return mlir::LLVM::BitcastOp::create(rewriter_, loc, i64, value);
}

mlir::Value Lowerer::ToWord(mlir::Value value, mlir::Location loc) {
  mlir::Type word{WordPointerOrInteger(rewriter_.getContext())};
  if (Convert(value.getType()) == word) {
    return LoweredValue(value, loc);
  }
  mlir::Value bits{ToBits(value, loc)};
  if (word == bits.getType()) {
    return bits;
  }
  if (bits.getDefiningOp<mlir::LLVM::ConstantOp>()) {
    return mlir::LLVM::IntToPtrOp::create(rewriter_, loc, word, bits);
  }
  // Opaque to the optimizer, which would fold an inttoptr of the ptrtoint that
  // made the number from a word, and so carry the number on as a heap pointer
  // past safepoints that do not list it. OptimizeLLVMIR makes it an inttoptr.
  auto toWord{RuntimeFunc(kWordOfBits, word, {bits.getType()})};
  toWord.setMemoryEffectsAttr(mlir::LLVM::MemoryEffectsAttr::get(
      rewriter_.getContext(), mlir::LLVM::ModRefInfo::NoModRef,
      mlir::LLVM::ModRefInfo::NoModRef, mlir::LLVM::ModRefInfo::NoModRef,
      mlir::LLVM::ModRefInfo::NoModRef, mlir::LLVM::ModRefInfo::NoModRef,
      mlir::LLVM::ModRefInfo::NoModRef));
  toWord.setNoUnwind(true);
  toWord.setWillReturn(true);
  return mlir::LLVM::CallOp::create(
      rewriter_, loc, toWord, mlir::ValueRange{bits})
      .getResult();
}

mlir::Value Lowerer::FromWord(
    mlir::Value word, mlir::Type type, mlir::Location loc) {
  if (type == word.getType()) {
    return word;
  }
  auto i64{rewriter_.getI64Type()};
  if (mlir::isa<mlir::LLVM::LLVMPointerType>(word.getType())) {
    word = mlir::LLVM::PtrToIntOp::create(rewriter_, loc, i64, word);
    if (type == i64) {
      return word;
    }
  }
  if (mlir::isa<mlir::IntegerType>(type)) {
    return mlir::LLVM::TruncOp::create(rewriter_, loc, type, word);
  }
  if (mlir::isa<mlir::LLVM::LLVMPointerType>(type)) {
    return mlir::LLVM::IntToPtrOp::create(rewriter_, loc, type, word);
  }
  if (auto real{mlir::dyn_cast<mlir::FloatType>(type)};
      real && real.getWidth() < 64) {
    mlir::Value bits{mlir::LLVM::TruncOp::create(rewriter_, loc,
        rewriter_.getIntegerType(real.getWidth()), word)};
    return mlir::LLVM::BitcastOp::create(rewriter_, loc, type, bits);
  }
  return mlir::LLVM::BitcastOp::create(rewriter_, loc, type, word);
}

// Element I of an array of the width's code is the I-th of its width after
// the header word.
mlir::Value Lowerer::ElementAddress(mlir::Value array, mlir::Value index,
    std::int64_t width, mlir::Location loc) {
  auto i64{rewriter_.getI64Type()};
  mlir::Type pointer{Convert(array.getType())};
  if (width == 0) {
    mlir::Value offset{mlir::LLVM::AddOp::create(rewriter_, loc, index,
        mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, 1))};
    return mlir::LLVM::GEPOp::create(
        rewriter_, loc, pointer, i64, array, mlir::ValueRange{offset});
  }
  mlir::Value elements{mlir::LLVM::GEPOp::create(rewriter_, loc, pointer, i64,
      array, llvm::ArrayRef<mlir::LLVM::GEPArg>{1})};
  return mlir::LLVM::GEPOp::create(rewriter_, loc, pointer,
      rewriter_.getIntegerType(8 << (width - 1)), elements,
      mlir::ValueRange{index});
}

std::optional<std::int64_t> Lowerer::ArrayWidth(mlir::Type element) const {
  if (mlir::isa<merk::WordType>(element)) {
    return std::nullopt;
  }
  if (auto term{mlir::dyn_cast<merk::TermType>(element)}) {
    const TermLayout *layout{LayoutOf(element)};
    // A mailbox is process.mailbox's cell, a word, though its type is
    // abstract outside the library (MLIRGenOpenMP.cpp, FlatCell). Without
    // this, every element of an array of mailboxes, as a place's peers,
    // would be read and written by the header's width, with a branch for
    // records whose code a GPU process's frame keeps room for.
    if (!layout && term.getName().starts_with("process.mailbox(")) {
      return 0;
    }
    if (!layout) {
      return std::nullopt;
    }
    // A notag's descriptor is a notag's, whatever its argument.
    return layout->kind == TermLayout::Kind::Enum ? 3 : 0;
  }
  // A narrow number's array is of its width: an integer's, or a narrow
  // float's bits (docs/INPROGRESS.md, Sized floating point types).
  unsigned bits{64};
  if (auto integer{mlir::dyn_cast<mlir::IntegerType>(element)}) {
    bits = integer.getWidth();
  } else if (auto real{mlir::dyn_cast<mlir::FloatType>(element)}) {
    bits = real.getWidth();
  }
  switch (bits) {
  case 8:
    return 1;
  case 16:
    return 2;
  case 32:
    return 3;
  default:
    return 0;
  }
}

mlir::Value Lowerer::MadeArrayWidth(
    mlir::Operation *op, mlir::Value typeInfo, mlir::Location loc) {
  auto i64{rewriter_.getI64Type()};
  mlir::Type element{
      mlir::cast<merk::ArrayType>(op->getResult(0).getType()).getElement()};
  if (std::optional<std::int64_t> width{ArrayWidth(element)}) {
    return mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, *width);
  }
  // An empty array's, with no type_info: no elements to be narrow. One with
  // a type_info is made by the runtime (merk_array_new_typed).
  assert(!typeInfo && "an array of a type_info's elements is the runtime's");
  return mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, 0);
}

mlir::Value Lowerer::ArrayHeader(mlir::Value array, mlir::Location loc) {
  return mlir::LLVM::LoadOp::create(
      rewriter_, loc, rewriter_.getI64Type(), LoweredValue(array, loc));
}

// 1 + (size << log2(bytes) + 7) / 8, where a word's code, 0, is 8 bytes.
mlir::Value Lowerer::ArrayWords(mlir::Value array, mlir::Location loc) {
  auto i64{rewriter_.getI64Type()};
  mlir::Value header{ArrayHeader(array, loc)};
  mlir::Value size{mlir::LLVM::AndOp::create(rewriter_, loc, header,
      mlir::LLVM::ConstantOp::create(
          rewriter_, loc, i64, (std::int64_t{1} << 56) - 1))};
  mlir::Value code{mlir::LLVM::LShrOp::create(rewriter_, loc, header,
      mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, 56))};
  mlir::Value one{mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, 1)};
  mlir::Value shift{mlir::LLVM::SelectOp::create(rewriter_, loc,
      mlir::LLVM::ICmpOp::create(rewriter_, loc, mlir::LLVM::ICmpPredicate::eq,
          code, mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, 0)),
      mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, 3),
      mlir::LLVM::SubOp::create(rewriter_, loc, code, one))};
  mlir::Value bytes{mlir::LLVM::ShlOp::create(rewriter_, loc, size, shift)};
  mlir::Value words{mlir::LLVM::LShrOp::create(rewriter_, loc,
      mlir::LLVM::AddOp::create(rewriter_, loc, bytes,
          mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, 7)),
      mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, 3))};
  return mlir::LLVM::AddOp::create(rewriter_, loc, words, one);
}

mlir::Value Lowerer::ArraySizeOf(mlir::Value array, mlir::Location loc) {
  auto i64{rewriter_.getI64Type()};
  return mlir::LLVM::AndOp::create(rewriter_, loc, ArrayHeader(array, loc),
      mlir::LLVM::ConstantOp::create(
          rewriter_, loc, i64, (std::int64_t{1} << 56) - 1));
}

// load(array, i) and store(array, i, word): a word array's element is its
// word; a narrow one's is its bits, zero-extended into a word, as ToBits
// makes a narrow integer's (runtime/array.h, LoadElement and StoreElement).
mlir::LLVM::LLVMFuncOp Lowerer::ArrayElementFunc(bool store) {
  mlir::LLVM::LLVMFuncOp &func{store ? arrayStore_ : arrayLoad_};
  if (func) {
    return func;
  }
  mlir::OpBuilder::InsertionGuard guard{rewriter_};
  rewriter_.setInsertionPointToEnd(module_.getBody());
  mlir::MLIRContext *context{module_.getContext()};
  mlir::Location loc{module_.getLoc()};
  auto i64{rewriter_.getI64Type()};
  mlir::Type pointer{HeapPointer()};
  mlir::Type word{WordPointerOrInteger(context)};
  llvm::SmallVector<mlir::Type> arguments{pointer, i64};
  if (store) {
    arguments.push_back(word);
  }
  func = mlir::LLVM::LLVMFuncOp::create(rewriter_, loc,
      store ? "merk.array_store" : "merk.array_load",
      mlir::LLVM::LLVMFunctionType::get(
          store ? mlir::Type{mlir::LLVM::LLVMVoidType::get(context)} : word,
          arguments),
      mlir::LLVM::Linkage::Internal);
  func.setNoUnwind(true);
  func.setAlwaysInline(true);
  mlir::Block *entry{func.addEntryBlock(rewriter_)};
  mlir::Value array{entry->getArgument(0)}, index{entry->getArgument(1)};
  mlir::Region &body{func.getBody()};
  auto *words{new mlir::Block};
  auto *narrow{new mlir::Block};
  body.push_back(words);
  body.push_back(narrow);
  std::array<mlir::Block *, 3> widths;
  for (mlir::Block *&block : widths) {
    block = new mlir::Block;
    body.push_back(block);
  }
  // A load's narrow bits come together here, to be a word.
  mlir::Block *bits{nullptr};
  if (!store) {
    bits = new mlir::Block;
    bits->addArgument(i64, loc);
    body.push_back(bits);
  }
  rewriter_.setInsertionPointToEnd(entry);
  mlir::Value code{
      mlir::LLVM::LShrOp::create(rewriter_, loc, ArrayHeader(array, loc),
          mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, 56))};
  mlir::Value isWords{
      mlir::LLVM::ICmpOp::create(rewriter_, loc, mlir::LLVM::ICmpPredicate::eq,
          code, mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, 0))};
  mlir::LLVM::CondBrOp::create(rewriter_, loc, isWords, words, narrow);
  rewriter_.setInsertionPointToEnd(words);
  mlir::Value address{ElementAddress(array, index, 0, loc)};
  if (store) {
    mlir::LLVM::StoreOp::create(rewriter_, loc, entry->getArgument(2), address);
    mlir::LLVM::ReturnOp::create(rewriter_, loc, mlir::ValueRange{});
  } else {
    mlir::LLVM::ReturnOp::create(rewriter_, loc,
        mlir::ValueRange{
            mlir::LLVM::LoadOp::create(rewriter_, loc, word, address)});
  }
  rewriter_.setInsertionPointToEnd(narrow);
  SwitchOn(code, {{1, widths[0]}, {2, widths[1]}}, widths[2], loc);
  for (auto [i, block] : llvm::enumerate(widths)) {
    rewriter_.setInsertionPointToEnd(block);
    auto width{static_cast<std::int64_t>(i + 1)};
    auto type{rewriter_.getIntegerType(8 << i)};
    mlir::Value at{ElementAddress(array, index, width, loc)};
    if (store) {
      mlir::Value value{entry->getArgument(2)};
      if (value.getType() != i64) {
        value = mlir::LLVM::PtrToIntOp::create(rewriter_, loc, i64, value);
      }
      mlir::LLVM::StoreOp::create(rewriter_, loc,
          mlir::LLVM::TruncOp::create(rewriter_, loc, type, value), at);
      mlir::LLVM::ReturnOp::create(rewriter_, loc, mlir::ValueRange{});
    } else {
      mlir::Value loaded{mlir::LLVM::LoadOp::create(rewriter_, loc, type, at)};
      mlir::LLVM::BrOp::create(rewriter_, loc,
          mlir::ValueRange{
              mlir::LLVM::ZExtOp::create(rewriter_, loc, i64, loaded)},
          bits);
    }
  }
  if (!store) {
    rewriter_.setInsertionPointToEnd(bits);
    mlir::LLVM::ReturnOp::create(
        rewriter_, loc, mlir::ValueRange{ToWord(bits->getArgument(0), loc)});
  }
  return func;
}

mlir::Value Lowerer::CallRuntime(llvm::StringRef name, mlir::Type result,
    mlir::ValueRange arguments, mlir::Location loc) {
  llvm::SmallVector<mlir::Type> types{llvm::map_to_vector(
      arguments, [this](mlir::Value v) { return Convert(v.getType()); })};
  return mlir::LLVM::CallOp::create(
      rewriter_, loc, RuntimeFunc(name, result, types), arguments)
      .getResult();
}

void Lowerer::GroupPrivateNext(mlir::IntegerAttr fallback, mlir::Location loc) {
  auto i32{rewriter_.getI32Type()};
  mlir::LLVM::CallOp::create(rewriter_, loc,
      RuntimeFunc("merk_device_group_next",
          mlir::LLVM::LLVMVoidType::get(rewriter_.getContext()), {i32}),
      mlir::ValueRange{mlir::LLVM::ConstantOp::create(
          rewriter_, loc, i32, static_cast<std::int32_t>(fallback.getInt()))});
  if (groupPrivate_) {
    return;
  }
  groupPrivate_ = true;
  // Over the device runtime's weak 0, which the host reads (device.cpp).
  mlir::OpBuilder::InsertionGuard guard{rewriter_};
  rewriter_.setInsertionPointToStart(module_.getBody());
  auto global{mlir::LLVM::GlobalOp::create(rewriter_, loc, i32,
      /*isConstant=*/false, mlir::LLVM::Linkage::External,
      "merk_device_group_private", rewriter_.getI32IntegerAttr(1),
      /*alignment=*/4)};
  global.setVisibility_(mlir::LLVM::Visibility::Protected);
}

// An array operation's initial element as a word. An absent one: any word.
mlir::Value Lowerer::InitialElement(mlir::Value init, mlir::Location loc) {
  return init ? ToWord(init, loc)
      : device_
      ? mlir::Value{mlir::LLVM::ConstantOp::create(
            rewriter_, loc, rewriter_.getI64Type(), 0)}
      : mlir::Value{mlir::LLVM::ZeroOp::create(rewriter_, loc, HeapPointer())};
}

// A record's bytes and alignment, as C holds it, which is LLVM's layout of
// a literal struct (runtime/record.h, RecordLayout).
static std::pair<std::int64_t, std::int64_t> CLayout(mlir::Type type) {
  if (auto record{mlir::dyn_cast<mlir::LLVM::LLVMStructType>(type)}) {
    std::int64_t offset{0}, alignment{1};
    for (mlir::Type field : record.getBody()) {
      auto [bytes, align]{CLayout(field)};
      offset = (offset + align - 1) / align * align + bytes;
      alignment = std::max(alignment, align);
    }
    return {(offset + alignment - 1) / alignment * alignment, alignment};
  }
  std::int64_t bytes{
      static_cast<std::int64_t>(type.getIntOrFloatBitWidth() / 8)};
  return {bytes, bytes};
}

mlir::LLVM::LLVMStructType Lowerer::ArrayRecord(mlir::Operation *op) const {
  mlir::Type element{op->getResult(0).getType()};
  if (auto array{mlir::dyn_cast<merk::ArrayType>(element)}) {
    element = array.getElement();
  }
  llvm::StringRef name;
  if (auto record{mlir::dyn_cast<merk::RecordType>(element)}) {
    name = record.getName();
  } else if (auto term{mlir::dyn_cast<merk::TermType>(element)}) {
    name = term.getName();
  } else {
    return {};
  }
  auto it{records_.find(name)};
  return it == records_.end() ? mlir::LLVM::LLVMStructType{} : it->second;
}

mlir::Value Lowerer::RecordAddress(mlir::Value array, mlir::Value index,
    mlir::LLVM::LLVMStructType record, mlir::Location loc) {
  mlir::Type pointer{HeapPointer()};
  mlir::Value elements{mlir::LLVM::GEPOp::create(rewriter_, loc, pointer,
      rewriter_.getI64Type(), array, llvm::ArrayRef<mlir::LLVM::GEPArg>{2})};
  return mlir::LLVM::GEPOp::create(
      rewriter_, loc, pointer, record, elements, mlir::ValueRange{index});
}

mlir::Value Lowerer::RecordSlot(mlir::Operation *op, mlir::Value value,
    mlir::LLVM::LLVMStructType record, mlir::Location loc) {
  if (!value) {
    return mlir::LLVM::ZeroOp::create(
        rewriter_, loc, mlir::LLVM::LLVMPointerType::get(op->getContext()));
  }
  mlir::Value slot{Alloca(op, record, loc)};
  mlir::LLVM::MemsetOp::create(rewriter_, loc, slot,
      mlir::LLVM::ConstantOp::create(rewriter_, loc, rewriter_.getI8Type(), 0),
      mlir::LLVM::ConstantOp::create(
          rewriter_, loc, rewriter_.getI64Type(), CLayout(record).first),
      /*isVolatile=*/false);
  mlir::LLVM::StoreOp::create(rewriter_, loc, LoweredValue(value, loc), slot);
  return slot;
}

mlir::Value Lowerer::PolymorphicElement(mlir::Operation *op, mlir::Value array,
    mlir::Value index, mlir::Value typeInfo, mlir::Location loc) {
  auto i64{rewriter_.getI64Type()};
  mlir::Type word{WordPointerOrInteger(op->getContext())};
  merk::LiveOp live{LiveBefore(op)};
  mlir::Value code{
      mlir::LLVM::LShrOp::create(rewriter_, loc, ArrayHeader(array, loc),
          mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, 56))};
  mlir::Value isRecords{
      mlir::LLVM::ICmpOp::create(rewriter_, loc, mlir::LLVM::ICmpPredicate::eq,
          code, mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, 4))};
  mlir::Block *before{rewriter_.getInsertionBlock()};
  mlir::Block *join{
      rewriter_.splitBlock(before, rewriter_.getInsertionPoint())};
  mlir::Value result{join->addArgument(word, loc)};
  mlir::Block *records{rewriter_.createBlock(join)};
  // The runtime's allocation only grows the heap, as for the operations that
  // make arrays.
  if (!device_) {
    AttachLive(live,
        mlir::LLVM::CallOp::create(rewriter_, loc,
            RuntimeFunc("merk_gc_poll",
                mlir::LLVM::LLVMVoidType::get(op->getContext()), {}),
            mlir::ValueRange{}));
  }
  mlir::Value boxed{CallRuntime(
      "merk_array_load_record", word, {array, index, ToC(typeInfo, loc)}, loc)};
  mlir::LLVM::BrOp::create(rewriter_, loc, mlir::ValueRange{boxed}, join);
  mlir::Block *other{rewriter_.createBlock(join)};
  mlir::Value loaded{mlir::LLVM::CallOp::create(rewriter_, loc,
      ArrayElementFunc(/*store=*/false), mlir::ValueRange{array, index})
          .getResult()};
  mlir::LLVM::BrOp::create(rewriter_, loc, mlir::ValueRange{loaded}, join);
  rewriter_.setInsertionPointToEnd(before);
  mlir::LLVM::CondBrOp::create(rewriter_, loc, isRecords, records, other);
  rewriter_.setInsertionPointToStart(join);
  return result;
}

void Lowerer::PolymorphicStore(mlir::Operation *op, mlir::Value array,
    mlir::Value index, mlir::Value word, mlir::Value typeInfo,
    mlir::Location loc) {
  auto i64{rewriter_.getI64Type()};
  mlir::Value code{
      mlir::LLVM::LShrOp::create(rewriter_, loc, ArrayHeader(array, loc),
          mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, 56))};
  mlir::Value isRecords{
      mlir::LLVM::ICmpOp::create(rewriter_, loc, mlir::LLVM::ICmpPredicate::eq,
          code, mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, 4))};
  mlir::Block *before{rewriter_.getInsertionBlock()};
  mlir::Block *join{
      rewriter_.splitBlock(before, rewriter_.getInsertionPoint())};
  mlir::Block *records{rewriter_.createBlock(join)};
  auto void_{mlir::LLVM::LLVMVoidType::get(op->getContext())};
  mlir::Value info{ToC(typeInfo, loc)};
  mlir::LLVM::CallOp::create(rewriter_, loc,
      RuntimeFunc("merk_array_store_record", void_,
          {array.getType(), i64, word.getType(), info.getType()}),
      mlir::ValueRange{array, index, word, info});
  mlir::LLVM::BrOp::create(rewriter_, loc, mlir::ValueRange{}, join);
  mlir::Block *other{rewriter_.createBlock(join)};
  mlir::LLVM::CallOp::create(rewriter_, loc, ArrayElementFunc(/*store=*/true),
      mlir::ValueRange{array, index, word});
  mlir::LLVM::BrOp::create(rewriter_, loc, mlir::ValueRange{}, join);
  rewriter_.setInsertionPointToEnd(before);
  mlir::LLVM::CondBrOp::create(rewriter_, loc, isRecords, records, other);
  rewriter_.setInsertionPointToStart(join);
}

// The element's address, of an array of words, as a pointer of the
// reference's type: the host's heap pointer is cast out of the collector's
// address space, as no safepoint comes before the atomic operation that
// uses it, and into the target's address space for atomic operations
// (TargetInfo's AtomicAddressSpace).
void Lowerer::LowerArrayElementRef(merk::ArrayElementRefOp op) {
  mlir::Location loc{op->getLoc()};
  rewriter_.setInsertionPoint(op);
  // The operands, not the accessors: the array may be lowered already. An
  // array of a sized float is packed, 4 or 2 bytes to an element.
  mlir::Value address{ElementAddress(LoweredValue(op->getOperand(0), loc),
      op->getOperand(1), elementRefWidths_.lookup(op), loc)};
  mlir::Type type{op->getResult(0).getType()};
  if (address.getType() != type) {
    address =
        mlir::LLVM::AddrSpaceCastOp::create(rewriter_, loc, type, address);
  }
  rewriter_.replaceOp(op, address);
}

void Lowerer::LowerArray(mlir::Operation *op) {
  mlir::Location loc{op->getLoc()};
  rewriter_.setInsertionPoint(op);
  auto ptr{HeapPointer()};
  auto i64{rewriter_.getI64Type()};
  // The operands, not the accessors: an array the procedure was passed is
  // already a pointer.
  mlir::Value result;
  // Before the runtime's allocation, which only grows the heap: a loop that
  // makes only arrays would never reach a collection otherwise.
  if (!device_ && mlir::isa<merk::ArrayNewOp, merk::ArrayCopyOp,
                      merk::ArrayFromListOp, merk::ArrayResizeOp>(op)) {
    AttachLive(LiveBefore(op),
        mlir::LLVM::CallOp::create(rewriter_, loc,
            RuntimeFunc("merk_gc_poll", mlir::LLVM::LLVMVoidType::get(op->getContext()), {}),
            mlir::ValueRange{}));
  }
  // Records inline, with C's layout, of known bytes (runtime/array.h).
  mlir::LLVM::LLVMStructType record{
      mlir::isa<merk::ArraySizeOp, merk::ArrayWordsOp, merk::ArrayCopyOp>(op)
          ? mlir::LLVM::LLVMStructType{}
          : ArrayRecord(op)};
  mlir::Value recordBytes;
  if (record) {
    recordBytes = mlir::LLVM::ConstantOp::create(
        rewriter_, loc, i64, CLayout(record).first);
  }
  if (auto make{mlir::dyn_cast<merk::ArrayNewOp>(op)}) {
    // The operands by their groups, which lowering may have retyped.
    mlir::Value init{OptionalOperand(make, 1)};
    mlir::Value typeInfo{OptionalOperand(make, 2)};
    if (auto fallback{
            make->getAttrOfType<mlir::IntegerAttr>(kGroupPrivateAttrName)};
        fallback && kernels_) {
      GroupPrivateNext(fallback, loc);
    }
    if (!init && !(typeInfo && !ElementWidth(op) && !record)) {
      // array.unsafe_noinit's, or an empty array's: its elements not set.
      result = CallRuntime("merk_array_alloc", ptr,
          {make->getOperand(0),
              record ? mlir::Value{mlir::LLVM::ConstantOp::create(
                           rewriter_, loc, i64, kArrayRecordsCode)}
                     : MadeArrayWidth(op, typeInfo, loc),
              record ? recordBytes
                     : mlir::Value{mlir::LLVM::ConstantOp::create(
                           rewriter_, loc, i64, 0)}},
          loc);
    } else if (record) {
      result = CallRuntime("merk_array_new_bytes", ptr,
          {make->getOperand(0), RecordSlot(op, init, record, loc), recordBytes},
          loc);
    } else if (typeInfo && !ElementWidth(op)) {
      result = CallRuntime("merk_array_new_typed", ptr,
          {make->getOperand(0), InitialElement(init, loc), ToC(typeInfo, loc)},
          loc);
    } else {
      result = CallRuntime("merk_array_new", ptr,
          {make->getOperand(0), InitialElement(init, loc),
              MadeArrayWidth(op, typeInfo, loc)},
          loc);
    }
  } else if (mlir::isa<merk::ArraySizeOp>(op)) {
    result = ArraySizeOf(op->getOperand(0), loc);
  } else if (mlir::isa<merk::ArrayWordsOp>(op)) {
    // An array of records' words need its word 1, which a word array may
    // not have.
    result = CallRuntime(
        "merk_array_words", i64, {LoweredValue(op->getOperand(0), loc)}, loc);
  } else if (auto get{mlir::dyn_cast<merk::ArrayGetOp>(op)}) {
    std::optional<std::int64_t> width{ElementWidth(op)};
    mlir::Type type{Convert(op->getResult(0).getType())};
    mlir::Value array{LoweredValue(op->getOperand(0), loc)};
    mlir::Value typeInfo{OptionalOperand(get, 2)};
    if (record) {
      result = mlir::LLVM::LoadOp::create(rewriter_, loc, record,
          RecordAddress(array, op->getOperand(1), record, loc));
    } else if (!width && typeInfo) {
      result = FromWord(
          PolymorphicElement(op, array, op->getOperand(1), typeInfo, loc), type,
          loc);
    } else if (!width) {
      mlir::Value word{mlir::LLVM::CallOp::create(rewriter_, loc,
          ArrayElementFunc(/*store=*/false),
          mlir::ValueRange{array, op->getOperand(1)})
              .getResult()};
      result = FromWord(word, type, loc);
    } else if (*width != 0) {
      // Its bits, extended into an enumeration's word; a narrow float is
      // loaded as itself.
      mlir::Type loaded{mlir::isa<mlir::FloatType>(type)
              ? type
              : mlir::Type{rewriter_.getIntegerType(8 << (*width - 1))}};
      mlir::Value bits{mlir::LLVM::LoadOp::create(rewriter_, loc, loaded,
          ElementAddress(array, op->getOperand(1), *width, loc))};
      result = bits.getType() == type
          ? bits
          : mlir::LLVM::ZExtOp::create(rewriter_, loc, type, bits);
    } else {
      // A pointer is loaded as one, and a number as its bits, so that an
      // array of numbers does not go through pointers.
      mlir::Value word{mlir::LLVM::LoadOp::create(rewriter_, loc,
          mlir::isa<mlir::LLVM::LLVMPointerType>(type) ? type : mlir::Type{i64},
          ElementAddress(array, op->getOperand(1), 0, loc))};
      result = FromWord(word, type, loc);
    }
  } else if (auto set{mlir::dyn_cast<merk::ArraySetOp>(op)}) {
    std::optional<std::int64_t> width{ElementWidth(op)};
    mlir::Value element{op->getOperand(2)};
    mlir::Value array{LoweredValue(op->getOperand(0), loc)};
    mlir::Value typeInfo{OptionalOperand(set, 3)};
    if (record) {
      mlir::LLVM::StoreOp::create(rewriter_, loc, LoweredValue(element, loc),
          RecordAddress(array, op->getOperand(1), record, loc));
    } else if (!width && typeInfo) {
      PolymorphicStore(
          op, array, op->getOperand(1), ToWord(element, loc), typeInfo, loc);
    } else if (!width) {
      mlir::LLVM::CallOp::create(rewriter_, loc,
          ArrayElementFunc(/*store=*/true),
          mlir::ValueRange{array, op->getOperand(1), ToWord(element, loc)});
    } else if (*width != 0) {
      auto type{rewriter_.getIntegerType(8 << (*width - 1))};
      mlir::Value value{LoweredValue(element, loc)};
      if (value.getType() != type && !mlir::isa<mlir::FloatType>(value.getType())) {
        value = mlir::LLVM::TruncOp::create(rewriter_, loc, type, value);
      }
      mlir::LLVM::StoreOp::create(rewriter_, loc, value,
          ElementAddress(array, op->getOperand(1), *width, loc));
    } else {
      mlir::LLVM::StoreOp::create(rewriter_, loc,
          mlir::isa<mlir::LLVM::LLVMPointerType>(Convert(element.getType()))
              ? LoweredValue(element, loc)
              : ToBits(element, loc),
          ElementAddress(array, op->getOperand(1), 0, loc));
    }
    result = op->getOperand(0);
  } else if (auto fill{mlir::dyn_cast<merk::ArrayFillOp>(op)}) {
    mlir::Value typeInfo{OptionalOperand(fill, 4)};
    if (record) {
      result = CallRuntime("merk_array_fill_bytes", ptr,
          {op->getOperand(0), op->getOperand(1), op->getOperand(2),
              RecordSlot(op, op->getOperand(3), record, loc)},
          loc);
    } else if (typeInfo && !ElementWidth(op)) {
      result = CallRuntime("merk_array_fill_typed", ptr,
          {op->getOperand(0), op->getOperand(1), op->getOperand(2),
              ToWord(op->getOperand(3), loc), ToC(typeInfo, loc)},
          loc);
    } else {
      result = CallRuntime("merk_array_fill", ptr,
          {op->getOperand(0), op->getOperand(1), op->getOperand(2),
              ToWord(op->getOperand(3), loc)},
          loc);
    }
  } else if (mlir::isa<merk::ArrayCopyOp>(op)) {
    result = CallRuntime("merk_array_copy", ptr, {op->getOperand(0)}, loc);
  } else if (mlir::isa<merk::ArrayFromListOp>(op)) {
    auto fromList{mlir::cast<merk::ArrayFromListOp>(op)};
    mlir::Value typeInfo{OptionalOperand(fromList, 1)};
    mlir::Value tag{mlir::LLVM::ConstantOp::create(
        rewriter_, loc, i64, listTags_.lookup(op))};
    // A record's cells are unboxed by its type_info, which MLIRGen gives
    // for every element type of terms.
    if (typeInfo && (record || !ElementWidth(op))) {
      result = CallRuntime(fromList.getReversed()
              ? "merk_array_from_reverse_list_typed"
              : "merk_array_from_list_typed",
          ptr, {ToWord(fromList->getOperand(0), loc), tag, ToC(typeInfo, loc)},
          loc);
    } else {
      result =
          CallRuntime(fromList.getReversed() ? "merk_array_from_reverse_list"
                                             : "merk_array_from_list",
              ptr,
              {ToWord(fromList->getOperand(0), loc), tag,
                  MadeArrayWidth(op, typeInfo, loc)},
              loc);
    }
  } else {
    auto resize{mlir::cast<merk::ArrayResizeOp>(op)};
    mlir::Value init{OptionalOperand(resize, 2)};
    mlir::Value typeInfo{OptionalOperand(resize, 3)};
    if (record) {
      result = CallRuntime("merk_array_resize_bytes", ptr,
          {op->getOperand(0), op->getOperand(1),
              RecordSlot(op, init, record, loc), recordBytes},
          loc);
    } else if (typeInfo && !ElementWidth(op)) {
      result = CallRuntime("merk_array_resize_typed", ptr,
          {op->getOperand(0), op->getOperand(1), InitialElement(init, loc),
              ToC(typeInfo, loc)},
          loc);
    } else {
      result = CallRuntime("merk_array_resize", ptr,
          {op->getOperand(0), op->getOperand(1), InitialElement(init, loc)},
          loc);
    }
  }
  rewriter_.replaceOp(op, result);
}

mlir::LLVM::LLVMFuncOp Lowerer::ThrowFunc() {
  if (!throw_) {
    mlir::OpBuilder::InsertionGuard guard{rewriter_};
    rewriter_.setInsertionPointToEnd(module_.getBody());
    mlir::MLIRContext *context{module_.getContext()};
    // A device's runtime has its own (device.cpp).
    throw_ = mlir::LLVM::LLVMFuncOp::create(rewriter_, module_.getLoc(),
        device_ ? llvm::StringRef{"merk_device_uncaught_exception"}
                : llvm::StringRef{kThrowSymbol},
        mlir::LLVM::LLVMFunctionType::get(mlir::LLVM::LLVMVoidType::get(context),
            {mlir::LLVM::LLVMPointerType::get(context)}));
    throw_.setNoUnwind(true);
    throw_->setAttr("passthrough",
        rewriter_.getArrayAttr({rewriter_.getStringAttr("noreturn")}));
  }
  return throw_;
}

void Lowerer::LowerEntry(merk::EntryOp entry) {
  mlir::MLIRContext *context{entry.getContext()};
  mlir::Location loc{entry.getLoc()};
  rewriter_.setInsertionPoint(entry);
  auto func{mlir::LLVM::LLVMFuncOp::create(rewriter_, loc, kEntrySymbol,
      mlir::LLVM::LLVMFunctionType::get(
          mlir::LLVM::LLVMVoidType::get(context), {}))};
  mlir::Block *block{func.addEntryBlock(rewriter_)};
  rewriter_.setInsertionPointToStart(block);
  auto call{mlir::LLVM::CallOp::create(
      rewriter_, loc, funcs_.lookup(entry.getProc()), mlir::ValueRange{})};
  call.setCConv(cconv_);
  mlir::LLVM::ReturnOp::create(rewriter_, loc, mlir::ValueRange{});
  // The runtime's merk_mercury_messages is a weak 0, which this replaces.
  if (entry.getMercuryMessages()) {
    rewriter_.setInsertionPoint(entry);
    auto i32{rewriter_.getI32Type()};
    mlir::LLVM::GlobalOp::create(rewriter_, loc, i32, /*isConstant=*/true,
        mlir::LLVM::Linkage::External, "merk_mercury_messages",
        rewriter_.getI32IntegerAttr(1));
  }
  rewriter_.eraseOp(entry);
}

// Each merk.initialise's procedure is called by a C function of its own, as
// the entry's is, which a C constructor registers with the runtime, in the
// ops' order: the runtime calls them before main, or after it if final,
// since the runtime is not started when constructors run. Returns the
// constructor's name, if there are any.
std::optional<std::string> Lowerer::LowerInitialisers() {
  mlir::MLIRContext *context{module_.getContext()};
  auto ops{llvm::to_vector(module_.getOps<merk::InitialiseOp>())};
  if (ops.empty()) {
    return std::nullopt;
  }
  auto voidType{mlir::LLVM::LLVMVoidType::get(context)};
  auto ptr{mlir::LLVM::LLVMPointerType::get(context)};
  auto i32{rewriter_.getI32Type()};
  mlir::LLVM::LLVMFuncOp registerFunc{
      RuntimeFunc("merk_register_initialiser", voidType, {ptr, i32})};
  rewriter_.setInsertionPointToEnd(module_.getBody());
  std::string name{"merk.register_initialisers"};
  auto registrar{mlir::LLVM::LLVMFuncOp::create(rewriter_, module_.getLoc(),
      name, mlir::LLVM::LLVMFunctionType::get(voidType, {}),
      mlir::LLVM::Linkage::Internal)};
  mlir::Block *body{registrar.addEntryBlock(rewriter_)};
  for (merk::InitialiseOp op : ops) {
    mlir::Location loc{op.getLoc()};
    rewriter_.setInsertionPoint(registrar);
    std::string wrapperName{(op.getProc() + ".init").str()};
    auto wrapper{mlir::LLVM::LLVMFuncOp::create(rewriter_, loc, wrapperName,
        mlir::LLVM::LLVMFunctionType::get(voidType, {}),
        mlir::LLVM::Linkage::Internal)};
    mlir::Block *block{wrapper.addEntryBlock(rewriter_)};
    rewriter_.setInsertionPointToStart(block);
    auto call{mlir::LLVM::CallOp::create(
        rewriter_, loc, funcs_.lookup(op.getProc()), mlir::ValueRange{})};
    call.setCConv(cconv_);
    mlir::LLVM::ReturnOp::create(rewriter_, loc, mlir::ValueRange{});
    rewriter_.setInsertionPointToEnd(body);
    mlir::Value address{
        mlir::LLVM::AddressOfOp::create(rewriter_, loc, wrapper)};
    mlir::Value final{mlir::LLVM::ConstantOp::create(
        rewriter_, loc, i32, rewriter_.getI32IntegerAttr(op.getFinal()))};
    mlir::LLVM::CallOp::create(
        rewriter_, loc, registerFunc, mlir::ValueRange{address, final});
    rewriter_.eraseOp(op);
  }
  rewriter_.setInsertionPointToEnd(body);
  mlir::LLVM::ReturnOp::create(rewriter_, module_.getLoc(), mlir::ValueRange{});
  return name;
}

// Each merk.constructor's procedure is called by a C function of its own,
// as the entry's is, which llvm.mlir.global_ctors lists, with the one that
// registers the initialise and finalise directives' procedures.
void Lowerer::LowerConstructors() {
  mlir::MLIRContext *context{module_.getContext()};
  llvm::SmallVector<mlir::Attribute> ctors, priorities, data;
  if (std::optional<std::string> name{LowerInitialisers()}) {
    ctors.push_back(mlir::FlatSymbolRefAttr::get(context, *name));
    priorities.push_back(rewriter_.getI32IntegerAttr(65535));
    data.push_back(mlir::LLVM::ZeroAttr::get(context));
  }
  for (auto constructor :
      llvm::make_early_inc_range(module_.getOps<merk::ConstructorOp>())) {
    mlir::Location loc{constructor.getLoc()};
    rewriter_.setInsertionPoint(constructor);
    std::string name{(constructor.getProc() + ".c").str()};
    auto func{mlir::LLVM::LLVMFuncOp::create(rewriter_, loc, name,
        mlir::LLVM::LLVMFunctionType::get(
            mlir::LLVM::LLVMVoidType::get(context), {}),
        mlir::LLVM::Linkage::Internal)};
    mlir::Block *block{func.addEntryBlock(rewriter_)};
    rewriter_.setInsertionPointToStart(block);
    auto call{mlir::LLVM::CallOp::create(rewriter_, loc,
        funcs_.lookup(constructor.getProc()), mlir::ValueRange{})};
    call.setCConv(cconv_);
    mlir::LLVM::ReturnOp::create(rewriter_, loc, mlir::ValueRange{});
    ctors.push_back(mlir::FlatSymbolRefAttr::get(context, name));
    priorities.push_back(rewriter_.getI32IntegerAttr(65535));
    data.push_back(mlir::LLVM::ZeroAttr::get(context));
    rewriter_.eraseOp(constructor);
  }
  if (ctors.empty()) {
    return;
  }
  rewriter_.setInsertionPointToEnd(module_.getBody());
  mlir::LLVM::GlobalCtorsOp::create(rewriter_, module_.getLoc(),
      rewriter_.getArrayAttr(ctors), rewriter_.getArrayAttr(priorities),
      rewriter_.getArrayAttr(data));
}

// The address of the thread's heap, for LLVM's optimizer: it reads only
// thread state, so that calls of it merge, but it must be called again after
// anything that may write that state, as a call that may switch the process
// to another thread does. llvm.threadlocal.address would be merged across
// such calls. ExpandHeapAddresses replaces it after the optimizer.
mlir::LLVM::LLVMFuncOp Lowerer::HeapAddressFunc() {
  return ThreadAddressFunc(kHeapAddressSymbol);
}

// The address of the thread's trail pointer (runtime/trail.h), as the heap's.
mlir::LLVM::LLVMFuncOp Lowerer::TrailAddressFunc() {
  return ThreadAddressFunc(kTrailAddressSymbol);
}

mlir::LLVM::LLVMFuncOp Lowerer::ThreadAddressFunc(llvm::StringRef symbol) {
  auto ptr{mlir::LLVM::LLVMPointerType::get(module_.getContext())};
  mlir::LLVM::LLVMFuncOp func{RuntimeFunc(symbol, ptr, {})};
  func.setMemoryEffectsAttr(mlir::LLVM::MemoryEffectsAttr::get(
      module_.getContext(),
      {/*other=*/mlir::LLVM::ModRefInfo::NoModRef,
          /*argMem=*/mlir::LLVM::ModRefInfo::NoModRef,
          /*inaccessibleMem=*/mlir::LLVM::ModRefInfo::Ref,
          /*errnoMem=*/mlir::LLVM::ModRefInfo::NoModRef,
          /*targetMem0=*/mlir::LLVM::ModRefInfo::NoModRef,
          /*targetMem1=*/mlir::LLVM::ModRefInfo::NoModRef}));
  func.setNoUnwind(true);
  func.setWillReturn(true);
  return func;
}

// merk.free: only a GPU process's compile frees, by merk_device_free; the
// host's collector and a target region's arena need nothing.
llvm::LogicalResult Lowerer::LowerFree(merk::FreeOp free) {
  rewriter_.setInsertionPoint(free);
  if (kernels_ &&
      mlir::failed(FreeValue(LoweredValue(free.getValue(), free.getLoc()),
          free.getValue().getType(), free))) {
    return llvm::failure();
  }
  rewriter_.eraseOp(free);
  return llvm::success();
}

llvm::LogicalResult Lowerer::FreeValue(
    mlir::Value value, mlir::Type type, mlir::Operation *op) {
  mlir::Location loc{op->getLoc()};
  auto i64{rewriter_.getI64Type()};
  auto heap{HeapPointer()};
  mlir::Value cell;
  if (mlir::isa<merk::ArrayType, merk::StringType>(type)) {
    cell = value;
  } else if (mlir::isa<merk::RecordType>(type)) {
    // A record by value holds no pointer.
    return llvm::success();
  } else if (auto term{mlir::dyn_cast<merk::TermType>(type)};
      term && !LayoutOf(type) &&
      term.getName().starts_with("process.mailbox(")) {
    // A mailbox is process.mailbox's cell, untagged, though its type is
    // abstract outside the library (MLIRGenOpenMP.cpp, FlatCell): a
    // received one is its message's block.
    cell = value;
  } else if (mlir::isa<merk::TermType>(type)) {
    const TermLayout *layout{LayoutOf(type)};
    if (!layout) {
      return op->emitOpError("frees a term of a type with no merk.type_def");
    }
    if (layout->kind == TermLayout::Kind::Enum) {
      return llvm::success();
    }
    if (layout->kind == TermLayout::Kind::NoTag) {
      // The term is its one field.
      return FreeValue(value, layout->functors.front().fields.front(), op);
    }
    // The cell, from the term's word without its tag, or null for a
    // constant's word.
    mlir::Value word{
        mlir::LLVM::PtrToIntOp::create(rewriter_, loc, i64, value)};
    mlir::Value constant;
    for (const TermLayout::Functor &functor : layout->functors) {
      if (functor.arity != 0) {
        continue;
      }
      mlir::Value is{WordsEqual(word,
          mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, functor.value),
          loc)};
      constant = constant
          ? mlir::LLVM::OrOp::create(rewriter_, loc, constant, is).getResult()
          : is;
    }
    mlir::Value untagged{mlir::LLVM::AndOp::create(rewriter_, loc, word,
        mlir::LLVM::ConstantOp::create(
            rewriter_, loc, i64, ~static_cast<std::int64_t>(kTags - 1)))};
    if (constant) {
      untagged = mlir::LLVM::SelectOp::create(rewriter_, loc, constant,
          mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, 0), untagged);
    }
    cell = mlir::LLVM::IntToPtrOp::create(rewriter_, loc, heap, untagged);
  } else {
    return op->emitOpError("frees a value of type ")
        << type << ", which has no cell, array or string";
  }
  mlir::LLVM::CallOp::create(rewriter_, loc,
      RuntimeFunc("merk_device_free",
          mlir::LLVM::LLVMVoidType::get(module_.getContext()), {heap}),
      mlir::ValueRange{cell});
  return llvm::success();
}

// An allocation bumps the heap's pointer if the cell fits before its limit,
// and otherwise calls the runtime (runtime/heap.h). On an OpenMP device,
// which has no heap of ours, it calls the device's runtime, which takes the
// cell from the OpenMP device runtime's malloc (runtime/device).
void Lowerer::LowerAlloc(mrt::AllocOp alloc) {
  mlir::Location loc{alloc.getLoc()};
  auto ptr{mlir::LLVM::LLVMPointerType::get(module_.getContext())};
  auto cellPointer{HeapPointer()};
  auto i64{rewriter_.getI64Type()};
  std::int64_t bytes{8 * static_cast<std::int64_t>(alloc.getWords())};
  if (device_) {
    rewriter_.setInsertionPoint(alloc);
    rewriter_.replaceOp(alloc,
        mlir::LLVM::CallOp::create(rewriter_, loc,
            RuntimeFunc("merk_device_alloc", cellPointer, {i64}),
            mlir::ValueRange{
                mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, bytes)})
            .getResult());
    return;
  }
  // Found before the split, as it is before the allocation.
  merk::LiveOp live{LiveBefore(alloc)};
  mlir::Block *before{alloc->getBlock()};
  mlir::Block *after{rewriter_.splitBlock(before, alloc->getIterator())};
  mlir::Value cell{after->addArgument(cellPointer, loc)};
  rewriter_.replaceAllUsesWith(alloc.getResult(), cell);
  rewriter_.eraseOp(alloc);
  mlir::Block *fast{rewriter_.createBlock(after)};
  mlir::Block *slow{rewriter_.createBlock(after)};
  rewriter_.setInsertionPointToEnd(before);
  auto heapType{mlir::LLVM::LLVMStructType::getLiteral(
      module_.getContext(), {ptr, ptr})};
  mlir::Value heap{mlir::LLVM::CallOp::create(
      rewriter_, loc, HeapAddressFunc(), mlir::ValueRange{})
          .getResult()};
  // Loaded as heap pointers, so that a cell's pointer never has to be cast.
  mlir::Value next{
      mlir::LLVM::LoadOp::create(rewriter_, loc, cellPointer, heap, 8)};
  mlir::Value end{mlir::LLVM::GEPOp::create(rewriter_, loc, cellPointer,
      rewriter_.getI8Type(), next,
      llvm::ArrayRef<mlir::LLVM::GEPArg>{static_cast<std::int32_t>(bytes)})};
  mlir::Value limit{mlir::LLVM::LoadOp::create(rewriter_, loc, cellPointer,
      mlir::LLVM::GEPOp::create(rewriter_, loc, ptr, heapType, heap,
          llvm::ArrayRef<mlir::LLVM::GEPArg>{0, 1}),
      8)};
  mlir::Value fits{mlir::LLVM::ICmpOp::create(
      rewriter_, loc, mlir::LLVM::ICmpPredicate::ule, end, limit)};
  mlir::LLVM::CondBrOp::create(rewriter_, loc, fits, fast, mlir::ValueRange{},
      slow, mlir::ValueRange{}, std::make_pair(2000u, 1u));
  rewriter_.setInsertionPointToStart(fast);
  mlir::LLVM::StoreOp::create(rewriter_, loc, end, heap, 8);
  mlir::LLVM::BrOp::create(rewriter_, loc, mlir::ValueRange{next}, after);
  rewriter_.setInsertionPointToStart(slow);
  auto slowCall{mlir::LLVM::CallOp::create(rewriter_, loc,
      RuntimeFunc("merk_alloc_slow", cellPointer, {i64}),
      mlir::ValueRange{
          mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, bytes)})};
  mlir::Value slowCell{slowCall.getResult()};
  AttachLive(live, slowCall);
  mlir::LLVM::BrOp::create(rewriter_, loc, mlir::ValueRange{slowCell}, after);
}

// A tag is added to a cell's address, and a field is at its word's offset,
// so that a field of a tagged pointer is one getelementptr from it.
mlir::Value Lowerer::OffsetBytes(
    mlir::Value address, std::int64_t bytes, mlir::Location loc) {
  if (bytes == 0) {
    return address;
  }
  return mlir::LLVM::GEPOp::create(rewriter_, loc, Convert(address.getType()),
      rewriter_.getI8Type(), address,
      llvm::ArrayRef<mlir::LLVM::GEPArg>{static_cast<std::int32_t>(bytes)});
}

void Lowerer::LowerMrt() {
  auto i64{rewriter_.getI64Type()};
  llvm::SmallVector<mlir::Operation *> ops;
  module_.walk([&](mlir::Operation *op) {
    if (mlir::isa_and_present<mrt::MrtDialect>(op->getDialect())) {
      ops.push_back(op);
    }
  });
  for (mlir::Operation *op : ops) {
    mlir::Location loc{op->getLoc()};
    rewriter_.setInsertionPoint(op);
    llvm::TypeSwitch<mlir::Operation *>(op)
        .Case([&](mrt::AllocOp alloc) { LowerAlloc(alloc); })
        .Case([&](mrt::TagOp tag) {
          rewriter_.replaceOp(tag,
              OffsetBytes(
                  tag.getCell(), static_cast<std::int64_t>(tag.getTag()), loc));
        })
        .Case([&](mrt::UntagOp untag) {
          rewriter_.replaceOp(untag,
              OffsetBytes(untag.getTerm(),
                  -static_cast<std::int64_t>(untag.getTag()), loc));
        })
        .Case([&](mrt::PrimaryTagOp tag) {
          mlir::Value word{mlir::LLVM::PtrToIntOp::create(
              rewriter_, loc, i64, tag.getTerm())};
          rewriter_.replaceOpWithNewOp<mlir::LLVM::AndOp>(tag, word,
              mlir::LLVM::ConstantOp::create(rewriter_, loc, i64, kTags - 1));
        })
        .Case([&](mrt::FieldLoadOp load) {
          // A narrow field is its whole word (Type representation, "Words").
          mlir::Type type{load.getValue().getType()};
          mlir::Value address{OffsetBytes(load.getCell(),
              8 * static_cast<std::int64_t>(load.getWord()), loc)};
          if (IsNarrow(type)) {
            mlir::Value word{
                mlir::LLVM::LoadOp::create(rewriter_, loc, i64, address, 8)};
            rewriter_.replaceOp(
                load, FromFieldWord(rewriter_, loc, type, word));
          } else {
            rewriter_.replaceOpWithNewOp<mlir::LLVM::LoadOp>(
                load, type, address, 8);
          }
        })
        .Case([&](mrt::FieldStoreOp store) {
          mlir::Value value{store.getValue()};
          if (IsNarrow(value.getType())) {
            value = ToBits(value, loc);
          }
          mlir::LLVM::StoreOp::create(rewriter_, loc, value,
              OffsetBytes(store.getCell(),
                  8 * static_cast<std::int64_t>(store.getWord()), loc),
              8);
          rewriter_.eraseOp(store);
        });
  }
}

// Reports an operation that does `what`, which needs the host's runtime, if it
// would run on a device: in a target region or a procedure one calls, or
// anywhere in a compile of GPU processes' kernels (`kernels`), which keeps
// only what they reach. Whether it did.
static bool RejectOnDevice(
    mlir::Operation *op, llvm::StringRef what, bool kernels = false) {
  auto proc{op->getParentOfType<merk::ProcOp>()};
  if (!kernels && !op->getParentOfType<mlir::omp::TargetOp>() &&
      !(proc && proc->getDiscardableAttr("omp.declare_target"))) {
    return false;
  }
  auto module{op->getParentOfType<mlir::ModuleOp>()};
  mlir::InFlightDiagnostic diagnostic{op->emitOpError(what)
      << ", which cannot be done " << DevicePlace(module) << " yet"};
  NoteReachedFrom(diagnostic, proc);
  return true;
}

// Whether `use` is one of `call`'s arguments, not the function it calls
// through a pointer or an operand bundle's.
bool IsArgument(mlir::LLVM::CallOp call, mlir::OpOperand &use) {
  mlir::OperandRange arguments{call.getArgOperands()};
  unsigned index{use.getOperandNumber()};
  return !arguments.empty() && index >= arguments.getBeginOperandIndex() &&
      index < arguments.getBeginOperandIndex() + arguments.size();
}

// The stack slot that `address` is in, through offsets and casts, if it is
// in one.
mlir::LLVM::AllocaOp SlotOf(mlir::Value address) {
  while (true) {
    mlir::Operation *op{address.getDefiningOp()};
    if (auto alloca{mlir::dyn_cast_or_null<mlir::LLVM::AllocaOp>(op)}) {
      return alloca;
    }
    if (auto gep{mlir::dyn_cast_or_null<mlir::LLVM::GEPOp>(op)}) {
      address = gep.getBase();
    } else if (auto cast{
                   mlir::dyn_cast_or_null<mlir::LLVM::AddrSpaceCastOp>(op)}) {
      address = cast.getArg();
    } else {
      return nullptr;
    }
  }
}

// Whether the address of one of `func`'s stack slots may outlive one of its
// `tails`: it reaches a tail call, memory other than its stack slots, or
// anything but loads, stores, memsets, copies and other calls, through
// offsets and casts, as when a process's entry passes its kind the mailbox
// it builds on the stack (MLIRGenProcesses.cpp). An address stored in a
// stack slot, as a continuation's environment holds the one it is nested
// in, goes where what is loaded from that slot goes. Another call may take a
// slot, since a callee keeps no pointer into its caller's frame once it
// returns, and it returns before the tail call. Lowering sees allocations of
// the merk dialect, which become stack slots later, so CallCode cannot
// tell.
bool FrameEscapes(
    mlir::LLVM::LLVMFuncOp func, llvm::ArrayRef<mlir::LLVM::CallOp> tails) {
  llvm::SmallVector<mlir::Value> worklist;
  func.walk([&](mlir::LLVM::AllocaOp alloca) {
    worklist.push_back(alloca.getResult());
  });
  // The loads from each stack slot, and the slots that hold addresses of
  // slots, whose loads are followed.
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<mlir::Value>> loads;
  func.walk([&](mlir::LLVM::LoadOp load) {
    if (mlir::LLVM::AllocaOp slot{SlotOf(load.getAddr())}) {
      loads[slot].push_back(load.getResult());
    }
  });
  llvm::SmallPtrSet<mlir::Operation *, 8> holding;
  llvm::DenseSet<mlir::Value> seen;
  while (!worklist.empty()) {
    mlir::Value address{worklist.pop_back_val()};
    if (!seen.insert(address).second) {
      continue;
    }
    for (mlir::OpOperand &use : address.getUses()) {
      mlir::Operation *user{use.getOwner()};
      if (mlir::isa<mlir::LLVM::AddrSpaceCastOp, mlir::LLVM::GEPOp>(user)) {
        worklist.push_back(user->getResult(0));
      } else if (mlir::isa<mlir::LLVM::LoadOp, mlir::LLVM::MemsetOp,
                     mlir::LLVM::MemcpyOp, mlir::LLVM::MemmoveOp>(user)) {
        // These read or write the slot's bytes, as a record's slot is
        // zeroed for its padding (RecordSlot), not its address.
        continue;
      } else if (auto store{mlir::dyn_cast<mlir::LLVM::StoreOp>(user)}) {
        if (store.getAddr() == address) {
          continue;
        }
        mlir::LLVM::AllocaOp slot{SlotOf(store.getAddr())};
        if (!slot) {
          return true;
        }
        if (holding.insert(slot).second) {
          worklist.append(loads[slot]);
        }
      } else if (auto call{mlir::dyn_cast<mlir::LLVM::CallOp>(user)};
          call && !llvm::is_contained(tails, call) && IsArgument(call, use)) {
        continue;
      } else {
        return true;
      }
    }
  }
  return false;
}

// The tail calls of a function whose frame may outlive them become ordinary
// calls, as a musttail call ends the caller's frame before the callee runs,
// and so do those in a region of an operation, such as OpenMP's, which do
// not end the function.
void DropTailCallsFromEscapingFrames(mlir::ModuleOp module) {
  for (auto func : module.getOps<mlir::LLVM::LLVMFuncOp>()) {
    llvm::SmallVector<mlir::LLVM::CallOp> tails;
    func.walk([&](mlir::LLVM::CallOp call) {
      if (call.getTailCallKind() == mlir::LLVM::TailCallKind::MustTail ||
          call->hasAttr(kTailOfOtherTypeAttrName)) {
        tails.push_back(call);
      }
    });
    bool escapes{!tails.empty() && FrameEscapes(func, tails)};
    for (mlir::LLVM::CallOp call : tails) {
      if (escapes || call->getParentOp() != func.getOperation()) {
        call.setTailCallKind(mlir::LLVM::TailCallKind::None);
        call->removeAttr(kTailOfOtherTypeAttrName);
      }
    }
  }
}

// The representative of `n`'s group in the forest `parent`.
unsigned FindGroup(llvm::SmallVectorImpl<unsigned> &parent, unsigned n) {
  while (parent[n] != n) {
    n = parent[n] = parent[parent[n]];
  }
  return n;
}

// On a target without the tail calling convention, as an AMD GPU, LLVM takes
// a musttail call only between functions of one type, and Merkurius relies on
// tail calls between procedures (design document, "Calling convention"), as
// a process's states that call each other last. So the functions that calls
// marked by CallCode join, directly or through others, each a group, get one
// type: for each parameter type, as many parameters as the function of the
// group that has the most, in the order the types first appear, a function's
// own in the order it has them, the rest poison at its calls. Then each
// marked call is musttail, which AMDGPU makes a jump. The musttail calls
// that CallCode made, between functions of one type, join groups too, so
// that they stay so. Only groups of functions that are called directly and
// not visible outside the module change, as a closure's entry is called
// through a pointer and another module calls an exported procedure by its
// type; a marked call in another group stays an ordinary call, which
// WarnGpuRecursion reports if it may recurse. The result types of a marked
// call and of its caller are one already, as the call's results are the
// caller's.
void UnifyTailCallTypes(mlir::ModuleOp module) {
  llvm::SmallVector<mlir::LLVM::LLVMFuncOp> functions;
  llvm::StringMap<unsigned> numbers;
  for (auto func : module.getOps<mlir::LLVM::LLVMFuncOp>()) {
    if (!func.isExternal()) {
      numbers[func.getSymName()] = functions.size();
      functions.push_back(func);
    }
  }
  // Which functions may change type: those whose every use is a direct call
  // and that only the module sees.
  llvm::SmallVector<bool> changeable(functions.size());
  for (auto [n, func] : llvm::enumerate(functions)) {
    mlir::LLVM::Linkage linkage{func.getLinkage()};
    changeable[n] = !func.isVarArg() &&
        (linkage == mlir::LLVM::Linkage::Private ||
            linkage == mlir::LLVM::Linkage::Internal);
  }
  if (std::optional<mlir::SymbolTable::UseRange> uses{
          mlir::SymbolTable::getSymbolUses(module.getOperation())}) {
    for (const mlir::SymbolTable::SymbolUse &use : *uses) {
      auto known{numbers.find(use.getSymbolRef().getRootReference())};
      if (known == numbers.end()) {
        continue;
      }
      auto call{mlir::dyn_cast<mlir::LLVM::CallOp>(use.getUser())};
      if (!call || call.getCallee() != known->first()) {
        changeable[known->second] = false;
      }
    }
  } else {
    return;
  }
  // The groups, as a forest of each function's representative.
  llvm::SmallVector<unsigned> parent(functions.size());
  for (unsigned n = 0; n < parent.size(); ++n) {
    parent[n] = n;
  }
  llvm::SmallVector<mlir::LLVM::CallOp> marked;
  module.walk([&](mlir::LLVM::CallOp call) {
    bool isMarked{call->hasAttr(kTailOfOtherTypeAttrName)};
    if (isMarked) {
      marked.push_back(call);
    } else if (call.getTailCallKind() != mlir::LLVM::TailCallKind::MustTail) {
      return;
    }
    auto caller{call->getParentOfType<mlir::LLVM::LLVMFuncOp>()};
    std::optional<llvm::StringRef> callee{call.getCallee()};
    auto from{numbers.find(caller.getSymName())};
    auto to{callee ? numbers.find(*callee) : numbers.end()};
    if (from == numbers.end() || to == numbers.end()) {
      return;
    }
    mlir::LLVM::LLVMFuncOp target{functions[to->second]};
    if (isMarked &&
        (!changeable[from->second] || !changeable[to->second] ||
            caller.getCConv() != target.getCConv() ||
            caller.getFunctionType().getReturnType() !=
                target.getFunctionType().getReturnType())) {
      return;
    }
    parent[FindGroup(parent, from->second)] = FindGroup(parent, to->second);
  });
  llvm::MapVector<unsigned, llvm::SmallVector<unsigned>> groups;
  for (unsigned n = 0; n < functions.size(); ++n) {
    groups[FindGroup(parent, n)].push_back(n);
  }
  for (auto &[root, members] : groups) {
    if (members.size() < 2 ||
        llvm::any_of(members, [&](unsigned n) { return !changeable[n]; }) ||
        llvm::all_of(members, [&](unsigned n) {
          return functions[n].getFunctionType() ==
              functions[members.front()].getFunctionType();
        })) {
      continue;
    }
    // The group's parameters: each type's first slot, and how many.
    llvm::MapVector<mlir::Type, unsigned> most;
    for (unsigned n : members) {
      llvm::SmallDenseMap<mlir::Type, unsigned> count;
      for (mlir::Type type : functions[n].getFunctionType().getParams()) {
        unsigned &slots{most[type]};
        slots = std::max(slots, ++count[type]);
      }
    }
    llvm::SmallDenseMap<mlir::Type, unsigned> first;
    llvm::SmallVector<mlir::Type> params;
    for (auto [type, slots] : most) {
      first[type] = params.size();
      params.append(slots, type);
    }
    for (unsigned n : members) {
      mlir::LLVM::LLVMFuncOp func{functions[n]};
      mlir::LLVM::LLVMFunctionType old{func.getFunctionType()};
      // Where each of its parameters goes among the group's.
      llvm::SmallVector<unsigned> slot;
      llvm::SmallDenseMap<mlir::Type, unsigned> count;
      for (mlir::Type type : old.getParams()) {
        slot.push_back(first[type] + count[type]++);
      }
      mlir::Block &entry{func.getBody().front()};
      unsigned oldCount{entry.getNumArguments()};
      for (mlir::Type type : params) {
        entry.addArgument(type, func.getLoc());
      }
      for (unsigned i = 0; i < oldCount; ++i) {
        entry.getArgument(i).replaceAllUsesWith(
            entry.getArgument(oldCount + slot[i]));
      }
      entry.eraseArguments(0, oldCount);
      func.setFunctionType(mlir::LLVM::LLVMFunctionType::get(
          old.getReturnType(), params, false));
      func.removeArgAttrsAttr();
      // Its calls pass their arguments in its slots.
      mlir::SymbolTable::UseRange uses{
          *mlir::SymbolTable::getSymbolUses(func, module)};
      for (const mlir::SymbolTable::SymbolUse &use : uses) {
        auto call{mlir::cast<mlir::LLVM::CallOp>(use.getUser())};
        mlir::OpBuilder builder{call};
        llvm::SmallVector<mlir::Value> arguments(params.size());
        for (auto [i, argument] : llvm::enumerate(call.getArgOperands())) {
          arguments[slot[i]] = argument;
        }
        for (auto [i, type] : llvm::enumerate(params)) {
          if (!arguments[i]) {
            arguments[i] =
                mlir::LLVM::PoisonOp::create(builder, call.getLoc(), type);
          }
        }
        call.getCalleeOperandsMutable().assign(arguments);
        call.removeArgAttrsAttr();
      }
    }
  }
  for (mlir::LLVM::CallOp call : marked) {
    call->removeAttr(kTailOfOtherTypeAttrName);
    auto caller{call->getParentOfType<mlir::LLVM::LLVMFuncOp>()};
    std::optional<llvm::StringRef> callee{call.getCallee()};
    auto to{callee ? numbers.find(*callee) : numbers.end()};
    if (to != numbers.end() &&
        functions[to->second].getFunctionType() == caller.getFunctionType() &&
        functions[to->second].getCConv() == caller.getCConv()) {
      call.setTailCallKind(mlir::LLVM::TailCallKind::MustTail);
    }
  }
}

namespace {
// A value of another type, through its word.
mlir::Value CoerceTo(mlir::OpBuilder &builder, mlir::Location loc,
    mlir::Value value, mlir::Type type) {
  if (value.getType() == type) {
    return value;
  }
  auto word{merk::WordType::get(builder.getContext())};
  if (value.getType() != word) {
    value = merk::ToWordOp::create(builder, loc, word, value);
  }
  if (type != word) {
    value = merk::FromWordOp::create(builder, loc, type, value);
  }
  return value;
}

// The module's procedure of that name, or a private declaration of one.
merk::ProcOp ProcNamed(mlir::ModuleOp module, llvm::StringRef name,
    mlir::FunctionType type, merk::Determinism determinism) {
  if (auto proc{module.lookupSymbol<merk::ProcOp>(name)}) {
    return proc;
  }
  mlir::OpBuilder builder{module.getBodyRegion()};
  builder.setInsertionPointToEnd(module.getBody());
  auto proc{
      merk::ProcOp::create(builder, module.getLoc(), name, type, determinism)};
  proc.setPrivate();
  return proc;
}

// The closure entry of a receive's matcher: it takes the closure and the
// message's word, and calls the matcher with the closure's captured values
// and the message, in the types the matcher takes.
merk::ProcOp MatcherEntry(mlir::ModuleOp module, merk::ProcOp matcher) {
  std::string name{matcher.getSymName().str() + "$receive"};
  if (auto entry{module.lookupSymbol<merk::ProcOp>(name)}) {
    return entry;
  }
  mlir::MLIRContext *context{module.getContext()};
  auto word{merk::WordType::get(context)};
  mlir::OpBuilder builder{module.getBodyRegion()};
  builder.setInsertionPointToEnd(module.getBody());
  mlir::Location loc{matcher.getLoc()};
  auto entry{merk::ProcOp::create(builder, loc, name,
      builder.getFunctionType({merk::ClosureType::get(context), word}, {word}),
      merk::Determinism::Semidet)};
  entry.setPrivate();
  mlir::Block *block{entry.addEntryBlock()};
  builder.setInsertionPointToStart(block);
  mlir::FunctionType type{matcher.getFunctionType()};
  llvm::SmallVector<mlir::Value> inputs;
  for (unsigned i{0}; i + 1 < type.getNumInputs(); ++i) {
    mlir::Value captured{merk::ClosureWordOp::create(builder, loc, word,
        block->getArgument(0), static_cast<std::int64_t>(i))};
    inputs.push_back(CoerceTo(builder, loc, captured, type.getInput(i)));
  }
  inputs.push_back(
      CoerceTo(builder, loc, block->getArgument(1), type.getInputs().back()));
  auto call{merk::CallOp::create(
      builder, loc, type.getResults(), matcher.getSymName(), inputs)};
  merk::SucceedOp::create(builder, loc,
      mlir::ValueRange{CoerceTo(builder, loc, call.getResult(0), word)});
  return entry;
}

// A matcher as a select calls it (LowerSelect): with its captured values as
// it takes them, and the message's word, which it makes the message's type
// here, before records are made, so that a flat record's is unboxed from
// its block as any received message's is; and giving a word, as a plain
// receive's matcher may give a value of another type. LLVM inlines it into
// the select's loop. The matcher itself if it takes and gives words.
merk::ProcOp SelectEntry(mlir::ModuleOp module, merk::ProcOp matcher) {
  mlir::MLIRContext *context{module.getContext()};
  auto word{merk::WordType::get(context)};
  mlir::FunctionType type{matcher.getFunctionType()};
  if (type.getInputs().back() == word && type.getResult(0) == word) {
    return matcher;
  }
  std::string name{matcher.getSymName().str() + "$select"};
  if (auto entry{module.lookupSymbol<merk::ProcOp>(name)}) {
    return entry;
  }
  mlir::OpBuilder builder{module.getBodyRegion()};
  builder.setInsertionPointToEnd(module.getBody());
  mlir::Location loc{matcher.getLoc()};
  llvm::SmallVector<mlir::Type> inputs{type.getInputs().drop_back()};
  inputs.push_back(word);
  auto entry{merk::ProcOp::create(builder, loc, name,
      builder.getFunctionType(inputs, {word}), merk::Determinism::Semidet)};
  entry.setPrivate();
  mlir::Block *block{entry.addEntryBlock()};
  builder.setInsertionPointToStart(block);
  llvm::SmallVector<mlir::Value> arguments{block->getArguments().drop_back()};
  arguments.push_back(CoerceTo(
      builder, loc, block->getArguments().back(), type.getInputs().back()));
  auto call{merk::CallOp::create(
      builder, loc, type.getResults(), matcher.getSymName(), arguments)};
  merk::SucceedOp::create(builder, loc,
      mlir::ValueRange{CoerceTo(builder, loc, call.getResult(0), word)});
  return entry;
}

// A matcher as a GPU process's select calls it (LowerSelect): a copy of it
// that takes the message's word, which it makes the message's type at its
// start as SelectEntry does, and gives the value it made, of `type`,
// rather than its word. A value given as a word would be boxed in a cell
// of its own if it is a flat record, as the arms of most receive goals
// are, and the select would make a block for each message it selects;
// given as it is, a record comes back in registers, and a cell is one
// that the free pass sees made (Frees.cpp). Its name is the matcher's with
// `$value`. Null if a success of the matcher gives anything but a value of
// `type` as its word.
merk::ProcOp TypedSelectEntry(
    mlir::ModuleOp module, merk::ProcOp matcher, mlir::Type type) {
  mlir::MLIRContext *context{module.getContext()};
  auto word{merk::WordType::get(context)};
  mlir::FunctionType matcherType{matcher.getFunctionType()};
  if (matcher.isExternal() || matcherType.getNumResults() != 1 ||
      matcherType.getResult(0) != word || matcherType.getNumInputs() == 0) {
    return {};
  }
  bool ok{true};
  matcher.walk([&](merk::SucceedOp succeed) {
    auto toWord{succeed.getOutputs().size() == 1
            ? succeed.getOutputs()[0].getDefiningOp<merk::ToWordOp>()
            : merk::ToWordOp{}};
    ok = ok && toWord && toWord->getOperand(0).getType() == type;
  });
  if (!ok) {
    return {};
  }
  std::string name{matcher.getSymName().str() + "$value"};
  if (auto entry{module.lookupSymbol<merk::ProcOp>(name)}) {
    return entry;
  }
  mlir::OpBuilder builder{module.getBodyRegion()};
  builder.setInsertionPointAfter(matcher);
  auto entry{mlir::cast<merk::ProcOp>(builder.clone(*matcher))};
  entry.setSymName(name);
  entry.setPrivate();
  llvm::SmallVector<mlir::Type> inputs{matcherType.getInputs().drop_back()};
  inputs.push_back(word);
  entry->setAttr(entry.getFunctionTypeAttrName(),
      mlir::TypeAttr::get(builder.getFunctionType(inputs, {type})));
  // The message, from its word.
  mlir::Block &block{entry.getBody().front()};
  mlir::BlockArgument message{block.getArguments().back()};
  mlir::Type messageType{message.getType()};
  if (messageType != word) {
    message.setType(word);
    builder.setInsertionPointToStart(&block);
    auto typed{merk::FromWordOp::create(
        builder, matcher.getLoc(), messageType, message)};
    message.replaceAllUsesExcept(typed, typed);
  }
  entry.walk([&](merk::SucceedOp succeed) {
    auto toWord{succeed.getOutputs()[0].getDefiningOp<merk::ToWordOp>()};
    succeed->setOperand(0, toWord->getOperand(0));
    if (toWord->use_empty()) {
      toWord->erase();
    }
  });
  return entry;
}

// A receive's timeout's milliseconds, -1 for infinity, as
// library/process.m's milliseconds has them, made where the builder is.
mlir::Value ReceiveMilliseconds(
    mlir::OpBuilder &builder, merk::ReceiveOp receive) {
  mlir::MLIRContext *context{builder.getContext()};
  mlir::Location loc{receive.getLoc()};
  auto i64{builder.getI64Type()};
  auto timeoutCases{builder.getArrayAttr(
      {builder.getArrayAttr({merk::FunctorAttr::get(context, "infinity", 0)}),
          builder.getArrayAttr(
              {merk::FunctorAttr::get(context, "after", 1)})})};
  auto milliseconds{merk::SwitchOp::create(builder, loc, mlir::TypeRange{i64},
      receive.getTimeout(), timeoutCases, /*canFail=*/false)};
  {
    mlir::OpBuilder::InsertionGuard guard{builder};
    builder.setInsertionPointToStart(
        &milliseconds->getRegion(0).emplaceBlock());
    merk::YieldOp::create(builder, loc,
        mlir::ValueRange{mlir::arith::ConstantOp::create(
            builder, loc, i64, builder.getI64IntegerAttr(-1))});
    builder.setInsertionPointToStart(
        &milliseconds->getRegion(1).emplaceBlock());
    auto after{merk::DeconstructOp::create(builder, loc, mlir::TypeRange{i64},
        receive.getTimeout(), merk::FunctorAttr::get(context, "after", 1))};
    merk::YieldOp::create(builder, loc,
        mlir::ValueRange{
            mlir::arith::MaxSIOp::create(builder, loc, after.getResult(0),
                mlir::arith::ConstantOp::create(
                    builder, loc, i64, builder.getI64IntegerAttr(0)))});
  }
  return milliseconds->getResult(0);
}

// A plain receive whose code generation gave its ring kind, of any
// (MLIRGenOpenMP.cpp, ReceiveInTarget): the device runtime's receive,
// merk_device_receive, merk_device_receive_array or
// merk_device_receive_term with the type_info, which fails at the timeout,
// in a condition that makes message or timeout. On a device, or in a
// target region on the host, whose runtime has these too.
void ExpandDirectReceive(mlir::OpBuilder &builder, merk::ReceiveOp receive,
    std::int64_t kind) {
  mlir::MLIRContext *context{builder.getContext()};
  mlir::Location loc{receive.getLoc()};
  auto word{merk::WordType::get(context)};
  builder.setInsertionPoint(receive);
  llvm::SmallVector<mlir::Value> operands{receive.getMailboxes().front(),
      ReceiveMilliseconds(builder, receive)};
  // A copied term's type_info, as a C pointer (MLIRGenOpenMP.cpp,
  // MessageTypeInfo).
  if (kind == 2) {
    operands.push_back(mlir::UnrealizedConversionCastOp::create(builder, loc,
        mlir::LLVM::LLVMPointerType::get(context),
        receive.getMessageInfos().front())
                           .getResult(0));
  }
  auto received{merk::ForeignCallOp::create(builder, loc,
      mlir::TypeRange{builder.getI1Type(), word},
      kind == 1        ? "merk_device_receive_array"
          : kind == 2 ? "merk_device_receive_term"
                      : "merk_device_receive",
      operands, /*can_fail=*/true)};
  auto termType{mlir::cast<merk::TermType>(receive.getResult().getType())};
  mlir::Type message{
      receive->getAttrOfType<mlir::TypeAttr>("merk.arms_type").getValue()};
  auto ite{merk::IteOp::create(builder, loc, mlir::TypeRange{termType})};
  {
    mlir::OpBuilder::InsertionGuard guard{builder};
    builder.setInsertionPointToStart(&ite.getCondition().emplaceBlock());
    merk::GuardOp::create(builder, loc, received.getResult(0));
    merk::YieldOp::create(builder, loc, mlir::ValueRange{});
    builder.setInsertionPointToStart(&ite.getThenRegion().emplaceBlock());
    mlir::Value value{
        merk::FromWordOp::create(builder, loc, message, received.getResult(1))};
    merk::YieldOp::create(builder, loc,
        mlir::ValueRange{merk::ConstructOp::create(builder, loc, termType,
            merk::FunctorAttr::get(context, "message", 1),
            mlir::ValueRange{value})});
    builder.setInsertionPointToStart(&ite.getElseRegion().emplaceBlock());
    merk::YieldOp::create(builder, loc,
        mlir::ValueRange{merk::ConstructOp::create(builder, loc, termType,
            merk::FunctorAttr::get(context, "timeout", 0),
            mlir::ValueRange{})});
  }
  receive.getResult().replaceAllUsesWith(ite.getResult(0));
  receive->erase();
}

// Whether a receive is the device runtime's (ExpandDirectReceive).
bool IsDirectReceive(merk::ReceiveOp receive) {
  return receive.getPlain() && receive->hasAttr("merk.ring_kinds");
}

// Each receive that is the device runtime's (ExpandDirectReceive).
void ExpandDirectReceives(mlir::ModuleOp module) {
  llvm::SmallVector<merk::ReceiveOp> direct;
  module.walk([&](merk::ReceiveOp op) {
    if (IsDirectReceive(op)) {
      direct.push_back(op);
    }
  });
  mlir::OpBuilder builder{module.getContext()};
  for (merk::ReceiveOp op : direct) {
    ExpandDirectReceive(builder, op,
        op->getAttrOfType<mlir::DenseI64ArrayAttr>("merk.ring_kinds")[0]);
  }
}

// A merk.send (docs/INPROGRESS.md, Concurrency in merk, step 2). With a
// message type, which code generation gives a send that a device runs
// (MLIRGenOpenMP.cpp, SendInTarget), it is the device runtime's in any
// compile: merk_device_send of the message as a word,
// merk_device_send_array of an array's pointer, or merk_device_send_term
// with the type_info as a C pointer, each with the handle and the key of
// the type's name (merk::SendOp::Key). Any
// other is, on the host, the runtime's merk_send with the handle's cell,
// the type_info and the message as a word, which sends as the library's
// send does; on a device, the library's call, process.send/4, in code
// that the device does not run, as it rejects any that it does.
void ExpandSend(mlir::OpBuilder &builder, merk::SendOp send, bool device) {
  mlir::MLIRContext *context{builder.getContext()};
  mlir::Location loc{send.getLoc()};
  auto word{merk::WordType::get(context)};
  auto i64{builder.getI64Type()};
  auto pointer{mlir::LLVM::LLVMPointerType::get(context)};
  auto mailboxType{merk::TermType::get(context, "process.mailbox(T0)")};
  builder.setInsertionPoint(send);
  if (std::optional<std::int64_t> kind{send.getRingKind()}) {
    llvm::SmallVector<mlir::Value> operands{send.getMailbox(),
        mlir::arith::ConstantOp::create(
            builder, loc, i64,
            builder.getI64IntegerAttr(static_cast<std::int64_t>(
                merk::SendOp::Key(*send.getMessageType())))),
        *kind == 1 ? mlir::UnrealizedConversionCastOp::create(
                         builder, loc, pointer, send.getMessage())
                         .getResult(0)
                   : CoerceTo(builder, loc, send.getMessage(), word)};
    if (*kind == 2) {
      operands.push_back(mlir::UnrealizedConversionCastOp::create(
          builder, loc, pointer, send.getInfo())
                             .getResult(0));
    }
    merk::ForeignCallOp::create(builder, loc, mlir::TypeRange{},
        *kind == 1        ? "merk_device_send_array"
            : *kind == 2 ? "merk_device_send_term"
                         : "merk_device_send",
        operands, /*can_fail=*/false);
  } else if (device) {
    auto module{send->getParentOfType<mlir::ModuleOp>()};
    auto info{merk::TypeInfoType::get(context)};
    merk::ProcOp library{ProcNamed(module, "process.send_4_0",
        builder.getFunctionType({info, mailboxType, word}, {}),
        merk::Determinism::Det)};
    merk::CallOp::create(builder, loc, mlir::TypeRange{}, library.getSymName(),
        mlir::ValueRange{send.getInfo(),
            CoerceTo(builder, loc, send.getMailbox(), mailboxType),
            CoerceTo(builder, loc, send.getMessage(), word)});
  } else {
    mlir::Value mailbox{send.getMailbox()};
    if (!mlir::isa<merk::TermType>(mailbox.getType())) {
      mailbox = CoerceTo(builder, loc, mailbox, mailboxType);
    }
    merk::ForeignCallOp::create(builder, loc, mlir::TypeRange{}, "merk_send",
        mlir::ValueRange{mailbox, send.getInfo(),
            CoerceTo(builder, loc, send.getMessage(), word)},
        /*can_fail=*/false);
  }
  send->erase();
}

// Each merk.send (ExpandSend), or with `direct` only the device runtime's,
// which go first, before omp-function-filter, as the direct receives do.
// On a device the others go after the filter and after the sends that
// would run there were reported (RejectDeviceMessages), as plain receives
// do.
void ExpandSends(mlir::ModuleOp module, bool device, bool direct) {
  llvm::SmallVector<merk::SendOp> sends;
  module.walk([&](merk::SendOp op) {
    if (!direct || op.getMessageType()) {
      sends.push_back(op);
    }
  });
  mlir::OpBuilder builder{module.getContext()};
  for (merk::SendOp op : sends) {
    ExpandSend(builder, op, device);
  }
}

// The library's procedure `name`, taking the operation's operands, coerced
// to `inputs`, and giving its results as `outputs`, which are coerced to
// the operation's: the call that code generation made before there was
// the operation (MLIRGenCalls.cpp, FormMailboxOperation).
void ReplaceByLibraryCall(mlir::OpBuilder &builder, mlir::Operation *op,
    llvm::StringRef name, mlir::TypeRange inputs, mlir::TypeRange outputs) {
  mlir::Location loc{op->getLoc()};
  auto module{op->getParentOfType<mlir::ModuleOp>()};
  merk::ProcOp library{ProcNamed(module, name,
      builder.getFunctionType(inputs, outputs), merk::Determinism::Det)};
  builder.setInsertionPoint(op);
  llvm::SmallVector<mlir::Value> arguments;
  for (auto [operand, type] : llvm::zip(op->getOperands(), inputs)) {
    arguments.push_back(CoerceTo(builder, loc, operand, type));
  }
  auto call{merk::CallOp::create(
      builder, loc, outputs, library.getSymName(), arguments)};
  for (auto [result, value] : llvm::zip(op->getResults(), call.getResults())) {
    result.replaceAllUsesWith(CoerceTo(builder, loc, value, result.getType()));
  }
  op->erase();
}

// A merk.spawn as the call that code generation made before there was the
// operation (docs/INPROGRESS.md, Concurrency in merk, step 2 (c1)): a
// kind's 'spawn_at$Kind' with the place and the kind's arguments; else the
// library's spawn, spawn/5 with a place, spawn_with_stack/5 with a stack's
// size, or spawn/4, with the type_info and the closure: a unit body's, or
// one made of the known body's entry and its captured values.
// Temporary (merk.spawn step (c1), docs/INPROGRESS.md, Concurrency in
// merk): until lowering spawns without these calls (c2).
void ExpandSpawn(mlir::OpBuilder &builder, merk::SpawnOp spawn) {
  mlir::MLIRContext *context{builder.getContext()};
  mlir::Location loc{spawn.getLoc()};
  auto module{spawn->getParentOfType<mlir::ModuleOp>()};
  auto word{merk::WordType::get(context)};
  auto closureType{merk::ClosureType::get(context)};
  auto mailbox0{merk::TermType::get(context, "process.mailbox(T0)")};
  builder.setInsertionPoint(spawn);
  mlir::Type result{spawn.getMailbox().getType()};
  mlir::Value made;
  if (auto spawnAt{
          spawn->getAttrOfType<mlir::FlatSymbolRefAttr>("merk.spawn_at")}) {
    llvm::SmallVector<mlir::Value> arguments{spawn.getPlace()};
    arguments.append(spawn.getCaptured().begin(), spawn.getCaptured().end());
    merk::ProcOp callee{ProcNamed(module, spawnAt.getValue(),
        builder.getFunctionType(mlir::ValueRange{arguments}.getTypes(), {result}),
        merk::Determinism::Det)};
    made = merk::CallOp::create(builder, loc, mlir::TypeRange{result},
        callee.getSymName(), arguments)
               .getResult(0);
  } else {
    mlir::Value closure;
    if (auto entry{spawn->getAttrOfType<mlir::FlatSymbolRefAttr>(
            "merk.closure_entry")}) {
      llvm::SmallVector<mlir::Value> words;
      for (mlir::Value value : spawn.getCaptured()) {
        words.push_back(CoerceTo(builder, loc, value, word));
      }
      std::optional<mlir::ArrayAttr> captures{spawn.getCaptures()};
      closure = merk::ClosureOp::create(builder, loc, closureType, entry,
          words, captures ? *captures : mlir::ArrayAttr{});
    } else {
      closure = CoerceTo(builder, loc, spawn.getCaptured().front(), closureType);
    }
    auto info{merk::TypeInfoType::get(context)};
    llvm::SmallVector<mlir::Value> arguments{spawn.getInfo()};
    llvm::SmallVector<mlir::Type> inputs{info};
    llvm::StringRef name{"process.spawn_4_0"};
    if (mlir::Value place{spawn.getPlace()}) {
      name = "process.spawn_5_0";
      auto placeType{merk::TermType::get(context, "process.place")};
      arguments.push_back(CoerceTo(builder, loc, place, placeType));
      inputs.push_back(placeType);
    } else if (mlir::Value stack{spawn.getStack()}) {
      name = "process.spawn_with_stack_5_0";
      arguments.push_back(stack);
      inputs.push_back(stack.getType());
    }
    arguments.push_back(closure);
    inputs.push_back(closureType);
    merk::ProcOp library{ProcNamed(module, name,
        builder.getFunctionType(inputs, {mailbox0}), merk::Determinism::Det)};
    made = merk::CallOp::create(builder, loc, mlir::TypeRange{mailbox0},
        library.getSymName(), arguments)
               .getResult(0);
  }
  spawn.getMailbox().replaceAllUsesWith(CoerceTo(builder, loc, made, result));
  spawn->erase();
}

// The operations of mailboxes, monitors and spawns (docs/INPROGRESS.md,
// Concurrency in merk, step 2 (b) and (c)); a spawn is its call
// (ExpandSpawn). On the host, merk.close_mailbox and
// merk.stop are the runtime's merk_close and merk_stop with the handle's
// cell, as merk.send is merk_send; merk.new_mailbox, merk.monitor and
// merk.demonitor are the library's calls, as a mailbox and a monitor_ref
// are abstract outside the library, which alone builds them. On a device,
// which has none of them, each is the library's call, in code that the
// device does not run, after those that would run there were reported
// (RejectDeviceMessages).
void ExpandProcessOps(mlir::ModuleOp module, bool device) {
  mlir::MLIRContext *context{module.getContext()};
  auto info{merk::TypeInfoType::get(context)};
  auto mailbox0{merk::TermType::get(context, "process.mailbox(T0)")};
  auto mailbox1{merk::TermType::get(context, "process.mailbox(T1)")};
  auto ref{merk::TermType::get(context, "process.monitor_ref")};
  llvm::SmallVector<mlir::Operation *> ops;
  module.walk([&](mlir::Operation *op) {
    if (mlir::isa<merk::NewMailboxOp, merk::CloseMailboxOp, merk::StopOp,
            merk::MonitorOp, merk::DemonitorOp, merk::SpawnOp>(op)) {
      ops.push_back(op);
    }
  });
  mlir::OpBuilder builder{context};
  for (mlir::Operation *op : ops) {
    if (auto spawn{mlir::dyn_cast<merk::SpawnOp>(op)}) {
      ExpandSpawn(builder, spawn);
    } else if (auto make{mlir::dyn_cast<merk::NewMailboxOp>(op)}) {
      ReplaceByLibraryCall(builder, op, "process.new_mailbox_3_0", {info},
          {mailbox0});
    } else if (auto monitor{mlir::dyn_cast<merk::MonitorOp>(op)}) {
      // The operation's operands are the call's, rotated.
      builder.setInsertionPoint(op);
      mlir::Location loc{op->getLoc()};
      merk::ProcOp library{ProcNamed(module, "process.monitor_6_0",
          builder.getFunctionType(
              {info, info, mailbox0, mailbox1, merk::ClosureType::get(context)},
              {ref}),
          merk::Determinism::Det)};
      auto call{merk::CallOp::create(builder, loc, mlir::TypeRange{ref},
          library.getSymName(),
          mlir::ValueRange{monitor.getTargetInfo(), monitor.getWatcherInfo(),
              CoerceTo(builder, loc, monitor.getTarget(), mailbox0),
              CoerceTo(builder, loc, monitor.getWatcher(), mailbox1),
              monitor.getFunction()})};
      monitor.getRef().replaceAllUsesWith(
          CoerceTo(builder, loc, call.getResult(0), monitor.getRef().getType()));
      op->erase();
    } else if (mlir::isa<merk::DemonitorOp>(op)) {
      ReplaceByLibraryCall(builder, op, "process.demonitor_3_0", {ref}, {});
    } else {
      bool stop{mlir::isa<merk::StopOp>(op)};
      mlir::Value box{op->getOperand(0)};
      mlir::Value boxInfo{op->getOperand(1)};
      builder.setInsertionPoint(op);
      mlir::Location loc{op->getLoc()};
      if (device) {
        merk::ProcOp library{ProcNamed(module,
            stop ? "process.stop_3_0" : "process.close_mailbox_3_0",
            builder.getFunctionType({info, mailbox0}, {}),
            merk::Determinism::Det)};
        merk::CallOp::create(builder, loc, mlir::TypeRange{},
            library.getSymName(),
            mlir::ValueRange{boxInfo, CoerceTo(builder, loc, box, mailbox0)});
      } else {
        if (!mlir::isa<merk::TermType>(box.getType())) {
          box = CoerceTo(builder, loc, box, mailbox0);
        }
        merk::ForeignCallOp::create(builder, loc, mlir::TypeRange{},
            stop ? "merk_stop" : "merk_close", mlir::ValueRange{box},
            /*can_fail=*/false);
      }
      op->erase();
    }
  }
}

// A GPU process's receive goal, a merk.ite of its select (ExpandReceiveAsSelect),
// whose result code generation takes apart with a switch on receive_message
// and receive_nothing, through words only: the switch's cases become the
// ite's then and else parts, with what the select gave as the message's
// arms. No receive_message cell is made, and the arms' code runs where the
// select's messages can be named, which the free pass needs to free a
// message once the arms are done with it (Frees.cpp). False, with nothing
// changed, if the result is used otherwise.
bool FuseReceiveSwitch(mlir::OpBuilder &builder, merk::IteOp ite) {
  llvm::SmallVector<mlir::Operation *> chain;
  mlir::Value value{ite.getResult(0)};
  while (value.hasOneUse() &&
      mlir::isa<merk::ToWordOp, merk::FromWordOp>(*value.getUsers().begin())) {
    chain.push_back(*value.getUsers().begin());
    value = chain.back()->getResult(0);
  }
  merk::SwitchOp select;
  for (mlir::Operation *user : value.getUsers()) {
    if (auto found{mlir::dyn_cast<merk::SwitchOp>(user)};
        found && found.getValue() == value) {
      select = found;
    }
  }
  if (!select || select->getBlock() != ite->getBlock()) {
    return false;
  }
  for (mlir::Operation *op{ite->getNextNode()}; op != select;
      op = op->getNextNode()) {
    if (!op || !llvm::is_contained(chain, op)) {
      return false;
    }
  }
  int message{-1}, nothing{-1};
  for (auto [index, attr] : llvm::enumerate(select.getCases())) {
    auto functors{mlir::cast<mlir::ArrayAttr>(attr)};
    auto functor{functors.size() == 1
            ? mlir::dyn_cast<merk::FunctorAttr>(functors[0])
            : merk::FunctorAttr{}};
    if (!functor) {
      return false;
    }
    if (functor.getName() == "receive_message") {
      message = static_cast<int>(index);
    } else if (functor.getName() == "receive_nothing") {
      nothing = static_cast<int>(index);
    }
  }
  if (message < 0 || nothing < 0 || select.getCases().size() != 2) {
    return false;
  }
  // Else only receive_message's arms, taken in its case.
  mlir::Region &messageCase{select.getCaseRegions()[message]};
  llvm::SmallVector<merk::DeconstructOp> arms;
  for (mlir::Operation *user : value.getUsers()) {
    if (user == select) {
      continue;
    }
    auto deconstruct{mlir::dyn_cast<merk::DeconstructOp>(user)};
    if (!deconstruct || deconstruct.getFields().size() != 1 ||
        !messageCase.isAncestor(deconstruct->getParentRegion())) {
      return false;
    }
    arms.push_back(deconstruct);
  }
  // Code generation's switch gives the arms, which nothing may use: a yield
  // of them after a case's tail call would keep the message to the
  // process's end (Frees.cpp), so an unused result is dropped.
  bool used{!select->use_empty()};
  builder.setInsertionPoint(select);
  auto fused{merk::IteOp::create(builder, ite.getLoc(),
      used ? mlir::TypeRange{select->getResultTypes()} : mlir::TypeRange{})};
  fused.getCondition().takeBody(ite.getCondition());
  fused.getThenRegion().takeBody(ite.getThenRegion());
  mlir::Block &then{fused.getThenRegion().front()};
  mlir::Value given{then.getArgument(0)};
  while (!then.empty()) {
    then.back().erase();
  }
  then.getOperations().splice(
      then.end(), messageCase.front().getOperations());
  for (merk::DeconstructOp deconstruct : arms) {
    builder.setInsertionPoint(deconstruct);
    deconstruct.getFields()[0].replaceAllUsesWith(CoerceTo(builder,
        deconstruct.getLoc(), given, deconstruct.getFields()[0].getType()));
    deconstruct->erase();
  }
  fused.getElseRegion().takeBody(select.getCaseRegions()[nothing]);
  if (!used) {
    for (mlir::Region *region : std::initializer_list<mlir::Region *>{
             &fused.getThenRegion(), &fused.getElseRegion()}) {
      if (auto yield{mlir::dyn_cast<merk::YieldOp>(
              region->front().getTerminator())}) {
        yield->setOperands({});
      }
    }
  }
  if (used) {
    select->replaceAllUsesWith(fused->getResults());
  }
  select->erase();
  for (mlir::Operation *op : llvm::reverse(chain)) {
    op->erase();
  }
  ite->erase();
  return true;
}

// A merk.receive as a merk.select, which lowering makes a loop that calls
// the matchers (LowerSelect), in a condition whose then part is
// receive_message of the word a matcher gave, and whose else part, at the
// timeout, is receive_nothing. On a device, for a GPU process whose code
// generation gave each case's ring kind, `kinds`, which the select keeps,
// with the type_infos as C pointers; once every mailbox is closed, the
// else part is taken too. On the host, with no kinds, every mailbox closed
// is the select's error.
void ExpandReceiveAsSelect(mlir::OpBuilder &builder, merk::ReceiveOp receive,
    llvm::ArrayRef<std::int64_t> kinds, bool device) {
  mlir::MLIRContext *context{builder.getContext()};
  mlir::Location loc{receive.getLoc()};
  auto i64{builder.getI64Type()};
  auto word{merk::WordType::get(context)};
  auto pointer{mlir::LLVM::LLVMPointerType::get(context)};
  builder.setInsertionPoint(receive);
  mlir::Value milliseconds{ReceiveMilliseconds(builder, receive)};
  // On a device, the type_infos as C pointers, as a GPU's receive of a
  // copied term takes them (MLIRGenOpenMP.cpp, ReceiveInTarget). On the
  // host, the type_infos themselves, which make what a monitor left a
  // message (process.select_resolve).
  llvm::SmallVector<mlir::Value> infos;
  for (mlir::Value info : receive.getMessageInfos()) {
    infos.push_back(device ? mlir::UnrealizedConversionCastOp::create(
                                 builder, loc, pointer, info)
                                 .getResult(0)
                           : info);
  }
  auto resultType{mlir::cast<merk::TermType>(receive.getResult().getType())};
  // On the host, a result whose type code generation did not know stays
  // the matcher's word.
  auto arms{receive->getAttrOfType<mlir::TypeAttr>("merk.arms_type")};
  mlir::Type armsType{arms ? arms.getValue() : mlir::Type{word}};
  auto ite{merk::IteOp::create(builder, loc, mlir::TypeRange{resultType})};
  merk::SelectOp typedSelect;
  {
    mlir::OpBuilder::InsertionGuard guard{builder};
    builder.setInsertionPointToStart(&ite.getCondition().emplaceBlock());
    llvm::SmallVector<mlir::Attribute> messageTypes, entries, typedEntries;
    auto module{receive->getParentOfType<mlir::ModuleOp>()};
    // On a device, the matchers give the arms by type when each can
    // (TypedSelectEntry), and the select gives each case's message.
    bool typed{device && armsType != word};
    // A closure's case takes the message's word; any's is not called.
    for (mlir::Attribute matcher : receive.getMatchers()) {
      auto symbol{mlir::dyn_cast<mlir::FlatSymbolRefAttr>(matcher)};
      if (!symbol) {
        messageTypes.push_back(mlir::TypeAttr::get(word));
        entries.push_back(matcher);
        typed = false;
        continue;
      }
      auto proc{module.lookupSymbol<merk::ProcOp>(symbol.getValue())};
      messageTypes.push_back(
          mlir::TypeAttr::get(proc.getFunctionType().getInputs().back()));
      if (symbol.getValue() == kAnyMatcher) {
        entries.push_back(matcher);
        typed = false;
        continue;
      }
      entries.push_back(matcher);
      merk::ProcOp entry{
          typed ? TypedSelectEntry(module, proc, armsType) : merk::ProcOp{}};
      typed = typed && entry;
      typedEntries.push_back(
          entry ? mlir::FlatSymbolRefAttr::get(context, entry.getSymName())
                : mlir::Attribute{});
    }
    // Otherwise each matcher's word entry.
    if (!typed) {
      for (mlir::Attribute &entry : entries) {
        auto symbol{mlir::dyn_cast<mlir::FlatSymbolRefAttr>(entry)};
        if (symbol && symbol.getValue() != kAnyMatcher) {
          entry = mlir::FlatSymbolRefAttr::get(context,
              SelectEntry(module,
                  module.lookupSymbol<merk::ProcOp>(symbol.getValue()))
                  .getSymName());
        }
      }
    }
    // Each case's message: its word, if it is one, or the type the matcher
    // takes it in.
    llvm::SmallVector<mlir::Type> messages;
    if (typed) {
      entries = typedEntries;
      for (auto [kind, type] : llvm::zip(kinds, messageTypes)) {
        messages.push_back(
            kind == 0 ? mlir::Type{word}
                      : mlir::cast<mlir::TypeAttr>(type).getValue());
      }
    }
    auto select{merk::SelectOp::create(builder, loc,
        typed ? armsType : mlir::Type{word}, messages, milliseconds,
        receive.getMailboxes(), infos, receive.getCaptured(),
        builder.getArrayAttr(entries), receive.getCapturedCountsAttr(),
        builder.getDenseI64ArrayAttr(kinds),
        builder.getArrayAttr(messageTypes), receive.getPlain())};
    if (typed) {
      typedSelect = select;
    }
    llvm::SmallVector<mlir::Value> yielded{select.getWord()};
    llvm::append_range(yielded, select.getMessages());
    merk::YieldOp::create(builder, loc, yielded);
    mlir::Block *then{&ite.getThenRegion().emplaceBlock()};
    mlir::Value selected{then->addArgument(select.getWord().getType(), loc)};
    for (mlir::Type type : messages) {
      then->addArgument(type, loc);
    }
    builder.setInsertionPointToStart(then);
    // On the host, a polymorphic result stays the word, which the
    // collector knows by the result's type_info, R's, as code generation
    // notes a value of a type variable (MLIRGen.cpp, NoteRoot).
    bool noted{!device && IsPolymorphic(armsType)};
    if (noted) {
      merk::RootTypeOp::create(builder, loc, selected,
          mlir::ValueRange{receive.getResultInfo()});
    }
    mlir::Value armValue{armsType == word || noted || typed
            ? selected
            : merk::FromWordOp::create(builder, loc, armsType, selected)
                  .getResult()};
    // A plain receive's result is received(R), a receive goal's
    // receive_result(X).
    bool plain{receive.getPlain()};
    merk::YieldOp::create(builder, loc,
        mlir::ValueRange{merk::ConstructOp::create(builder, loc, resultType,
            merk::FunctorAttr::get(
                context, plain ? "message" : "receive_message", 1),
            mlir::ValueRange{armValue})});
    builder.setInsertionPointToStart(&ite.getElseRegion().emplaceBlock());
    merk::YieldOp::create(builder, loc,
        mlir::ValueRange{merk::ConstructOp::create(builder, loc, resultType,
            merk::FunctorAttr::get(
                context, plain ? "timeout" : "receive_nothing", 0),
            mlir::ValueRange{})});
  }
  receive.getResult().replaceAllUsesWith(ite.getResult(0));
  receive->erase();
  // A typed select's arms go straight to the receive goal's cases; one
  // whose result is used otherwise is reported (CheckSelects).
  if (merk::SelectOp select{typedSelect};
      select && !FuseReceiveSwitch(builder, ite)) {
    select->setAttr("merk.unfused", builder.getUnitAttr());
  }
}

// A plain receive that stays the library's, on a device, in code that the
// device does not run (ExpandReceives): the call of process.receive/5 with
// the case's closure, or a closure of its matcher's `$receive` entry.
void ExpandPlainToLibrary(mlir::OpBuilder &builder, merk::ReceiveOp receive) {
  mlir::MLIRContext *context{builder.getContext()};
  mlir::Location loc{receive.getLoc()};
  auto module{receive->getParentOfType<mlir::ModuleOp>()};
  auto info{merk::TypeInfoType::get(context)};
  auto closureType{merk::ClosureType::get(context)};
  auto mailboxType{merk::TermType::get(context, "process.mailbox(T0)")};
  auto timeoutType{merk::TermType::get(context, "process.timeout")};
  auto receivedType{merk::TermType::get(context, "process.received(T1)")};
  merk::ProcOp library{ProcNamed(module, "process.receive_6_0",
      builder.getFunctionType(
          {info, info, mailboxType, closureType, timeoutType}, {receivedType}),
      merk::Determinism::Det)};
  builder.setInsertionPoint(receive);
  mlir::Value closure;
  if (auto symbol{mlir::dyn_cast<mlir::FlatSymbolRefAttr>(
          receive.getMatchers()[0])}) {
    auto matcher{module.lookupSymbol<merk::ProcOp>(symbol.getValue())};
    llvm::SmallVector<mlir::Value> words;
    for (mlir::Value value : receive.getCaptured()) {
      words.push_back(
          CoerceTo(builder, loc, value, merk::WordType::get(context)));
    }
    std::optional<mlir::ArrayAttr> captures{receive.getCaptures()};
    closure = merk::ClosureOp::create(builder, loc, closureType,
        mlir::FlatSymbolRefAttr::get(
            context, MatcherEntry(module, matcher).getSymName()),
        words,
        captures ? mlir::cast<mlir::ArrayAttr>((*captures)[0])
                 : mlir::ArrayAttr{});
  } else {
    closure = receive.getCaptured()[0];
  }
  mlir::Value result{merk::CallOp::create(builder, loc,
      mlir::TypeRange{receivedType}, library.getSymName(),
      mlir::ValueRange{receive.getMessageInfos()[0], receive.getResultInfo(),
          CoerceTo(builder, loc, receive.getMailboxes()[0], mailboxType),
          closure, receive.getTimeout()})
                         .getResult(0)};
  receive.getResult().replaceAllUsesWith(
      CoerceTo(builder, loc, result, receive.getResult().getType()));
  receive->erase();
}

// Each merk.receive but the device runtime's (ExpandDirectReceives). On the
// host, a merk.select (ExpandReceiveAsSelect), with the library's
// procedures that its loop calls declared. On a device,
// with `processes`, in a GPU process image, a receive goal whose code
// generation gave its ring kinds is a merk.select too. Any other on a
// device is the library's receive, which is in code that the device does
// not run, as lowering rejects any that it does (Lower): for a plain
// receive, the call of process.receive/5 (ExpandPlainToLibrary); for a
// receive goal, a selector of a selecting_matching case for each case, the
// first innermost, whose function is a closure of the case's matcher, then
// a call of process.receive_goal.
void ExpandReceives(mlir::ModuleOp module, bool device, bool processes) {
  llvm::SmallVector<merk::ReceiveOp> all;
  module.walk([&](merk::ReceiveOp op) { all.push_back(op); });
  mlir::MLIRContext *context{module.getContext()};
  mlir::OpBuilder builder{context};
  if (!device && !all.empty()) {
    auto i64{builder.getI64Type()};
    ProcNamed(module, kSelectResolve,
        builder.getFunctionType(
            {merk::TypeInfoType::get(context), i64}, {merk::WordType::get(context)}),
        merk::Determinism::Det);
    ProcNamed(module, kSelectClosed, builder.getFunctionType({}, {}),
        merk::Determinism::Erroneous);
    ProcNamed(module, kSelectMailboxClosed, builder.getFunctionType({}, {}),
        merk::Determinism::Erroneous);
  }
  llvm::SmallVector<merk::ReceiveOp> receives;
  for (merk::ReceiveOp op : all) {
    auto kinds{op->getAttrOfType<mlir::DenseI64ArrayAttr>("merk.ring_kinds")};
    if (!device) {
      mlir::OpBuilder at{op};
      ExpandReceiveAsSelect(at, op, {}, /*device=*/false);
    } else if (op.getPlain()) {
      mlir::OpBuilder at{op};
      ExpandPlainToLibrary(at, op);
    } else if (processes && kinds && op->hasAttr("merk.arms_type")) {
      mlir::OpBuilder at{op};
      ExpandReceiveAsSelect(at, op, kinds.asArrayRef(), /*device=*/true);
    } else {
      receives.push_back(op);
    }
  }
  if (receives.empty()) {
    return;
  }
  auto info{merk::TypeInfoType::get(context)};
  auto closureType{merk::ClosureType::get(context)};
  auto selectorType{merk::TermType::get(context, "process.selector(T0)")};
  llvm::StringRef resultPrefix{"process.receive_result("};
  auto selectorType1{merk::TermType::get(context, "process.selector(T1)")};
  auto mailboxType{merk::TermType::get(context, "process.mailbox(T0)")};
  auto timeoutType{merk::TermType::get(context, "process.timeout")};
  auto resultType{merk::TermType::get(context, "process.receive_result(T0)")};
  merk::ProcOp newSelector{ProcNamed(module, "process.new_selector_f0_0",
      builder.getFunctionType({info}, {selectorType}), merk::Determinism::Det)};
  merk::ProcOp selecting{ProcNamed(module, "process.selecting_matching_f3_0",
      builder.getFunctionType(
          {info, info, mailboxType, closureType, selectorType1},
          {selectorType1}),
      merk::Determinism::Det)};
  merk::ProcOp receiveGoal{ProcNamed(module, "process.receive_goal_5_0",
      builder.getFunctionType({info, selectorType, timeoutType}, {resultType}),
      merk::Determinism::Det)};
  for (merk::ReceiveOp receive : receives) {
    builder.setInsertionPoint(receive);
    mlir::Location loc{receive.getLoc()};
    // The selectors' type, process.selector(R) of the receive's
    // process.receive_result(R), as the collector needs it of what stays
    // live across a closure's allocation.
    llvm::StringRef name{
        mlir::cast<merk::TermType>(receive.getResult().getType()).getName()};
    mlir::Type ownSelector{selectorType};
    if (name.consume_front(resultPrefix) && name.consume_back(")")) {
      ownSelector = merk::TermType::get(
          context, ("process.selector(" + name + ")").str());
    }
    mlir::Value selector{CoerceTo(builder, loc,
        merk::CallOp::create(builder, loc, mlir::TypeRange{selectorType},
            newSelector.getSymName(), mlir::ValueRange{receive.getResultInfo()})
            .getResult(0),
        ownSelector)};
    std::optional<mlir::ArrayAttr> captures{receive.getCaptures()};
    mlir::OperandRange captured{receive.getCaptured()};
    std::size_t at{0};
    for (auto [i, attr] : llvm::enumerate(receive.getMatchers())) {
      auto matcher{module.lookupSymbol<merk::ProcOp>(
          mlir::cast<mlir::FlatSymbolRefAttr>(attr).getValue())};
      auto count{static_cast<std::size_t>(receive.getCapturedCounts()[i])};
      llvm::SmallVector<mlir::Value> words;
      for (mlir::Value value : captured.slice(at, count)) {
        words.push_back(
            CoerceTo(builder, loc, value, merk::WordType::get(context)));
      }
      at += count;
      mlir::Value closure{merk::ClosureOp::create(builder, loc, closureType,
          mlir::FlatSymbolRefAttr::get(
              context, MatcherEntry(module, matcher).getSymName()),
          words,
          captures ? mlir::cast<mlir::ArrayAttr>((*captures)[i])
                   : mlir::ArrayAttr{})};
      selector = merk::CallOp::create(builder, loc,
          mlir::TypeRange{selectorType1}, selecting.getSymName(),
          mlir::ValueRange{receive.getMessageInfos()[i],
              receive.getResultInfo(),
              CoerceTo(builder, loc, receive.getMailboxes()[i], mailboxType),
              closure, CoerceTo(builder, loc, selector, selectorType1)})
                     .getResult(0);
      selector = CoerceTo(builder, loc, selector, ownSelector);
    }
    mlir::Value result{merk::CallOp::create(builder, loc,
        mlir::TypeRange{resultType}, receiveGoal.getSymName(),
        mlir::ValueRange{receive.getResultInfo(),
            CoerceTo(builder, loc, selector, selectorType),
            receive.getTimeout()})
                           .getResult(0)};
    receive.getResult().replaceAllUsesWith(
        CoerceTo(builder, loc, result, receive.getResult().getType()));
    receive->erase();
  }
}
} // namespace

// merk.throw as the call of the library's throw/1, declared if the module
// does not define it, which makes the univ and jumps to the innermost try.
static void ExpandThrows(mlir::ModuleOp module) {
  llvm::SmallVector<merk::ThrowOp> throws;
  module.walk([&](merk::ThrowOp op) { throws.push_back(op); });
  if (throws.empty()) {
    return;
  }
  mlir::MLIRContext *context{module.getContext()};
  llvm::StringRef name{merk::ThrowOp::getLibraryProcedure()};
  auto word{merk::WordType::get(context)};
  auto info{merk::TypeInfoType::get(context)};
  if (!mlir::SymbolTable::lookupSymbolIn(module, name)) {
    mlir::OpBuilder builder{context};
    builder.setInsertionPointToEnd(module.getBody());
    auto proc{merk::ProcOp::create(builder, module.getLoc(), name,
        builder.getFunctionType({info, word}, {}),
        merk::Determinism::Erroneous)};
    proc.setPrivate();
  }
  for (merk::ThrowOp op : throws) {
    mlir::OpBuilder builder{op};
    mlir::Location loc{op.getLoc()};
    mlir::Value value{op.getException()};
    if (value.getType() != word) {
      value = merk::ToWordOp::create(builder, loc, word, value);
    }
    merk::CallOp::create(builder, loc, mlir::TypeRange{}, name,
        mlir::ValueRange{op.getTypeInfo(), value});
    op->erase();
  }
}

llvm::LogicalResult Lowerer::Lower() {
  module_.getContext()->loadDialect<mlir::LLVM::LLVMDialect, mrt::MrtDialect>();
  ExpandThrows(module_);
  module_.walk([&](merk::ArrayElementRefOp ref) {
    elementRefWidths_[ref] =
        ArrayWidth(ref.getArray().getType().getElement()).value_or(0);
  });
  // A receive of any is the device runtime's in any compile, first, as its
  // matcher's symbol would make omp-function-filter remove it (FilterProcs).
  ExpandDirectReceives(module_);
  ExpandSends(module_, device_, /*direct=*/true);
  if (!device_) {
    ExpandSends(module_, /*device=*/false, /*direct=*/false);
    ExpandProcessOps(module_, /*device=*/false);
    ExpandReceives(module_, /*device=*/false, /*processes=*/false);
  }
  // On a device nothing calls a descriptor's unify entry, since a generic
  // unification is an error there, and the procedure is not compiled for it.
  // Its functors stay, by which a message is copied (runtime/copy.h).
  if (device_) {
    for (auto op : module_.getOps<merk::TypeCtorOp>()) {
      op.removeUnifyAttr();
      op.removeCompareAttr();
    }
    // Nor does anything dispatch on a type class, and a table's symbols would
    // keep the filter below from removing the host's procedures.
    for (auto op : module_.getOps<merk::InstanceOp>()) {
      op.removeMethodsAttr();
    }
  }
  if (mlir::omp::isOpenMPModule(module_) && mlir::failed(FilterProcs())) {
    return llvm::failure();
  }
  if (kernels_ && mlir::failed(FilterKernelProcs())) {
    return llvm::failure();
  }
  // What stays on a device of a procedure that only holds a target region
  // does not run there; a procedure a target region calls does.
  if (device_) {
    bool bad{false};
    module_.walk([&](merk::CallMethodOp op) {
      bad = RejectOnDevice(op, "dispatches on a type class", kernels_) || bad;
    });
    module_.walk([&](merk::TypeclassInfoOp op) {
      bad = RejectOnDevice(op, "dispatches on a type class", kernels_) || bad;
    });
    module_.walk([&](merk::CompareTypeInfoOp op) {
      bad = RejectOnDevice(op, "compares types", kernels_) || bad;
    });
    // FilterProcs checked an OpenMP module's receives.
    if (!mlir::omp::isOpenMPModule(module_)) {
      bad = RejectDeviceMessages() || bad;
    }
    if (bad || mlir::failed(CompileDeviceForeignCode(module_, target_, clang_))) {
      return llvm::failure();
    }
    ExpandSends(module_, /*device=*/true, /*direct=*/false);
    ExpandProcessOps(module_, /*device=*/true);
    ExpandReceives(module_, /*device=*/true, kernels_);
  }
  if (mlir::failed(Layouts()) || mlir::failed(MakeRecords()) ||
      (kernels_ && !CheckSelects())) {
    return llvm::failure();
  }
  // A GPU process's values, which nothing collects, are freed at their last
  // use; before the pass below, which knows nothing of merk.free.
  // Layouts made the type_defs layouts, and erased them.
  llvm::StringSet<> noTag;
  for (const auto &[name, layout] : layouts_) {
    if (layout.kind == TermLayout::Kind::NoTag) {
      noTag.insert(name);
    }
  }
  // What the expansions above left unused, before the passes that count
  // a value's uses.
  EraseUnusedOps(module_);
  if (kernels_ && !FreeAtLastUse(module_, &noTag)) {
    return llvm::failure();
  }
  LastCallModuloConstructor(module_, [this](mlir::Type type,
                                         merk::FunctorAttr functor) {
    const TermLayout *layout{LayoutOf(type)};
    if (!layout || layout->kind != TermLayout::Kind::Cells) {
      return false;
    }
    const TermLayout::Functor *found{layout->Find(functor)};
    return found && found->arity > 0;
  });
  // Which of each foreign call's inputs are words, since lowering the
  // operands takes away what says so: after that pass, whose variants of
  // procedures are copies with foreign calls of their own.
  module_.walk([&](merk::ForeignCallOp call) {
    llvm::SmallVector<bool> &words{foreignWords_[call]};
    for (mlir::Value input : call.getInputs()) {
      words.push_back(!device_ && mlir::isa<merk::WordType>(input.getType()));
    }
  });
  // What the passes before left unused, a device's too, whose cells it
  // would make.
  EraseUnusedOps(module_);
  // After that pass, which looks for a call next to the cells it fills.
  if (!device_) {
    // The notes of the arguments' types, which LowerProc needs too.
    module_.walk([&](merk::RootTypeOp note) {
      auto argument{mlir::dyn_cast<mlir::BlockArgument>(note.getValue())};
      if (mlir::TypeAttr described{note.getDescribedAttr()};
          described && argument && argument.getOwner()->isEntryBlock() &&
          mlir::isa<merk::ProcOp>(argument.getOwner()->getParentOp())) {
        notedArguments_.try_emplace(argument, described.getValue());
      }
    });
    MarkSafepoints(module_);
  } else {
    module_.walk([](merk::RootTypeOp note) { note.erase(); });
  }
  // Before the terms, while the values still have their merk types, which
  // say how to free them.
  llvm::SmallVector<merk::FreeOp> frees;
  module_.walk([&](merk::FreeOp free) { frees.push_back(free); });
  for (merk::FreeOp free : frees) {
    if (mlir::failed(LowerFree(free))) {
      return llvm::failure();
    }
  }
  if (mlir::failed(LowerTerms())) {
    return llvm::failure();
  }
  for (auto proc : llvm::make_early_inc_range(module_.getOps<merk::ProcOp>())) {
    LowerProc(proc);
  }
  for (auto func : llvm::to_vector(module_.getOps<mlir::LLVM::LLVMFuncOp>())) {
    Flatten(func);
    // A branch that cannot be reached, such as the else part of a condition
    // that cannot fail, is left without predecessors, and the dialect
    // conversions below skip such blocks.
    (void)mlir::eraseUnreachableBlocks(rewriter_, func->getRegions());
  }
  fail_ = topFail_ = nullptr;
  if (mlir::failed(LowerTypeCtors())) {
    return llvm::failure();
  }
  LowerInstances();
  llvm::SmallVector<mlir::Operation *> ops;
  module_.walk([&](mlir::Operation *op) {
    if (mlir::isa<merk::SucceedOp, merk::CallOp, merk::ConstantOp,
            merk::ToWordOp, merk::FromWordOp, merk::TypeInfoOp,
            merk::TypeInfoWordOp, merk::TypeclassInfoOp,
            merk::TypeclassInfoWordOp, merk::CallMethodOp, merk::ClosureOp,
            merk::ClosureWordOp, merk::CallClosureOp, merk::UnifyWordOp,
            merk::CompareWordOp, merk::StringCompareOp, merk::StringEqualOp,
            merk::CompareTypeInfoOp, merk::ForeignCallOp, merk::ArrayNewOp,
            merk::ArraySizeOp, merk::ArrayGetOp, merk::ArraySetOp,
            merk::ArrayFillOp, merk::ArrayCopyOp, merk::ArrayFromListOp,
            merk::ArrayResizeOp, merk::ArrayWordsOp, merk::ContRefOp,
            merk::EnvNewOp, merk::EnvGetOp, merk::EnvSetOp, merk::HoleOp,
            merk::RefStoreOp, merk::ArrayElementRefOp>(op)) {
      ops.push_back(op);
    }
  });
  for (mlir::Operation *op : ops) {
    if (auto succeed{mlir::dyn_cast<merk::SucceedOp>(op)}) {
      LowerSucceed(succeed);
    } else if (auto constant{mlir::dyn_cast<merk::ConstantOp>(op)}) {
      LowerConstant(constant);
    } else if (auto toWord{mlir::dyn_cast<merk::ToWordOp>(op)}) {
      LowerToWord(toWord);
    } else if (auto fromWord{mlir::dyn_cast<merk::FromWordOp>(op)}) {
      LowerFromWord(fromWord);
    } else if (auto typeInfo{mlir::dyn_cast<merk::TypeInfoOp>(op)}) {
      LowerTypeInfo(typeInfo);
    } else if (auto infoWord{mlir::dyn_cast<merk::TypeInfoWordOp>(op)}) {
      LowerTypeInfoWord(infoWord);
    } else if (auto dictionary{mlir::dyn_cast<merk::TypeclassInfoOp>(op)}) {
      if (mlir::failed(LowerTypeclassInfo(dictionary))) {
        return llvm::failure();
      }
    } else if (auto word{mlir::dyn_cast<merk::TypeclassInfoWordOp>(op)}) {
      LowerTypeclassInfoWord(word);
    } else if (auto method{mlir::dyn_cast<merk::CallMethodOp>(op)}) {
      CallMethod(method);
    } else if (auto closure{mlir::dyn_cast<merk::ClosureOp>(op)}) {
      LowerClosure(closure);
    } else if (auto captured{mlir::dyn_cast<merk::ClosureWordOp>(op)}) {
      LowerClosureWord(captured);
    } else if (auto call{mlir::dyn_cast<merk::CallClosureOp>(op)}) {
      CallClosure(call);
    } else if (auto unify{mlir::dyn_cast<merk::UnifyWordOp>(op)}) {
      if (mlir::failed(LowerUnifyWord(unify))) {
        return llvm::failure();
      }
    } else if (auto compare{mlir::dyn_cast<merk::CompareWordOp>(op)}) {
      if (mlir::failed(LowerCompareWord(compare))) {
        return llvm::failure();
      }
    } else if (auto stringCompare{mlir::dyn_cast<merk::StringCompareOp>(op)}) {
      LowerStringCompare(stringCompare);
    } else if (auto stringEqual{mlir::dyn_cast<merk::StringEqualOp>(op)}) {
      LowerStringEqual(stringEqual);
    } else if (auto types{mlir::dyn_cast<merk::CompareTypeInfoOp>(op)}) {
      LowerCompareTypeInfo(types);
    } else if (auto foreign{mlir::dyn_cast<merk::ForeignCallOp>(op)}) {
      LowerForeignCall(foreign);
    } else if (auto ref{mlir::dyn_cast<merk::ContRefOp>(op)}) {
      LowerContRef(ref);
    } else if (auto envNew{mlir::dyn_cast<merk::EnvNewOp>(op)}) {
      LowerEnvNew(envNew);
    } else if (auto envGet{mlir::dyn_cast<merk::EnvGetOp>(op)}) {
      LowerEnvGet(envGet);
    } else if (auto envSet{mlir::dyn_cast<merk::EnvSetOp>(op)}) {
      LowerEnvSet(envSet);
    } else if (auto hole{mlir::dyn_cast<merk::HoleOp>(op)}) {
      // Null, so that the collector finds no pointer there until the hole
      // is filled.
      rewriter_.setInsertionPoint(hole);
      rewriter_.replaceOpWithNewOp<mlir::LLVM::ZeroOp>(
          hole, Convert(hole.getType()));
    } else if (auto store{mlir::dyn_cast<merk::RefStoreOp>(op)}) {
      LowerRefStore(store);
    } else if (auto ref{mlir::dyn_cast<merk::ArrayElementRefOp>(op)}) {
      LowerArrayElementRef(ref);
    } else if (!mlir::isa<merk::CallOp>(op)) {
      LowerArray(op);
    } else {
      Call(mlir::cast<merk::CallOp>(op));
    }
  }
  for (auto entry : llvm::make_early_inc_range(module_.getOps<merk::EntryOp>())) {
    LowerEntry(entry);
  }
  LowerConstructors();
  // In a device compile, omp-function-filter replaces a value that a call
  // of a host procedure made, outside the target regions, by ub.poison of
  // its type. It takes the type it lowers to, and stays ub.poison: as the
  // var_ptr of a map entry, such as an array's or a cell's, it must not be
  // the LLVM dialect's poison, which omp-host-op-filter keeps, and which
  // translation cannot tell from another entry's or replace by the kernel's
  // argument, since an LLVM constant has no uses of its own. A value of
  // another dialect becomes an argument of the function that the filter
  // keeps.
  module_.walk([&](mlir::ub::PoisonOp poison) {
    poison.getResult().setType(Convert(poison.getType()));
  });
  // An array is a pointer now: the casts between them that a target
  // region's map entries make go.
  module_.walk([&](mlir::UnrealizedConversionCastOp cast) {
    if (cast->getNumOperands() == 1 && cast->getNumResults() == 1 &&
        Convert(cast.getOperand(0).getType()) ==
            Convert(cast.getResult(0).getType())) {
      cast.getResult(0).replaceAllUsesWith(cast.getOperand(0));
      rewriter_.eraseOp(cast);
    } else if (cast->getNumOperands() == 1 && cast->getNumResults() == 1 &&
        !device_) {
      // OpenMP's lowering and the runtime's take an ordinary pointer. A heap
      // pointer cannot be cast back into its address space at run time, so
      // what comes back is its bits.
      mlir::Type heap{HeapPointer()};
      mlir::Type from{Convert(cast.getOperand(0).getType())};
      mlir::Type to{Convert(cast.getResult(0).getType())};
      mlir::Location loc{cast.getLoc()};
      rewriter_.setInsertionPoint(cast);
      mlir::Value operand{cast.getOperand(0)};
      if (from == heap && to == CType(heap)) {
        cast.getResult(0).replaceAllUsesWith(
            mlir::LLVM::AddrSpaceCastOp::create(rewriter_, loc, to, operand)
                .getResult());
        rewriter_.eraseOp(cast);
      } else if (from == CType(heap) && to == heap) {
        mlir::Value bits{mlir::LLVM::PtrToIntOp::create(
            rewriter_, loc, rewriter_.getI64Type(), operand)};
        cast.getResult(0).replaceAllUsesWith(
            mlir::LLVM::IntToPtrOp::create(rewriter_, loc, to, bits)
                .getResult());
        rewriter_.eraseOp(cast);
      }
    }
  });
  LowerMrt();
  // Those of allocations that turned out static, and of code a device filter
  // left.
  module_.walk([&](merk::LiveOp live) { rewriter_.eraseOp(live); });
  if (!device_) {
    EmitRootTable();
  }
  // Arithmetic, which is the arith dialect's, and math, the math
  // dialect's: the calls of libm's functions first, on a device all but a
  // few, and the rest of math LLVM's intrinsics.
  LowerMathToCalls(device_);
  mlir::LLVMTypeConverter converter{module_.getContext()};
  mlir::RewritePatternSet patterns{module_.getContext()};
  mlir::arith::populateArithToLLVMConversionPatterns(converter, patterns);
  mlir::populateMathToLLVMConversionPatterns(converter, patterns);
  mlir::ConversionTarget target{*module_.getContext()};
  target.addIllegalDialect<mlir::arith::ArithDialect,
      mlir::math::MathDialect>();
  target.markUnknownOpDynamicallyLegal([](mlir::Operation *) { return true; });
  if (mlir::failed(mlir::applyPartialConversion(
          module_.getOperation(), target, std::move(patterns)))) {
    return llvm::failure();
  }
  // Before omp-stack-to-shared, which frees shared memory before a musttail
  // call.
  DropTailCallsFromEscapingFrames(module_);
  if (cconv_ != mlir::LLVM::CConv::Tail) {
    UnifyTailCallTypes(module_);
  }
  if (mlir::omp::isOpenMPModule(module_) && mlir::failed(LowerOpenMP())) {
    return llvm::failure();
  }
  if (kernels_ && mlir::failed(CheckDeviceCalls())) {
    return llvm::failure();
  }
  if (kernels_) {
    MarkKernelFunctions();
  }
  // Every operation left must be the LLVM dialect's or OpenMP's.
  mlir::WalkResult result{module_.walk([](mlir::Operation *op) {
    if (mlir::isa_and_present<merk::MerkDialect, mrt::MrtDialect,
            mlir::arith::ArithDialect, mlir::math::MathDialect>(
            op->getDialect())) {
      op->emitOpError("is not lowered yet");
      return mlir::WalkResult::interrupt();
    }
    return mlir::WalkResult::advance();
  })};
  return llvm::failure(result.wasInterrupted());
}

// A compile of GPU processes keeps the procedure that starts them, and the
// procedures it reaches, and removes the rest, which are the host's, with
// the program's entry and the constructors. A closure is an error there, as
// on an OpenMP device: its entry runs on the host only.
// In a compile of GPU processes, every function is convergent, as clang
// makes a GPU language's: a loop's rounds end with a barrier across the
// team (MLIRGenProcesses.cpp, ProcessLoopRounds), which an optimization must
// not move into a branch, and LLVM takes the attribute away from a function
// that calls nothing convergent. The kinds' code, which merk_process_dispatch
// starts, the kinds' starts, and the loops, which merk_process_loop and
// merk_team_loop run, stay out of line, so that the registers of each count
// only while it runs and not in the kernel's other code, as they would inlined
// into it: a loop's waves are then not limited by the most that the kinds' code
// needs (design document, Measurements, Memory bandwidth).
//
// Their parameters that are the same in every thread of the team that calls
// them (device.cpp, merk_process_loop's and merk_team_loop's calls) are
// inreg, in SGPRs, so that they take no VGPRs: all but the thread's start and
// its partial results (MLIRGenProcesses.cpp, GenerateProcessLoops). The
// runtime's declarations can't say so in C++; its calls take the attribute
// from the definition, which LTO links in.
static void MarkTeamUniformParameters(mlir::LLVM::LLVMFuncOp func) {
  constexpr unsigned kStart{1};
  constexpr unsigned kPartials{8};
  for (unsigned i{0}; i < func.getNumArguments(); ++i) {
    if (i != kStart && i != kPartials) {
      func.setArgAttr(i, mlir::LLVM::LLVMDialect::getInRegAttrName(),
          mlir::UnitAttr::get(func.getContext()));
    }
  }
}

void Lowerer::MarkKernelFunctions() {
  for (auto func : module_.getOps<mlir::LLVM::LLVMFuncOp>()) {
    func.setConvergent(true);
    llvm::StringRef name{func.getSymName()};
    if (name == "merk_process_loop" || name == "merk_team_loop") {
      func.setNoInline(true);
      if (!func.isExternal()) {
        MarkTeamUniformParameters(func);
      }
    } else if (name == "merk_process_dispatch") {
      func.setNoInline(true);
    } else if (name.starts_with("merk_process_") &&
        name != "merk_process_loop_start" &&
        name != "merk_process_loop_reduce") {
      // A kind's start (MLIRGenProcesses.cpp, GenerateProcessStart), whose
      // call of the kind is a tail call: inlined into merk_process_dispatch,
      // whose type the runtime fixes, the call would be an ordinary one, and
      // dispatch's frame would stay below the process's for all its life.
      func.setNoInline(true);
    }
  }
}

llvm::LogicalResult Lowerer::FilterKernelProcs() {
  mlir::SymbolTable symbols{module_};
  llvm::SmallVector<mlir::Operation *> pending;
  llvm::DenseSet<mlir::Operation *> reached;
  for (auto proc : module_.getOps<merk::ProcOp>()) {
    if (proc->hasAttr(kProcessRootAttrName)) {
      pending.push_back(proc);
      reached.insert(proc);
    }
  }
  while (!pending.empty()) {
    mlir::Operation *op{pending.pop_back_val()};
    std::optional<mlir::SymbolTable::UseRange> uses{
        mlir::SymbolTable::getSymbolUses(op)};
    for (const mlir::SymbolTable::SymbolUse &use :
        uses ? *uses : mlir::SymbolTable::UseRange{{}}) {
      mlir::Operation *callee{
          symbols.lookup(use.getSymbolRef().getRootReference())};
      if (mlir::isa_and_present<merk::ProcOp>(callee) &&
          reached.insert(callee).second) {
        pending.push_back(callee);
      }
    }
  }
  for (mlir::Operation &op :
      llvm::make_early_inc_range(module_.getBody()->getOperations())) {
    if (mlir::isa<merk::EntryOp, merk::ConstructorOp, merk::InitialiseOp>(op) ||
        (mlir::isa<merk::ProcOp>(op) && !reached.contains(&op))) {
      op.erase();
    }
  }
  bool bad{false};
  module_.walk([&](merk::ClosureOp op) {
    bad = RejectOnDevice(op, "makes a closure", /*kernels=*/true) || bad;
  });
  module_.walk([&](merk::CallClosureOp op) {
    bad = RejectOnDevice(op, "calls a closure", /*kernels=*/true) || bad;
  });
  return llvm::failure(bad);
}

// Reports each process operation that would run on a device and that the
// device cannot make: only a GPU process selects (device.cpp,
// merk_device_select_begin), and a plain receive, a send, or an operation
// of mailboxes and monitors says why.
// Whether there was one.
bool Lowerer::RejectDeviceMessages() {
  bool bad{false};
  module_.walk([&](merk::ReceiveOp op) {
    auto why{op->getAttrOfType<mlir::StringAttr>("merk.not_on_device")};
    if (!kernels_ && !op.getPlain()) {
      bad = RejectOnDevice(op, "selects messages outside a GPU process") || bad;
    } else if (why) {
      bad = RejectOnDevice(op, why.getValue(), kernels_) || bad;
    }
  });
  module_.walk([&](mlir::Operation *op) {
    if (mlir::isa<merk::SendOp, merk::NewMailboxOp, merk::CloseMailboxOp,
            merk::StopOp, merk::MonitorOp, merk::DemonitorOp, merk::SpawnOp>(
            op)) {
      if (auto why{
              op->getAttrOfType<mlir::StringAttr>("merk.not_on_device")}) {
        bad = RejectOnDevice(op, why.getValue(), kernels_) || bad;
      }
    }
  });
  return bad;
}

// The omp dialect's passes on the merk module, before it is lowered, so
// that a device compile lowers only what the device runs, as ClangIR emits
// only that: omp-mark-declare-target marks the procedures the target
// regions call, through merk.call, and omp-function-filter removes the
// others on the device, except those that hold target regions.
llvm::LogicalResult Lowerer::FilterProcs() {
  mlir::MLIRContext *context{module_.getContext()};
  merk::ProcOp::attachInterface<
      mlir::omp::DeclareTargetDefaultModel<merk::ProcOp>>(*context);
  mlir::PassManager mark{context};
  mark.addPass(mlir::omp::createMarkDeclareTargetPass());
  if (mlir::failed(mark.run(module_))) {
    return llvm::failure();
  }
  // A target region in a procedure that a target region calls would run on
  // the device, as reverse offloading would: the directive belongs to the
  // caller.
  for (auto proc : module_.getOps<merk::ProcOp>()) {
    mlir::omp::DeclareTargetAttr declare{
        mlir::cast<mlir::omp::DeclareTargetInterface>(proc.getOperation())
            .getDeclareTarget()};
    if (!declare ||
        declare.getDeviceType() == mlir::omp::DeclareTargetDeviceType::host) {
      continue;
    }
    mlir::WalkResult nested{proc.walk([&](mlir::omp::TargetOp target) {
      mlir::emitError(target.getLoc(),
          "a target region cannot be in " + proc.getSymName() +
              ", which a target region calls");
      return mlir::WalkResult::interrupt();
    })};
    if (nested.wasInterrupted()) {
      return llvm::failure();
    }
  }
  // A closure's entry runs on the host only, so filtering would remove it and
  // the closure that names it: a closure on the device is an error first.
  if (device_) {
    bool bad{false};
    module_.walk([&](merk::ClosureOp op) {
      bad = RejectOnDevice(op, "makes a closure") || bad;
    });
    module_.walk([&](merk::CallClosureOp op) {
      bad = RejectOnDevice(op, "calls a closure") || bad;
    });
    // A receive's matchers are symbols that omp-mark-declare-target does not
    // follow, so filtering would remove the receive too.
    bad = RejectDeviceMessages() || bad;
    if (bad) {
      return llvm::failure();
    }
  }
  mlir::PassManager filter{context};
  filter.addPass(mlir::omp::createFunctionFilteringPass());
  return filter.run(module_);
}

// The omp dialect's passes after lowering, as ClangIR runs them after its
// lowering to the LLVM dialect: omp-mark-declare-target again, for what
// lowering calls, omp-host-op-filter, which leaves only the target regions
// of the host procedures that hold them on the device, and
// omp-stack-to-shared.
llvm::LogicalResult Lowerer::LowerOpenMP() {
  mlir::PassManager pm{module_.getContext()};
  pm.addPass(mlir::omp::createMarkDeclareTargetPass());
  pm.addPass(mlir::omp::createHostOpFilteringPass());
  pm.nest<mlir::LLVM::LLVMFuncOp>().addPass(
      mlir::omp::createStackToSharedPass());
  if (mlir::failed(pm.run(module_))) {
    return llvm::failure();
  }
  if (!device_) {
    return llvm::success();
  }
  return CheckDeviceCalls();
}

// What a device's code calls must be in the module, as its own procedures,
// the library's copied in (CopyDeviceLibrary) and their foreign code
// (CompileDeviceForeignCode), or in the device's image: the device's runtime
// library has the merk_device_ and merk_array_ functions (runtime/device,
// runtime/array.cpp), which the driver links into the device image, and the
// OpenMP device runtime has the number of teams, which a teams region gives
// the runtime. A GPU process's image has no OpenMP device runtime.
llvm::LogicalResult Lowerer::CheckDeviceCalls() {
  for (auto func : module_.getOps<mlir::LLVM::LLVMFuncOp>()) {
    // A foreign_proc's C function was compiled for the device, or reported,
    // by CompileDeviceForeignCode.
    if (!func.isExternal() || func.getSymName().starts_with("merk_device_") ||
        func.getSymName().starts_with("merk_foreign_") ||
        func.getSymName().starts_with("merk_array_") ||
        libmFunctions_.contains(func.getSymName()) ||
        (!kernels_ && func.getSymName() == "omp_get_num_teams")) {
      continue;
    }
    if (auto uses{mlir::SymbolTable::getSymbolUses(func, module_)};
        uses && !uses->empty()) {
      mlir::Operation *user{uses->begin()->getUser()};
      auto caller{user->getParentOfType<mlir::LLVM::LLVMFuncOp>()};
      mlir::InFlightDiagnostic diagnostic{mlir::emitError(user->getLoc())
          << "cannot call " << func.getSymName() << " " << DevicePlace(module_)
          << " yet: it is not compiled for the device"};
      NoteReachedFrom(diagnostic, caller);
      return llvm::failure();
    }
  }
  // Translation has no use for them.
  for (auto func : module_.getOps<mlir::LLVM::LLVMFuncOp>()) {
    func->removeDiscardableAttr(kReachedFromAttrName);
    func->removeDiscardableAttr(kReachedAtAttrName);
  }
  // The heap's declaration, which only host code that the filter removed
  // used.
  return llvm::success();
}

} // namespace

llvm::LogicalResult LowerToLLVMDialect(
    mlir::ModuleOp module, const TargetInfo &target, llvm::StringRef clang) {
  OutlineNondeterminism(module, target.options().throwSummaryDirectories);
  return Lowerer{module, target, clang}.Lower();
}

namespace {

// The merk dialect's attributes that reach LLVM IR: a call's results' root
// types (kResultTypesAttrName) become the LLVM call's string attribute.
class MerkTranslation : public mlir::LLVMTranslationDialectInterface {
public:
  using LLVMTranslationDialectInterface::LLVMTranslationDialectInterface;
  llvm::LogicalResult amendOperation(mlir::Operation *,
      llvm::ArrayRef<llvm::Instruction *> instructions,
      mlir::NamedAttribute attribute,
      mlir::LLVM::ModuleTranslation &) const override {
    auto note{mlir::dyn_cast<mlir::StringAttr>(attribute.getValue())};
    if (attribute.getName() != kResultTypesAttrName || !note) {
      return llvm::success();
    }
    for (llvm::Instruction *instruction : instructions) {
      if (auto *call{llvm::dyn_cast<llvm::CallBase>(instruction)}) {
        call->addFnAttr(llvm::Attribute::get(
            call->getContext(), kResultTypesAttrName, note.getValue()));
      }
    }
    return llvm::success();
  }
};

} // namespace

std::unique_ptr<llvm::Module> TranslateToLLVMIR(mlir::ModuleOp module,
    llvm::LLVMContext &context, const TargetInfo &target) {
  // The fields' types (EmitRootTable), as named metadata, which the
  // optimizer keeps for the statepoint pass.
  auto fieldTypes{module->getAttrOfType<mlir::DenseI64ArrayAttr>(kFieldTypes)};
  module->removeAttr(kFieldTypes);
  mlir::DialectRegistry registry;
  mlir::registerBuiltinDialectTranslation(registry);
  mlir::registerLLVMDialectTranslation(registry);
  mlir::registerOpenMPDialectTranslation(registry);
  registry.addExtension(+[](mlir::MLIRContext *, merk::MerkDialect *dialect) {
    dialect->addInterfaces<MerkTranslation>();
  });
  module.getContext()->appendDialectRegistry(registry);
  // On an AMD GPU each function names its GPU and the GPU's features, as
  // Clang's do. OpenMP's lowering copies them to the kernels and outlined
  // functions it makes, and sizes its reductions' shuffles by the
  // wavefront's size among them: without +wavefrontsize64 it takes 32 lanes,
  // and on a 64-lane GPU each wave's upper half is counted again.
  if (std::string gpu{target.gpu()}; !gpu.empty()) {
    mlir::MLIRContext *context{module.getContext()};
    auto cpu{mlir::StringAttr::get(context, gpu)};
    auto features{mlir::LLVM::TargetFeaturesAttr::get(
        context, llvm::StringRef{target.functionFeatures()})};
    for (auto function : module.getOps<mlir::LLVM::LLVMFuncOp>()) {
      if (function.isExternal()) {
        continue;
      }
      if (!function.getTargetCpuAttr()) {
        function.setTargetCpuAttr(cpu);
      }
      if (!function.getTargetFeaturesAttr()) {
        function.setTargetFeaturesAttr(features);
      }
    }
  }
  std::unique_ptr<llvm::Module> llvmModule{mlir::translateModuleToLLVMIR(
      module, context, module.getName().value_or("module"))};
  if (llvmModule) {
    // Each argument's root type, from the function's attribute (LowerProc).
    for (llvm::Function &function : *llvmModule) {
      llvm::Attribute types{function.getFnAttribute(kRootTypeAttrName)};
      if (!types.isValid()) {
        continue;
      }
      llvm::SmallVector<llvm::StringRef> entries;
      types.getValueAsString().split(entries, ' ');
      for (llvm::StringRef entry : entries) {
        auto [argument, index]{entry.split(':')};
        unsigned number{0};
        if (!argument.getAsInteger(10, number) &&
            number < function.arg_size()) {
          function.addParamAttr(number,
              llvm::Attribute::get(
                  llvmModule->getContext(), kRootTypeAttrName, index));
        }
      }
      function.removeFnAttr(kRootTypeAttrName);
    }
    if (fieldTypes) {
      llvm::NamedMDNode *node{
          llvmModule->getOrInsertNamedMetadata(kFieldTypes)};
      llvm::Type *i64{llvm::Type::getInt64Ty(context)};
      llvm::ArrayRef<std::int64_t> entries{fieldTypes.asArrayRef()};
      for (std::size_t i = 0; i + 2 < entries.size(); i += 3) {
        llvm::SmallVector<llvm::Metadata *, 3> entry;
        for (std::size_t k = 0; k < 3; ++k) {
          entry.push_back(llvm::ConstantAsMetadata::get(
              llvm::ConstantInt::getSigned(i64, entries[i + k])));
        }
        node->addOperand(llvm::MDNode::get(context, entry));
      }
    }
    llvmModule->setTargetTriple(target.triple());
    llvmModule->setDataLayout(target.dataLayout());
    target.AddModuleFlags(*llvmModule);
  }
  return llvmModule;
}

// clang's options for the module's C on the host: the program's
// optimization level, CPU, and OpenMP, its version, and the GPUs its target
// regions run on. clang compiles those regions for the GPUs itself, and its
// bitcode carries their code (.llvm.offloading) and offload entries, which
// the host's object then has for the linker wrapper, as a C object compiled
// with offloading does: the program has one libomptarget, so a C region sees
// what a Merkurius data region mapped.
std::vector<std::string> ForeignCodeOptions(const TargetInfo &target) {
  const TargetOptions &given{target.options()};
  std::vector<std::string> options{"--target=" + target.triple().str(),
      "-O" + std::to_string(given.optimizationLevel)};
  if (given.openMP) {
    options.insert(options.end(),
        {"-fopenmp", "-fopenmp-version=" + std::to_string(given.openMPVersion)});
    if (!given.foreignOffloadArchs.empty()) {
      options.push_back(
          "--offload-arch=" + llvm::join(given.foreignOffloadArchs, ","));
    }
  }
  // Clang takes x86's CPU with -march= and rejects -mcpu= there. The
  // features, as -march=native gives them, go to Clang's -cc1.
  if (!target.options().cpu.empty()) {
    options.push_back((target.triple().isX86() ? "-march=" : "-mcpu=") +
        target.options().cpu);
  }
  llvm::SmallVector<llvm::StringRef> features;
  llvm::StringRef{target.options().features}.split(
      features, ',', -1, /*KeepEmpty=*/false);
  for (llvm::StringRef feature : features) {
    options.insert(options.end(),
        {"-Xclang", "-target-feature", "-Xclang", feature.str()});
  }
  return options;
}

bool CompileForeignCode(llvm::StringRef clang, llvm::StringRef code,
    llvm::ArrayRef<std::string> options, std::string &bitcode,
    std::string &error) {
  if (clang.empty()) {
    error = "foreign code needs clang, which was not found";
    return false;
  }
  llvm::SmallString<128> source, output;
  int fd;
  if (std::error_code ec{
          llvm::sys::fs::createTemporaryFile("merk-foreign", "c", fd, source)}) {
    error = "cannot write the foreign code: " + ec.message();
    return false;
  }
  llvm::FileRemover removeSource{source};
  {
    llvm::raw_fd_ostream os{fd, /*shouldClose=*/true};
    os << code;
  }
  if (std::error_code ec{
          llvm::sys::fs::createTemporaryFile("merk-foreign", "bc", output)}) {
    error = "cannot write the foreign code: " + ec.message();
    return false;
  }
  llvm::FileRemover removeOutput{output};
  llvm::SmallVector<llvm::StringRef> args{clang};
  for (const std::string &option : options) {
    args.push_back(option);
  }
  args.append({"-c", "-emit-llvm", "-x", "c", source, "-o", output});
  std::string message;
  int status{llvm::sys::ExecuteAndWait(
      clang, args, std::nullopt, {}, 0, 0, &message)};
  if (status != 0) {
    // clang has reported the code's errors, unless it could not run.
    error = message;
    return false;
  }
  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> buffer{
      llvm::MemoryBuffer::getFile(output)};
  if (!buffer) {
    error = "cannot read the foreign code clang compiled: " +
        buffer.getError().message();
    return false;
  }
  bitcode = (*buffer)->getBuffer().str();
  return true;
}

// Links bitcode of foreign code into `module`, only what it needs if
// `needed`; false after setting `error` if it cannot.
static bool LinkBitcode(llvm::Module &module, llvm::StringRef bitcode,
    bool needed, std::string &error) {
  llvm::SMDiagnostic diagnostic;
  std::unique_ptr<llvm::Module> foreign{llvm::parseIR(
      llvm::MemoryBufferRef{bitcode, "foreign code"}, diagnostic,
      module.getContext())};
  if (!foreign) {
    error = "cannot read the foreign code clang compiled: " +
        diagnostic.getMessage().str();
    return false;
  }
  foreign->setDataLayout(module.getDataLayout());
  foreign->setTargetTriple(module.getTargetTriple());
  if (llvm::Linker::linkModules(module, std::move(foreign),
          needed ? llvm::Linker::Flags::LinkOnlyNeeded
                 : llvm::Linker::Flags::None)) {
    error = "cannot link the module's foreign code";
    return false;
  }
  return true;
}

bool LinkForeignCode(llvm::Module &module, mlir::ModuleOp mlirModule,
    const TargetInfo &target, llvm::StringRef clang, std::string &error) {
  auto offload{mlir::dyn_cast<mlir::omp::OffloadModuleInterface>(
      mlirModule.getOperation())};
  if ((offload && offload.getIsTargetDevice()) ||
      TargetInfo::ProcessKernels(mlirModule)) {
    // A device's compile has compiled what its regions or kernels reach
    // already (CompileDeviceForeignCode). Only that is linked: other
    // functions of the module's foreign code may be for the host alone.
    auto compiled{mlirModule->getAttrOfType<mlir::ArrayAttr>(
        kDeviceForeignBitcodeAttrName)};
    for (mlir::Attribute bitcode : compiled ? compiled.getValue()
                                            : llvm::ArrayRef<mlir::Attribute>{}) {
      if (!LinkBitcode(module, mlir::cast<mlir::StringAttr>(bitcode).getValue(),
              /*needed=*/true, error)) {
        return false;
      }
    }
  } else if (auto code{mlirModule->getAttrOfType<mlir::StringAttr>(
                 kForeignCodeAttrName)}) {
    std::string bitcode;
    std::vector<std::string> options{ForeignCodeOptions(target)};
    options.push_back("-fPIC");
    if (!CompileForeignCode(clang, code.getValue(), options, bitcode, error)) {
      error = "clang could not compile the module's foreign code" +
          (error.empty() ? std::string{} : ": " + error);
      return false;
    }
    if (!LinkBitcode(module, bitcode, /*needed=*/false, error)) {
      return false;
    }
  } else {
    return true;
  }
  // The functions around foreign_procs are called only from the module.
  for (llvm::Function &function : module) {
    if (!function.isDeclaration() &&
        function.getName().starts_with("merk_foreign_")) {
      function.setLinkage(llvm::GlobalValue::InternalLinkage);
    }
  }
  return true;
}

void HideModuleSymbols(llvm::Module &module) {
  for (llvm::GlobalValue &value : module.global_values()) {
    // A protected one is for the host, as merk_device_group_private is.
    if (value.isDeclaration() || value.hasLocalLinkage() ||
        value.hasProtectedVisibility()) {
      continue;
    }
    value.setVisibility(llvm::GlobalValue::HiddenVisibility);
  }
}

bool EmbedOffloadObjects(llvm::Module &module,
    const std::vector<std::string> &files, std::string &error) {
  for (const std::string &file : files) {
    llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> object{
        llvm::MemoryBuffer::getFileOrSTDIN(file)};
    if (!object) {
      error = "could not open '" + file + "' for embedding";
      return false;
    }
    llvm::embedBufferInModule(module, **object, ".llvm.offloading",
        llvm::Align(llvm::object::OffloadBinary::getAlignment()));
  }
  return true;
}

namespace {
// A procedure of the module, in the graph of calls between procedures.
struct CallNode {
  llvm::Function *function;
  llvm::SmallVector<std::pair<unsigned, bool>> calls; // callee, is a tail call
  bool tailCallsUnknown{false};
  bool callsUnknown{false};
  int index{-1};
  int low{0};
  int component{-1};
  bool onStack{false};
  bool escapes{false};
};

// Tarjan's algorithm, over tail calls and other calls alike.
struct CallComponents {
  llvm::SmallVector<CallNode> &nodes;
  llvm::SmallVector<unsigned> stack{};
  int next{0};
  int count{0};

  void Visit(unsigned n) {
    nodes[n].index = nodes[n].low = next++;
    nodes[n].onStack = true;
    stack.push_back(n);
    for (auto [callee, tail] : nodes[n].calls) {
      if (nodes[callee].index < 0) {
        Visit(callee);
        nodes[n].low = std::min(nodes[n].low, nodes[callee].low);
      } else if (nodes[callee].onStack) {
        nodes[n].low = std::min(nodes[n].low, nodes[callee].index);
      }
    }
    if (nodes[n].low == nodes[n].index) {
      unsigned member;
      do {
        member = stack.pop_back_val();
        nodes[member].onStack = false;
        nodes[member].component = count;
      } while (member != n);
      ++count;
    }
  }
};

// A call in the C convention is of the runtime or of foreign code, whose
// checks are their own, unless it can lead back to procedures unseen: a
// function of the module, or one passed to the call, as an OpenMP region's
// outlined function is passed to the call that forks.
bool CLeadsBack(const llvm::CallBase &call) {
  const llvm::Function *callee{call.getCalledFunction()};
  if (callee && !callee->isDeclaration() &&
      !callee->getName().starts_with("merk_foreign_")) {
    return true;
  }
  return llvm::any_of(call.args(), [](const llvm::Use &argument) {
    return llvm::isa<llvm::Function>(argument->stripPointerCasts());
  });
}

void AddCalls(CallNode &node, const llvm::StringMap<unsigned> &numbers) {
  for (llvm::Instruction &instruction : llvm::instructions(*node.function)) {
    auto *call{llvm::dyn_cast<llvm::CallBase>(&instruction)};
    if (!call || llvm::isa<llvm::IntrinsicInst>(call)) {
      continue;
    }
    if (call->getCallingConv() != llvm::CallingConv::Tail) {
      node.callsUnknown |= CLeadsBack(*call);
      continue;
    }
    auto *direct{llvm::dyn_cast<llvm::CallInst>(call)};
    bool tail{direct && direct->isMustTailCall()};
    const llvm::Function *callee{call->getCalledFunction()};
    auto known{callee ? numbers.find(callee->getName()) : numbers.end()};
    if (known != numbers.end()) {
      node.calls.emplace_back(known->second, tail);
    } else if (tail) {
      node.tailCallsUnknown = true;
    } else {
      node.callsUnknown = true;
    }
  }
}

// Every cycle that grows the stack has a call that is not a tail call, so
// it is enough to check its caller: one whose callee is in its component,
// or one whose callee may lead out of the module, where a cycle cannot be
// seen.
bool NeedsStackCheck(const CallNode &node, llvm::ArrayRef<CallNode> nodes) {
  return node.callsUnknown || llvm::any_of(node.calls, [&](const auto &call) {
    return !call.second && (nodes[call.first].escapes ||
        nodes[call.first].component == node.component);
  });
}

// The address of a thread-local variable of the runtime, on the thread that
// runs now. A process can change threads at any call, and LLVM's
// llvm.threadlocal.address does not say so to the backend, which treats the
// thread pointer as a constant and moves it out of loops and across calls. An
// inline asm with a side effect stays where it is. Other targets have no
// processes yet (runtime/stack.h).
llvm::Value *CurrentThreadAddress(
    llvm::IRBuilder<> &builder, llvm::GlobalVariable &variable) {
  llvm::Module &module{*builder.GetInsertBlock()->getModule()};
  if (module.getTargetTriple().getArch() != llvm::Triple::x86_64) {
    return builder.CreateThreadLocalAddress(&variable);
  }
  std::string assembly{"movq %fs:0, $0\n\tleaq "};
  assembly += variable.getName();
  assembly += "@tpoff($0), $0";
  auto *type{llvm::FunctionType::get(builder.getPtrTy(), false)};
  return builder.CreateCall(
      llvm::InlineAsm::get(type, assembly, "=r", /*hasSideEffects=*/true));
}

// Whether the procedure needs to look at the stack's limit, which the
// scheduler also uses to preempt a process (Processes and scheduler): one
// that can recurse without limit, one that is on any cycle through tail calls,
// which would otherwise never look, and one that tail calls unknown code.
bool NeedsCheck(const CallNode &node, llvm::ArrayRef<CallNode> nodes) {
  return NeedsStackCheck(node, nodes) || node.tailCallsUnknown ||
      llvm::any_of(node.calls, [&](const auto &call) {
        return call.second && nodes[call.first].component == node.component;
      });
}

// The check of the stack's limit before `start`. Returns the block with what
// was after it. What it calls may not return, for a stack overflow, or may
// have run other processes.
llvm::BasicBlock *AddCheckAt(llvm::BasicBlock &block,
    llvm::BasicBlock::iterator start, llvm::GlobalVariable &limit,
    llvm::FunctionCallee passed) {
  llvm::LLVMContext &context{block.getContext()};
  llvm::BasicBlock *rest{block.splitBasicBlock(start, "stack.ok")};
  block.getTerminator()->eraseFromParent();
  auto *failed{
      llvm::BasicBlock::Create(context, "stack.passed", block.getParent())};
  llvm::IRBuilder<> builder{&block};
  llvm::Value *bound{builder.CreateAlignedLoad(builder.getPtrTy(),
      CurrentThreadAddress(builder, limit), llvm::Align(8))};
  llvm::Value *below{builder.CreateICmpULT(builder.CreateStackSave(), bound)};
  builder.CreateCondBr(below, failed, rest,
      llvm::MDBuilder{context}.createBranchWeights(1, 2000));
  builder.SetInsertPoint(failed);
  builder.CreateCall(passed);
  builder.CreateBr(rest);
  return rest;
}

// After the entry block's allocas, which must stay there to be static.
void AddEntryCheck(llvm::Function &function, llvm::GlobalVariable &limit,
    llvm::FunctionCallee passed) {
  llvm::BasicBlock &entry{function.getEntryBlock()};
  llvm::BasicBlock::iterator start{entry.begin()};
  for (auto it{entry.begin()}; it != entry.end(); ++it) {
    if (llvm::isa<llvm::AllocaInst>(*it)) {
      start = std::next(it);
    }
  }
  AddCheckAt(entry, start, limit, passed);
}

// The optimizer may have moved the heap's address out of a loop, and a check
// in the loop may now move the process to another thread: the loop's uses
// take the address again after the check.
void TakeHeapAddressAgain(llvm::Function &function, llvm::Function *marker,
    const llvm::SmallPtrSetImpl<llvm::BasicBlock *> &loop,
    llvm::BasicBlock &rest) {
  llvm::SmallVector<llvm::CallInst *> calls;
  for (llvm::User *user : marker->users()) {
    auto *call{llvm::cast<llvm::CallInst>(user)};
    if (call->getFunction() == &function && !loop.contains(call->getParent())) {
      calls.push_back(call);
    }
  }
  for (llvm::CallInst *call : calls) {
    llvm::SmallVector<llvm::Use *> inLoop;
    for (llvm::Use &use : call->uses()) {
      auto *user{llvm::cast<llvm::Instruction>(use.getUser())};
      auto *phi{llvm::dyn_cast<llvm::PHINode>(user)};
      if (loop.contains(phi ? phi->getIncomingBlock(use) : user->getParent())) {
        inLoop.push_back(&use);
      }
    }
    if (inLoop.empty()) {
      continue;
    }
    auto *again{llvm::cast<llvm::CallInst>(call->clone())};
    again->insertBefore(rest.getFirstInsertionPt());
    for (llvm::Use *use : inLoop) {
      use->set(again);
    }
  }
}

// The calls of a procedure of a GPU process's image, where procedures are in
// the C convention and a tail call is a musttail call: those of the module's
// functions, and whether a call of code unseen may lead back, as an indirect
// call may, or a call that passes a function. The device runtime's own
// calls back, of merk_process_dispatch, merk_process_loop and
// merk_team_loop, do not recurse.
void AddDeviceCalls(CallNode &node, const llvm::StringMap<unsigned> &numbers) {
  for (llvm::Instruction &instruction : llvm::instructions(*node.function)) {
    auto *call{llvm::dyn_cast<llvm::CallBase>(&instruction)};
    if (!call || llvm::isa<llvm::IntrinsicInst>(call) || call->isInlineAsm()) {
      continue;
    }
    auto *direct{llvm::dyn_cast<llvm::CallInst>(call)};
    bool tail{direct && direct->isMustTailCall()};
    const llvm::Function *callee{call->getCalledFunction()};
    auto known{callee ? numbers.find(callee->getName()) : numbers.end()};
    if (known != numbers.end()) {
      node.calls.emplace_back(known->second, tail);
    } else if (!callee ||
        llvm::any_of(call->args(), [](const llvm::Use &argument) {
          return llvm::isa<llvm::Function>(argument->stripPointerCasts());
        })) {
      node.callsUnknown = true;
    }
  }
}

// The check, at a procedure's entry, that the stack, which grows up from 0
// in each lane's scratch, has room after the procedure's frame for what its
// calls may take outside its recursion, which the backend knows
// (llvm.amdgcn.callee.stack.size), in merk_device_stack_bytes.
void AddDeviceEntryCheck(llvm::Function &function, llvm::GlobalVariable &stack,
    llvm::FunctionCallee overflow) {
  llvm::BasicBlock &entry{function.getEntryBlock()};
  llvm::BasicBlock::iterator start{entry.begin()};
  for (auto it{entry.begin()}; it != entry.end(); ++it) {
    if (llvm::isa<llvm::AllocaInst>(*it)) {
      start = std::next(it);
    }
  }
  llvm::LLVMContext &context{function.getContext()};
  llvm::BasicBlock *rest{entry.splitBasicBlock(start, "stack.ok")};
  entry.getTerminator()->eraseFromParent();
  auto *failed{llvm::BasicBlock::Create(context, "stack.overflow", &function)};
  llvm::IRBuilder<> builder{&entry};
  llvm::Value *bound{
      builder.CreateAlignedLoad(builder.getInt32Ty(), &stack, llvm::Align(4))};
  llvm::Value *at{
      builder.CreatePtrToInt(builder.CreateStackSave(), builder.getInt32Ty())};
  llvm::Value *callees{
      builder.CreateIntrinsic(llvm::Intrinsic::amdgcn_callee_stack_size, {})};
  llvm::Value *end{builder.CreateNUWAdd(at, callees)};
  builder.CreateCondBr(builder.CreateICmpUGT(end, bound), failed, rest,
      llvm::MDBuilder{context}.createBranchWeights(1, 2000));
  builder.SetInsertPoint(failed);
  builder.CreateCall(overflow);
  builder.CreateUnreachable();
}

// Drops what the optimizer inferred of a function, or of a call, that a stack
// check in it, or below it, makes false, as the checks come after the
// optimizer: that it touches no memory, does not synchronize, returns, frees
// nothing, and the AMDGPU attributor's "amdgpu-no-" attributes, which say what
// the kernel need not set up for it, as flat scratch, which the device
// runtime's report of the overflow uses. The host's merk_stack_limit_passed
// may yield to other processes, or end the program; the device's
// merk_device_stack_overflow ends it. The device's link infers the
// "amdgpu-no-" attributes again.
template <typename T> void ForgetInferred(T &holder) {
  for (llvm::Attribute::AttrKind kind :
      {llvm::Attribute::Memory, llvm::Attribute::NoSync,
          llvm::Attribute::WillReturn, llvm::Attribute::NoFree}) {
    holder.removeFnAttr(kind);
  }
  llvm::SmallVector<llvm::StringRef> hints;
  for (const llvm::Attribute &attribute : holder.getAttributes().getFnAttrs()) {
    if (attribute.isStringAttribute() &&
        attribute.getKindAsString().starts_with("amdgpu-no-")) {
      hints.push_back(attribute.getKindAsString());
    }
  }
  for (llvm::StringRef hint : hints) {
    holder.removeFnAttr(hint);
  }
}

// Forgets what the optimizer inferred of each checked function and of every
// function that may call one, and of their calls (ForgetInferred).
void ForgetInferredAbove(llvm::ArrayRef<llvm::Function *> checked) {
  llvm::SmallPtrSet<llvm::Function *, 16> seen{checked.begin(), checked.end()};
  llvm::SmallVector<llvm::Function *> work{checked};
  while (!work.empty()) {
    llvm::Function *function{work.pop_back_val()};
    ForgetInferred(*function);
    for (llvm::User *user : function->users()) {
      auto *call{llvm::dyn_cast<llvm::CallBase>(user)};
      if (!call) {
        continue;
      }
      ForgetInferred(*call);
      llvm::Function *caller{call->getFunction()};
      if (seen.insert(caller).second) {
        work.push_back(caller);
      }
    }
  }
}

// Each loop that LLVM made looks at the limit too, on every iteration.
void AddLoopChecks(llvm::Function &function, llvm::GlobalVariable &limit,
    llvm::FunctionCallee passed, llvm::ArrayRef<llvm::Function *> markers) {
  llvm::DominatorTree dominators{function};
  llvm::LoopInfo loops{dominators};
  struct LoopBlocks {
    llvm::BasicBlock *header;
    llvm::SmallPtrSet<llvm::BasicBlock *, 16> blocks;
  };
  llvm::SmallVector<LoopBlocks> all;
  for (llvm::Loop *loop : loops.getLoopsInPreorder()) {
    all.push_back({loop->getHeader(),
        llvm::SmallPtrSet<llvm::BasicBlock *, 16>{
            loop->block_begin(), loop->block_end()}});
  }
  for (LoopBlocks &loop : all) {
    llvm::BasicBlock *rest{AddCheckAt(*loop.header,
        loop.header->getFirstNonPHIIt(), limit, passed)};
    for (LoopBlocks &other : all) {
      if (other.blocks.contains(loop.header)) {
        other.blocks.insert(rest);
      }
    }
    for (llvm::Function *marker : markers) {
      if (marker) {
        TakeHeapAddressAgain(function, marker, loop.blocks, *rest);
      }
    }
  }
}
} // namespace

void WarnGpuRecursion(mlir::ModuleOp module) {
  std::string prefix{(module.getSymName().value_or("") + ".").str()};
  llvm::SmallVector<mlir::LLVM::LLVMFuncOp> functions;
  llvm::StringMap<unsigned> numbers;
  module.walk([&](mlir::LLVM::LLVMFuncOp function) {
    if (!function.isExternal()) {
      numbers[function.getSymName()] = functions.size();
      functions.push_back(function);
    }
  });
  llvm::SmallVector<CallNode> nodes(functions.size(), CallNode{nullptr});
  llvm::SmallVector<llvm::SmallVector<mlir::LLVM::CallOp>> calls(
      functions.size());
  for (auto [n, function] : llvm::enumerate(functions)) {
    function.walk([&](mlir::LLVM::CallOp call) {
      std::optional<llvm::StringRef> callee{call.getCallee()};
      auto known{callee ? numbers.find(*callee) : numbers.end()};
      if (known == numbers.end()) {
        return;
      }
      nodes[n].calls.emplace_back(known->second,
          call.getTailCallKind() == mlir::LLVM::TailCallKind::MustTail);
      calls[n].push_back(call);
    });
  }
  CallComponents components{nodes};
  for (unsigned n = 0; n < nodes.size(); ++n) {
    if (nodes[n].index < 0) {
      components.Visit(n);
    }
  }
  for (auto [n, function] : llvm::enumerate(functions)) {
    if (!function.getSymName().starts_with(prefix)) {
      continue;
    }
    for (auto [call, edge] : llvm::zip_equal(calls[n], nodes[n].calls)) {
      if (edge.second || nodes[edge.first].component != nodes[n].component) {
        continue;
      }
      mlir::Location loc{call.getLoc()};
      if (auto at{loc->findInstanceOf<mlir::FileLineColLoc>()}) {
        loc = at;
      }
      mlir::emitWarning(loc)
          << "this call may recurse, and it is not a tail call, so each call "
             "takes more of the stack of a GPU process, which is limited "
             "(MERK_GPU_PROCESS_STACK_BYTES): a recursion deeper than it has "
             "room for ends the program";
    }
  }
}

// The functions of `module` that `roots` reach through direct calls, the
// only calls in a GPU process image, which has no closures.
llvm::SmallPtrSet<llvm::Function *, 32> Reached(
    llvm::Module &module, llvm::ArrayRef<llvm::StringRef> roots) {
  llvm::SmallPtrSet<llvm::Function *, 32> reached;
  llvm::SmallVector<llvm::Function *> pending;
  for (llvm::StringRef name : roots) {
    if (llvm::Function *root{module.getFunction(name)};
        root && reached.insert(root).second) {
      pending.push_back(root);
    }
  }
  while (!pending.empty()) {
    llvm::Function *function{pending.pop_back_val()};
    for (llvm::Instruction &instruction : llvm::instructions(*function)) {
      if (auto *call{llvm::dyn_cast<llvm::CallBase>(&instruction)}) {
        if (llvm::Function *callee{call->getCalledFunction()}; callee &&
            !callee->isDeclaration() && reached.insert(callee).second) {
          pending.push_back(callee);
        }
      }
    }
  }
  return reached;
}

void MarkProcessCodeSingleLane(llvm::Module &module) {
  llvm::SmallPtrSet<llvm::Function *, 32> process{
      Reached(module, {"merk_process_dispatch"})};
  llvm::SmallPtrSet<llvm::Function *, 32> loops{Reached(module,
      {"merk_process_loop", "merk_process_loop_start",
          "merk_process_loop_reduce", "merk_team_loop"})};
  for (llvm::Function *function : process) {
    if (!loops.contains(function)) {
      function->addFnAttr("amdgpu-single-lane");
    }
  }
}

// Gives `function` the kernel's bounds on its threads and waves, which the
// AMDGPU attributor gives only a function whose callers it all knows, and
// without which the backend allows a function the registers of a group of
// 1024 threads, so that a process's code under it spills.
static void CopyKernelBounds(
    const llvm::Function *kernel, llvm::Function &function) {
  if (!kernel) {
    return;
  }
  for (llvm::StringRef name :
      {"amdgpu-flat-work-group-size", "amdgpu-waves-per-eu"}) {
    if (kernel->hasFnAttribute(name)) {
      function.addFnAttr(kernel->getFnAttribute(name));
    }
  }
}

// Stores field `index` of `values` at byte `offset` of `base`.
static void StoreField(llvm::IRBuilder<> &builder, llvm::Value *values,
    unsigned index, llvm::Value *base, unsigned offset) {
  builder.CreateStore(builder.CreateExtractValue(values, index),
      builder.CreateConstGEP1_64(builder.getInt8Ty(), base, offset));
}

void AddProcessGuard(llvm::Module &module) {
  llvm::Function *dispatch{module.getFunction("merk_process_dispatch")};
  if (!dispatch) {
    return;
  }
  llvm::LLVMContext &context{module.getContext()};
  llvm::IRBuilder<> builder{context};
  llvm::Type *i32{builder.getInt32Ty()};
  llvm::Type *i64{builder.getInt64Ty()};
  llvm::Type *pointer{builder.getPtrTy()};
  auto *type{llvm::FunctionType::get(
      builder.getVoidTy(), {i64, i64, pointer}, /*isVarArg=*/false)};
  // The jump's words (device.cpp, ProcessJump): the return address, the exec
  // mask, then the stack, frame and base pointers.
  constexpr unsigned kPc{0}, kExec{8}, kStack{16}, kFrame{20}, kBase{24};
  // A call that keeps no register for its caller, as a jump back from deep
  // in the process restores none.
  llvm::Attribute keepsNone{
      llvm::Attribute::get(context, "no_callee_saved_registers")};

  // merk_place_run saves the address its caller returns to, then calls the
  // process. The guard's call of it keeps no register only if nothing
  // learns what it really clobbers, which is less than a jump from under it
  // does, as the jump skips the restores of the functions it leaves: so it
  // is weak, not exact, which keeps interprocedural register allocation
  // from giving the call its measured mask, and in llvm.used, which keeps
  // LTO from making it internal, and exact. Not being exact, it is not
  // inferred norecurse, which it is, so that the kernel's stack stays
  // static. Its use in llvm.used also keeps the AMDGPU attributor from
  // giving it the kernel's attributes, which it would pass on to the
  // process's code under it: so it has the kernel's bounds, and keepsNone
  // only if the kernel has, as the attributor would give the process's code
  // from a kernel with it (driver.cpp).
  llvm::Function *kernel{module.getFunction("merk_place")};
  auto *run{llvm::Function::Create(type, llvm::GlobalValue::WeakAnyLinkage,
      "merk_place_run", module)};
  run->setVisibility(llvm::GlobalValue::HiddenVisibility);
  run->addFnAttr(llvm::Attribute::NoInline);
  run->addFnAttr(llvm::Attribute::NoUnwind);
  run->addFnAttr(llvm::Attribute::NoRecurse);
  CopyKernelBounds(kernel, *run);
  // Nor, not being exact, would the attributor infer that it needs no AGPRs,
  // nor so the kernel: the kernel would spill to AGPRs that it counts above
  // the VGPRs of the process's code, a wave less (Benchmarks/
  // swe-muscl-registers.test). The process's code, which merkc makes, needs
  // none.
  run->addFnAttr("amdgpu-agpr-alloc", "0");
  if (kernel && kernel->hasFnAttribute("no_callee_saved_registers")) {
    run->addFnAttr(keepsNone);
  }
  builder.SetInsertPoint(llvm::BasicBlock::Create(context, "", run));
  llvm::Value *pc{builder.CreatePtrToInt(
      builder.CreateIntrinsic(llvm::Intrinsic::returnaddress, {pointer},
          {builder.getInt32(0)}),
      i64)};
  builder.CreateStore(pc,
      builder.CreateConstGEP1_64(builder.getInt8Ty(), run->getArg(2), kPc));
  builder.CreateCall(dispatch, {run->getArg(0), run->getArg(1)})
      ->setCallingConv(dispatch->getCallingConv());
  builder.CreateRetVoid();
  llvm::appendToUsed(module, {run});

  // merk_place_guard, which the kernel's whole wave calls, so that the
  // kernel keeps no lane's values in registers across it: on lane 0, with a
  // jump, what a jump restores, read where it calls merk_place_run, which
  // keeps none of its registers. Its assembly calls nothing, which the
  // assumption promises, so that it stays norecurse and the kernel's stack
  // static. It returns where the jump is null, and its call of the run is
  // not known not to return, so that no endless process makes it
  // noreturn: the call stays where the wave's other lanes wait for lane 0
  // (device.cpp, merk_device_place).
  auto *guard{llvm::Function::Create(type, llvm::GlobalValue::ExternalLinkage,
      "merk_place_guard", module)};
  guard->setVisibility(llvm::GlobalValue::HiddenVisibility);
  guard->addFnAttr(llvm::Attribute::NoInline);
  guard->addFnAttr(llvm::Attribute::NoUnwind);
  guard->addFnAttr(keepsNone);
  guard->addFnAttr("llvm.assume", "ompx_no_call_asm");
  CopyKernelBounds(kernel, *guard);
  llvm::Argument *jump{guard->getArg(2)};
  auto *entry{llvm::BasicBlock::Create(context, "", guard)};
  auto *start{llvm::BasicBlock::Create(context, "start", guard)};
  auto *done{llvm::BasicBlock::Create(context, "done", guard)};
  builder.SetInsertPoint(entry);
  // The lane's number in its wave, of 32 or 64 lanes.
  llvm::Value *lane{builder.CreateIntrinsic(llvm::Intrinsic::amdgcn_mbcnt_hi,
      {}, {builder.getInt32(-1),
          builder.CreateIntrinsic(llvm::Intrinsic::amdgcn_mbcnt_lo, {},
              {builder.getInt32(-1), builder.getInt32(0)})})};
  builder.CreateCondBr(
      builder.CreateAnd(builder.CreateIsNull(lane, "first"),
          builder.CreateIsNotNull(jump, "jumps")),
      start, done);
  builder.SetInsertPoint(start);
  auto *saved{llvm::StructType::get(context, {i32, i32, i32, i64})};
  llvm::Value *registers{builder.CreateCall(
      llvm::InlineAsm::get(llvm::FunctionType::get(saved, false),
          "s_mov_b32 $0, s32\n\ts_mov_b32 $1, s33\n\ts_mov_b32 $2, s34\n\t"
          "s_mov_b64 $3, exec",
          "=s,=s,=s,=s", /*hasSideEffects=*/true))};
  StoreField(builder, registers, 0, jump, kStack);
  StoreField(builder, registers, 1, jump, kFrame);
  StoreField(builder, registers, 2, jump, kBase);
  StoreField(builder, registers, 3, jump, kExec);
  llvm::CallInst *call{builder.CreateCall(
      run, {guard->getArg(0), guard->getArg(1), jump})};
  call->addFnAttr(keepsNone);
  call->setTailCallKind(llvm::CallInst::TCK_NoTail);
  builder.CreateBr(done);
  builder.SetInsertPoint(done);
  builder.CreateRetVoid();
}

void AddDeviceStackChecks(llvm::Module &module) {
  llvm::SmallVector<CallNode> nodes;
  llvm::StringMap<unsigned> numbers;
  for (llvm::Function &function : module) {
    if (!function.isDeclaration()) {
      numbers[function.getName()] = nodes.size();
      nodes.push_back(CallNode{&function});
    }
  }
  for (CallNode &node : nodes) {
    AddDeviceCalls(node, numbers);
  }
  CallComponents components{nodes};
  for (unsigned n = 0; n < nodes.size(); ++n) {
    if (nodes[n].index < 0) {
      components.Visit(n);
    }
  }
  llvm::GlobalVariable *limit{nullptr};
  llvm::FunctionCallee overflow;
  llvm::SmallVector<llvm::Function *> checked;
  for (const CallNode &node : nodes) {
    if (!NeedsStackCheck(node, nodes)) {
      continue;
    }
    checked.push_back(node.function);
    if (!limit) {
      llvm::LLVMContext &context{module.getContext()};
      limit = new llvm::GlobalVariable(module, llvm::Type::getInt32Ty(context),
          /*isConstant=*/false, llvm::GlobalValue::ExternalLinkage,
          /*Initializer=*/nullptr, "merk_device_stack_bytes", nullptr,
          llvm::GlobalValue::NotThreadLocal,
          module.getDataLayout().getDefaultGlobalsAddressSpace());
      limit->setAlignment(llvm::Align(4));
      overflow = module.getOrInsertFunction("merk_device_stack_overflow",
          llvm::FunctionType::get(llvm::Type::getVoidTy(context), false));
      if (auto *declared{
              llvm::dyn_cast<llvm::Function>(overflow.getCallee())}) {
        declared->setDoesNotReturn();
        declared->setDoesNotRecurse();
      }
    }
    AddDeviceEntryCheck(*node.function, *limit, overflow);
  }
  ForgetInferredAbove(checked);
}

namespace {
void ExpandThreadAddresses(llvm::Module &module, llvm::StringRef symbol,
    llvm::StringRef name, llvm::Type *type) {
  llvm::Function *marker{module.getFunction(symbol)};
  if (!marker) {
    return;
  }
  auto *variable{
      llvm::cast<llvm::GlobalVariable>(module.getOrInsertGlobal(name, type))};
  variable->setThreadLocalMode(llvm::GlobalValue::GeneralDynamicTLSModel);
  variable->setAlignment(llvm::Align(8));
  while (!marker->use_empty()) {
    auto *call{llvm::cast<llvm::CallInst>(marker->user_back())};
    llvm::IRBuilder<> builder{call};
    llvm::Value *address{CurrentThreadAddress(builder, *variable)};
    call->replaceAllUsesWith(address);
    call->eraseFromParent();
  }
  marker->eraseFromParent();
}
} // namespace

void ExpandHeapAddresses(llvm::Module &module) {
  llvm::LLVMContext &context{module.getContext()};
  llvm::PointerType *pointer{llvm::PointerType::getUnqual(context)};
  ExpandThreadAddresses(module, kHeapAddressSymbol, "merk_heap",
      llvm::StructType::get(context, {pointer, pointer}));
  // The trail of open terms' bindings (runtime/trail.h), for an inline bind.
  ExpandThreadAddresses(module, kTrailAddressSymbol, "merk_trail", pointer);
}

void AddStackChecks(llvm::Module &module) {
  llvm::SmallVector<CallNode> nodes;
  llvm::StringMap<unsigned> numbers;
  for (llvm::Function &function : module) {
    if (!function.isDeclaration() &&
        function.getCallingConv() == llvm::CallingConv::Tail) {
      numbers[function.getName()] = nodes.size();
      nodes.push_back(CallNode{&function});
    }
  }
  if (nodes.empty()) {
    return;
  }
  for (CallNode &node : nodes) {
    AddCalls(node, numbers);
    node.escapes = node.tailCallsUnknown;
  }
  // A procedure that tail calls one that may leave the module may too.
  for (bool changed{true}; changed;) {
    changed = false;
    for (CallNode &node : nodes) {
      if (!node.escapes && llvm::any_of(node.calls, [&](const auto &call) {
            return call.second && nodes[call.first].escapes;
          })) {
        node.escapes = changed = true;
      }
    }
  }
  CallComponents components{nodes};
  for (unsigned n = 0; n < nodes.size(); ++n) {
    if (nodes[n].index < 0) {
      components.Visit(n);
    }
  }
  llvm::PointerType *pointer{llvm::PointerType::getUnqual(module.getContext())};
  auto *limit{llvm::cast<llvm::GlobalVariable>(
      module.getOrInsertGlobal("merk_stack_limit", pointer))};
  limit->setThreadLocalMode(llvm::GlobalValue::GeneralDynamicTLSModel);
  limit->setAlignment(llvm::Align(8));
  llvm::FunctionCallee passed{module.getOrInsertFunction("merk_stack_limit_passed",
      llvm::FunctionType::get(llvm::Type::getVoidTy(module.getContext()), false))};
  llvm::Function *markers[]{module.getFunction(kHeapAddressSymbol),
      module.getFunction(kTrailAddressSymbol)};
  for (const CallNode &node : nodes) {
    AddLoopChecks(*node.function, *limit, passed, markers);
    if (NeedsCheck(node, nodes)) {
      AddEntryCheck(*node.function, *limit, passed);
    }
  }
  llvm::SmallVector<llvm::Function *> checked;
  for (llvm::User *user : passed.getCallee()->users()) {
    if (auto *call{llvm::dyn_cast<llvm::CallBase>(user)}) {
      checked.push_back(call->getFunction());
    }
  }
  llvm::sort(checked);
  checked.erase(std::unique(checked.begin(), checked.end()), checked.end());
  ForgetInferredAbove(checked);
  if (limit->use_empty()) {
    limit->eraseFromParent();
  }
}

namespace {

// Whether a stack slot holds only zeros: every use, through casts, is a
// lifetime marker, a memset of 0 from its start, or a read by the runtime's
// call that makes an array from it; and a memset covers `bytes`.
bool OnlyZeroed(llvm::AllocaInst &slot, std::uint64_t bytes) {
  bool zeroed{false};
  llvm::SmallVector<llvm::Value *> pointers{&slot};
  while (!pointers.empty()) {
    llvm::Value *pointer{pointers.pop_back_val()};
    for (llvm::User *user : pointer->users()) {
      if (llvm::isa<llvm::AddrSpaceCastInst>(user)) {
        pointers.push_back(user);
      } else if (auto *intrinsic{llvm::dyn_cast<llvm::IntrinsicInst>(user)};
          intrinsic && intrinsic->isLifetimeStartOrEnd()) {
      } else if (auto *memset{llvm::dyn_cast<llvm::MemSetInst>(user)}) {
        auto *value{llvm::dyn_cast<llvm::ConstantInt>(memset->getValue())};
        auto *length{llvm::dyn_cast<llvm::ConstantInt>(memset->getLength())};
        if (memset->getDest() != pointer || !value || !value->isZero() ||
            memset->isVolatile()) {
          return false;
        }
        zeroed |= length && length->getZExtValue() >= bytes;
      } else if (auto *call{llvm::dyn_cast<llvm::CallBase>(user)};
          call && call->getCalledFunction() &&
          (call->getCalledFunction()->getName() == "merk_array_new_bytes" ||
              call->getCalledFunction()->getName() ==
                  "merk_array_resize_bytes")) {
        // Only as the element, which the runtime only reads.
        unsigned element{call->getCalledFunction()->getName() ==
                    "merk_array_new_bytes"
                ? 1u
                : 2u};
        for (unsigned i{0}; i < call->arg_size(); ++i) {
          if (call->getArgOperand(i) == pointer && i != element) {
            return false;
          }
        }
      } else {
        return false;
      }
    }
  }
  return zeroed;
}

// The constant of `bytes` zeros that zero elements share, in the constant
// address space of an AMD GPU.
llvm::Constant *ZeroRecord(llvm::Module &module, std::uint64_t bytes,
    llvm::Type *pointer) {
  std::string name{"merk.zero_record." + std::to_string(bytes)};
  llvm::GlobalVariable *global{module.getNamedGlobal(name)};
  if (!global) {
    auto *type{llvm::ArrayType::get(
        llvm::Type::getInt8Ty(module.getContext()), bytes)};
    unsigned space{
        llvm::Triple{module.getTargetTriple()}.isAMDGPU() ? 4u : 0u};
    global = new llvm::GlobalVariable(module, type, /*isConstant=*/true,
        llvm::GlobalValue::PrivateLinkage, llvm::Constant::getNullValue(type),
        name, nullptr, llvm::GlobalValue::NotThreadLocal, space);
    global->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Global);
    global->setAlignment(llvm::Align(16));
  }
  return llvm::ConstantExpr::getPointerBitCastOrAddrSpaceCast(global, pointer);
}

// The element of an array of records that array.init or array.resize fills
// with, when it is all zeros, as an empty record such as a particle with
// nothing set: from a constant shared by all, rather than a stack slot that
// each call zeroes. Lowering puts each element in a slot of its own
// (RecordSlot) and cannot know it is constant, as it may come from another
// module's function, which only inlining shows. On an AMD GPU the slots also
// do not share their stack: LICM hoists each slot's cast to a generic
// pointer out of the loop that uses it, and stack coloring leaves a slot
// alone that is used outside its lifetime, so a GPU process that made
// arrays of particles in seven places took 1088 bytes a lane for them.
void UseZeroRecords(llvm::Module &module) {
  llvm::SmallPtrSet<llvm::AllocaInst *, 8> slots;
  for (llvm::StringRef name :
      {"merk_array_new_bytes", "merk_array_resize_bytes"}) {
    llvm::Function *make{module.getFunction(name)};
    if (!make) {
      continue;
    }
    unsigned element{name == "merk_array_new_bytes" ? 1u : 2u};
    for (llvm::User *user : make->users()) {
      auto *call{llvm::dyn_cast<llvm::CallBase>(user)};
      if (!call || call->getCalledFunction() != make) {
        continue;
      }
      auto *slot{llvm::dyn_cast<llvm::AllocaInst>(
          call->getArgOperand(element)->stripPointerCasts())};
      auto *bytes{llvm::dyn_cast<llvm::ConstantInt>(
          call->getArgOperand(element + 1))};
      if (!slot || !bytes || !OnlyZeroed(*slot, bytes->getZExtValue())) {
        continue;
      }
      call->setArgOperand(element,
          ZeroRecord(module, bytes->getZExtValue(),
              call->getArgOperand(element)->getType()));
      slots.insert(slot);
    }
  }
  // A slot no call reads is only written: its memsets, markers and casts go
  // with it.
  for (llvm::AllocaInst *slot : slots) {
    llvm::SmallVector<llvm::Instruction *> dead;
    llvm::SmallVector<llvm::Instruction *> pointers{slot};
    bool read{false};
    for (std::size_t i{0}; i < pointers.size() && !read; ++i) {
      for (llvm::User *user : pointers[i]->users()) {
        auto *instruction{llvm::cast<llvm::Instruction>(user)};
        if (llvm::isa<llvm::AddrSpaceCastInst>(instruction)) {
          pointers.push_back(instruction);
        } else if (llvm::isa<llvm::CallBase>(instruction) &&
            !llvm::isa<llvm::IntrinsicInst>(instruction)) {
          read = true;
        } else {
          dead.push_back(instruction);
        }
      }
    }
    if (read) {
      continue;
    }
    for (llvm::Instruction *instruction : dead) {
      instruction->eraseFromParent();
    }
    for (llvm::Instruction *pointer : llvm::reverse(pointers)) {
      pointer->eraseFromParent();
    }
  }
}

} // namespace

void OptimizeLLVMIR(llvm::Module &module, const TargetInfo &target) {
  llvm::LoopAnalysisManager loops;
  llvm::FunctionAnalysisManager functions;
  llvm::CGSCCAnalysisManager sccs;
  llvm::ModuleAnalysisManager modules;
  // -mllvm's -print-after=<pass>, -print-after-all and the like.
  llvm::PassInstrumentationCallbacks callbacks;
  llvm::StandardInstrumentations instrumentation{
      module.getContext(), /*DebugLogging=*/false};
  instrumentation.registerCallbacks(callbacks, &modules);
  llvm::PassBuilder builder{module.getContext(), &target.targetMachine(),
      std::nullopt, std::nullopt, &callbacks};
  builder.registerModuleAnalyses(modules);
  builder.registerCGSCCAnalyses(sccs);
  builder.registerFunctionAnalyses(functions);
  builder.registerLoopAnalyses(loops);
  builder.crossRegisterProxies(loops, functions, sccs, modules);
  llvm::OptimizationLevel level;
  switch (target.options().optimizationLevel) {
  case 0:
    level = llvm::OptimizationLevel::O0;
    break;
  case 1:
    level = llvm::OptimizationLevel::O1;
    break;
  case 2:
    level = llvm::OptimizationLevel::O2;
    break;
  default:
    level = llvm::OptimizationLevel::O3;
    break;
  }
  // Nothing refers to it but the runtime, through its section.
  if (llvm::GlobalVariable *table{
          module.getNamedGlobal(kRootTable)}) {
    llvm::appendToUsed(module, {table});
  }
  // Records through branches split into their fields after each InstCombine,
  // which the passes after it then see (RecordPhis.h).
  builder.registerPeepholeEPCallback(
      [](llvm::FunctionPassManager &functionPasses, llvm::OptimizationLevel) {
        functionPasses.addPass(ScalarizeRecordPhisPass{});
      });
  llvm::ModulePassManager passes{level == llvm::OptimizationLevel::O0
          ? builder.buildO0DefaultPipeline(level)
          : builder.buildPerModuleDefaultPipeline(level)};
  passes.run(module, modules);
  if (level != llvm::OptimizationLevel::O0) {
    UseZeroRecords(module);
  }
  // A word of a scalar's bits, which the statepoint rewrite must know is no
  // pointer: the optimizer may have merged two calls on the same bits, and
  // so kept one live past safepoints whose bundles do not list it.
  if (llvm::Function *toWord{module.getFunction(kWordOfBits)}) {
    for (llvm::User *user : llvm::make_early_inc_range(toWord->users())) {
      auto *call{llvm::cast<llvm::CallInst>(user)};
      llvm::IRBuilder<> builder{call};
      llvm::Value *word{
          builder.CreateIntToPtr(call->getArgOperand(0), call->getType())};
      if (auto *made{llvm::dyn_cast<llvm::Instruction>(word)}) {
        made->setMetadata(
            kScalarWord, llvm::MDNode::get(module.getContext(), {}));
      }
      call->replaceAllUsesWith(word);
      call->eraseFromParent();
    }
    toWord->eraseFromParent();
  }
}

bool EmitCode(llvm::Module &module, const TargetInfo &target,
    llvm::CodeGenFileType fileType, llvm::raw_pwrite_stream &os,
    std::string &error) {
  RewriteForCollector(module, target);
  // The back end wants its own layout, which does not say that the heap's
  // address space is non-integral; nothing after here needs to know.
  module.setDataLayout(target.targetMachine().createDataLayout());
  llvm::legacy::PassManager passes;
  if (target.targetMachine().addPassesToEmitFile(
          passes, os, nullptr, fileType)) {
    error = "the target cannot emit this kind of file";
    return false;
  }
  passes.run(module);
  return true;
}

} // namespace merkurius::codegen
