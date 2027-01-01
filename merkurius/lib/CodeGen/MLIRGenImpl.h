//===-- lib/CodeGen/MLIRGenImpl.h - MLIR generation's class ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The class that generates a module's merk operations (MLIRGen.h), shared by
// the files that define its members: MLIRGen.cpp, which generates bodies and
// the module, and MLIRGenTypeInfo.cpp, MLIRGenCalls.cpp, MLIRGenUnify.cpp,
// MLIRGenControl.cpp, MLIRGenBuiltins.cpp and MLIRGenOpenMP.cpp.
//
//===----------------------------------------------------------------------===//

#ifndef MERKURIUS_LIB_CODEGEN_MLIRGENIMPL_H_
#define MERKURIUS_LIB_CODEGEN_MLIRGENIMPL_H_

#include "Decomposer.h"
#include "merkurius/CodeGen/Lowering.h"
#include "merkurius/CodeGen/MLIRGen.h"
#include "merkurius/CodeGen/OpenMPClauses.h"
#include "merkurius/Dialect/Merk/IR/MerkDialect.h"
#include "merkurius/Parser/parse-tree.h"
#include "merkurius/Parser/term-reader.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/ConvertUTF.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Transforms/RegionUtils.h"
#include <optional>

namespace merkurius::codegen {

using namespace parser::literals;
using semantics::Body;
using semantics::BodyKind;
using semantics::BodyVar;
using semantics::Procedure;
using semantics::ProcedureBody;
using semantics::UnifyKind;

namespace mlirgen {

// Whether a library module is float's or a sized float's, whose arithmetic,
// comparisons and conversions are built in (docs/INPROGRESS.md, Sized
// floating point types).
inline bool IsFloatModule(llvm::StringRef module) {
  return module == "float" || module == "float32" || module == "float16" ||
      module == "bfloat16";
}

// A type constructor's name in merk.type_info, with its arity
// (MLIRGenTypeInfo.cpp).
std::optional<std::string> TypeConstructorName(const semantics::Type &);
// The type variables of a type, in the order its name has them; false for a
// type with one the runtime cannot name (MLIRGen.cpp).
bool CollectTypeVariables(
    const semantics::Type *, llvm::SmallVectorImpl<unsigned> &variables);

// The only code point a UTF-8 string has.
std::optional<llvm::UTF32> OnlyCodePoint(llvm::StringRef text);

// The value of an integer literal (reference manual, "Integer literals"):
// decimal, 0b, 0o or 0x digits with `_` between them, or 0' and a
// character, and a suffix for the sized types.
std::optional<llvm::APInt> IntegerValue(
    llvm::StringRef text, unsigned bits);

std::optional<merk::Determinism> MerkDeterminism(
    parser::Determinism determinism);

// That of a procedure, lambda expression or closure, which may have more
// than one solution.
std::optional<merk::Determinism> ClosureDeterminism(
    parser::Determinism determinism);

// Which type variables of `count` the constraints have: those have their
// type_infos in the typeclass_infos.
llvm::SmallVector<bool> ConstrainedVariables(
    unsigned count, llvm::ArrayRef<semantics::ClassConstraint> constraints);

// Whether a type has a type that a goal gave, which only that goal's type_info
// describes.
bool HasGivenType(const semantics::Type &type);

// Whether a call has that many inputs and outputs.
bool HasShape(llvm::ArrayRef<mlir::Value> in, llvm::ArrayRef<BodyVar> out,
    unsigned inputs, unsigned outputs);

// The least number of an existentially typed constructor's existentially
// quantified type variables, in ArgumentsOf's types: past a procedure's, and
// below polymorphism analysis's kExistentialVar on.
inline constexpr unsigned kCellExistential{1u << 29};

// A Merkurius type as code generation represents it: an MLIR type, or none
// for a type with no values to pass, such as io.state.
struct Represented {
  mlir::Type type;
  bool dummy{false};
};

// A reduction clause's operator, as Flang's ReductionProcessor identifies
// the intrinsic ones (flang/lib/Lower/Support/ReductionProcessor.cpp, see
// THIRD_PARTY.md).
enum class ReductionOp { Add, Multiply, Max, Min, And, Or, Xor };

// A value a parallel loop carries that a reduction clause names.
struct LoopReduction {
  const semantics::TranslatedLoop::Threaded *value;
  ReductionOp op;
  mlir::Type type;
  unsigned output{0}; // of the body procedure's results
  mlir::Value slot{};
};

// An input of a parallel loop's body procedure: a value of the loop's, the
// same in every iteration; the iteration's index; or a reduction's private
// copy, by its number among the loop's reductions.
struct IterationInput {
  enum class Kind { Value, Index, Reduction };
  Kind kind;
  mlir::Value value{};
  std::size_t reduction{0};
};

// A do directive's schedule clause: none, static or dynamic, with the chunk
// size, if it gives one, as a constant or as the value of a variable bound
// before the directive.
struct LoopSchedule {
  enum class Kind { None, Static, Dynamic };
  Kind kind{Kind::None};
  std::optional<std::int64_t> chunk;
  mlir::Value chunkValue{};
};

// A dyn_groupprivate clause of a teams distribute loop in a GPU process:
// the arrays it names, which the loop's body makes, and its fallback, the
// runtime's merk_device_group_next way (docs/INPROGRESS.md, GPU processes
// that run loops, (s5)).
struct GroupPrivate {
  // runtime/place.h's kGroupDefaultMem and kGroupAbort.
  static constexpr unsigned kDefaultMem{1};
  static constexpr unsigned kAbort{2};
  llvm::SmallVector<llvm::StringRef> names;
  unsigned fallback{kDefaultMem};
};

// What OmpLoop found out about a parallel loop, for generating it.
struct ParallelLoop {
  llvm::ArrayRef<const Body *> goals; // the bounds' goals, the trip test, the call
  const Body *trip;
  const Body *call; // of the loop procedure
  const semantics::TranslatedLoop *translated;
  const ProcedureBody &loopBody;
  const Body *bodyCall; // the loop procedure's, of the body procedure
  const Procedure &bodyProcedure;
  llvm::ArrayRef<LoopReduction> reductions;
  bool teams;
  bool distribute;
  bool offloaded;
  parser::CharBlock at;
  LoopSchedule schedule{};
  std::optional<GroupPrivate> groupPrivate{};
};

// In typeInfos_, a type that a goal gave, of TypeKind::Existential, by its
// number from here.
inline constexpr unsigned kGivenTypeKey{semantics::kExistentialVar};

class MerkGenerator {
public:
  MerkGenerator(mlir::MLIRContext &context, llvm::StringRef module,
      const parser::ParseTree &tree, const parser::TokenSequence &tokens,
      const parser::AllSources &sources,
      const semantics::NameResolution &resolution,
      semantics::TypeChecking &types, semantics::ModeChecking &modes,
      const semantics::DeterminismChecking &determinism,
      const semantics::PolymorphismAnalysis &polymorphism,
      const semantics::LoopTranslation &loops, const TargetInfo &target,
      parser::Messages &messages, const GenerationOptions &options)
      : context_{context}, builder_{&context},
        moduleName_{module}, tree_{tree}, tokens_{tokens}, sources_{sources},
        resolution_{resolution}, types_{types}, modes_{modes},
        determinism_{determinism}, loops_{loops}, target_{target},
        messages_{messages}, stubUnimplemented_{options.stubUnimplemented},
        mmcUniqueness_{options.mmcUniqueness},
        mercuryMessages_{options.mercuryMessages},
        traceFlags_{options.traceFlags}, openTypes_{options.openTypes},
        deviceLibraryDirectory_{options.deviceLibraryDirectory},
        deviceModuleDirectories_{options.deviceModuleDirectories},
        copyDeviceProcedures_{options.copyDeviceProcedures} {
    for (const semantics::ProcedurePolymorphism &procedure :
        polymorphism.procedures()) {
      polymorphism_[procedure.body] = &procedure;
    }
  }

  mlir::OwningOpRef<mlir::ModuleOp> Generate();

private:
  // The source of a goal, for messages, and its location, for operations.
  parser::CharBlock Where(semantics::TokenRange range) const {
    return parser::CharBlock{tokens_.tokens[range.first].spelling.begin(),
        tokens_.tokens[range.last].spelling.end()};
  }
  mlir::Location Location(parser::CharBlock at);
  mlir::Location Location(semantics::TokenRange range) {
    return Location(Where(range));
  }
  // Reports the first construct of a procedure that is not handled yet;
  // the procedure is then left out, or with -fstub-unimplemented, in a
  // procedure's body, made a stub that reports it at run time.
  void NotYet(parser::CharBlock at, llvm::StringRef what) {
    if (!failed_) {
      if (stubUnimplemented_ && inBody_) {
        notYet_ = "code generation for " + what.str();
      } else {
        messages_.Say(at, "code generation for %s"_todo_en_US, what.str());
      }
    }
    failed_ = true;
  }

  std::optional<Represented> Represent(const semantics::Type *);
  // A type defined by constructors, or a tuple type, as !merk.term, with
  // the module's merk.type_def of it, made the first time; none for a type
  // with user-defined equality or a supertype, or with arguments not
  // represented. Each instance of a type has its own, with one layout among
  // them.
  std::optional<Represented> RepresentTerm(const semantics::Type *);
  // An existentially typed constructor's cell's hidden fields' types
  // (Merk_ConstructorAttr), and where the type_info of each of its
  // existentially quantified type variables is, by their order: its hidden
  // field, and the word of it if that is a typeclass_info, or else 0.
  struct HiddenFields {
    llvm::SmallVector<mlir::Type> types;
    llvm::SmallVector<std::pair<unsigned, unsigned>> places;
  };
  // None for another constructor; null if a variable's type_info is only
  // inside a constraint's argument's, which is not handled yet.
  std::optional<HiddenFields> HiddenFieldsOf(const semantics::ConstructorTypes &);
  // How many of an instance's type variables its constraints do not have,
  // each with a type_info in its typeclass_info.
  unsigned UnconstrainedInstanceVariables(const semantics::InstanceHead &);
  // Where a constrained variable's type_info is: the typeclass_info of the
  // first constraint that has it as an argument, `first` being the first
  // typeclass_info's place, and the word of it, after the method table and
  // the superclasses' typeclass_infos.
  std::optional<std::pair<unsigned, unsigned>> ConstrainedPlace(unsigned var,
      llvm::ArrayRef<semantics::ClassConstraint>, unsigned first);
  // Where a closure's captures have the type_info of each type variable:
  // the capture, and the word of it if that is a typeclass_info, or else 0.
  using CapturePlaces =
      llvm::DenseMap<unsigned, std::pair<unsigned, unsigned>>;
  // What a closure's layout says of a capture of this type, as
  // merk.closure's `captures`; null if code generation has failed.
  void NoteArrayArguments(mlir::Block *entry, mlir::Location loc);
  mlir::Attribute UndescribedCapture(const semantics::Type &, parser::CharBlock);
  mlir::Attribute CaptureTypeAttr(const semantics::Type &,
      const CapturePlaces &, parser::CharBlock);
  // Whether a descriptor can be made for the type without an error.
  bool CanDescribe(const semantics::Type &);
  // Null on a device, which never copies a closure.
  mlir::ArrayAttr CapturesAttr(llvm::ArrayRef<mlir::Attribute>);
  // A constructor's arguments' types in `type`, an existentially quantified
  // type variable numbered from ExistentialBase(type) by its order, so that it
  // is none of the type's.
  llvm::SmallVector<const semantics::Type *> ArgumentsOf(
      const semantics::Type *type, const semantics::ConstructorTypes &);
  // The first such number: kCellExistential, or past the type's variables, as
  // an argument's type may have its own constructor's.
  unsigned ExistentialBase(const semantics::Type &);
  // The types of a constructor's cell's fields in `type`, its hidden fields
  // first, which are `hidden`; none if one is not represented.
  std::optional<llvm::SmallVector<mlir::Type>> CellFields(const semantics::Type *,
      const semantics::ConstructorTypes &, HiddenFields &hidden);
  // The constructor of `type` with that name and arity.
  const semantics::ConstructorTypes *ConstructorOf(
      const semantics::Type *, llvm::StringRef name, unsigned arity);
  // An existentially quantified type variable's type_info at `place` among a
  // deconstruction's fields.
  mlir::Value HiddenTypeInfo(mlir::ValueRange fields,
      std::pair<unsigned, unsigned> place, mlir::Location);
  // Whether values of a type can be compared yet: integers, floats, strings,
  // words, arrays of those that can be, terms whose constructors' arguments
  // can be, at any depth, and terms of abstract imported types.
  bool Comparable(mlir::Type, llvm::StringSet<> &seen);
  // Whether a type is a term of another module's abstract type, whose
  // constructors this module cannot see, so that its values are unified and
  // compared through its descriptor, which that module defines.
  bool IsAbstract(mlir::Type);
  // The semidet procedure that unifies two terms of a type that is
  // Comparable, made the first time: it switches on the first, and tests
  // that the second has the same constructor and equal arguments.
  merk::ProcOp UnifyProc(merk::TermType);
  // A type's user-defined equality and comparison, if it has either
  // (reference manual, "User-defined equality and comparison").
  const semantics::UserEquality *UserEqualityOf(const semantics::Type *);
  // Calls a type's equality or comparison predicate on x and y, at the
  // type's instance `type`; the comparison's result, or for the equality
  // a null value; failed_ if it cannot.
  bool CallUserPredicate(const semantics::Symbol &predicate, bool comparison,
      const semantics::Type *type, mlir::Value x, mlir::Value y,
      mlir::Location loc, mlir::Value &result);
  merk::ProcOp UnifyArrayProc();
  // An element, with the type_info of the elements' type, if the module does
  // not see its layout (ElementTypeInfo).
  mlir::Value ArrayElement(mlir::Value array, mlir::Value index,
      mlir::Value elementTypeInfo, mlir::Location);
  // The array with that element set, which may be the same array.
  mlir::Value ArrayWithElement(mlir::Value array, mlir::Value index,
      mlir::Value element, mlir::Value elementTypeInfo, mlir::Location);
  mlir::Value ArraySize(mlir::Value array, mlir::Location);
  mlir::Value InArrayBounds(
      mlir::Value array, mlir::Value index, mlir::Location);
  mlir::Value CompareInts(mlir::arith::CmpIPredicate, mlir::Value, mlir::Value,
      mlir::Location);
  // Binds each of `out` to the value at its place. Returns true: the goal is
  // generated, as the builtins' callers ask.
  bool GiveOutputs(
      llvm::ArrayRef<BodyVar> out, std::initializer_list<mlir::Value> values);
  // Reports a call of a library module not compiled yet. Returns true: the goal
  // has been dealt with.
  bool LibraryCallNotYet(const Body &, const semantics::Symbol &);
  // Whether a call of an integer or float module that is not built in has been
  // dealt with, which it has only if it was reported.
  bool NotBuiltIn(const Body &, const semantics::Symbol &);
  std::optional<mlir::Value> FloatConversion(llvm::StringRef name,
      llvm::ArrayRef<mlir::Value> in, BodyVar output, const ProcedureBody &body,
      mlir::Location loc);
  // A float module's bits or from_bits, a reinterpretation.
  std::optional<mlir::Value> FloatBits(llvm::StringRef name,
      llvm::ArrayRef<mlir::Value> in, BodyVar output, const ProcedureBody &body,
      mlir::Location loc);
  // A sized integer module's from_int, which fails, or det_from_int, which
  // throws, for an int outside the type's range.
  bool FromInt(const Body &, const semantics::Symbol &,
      llvm::ArrayRef<BodyVar> arguments, const ProcedureBody &,
      llvm::StringRef module, bool function);
  mlir::Value IntegerDivide(mlir::Value a, mlir::Value b, llvm::StringRef module,
      llvm::StringRef what, bool floor, bool remainder, mlir::Location);
  mlir::Value IntegerShift(mlir::Value value, mlir::Value amount,
      llvm::StringRef module, llvm::StringRef what, bool left, bool checked,
      mlir::Location);
  mlir::Value IntegerRotate(mlir::Value value, mlir::Value amount,
      llvm::StringRef module, llvm::StringRef name, bool left, bool checked,
      mlir::Location);
  // Comparison in the standard ordering (reference manual, "The standard
  // ordering"), as unification: compare.T for a term type, made the first
  // time, one procedure for arrays, and the value of a comparison, null after
  // an error. `generic` is whether the type is one that a type variable
  // stands for in its context: there, as through a type_info, a NaN cannot be
  // compared.
  merk::ProcOp CompareProc(merk::TermType);
  merk::ProcOp CompareArrayProc();
  mlir::Value Compare(mlir::Value x, mlir::Value y,
      const semantics::Type *, bool generic, mlir::Location);
  std::optional<merk::TermType> ComparisonType();
  mlir::Value ComparisonValue(llvm::StringRef functor, mlir::Location);
  mlir::Value IsComparison(
      mlir::Value result, llvm::StringRef functor, mlir::Location);
  mlir::Value ThreeWay(mlir::Value less, mlir::Value greater, mlir::Location);
  // The comparison `functor` if `condition` holds, or else what `otherwise`
  // makes, in the else part.
  mlir::Value ComparisonIf(mlir::Value condition, llvm::StringRef functor,
      mlir::Location, llvm::function_ref<mlir::Value()> otherwise);
  // Succeeds at once with `value`, if `condition` holds.
  void SucceedIf(mlir::Value condition, mlir::Value value, mlir::Location);
  // A term's constructor's place among `cases`, the cases of a switch on it.
  mlir::Value ConstructorIndex(
      mlir::Value term, mlir::ArrayAttr cases, mlir::Location);
  // A call of builtin's compare, its operators, ordering or unify.
  bool CompareBuiltin(const Body &, const Procedure &,
      llvm::ArrayRef<BodyVar> arguments, const ProcedureBody &);
  // A call of io's write or print, or their _line forms, to the standard
  // output.
  // A type's type variables, in order of first appearance.
  llvm::SmallVector<unsigned> VariablesOf(const semantics::Type &);
  // Makes the merk.type_ctor of a type's constructor, with its unify entry,
  // the first time; false with an error if it cannot have one yet.
  bool EnsureDescriptor(const semantics::Type &, parser::CharBlock at);
  bool EnsureVoidDescriptor();
  merk::TypeCtorOp EmitDescriptor(llvm::StringRef constructor, llvm::StringRef module,
      llvm::StringRef name, llvm::StringRef kind, llvm::StringRef linkage,
      unsigned arity, mlir::Type term, merk::ProcOp unify, merk::ProcOp compare, mlir::ArrayAttr functors);
  // A descriptor's table of its constructors, for merk.type_ctor, and a field's
  // type in it; null after an error.
  mlir::ArrayAttr FunctorsAttr(const semantics::Type *canonical, parser::CharBlock);
  mlir::Attribute FieldTypeAttr(const semantics::Type &, parser::CharBlock,
      const HiddenFields *hidden = nullptr);
  // A higher-order type's entry, which reports a unification or comparison of
  // closures and stops the program, as mmc's does.
  merk::ProcOp HigherOrderEntry(bool compare, llvm::StringRef constructor);
  merk::ProcOp DescriptorEntry(bool compare, llvm::StringRef constructor,
      const semantics::Type *canonical, mlir::Type represented, bool dummy,
      parser::CharBlock at);
  // The test that two values of a Comparable type are equal: arith's
  // comparison of integers or floats, or a call of the terms' unify
  // procedure.
  void Equal(mlir::Value, mlir::Value, const semantics::Type *, mlir::Location);
  // X = f(Y1, ..., Yn) of a term X: a construction, or a deconstruction,
  // with a test of X's constructor first if it can fail.
  void TermUnify(const Body &, const ProcedureBody &);
  bool IsOutput(const semantics::ArgMode &mode) {
    return modes_.ops().IsFree(mode.initial) &&
        !modes_.ops().IsFree(mode.final);
  }
  // An argument free before and after, as of mode free >> free, carries
  // nothing either way, so it is not passed, as one of a type with no values
  // is not, and as mmc passes it.
  bool IsUnused(const semantics::ArgMode &mode) {
    return modes_.ops().IsFree(mode.initial) &&
        modes_.ops().IsFree(mode.final);
  }
  // An argument that the call clobbers, as of mode di: its caller does not
  // use it again (Overton, 3.2.3). Mostly clobbered, as of mdi, is not, as
  // backtracking may still use it.
  bool IsClobbered(const semantics::ArgMode &mode) {
    const semantics::Inst *final{mode.final};
    while (final->kind == semantics::InstKind::Defined) {
      final = modes_.insts().Expand(final);
    }
    return (final->kind == semantics::InstKind::Ground ||
               final->kind == semantics::InstKind::Any) &&
        final->uniqueness == semantics::Uniqueness::Clobbered;
  }
  // Marks a resize whose array the call clobbers, as array.resize's
  // array_di does, so that a GPU process frees the old array after it
  // (FreeAtLastUse).
  void MarkClobbers(merk::ArrayResizeOp resize, const semantics::ArgMode &mode) {
    if (IsClobbered(mode)) {
      resize->setAttr("merk.clobbers", builder_.getUnitAttr());
    }
  }
  // The procedure's merk.proc, declared if it is not defined yet; null
  // after reporting the reason if it cannot be.
  bool Defined(const Procedure &) const;
  merk::ProcOp ProcFor(const Procedure &, llvm::ArrayRef<const semantics::Type *>,
      parser::CharBlock at);
  // A procedure's body, or its word copy's (WordProcFor).
  void GenerateBody(const ProcedureBody &, bool words = false);
  // With -fstub-unimplemented, the body of a procedure that code generation
  // cannot make: it reports what is not implemented, and ends the program.
  void StubBody(merk::ProcOp, parser::CharBlock at);
  void GenerateEmpty(const Procedure &);
  void GenerateUnchecked(const Procedure &);
  void GenerateAggregate(const Procedure &);
  // A procedure's body from its foreign_proc: a call of the C function
  // around the foreign_proc's code, which is added to foreignCode_.
  void GenerateForeign(const Procedure &, const parser::ForeignProcPragma &);
  void Goal(const Body &, const ProcedureBody &);
  // A unification that must match (semantics::Unify::mustMatch), whose
  // tests throw a software error instead of failing.
  void MustMatch(const Body &, const ProcedureBody &);
  void GoalBody(const Body &, const ProcedureBody &);
  // Says which type_infos describe the polymorphic values bound so far.
  void AnnotateRoots(const ProcedureBody &);
  // Says which type_infos describe `value` of `type`, if it needs them and
  // this code has them. Returns whether nothing more is needed.
  bool NoteRoot(mlir::Value value, const semantics::Type *type);
  // Whether `value` of `type` has its note, or needs none.
  bool Noted(mlir::Value value, const semantics::Type *type) const;
  // Makes the descriptors a root's type needs for the runtime to name it.
  void EnsureRootDescriptors(const semantics::Type *);
  void EnsureRootDescriptors(const semantics::Type *, llvm::StringSet<> &seen);
  // X = c, for a literal or a character c; null after reporting a constant
  // not handled.
  mlir::Value Constant(const Body &, const ProcedureBody &);
  // A #line directive for the C compiler, for a range of the source.
  std::string LineDirective(parser::TokenRange);
  std::string LineDirective(parser::CharBlock);
  // The #include of an include_file(Path) of foreign_decl or foreign_code:
  // a relative path is relative to the directory of the module's source
  // (reference manual, "Adding foreign declarations"); `at` is the code's
  // place in its source, which may be an imported module's.
  std::string IncludeDirective(
      const parser::ForeignCode &, parser::CharBlock at);
  std::string ForeignText(const parser::ForeignCode &, parser::CharBlock at);
  void Call(const Body &, const Procedure &, llvm::ArrayRef<BodyVar> arguments,
      const ProcedureBody &);
  // A call of a predicate or function of int, uint, the sized integer
  // modules or float that code generation has built in, as arith
  // operations; false if it is to be called instead.
  bool Builtin(const Body &, const Procedure &,
      llvm::ArrayRef<BodyVar> arguments, const ProcedureBody &);
  // A call of a function of math or of a sized float's math module, as math
  // operations after the library's domain check; false if it is to be
  // called instead.
  bool MathBuiltin(const Body &, const Procedure &,
      llvm::ArrayRef<BodyVar> arguments, const ProcedureBody &);
  // A call of a predicate or function of the library's array module, which
  // code generation has built in as merk's array operations; false if it
  // is to be called instead.
  bool CompiledArrayCall(const Body &, const semantics::Symbol &);
  bool ArrayBuiltin(const Body &, const Procedure &,
      llvm::ArrayRef<BodyVar> arguments, const ProcedureBody &);
  // ElementTypeInfo of the first of a call's arguments that is an array.
  mlir::Value ArgumentElementTypeInfo(llvm::ArrayRef<BodyVar> arguments,
      const ProcedureBody &body, mlir::Location loc, semantics::TokenRange at);
  mlir::Value ElementTypeInfo(const semantics::Type *array,
      mlir::Type represented, mlir::Location, semantics::TokenRange,
      bool forTerms = false);
  // A call of a field's function or its update function, which no module
  // defines: the unifications that the manual defines it by.
  void FieldAccess(const Body &, const Procedure &,
      llvm::ArrayRef<BodyVar> arguments, const ProcedureBody &);
  // X = Y, or X = c, with both bound: a test.
  void Test(const Body &, mlir::Value, mlir::Value, const semantics::Type *);
  // Tests a value against the bound parts of a partially instantiated term.
  void TestPartial(const Body &goal, mlir::Value value, const Body &partial,
      const ProcedureBody &body);
  const Body *PartialTerm(const ProcedureBody &body, BodyVar var) const {
    return partialTerms_.lookup({&body, var});
  }
  // A call in its procedure's own modes, each output a fresh value.
  // The type_infos and then the typeclass_infos a procedure takes, or none
  // with an error if it has what code generation does not handle yet.
  std::optional<llvm::SmallVector<mlir::Type>> HiddenInputs(
      const Procedure &, parser::CharBlock);
  // A typeclass_info, as polymorphism analysis says it is made.
  mlir::Value DictionaryValue(
      const semantics::Dictionary &, mlir::Location, parser::CharBlock);
  // A type class's methods' procedures, in the order of its instances'
  // method tables.
  llvm::SmallVector<const Procedure *> MethodSlots(const semantics::Symbol &);
  // The type_infos and typeclass_infos an existentially typed procedure gives
  // its caller, before its other outputs.
  llvm::SmallVector<mlir::Type> HiddenOutputs(const Procedure &);
  // What goals give are kept as values of variables that are not the body's,
  // so that they leave an if-then-else or a switch as a variable's value does:
  // a branch's own stay its own, as the types they describe do.
  static constexpr BodyVar kFirstGivenVar{1u << 30};
  mlir::Value Given(const void *node);
  void Give(const void *node, mlir::Value);
  // What a goal gives says the type of a type variable, for typeInfos_.
  void GiveTypeInfo(const semantics::TypeInfo &, mlir::Value, mlir::Location);
  void GiveTypeInfo(const semantics::Type &, mlir::Value, mlir::Location);
  void GiveDictionary(const semantics::Dictionary &, mlir::Value, mlir::Location);
  // Whether what a clause gives can be made at the end of the body.
  bool CanMake(const semantics::TypeInfo &);
  bool CanMake(const semantics::Dictionary &);
  template <typename Range> bool CanMakeAll(const Range &nodes) {
    return llvm::all_of(nodes, [&](const auto *node) { return CanMake(*node); });
  }
  // The type_info a goal passes for a type that has types goals gave, which
  // has no procedure of its own to test or compare it.
  mlir::Value GivenTypeInfo(const Body &, const semantics::Type *, mlir::Location);
  // Add a call's hidden input to `inputs`; after an error, failed_ is set.
  void PassTypeInfo(const semantics::TypeInfo &,
      llvm::SmallVectorImpl<mlir::Value> &inputs, mlir::Location,
      parser::CharBlock at);
  void PassDictionary(const semantics::Dictionary &,
      llvm::SmallVectorImpl<mlir::Value> &inputs, mlir::Location,
      parser::CharBlock at);
  // The symbol of an instance's method table, declaring it if it is new.
  std::string InstanceSymbol(const semantics::InstanceHead &);
  // A procedure with no body yet, its inputs `hidden` and then its modes' and
  // types'; none with an error for a type code generation cannot represent.
  merk::ProcOp NewProc(llvm::StringRef name, parser::CharBlock at,
      llvm::ArrayRef<mlir::Type> hidden, llvm::ArrayRef<semantics::ArgMode> modes,
      llvm::ArrayRef<const semantics::Type *> types, merk::Determinism,
      llvm::ArrayRef<mlir::Type> hiddenOutputs = {});
  // An instance method's procedure, which takes the instance's hidden
  // arguments and then the method's.
  merk::ProcOp MethodProc(const ProcedureBody &);
  // The method tables of the module's instances, and the procedures in them,
  // which take a typeclass_info and the method's arguments as the type class
  // declares them, and call the instance's method.
  void GenerateInstances();
  // The body of an instance's method in this mode, if this module has it.
  const ProcedureBody *MethodBody(
      const semantics::InstanceHead &, const Procedure &);
  void GenerateDispatch(const semantics::InstanceHead &, const Procedure &,
      const ProcedureBody &, llvm::StringRef name);
  // `freeIsVoid`: a type variable with no type_info is one that nothing
  // determines, which has the type void.
  mlir::Value TypeInfoOfType(const semantics::Type *, mlir::Location,
      parser::CharBlock, bool freeIsVoid = false);
  mlir::Value TypeInfoValue(
      const semantics::TypeInfo &, mlir::Location, parser::CharBlock);
  // A value at another instance of its type, such as list(int) at list(T):
  // one word whichever, so they meet at the word.
  mlir::Value Coerce(mlir::Value, mlir::Type, mlir::Location);
  void NoteWordType(mlir::Value word, mlir::Type, mlir::Location);
  void Called(const Body &, const Procedure &, llvm::ArrayRef<BodyVar>,
      const ProcedureBody &);
  // Closures (design document, Lowering, "Closures"). X = Lambda: the lambda
  // expression's procedure, which takes the values it captures and then its
  // inputs and gives a word for each output, and a closure of its entry.
  void LambdaClosure(const Body &, const ProcedureBody &);
  // The closure of a procedure made of `inner`, a goal of the body run in it,
  // for a lambda expression or a try goal's goal, whose procedure `key` names
  // for the body's word copy. The procedure takes what it captures, the
  // variables bound outside it that `inner` uses but `head` does not have,
  // then the values of `inputVars`, of `inputTypes`; it gives `outputs`
  // words, which `results` makes after the goal. `arguments` are the
  // closure's own. Null if it cannot be made, which this reports.
  struct ClosureArgument;
  // A try goal's expansion (desugar.cpp, DesugarTry): its goal outlined as a
  // closure, which exception.try or try_io calls in place of
  // magic_exception_result; the closure gives the variables the goal binds
  // that the goals after it use, as a tuple. A switch on the result runs the
  // then part with those, the else part, or the catches.
  void Try(const Body &, const ProcedureBody &);
  // A det or semidet try goal as merk.try.
  void TryRegion(const Body &goal, const ProcedureBody &, const Body &tryGoal,
      parser::Determinism, llvm::ArrayRef<BodyVar> outputs,
      const semantics::SwitchCase &exceptionCase,
      llvm::ArrayRef<const Body *> thenGoals, const Body *elseGoal,
      const semantics::Type *resultType);
  mlir::Value OutlineClosure(const Body &key, const Body &inner,
      llvm::ArrayRef<BodyVar> head, llvm::ArrayRef<ClosureArgument> arguments,
      llvm::ArrayRef<BodyVar> inputVars, llvm::ArrayRef<mlir::Type> inputTypes,
      unsigned outputs, merk::Determinism determinism, bool committed,
      std::optional<llvm::SmallVector<BodyVar>> wordOutputs,
      const ProcedureBody &body,
      llvm::function_ref<llvm::SmallVector<mlir::Value>(mlir::Location)>
          results);
  // X = p(Y1, ..., Yn): a closure of a procedure with its first n arguments.
  void NameClosure(const Body &, const ProcedureBody &);
  // X(Y1, ...), or Z = X(Y1, ...).
  void HigherOrderCall(const Body &, const ProcedureBody &);
  // For each of a closure's arguments, after those it captured: whether it is
  // an output, and whether the procedure its entry calls leaves it out, as
  // of a type with no values.
  struct ClosureArgument {
    bool output;
    bool dummy;
  };
  // The entry of the closures of `proc` that capture its first `captured`
  // inputs, made the first time: it takes the closure and a word for each
  // input, calls the procedure with the captured values and those, and gives
  // a word for each output.
  merk::ProcOp ClosureEntry(merk::ProcOp proc, unsigned captured,
      llvm::ArrayRef<ClosureArgument>, parser::CharBlock at);
  // The entry of a closure of a procedure code generation has built in, with
  // the closure goal's `captured` values: a body of its own, made the first
  // time; null if the procedure is not built in.
  merk::ProcOp BuiltinEntry(const Body &, const Procedure &,
      llvm::ArrayRef<const semantics::Type *> types, unsigned captured,
      bool &failed);
  // A word copy of a procedure: it gives every output as a word, one of a
  // type with no values as the word 0, so that the procedures that give words,
  // closures' entries, lambda expressions' procedures and other copies, call
  // it in tail position as a tail call whatever the outputs' types (design
  // document, Lowering, "Closures"). Declared the first time, and its body
  // made after the module's procedures'. The body of a procedure of this
  // module that can have one: not a foreign_proc, nor existentially typed.
  merk::ProcOp WordProcFor(const ProcedureBody &);
  const ProcedureBody *CopyableBody(const Procedure &);
  // In a body that gives words, the conversions of the words that
  // merk.each's continuations and nondet calls' give, to the outputs' types,
  // where nothing uses them.
  static void EraseUnwordedOutputs(mlir::Region &);
  // In a body that gives words: the words of its outputs, `outputs`.
  llvm::SmallVector<mlir::Value> WordResults(
      llvm::ArrayRef<BodyVar> outputs, const ProcedureBody &, mlir::Location);
  mlir::Value ZeroWord(mlir::Location loc) {
    return merk::ToWordOp::create(builder_, loc, merk::WordType::get(&context_),
        IntegerConstant(builder_.getI64Type(), 0, loc));
  }
  // Sets an output's value from the word a call gave: in a body that gives
  // words, the word of one of a type with no values is kept, so that it can
  // be the body's own.
  void SetFromWord(BodyVar, mlir::Value word, const ProcedureBody &,
      mlir::Location);
  void IfThenElse(const Body &, const ProcedureBody &);
  void Disjunction(const Body &, const ProcedureBody &);
  void DisjunctionFrom(const Body &, std::size_t next, const ProcedureBody &);
  // Nondeterministic code (design document, Lowering, "Nondeterministic
  // code"). Whether a procedure or a goal, as the goals around it see it,
  // can have more than one solution.
  bool Nondeterministic(const Procedure &);
  static bool Nondeterministic(const Body &, const ProcedureBody &);
  // Whether a goal with at most one solution as the goals around it see it
  // has parts with more than one, of which it then takes the first.
  bool NeedsCommit(const Body &, const ProcedureBody &);
  void Commit(const Body &, const ProcedureBody &);
  // A disjunction with more than one solution, as merk.disj in merk.each.
  void NondetDisjunction(const Body &, const ProcedureBody &);
  // An if-then-else whose condition has more than one solution, as
  // merk.soft_ite in merk.each.
  void SoftIte(const Body &, const ProcedureBody &);
  // Starts merk.each, for a goal with branches of which one or more has
  // more than one solution, and generates the goal in its generator.
  merk::EachOp BeginEach(mlir::Location);
  // `condition` generates the condition, which takes a trail mark if it may
  // bind a variable older than it; `otherwiseGoal` is the goal that
  // `otherwise` generates, if it is one.
  void Ite(semantics::TokenRange, llvm::function_ref<void()> condition,
      bool conditionBindsOlder, const Body *thenPart,
      llvm::function_ref<void()> otherwise, const ProcedureBody &,
      const Body *otherwiseGoal = nullptr);
  void Switch(const Body &, const ProcedureBody &);
  // A switch on a string or a float, whose cases are tested in turn: from
  // the case `next` on, each case's constants as `constants` has them.
  void TestCases(const Body &, std::size_t next, mlir::Value,
      llvm::ArrayRef<llvm::SmallVector<mlir::TypedAttr>> constants,
      const ProcedureBody &);
  // Whether the value is one of the constants.
  mlir::Value IsOneOf(
      mlir::Value, llvm::ArrayRef<mlir::TypedAttr> constants, mlir::Location);
  void Not(const Body &, const ProcedureBody &);
  // Open terms (MLIRGenOpen.cpp; design document, Language extensions,
  // "Open terms"). open(T) and closed(T), by their constructors.
  bool IsOpenType(const semantics::Type *);
  // Whether other modules' objects use the module's symbol: an exported
  // one, or any of a module with submodules, which see all its
  // declarations (reference manual, "Visibility rules").
  bool SeenOutside(const semantics::Symbol &symbol) const {
    return symbol.exported || resolution_.hasSubmodules();
  }
  bool IsClosedType(const semantics::Type *);
  bool MentionsOpenType(const semantics::Type *);
  // The term type of open(T)'s cells, `open.open(T)`, whose type_def is
  // T's constructors with every field a word, which lowering lays out as
  // the open layout; none if T has no constructors this module sees.
  std::optional<merk::TermType> OpenTermType(const semantics::Type *open);
  // The value an open word of the type refers to, past bound variables.
  mlir::Value OpenDeref(
      mlir::Value word, const semantics::Type *open, mlir::Location);
  // An open term's word, with its note for the collector, as a body
  // variable's has (AnnotateRoots): of open(U), or of closed(U), whose word
  // in an open term is a box or a variable's reference, not U's word, as
  // open(closed(U)) is closed(U). Null if that failed.
  mlir::Value NotedOpenWord(mlir::Value, const semantics::Type *);
  // A value of type U as an open(U)'s word: itself if U is open, else
  // to_open's; null if code generation has failed.
  mlir::Value ToOpenWord(
      mlir::Value, const semantics::Type *, mlir::Location, parser::CharBlock);
  // An open(U)'s word as a ground U, failing if it is not ground.
  mlir::Value FromOpenWord(mlir::Value word, const semantics::Type *,
      mlir::Location, parser::CharBlock);
  // X = f(...) with X dereferenced and bound: its functor tested if
  // `test`, each free argument given its field, and each bound one unified
  // with it. The free arguments' values, by their order; none on failure.
  std::optional<llvm::SmallVector<mlir::Value>> OpenRead(const Body &goal,
      const ProcedureBody &body, mlir::Value deref, merk::TermType term,
      bool test);
  // The open words of a construction's arguments, a free one a new
  // variable; none on failure.
  std::optional<llvm::SmallVector<mlir::Value>> OpenArguments(
      const Body &goal, const ProcedureBody &body);
  void OpenGetStructure(
      const Body &goal, const ProcedureBody &body, merk::TermType term);
  // closed(T) values that may be unbound (design document, "Open terms as
  // built"). Such a variable holds closed(T)'s open word, a box or a variable's
  // reference, rather than T's word: one whose inst has `any` in it before some
  // goal, a head variable whose mode does, or one this procedure's code has
  // given an open word.
  bool ClosedOpen(const ProcedureBody &, BodyVar);
  // How a type's values are encoded in the open layout when code
  // generation inlines to_open and from_open, as runtime/open.h's
  // OpenEncodingOf has it: Shifted with the bits it keeps (0 for all of an
  // enumeration's), Boxed, or ClosedBox; nullopt for a type the runtime's
  // walkers convert.
  struct ScalarEncoding {
    enum class Kind { Shifted, Boxed, ClosedBox } kind;
    unsigned bits{0};
  };
  std::optional<ScalarEncoding> OpenScalar(const semantics::Type *);
  // Whether a parameter takes an argument of this type as an open word: a
  // closed(T) whose mode has `any` in it.
  bool OpenParameter(const semantics::ArgMode &, const semantics::Type *);
  // A closed(T) value as its open word if `open`, boxing T's word, or else as
  // T's word, unboxing it (merk_open_closed_value).
  mlir::Value ClosedAs(mlir::Value, bool open, const semantics::Type *closed,
      mlir::Location, parser::CharBlock);
  // After a goal: each closed(T) variable it bound in the representation
  // ClosedOpen gives it.
  void NoteClosedValues(const Body &goal, const ProcedureBody &body);
  // X = closed(Y), X = Y, or a test, with X a closed(T) that holds an open
  // word.
  void ClosedUnify(const Body &goal, const ProcedureBody &body);
  // What the runtime's open walkers cannot hold yet in the open part of a
  // type: arrays, higher-order values and existentially typed constructors,
  // or none. With `closedToo`, inside closed(U) too, which only unification
  // walks.
  std::optional<std::string> OpenShapeNotYet(const semantics::Type *,
      bool inOpen, bool closedToo,
      llvm::SmallPtrSetImpl<const semantics::Type *> &seen);
  // Reports the first of a call's arguments whose type has such a shape;
  // whether one has.
  bool ReportOpenShapes(const Body &goal, llvm::ArrayRef<BodyVar> arguments,
      const ProcedureBody &body, bool closedToo);
  // A call of the module process whose argument's type has open terms in
  // it and that receives a message, which open.receive must; whether it is
  // one.
  bool ReportOpenMessages(const semantics::Procedure &callee, const Body &goal,
      llvm::ArrayRef<BodyVar> arguments, const ProcedureBody &body);
  // Whether the procedure can bind open variables, so that its goals that
  // catch failure mark the trail: whether a variable of its has a type that
  // mentions open(T) or closed(T).
  bool Trails(const ProcedureBody &);
  // Whether a goal may bind a variable older than it, which its failure
  // must undo, so that it needs a trail mark: it names a variable bound
  // before it whose type mentions open types or whose inst has `any` in it
  // somewhere (BodyVarInfo::any). What it binds of its own variables is
  // unreachable once it has failed.
  bool BindsOlder(const Body &goal, const ProcedureBody &body);
  // The trail's operations (runtime/open.h).
  mlir::Value TrailMark(mlir::Location);
  void TrailUndo(mlir::Value mark, mlir::Location);
  void TrailRelease(mlir::Value mark, mlir::Location);
  mlir::Value TrailMarks(mlir::Location);
  // The goal's fresh variables, made unbound variable cells before it.
  void FreshVariables(const Body &, const ProcedureBody &);
  // A unification of an open term: X = Y, full unification, or a goal
  // that code generation does not do yet, reported.
  void OpenUnify(const Body &, const ProcedureBody &);
  // Whether the unification is one of an open term's.
  bool IsOpenUnify(const Body &, const ProcedureBody &);
  // The unification of two values of open(T) or closed(T), the type.
  void OpenEqual(
      mlir::Value x, mlir::Value y, const semantics::Type *, mlir::Location);
  // A type's unify procedure's walk: the pair of cells saved, as integers,
  // the steps since and the steps at which the next is saved, along last
  // fields, and the levels of other fields (OpenUnifyProc).
  struct OpenWalk {
    mlir::Value savedX, savedY, steps, limit, depth;
  };
  // Unifies two words of the type's open layout, the type being open(U),
  // closed(U) or U itself: inline for a scalar, by the type's own procedure
  // (OpenUnifyProc) for one of known constructors, continuing `walk` or
  // starting one if it is null, and by the runtime's generic walker for any
  // other. False after an error.
  bool OpenUnifyWords(mlir::Value x, mlir::Value y, const semantics::Type *,
      const OpenWalk *walk, mlir::Location);
  // The type whose open layout's words a type's are, past open(_) and
  // notags (OpenUnifyProc).
  const semantics::Type *OpenUnifiedAs(const semantics::Type *);
  // A ground type's procedure unifying two words of its open layout, made
  // once: unify_open.<type>(x, y, walk...), semidet. Null if the type has no
  // known constructors, or type variables in it or in its constructors'
  // arguments, which the runtime's walker takes.
  merk::ProcOp OpenUnifyProc(const semantics::Type *);
  // In a type's unify procedure, two dereferenced words that are cells of
  // the type, neither the other.
  bool OpenUnifyCells(mlir::Value a, mlir::Value b, const semantics::Type *,
      merk::TermType, llvm::ArrayRef<semantics::ConstructorTypes>,
      llvm::ArrayRef<llvm::SmallVector<const semantics::Type *>> arguments,
      const OpenWalk &, mlir::Location);
  // Starts the unification of two dereferenced open words: done if they
  // are the same, and either that is an unbound variable bound to the
  // other. Leaves the builder where neither is, a block to end, and gives
  // the outermost op, after which the code that follows goes.
  mlir::Operation *OpenUnifyUnlessBound(
      mlir::Value a, mlir::Value b, mlir::Location);
  // Whether a dereferenced open word is an unbound variable.
  mlir::Value IsOpenVariable(mlir::Value word, mlir::Location);
  mlir::Value OpenCompare(mlir::Location);
  // An open(T) word's note as a garbage collector root (NoteRoot).
  // Notes an open term's word of T's open layout, T being closed(U) for a
  // box, with open(T)'s type_info.
  bool NoteOpenRoot(mlir::Value, const semantics::Type *argument);
  mlir::Value KeptTypeInfo(const semantics::Type *, mlir::Location);
  mlir::Value VariableTypeInfo(unsigned var);
  // open(T)'s type_infos made in each procedure, by T.
  llvm::DenseMap<std::pair<mlir::Operation *, const semantics::Type *>,
      mlir::Value>
      openTypeInfos_;
  // This procedure's closed(T) variables given open words, and its head
  // variables whose modes have `any` in them (ClosedOpen).
  llvm::DenseSet<BodyVar> closedWords_;
  llvm::DenseMap<const ProcedureBody *, bool> trails_;
  // A goal with an OpenMP directive (design document, "Target regions").
  void Omp(const Body &, const ProcedureBody &);
  // A trace goal, and its compile_time and run_time conditions.
  void Trace(const Body &, const ProcedureBody &);
  bool CompileTimeHolds(const parser::TraceCondition &);
  mlir::Value RunTimeHolds(const parser::TraceCondition &, mlir::Location);
  // A loop with a loop-associated directive, so far parallel do and target
  // teams distribute parallel do, as omp.parallel, omp.wsloop and
  // omp.loop_nest, with omp.target, omp.teams and omp.distribute for the
  // latter, whose body calls the loop's body procedure.
  void OmpLoop(const Body &, const ProcedureBody &);
  // The atomic directive on an update of an array's element
  // (MLIRGenAtomic.cpp).
  void OmpAtomic(const Body &, const ProcedureBody &);
  // The leaves of a loop's directive around its omp.loop_nest, in the current
  // block, which is in the target region if it is offloaded.
  void GenerateParallelLoop(const ParallelLoop &, const ProcedureBody &,
      mlir::Location);
  // The procedure that merk_try_iteration calls for an iteration of a
  // parallel loop on the host, as a closure's entry: it takes the closure,
  // the environment, which holds the loop's record, the loop's values and a
  // pointer to each reduction's private copy, and the index; calls `body`
  // with them; and stores its reductions' values.
  merk::ProcOp IterationProcedure(merk::ProcOp block,
      llvm::ArrayRef<IterationInput>, llvm::ArrayRef<LoopReduction>,
      std::int64_t step, llvm::StringRef name, mlir::Location);
  merk::ProcOp BlockProcedure(merk::ProcOp body,
      llvm::ArrayRef<IterationInput>, llvm::ArrayRef<LoopReduction>,
      std::int64_t step, llvm::StringRef name, mlir::Location);
  // A parallel loop on the host, made with its body called directly, whose
  // iterations catch what the body throws if it may throw, which is known
  // once the module's procedures are made (CatchIterations).
  struct PendingIteration {
    mlir::omp::ParallelOp parallel;
    mlir::omp::WsloopOp wsloop;
    mlir::Block *privates;
    merk::CallOp call;
    // The loads of the reductions' private copies for the call, and the
    // stores of its values.
    llvm::SmallVector<mlir::Operation *> loads;
    llvm::SmallVector<mlir::Operation *> stores;
    merk::ForeignCallOp exit;
    llvm::SmallVector<IterationInput> inputs;
    llvm::SmallVector<LoopReduction> reductions;
    // The loop's step, a constant.
    std::int64_t step;
    std::string name;
    mlir::Location loc;
  };
  std::vector<PendingIteration> pendingIterations_;
  // The pending loops whose body may throw made to catch it in each
  // iteration, through merk_try_iteration; the others keep their direct
  // call, and cost nothing.
  void CatchIterations();
  void CatchIteration(PendingIteration &);
  template <typename Operands>
  void AddReductions(Operands &, llvm::ArrayRef<LoopReduction>,
      mlir::ValueRange vars, mlir::Location);
  mlir::Value SharedSlots(std::size_t count, mlir::Location loc);
  void FreeShared(mlir::Value slots, std::size_t count, mlir::Location loc);
  void ShareCapturedScalars(mlir::omp::ParallelOp, mlir::Location loc);
  void LoadReductions(
      llvm::ArrayRef<LoopReduction>, const Body &call, mlir::Location);
  // A slot of the procedure that a target region updates, mapped tofrom
  // by reference, as Flang maps a reduction's variable: the region uses
  // its pointer, which becomes the region's argument.
  struct UpdatedSlot {
    mlir::Value slot;
    mlir::Type type;
    llvm::StringRef name;
  };
  static const UpdatedSlot *FindUpdatedSlot(
      llvm::ArrayRef<UpdatedSlot>, mlir::Value slot);
  mlir::Value MapSlot(mlir::Value slot, mlir::Type, mlir::omp::ClauseMapFlags,
      mlir::omp::VariableCaptureKind, llvm::StringRef name, mlir::Location);
  mlir::Value ArrayPointer(mlir::Value array, mlir::Location);
  // A target region around what `generate` builds, for the goal, which
  // maps the values it uses and those it binds, and `updated`. Its kernel
  // is `mode` (KernelOf); `hostEval` are the values computed on the host
  // for it, which become the bounds of the host's loop nest.
  void Target(const Body &, const ProcedureBody &,
      llvm::function_ref<void()> generate, bool combined,
      mlir::omp::TargetExecMode mode,
      mlir::ValueRange hostEval = {}, llvm::ArrayRef<UpdatedSlot> slots = {},
      mlir::Value device = {});
  // The value of the leaf's clause `id`, which takes one integer, `what`,
  // such as "device number": a null one if it has none, or nothing after an
  // error.
  std::optional<mlir::Value> IntegerClause(const omp::Leaf &, llvm::omp::Clause id,
      llvm::StringRef what, const ProcedureBody &, parser::CharBlock at,
      mlir::Location);
  // The leaf's device clause (IntegerClause), which may not name the host:
  // a target construct's code and data go together (design document,
  // Target regions, "No if and no nowait").
  std::optional<mlir::Value> DeviceNumber(const omp::Leaf &,
      const ProcedureBody &, parser::CharBlock at, mlir::Location);
  // The value of an integer clause's argument (IntegerClause), or nothing
  // after an error.
  std::optional<mlir::Value> IntegerTerm(const parser::DataTerm &,
      llvm::StringRef what, const ProcedureBody &, parser::CharBlock at,
      mlir::Location);
  // The do leaf's schedule clause, of a directive whose leaves are
  // `queue`; nothing after an error.
  std::optional<LoopSchedule> ScheduleOf(const omp::ConstructQueue &queue,
      const ProcedureBody &, parser::CharBlock at, mlir::Location);
  // A target teams region, whose teams each run the goal (docs/INPROGRESS.md,
  // Processes as teams).
  void TargetTeams(const Body &, const ProcedureBody &,
      const omp::ConstructQueue &, mlir::Value device);
  // The module's omp.declare_reduction for the operator on `type`, an
  // integer or a float, by value, made the first time, as Flang's ReductionProcessor makes
  // and names them.
  mlir::Value ReductionIdentity(
      ReductionOp op, mlir::Type type, mlir::Location loc);
  mlir::Value ReductionCombine(
      ReductionOp op, mlir::Value a, mlir::Value b, mlir::Location loc);
  mlir::omp::DeclareReductionOp DeclareReduction(
      ReductionOp, mlir::Type type, mlir::Location);
  // The directive's leaves with their clauses; none after reporting a
  // clause that none of them allows.
  mlir::Value MapArray(mlir::Value array, mlir::omp::ClauseMapFlags,
      llvm::StringRef name, mlir::Location);
  // The number of words of the cell of a term that can cross into a target
  // region, by copying its cell: a term of a type of one constructor, of
  // scalars only, two or more, whose pointer has no tag, or a mailbox
  // handle. None for any other type.
  std::optional<unsigned> FlatCell(mlir::Type);
  bool RecordArray(mlir::Type);
  // Whether a value of the type can cross into a target region.
  bool Mappable(mlir::Type);
  bool ConstantWord(mlir::Type);
  bool NeverMappable(
      mlir::Type, llvm::SmallVectorImpl<llvm::StringRef> &around);
  void Unmappable(parser::CharBlock at, mlir::Type, std::optional<BodyVar> var,
      const ProcedureBody &);
  bool WordMessage(mlir::Type);
  // Whether a message of the type is an array of one-word elements.
  bool ArrayMessage(mlir::Type);
  // Whether a message of the type is copied by its type_info between the
  // host and a device: any other ground type whose closures, if any, are not
  // in its arguments.
  bool CopiedMessage(const semantics::Type &, mlir::Type represented);
  // The message types that device code may send, by their keys.
  llvm::DenseMap<std::uint64_t, const semantics::Type *> messageTypes_;
  std::optional<std::uint64_t> MessageKey(
      const semantics::Type &, mlir::Type represented);
  void RegisterMessageTypes();
  // Process kinds that run on a GPU (MLIRGenProcesses.cpp): those the
  // module declares, numbered in that order; in a device's compile of them,
  // the start of each and the procedure that starts them by their numbers;
  // and their images, embedded and registered in the host's.
  llvm::SmallVector<const parser::ProcessDecl *> gpuKinds_;
  void CollectGpuKinds();
  const semantics::Procedure *KindProcedure(const parser::ProcessDecl &);
  void GenerateProcessStarts();
  void GeneratePlaceKernel();
  merk::ProcOp GenerateProcessStart(const parser::ProcessDecl &);
  // A GPU process kind's arguments in its kernel's words.
  std::optional<unsigned> KindWords(mlir::Type, llvm::StringSet<> &path);
  std::optional<merk::ConstructorAttr> OnlyConstructor(mlir::Type);
  std::string KindArgumentNotYet(const semantics::Type &);
  void PutKindWords(mlir::Value, llvm::SmallVectorImpl<mlir::Value> &words,
      mlir::Location);
  bool GpuWords(const Body &, llvm::ArrayRef<BodyVar> arguments,
      const ProcedureBody &);
  mlir::Value TakeKindWords(mlir::Type, mlir::Value words, std::int32_t &next,
      mlir::LLVM::LLVMFuncOp alloc, mlir::Location);
  bool RegisterProcessImages();
  // The loops that GPU processes run across their teams (docs/INPROGRESS.md,
  // GPU processes that run loops): in a device's compile of the kinds, each
  // loop's call of the runtime, and the body procedure that
  // merk_process_loop, or merk_team_loop, calls for an iteration, by the
  // loop's number, with the counter at `counter` among its inputs, each
  // reduction's value at its `input` from the thread's partial results, and
  // the others from the loop's words; the body's `output` result is the
  // reduction's next partial result. A loop under distribute parallel do
  // runs across the threads of the process's teams; under distribute, across
  // its teams, on each team's first wave; and under parallel do in the body
  // of a distribute loop, across the threads of the team.
  enum class ProcessLoopKind { Threads, Teams, Team };
  struct ProcessLoopReduction {
    unsigned input;
    unsigned output;
    ReductionOp op;
    mlir::Type type;
  };
  struct ProcessLoopCase {
    std::string body;
    llvm::SmallVector<mlir::Type> inputs;
    llvm::SmallVector<mlir::Type> results;
    unsigned counter;
    llvm::SmallVector<ProcessLoopReduction> reductions;
    ProcessLoopKind kind;
    // Under schedule(dynamic), how many iterations a thread claims at a
    // time, from the word after the loop's words, `claims`; 0 for the
    // static schedule.
    std::int64_t claimChunk{0};
    unsigned claims{0};
  };
  llvm::SmallVector<ProcessLoopCase> processLoops_;
  // The dyn_groupprivate clauses of the module's teams distribute loops in
  // GPU processes, by the loop's body procedure, which may be generated
  // after the loop; and the variable that each array.init gives, for them
  // (MarkGroupPrivateArrays).
  struct GroupPrivateLoop {
    std::string body;
    GroupPrivate clause;
    parser::CharBlock at;
  };
  llvm::SmallVector<GroupPrivateLoop> groupPrivateLoops_;
  llvm::DenseMap<mlir::Operation *, std::string> arrayInits_;
  // Marks each array that a dyn_groupprivate clause names, made by
  // array.init in its loop's body, as group private, and makes each such
  // body start by ending its last iteration's (merk_device_group_begin).
  void MarkGroupPrivateArrays();
  // The private clauses of a loop's leaves, checked; false after an error.
  bool PrivateClauses(const omp::ConstructQueue &,
      const semantics::TranslatedLoop &, parser::CharBlock at);
  // The dyn_groupprivate clause of a loop's leaves, if it has one, checked;
  // false after an error.
  bool GroupPrivateClause(const omp::ConstructQueue &, parser::CharBlock at,
      std::optional<GroupPrivate> &);
  void ProcessLoop(const ParallelLoop &, ProcessLoopKind, const ProcedureBody &,
      mlir::Location);
  // The bodies of the module that the bodies of GPU processes' distribute
  // loops reach, whose parallel do loops run across a team's threads.
  llvm::DenseSet<const ProcedureBody *> teamBodies_;
  void CollectTeamBodies();
  // The module's inline and no_inline pragmas (inlining_), and the mark of
  // a procedure of a predicate or function that has one.
  void CollectInlining();
  void MarkInlining(merk::ProcOp, const Procedure &);
  void CalledBodies(const Body &goal,
      llvm::SmallVectorImpl<const ProcedureBody *> &called,
      llvm::SmallVectorImpl<const Body *> *distributes);
  void GenerateProcessLoops();
  void ProcessLoopShare(const ProcessLoopCase &loop, mlir::Block *entry,
      mlir::Type generic, mlir::Location loc);
  merk::ProcOp ProcessLoopRounds(
      const ProcessLoopCase &loop, bool chunk, mlir::Location loc);
  merk::ProcOp ProcessLoopClaims(
      const ProcessLoopCase &loop, mlir::Location loc);
  static bool IsReductionInput(const ProcessLoopCase &loop, std::size_t index);
  // The constructor of a flat record of scalars, which a loop's body takes
  // in a word for each field rather than in one word, its boxed cell.
  std::optional<merk::ConstructorAttr> LoopRecord(mlir::Type);
  // Whether a kind's code, or a procedure of the module that it calls, has
  // a loop under distribute parallel do or distribute, for which the kind
  // takes teams.
  bool KindRunsLoops(const parser::ProcessDecl &);
  // The target region that code is generated in now, if any.
  mlir::omp::TargetOp EnclosingTarget();
  // process.send(Mailbox, Message, !IO) in a target region: a call of the
  // runtime's merk_device_send, with the message as a word and its
  // type_info made before the region, so that the host's reaches the
  // device as one of the region's values.
  bool SendInTarget(const Body &, llvm::ArrayRef<BodyVar> arguments,
      const ProcedureBody &, bool inRegion);
  bool ReceiveInTarget(const Body &, llvm::ArrayRef<BodyVar> arguments,
      const ProcedureBody &, bool inRegion);
  // A call of a process predicate that has a merk operation, just
  // generated, as that operation.
  void FormProcessOperation(const Body &, const Procedure &callee,
      llvm::ArrayRef<BodyVar> arguments, const ProcedureBody &);
  bool FormReceiveOp(
      const Body &, llvm::ArrayRef<BodyVar> arguments, const ProcedureBody &);
  merk::CallOp JustCalled(
      llvm::StringRef callee, std::optional<unsigned> inputs);
  // A call of a library's spawn, or of a kind's 'spawn_at$Kind', just
  // generated, as a merk.spawn.
  void FormSpawn(bool stack, bool place);
  void FormKindSpawn(const Procedure &callee);
  // The call of process.send/4, just generated, as a merk.send.
  void FormSend();
  // A call of a mailbox's or a monitor's predicate, just generated, as its
  // merk operation.
  void FormMailboxOperation(llvm::StringRef name);
  // The call of process.receive/5, just generated, as a plain merk.receive.
  void FormPlainReceive(
      llvm::ArrayRef<BodyVar> arguments, const ProcedureBody &);
  void ReplaceReceiveCall(
      merk::CallOp call, mlir::Value result, mlir::Location loc);
  // process.team_mailbox(T, Box, !IO) in the device's compile: a call of the
  // device's runtime, for the message type's key (docs/INPROGRESS.md,
  // Processes as teams, step 2).
  bool TeamMailboxOnDevice(const Body &, llvm::ArrayRef<BodyVar> arguments,
      const ProcedureBody &, bool inRegion);
  // In the device's compile of a module with team mailboxes or
  // process.team_barrier: every target region that is not a teams region's
  // says so at its start, since the device keeps the current region's teams
  // in memory that starts undefined; and the teams of each teams region
  // whose code uses either wait until all have started. Marking only such modules relies on a region
  // reaching no code of another module on the device but the copies that
  // CopyDeviceLibrary makes, which this follows as the module's own.
  void MarkRegionsForTeamMailboxes();
  void Initialiser(const parser::InitialiseDecl &);
  // The map entry of a term's cell of `words` words, by its pointer.
  mlir::Value MapCell(mlir::Value term, unsigned words, llvm::StringRef name,
      mlir::Location);
  void TargetData(const Body &, const ProcedureBody &, const omp::Leaf &);
  std::optional<omp::ConstructQueue> Decompose(const parser::OmpDirective &,
      parser::CharBlock at, std::optional<llvm::StringRef> counter = {});
  // Reports the first of the leaf's clauses, written or added by the
  // decomposition, that the table does not list as handled for the kind of
  // construct. Whether there were none.
  bool LeafClauses(
      const omp::Leaf &, parser::CharBlock at, const omp::ClauseTable &);
  // A warning, which leaves the procedure in.
  void Warning(parser::CharBlock at, parser::MessageFixedText text,
      llvm::StringRef argument = {}) {
    messages_.Say(at, text, argument.str());
  }
  // An error that leaves the procedure out.
  void Error(parser::CharBlock at, parser::MessageFixedText text,
      llvm::StringRef argument = {}) {
    if (!failed_) {
      messages_.Say(at, text, argument.str());
    }
    failed_ = true;
  }
  // A stack slot of the procedure for a value of `type`, as a generic
  // pointer, which omp.map.info maps.
  mlir::Value Slot(mlir::Type type, mlir::Location);
  mlir::Value DataRegionRecord(
      std::size_t arrays, mlir::Value device, mlir::Location loc);
  void StoreRecordWord(mlir::Value record, std::size_t index, mlir::Value word,
      mlir::Location loc);
  void CallRuntime(llvm::StringRef name, mlir::Value pointer, mlir::Location loc);
  // The variables bound in a branch, after `before`, in order.
  using Values = llvm::DenseMap<BodyVar, mlir::Value>;
  static std::optional<BodyVar> VarWithValue(const Values &,
      llvm::ArrayRef<BodyVar> preferred, mlir::Value input);
  static std::vector<BodyVar> BoundSince(const Values &now, const Values &before);
  // A branch of an if-then-else or a switch, as generated: its block, the
  // values of the variables after it, and whether it fails.
  struct Branch {
    mlir::Block *block;
    Values values;
    bool fails;
  };
  // Ends the branches that succeed with the values of the variables they
  // all bind, and remakes `op` with those as its results, which are then
  // the variables' values. In `each`'s generator, they are the solutions of
  // the generator instead, and the continuation's arguments the values.
  void Join(mlir::Operation *op, llvm::ArrayRef<Branch>, const Values &before,
      mlir::Location, merk::EachOp each = nullptr);
  // Whether the block being generated ends, after a goal that cannot
  // succeed.
  bool Terminated() {
    mlir::Block *block{builder_.getInsertionBlock()};
    return !block->empty() &&
        block->back().hasTrait<mlir::OpTrait::IsTerminator>();
  }
  mlir::Value IntegerConstant(mlir::Type type, std::int64_t value, mlir::Location loc) {
    return mlir::arith::ConstantOp::create(
        builder_, loc, builder_.getIntegerAttr(type, value));
  }
  // A variable's value; null for one of a type with no values.
  mlir::Value ValueOf(BodyVar var) { return values_.lookup(var); }

  mlir::MLIRContext &context_;
  mlir::OpBuilder builder_;
  llvm::StringRef moduleName_;
  const parser::ParseTree &tree_;
  const parser::TokenSequence &tokens_;
  const parser::AllSources &sources_;
  const semantics::NameResolution &resolution_;
  semantics::TypeChecking &types_;
  semantics::ModeChecking &modes_;
  const semantics::DeterminismChecking &determinism_;
  const semantics::LoopTranslation &loops_;
  const TargetInfo &target_;
  parser::Messages &messages_;
  llvm::DenseMap<const ProcedureBody *, const semantics::ProcedurePolymorphism *>
      polymorphism_;
  mlir::ModuleOp module_;
  llvm::DenseMap<const Procedure *, merk::ProcOp> procs_;
  llvm::DenseMap<const semantics::Symbol *, parser::PredPragmaKind> inlining_;
  // The types of the module's merk.type_defs, by name, null for one that
  // cannot be represented; and their unify procedures.
  llvm::StringMap<const semantics::Type *> terms_;
  // The module's types that its interface declares abstractly, whose
  // merk.type_defs say so.
  llvm::DenseSet<const semantics::Symbol *> abstractTypes_;
  llvm::StringMap<merk::ProcOp> unifyProcs_;
  llvm::StringMap<merk::ProcOp> compareProcs_;
  merk::ProcOp compareArray_;
  // The C functions of the module's foreign_procs.
  std::string foreignCode_;
  // For the body being generated: each variable's value, and whether a
  // construct was not handled.
  llvm::DenseMap<BodyVar, mlir::Value> values_;
  // The terms with free arguments, which have no value: the call of an
  // implied mode tests their bound parts.
  llvm::DenseMap<std::pair<const ProcedureBody *, BodyVar>, const Body *>
      partialTerms_;
  // The types whose values need no note (NoteRoot), as they have no type
  // variables and are not closed(T). Whether a value has its note is asked of the IR (Noted), not
  // kept in a set of values: generation erases values, and a new one can be
  // made at an erased one's address.
  llvm::DenseSet<const semantics::Type *> unnotedTypes_;
  // The type_infos of types goals gave, by type variable or kGivenTypeKey on.
  // The latest of each; another branch's fails NoteRoot's region check.
  llvm::DenseMap<unsigned, mlir::Value> givenInfos_;
  // The types of the roots seen so far, for their descriptors.
  llvm::SetVector<const semantics::Type *> rootTypes_;
  merk::ProcOp unifyArray_;
  llvm::StringSet<> descriptors_;
  // Where the unification being generated is, for its errors.
  parser::CharBlock equalAt_;
  // The procedure's hidden type_infos, by type variable.
  llvm::DenseMap<unsigned, mlir::Value> typeInfos_;
  // Its hidden typeclass_infos, by constraint.
  llvm::DenseMap<unsigned, mlir::Value> dictionaries_;
  llvm::DenseMap<const semantics::MethodModes *, merk::ProcOp> methodProcs_;
  // The variables of what goals give, in the procedure being generated.
  llvm::DenseMap<const void *, BodyVar> givenVars_;
  // For each type variable a goal gave, the type_info or typeclass_info
  // that has its type_info, and the word of that, or 0.
  llvm::DenseMap<unsigned, std::pair<const void *, unsigned>> givenTypes_;
  void NoteGivenType(const semantics::TypeInfo &);
  void NoteGivenTypes(const semantics::Dictionary &);
  const semantics::ProcedurePolymorphism *current_{nullptr};
  bool failed_{false};
  // While a unification that must match is generated (MustMatch).
  bool mustMatching_{false};
  // Temporary (chunk 1 step 6, docs/INPROGRESS.md): -fstub-unimplemented,
  // for the library's procedures in modes code generation cannot make yet,
  // such as nondet ones; it goes when code generation makes them all.
  bool stubUnimplemented_{false};
  bool mmcUniqueness_{false};
  bool mercuryMessages_{false};
  // --trace-flag=.
  std::vector<std::string> traceFlags_;
  bool openTypes_{false};
  std::string deviceLibraryDirectory_;
  // -device-module-dir and -fno-copy-device-procedures.
  std::vector<std::string> deviceModuleDirectories_;
  bool copyDeviceProcedures_{true};
  // Whether a procedure's body is being generated, and the first construct
  // of it not handled yet, with -fstub-unimplemented.
  bool inBody_{false};
  // The goal whose first solution merk.commit is being generated for.
  const Body *committing_{nullptr};
  // The body of the committed choice lambda expression being generated,
  // whose first solution is the lambda expression's.
  const Body *committedLambda_{nullptr};
  std::string notYet_;
  // The procedure being generated, whose lambda expressions' procedures are
  // named after it, and their number in the module.
  std::string procName_;
  unsigned lambdas_{0};
  // The procedure made for each lambda expression.
  llvm::DenseMap<const Body *, merk::ProcOp> lambdaProcs_;
  // In a body that gives words, its outputs, in order, those of a type with
  // no values among them; their words are values_ of the variables from
  // kDummyWordVar on.
  std::optional<llvm::SmallVector<BodyVar>> wordOutputs_;
  static constexpr BodyVar kDummyWordVar{1u << 29};
  static bool IsDummyWord(BodyVar var) {
    return var >= kDummyWordVar && var < kFirstGivenVar;
  }
  // The bodies of the module's procedures, the word copies made of them, and
  // those whose bodies are still to be made.
  llvm::DenseMap<const Procedure *, const ProcedureBody *> bodies_;
  llvm::DenseMap<const Procedure *, merk::ProcOp> wordProcs_;
  std::vector<const ProcedureBody *> pendingCopies_;
  llvm::StringMap<merk::ProcOp> entries_;
  // Each closure entry's lambda procedure, which takes the captured values
  // and the closure's inputs: for merk.receive's matchers (FormReceive).
  llvm::StringMap<std::string> entryLambdas_;
};

} // namespace mlirgen
} // namespace merkurius::codegen

#endif // MERKURIUS_LIB_CODEGEN_MLIRGENIMPL_H_
