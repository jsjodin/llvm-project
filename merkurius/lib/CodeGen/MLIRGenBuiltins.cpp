//===-- lib/CodeGen/MLIRGenBuiltins.cpp - Built-in calls ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The library procedures that code generation builds in: arrays'
// operations, and the arithmetic and comparisons of the primitive types.
//
//===----------------------------------------------------------------------===//

#include "MLIRGenImpl.h"
#include "Records.h"

namespace merkurius::codegen::mlirgen {

// The library's message for an exception, as mmc writes the exception: a
// domain_error of a name of the operation, as int.'//' or int.(<<).
// The library's software_error exception for a predicate, as mmc writes it.
static std::string SoftwareError(llvm::StringRef pred, unsigned arity,
    llvm::StringRef problem) {
  return ("Software Error: predicate `array." + pred + "'/" +
      llvm::Twine(arity) + ": Unexpected: " + problem)
      .str();
}

// For an array made of elements of a type variable, the type_info of what
// it stands for, from which the runtime finds the elements' width
// (runtime/array.h), and likewise for one of another module's abstract type,
// whose layout lowering does not see; none for elements of a type whose
// width lowering knows.
mlir::Value MerkGenerator::ElementTypeInfo(const semantics::Type *array,
    mlir::Type represented, mlir::Location loc, semantics::TokenRange at,
    bool forTerms) {
  mlir::Type element{mlir::cast<merk::ArrayType>(represented).getElement()};
  if (!array || array->arguments.size() != 1) {
    return {};
  }
  if (auto term{mlir::dyn_cast<merk::TermType>(element)}) {
    for (auto def : module_.getOps<merk::TypeDefOp>()) {
      if (def.getName() == term.getName() && !forTerms) {
        return {};
      }
    }
  } else if (!mlir::isa<merk::WordType>(element)) {
    return {};
  }
  return TypeInfoOfType(array->arguments.front(), loc, Where(at));
}

mlir::Value MerkGenerator::ArgumentElementTypeInfo(
    llvm::ArrayRef<BodyVar> arguments, const ProcedureBody &body,
    mlir::Location loc, semantics::TokenRange at) {
  for (BodyVar argument : arguments) {
    mlir::Value value{ValueOf(argument)};
    if (value && mlir::isa<merk::ArrayType>(value.getType())) {
      return ElementTypeInfo(
          body.vars[argument].type, value.getType(), loc, at);
    }
  }
  return {};
}

bool MerkGenerator::ArrayBuiltin(const Body &goal, const Procedure &callee,
    llvm::ArrayRef<BodyVar> arguments, const ProcedureBody &body) {
  const semantics::Symbol &symbol{*callee.symbol};
  llvm::StringRef name{symbol.name};
  bool function{symbol.kind == semantics::SymbolKind::Function};
  // The inputs and the outputs, each in order.
  llvm::SmallVector<mlir::Value> in;
  llvm::SmallVector<BodyVar> out;
  for (auto [argument, mode] : llvm::zip(arguments, callee.modes)) {
    if (IsOutput(mode)) {
      out.push_back(argument);
    } else if (mlir::Value value{ValueOf(argument)}) {
      in.push_back(value);
    } else {
      return false;
    }
  }
  mlir::Location loc{Location(goal.tokens)};
  namespace arith = mlir::arith;
  auto i64{builder_.getI64Type()};

  if (name == "make_empty_array" && HasShape(in, out, 0, 1)) {
    // Its element type is its output's.
    std::optional<Represented> array{Represent(body.vars[out[0]].type)};
    if (!array) {
      return LibraryCallNotYet(goal, symbol);
    }
    return GiveOutputs(out,
        {merk::ArrayNewOp::create(builder_, loc, array->type,
            IntegerConstant(i64, 0, loc), mlir::Value{},
            ElementTypeInfo(
                body.vars[out[0]].type, array->type, loc, goal.tokens))});
  }
  if (name == "init" && HasShape(in, out, 2, 1)) {
    merk::ThrowIfOp::create(builder_, loc,
        CompareInts(arith::CmpIPredicate::slt, in[0],
            IntegerConstant(i64, 0, loc), loc),
        SoftwareError("init", 3, "negative size"));
    auto type{merk::ArrayType::get(&context_, in[1].getType())};
    auto made{merk::ArrayNewOp::create(builder_, loc, type, in[0], in[1],
        ElementTypeInfo(body.vars[out[0]].type, type, loc, goal.tokens))};
    // By its variable, for a dyn_groupprivate clause that names it.
    if (target_.options().processKernels) {
      arrayInits_[made] = body.vars[out[0]].name;
    }
    return GiveOutputs(out, {made});
  }
  // A Merkurius extension: an array whose elements are not set, of a type
  // without pointers, so that neither the collector nor a copy of a message
  // ever reads garbage as one (library/array.m).
  if (name == "unsafe_noinit" && HasShape(in, out, 1, 1)) {
    std::optional<Represented> array{Represent(body.vars[out[0]].type)};
    if (!array) {
      return LibraryCallNotYet(goal, symbol);
    }
    auto type{mlir::cast<merk::ArrayType>(array->type)};
    // A type variable's, which may stand for any type.
    if (mlir::isa<merk::WordType>(type.getElement())) {
      Error(Where(goal.tokens),
          "array.unsafe_noinit makes arrays whose elements hold no pointers, "
          "so their type must be known, not a type variable"_err_en_US);
      return true;
    }
    if (!RecordRule{module_}.IsFlatField(type.getElement())) {
      Error(Where(goal.tokens),
          "array.unsafe_noinit makes arrays whose elements hold no pointers: "
          "ints, uints, floats, chars, enumerations and records of them, "
          "not the elements of %s"_err_en_US,
          semantics::TypeToString(*body.vars[out[0]].type));
      return true;
    }
    merk::ThrowIfOp::create(builder_, loc,
        CompareInts(arith::CmpIPredicate::slt, in[0],
            IntegerConstant(i64, 0, loc), loc),
        SoftwareError("unsafe_noinit", 2, "negative size"));
    auto made{
        merk::ArrayNewOp::create(builder_, loc, type, in[0], mlir::Value{},
            ElementTypeInfo(body.vars[out[0]].type, type, loc, goal.tokens))};
    if (target_.options().processKernels) {
      arrayInits_[made] = body.vars[out[0]].name;
    }
    return GiveOutputs(out, {made});
  }
  // array(L), from_list(L, A) and from_reverse_list(L).
  bool reversed{name == "from_reverse_list"};
  if ((name == "array" || name == "from_list" || reversed) &&
      HasShape(in, out, 1, 1)) {
    std::optional<Represented> array{Represent(body.vars[out[0]].type)};
    if (!array || !mlir::isa<merk::TermType>(in[0].getType())) {
      return LibraryCallNotYet(goal, symbol);
    }
    return GiveOutputs(out,
        {merk::ArrayFromListOp::create(builder_, loc, array->type, in[0],
            reversed,
            ElementTypeInfo(body.vars[out[0]].type, array->type, loc,
                goal.tokens, /*forTerms=*/true))});
  }
  if (name == "size" && HasShape(in, out, 1, 1)) {
    return GiveOutputs(out, {ArraySize(in[0], loc)});
  }
  if (name == "max" && HasShape(in, out, 1, 1)) {
    return GiveOutputs(out,
        {arith::SubIOp::create(
            builder_, loc, ArraySize(in[0], loc), IntegerConstant(i64, 1, loc))
                .getResult()});
  }
  if (name == "min" && HasShape(in, out, 1, 1)) {
    return GiveOutputs(out, {IntegerConstant(i64, 0, loc)});
  }
  if (name == "bounds" && HasShape(in, out, 1, 2)) {
    return GiveOutputs(out,
        {IntegerConstant(i64, 0, loc),
            arith::SubIOp::create(builder_, loc, ArraySize(in[0], loc),
                IntegerConstant(i64, 1, loc))});
  }
  if (name == "in_bounds" && HasShape(in, out, 2, 0)) {
    merk::GuardOp::create(builder_, loc, InArrayBounds(in[0], in[1], loc));
    return true;
  }
  if (name == "is_empty" && HasShape(in, out, 1, 0)) {
    merk::GuardOp::create(builder_, loc,
        CompareInts(arith::CmpIPredicate::eq, ArraySize(in[0], loc),
            IntegerConstant(i64, 0, loc), loc));
    return true;
  }
  // lookup(A, I) and elem(I, A).
  bool elem{name == "elem" || name == "unsafe_elem"};
  if ((name == "lookup" || name == "unsafe_lookup" || elem) &&
      HasShape(in, out, 2, 1)) {
    mlir::Value array{in[elem ? 1 : 0]}, index{in[elem ? 0 : 1]};
    if (!name.starts_with("unsafe")) {
      merk::CheckIndexOp::create(builder_, loc, array, index, "array.lookup");
    }
    return GiveOutputs(out,
        {ArrayElement(array, index,
            ArgumentElementTypeInfo(arguments, body, loc, goal.tokens), loc)});
  }
  if (name == "semidet_lookup" && HasShape(in, out, 2, 1)) {
    merk::GuardOp::create(builder_, loc, InArrayBounds(in[0], in[1], loc));
    return GiveOutputs(out,
        {ArrayElement(in[0], in[1],
            ArgumentElementTypeInfo(arguments, body, loc, goal.tokens), loc)});
  }
  // set(I, X, !A), set(A, I, X) and 'elem :='(I, A, X); slow_set's copy.
  bool slow{name == "slow_set" || name == "semidet_slow_set"};
  bool setElem{name == "elem :=" || name == "unsafe_elem :="};
  if ((name == "set" || name == "unsafe_set" || name == "semidet_set" || slow ||
          setElem) &&
      HasShape(in, out, 3, 1)) {
    mlir::Value array, index, element;
    if (setElem) {
      std::tie(index, array, element) = std::tuple{in[0], in[1], in[2]};
    } else if (function) {
      std::tie(array, index, element) = std::tuple{in[0], in[1], in[2]};
    } else {
      std::tie(index, element, array) = std::tuple{in[0], in[1], in[2]};
    }
    if (name.starts_with("semidet")) {
      merk::GuardOp::create(builder_, loc, InArrayBounds(array, index, loc));
    } else if (!name.starts_with("unsafe")) {
      merk::CheckIndexOp::create(builder_, loc, array, index, "array.set");
    }
    if (slow) {
      array = merk::ArrayCopyOp::create(builder_, loc, array.getType(), array);
    }
    return GiveOutputs(out,
        {ArrayWithElement(array, index, element,
            ArgumentElementTypeInfo(arguments, body, loc, goal.tokens), loc)});
  }
  if ((name == "swap" || name == "unsafe_swap") && HasShape(in, out, 3, 1)) {
    mlir::Value i{in[0]}, j{in[1]}, array{in[2]};
    if (name == "swap") {
      merk::CheckIndexOp::create(
          builder_, loc, array, i, "first argument of array.swap");
      merk::CheckIndexOp::create(
          builder_, loc, array, j, "second argument of array.swap");
    }
    mlir::Value info{
        ArgumentElementTypeInfo(arguments, body, loc, goal.tokens)};
    mlir::Value x{ArrayElement(array, i, info, loc)},
        y{ArrayElement(array, j, info, loc)};
    return GiveOutputs(out,
        {ArrayWithElement(
            ArrayWithElement(array, i, y, info, loc), j, x, info, loc)});
  }
  if (name == "fill" && HasShape(in, out, 2, 1)) {
    mlir::Value hi{arith::SubIOp::create(
        builder_, loc, ArraySize(in[1], loc), IntegerConstant(i64, 1, loc))};
    return GiveOutputs(out,
        {merk::ArrayFillOp::create(builder_, loc, in[1].getType(), in[1],
            IntegerConstant(i64, 0, loc), hi, in[0],
            ArgumentElementTypeInfo(arguments, body, loc, goal.tokens))});
  }
  if (name == "fill_range" && HasShape(in, out, 4, 1)) {
    mlir::Value element{in[0]}, lo{in[1]}, hi{in[2]}, array{in[3]};
    merk::ThrowIfOp::create(builder_, loc,
        CompareInts(arith::CmpIPredicate::sgt, lo, hi, loc),
        SoftwareError("fill_range", 5, "empty range"));
    merk::CheckIndexOp::create(
        builder_, loc, array, lo, "second argument of fill_range");
    merk::CheckIndexOp::create(
        builder_, loc, array, hi, "third argument of fill_range");
    return GiveOutputs(out,
        {merk::ArrayFillOp::create(builder_, loc, array.getType(), array, lo,
            hi, element,
            ArgumentElementTypeInfo(arguments, body, loc, goal.tokens))});
  }
  if (name == "copy" && HasShape(in, out, 1, 1)) {
    return GiveOutputs(out,
        {merk::ArrayCopyOp::create(builder_, loc, in[0].getType(), in[0])});
  }
  // resize(N, X, !A) and resize(A, N, X).
  if (name == "resize" && HasShape(in, out, 3, 1)) {
    mlir::Value array{in[function ? 0 : 2]}, n{in[function ? 1 : 0]},
        element{in[function ? 2 : 1]};
    merk::ThrowIfOp::create(builder_, loc,
        CompareInts(
            arith::CmpIPredicate::slt, n, IntegerConstant(i64, 0, loc), loc),
        SoftwareError("resize", 4, "cannot resize to a negative size"));
    auto resize{merk::ArrayResizeOp::create(builder_, loc, array.getType(),
        array, n, element,
        ArgumentElementTypeInfo(arguments, body, loc, goal.tokens))};
    MarkClobbers(resize, callee.modes[function ? 0 : 2]);
    return GiveOutputs(out, {resize});
  }
  // shrink(N, !A) and shrink(A, N).
  if (name == "shrink" && HasShape(in, out, 2, 1)) {
    mlir::Value array{in[function ? 0 : 1]}, n{in[function ? 1 : 0]};
    merk::ThrowIfOp::create(builder_, loc,
        CompareInts(arith::CmpIPredicate::sgt, n, ArraySize(array, loc), loc),
        SoftwareError("shrink", 3, "cannot shrink to a larger size"));
    merk::ThrowIfOp::create(builder_, loc,
        CompareInts(
            arith::CmpIPredicate::slt, n, IntegerConstant(i64, 0, loc), loc),
        SoftwareError("shrink", 3, "cannot shrink to a negative size"));
    auto resize{merk::ArrayResizeOp::create(builder_, loc, array.getType(),
        array, n, mlir::Value{}, mlir::Value{})};
    MarkClobbers(resize, callee.modes[function ? 0 : 1]);
    return GiveOutputs(out, {resize});
  }
  return CompiledArrayCall(goal, symbol);
}

// Temporary (chunk 1 step 6, docs/INPROGRESS.md): array.m's procedures
// that the library compiles, and array.m's own calls when it is the module,
// are called; the others are not yet implemented. The library has the
// sound stub's procedures, which a module checked with -fmmc-uniqueness
// numbers differently, so it cannot call them.
bool MerkGenerator::CompiledArrayCall(
    const Body &goal, const semantics::Symbol &symbol) {
  if (moduleName_ == "array") {
    return false;
  }
  llvm::StringRef name{symbol.name};
  bool compiled{llvm::is_contained(
      {"generate", "generate_foldl", "generate_foldl2", "foldl", "foldl2",
          "foldl3", "foldl4", "foldl5", "foldr", "foldr2", "foldr3", "foldr4",
          "foldr5", "map", "to_list", "sort", "sort_fix_2014", "append",
          "binary_search", "approx_binary_search"},
      name)};
  if (compiled && !mmcUniqueness_) {
    return false;
  }
  return LibraryCallNotYet(goal, symbol);
}

static std::string DomainError(llvm::StringRef module, llvm::StringRef what,
    llvm::StringRef problem) {
  return ("domain_error(\"" + module + "." + what + ": " + problem + "\")").str();
}

// What is not built in is called: the float modules' functions are the
// compiled library's; the integer modules have no implementation yet.
bool MerkGenerator::NotBuiltIn(
    const Body &goal, const semantics::Symbol &symbol) {
  return !mlirgen::IsFloatModule(symbol.module) &&
      LibraryCallNotYet(goal, symbol);
}

// A float rounded to float32 to odd: toward zero, with the lowest bit set
// if that lost anything. Rounding that to a type of at most 22 bits of
// significand, to nearest even, rounds the float to it correctly, where
// rounding to float32 to nearest even first could round twice the wrong
// way. A NaN and an infinity stay as they are; a float beyond float32 is
// its greatest value, which rounds on to an infinity.
static mlir::Value RoundToOddFloat32(
    mlir::OpBuilder &builder, mlir::Location loc, mlir::Value x) {
  namespace arith = mlir::arith;
  mlir::Type i32{builder.getI32Type()};
  mlir::Value nearest{
      arith::TruncFOp::create(builder, loc, builder.getF32Type(), x)};
  mlir::Value back{
      arith::ExtFOp::create(builder, loc, x.getType(), nearest,
          arith::FastMathFlagsAttr{})};
  // Ordered, so a NaN is exact.
  mlir::Value inexact{arith::CmpFOp::create(
      builder, loc, arith::CmpFPredicate::ONE, back, x)};
  mlir::Value zero{arith::ConstantOp::create(
      builder, loc, builder.getFloatAttr(x.getType(), 0.0))};
  mlir::Value positive{arith::CmpFOp::create(
      builder, loc, arith::CmpFPredicate::OGT, x, zero)};
  mlir::Value above{arith::CmpFOp::create(
      builder, loc, arith::CmpFPredicate::OGT, back, x)};
  // Rounded away from zero: above a positive float or below a negative.
  mlir::Value away{arith::CmpIOp::create(
      builder, loc, arith::CmpIPredicate::eq, above, positive)};
  mlir::Value bits{arith::BitcastOp::create(builder, loc, i32, nearest)};
  mlir::Value one{arith::ConstantOp::create(
      builder, loc, builder.getIntegerAttr(i32, 1))};
  mlir::Value lower{arith::SubIOp::create(builder, loc, bits, one)};
  mlir::Value towardZero{arith::SelectOp::create(builder, loc, away, lower, bits)};
  mlir::Value odd{arith::OrIOp::create(builder, loc, towardZero, one)};
  mlir::Value result{arith::SelectOp::create(builder, loc, inexact, odd, bits)};
  return arith::BitcastOp::create(builder, loc, builder.getF32Type(), result);
}

static mlir::Value Int64Constant(
    mlir::OpBuilder &builder, mlir::Location loc, std::int64_t value) {
  return mlir::arith::ConstantOp::create(
      builder, loc, builder.getIntegerAttr(builder.getI64Type(), value));
}

// An int rounded to float32 to odd, as RoundToOddFloat32 rounds a float:
// its magnitude shifted right to 24 bits or fewer, with the bits shifted out
// kept as the lowest bit, which converts to float32 exactly, then scaled
// back by a power of two, which is exact too.
static mlir::Value IntToOddFloat32(
    mlir::OpBuilder &builder, mlir::Location loc, mlir::Value n) {
  namespace arith = mlir::arith;
  mlir::Type i64{builder.getI64Type()};
  mlir::Type i32{builder.getI32Type()};
  mlir::Type f32{builder.getF32Type()};
  mlir::Value zero{Int64Constant(builder, loc, 0)};
  mlir::Value negative{arith::CmpIOp::create(
      builder, loc, arith::CmpIPredicate::slt, n, zero)};
  // The magnitude, unsigned: min_int's is 2 to the 63.
  mlir::Value magnitude{arith::SelectOp::create(builder, loc, negative,
      arith::SubIOp::create(builder, loc, zero, n), n)};
  // Its exponent, from a float, which rounding may make one too large,
  // which leaves 23 bits, still enough.
  mlir::Value wide{arith::UIToFPOp::create(
      builder, loc, builder.getF64Type(), magnitude)};
  mlir::Value exponent{arith::SubIOp::create(builder, loc,
      arith::ShRUIOp::create(builder, loc,
          arith::BitcastOp::create(builder, loc, i64, wide), Int64Constant(builder, loc, 52)),
      Int64Constant(builder, loc, 1023))};
  mlir::Value shift{arith::MaxSIOp::create(builder, loc,
      arith::SubIOp::create(builder, loc, exponent, Int64Constant(builder, loc, 23)), zero)};
  mlir::Value lost{arith::AndIOp::create(builder, loc, magnitude,
      arith::SubIOp::create(builder, loc,
          arith::ShLIOp::create(builder, loc, Int64Constant(builder, loc, 1), shift),
          Int64Constant(builder, loc, 1)))};
  mlir::Value sticky{arith::ExtUIOp::create(builder, loc, i64,
      arith::CmpIOp::create(
          builder, loc, arith::CmpIPredicate::ne, lost, zero))};
  mlir::Value kept{arith::OrIOp::create(builder, loc,
      arith::ShRUIOp::create(builder, loc, magnitude, shift), sticky)};
  mlir::Value exact{arith::UIToFPOp::create(builder, loc, f32, kept)};
  // 2 to the shift, at most 2 to the 41, as a float32's bits.
  mlir::Value scale{arith::BitcastOp::create(builder, loc, f32,
      arith::TruncIOp::create(builder, loc, i32,
          arith::ShLIOp::create(builder, loc,
              arith::AddIOp::create(builder, loc, shift, Int64Constant(builder, loc, 127)),
              Int64Constant(builder, loc, 23))))};
  mlir::Value scaled{arith::MulFOp::create(builder, loc, exact, scale)};
  return arith::SelectOp::create(builder, loc, negative,
      arith::NegFOp::create(builder, loc, scaled), scaled);
}

// The conversions between float and the sized floats (docs/INPROGRESS.md,
// Sized floating point types), as a module's from_float, to_float and
// cast_from_int, and a 16-bit one's from_float32 and to_float32: rounding
// to nearest even to a narrower type, exact to a wider one, and an int
// rounded to the type. float16 and bfloat16 are the same width, and
// convert through float32, which holds each exactly. A float or an int goes
// to bfloat16 through float32 rounded to odd, as the backends would round
// twice (int to float32 to bfloat16) or call __truncdfbf2, which libgcc
// before GCC 13 lacks.
std::optional<mlir::Value> MerkGenerator::FloatConversion(llvm::StringRef name,
    llvm::ArrayRef<mlir::Value> in, BodyVar output, const ProcedureBody &body,
    mlir::Location loc) {
  namespace arith = mlir::arith;
  if (in.size() != 1) {
    return std::nullopt;
  }
  std::optional<Represented> represented{Represent(body.vars[output].type)};
  auto to{represented ? mlir::dyn_cast<mlir::FloatType>(represented->type)
                      : mlir::FloatType{}};
  if (!to) {
    return std::nullopt;
  }
  mlir::Value x{in[0]};
  if (name == "cast_from_int" && mlir::isa<mlir::IntegerType>(x.getType())) {
    if (to.isBF16()) {
      return arith::TruncFOp::create(
          builder_, loc, to, IntToOddFloat32(builder_, loc, x))
          .getResult();
    }
    return arith::SIToFPOp::create(builder_, loc, to, x).getResult();
  }
  auto from{mlir::dyn_cast<mlir::FloatType>(x.getType())};
  if (!from ||
      !llvm::is_contained(
          {"from_float", "to_float", "from_float32", "to_float32"}, name)) {
    return std::nullopt;
  }
  if (from == to) {
    return x;
  }
  if (from.getWidth() == to.getWidth()) {
    mlir::Value wide{arith::ExtFOp::create(
        builder_, loc, builder_.getF32Type(), x, arith::FastMathFlagsAttr{})};
    return arith::TruncFOp::create(builder_, loc, to, wide).getResult();
  }
  if (from.isF64() && to.isBF16()) {
    return arith::TruncFOp::create(
        builder_, loc, to, RoundToOddFloat32(builder_, loc, x))
        .getResult();
  }
  if (from.getWidth() > to.getWidth()) {
    return arith::TruncFOp::create(builder_, loc, to, x).getResult();
  }
  return arith::ExtFOp::create(builder_, loc, to, x, arith::FastMathFlagsAttr{})
      .getResult();
}

// bits and from_bits of each float module, a Merkurius extension: a float's
// IEEE bits as the unsigned integer of its width, and back, unchanged, so
// -0.0 is not 0.0 and each NaN keeps its payload.
std::optional<mlir::Value> MerkGenerator::FloatBits(llvm::StringRef name,
    llvm::ArrayRef<mlir::Value> in, BodyVar output, const ProcedureBody &body,
    mlir::Location loc) {
  if (in.size() != 1 || (name != "bits" && name != "from_bits")) {
    return std::nullopt;
  }
  std::optional<Represented> represented{Represent(body.vars[output].type)};
  if (!represented) {
    return std::nullopt;
  }
  mlir::Type from{in[0].getType()}, to{represented->type};
  bool forward{name == "bits" && mlir::isa<mlir::FloatType>(from) &&
      mlir::isa<mlir::IntegerType>(to)};
  bool backward{name == "from_bits" && mlir::isa<mlir::IntegerType>(from) &&
      mlir::isa<mlir::FloatType>(to)};
  if ((!forward && !backward) ||
      from.getIntOrFloatBitWidth() != to.getIntOrFloatBitWidth()) {
    return std::nullopt;
  }
  return mlir::arith::BitcastOp::create(builder_, loc, to, in[0]).getResult();
}

bool MerkGenerator::LibraryCallNotYet(
    const Body &goal, const semantics::Symbol &symbol) {
  NotYet(Where(goal.tokens),
      ("calls of " + symbol.module + "." + symbol.name + "/" +
          std::to_string(symbol.arity))
          .str());
  return true;
}

// A division checks for a zero divisor; one of the least value by -1, whose
// quotient overflows, wraps, as mmc's constant folding does.
// The int fits the type if converting it back gives the same int: extended
// by its sign for a signed type, by zeros for an unsigned one, which so
// also rejects a negative int; an unsigned type of the int's width takes
// the ints that are not negative, and int64 takes them all.
bool MerkGenerator::FromInt(const Body &goal, const semantics::Symbol &symbol,
    llvm::ArrayRef<BodyVar> arguments, const ProcedureBody &body,
    llvm::StringRef module, bool function) {
  namespace arith = mlir::arith;
  mlir::Value value{ValueOf(arguments[0])};
  std::optional<Represented> represented{
      Represent(body.vars[arguments[1]].type)};
  auto type{represented
          ? mlir::dyn_cast_or_null<mlir::IntegerType>(represented->type)
          : mlir::IntegerType{}};
  if (!value || !type) {
    return NotBuiltIn(goal, symbol);
  }
  mlir::Location loc{Location(goal.tokens)};
  bool isUnsigned{module.starts_with("uint")};
  auto from{mlir::cast<mlir::IntegerType>(value.getType())};
  mlir::Value result{value};
  // Whether the int is outside the type's range, or, for from_int, inside.
  mlir::Value test;
  if (type.getWidth() < from.getWidth()) {
    result = arith::TruncIOp::create(builder_, loc, type, value);
    mlir::Value back{isUnsigned
            ? mlir::Value{arith::ExtUIOp::create(builder_, loc, from, result)}
            : mlir::Value{arith::ExtSIOp::create(builder_, loc, from, result)}};
    test = arith::CmpIOp::create(builder_, loc,
        function ? arith::CmpIPredicate::ne : arith::CmpIPredicate::eq, back,
        value);
  } else if (isUnsigned) {
    test = arith::CmpIOp::create(builder_, loc,
        function ? arith::CmpIPredicate::slt : arith::CmpIPredicate::sge, value,
        IntegerConstant(from, 0, loc));
  }
  if (test && function) {
    // mmc: "function `int8.det_from_int'/1: cannot convert int to int8".
    merk::ThrowIfOp::create(builder_, loc, test,
        ("Software Error: function `" + module +
            ".det_from_int'/1: cannot convert int to " + module)
            .str());
  } else if (test) {
    merk::GuardOp::create(builder_, loc, test);
  }
  values_[arguments[1]] = result;
  return true;
}

mlir::Value MerkGenerator::IntegerDivide(mlir::Value a, mlir::Value b,
    llvm::StringRef module, llvm::StringRef what, bool floor, bool remainder,
    mlir::Location loc) {
  namespace arith = mlir::arith;
  mlir::Type type{a.getType()};
  merk::ThrowIfOp::create(builder_, loc,
      CompareInts(
          arith::CmpIPredicate::eq, b, IntegerConstant(type, 0, loc), loc),
      DomainError(module, what, "division by zero"));
  if (module.starts_with("uint")) {
    return remainder ? mlir::Value{arith::RemUIOp::create(builder_, loc, a, b)}
                     : mlir::Value{arith::DivUIOp::create(builder_, loc, a, b)};
  }
  mlir::Value minusOne{CompareInts(
      arith::CmpIPredicate::eq, b, IntegerConstant(type, -1, loc), loc)};
  mlir::Value divisor{arith::SelectOp::create(
      builder_, loc, minusOne, IntegerConstant(type, 1, loc), b)};
  mlir::Value q{arith::DivSIOp::create(builder_, loc, a, divisor)};
  mlir::Value r{arith::RemSIOp::create(builder_, loc, a, divisor)};
  q = arith::SelectOp::create(builder_, loc, minusOne,
      arith::SubIOp::create(builder_, loc, IntegerConstant(type, 0, loc), a), q);
  r = arith::SelectOp::create(
      builder_, loc, minusOne, IntegerConstant(type, 0, loc), r);
  if (floor) {
    // Toward minus infinity: one less where the remainder is not 0 and its
    // sign is not the divisor's.
    mlir::Value nonzero{arith::CmpIOp::create(builder_, loc,
        arith::CmpIPredicate::ne, r, IntegerConstant(type, 0, loc))};
    mlir::Value signs{arith::CmpIOp::create(builder_, loc,
        arith::CmpIPredicate::slt, arith::XOrIOp::create(builder_, loc, r, b),
        IntegerConstant(type, 0, loc))};
    mlir::Value adjust{arith::AndIOp::create(builder_, loc, nonzero, signs)};
    q = arith::SelectOp::create(builder_, loc, adjust,
        arith::SubIOp::create(builder_, loc, q, IntegerConstant(type, 1, loc)),
        q);
    r = arith::SelectOp::create(
        builder_, loc, adjust, arith::AddIOp::create(builder_, loc, r, b), r);
  }
  return remainder ? r : q;
}

// The shift amount is an int; outside 0 to the width it is an error, unless the
// shift is unchecked.
mlir::Value MerkGenerator::IntegerShift(mlir::Value value, mlir::Value amount,
    llvm::StringRef module, llvm::StringRef what, bool left, bool checked,
    mlir::Location loc) {
  namespace arith = mlir::arith;
  auto type{mlir::cast<mlir::IntegerType>(value.getType())};
  unsigned bits{type.getWidth()};
  auto amountType{mlir::cast<mlir::IntegerType>(amount.getType())};
  if (checked) {
    mlir::Value out{arith::CmpIOp::create(builder_, loc,
        arith::CmpIPredicate::uge, amount,
        IntegerConstant(amountType, bits, loc))};
    merk::ThrowIfOp::create(builder_, loc, out,
        DomainError(module, what, "second operand is out of range"));
  }
  if (amountType.getWidth() > bits) {
    amount = arith::TruncIOp::create(builder_, loc, type, amount);
  } else if (amountType.getWidth() < bits) {
    amount = arith::ExtUIOp::create(builder_, loc, type, amount);
  }
  if (left) {
    return arith::ShLIOp::create(builder_, loc, value, amount);
  }
  return module.starts_with("uint")
      ? mlir::Value{arith::ShRUIOp::create(builder_, loc, value, amount)}
      : mlir::Value{arith::ShRSIOp::create(builder_, loc, value, amount)};
}

// A rotation of an unsigned fixed-width integer by an amount of type uint
// (library reference, "uint8" and the others): the bits shifted out at one
// end come back at the other. An amount of the width or more is an error,
// unless the rotation is unchecked; then it is taken modulo the width.
// LLVM turns the two shifts and the or into a funnel shift, one rotate
// instruction where the target has one.
mlir::Value MerkGenerator::IntegerRotate(mlir::Value value, mlir::Value amount,
    llvm::StringRef module, llvm::StringRef name, bool left, bool checked,
    mlir::Location loc) {
  namespace arith = mlir::arith;
  auto type{mlir::cast<mlir::IntegerType>(value.getType())};
  unsigned bits{type.getWidth()};
  auto amountType{mlir::cast<mlir::IntegerType>(amount.getType())};
  if (checked) {
    mlir::Value out{arith::CmpIOp::create(builder_, loc,
        arith::CmpIPredicate::uge, amount,
        IntegerConstant(amountType, bits, loc))};
    // mmc: "function `uint32.rotate_left'/2: rotate amount exceeds 31 bits".
    merk::ThrowIfOp::create(builder_, loc, out,
        ("Software Error: function `" + module + "." + name +
            "'/2: rotate amount exceeds " + llvm::Twine(bits - 1) + " bits")
            .str());
  }
  if (amountType.getWidth() > bits) {
    amount = arith::TruncIOp::create(builder_, loc, type, amount);
  } else if (amountType.getWidth() < bits) {
    amount = arith::ExtUIOp::create(builder_, loc, type, amount);
  }
  mlir::Value mask{IntegerConstant(type, bits - 1, loc)};
  amount = arith::AndIOp::create(builder_, loc, amount, mask);
  mlir::Value back{arith::AndIOp::create(builder_, loc,
      arith::SubIOp::create(
          builder_, loc, IntegerConstant(type, 0, loc), amount),
      mask)};
  mlir::Value toward{left
          ? mlir::Value{arith::ShLIOp::create(builder_, loc, value, amount)}
          : mlir::Value{arith::ShRUIOp::create(builder_, loc, value, amount)}};
  mlir::Value around{left
          ? mlir::Value{arith::ShRUIOp::create(builder_, loc, value, back)}
          : mlir::Value{arith::ShLIOp::create(builder_, loc, value, back)}};
  return arith::OrIOp::create(builder_, loc, toward, around);
}

// "Field access functions are implemented directly as unifications"
// (reference manual, "Field selection"): the term is deconstructed by the
// field's constructor, which fails if it has another, and for an update
// constructed again, with the new value in the field's place and the term's
// other fields as they were. With the result bound too, as in
// `X ^ f = Y ^ f`, the access is a test: the field, or the updated term,
// must equal it.
void MerkGenerator::FieldAccess(const Body &goal, const Procedure &callee,
    llvm::ArrayRef<BodyVar> arguments, const ProcedureBody &body) {
  const semantics::Symbol &symbol{*callee.symbol};
  parser::CharBlock at{Where(goal.tokens)};
  mlir::Location loc{Location(goal.tokens)};
  bool update{symbol.kind == semantics::SymbolKind::FieldUpdate};
  const auto *constructor{
      std::get<const parser::Constructor *>(symbol.declaration)};
  llvm::StringRef label{
      update ? llvm::StringRef{symbol.name}.drop_back(3) : symbol.name};
  unsigned arity{static_cast<unsigned>(constructor->arguments.size())};
  unsigned index{0};
  while (!constructor->arguments[index]->field ||
      constructor->arguments[index]->field->name != label) {
    ++index;
  }
  const semantics::Type *type{body.vars[arguments[0]].type};
  mlir::Value term{ValueOf(arguments[0])};
  mlir::Value value{update ? ValueOf(arguments[1]) : mlir::Value{}};
  BodyVar result{arguments.back()};
  if (!term || (update && !value)) {
    NotYet(at, "this mode of a field access");
    return;
  }
  mlir::Value bound{ValueOf(result)};
  llvm::StringRef name{constructor->name->name};
  const semantics::ConstructorTypes *types{ConstructorOf(type, name, arity)};
  HiddenFields hidden;
  std::optional<llvm::SmallVector<mlir::Type>> fields;
  if (types) {
    fields = CellFields(type, *types, hidden);
  }
  if (!fields || !hidden.types.empty()) {
    NotYet(at, "this field access");
    return;
  }
  auto functor{merk::FunctorAttr::get(&context_, name, arity)};
  if (modes_.ops().ConstructorsOf(type)->size() > 1) {
    merk::GuardOp::create(builder_, loc,
        merk::HasFunctorOp::create(builder_, loc, term, functor));
  }
  mlir::ValueRange cell{
      merk::DeconstructOp::create(builder_, loc, *fields, term, functor)
          .getFields()};
  for (auto [field, argument] : llvm::zip(cell, ArgumentsOf(type, *types))) {
    NoteRoot(field, argument);
  }
  mlir::Value out;
  if (!update) {
    out = cell[index];
  } else {
    llvm::SmallVector<mlir::Value> updated{cell};
    updated[index] = value;
    out = merk::ConstructOp::create(builder_, loc,
        mlir::cast<merk::TermType>(Represent(body.vars[result].type)->type),
        functor, updated);
  }
  if (!bound) {
    values_[result] = out;
    return;
  }
  equalAt_ = at;
  Equal(out, bound, body.vars[result].type, loc);
}

// math's module and the sized floats' math modules, math_float32 and the
// others, whose functions are the same on their type.
static bool IsMathModule(llvm::StringRef module) {
  return llvm::is_contained(
      {"math", "math_float32", "math_float16", "math_bfloat16"}, module);
}

namespace {
// What a math function computes: its operation, of one or two arguments,
// and the condition on them that is its domain error, none for the
// unchecked forms and the functions defined everywhere.
enum class MathOp {
  Sqrt, Pow, Exp, Ln, Log10, Log2, Log, Sin, Cos, Tan, Asin, Acos, Atan,
  Atan2, Sinh, Cosh, Tanh, Cbrt, Ceiling, Floor, Round, Truncate, Fma, Pi, E
};
} // namespace

static std::optional<std::pair<MathOp, unsigned>> MathFunction(
    llvm::StringRef name) {
  using Entry = std::optional<std::pair<MathOp, unsigned>>;
  return llvm::StringSwitch<Entry>(name)
      .Case("sqrt", std::pair{MathOp::Sqrt, 1u})
      .Case("pow", std::pair{MathOp::Pow, 2u})
      .Case("exp", std::pair{MathOp::Exp, 1u})
      .Case("ln", std::pair{MathOp::Ln, 1u})
      .Case("log10", std::pair{MathOp::Log10, 1u})
      .Case("log2", std::pair{MathOp::Log2, 1u})
      .Case("log", std::pair{MathOp::Log, 2u})
      .Case("sin", std::pair{MathOp::Sin, 1u})
      .Case("cos", std::pair{MathOp::Cos, 1u})
      .Case("tan", std::pair{MathOp::Tan, 1u})
      .Case("asin", std::pair{MathOp::Asin, 1u})
      .Case("acos", std::pair{MathOp::Acos, 1u})
      .Case("atan", std::pair{MathOp::Atan, 1u})
      .Case("atan2", std::pair{MathOp::Atan2, 2u})
      .Case("sinh", std::pair{MathOp::Sinh, 1u})
      .Case("cosh", std::pair{MathOp::Cosh, 1u})
      .Case("tanh", std::pair{MathOp::Tanh, 1u})
      .Case("cbrt", std::pair{MathOp::Cbrt, 1u})
      .Case("ceiling", std::pair{MathOp::Ceiling, 1u})
      .Case("floor", std::pair{MathOp::Floor, 1u})
      .Case("round", std::pair{MathOp::Round, 1u})
      .Case("truncate", std::pair{MathOp::Truncate, 1u})
      .Case("fma", std::pair{MathOp::Fma, 3u})
      .Case("pi", std::pair{MathOp::Pi, 0u})
      .Case("e", std::pair{MathOp::E, 0u})
      .Default(std::nullopt);
}

// The library's functions as math operations (docs/INPROGRESS.md, Math on
// the GPU): the domain check first, the library's, throwing what its C
// throws, domain_error("math.ln"), then the operation, which Lowering makes
// an intrinsic or the call of libm's function that the C called. A 16-bit
// type computes as the library's C does, in float on its argument extended
// exactly, its fma in double, and rounds the result once to the type.
bool MerkGenerator::MathBuiltin(const Body &goal, const Procedure &callee,
    llvm::ArrayRef<BodyVar> arguments, const ProcedureBody &body) {
  namespace arith = mlir::arith;
  namespace math = mlir::math;
  const semantics::Symbol &symbol{*callee.symbol};
  if (symbol.kind != semantics::SymbolKind::Function) {
    return false;
  }
  llvm::StringRef name{symbol.name};
  bool unchecked{name.consume_front("unchecked_")};
  std::optional<std::pair<MathOp, unsigned>> function{MathFunction(name)};
  if (!function || function->second + 1 != arguments.size()) {
    return false;
  }
  llvm::SmallVector<mlir::Value> in;
  for (auto [i, argument, mode] : llvm::enumerate(arguments, callee.modes)) {
    bool result{i + 1 == arguments.size()};
    if (IsOutput(mode) != result || (!result && !ValueOf(argument))) {
      return false;
    }
    if (!result) {
      in.push_back(ValueOf(argument));
    }
  }
  std::optional<Represented> represented{
      Represent(body.vars[arguments.back()].type)};
  if (!represented || !mlir::isa<mlir::FloatType>(represented->type)) {
    return false;
  }
  mlir::Location loc{Location(goal.tokens)};
  mlir::Type type{represented->type};
  MathOp op{function->first};
  if (op == MathOp::Pi || op == MathOp::E) {
    values_[arguments.back()] = arith::ConstantOp::create(builder_, loc,
        builder_.getFloatAttr(type,
            op == MathOp::Pi ? 3.14159265358979323846 : 2.7182818284590452354));
    return true;
  }
  // The type computed in: a 16-bit type's float, or double for its fma.
  mlir::Type wide{type};
  if (type.getIntOrFloatBitWidth() < 32) {
    wide = op == MathOp::Fma ? builder_.getF64Type() : builder_.getF32Type();
  }
  for (mlir::Value &value : in) {
    if (value.getType() != wide) {
      value = arith::ExtFOp::create(
          builder_, loc, wide, value, arith::FastMathFlagsAttr{});
    }
  }
  auto constant{[&](double value) -> mlir::Value {
    return arith::ConstantOp::create(
        builder_, loc, builder_.getFloatAttr(wide, value));
  }};
  auto compare{[&](arith::CmpFPredicate predicate, mlir::Value a,
                   double b) -> mlir::Value {
    return arith::CmpFOp::create(builder_, loc, predicate, a, constant(b));
  }};
  auto either{[&](mlir::Value a, mlir::Value b) -> mlir::Value {
    return arith::OrIOp::create(builder_, loc, a, b);
  }};
  // The domain errors, as the library's C compares: false for a NaN.
  mlir::Value error;
  if (!unchecked) {
    using P = arith::CmpFPredicate;
    switch (op) {
    case MathOp::Sqrt:
      error = compare(P::OLT, in[0], 0.0);
      break;
    case MathOp::Pow:
      error = either(compare(P::OLT, in[0], 0.0),
          arith::AndIOp::create(builder_, loc, compare(P::OEQ, in[0], 0.0),
              compare(P::OLE, in[1], 0.0)));
      break;
    case MathOp::Ln:
    case MathOp::Log10:
    case MathOp::Log2:
      error = compare(P::OLE, in[0], 0.0);
      break;
    case MathOp::Log:
      error = either(either(compare(P::OLE, in[1], 0.0),
                         compare(P::OLE, in[0], 0.0)),
          compare(P::OEQ, in[0], 1.0));
      break;
    case MathOp::Asin:
    case MathOp::Acos:
      error = either(
          compare(P::OLT, in[0], -1.0), compare(P::OGT, in[0], 1.0));
      break;
    default:
      break;
    }
  }
  if (error) {
    merk::ThrowIfOp::create(builder_, loc, error,
        ("domain_error(\"" + symbol.module + "." + symbol.name + "\")").str());
  }
  mlir::Value result;
  switch (op) {
  case MathOp::Sqrt:
    result = math::SqrtOp::create(builder_, loc, in[0]);
    break;
  case MathOp::Pow:
    result = math::PowFOp::create(builder_, loc, in[0], in[1]);
    break;
  case MathOp::Exp:
    result = math::ExpOp::create(builder_, loc, in[0]);
    break;
  case MathOp::Ln:
    result = math::LogOp::create(builder_, loc, in[0]);
    break;
  case MathOp::Log10:
    result = math::Log10Op::create(builder_, loc, in[0]);
    break;
  case MathOp::Log2:
    result = math::Log2Op::create(builder_, loc, in[0]);
    break;
  case MathOp::Log: // log(B, X) is ln(X) / ln(B).
    result = arith::DivFOp::create(builder_, loc,
        math::LogOp::create(builder_, loc, in[1]),
        math::LogOp::create(builder_, loc, in[0]));
    break;
  case MathOp::Sin:
    result = math::SinOp::create(builder_, loc, in[0]);
    break;
  case MathOp::Cos:
    result = math::CosOp::create(builder_, loc, in[0]);
    break;
  case MathOp::Tan:
    result = math::TanOp::create(builder_, loc, in[0]);
    break;
  case MathOp::Asin:
    result = math::AsinOp::create(builder_, loc, in[0]);
    break;
  case MathOp::Acos:
    result = math::AcosOp::create(builder_, loc, in[0]);
    break;
  case MathOp::Atan:
    result = math::AtanOp::create(builder_, loc, in[0]);
    break;
  case MathOp::Atan2:
    result = math::Atan2Op::create(builder_, loc, in[0], in[1]);
    break;
  case MathOp::Sinh:
    result = math::SinhOp::create(builder_, loc, in[0]);
    break;
  case MathOp::Cosh:
    result = math::CoshOp::create(builder_, loc, in[0]);
    break;
  case MathOp::Tanh:
    result = math::TanhOp::create(builder_, loc, in[0]);
    break;
  case MathOp::Cbrt:
    result = math::CbrtOp::create(builder_, loc, in[0]);
    break;
  case MathOp::Ceiling:
    result = math::CeilOp::create(builder_, loc, in[0]);
    break;
  case MathOp::Floor:
    result = math::FloorOp::create(builder_, loc, in[0]);
    break;
  case MathOp::Round: // floor(X + 0.5): a fraction of 0.5 rounds up.
    result = math::FloorOp::create(builder_, loc,
        arith::AddFOp::create(builder_, loc, in[0], constant(0.5)));
    break;
  case MathOp::Truncate:
    result = math::TruncOp::create(builder_, loc, in[0]);
    break;
  case MathOp::Fma:
    result = math::FmaOp::create(builder_, loc, in[0], in[1], in[2]);
    break;
  case MathOp::Pi:
  case MathOp::E:
    llvm_unreachable("a constant");
  }
  // Double to bfloat16 by float32 rounded to odd, which rounds once, as
  // FloatConversion does: libgcc has no __truncdfbf2.
  if (wide.isF64() && type.isBF16()) {
    result = RoundToOddFloat32(builder_, loc, result);
  }
  if (result.getType() != type) {
    result = arith::TruncFOp::create(builder_, loc, type, result);
  }
  values_[arguments.back()] = result;
  return true;
}

bool MerkGenerator::Builtin(const Body &goal, const Procedure &callee,
    llvm::ArrayRef<BodyVar> arguments, const ProcedureBody &body) {
  const semantics::Symbol &symbol{*callee.symbol};
  if (symbol.kind == semantics::SymbolKind::Field ||
      symbol.kind == semantics::SymbolKind::FieldUpdate) {
    FieldAccess(goal, callee, arguments, body);
    return true;
  }
  llvm::StringRef module{symbol.module};
  if (module == "process" && symbol.name == "send" && symbol.arity == 4) {
    if (EnclosingTarget()) {
      return SendInTarget(goal, arguments, body, /*inRegion=*/true);
    }
    if (target_.options().IsDevice()) {
      if (SendInTarget(goal, arguments, body, /*inRegion=*/false)) {
        return true;
      }
    } else if (mlir::Value message{ValueOf(arguments[1])};
        message && (target_.options().openMP || !gpuKinds_.empty())) {
      // The host's compile registers what the device's may send.
      MessageKey(*body.vars[arguments[1]].type, message.getType());
    }
  }
  if (module == "process" && symbol.name == "gpu_words" &&
      symbol.arity == 1 && symbol.kind == semantics::SymbolKind::Function &&
      GpuWords(goal, arguments, body)) {
    return true;
  }
  // On the host, a team's mailbox is the library's, wherever its region
  // runs.
  if (module == "process" && symbol.name == "team_mailbox" &&
      symbol.arity == 4 && target_.options().openMPIsTargetDevice &&
      TeamMailboxOnDevice(goal, arguments, body, EnclosingTarget() != nullptr)) {
    return true;
  }
  if (module == "process" && symbol.name == "receive" && symbol.arity == 6) {
    if (EnclosingTarget()) {
      return ReceiveInTarget(goal, arguments, body, /*inRegion=*/true);
    }
    if (target_.options().IsDevice() &&
        ReceiveInTarget(goal, arguments, body, /*inRegion=*/false)) {
      return true;
    }
  }
  // throw/1, the predicate, is merk.throw, so that what throws shows in the
  // IR. The function throw/1 calls it.
  if (module == "exception" && symbol.name == "throw" && symbol.arity == 1 &&
      symbol.kind == semantics::SymbolKind::Predicate &&
      arguments.size() == 1) {
    mlir::Location loc{Location(goal.tokens)};
    mlir::Value value{ValueOf(arguments[0])};
    // The type_info that the call would pass, as polymorphism analysis
    // found it: an existential type's comes from where its value was made.
    const semantics::TypeInfo *passed{nullptr};
    if (const semantics::ProcedurePolymorphism *polymorphism{
            polymorphism_.lookup(&body)}) {
      if (auto it{polymorphism->goals.find(&goal)};
          it != polymorphism->goals.end() &&
          it->second.typeInfos.size() == 1) {
        passed = it->second.typeInfos.front();
      }
    }
    mlir::Value info{passed
            ? TypeInfoValue(*passed, loc, Where(goal.tokens))
            : TypeInfoOfType(
                  body.vars[arguments[0]].type, loc, Where(goal.tokens))};
    if (!value || !info) {
      failed_ = true;
      return true;
    }
    merk::ThrowOp::create(builder_, loc, value, info);
    merk::FailOp::create(builder_, loc);
    return true;
  }
  // impure_true and semipure_true succeed and do nothing; only their purity
  // matters, to the purity check.
  if (module == "builtin" && symbol.arity == 0 &&
      symbol.kind == semantics::SymbolKind::Predicate &&
      (symbol.name == "impure_true" || symbol.name == "semipure_true")) {
    return true;
  }
  // semidet_succeed and semidet_true succeed, and semidet_fail and
  // semidet_false fail; only their determinism, semidet, matters to the
  // determinism check.
  if (module == "builtin" && symbol.arity == 0 &&
      symbol.kind == semantics::SymbolKind::Predicate &&
      llvm::is_contained({"semidet_succeed", "semidet_true", "semidet_fail",
                             "semidet_false"},
          symbol.name)) {
    if (symbol.name == "semidet_fail" || symbol.name == "semidet_false") {
      mlir::Location loc{Location(goal.tokens)};
      merk::GuardOp::create(builder_, loc,
          mlir::arith::ConstantIntOp::create(
              builder_, loc, builder_.getI1Type(), 0));
    }
    return true;
  }
  if (module == "builtin" ||
      (module == "array" && symbol.name == "array_compare")) {
    return CompareBuiltin(goal, callee, arguments, body);
  }
  // Temporary (chunk 1 step 6, docs/INPROGRESS.md): the array predicates
  // are built in until the library's array module can be compiled with
  // type_infos.
  if (module == "array") {
    return ArrayBuiltin(goal, callee, arguments, body);
  }
  if (IsMathModule(module)) {
    return MathBuiltin(goal, callee, arguments, body);
  }
  bool isFloat{mlirgen::IsFloatModule(module)};
  bool isUnsigned{module.starts_with("uint")};
  bool isInteger{
      llvm::is_contained({"int", "uint", "int8", "int16", "int32", "int64",
                             "uint8", "uint16", "uint32", "uint64"},
          module)};
  if (!isFloat && !isInteger) {
    return false;
  }
  bool function{symbol.kind == semantics::SymbolKind::Function};
  if (isInteger && module != "int" && arguments.size() == 2 &&
      (function ? symbol.name == "det_from_int" : symbol.name == "from_int") &&
      !IsOutput(callee.modes[0]) && IsOutput(callee.modes[1])) {
    return FromInt(goal, symbol, arguments, body, module, function);
  }
  if (function && isInteger && arguments.size() == 3 &&
      llvm::is_contained({"+", "-", "xor"}, symbol.name) &&
      !IsOutput(callee.modes[2]) &&
      IsOutput(callee.modes[0]) != IsOutput(callee.modes[1])) {
    // The reverse modes, X + Y = R with X or Y the output, which a
    // unification of two applications such as A + B = C + D can need:
    // the output is computed from R and the other argument, with
    // wrapping, as the forward modes.
    unsigned out{IsOutput(callee.modes[0]) ? 0u : 1u};
    mlir::Value known{ValueOf(arguments[1 - out])};
    mlir::Value r{ValueOf(arguments[2])};
    if (!known || !r) {
      return NotBuiltIn(goal, symbol);
    }
    mlir::Location loc{Location(goal.tokens)};
    namespace arith = mlir::arith;
    llvm::StringRef name{symbol.name};
    mlir::Value result;
    if (name == "+") {
      result = arith::SubIOp::create(builder_, loc, r, known);
    } else if (name == "xor") {
      result = arith::XOrIOp::create(builder_, loc, r, known);
    } else if (out == 0) {
      result = arith::AddIOp::create(builder_, loc, r, known); // X = R + Y
    } else {
      result = arith::SubIOp::create(builder_, loc, known, r); // Y = X - R
    }
    values_[arguments[out]] = result;
    return true;
  }
  llvm::SmallVector<mlir::Value> in;
  for (auto [i, argument, mode] : llvm::enumerate(arguments, callee.modes)) {
    bool result{function && i + 1 == arguments.size()};
    if (IsOutput(mode) != result || (!result && !ValueOf(argument))) {
      return NotBuiltIn(goal, symbol);
    }
    if (!result) {
      in.push_back(ValueOf(argument));
    }
  }
  mlir::Location loc{Location(goal.tokens)};
  llvm::StringRef name{symbol.name};
  namespace arith = mlir::arith;
  if (!function && isInteger && in.size() == 1 &&
      (name == "even" || name == "odd")) {
    mlir::Value low{arith::AndIOp::create(
        builder_, loc, in[0], IntegerConstant(in[0].getType(), 1, loc))};
    merk::GuardOp::create(builder_, loc,
        arith::CmpIOp::create(builder_, loc, arith::CmpIPredicate::eq, low,
            IntegerConstant(in[0].getType(), name == "odd", loc)));
    return true;
  }
  if (!function) {
    // The comparisons, which are tests.
    if (in.size() != 2) {
      return NotBuiltIn(goal, symbol);
    }
    mlir::Value flag;
    if (isFloat) {
      std::optional<arith::CmpFPredicate> predicate{name == "<"
              ? arith::CmpFPredicate::OLT
              : name == ">"  ? arith::CmpFPredicate::OGT
              : name == "=<" ? arith::CmpFPredicate::OLE
              : name == ">=" ? arith::CmpFPredicate::OGE
                             : std::optional<arith::CmpFPredicate>{}};
      if (!predicate) {
        return NotBuiltIn(goal, symbol);
      }
      flag = arith::CmpFOp::create(builder_, loc, *predicate, in[0], in[1]);
    } else {
      std::optional<arith::CmpIPredicate> predicate{name == "<"
              ? (isUnsigned ? arith::CmpIPredicate::ult
                            : arith::CmpIPredicate::slt)
              : name == ">"  ? (isUnsigned ? arith::CmpIPredicate::ugt
                                           : arith::CmpIPredicate::sgt)
              : name == "=<" ? (isUnsigned ? arith::CmpIPredicate::ule
                                           : arith::CmpIPredicate::sle)
              : name == ">=" ? (isUnsigned ? arith::CmpIPredicate::uge
                                           : arith::CmpIPredicate::sge)
                             : std::optional<arith::CmpIPredicate>{}};
      if (!predicate) {
        return NotBuiltIn(goal, symbol);
      }
      flag = arith::CmpIOp::create(builder_, loc, *predicate, in[0], in[1]);
    }
    merk::GuardOp::create(builder_, loc, flag);
    return true;
  }
  mlir::Value result;
  BodyVar output{arguments.back()};
  if (isFloat) {
    if (in.size() == 2 && name == "+") {
      result = arith::AddFOp::create(builder_, loc, in[0], in[1]);
    } else if (in.size() == 2 && name == "-") {
      result = arith::SubFOp::create(builder_, loc, in[0], in[1]);
    } else if (in.size() == 2 && name == "*") {
      result = arith::MulFOp::create(builder_, loc, in[0], in[1]);
    } else if (in.size() == 2 && name == "/") {
      mlir::Value zero{arith::ConstantOp::create(
          builder_, loc, builder_.getFloatAttr(in[1].getType(), 0.0))};
      mlir::Value isZero{arith::CmpFOp::create(
          builder_, loc, arith::CmpFPredicate::OEQ, in[1], zero)};
      merk::ThrowIfOp::create(builder_, loc, isZero,
          DomainError(module, "\\'/\\'", "division by zero"));
      result = arith::DivFOp::create(builder_, loc, in[0], in[1]);
    } else if (in.size() == 2 && name == "unchecked_quotient") {
      result = arith::DivFOp::create(builder_, loc, in[0], in[1]);
    } else if (in.size() == 1 && name == "-") {
      // As mmc's programs negate: 0.0 - X, so that -0.0 is 0.0.
      mlir::Value zero{arith::ConstantOp::create(
          builder_, loc, builder_.getFloatAttr(in[0].getType(), 0.0))};
      result = arith::SubFOp::create(builder_, loc, zero, in[0]);
    } else if (in.size() == 1 && name == "+") {
      result = in[0];
    } else if (in.size() == 1 && name == "float" &&
        mlir::isa<mlir::IntegerType>(in[0].getType())) {
      result =
          arith::SIToFPOp::create(builder_, loc, builder_.getF64Type(), in[0]);
    } else if (std::optional<mlir::Value> reinterpreted{
                   FloatBits(name, in, output, body, loc)}) {
      result = *reinterpreted;
    } else if (std::optional<mlir::Value> converted{
                   FloatConversion(name, in, output, body, loc)}) {
      result = *converted;
    } else {
      return NotBuiltIn(goal, symbol);
    }
    values_[output] = result;
    return true;
  }
  std::optional<Represented> outputType{Represent(body.vars[output].type)};
  if (in.empty()) {
    // The constants: the least and greatest values, and the width.
    auto type{outputType
            ? mlir::dyn_cast_or_null<mlir::IntegerType>(outputType->type)
            : mlir::IntegerType{}};
    if (!type) {
      return NotBuiltIn(goal, symbol);
    }
    unsigned bits{type.getWidth()};
    llvm::StringRef bounded{name};
    llvm::APInt value;
    if (bounded.consume_front("max_") && bounded == module) {
      value = isUnsigned ? llvm::APInt::getMaxValue(bits)
                         : llvm::APInt::getSignedMaxValue(bits);
    } else if (bounded.consume_front("min_") && bounded == module) {
      value = isUnsigned ? llvm::APInt::getZero(bits)
                         : llvm::APInt::getSignedMinValue(bits);
    } else if (name == ("bits_per_" + module).str()) {
      value = llvm::APInt{bits, bits};
    } else {
      return NotBuiltIn(goal, symbol);
    }
    values_[output] = arith::ConstantOp::create(
        builder_, loc, builder_.getIntegerAttr(type, value));
    return true;
  }
  auto type{mlir::cast<mlir::IntegerType>(in[0].getType())};
  unsigned bits{type.getWidth()};
  if (in.size() == 1 &&
      (name.starts_with("cast_") || name == "to_int" || name == "from_int" ||
          name == "to_uint")) {
    // A conversion between integer types keeps the value's low bits, and
    // extends it by its sign if its type is signed (library reference,
    // "int8" and the others).
    auto to{outputType
            ? mlir::dyn_cast_or_null<mlir::IntegerType>(outputType->type)
            : mlir::IntegerType{}};
    if (!to) {
      return NotBuiltIn(goal, symbol);
    }
    llvm::StringRef from{module};
    if (name.starts_with("cast_from_")) {
      from = name.drop_front(llvm::StringRef{"cast_from_"}.size());
    } else if (name == "from_int") {
      from = "int";
    }
    if (to.getWidth() < bits) {
      result = arith::TruncIOp::create(builder_, loc, to, in[0]);
    } else if (to.getWidth() == bits) {
      result = in[0];
    } else if (from.starts_with("uint")) {
      result = arith::ExtUIOp::create(builder_, loc, to, in[0]);
    } else {
      result = arith::ExtSIOp::create(builder_, loc, to, in[0]);
    }
    values_[output] = result;
    return true;
  }
  if (in.size() == 2) {
    if (name == "+" || name == "plus") {
      result = arith::AddIOp::create(builder_, loc, in[0], in[1]);
    } else if (name == "-" || name == "minus") {
      result = arith::SubIOp::create(builder_, loc, in[0], in[1]);
    } else if (name == "*" || name == "times") {
      result = arith::MulIOp::create(builder_, loc, in[0], in[1]);
    } else if (name == "//" || name == "/") {
      result = IntegerDivide(in[0], in[1], module, "\\'//\\'",
          /*floor=*/false, /*remainder=*/false, loc);
    } else if (name == "rem") {
      result = IntegerDivide(in[0], in[1], module, "rem",
          /*floor=*/false, /*remainder=*/true, loc);
    } else if (name == "div") {
      result = IntegerDivide(in[0], in[1], module, "\\'//\\'",
          /*floor=*/true, /*remainder=*/false, loc);
    } else if (name == "mod") {
      result = IntegerDivide(in[0], in[1], module, "\\'//\\'",
          /*floor=*/true, /*remainder=*/true, loc);
    } else if (name == "unchecked_quotient") {
      result = isUnsigned
          ? mlir::Value{arith::DivUIOp::create(builder_, loc, in[0], in[1])}
          : mlir::Value{arith::DivSIOp::create(builder_, loc, in[0], in[1])};
    } else if (name == "unchecked_rem") {
      result = isUnsigned
          ? mlir::Value{arith::RemUIOp::create(builder_, loc, in[0], in[1])}
          : mlir::Value{arith::RemSIOp::create(builder_, loc, in[0], in[1])};
    } else if (name == "<<") {
      result = IntegerShift(in[0], in[1], module, "(<<)", /*left=*/true,
          /*checked=*/true, loc);
    } else if (name == ">>") {
      result = IntegerShift(in[0], in[1], module, "(>>)", /*left=*/false,
          /*checked=*/true, loc);
    } else if (name == "unchecked_left_shift") {
      result = IntegerShift(in[0], in[1], module, "", /*left=*/true,
          /*checked=*/false, loc);
    } else if (name == "unchecked_right_shift") {
      result = IntegerShift(in[0], in[1], module, "", /*left=*/false,
          /*checked=*/false, loc);
    } else if (isUnsigned &&
        (name == "rotate_left" || name == "rotate_right" ||
            name == "unchecked_rotate_left" ||
            name == "unchecked_rotate_right")) {
      llvm::StringRef rotation{name};
      bool checked{!rotation.consume_front("unchecked_")};
      result = IntegerRotate(in[0], in[1], module, name,
          /*left=*/rotation == "rotate_left", checked, loc);
    } else if (name == "/\\") {
      result = arith::AndIOp::create(builder_, loc, in[0], in[1]);
    } else if (name == "\\/") {
      result = arith::OrIOp::create(builder_, loc, in[0], in[1]);
    } else if (name == "xor") {
      result = arith::XOrIOp::create(builder_, loc, in[0], in[1]);
    } else if (name == "min") {
      result = isUnsigned
          ? mlir::Value{arith::MinUIOp::create(builder_, loc, in[0], in[1])}
          : mlir::Value{arith::MinSIOp::create(builder_, loc, in[0], in[1])};
    } else if (name == "max") {
      result = isUnsigned
          ? mlir::Value{arith::MaxUIOp::create(builder_, loc, in[0], in[1])}
          : mlir::Value{arith::MaxSIOp::create(builder_, loc, in[0], in[1])};
    } else {
      return NotBuiltIn(goal, symbol);
    }
  } else if (in.size() == 1 && (name == "-" || name == "+")) {
    result = name == "+" ? in[0]
                         : mlir::Value{arith::SubIOp::create(builder_, loc,
                               IntegerConstant(type, 0, loc), in[0])};
  } else if (in.size() == 1 && !isUnsigned &&
      (name == "unchecked_abs" || name == "nabs")) {
    // nabs is minus the absolute value, which cannot overflow.
    mlir::Value negative{arith::CmpIOp::create(builder_, loc,
        arith::CmpIPredicate::slt, in[0], IntegerConstant(type, 0, loc))};
    mlir::Value negated{arith::SubIOp::create(
        builder_, loc, IntegerConstant(type, 0, loc), in[0])};
    result = name == "nabs"
        ? arith::SelectOp::create(builder_, loc, negative, in[0], negated)
        : arith::SelectOp::create(builder_, loc, negative, negated, in[0]);
  } else if (in.size() == 1 && name == "\\") {
    result = arith::XOrIOp::create(
        builder_, loc, in[0], IntegerConstant(type, -1, loc));
  } else if (in.size() == 1 && name == "abs" && !isUnsigned) {
    // mmc: "int.abs: abs(min_int) would overflow".
    mlir::Value least{arith::ConstantOp::create(builder_, loc,
        builder_.getIntegerAttr(type, llvm::APInt::getSignedMinValue(bits)))};
    mlir::Value overflows{arith::CmpIOp::create(
        builder_, loc, arith::CmpIPredicate::eq, in[0], least)};
    merk::ThrowIfOp::create(builder_, loc, overflows,
        ("Software Error: " + module + ".abs: abs(min_" + module +
            ") would overflow")
            .str());
    mlir::Value negative{arith::CmpIOp::create(builder_, loc,
        arith::CmpIPredicate::slt, in[0], IntegerConstant(type, 0, loc))};
    result = arith::SelectOp::create(builder_, loc, negative,
        arith::SubIOp::create(
            builder_, loc, IntegerConstant(type, 0, loc), in[0]),
        in[0]);
  } else {
    return NotBuiltIn(goal, symbol);
  }
  values_[output] = result;
  return true;
}

} // namespace merkurius::codegen::mlirgen
