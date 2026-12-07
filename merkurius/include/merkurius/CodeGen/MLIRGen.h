//===-- include/merkurius/CodeGen/MLIRGen.h ---------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MERKURIUS_CODEGEN_MLIRGEN_H_
#define MERKURIUS_CODEGEN_MLIRGEN_H_

// MLIR generation (design document, "Semantic analysis", "Mapping to
// merk"): the module's procedures as merk operations, read from the
// procedure bodies that determinism analysis made, one procedure at a time.

#include "merkurius/CodeGen/TargetInfo.h"
#include "merkurius/Parser/message.h"
#include "merkurius/Parser/provenance.h"
#include "merkurius/Parser/token.h"
#include "merkurius/Semantics/check-determinism.h"
#include "merkurius/Semantics/check-modes.h"
#include "merkurius/Semantics/polymorphism.h"
#include "merkurius/Semantics/translate-loops.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include <string>

namespace merkurius::codegen {

// The symbol of a procedure: its module, then its name, its arity, with an
// `f` before it for a function, and its mode number, joined by `_`, as in
// `hello.main_2_0` or `list.length_f1_0`. A character of a name other than
// a letter, digit or `_` becomes `$` and its two hex digits, so that
// `int.+` is `int.$2b_f2_0`.
std::string MangledName(const semantics::Procedure &);

// The module attribute that holds a module's foreign code: a C file of the
// module's foreign_decl and foreign_code for C, and a function around the
// code of each of its foreign_procs for C, which merk.foreign_call calls.
inline constexpr llvm::StringLiteral kForeignCodeAttrName{"merk.foreign_code"};

// The attribute of the procedure that a module's image of GPU processes
// starts them by, merk_process_dispatch, which the image's kernel calls
// (docs/INPROGRESS.md, GPU processes that run loops, one kernel for a GPU's
// processes): what it reaches is what the image keeps of the module.
inline constexpr llvm::StringLiteral kProcessRootAttrName{"merk.process_root"};

// The attributes of a procedure whose predicate or function has an inline
// or a no_inline pragma, which lowering makes the LLVM function's
// alwaysinline or noinline: merkc has no inliner of its own.
inline constexpr llvm::StringLiteral kInlineAttrName{"merk.inline"};
inline constexpr llvm::StringLiteral kNoInlineAttrName{"merk.no_inline"};

// The attribute of a procedure that runs only on a parallel region's
// threads, as a block of a host parallel loop's iterations does
// (MLIRGenOpenMP.cpp, CatchIteration): no collection runs there, so its
// calls have no roots, as calls in a region have none.
inline constexpr llvm::StringLiteral kInRegionAttrName{"merk.in_region"};

// The attribute of a merk.array_new whose array is group private, in its
// team's local memory for an iteration of a teams distribute loop in a GPU
// process (docs/INPROGRESS.md, GPU processes that run loops, (s5)): its
// fallback, runtime/place.h's kGroupDefaultMem or kGroupAbort, as an i32.
// Lowering asks the runtime for it so (merk_device_group_next), and
// FreeAtLastUse never frees it, and checks that it does not escape.
inline constexpr llvm::StringLiteral kGroupPrivateAttrName{
    "merk.group_private"};

// What code generation is asked for besides the module.
struct GenerationOptions {
  // -fstub-unimplemented: see GenerateMerk.
  bool stubUnimplemented{false};
  // -fmmc-uniqueness: the module was checked against array.m rather than
  // the sound array stub, whose procedures the library has.
  bool mmcUniqueness{false};
  // --trace-flag=: the flags that make a trace goal's flag(Name)
  // compile_time condition hold.
  std::vector<std::string> traceFlags;
  // In a device's compile, where the library's modules are as merk
  // bytecode, to copy the procedures its target regions reach from
  // (CopyDeviceLibrary); empty for none.
  std::string deviceLibraryDirectory;
  // In a device's compile, where the program's other modules are as merk
  // bytecode (-device-module-dir), searched before the library's.
  std::vector<std::string> deviceModuleDirectories;
  // Whether a device's compile copies other modules' procedures at all
  // (-fno-copy-device-procedures turns it off).
  bool copyDeviceProcedures{true};
  // -fopen-types: the program may bind open terms' variables, so a commit
  // releases the trail marks its goal's choice points left, wherever they
  // were made.
  bool openTypes{false};
  // -fmercury-messages: the program's runtime prints the messages that mmc's
  // programs have too as those do, as "Uncaught Mercury exception:".
  bool mercuryMessages{false};
};

// The merk module for `module`'s procedures, with the target recorded on
// it. A construct that code generation does not handle yet is reported as
// not yet implemented, and its procedure left out; with
// `stubUnimplemented` (-fstub-unimplemented), it is not reported, and the
// procedure's body reports it at run time instead, if the procedure has a
// signature code generation can make.
mlir::OwningOpRef<mlir::ModuleOp> GenerateMerk(mlir::MLIRContext &,
    llvm::StringRef module, const parser::ParseTree &,
    const parser::TokenSequence &, const parser::AllSources &,
    const semantics::NameResolution &, semantics::TypeChecking &,
    semantics::ModeChecking &, const semantics::DeterminismChecking &,
    const semantics::PolymorphismAnalysis &, const semantics::LoopTranslation &,
    const TargetInfo &, parser::Messages &, const GenerationOptions & = {});

} // namespace merkurius::codegen

#endif // MERKURIUS_CODEGEN_MLIRGEN_H_
