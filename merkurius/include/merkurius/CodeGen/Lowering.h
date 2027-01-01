//===-- include/merkurius/CodeGen/Lowering.h --------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MERKURIUS_CODEGEN_LOWERING_H_
#define MERKURIUS_CODEGEN_LOWERING_H_

// Lowering and code generation (design document, "Lowering and code
// generation"): merk to the LLVM dialect, terms through mrt, then LLVM IR,
// then the target's assembly or object code.

#include <cstdint>
#include "merkurius/CodeGen/TargetInfo.h"
#include "merkurius/Dialect/Merk/IR/MerkDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/raw_ostream.h"
#include <memory>
#include <string>
#include <vector>

namespace merkurius::codegen {

// The symbol of the program's entry, a C function of no arguments that the
// runtime's main calls.
inline constexpr llvm::StringLiteral kEntrySymbol{"merk_main"};

// Leaves out of the solutions of merk.each's and merk.commit's generators
// the values that nothing after them uses.
void PruneSolutions(mlir::ModuleOp);

// Rewrites a merk module's nondeterministic code, in regions, as procedures
// that take continuations (design document, Lowering, "Nondeterministic
// code"). LowerToLLVMDialect does this first.
void OutlineNondeterminism(
    mlir::ModuleOp, llvm::ArrayRef<std::string> summaryDirs = {});
// The module's throw summary, which -throw-summary writes (Outlining.cpp).
std::string ThrowSummary(mlir::ModuleOp);

// Puts a merk.free after the last use of each cell, array and string that
// a GPU process's code makes or receives, where it can tell (Frees.cpp).
// False, after reporting it, if a group-private array may outlive its
// iteration of its loop. The types that are their one field (a notag:
// one constructor of one argument) are the module's merk.type_defs', or
// `noTag` when lowering has already made the type_defs layouts.
bool FreeAtLastUse(
    mlir::ModuleOp, const llvm::StringSet<> *noTag = nullptr);

// Puts a merk.live before each safepoint (Liveness.cpp).
void MarkSafepoints(mlir::ModuleOp);

// Erases the ops in `root` that nothing uses and that have no effects, with
// those that only they used, by MLIR's greedy driver (Liveness.cpp). No
// analysis may take what it knows from code that does nothing: not a
// root's type from a coercion, nor a value's other uses from an op that
// reads nothing of it. And what is left would still be made: a to_word of
// a flat record or union, or a closure, is a new cell. A negation and a
// switch that can fail are tests, which write the failure resource
// (MerkDialect.h), and stay.
void EraseUnusedOps(mlir::Operation *root);

// Whether a value of the type needs type_infos to say what it is: a word, or
// a term or an array whose type has type variables (Liveness.cpp).
bool IsPolymorphic(mlir::Type);

// Whether a term of a type and functor is a cell on the heap, which can
// have a hole.
using InCell = llvm::function_ref<bool(mlir::Type, merk::FunctorAttr)>;

// Makes a call whose result goes into a cell the procedure returns a tail
// call, through a variant of the callee that fills a hole in the cell
// (design document, Lowering, "Deterministic and semidet code", "Last call
// modulo constructor"). Lowering does this once it knows the types'
// layouts, at every optimization level.
void LastCallModuloConstructor(mlir::ModuleOp, InCell);

// Lowers a merk module to the LLVM dialect, in place. Procedures use LLVM's
// tailcc, so that calls in tail position can be musttail (design document,
// "Calling convention"); merk.entry becomes merk_main.
// A device's compile compiles the foreign code its regions reach with
// `clang`.
llvm::LogicalResult LowerToLLVMDialect(
    mlir::ModuleOp, const TargetInfo &, llvm::StringRef clang = {});

// The LLVM IR of a module in the LLVM dialect, with the target's triple and
// data layout; null if it cannot be translated.
std::unique_ptr<llvm::Module> TranslateToLLVMIR(
    mlir::ModuleOp, llvm::LLVMContext &, const TargetInfo &);

// clang's options for compiling foreign code for the target: its triple,
// CPU and optimization level.
std::vector<std::string> ForeignCodeOptions(const TargetInfo &);

// Compiles C `code`, foreign code, with clang and `options` into LLVM
// `bitcode`; false if it cannot, after setting `error` unless clang ran and
// reported the code's errors itself.
bool CompileForeignCode(llvm::StringRef clang, llvm::StringRef code,
    llvm::ArrayRef<std::string> options, std::string &bitcode,
    std::string &error);

// Compiles the module's foreign code (its merk.foreign_code attribute), if
// it has any, with clang, and links it into its LLVM IR; false after
// setting `error` if it cannot. A device's compile links what lowering
// compiled of it and of the library's, for what its regions reach
// (CompileDeviceForeignCode).
bool LinkForeignCode(llvm::Module &, mlir::ModuleOp, const TargetInfo &,
    llvm::StringRef clang, std::string &error);

// In a compile of GPU processes, hides every symbol the module defines but
// the protected ones that the host reads, so that their image, a shared
// object, exports only those and what its start object does, its kernel
// among them, and LTO may internalize the rest
// (docs/INPROGRESS.md, GPU processes without omp target, step 4b).
void HideModuleSymbols(llvm::Module &);

// Runs LLVM's pipeline for the target's optimization level, -O0 to -O3.
// A deopt bundle starting with this is of a call in an OpenMP region, which
// is not a safepoint.
inline constexpr std::int64_t kInRegion{-2};

// A module's table of root types, in the section the runtime finds them by.
inline constexpr llvm::StringLiteral kRootTable{"merk.root_types"};
// A procedure's argument's root type, an index in kRootTable, as a string
// attribute of the argument (Statepoints, RecordTypes).
inline constexpr llvm::StringLiteral kRootTypeAttrName{"merk.root_type"};
// The root types of a call's results, as a string attribute of the call:
// "position:index" for each result of a monomorphic root type, its position
// in the struct the call returns, or 0 for a call that returns it alone
// (Lowering, Lowerer::notifyOperationReplaced; Statepoints, RecordTypes).
inline constexpr llvm::StringLiteral kResultTypesAttrName{"merk.result_types"};
// Metadata on an inttoptr that makes a word of a scalar's bits, an integer or
// a float in a polymorphic word: never a pointer, so a root the collector
// ignores, wherever the optimizer kept it live (Lowering, OptimizeLLVMIR;
// Statepoints, FindType).
inline constexpr llvm::StringLiteral kScalarWord{"merk.scalar_word"};
// Named metadata of (cell's root type, offset of a field from the tagged
// pointer, the field's root type), for a pointer loaded from a field that the
// optimizer keeps live past a safepoint (Statepoints, FindType).
inline constexpr llvm::StringLiteral kFieldTypes{"merk.field_types"};

// The order of runtime/roots.cpp's RootKind.
enum RootKind : std::int64_t {
  kRootUnresolved,
  kRootTerm,
  kRootTypeInfo,
  kRootTypeclassInfo,
  kRootRef,
  kRootClosure,
  kRootString,
  kRootArray,
  kRootEnvironment,
  kRootPolymorphicTerm,
  kRootWord,
  kRootBits,
};

// Gives Merkurius code statepoints, after the optimizer (Statepoints.cpp).
void RewriteForCollector(llvm::Module &, const TargetInfo &);
// Removes what lowering tells RewriteForCollector of roots' types, the
// arguments' attributes and the fields' table, from IR that is printed.
void DropRootTypeNotes(llvm::Module &);

void OptimizeLLVMIR(llvm::Module &, const TargetInfo &);

// Adds the check of the stack's limit, which finds an overflow and is how a
// process is preempted, to the optimized procedures and loops that need it
// (design document, "Processes and scheduler"). It comes
// after the optimizer, since a check at a procedure's start stops LLVM from
// turning its recursions into loops, and so that it sees the calls that are
// left.
void AddStackChecks(llvm::Module &);

// Adds to a GPU process image's procedures that recurse other than by tail
// calls, after the optimizer, the check of the stack against the limit that
// the runtime sets when it loads the image, which ends the program rather
// than let the stack overflow (runtime/gpu-processes.cpp, SetStackLimit).
void AddDeviceStackChecks(llvm::Module &);

// Marks "amdgpu-single-lane" the functions of a GPU process image that run on
// its process's lane: those that merk_process_dispatch reaches and no loop
// does. After the optimizer, so that the calls are those that stay.
// A process runs on lane 0 of its wave while the others wait (runtime/device,
// RunProcess), so all its values are the same in every active lane, but LLVM
// takes a function's arguments, loads through flat pointers and calls'
// results to differ by lane. AMDGPU's code generation reads them from the
// first active lane in a function so marked (AMDGPUSingleLane.cpp), after
// LTO has inlined the device runtime into it, so that its values are in
// scalar registers, which spill to lanes of vector registers rather than to
// scratch, and its branches are uniform. As divergent branches, the backend
// would have to structure them, and it cannot when one way ends in a musttail
// call, as a process's states that call each other last do: a wave cannot
// jump with some of its lanes. The loops' code, which every thread of the
// worker teams runs, and anything a loop also reaches, is not marked.
void MarkProcessCodeSingleLane(llvm::Module &);

// Adds the guard under which a GPU process image's processes run
// (docs/INPROGRESS.md, Exceptions, step 3): merk_place_guard(kind, words,
// jump), which the kernel's wave calls for each process, keeps no register
// for its caller and saves its stack's pointers and the wave's exec mask in
// the jump, then calls merk_place_run(kind, words, jump), which saves its
// own return address there and calls merk_process_dispatch. A stop or an
// uncaught exception in the process jumps back as from that call
// (runtime/device/device.cpp, ProcessJump).
void AddProcessGuard(llvm::Module &);

// Warns of each call in a GPU process image's code of the module that may
// recurse and is not a tail call, after lowering to the LLVM dialect, where
// tail calls are known: a GPU process's stack is small.
void WarnGpuRecursion(mlir::ModuleOp);

// Replaces the optimizer's stand-ins for the addresses of the thread's heap
// and trail, which keep a process that moves to another thread from using
// the old thread's, with the thread-local addresses.
void ExpandHeapAddresses(llvm::Module &);

// Embeds each offload binary in the host module's .llvm.offloading section,
// for the linker wrapper to extract (-fembed-offload-object=, as in Clang
// and Flang), or reports false with the error.
bool EmbedOffloadObjects(llvm::Module &, const std::vector<std::string> &files,
    std::string &error);

// Writes the module's assembly or object code; false after setting `error`
// if the target cannot.
bool EmitCode(llvm::Module &, const TargetInfo &, llvm::CodeGenFileType,
    llvm::raw_pwrite_stream &, std::string &error);

} // namespace merkurius::codegen

#endif // MERKURIUS_CODEGEN_LOWERING_H_
