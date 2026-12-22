//===-- include/merkurius/Driver/Options.td - merkc options -*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Options for the driver (merkc) and the frontend (merkc -fc1). As in Clang,
// each option is marked with the layers that accept it: DefaultVis for the
// driver, FC1Option for the frontend.
//
//===----------------------------------------------------------------------===//

include "llvm/Option/OptParser.td"

def FC1Option : OptionVisibility;

//===----------------------------------------------------------------------===//
// Driver and frontend
//===----------------------------------------------------------------------===//

let Visibility = [DefaultVis, FC1Option] in {

def help : Flag<["-", "--"], "help">,
  HelpText<"Display available options">;
def version : Flag<["--"], "version">,
  HelpText<"Print version information">;

def E : Flag<["-"], "E">,
  HelpText<"Print the source as the lexer reads it">;
def o : JoinedOrSeparate<["-"], "o">, MetaVarName<"<file>">,
  HelpText<"Write output to <file>">;
def S : Flag<["-"], "S">,
  HelpText<"Compile to the target's assembly">;
def O : Joined<["-"], "O">, MetaVarName<"<level>">,
  HelpText<"Optimization level, 0 to 3">;

def fopenmp : Flag<["-"], "fopenmp">,
  HelpText<"Read %$omp directives">;
// The language extensions are on by default; -fmmc-compatible turns them
// off and turns on the flags that behave as mmc does. Of a feature's flags
// and -fmmc-compatible, the last one given decides (languageFlag).
def fmmc_compatible : Flag<["-"], "fmmc-compatible">,
  HelpText<"Accept the language as mmc does: turn off the extensions "
           "(-fno-do-loops, -fno-receive-goal, -fno-process-declarations) "
           "and turn on -fmmc-uniqueness, -fno-infer-types and "
           "-fmercury-messages; a later flag overrides any of these">;
def fdo_loops : Flag<["-"], "fdo-loops">,
  HelpText<"Read ( Iterators do Body ) loops, an extension of the language "
           "(default)">;
def fno_do_loops : Flag<["-"], "fno-do-loops">,
  HelpText<"Do not read ( Iterators do Body ) loops">;
def freceive_goal : Flag<["-"], "freceive-goal">,
  HelpText<"Read receive [Params] ( Arms ) goals, an extension of the "
           "language (default)">;
def fno_receive_goal : Flag<["-"], "fno-receive-goal">,
  HelpText<"Do not read receive [Params] ( Arms ) goals">;
def fprocess_declarations : Flag<["-"], "fprocess-declarations">,
  HelpText<"Read :- process declarations, an extension of the language "
           "(default)">;
def fno_process_declarations : Flag<["-"], "fno-process-declarations">,
  HelpText<"Do not read :- process declarations">;
def finfer_types : Flag<["-"], "finfer-types">,
  HelpText<"Infer the type of each predicate or function without a type "
           "declaration without reporting it (default)">;
def fno_infer_types : Flag<["-"], "fno-infer-types">,
  HelpText<"Report each predicate or function without a type declaration, "
           "as mmc does without --infer-types; its type is still inferred">;
def fmercury_messages : Flag<["-"], "fmercury-messages">,
  HelpText<"Print the runtime's messages that have a counterpart in mmc's "
           "programs as those do, such as \"Uncaught Mercury exception:\", "
           "rather than naming Merkurius">;
def fno_mercury_messages : Flag<["-"], "fno-mercury-messages">,
  HelpText<"Print the runtime's messages naming Merkurius (default)">;
def fmmc_uniqueness : Flag<["-"], "fmmc-uniqueness">,
  HelpText<"Find the unique values needed on backtracking as mmc does, "
           "which misses some that an if-then-else needs, keep a unique "
           "value put in a term unique while both are used, and compare the "
           "uniqueness of copied values, such as numbers, as mmc does">;
def fno_mmc_uniqueness : Flag<["-"], "fno-mmc-uniqueness">,
  HelpText<"Check uniqueness by Merkurius' own rules (default)">;
def fopen_types : Flag<["-"], "fopen-types">,
  HelpText<"Allow open(T) types, whose values may hold unbound variables, "
           "an extension of the language">;
def Wunselected_message : Flag<["-"], "Wunselected-message">,
  HelpText<"Warn about a mailbox whose receive goals' arms leave out a "
           "constructor of its messages (the default)">;
def Wno_unselected_message : Flag<["-"], "Wno-unselected-message">,
  HelpText<"Do not warn about a mailbox whose receive goals' arms leave out "
           "a constructor of its messages">;
def Wsingleton_variables : Flag<["-"], "Wsingleton-variables">,
  HelpText<"Warn about a variable that occurs only once in its scope, or "
           "one whose name starts with _ that occurs more than once (the "
           "default)">;
def Wno_singleton_variables : Flag<["-"], "Wno-singleton-variables">,
  HelpText<"Do not warn about singleton variables">;
def fstub_unimplemented : Flag<["-"], "fstub-unimplemented">,
  HelpText<"Give a procedure that code generation cannot make yet a body "
           "that reports it at run time, rather than report it; for "
           "building the standard library">;
def fopenmp_version_EQ : Joined<["-"], "fopenmp-version=">,
  MetaVarName<"<version>">,
  HelpText<"OpenMP version to accept, such as 52 for OpenMP 5.2">;
def trace_flag_EQ : Joined<["--"], "trace-flag=">, MetaVarName<"<name>">,
  HelpText<"Compile in the trace goals whose compile_time condition needs "
           "flag(\"<name>\"), as mmc's --trace-flag does">;
def I : JoinedOrSeparate<["-"], "I">, MetaVarName<"<dir>">,
  HelpText<"Add <dir> to the directories searched for imported modules">;
def mllvm : Separate<["-"], "mllvm">, MetaVarName<"<value>">,
  HelpText<"Pass <value> to LLVM's command-line options, such as "
           "-print-after=<pass>, as Clang's -mllvm does">;

def fgpu_process_waves_EQ : Joined<["-"], "fgpu-process-waves=">,
  MetaVarName<"<n>">,
  HelpText<"Build the kernel of GPU processes for <n> waves a SIMD, which "
           "bounds the registers of each lane of its code; 0 leaves them to "
           "the backend. By default, the GPU's choice">;
def fgpu_process_no_callee_saved : Flag<["-"], "fgpu-process-no-callee-saved">,
  HelpText<"Compile the code of GPU processes with no callee-saved "
           "registers, so that each call keeps only what its caller needs. "
           "By default on gfx90a and gfx942">;
def fgpu_process_callee_saved : Flag<["-"], "fgpu-process-callee-saved">,
  HelpText<"Compile the code of GPU processes with the calling "
           "convention's callee-saved registers, the default but on gfx90a "
           "and gfx942">;
def throw_summary : Separate<["-"], "throw-summary">, MetaVarName<"<file>">,
  HelpText<"Write which of the module's procedures may throw, and which other "
           "modules' procedures each calls, to <file>, <module>.merkthrow, "
           "for importers' compiles to read">;
def fno_throw_summaries : Flag<["-"], "fno-throw-summaries">,
  HelpText<"Read no other module's throw summary, as the standard library's "
           "own compiles, which may run before the summaries they would "
           "read are written">;
} // let Visibility = [DefaultVis, FC1Option]

//===----------------------------------------------------------------------===//
// Frontend only
//===----------------------------------------------------------------------===//

let Visibility = [FC1Option] in {

def library_dir : Separate<["-"], "library-dir">, MetaVarName<"<dir>">,
  HelpText<"The directory of the standard library's modules; by default "
           "lib/merkurius beside the directory of merkc">;
def device_module_dir : Separate<["-"], "device-module-dir">,
  MetaVarName<"<dir>">,
  HelpText<"In a device's compile, a directory of the program's other "
           "modules as merk bytecode, <module>.merkbc, to copy the "
           "procedures the device's code reaches from, as from the "
           "library's">;
def throw_summary_dir : Separate<["-"], "throw-summary-dir">,
  MetaVarName<"<dir>">,
  HelpText<"A directory of other modules' <module>.merkthrow, by which a try "
           "around a call of their procedures that cannot throw is removed">;
def fno_copy_device_procedures : Flag<["-"], "fno-copy-device-procedures">,
  HelpText<"In a device's compile, leave the other modules' procedures that "
           "the device's code reaches as declarations; for writing a "
           "module's merk bytecode for the other modules' device compiles">;
def ftype_inference_iteration_limit_EQ :
  Joined<["-"], "ftype-inference-iteration-limit=">, MetaVarName<"<n>">,
  HelpText<"Perform at most <n> passes of type inference (default: 60)">;
def fdebug_dump_types : Flag<["-"], "fdebug-dump-types">,
  HelpText<"Type check the source file and list each clause's variable "
           "types and the declaration chosen for each name">;
def finfer_modes : Flag<["-"], "finfer-modes">,
  HelpText<"Infer the modes of predicates without mode declarations, as "
           "mmc's --infer-modes does, rather than report each">;
def fmode_inference_iteration_limit_EQ :
  Joined<["-"], "fmode-inference-iteration-limit=">, MetaVarName<"<n>">,
  HelpText<"Perform at most <n> passes of mode inference (default: 30)">;
def fdebug_dump_loops : Flag<["-"], "fdebug-dump-loops">,
  HelpText<"Type and purity check the source file and list each clause "
           "with loops as translated, and its loops' predicates">;
def fdebug_dump_modes : Flag<["-"], "fdebug-dump-modes">,
  HelpText<"Type, purity and mode check the source file and list each "
           "predicate's and function's procedures">;
def fdebug_dump_determinism : Flag<["-"], "fdebug-dump-determinism">,
  HelpText<"Type, purity and mode check the source file and list each "
           "procedure's body with its switches">;
def fdebug_dump_polymorphism : Flag<["-"], "fdebug-dump-polymorphism">,
  HelpText<"Check the source file and list where each procedure's "
           "type_infos come from">;
def fdebug_dump_resolved_names : Flag<["-"], "fdebug-dump-resolved-names">,
  HelpText<"Resolve the names of the source file and list the module's "
           "symbols and what each name resolves to">;
def fdebug_dump_imports : Flag<["-"], "fdebug-dump-imports">,
  HelpText<"Load the modules the source file imports and list each one's "
           "interface">;

def fdebug_dump_provenance : Flag<["-"], "fdebug-dump-provenance">,
  HelpText<"Dump the provenance table of the source files">;
def fdebug_dump_tokens : Flag<["-"], "fdebug-dump-tokens">,
  HelpText<"Dump the tokens of the source file">;
def fdebug_unparse_tokens : Flag<["-"], "fdebug-unparse-tokens">,
  HelpText<"Print the source file from its tokens and their trivia">;
def fdebug_dump_terms : Flag<["-"], "fdebug-dump-terms">,
  HelpText<"Print each item's term in canonical notation">;
def fdebug_dump_parse_tree_no_sema : Flag<["-"], "fdebug-dump-parse-tree-no-sema">,
  HelpText<"Print the parse tree, before semantic analysis">;
def fdebug_dump_semantic_form : Flag<["-"], "fdebug-dump-semantic-form">,
  HelpText<"Print the semantic form of each clause, after desugaring">;
def fdebug_dump_nonlocals : Flag<["-"], "fdebug-dump-nonlocals">,
  HelpText<"Print the semantic form as -fdebug-dump-semantic-form does, "
           "with each goal's nonlocal variables">;
def fdebug_unparse_exact : Flag<["-"], "fdebug-unparse-exact">,
  HelpText<"Print the parse tree as the source it was read from, checking "
           "that the tree accounts for every token">;
def fdebug_unparse_exact_minimal_layout
    : Flag<["-"], "fdebug-unparse-exact-minimal-layout">,
  HelpText<"Print the parse tree as -fdebug-unparse-exact does, without "
           "comments and with minimal layout">;
def fdebug_unparse_no_sema : Flag<["-"], "fdebug-unparse-no-sema">,
  HelpText<"Print the parse tree as source in the canonical layout, before "
           "semantic analysis">;
def fdebug_unparse_parenthesized_no_sema
    : Flag<["-"], "fdebug-unparse-parenthesized-no-sema">,
  HelpText<"Print the parse tree as -fdebug-unparse-no-sema does, with every "
           "operator term in parentheses">;

def triple : Separate<["-"], "triple">, MetaVarName<"<triple>">,
  HelpText<"Compile for the target <triple>; by default the host">;
def target_cpu : Separate<["-"], "target-cpu">, MetaVarName<"<cpu>">,
  HelpText<"Compile for the CPU <cpu>">;
def target_feature : Separate<["-"], "target-feature">,
  MetaVarName<"<feature>">,
  HelpText<"Turn a target feature on (+name) or off (-name)">;
def fopenmp_is_target_device : Flag<["-"], "fopenmp-is-target-device">,
  HelpText<"Compile the module's target regions for an OpenMP device">;
def fopenmp_host_ir_file_path : Separate<["-"], "fopenmp-host-ir-file-path">,
  MetaVarName<"<file>">,
  HelpText<"The host's LLVM IR, whose offload entries the device compile "
           "matches">;
def offload_targets_EQ : CommaJoined<["--"], "offload-targets=">,
  MetaVarName<"<triples>">,
  HelpText<"The OpenMP device triples the host compile makes offload entries "
           "for">;
def fopenmp_targets_EQ : CommaJoined<["-"], "fopenmp-targets=">,
  Alias<offload_targets_EQ>, MetaVarName<"<triples>">,
  HelpText<"The same as --offload-targets=">;
def foreign_offload_arch_EQ : CommaJoined<["-"], "foreign-offload-arch=">,
  MetaVarName<"<gpus>">,
  HelpText<"In the host's compile, the GPUs to compile the target regions of "
           "the module's foreign C for, which its object then carries for "
           "the linker wrapper">;
def fembed_offload_object_EQ : Joined<["-"], "fembed-offload-object=">,
  MetaVarName<"<file>">,
  HelpText<"Embed the offload binary <file> in the host's object file">;
def fprocess_kernels : Flag<["-"], "fprocess-kernels">,
  HelpText<"Compile a kernel for each process kind that runs on a GPU, for "
           "the device of -triple, without OpenMP">;
def fprocess_loops : Flag<["-"], "fprocess-loops">,
  HelpText<"With -fprocess-kernels, read %$omp directives, for the loops that "
           "GPU processes run across teams (distribute parallel do), which "
           "the driver passes when the program is compiled with -fopenmp">;
def fembed_process_image_EQ : Joined<["-"], "fembed-process-image=">,
  MetaVarName<"<file>">,
  HelpText<"Embed the image of the module's GPU process kinds <file> in the "
           "host's object file, and register it at start-up">;
def x : Separate<["-"], "x">, MetaVarName<"<language>">,
  HelpText<"Read the input as <language>: merkurius, mlir (text or bytecode) or "
           "ir (LLVM IR); by default from its extension">;
def fdebug_dump_frees : Flag<["-"], "fdebug-dump-frees">,
  HelpText<"Write the module in the merk dialect with the merk.free operations "
           "that a compile of GPU process kinds adds">;
def emit_merk : Flag<["-"], "emit-merk">,
  HelpText<"Write the module in the merk dialect">;
def emit_merk_bc : Flag<["-"], "emit-merk-bc">,
  HelpText<"Write the module in the merk dialect as MLIR bytecode">;
def emit_mlir : Flag<["-"], "emit-mlir">,
  HelpText<"Write the module lowered to MLIR's LLVM dialect">;
def emit_llvm : Flag<["-"], "emit-llvm">,
  HelpText<"Write the module's LLVM IR">;
def emit_llvm_bc : Flag<["-"], "emit-llvm-bc">,
  HelpText<"Write the module's LLVM bitcode">;
def fdebug_dump_statepoints : Flag<["-"], "fdebug-dump-statepoints">,
  HelpText<"Write the module's LLVM IR after the rewrite for the garbage "
           "collector, with its statepoints and relocations; from LLVM IR "
           "read back from -emit-llvm-bc, the rewrite only">;
def emit_obj : Flag<["-"], "emit-obj">,
  HelpText<"Write the module's object file">;

} // let Visibility = [FC1Option]

//===----------------------------------------------------------------------===//
// Driver only
//===----------------------------------------------------------------------===//

def c : Flag<["-"], "c">,
  HelpText<"Compile each module to an object file, without linking">;
def target_EQ : Joined<["--"], "target=">, MetaVarName<"<triple>">,
  HelpText<"Compile and link for the target <triple>">;
def march_EQ : Joined<["-"], "march=">, MetaVarName<"<cpu>">,
  HelpText<"On x86, compile the host's code for the CPU <cpu>, such as "
           "znver3, or for this machine's with native, as Clang's -march= "
           "does">;
def mcpu_EQ : Joined<["-"], "mcpu=">, MetaVarName<"<cpu>">,
  HelpText<"On targets other than x86, such as AArch64, compile the host's "
           "code for the CPU <cpu>, or for this machine's with native, as "
           "Clang's -mcpu= does">;
def offload_arch_EQ : CommaJoined<["--"], "offload-arch=">,
  MetaVarName<"<gpus>">,
  HelpText<"With -fopenmp, compile the target regions for the GPUs <gpus> "
           "too, such as gfx1030, and link for offloading to them">;
def L : JoinedOrSeparate<["-"], "L">, MetaVarName<"<dir>">,
  HelpText<"Search <dir> for libraries when linking">;
def l : JoinedOrSeparate<["-"], "l">, MetaVarName<"<library>">,
  HelpText<"Link with the library <library>">;
def fuse_ld_EQ : Joined<["-"], "fuse-ld=">, MetaVarName<"<linker>">,
  HelpText<"Link with the linker <linker>, as Clang's -fuse-ld= does">;
def frtlib_add_rpath : Flag<["-"], "frtlib-add-rpath">,
  HelpText<"Record the directory of the runtime libraries that a program "
           "loads, such as LLVM's offload library, in the program, so that "
           "it runs without LD_LIBRARY_PATH, as Clang's -frtlib-add-rpath "
           "does">;
def fno_rtlib_add_rpath : Flag<["-"], "fno-rtlib-add-rpath">,
  HelpText<"Do not record the runtime libraries' directory in the program "
           "(the default)">;
def offload_add_rpath : Flag<["--"], "offload-add-rpath">,
  Alias<frtlib_add_rpath>,
  HelpText<"The same as -frtlib-add-rpath">;
def no_offload_add_rpath : Flag<["--"], "no-offload-add-rpath">,
  Alias<fno_rtlib_add_rpath>,
  HelpText<"The same as -fno-rtlib-add-rpath">;
def save_temps_EQ : Joined<["-", "--"], "save-temps=">,
  MetaVarName<"<where>">, Values<"cwd,obj">,
  HelpText<"Keep the intermediate files, and the link's, in the current "
           "directory (cwd) or beside the output (obj)">;
def save_temps : Flag<["-", "--"], "save-temps">,
  Alias<save_temps_EQ>, AliasArgs<["cwd"]>,
  HelpText<"The same as -save-temps=cwd">;

def _HASH_HASH_HASH : Flag<["-"], "###">,
  HelpText<"Print the jobs to run, without running them">;
def v : Flag<["-"], "v">,
  HelpText<"Show the jobs as they run">;
