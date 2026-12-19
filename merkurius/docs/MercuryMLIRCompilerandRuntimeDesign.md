# Mercury MLIR Compiler and Runtime Design

Oct 26, 2026 · @Jan Leyonberg

## Overview and goals

We will build a clean-room Mercury compiler on MLIR and LLVM, adding OpenMP-style parallel loops and Erlang-style processes with per-process heaps. Mercury already runs deterministic code near C speed, so the work is a new back end and runtime, not a faster language.

**Goals**

- Compile Mercury, as defined by the 22.01 reference manual, to native code through MLIR and LLVM.
- Keep deterministic code at C speed. Baseline measured with Melbourne Mercury 22.01.9 (`hlc.gc`): fib 0.9× C, float loop 1.0×, 12-queens 1.4×, naive reverse 3.5× (Experiments, E1).
- Data parallelism through user-promised loop annotations lowered to OpenMP. A hand-patched `omp parallel for` in mmc's generated C gave 2× on 2 cores with identical output (Experiments, E2).
- Concurrency through lightweight processes: typed mailboxes, non-blocking send, blocking selective receive with timeout.
- Per-process heaps with precise garbage collection, so no collection ever stops every process.

**Design principle: pay only for what you use.** An advanced feature may cost something only in code that uses it. A program that never uses open terms or parallel loops runs as if those features did not exist, and preemption adds nothing to code that allocates. The base design still has costs every program pays: precise stack maps for the moving collector, and a check on the back edge of each loop that does not allocate. Later sections say how each feature meets this rule; open terms are its main test (Language extensions).

**Non-goals for the first versions:** Java and C# back ends, the Mercury debugger and deep profiler, tabling, trailing and solver types, partially instantiated data (until open types arrive; Language extensions), hot code loading, and binary compatibility with Melbourne Mercury.

**Licensing stance:** the compiler and runtime are written from Melbourne Mercury's documentation, from published papers and from experiments on the code mmc generates, never from its source code (Clean-room rules). That lets them use Apache 2.0 with the LLVM exception. The standard library is reimplemented too (Standard library section). This is an engineering position, not legal advice.

**Decisions so far**

| Area | Decision | Reason |
| --- | --- | --- |
| Front end | New, clean-room implementation | Licence freedom (Clean-room rules); MLIR-native data structures |
| Implementation language | C++ for the compiler and runtime | Direct use of MLIR, the LLVM data structures and TableGen |
| Command line | Clang/GCC style: `-c`, `-o`, `-O2`, `-g`, `-fopenmp` | Fits Make, Ninja and CMake, and the habits of C, C++ and Fortran users (Driver) |
| Source text | Read unchanged, with no prescanner; the lexer recognizes `%$omp` directives and line number directives | Both depend on token context: strings may span lines, and line number directives may occur anywhere a token may (Front end, Source manager) |
| Parser | Recursive descent in two layers: a term reader with precedence climbing, then a converter per context | The manual defines items and goals as terms over a fixed operator table |
| Front-end representation | Flang-style parse tree plus a small desugared semantic form; per-procedure tables for mode results | No separate IR; modes need the source structure and have no SSA form before analysis |
| Parallel annotations | `%$omp` comment sentinel, attached to the next goal | The same source compiles with mmc; mirrors Fortran's `!$omp` |
| IR | `merk` dialect, lowered through upstream dialects to LLVM | Reuse `scf`, `omp` and LLVM back ends |
| Parallel loops | User promises independence; no dependence analysis | Same contract as OpenMP and Mercury's `promise_*` |
| Processes | Erlang model with mailboxes typed by message type | Protocols checked at compile time |
| Send | Non-blocking, deep copy into the receiver | Keeps heaps independent |
| Receive | Blocking and selective, over one mailbox or several joined by a selector; the oldest matching message wins, across mailboxes; timeout returns `maybe`; a `receive` goal, with one `select` arm per message pattern, as sugar | Erlang semantics with static types; priority by Erlang's two-step receive |
| Kinds of message | One protocol type per mailbox, a discriminated union; more mailboxes for types the process does not own (replies, `down` messages, other modules' protocols) | Constructors cost nothing; a selector maps each mailbox's type into one result type |
| Unknown messages | Impossible by typing; `det` loops must cover every constructor | No catch-all `_ -> true` needed |
| Request/reply | Fresh reply mailbox per request, and a monitor on the server for the call | Late replies go to a dead mailbox and are dropped; a dead server ends the wait at once |
| Generic dispatch | Existential envelopes; `sendable(M)` required where a mailbox is created | Type-safe forwarding without knowing payload types |
| Process failure | Monitors, delivered with processes; links deferred (Runtime system, "Exceptions, links and monitors") | Supervision depends on them |
| Heaps | One heap per process, precise moving GC | No global pauses; whole heap freed on exit |
| Heap cells | Headerless, traced by type with `type_info`s from the stack maps | A header word costs up to 50% on large data (E7) |
| Cost rule | Advanced features cost nothing in code that does not use them | Ground, single-process code keeps the speed measured in E1 |
| Prolog-style variables | Opt-in `open(T)` types with their own layout; raw int, float and char fields boxed there (option 1) | Ground code is untouched; no alias analysis in the mode checker |
| Open-term bindings | WAM-style reference chains | Simplest: one write and one trail entry per binding |
| Open terms in messages | Copied with fresh variables, as `copy_term` | Partial structures cross processes without `from_open` |
| Standard library | Reimplemented in full from the library reference manual | Full control; no Melbourne code shipped |
| Distribution | Designed now, built in M6 | Handle and wire formats are hard to change later |
| Wire format | Self-describing and pointer-free, after Erlang's external term format; constructors by type and functor number | Portable, validated on receipt, no atom table |

## The language

Merkurius compiles Mercury, as the 22.01 reference manual defines it, through
MLIR and LLVM, and extends it with Erlang-style processes with typed
mailboxes that run on the host and on GPUs, Schimpf-style logical loops that
mean their translation into recursion, OpenMP directives on those loops and
goals as promises the programmer makes, and opt-in open types for
Prolog-style variables. A program that uses none of the extensions is plain
Mercury, and pays nothing for them (Overview and goals, "pay only for what
you use"). This section is the map; each part has its own section.

### The base: Mercury 22.01

- **The definition** is the 22.01 reference manual and the library
  reference manual, implemented clean-room (Clean-room rules). Where mmc and
  the manual disagree, each case and the choice made are recorded (Front
  end, "Where mmc and the manual disagree"); mmc's undocumented forms that
  programs rely on are accepted.
- **Operational semantics.** merkc gives the strict sequential semantics
  (reference manual, "Semantics"), and only it. Mode analysis reorders a
  conjunction minimally: it runs the first conjunct that is mode-correct,
  then the first of the rest that is now mode-correct, and so on. Function
  calls are strict, depth-first and left to right, and so are
  disjunctions. The default is fully strict: no call is removed because it
  cannot succeed or nothing uses its outputs, and no loop is removed because
  it would not end. Procedures carry no `mustprogress`, so LLVM may not
  remove one either (`CodeGen/strict-infinite-loops.m`). mmc's default is
  the strict commutative semantics, which may reorder conjunctions and
  disjunctions; on every test of `Conformance/semantics/` it gave the
  strict sequential answers. So there is nothing for options like mmc's
  `--no-reorder-conj` to turn off. OpenMP directives on loops are
  promises that keep this sequential meaning. Processes are concurrent,
  outside it, as each one's own goals keep it (Language extensions).
- **Left out for now:** tabling, fact tables, trailing and solver types,
  though the front end checks their pragmas, solver types and the `any`
  inst, and reports each as not yet implemented. Partially
  instantiated data comes back only as open types (below). The debugger,
  the deep profiler, the Java and C# back ends and binary compatibility
  with Melbourne Mercury are tools, not the language, and are left out too
  (Overview and goals, non-goals).
- **No grades.** One build serves every program: garbage collection,
  processes and parallelism are not compile-time variants of the language
  (Driver, "No grades").
- **The standard library** is reimplemented from the library reference
  manual (Standard library, compatibility and testing).

### The extensions, by how far they leave Mercury

Each extension that changes the syntax is behind an option, without which a
file reads exactly as mmc reads it. The extensions fall into three tiers:

| Tier | Extension | Relation to Mercury | Section |
|---|---|---|---|
| **Annotations** | OpenMP directives, `%$omp` comment lines before a goal | mmc ignores them. The sequential meaning is the specification, and each OpenMP test also runs without `-fopenmp` against the same output | Parallel loop annotations; Target regions |
| **Library** | The `process` module: `mailbox(M)`, `spawn`, `send`, `receive` with selectors and timeouts, monitors, request and reply, places and nodes; `array.unsafe_noinit` | Ordinary Mercury interfaces. With stub bodies, `process` passes mmc 22.01.9's type, mode and determinism checks | Processes and mailboxes |
| **New syntax and rules** | Loops, `( Iterators do Body )` (`-fdo-loops`); the `receive` goal (`-freceive-goal`); process declarations, `:- process Kind(Types) receives Types [on gpu]` (`-fprocess-declarations`); the sendability rule; the check of code that runs on a GPU; open types | Real changes. A loop and a process declaration mean their expansion into ordinary predicates, which mmc accepts when written by hand; the rules are checks mmc does not make | Loops; Processes and mailboxes; Sendability; Target regions; Open terms |

**OpenMP directives.** A directive is a promise, as in OpenMP and as
Mercury's own `promise_*` goals are: the iterations of a loop are
independent and write disjoint elements of a threaded array, and a
reduction's operator is associative. The compiler checks what it can see: a
loop's body is `det`, pure, threads no `io` and allocates nothing, or the
directive is an error, never a silent sequential fallback. Supported so far:
- `parallel do`, with `schedule`, `reduction` and `collapse`; `atomic`
  updates and captures of array elements;
- `target` and `target teams distribute parallel do`, with `device`,
  `num_teams`, `thread_limit` and `map`, including array sections; the map
  types come from the variables' modes, so a `map` clause is only needed to
  override them;
- `target data`, keeping arrays on the device across the target regions of
  a goal;
- `teams distribute` and `teams distribute parallel do` inside a GPU
  process, with `dyn_groupprivate` (OpenMP 6.1) for group-private arrays,
  where they run across the process's worker teams instead of starting a
  kernel.

**Loops** are Schimpf's logical loops from ECLiPSe (ICLP 2002), with the
iterators `for`, `foreach`, `fromto` and `count`. A loop means its
translation into a pair of recursive predicates, typed in the clause around
it, whose modes and determinism are inferred as for any predicate without
declarations. So the extension adds no semantics of its own, and no proof
obligations: the tests check that mmc accepts the translations, written by
hand, with the same signatures. A loop is also where a loop directive
attaches.

**Processes.** A process kind is a predicate run as a process, with its own
heap, receiving from its own typed mailboxes. Its declaration is its
contract: what it is spawned with and what it receives. `on gpu` makes it a
kind that can run on a GPU, and `spawn(Place, Kind(Args), Mailbox, !IO)`
starts it at `host` or `gpu(N)`. Send never blocks and deep-copies the
message; receive is selective, takes the oldest matching message across the
mailboxes of a selector, as Erlang's does, and returns `message(R)` or
`timeout`. Processes on different nodes find each other through a
registry, and on different GPUs of a node send to each other directly
(for now behind `MERK_GPU_PEER=1` between GPUs joined by a GPU fabric, and
`MERK_GPU_PCIE_PEER=1`, an experiment, between those joined only by PCIe;
docs/INPROGRESS.md, Direct sends between the GPUs of a node).

### What the extensions add to the type system

- **Typed mailboxes.** A `mailbox(M)` accepts messages of one protocol type
  `M`, a discriminated union. An unknown message is impossible by typing,
  and a receive loop declared `det` must handle every constructor, or the
  switch on the message is a compile error.
- **Generic processes.** A router forwards payloads of any type in an
  existential envelope, `some [T] envelope(mailbox(T), T)`: the sender and
  the receiver know `T`, the router only that the two halves match, and
  sending the payload elsewhere is a type error (Generic processes and
  dispatchers).
- **Sendability.** A value may be sent unless its identity matters: the
  `io` state, stores and mutable references, and foreign types without a
  copy hook. The compiler infers it per type, as Rust infers `Send`, and a
  `mailbox(M)` can only be made where `M` is sendable, so a polymorphic or
  existential send needs no constraint of its own (Sendability).
- **Code that runs on a GPU.** What a GPU kind or a target region reaches
  is checked: every value and message is flat (scalars, enumerations,
  mailboxes, non-recursive records of flat fields, and whole arrays and
  strings), the code is monomorphic after specialization, with no generic
  unification or unknown closure call left, and it makes no heap value but
  arrays. A violation names the value and its type. So a GPU process needs
  no collector, and a message between GPUs is a flat copy (Distribution
  and wire format, GPU processes; Target regions).
- **Open types,** built behind `-fopen-types`, on the host only (Language
  extensions, "Open terms as built"). `open(T)` has `T`'s constructors, but
  any argument may be an unbound variable, with Mercury's existing `any`
  inst and full unification; only code that uses it pays. `closed(T)`
  comes with it.

Not part of the type system, though they look like it: flat records and
flat unions are representations that the compiler chooses, by value with no
cell, and no program sees them except through speed (Lowering and code
generation, "Type representation").

### An example

A kind that runs on a GPU, squaring an array across its worker teams, and a
main that spawns it on the host or the GPU (`test/CodeGen/process-loops-unreached.m`
has the whole program; built with `-fopenmp -fdo-loops -fprocess-declarations`):

```mercury
:- process squares(mailbox(int)) receives int on gpu.

squares(Reply, Self, !IO) :-
    receive(Self, any, infinity, R, !IO),
    ( if R = message(N) then
        array.init(N, 0, A0),
        square_all(N, A0, A),
        send(Reply, array.lookup(A, N - 1), !IO)
    else
        true
    ).

:- pred square_all(int::in, array(int)::array_di, array(int)::array_uo) is det.
square_all(N, !A) :-
    %$omp teams distribute parallel do
    ( for(I, 0, N - 1), fromto(!.A, A1, A2, !:A) do
        array.unsafe_set(I, I * I, A1, A2)
    ).

main(!IO) :-
    io.command_line_arguments(Args, !IO),
    Place = ( if Args = ["host"] then host else gpu(0) ),
    new_mailbox(Reply, !IO),
    spawn(Place, squares(Reply), Squares, !IO),
    send(Squares, 1000, !IO),
    receive(Reply, any, after(60000), R, !IO),
    ( if R = message(Last) then
        io.format("last square: %d\n", [i(Last)], !IO)
    else
        io.write_string("no answer\n", !IO)
    ).
```

The same source runs with the kind on the host or on the GPU. Without the
directive the loop runs sequentially in the process; on the GPU it runs
across the teams of the persistent kernel that holds the process, and the
array, unique, is updated in place.

## Clean-room rules: what we use from Melbourne Mercury

Our compiler and runtime are written without reading Melbourne Mercury's source code. Its compiler is GPL-2, and not reading it is what lets our code use Apache 2.0 with the LLVM exception. The rule covers every directory of source code in the repository, including the LGPL-2 runtime and library. Nothing in this design may depend on how Melbourne implements something, only on what its documents say and on what its compiler produces when we run it. The code mmc generates from our own programs is output, not source, and may be read.

**Allowed**

| Material | Use | Used in this document for |
| --- | --- | --- |
| `LIMITATIONS.md` | Read | What Melbourne does not support, such as definite aliasing |
| Reference manual, on mercurylang.org or as the Texinfo source in `doc/` | Read; it is the language definition | Syntax, types, modes and insts, determinism, solver types, `any`, negated contexts |
| User's guide | Read | Grades such as `.tr` and `.par`; options such as `--optimize-constructor-last-call` |
| Library reference manual, as published | Read for the behaviour of library predicates | Standard library |
| `README.md`, `NEWS.md`, `RELEASE_NOTES`, `BUGS`, `LICENSE`, `COPYING`, `COPYING.LIB`, and `Documentation/` (old release notes and platform READMEs) | Read | Licence terms; what changed in each release |
| Developer notes in `compiler/notes/` | Read for background only, skipping any quoted code | Nothing so far |
| Papers and theses, on mercurylang.org and in the literature | Read, skipping any quoted compiler code | The type system, mode analysis, compilation model, compile-time GC, parallel Mercury |
| Mailing-list posts | Read, skipping any patch or code excerpt from the compiler, runtime or library | Benchmark reports (E6) |
| Commit metadata: dates, authors, messages and changed file names | Counted and classified, with no diffs or file contents | Project activity (E4) |
| mmc as a black box | Built with `configure` and `make`, run on our own programs, its messages read | All experiments; differential tests |
| C that mmc generates from our own programs | Read exactly as mmc writes it | Term representation, nondeterminism, last-call-modulo-constructors (E2, E4) |
| mmc's dumps of its internal form of our own programs, from `--dump-hlds` (user's guide, "Debugging") | Read exactly as mmc writes them, for our programs only | Switch detection, common subexpression elimination and the determinism of goals (pass 5), compared by `utils/type-oracle/compare-switches.py` |

**Not read**

| Material | Licence | Rule |
| --- | --- | --- |
| `compiler/` source | GPL-2 | Never read |
| `runtime/` source, including the headers that generated C includes | LGPL-2 | Never read. Runtime macros seen in generated C are understood from the documents and from behaviour. Generated C is never preprocessed, because that would paste the headers in |
| `library/` source | LGPL-2 | Never read; the library reference manual takes its place |
| Files mmc derives from the library: installed `.int`, `.int2`, `.int3`, `.opt` and `.trans_opt` files, and the C generated for the library | LGPL-2 | Not read. They are copies or translations of library source; mmc reads them, we do not |
| All other code: `tests/`, `extras/`, `benchmarks/`, `samples/`, `tools/`, `trace/`, `browser/`, `mdbcomp/`, `deep_profiler/`, `profiler/`, `scripts/`, `java/` and the rest | GPL-2 or LGPL-2 | Never read. Our test suite is written from the reference manual |
| `boehm_gc/` | Its own licence | Not needed; our runtime does not use Boehm |

**Working rules**

- History statistics come from `git log --no-renames --format=…` or `--name-only`, on a clone made with `--filter=blob:none` and no checkout. Options that need file contents, such as `--stat`, `--numstat`, `-p` and rename detection, make git fetch the files, and are not used.
- Contributors record whether they have read Melbourne's compiler, runtime or standard library source code. Anyone who has does not write compiler, runtime or standard library code for this project without counsel's agreement.

## Reuse from LLVM and Flang

LLVM and Flang are licensed, like this project, under Apache 2.0 with the LLVM exception, so their code may be used and, unlike Melbourne Mercury's, read freely (Clean-room rules). This section records what is reused and how, so that it stays traceable.

**Depend on, don't copy.** Upstream libraries we link anyway, which get fixes for free:

| Library | Used for |
| --- | --- |
| LLVM Support: `ConvertUTF.h` (`convertUTF8Sequence`, `ConvertCodePointToUTF8`, `isLegalUTF8String`, `getNumBytesForUTF8`) | UTF-8 decoding, validation and encoding in strings, quoted names, character literals and comments |
| LLVM Support: `Unicode.h` (`columnWidthUTF8`, `isPrintable`) | Caret positions in diagnostics on lines with multi-byte characters |
| LLVM Support: `BumpPtrAllocator` | The `ASTContext` arena and the term reader's per-item arena |
| `llvm/Frontend/OpenMP`: `OMP.td`, the generated `llvm::omp::isAllowedClauseForDirective`, and `OMPDescriptors.h` | OpenMP directive and clause kinds shared with Clang and Flang; which clauses and modifiers each directive and clause allows, by OpenMP version. This replaces Flang's own clause checks |
| MLIR OpenMP dialect: `OpenMPClauseOperands.h` | Clause operand structures used to build `omp.parallel`, `omp.wsloop` and `omp.loop_nest` for a parallel loop |
| MLIR and its upstream dialects, LLVM code generation | Everything below `merk` (MLIR dialects; Lowering and code generation) |
| LLVM Option: `OptTable`, with options written in TableGen | The driver and `-fc1` command lines (Driver) |
| LLVM TargetParser, Target and Passes: `Triple`, host detection, `TargetMachine`, `PassBuilder` | Targets and CPUs, and the `-O` pipelines |
| `clang`, `clang-linker-wrapper` and `llvm-offload-binary`, run as programs, not linked | Linking, and packaging and linking device code for offloading (Driver, Linking and offloading) |

**Copy and adapt.** Language-neutral Flang infrastructure that is not available as a library:

| Upstream file (llvm-project) | Gives us | Status |
| --- | --- | --- |
| `flang/include/flang/Common/indirection.h` | An owning pointer for recursive variant types in the parse tree | Copied |
| `flang/include/flang/Common/visit.h` | `common::visit`, which compiles faster than `std::visit` | Copied |
| `flang/include/flang/Common/idioms.h` | Boilerplate for parse-tree classes | Copied |
| `flang/include/flang/Common/enum-class.h` | `ENUM_CLASS`, enums that know their names; needed by `idioms.h` | Copied |
| `flang/include/flang/Common/interval.h`, `flang/include/flang/Common/reference.h` | Half-open intervals, for provenance ranges; a non-null, assignable reference | Copied |
| `flang/include/flang/Parser/char-block.h`, `flang/lib/Parser/char-block.cpp` | Ranges of characters within a source file | Copied |
| `flang/include/flang/Parser/source.h`, `flang/lib/Parser/source.cpp` | `SourceFile`: a file's bytes, line starts and line number directives. Changed to keep the bytes exactly as read | Adapted |
| `flang/include/flang/Parser/provenance.h`, `flang/lib/Parser/provenance.cpp` | Provenances and `AllSources`, which maps them to files, lines and columns (Front end, Source manager). Reduced to source files and compiler insertions; the cooked-source maps are left out | Adapted |
| `flang/include/flang/Parser/message.h`, `flang/lib/Parser/message.cpp` | Diagnostics located by `CharBlock` or provenance, with attached notes and contexts. Fortran's language-feature warnings and the merged "expected" texts of Flang's character-level parser are left out | Adapted |
| `flang/include/flang/Common/reference-counted.h`, `flang/include/flang/Common/restorer.h` | Reference counting for attached messages; scoped restoration of a variable, for message contexts | Copied |
| `flang/include/flang/Parser/parse-tree-visitor.h` | The generic `walk` over parse-tree types | Planned |
| `flang/include/flang/Parser/openmp-utils.h` and `flang/lib/Parser/openmp-utils.cpp`: the `descriptor` namespace, `addr_if` and `WithSource` only, about 70 lines | Version-aware queries over LLVM's OpenMP descriptors: the clauses allowed on a directive, as its own clauses plus those of its clause sets; the modifiers allowed on a clause; and the OpenMP versions in which a clause is allowed on a directive. They give directive checking messages such as "allowed only from OpenMP 5.0". `WithSource` pairs a value with its source range | Planned |
| `flang/include/flang/Support/OpenMP-utils.h` and `flang/lib/Support/OpenMP-utils.cpp` | `EntryBlockArgs` and `genEntryBlock`, which create the entry block of an `omp` operation's region with block arguments for clause-defined values such as reductions and private copies. About 100 lines, depending only on MLIR and LLVM ADT, so it is language-neutral | Planned |
| `flang/include/flang/Utils/OpenMP.h` (`createMapInfoOp` only) | Building `omp.map.info` for `map` clauses. Its other helpers depend on Flang's FIR dialect | Deferred, until device offloading |

**Imitate the design, write our own.** Their structure carries over, but their content is Fortran:

| Upstream file | Why not copied |
| --- | --- |
| `flang/include/flang/Parser/characters.h` and `flang/lib/Parser/characters.cpp` | Mostly Fortran: case folding, Fortran token characters, Latin-1. The escapes differ from Mercury's, which need `\a`, hex and octal escapes closed by a backslash, `\u` and `\U` escapes up to `\U0010FFFF`, and deletion of a backslash before a newline. UTF-8 comes from LLVM Support instead. We keep the shape: constexpr predicates that do not depend on `<cctype>`, and a decoder returning a code point and the bytes consumed. |
| `flang/lib/Parser/prescan.h` | Fixed form, `INCLUDE` and preprocessing are Fortran's. Merkurius has no prescanner: Mercury's directives depend on token context, so the lexer handles them (Front end, Source manager) |
| `flang/lib/Parser/basic-parsers.h` | Its combinators read characters and tokens; ours match term shapes (Front end, Converter), though they compose the same way |
| `flang/lib/Parser/unparse.cpp` | Fortran's printing rules; our unparser has exact, canonical and fully parenthesized modes |
| `flang/include/flang/Parser/openmp-utils.h`, everything except the `descriptor` helpers | It works on Fortran's OpenMP parse-tree nodes: object designators, common blocks, iteration through `BLOCK` and `DO` constructs to find a loop nest, `allocate`, and combiner expressions. Our directive nodes are much smaller, and the associated goal is found by the converter |
| `flang/include/flang/Semantics/openmp-utils.h` | Semantic checks tied to Fortran symbols and scopes; clause validity comes from `OMP.td` instead |
| `flang/lib/Lower/OpenMP/Utils.h` | Lowering helpers tied to Fortran's parse tree, symbols and FIR; how it organizes clause processing is still a useful model for lowering parallel loops |
| `flang/tools/flang-driver/driver.cpp` and `fc1_main.cpp` | Built on Clang's driver library in its Flang mode, which a project outside llvm-project cannot extend. We keep the shape: one binary that hands off to `-fc1` |
| `flang/include/flang/Frontend/` and `flang/lib/FrontendTool/` | Tied to Fortran's options and actions, and uses Clang's `DiagnosticsEngine`. We keep `CompilerInvocation`, `CompilerInstance`, the layered `FrontendAction` classes and the `.def` option lists (Driver) |
| `clang/lib/Driver/ToolChains/Flang.cpp` (`Flang::addOffloadOptions`) | Part of Clang's driver library; it is the recipe for the offload job sequence |
| ClangIR's target records: `cir.triple` and the DLTI spec on the module (`clang/lib/CIR/CodeGen/CIRGenModule.cpp`, `CIRDataLayoutSpec.cpp`), read back by `createLowerModule` (`clang/lib/CIR/Dialect/Transforms/TargetLowering/LowerModule.cpp`) | It rebuilds Clang's `TargetInfo`, from Clang's Basic library, which we do not link. We keep the shape: a module records its target, so that it lowers alone (Lowering and code generation, "Target information") |
| Flang's `CompilerInstance::setUpTargetMachine` and `fir::support::setMLIRDataLayout` | Tied to Flang's options and FIR. We make the `TargetMachine` and the DLTI spec the same way |
| The Toy tutorial's `toy.func` (`mlir/examples/toy`) | A tutorial; `merk.proc` is defined the same way, with `FunctionOpInterface` and its parser and printer |

**Rules for copied code**

- Keep the LLVM licence header in every copied file.
- Add a line naming the original path and the llvm-project commit it came from, and stating that the file was modified. Apache 2.0 requires modified files to say so.
- List every copied file with its upstream commit and local path in `THIRD_PARTY.md`, and move its status here from Planned to Copied, then Adapted, so upstream fixes can be diffed in later.
- Prefer depending on an LLVM library to copying from it.

This is an engineering position, not legal advice.

## Coding conventions

Code follows Flang's style, formatted by the repository's `.clang-format`, with these rules of our own.

**Functions, not named local lambdas.** A function's body should read without the implementations of helpers in the middle of it, and a helper should say what it uses. A named local lambda does neither: what it captures is state it imports, much as a global is, and it cannot be used anywhere else, which also hides helpers that do the same job.

- **A static function** if it needs no generator or checker state, and a member function if it does. Names have Flang's leading capital.
- **What it uses is a parameter.** `failed_` and the like stay members, since they are the class's own state already.
- **A lambda stays as an argument** to a higher-order function, such as `llvm::all_of`, written at the call. One that would be named only to be passed on is written at the call too, or is a function if it is long.
- **No short wrapper** where the call it wraps reads as well: a lambda for `IntegerConstant(i64, value, loc)` is that call.
- **A struct for a long list.** A helper that uses many of its caller's locals takes them in a struct the caller fills in, as `ParallelLoop` in MLIRGen, or is a member of a small class that holds them, as `LineWriter` and `TriviaParser` in the canonical unparser, rather than a dozen parameters. Elsewhere, plain parameters.
- **A recursive walk** that remembers what it has visited is an overload that takes the memo table, called by the public function with an empty one, as `ReplaceLeaves` and `ForEachLeaf` in `types.cpp`.

All of `lib` and `runtime` was converted to these rules (finished 2026-11-06), one file at a time and in stages within a file: 267 named lambdas. One is left, in `Parser/message.cpp`: that file is Flang's, whose `Message::Emit` has the same `emitAttachment` lambda, and it stays close to Flang's so that the two can be compared. The unit tests' few are left unless they get in the way. Once they were functions, two pairs of walks over a type turned out to be the same walk for different leaves, and each pair became one.

**A refactoring changes nothing else.** A change that restructures code changes no behaviour and makes no other cleanups, and it is checked so:

- The tests, and the same `merk` and LLVM IR before and after for every program of `test/CodeGen`, with and without OpenMP.
- For a checker, also the errors and the debug dumps of every program of `test/CodeGen` and `test/Semantics`, which the IR does not show: the parse tree, the resolved names, the semantic form, the nonlocals, the types, the polymorphism, the modes, the determinism, and the unparsed source.
- Then the sweeps, generated programs against mmc, and the term fuzzer, for a group of such changes rather than each one.

The only difference the lambda conversion made: a braced list is evaluated in order and function arguments need not be, so `array.bounds` moved a constant ahead of a size it does not depend on.

**Temporary code is marked.** A stand-in that a later step replaces carries a comment `Temporary (chunk N step M, docs/INPROGRESS.md):` saying what replaces it, so that it can be found when that step comes.

## Experiments

Measurements made on 2026-10-26 and 2026-10-27 set four expectations. Deterministic Mercury already runs at C speed; allocation is the main gap, at 3.5× C on naive reverse; an OpenMP pragma on generated code ran 2× faster on 2 cores; and in a C model, open terms cost about 1.2× in the code that uses them and nothing elsewhere. Nothing was measured beyond 2 cores, and nothing yet on our own compiler. E7, a C model of heap cell layouts made on 2026-11-04 on another machine, decided that cells stay headerless.

**Environment:** a 2-vCPU cloud VM (Intel Xeon at 2.80 GHz, Linux x86-64). gcc 13.3.0 at `-O2`. Melbourne Mercury 22.01.9 built with configure and make from the source distribution, which is not otherwise used (Clean-room rules), with only the `hlc.gc` library grade, at default optimization. SWI-Prolog 9.0.4 run with `-O`, and CPython 3.13.17 without its JIT. Times are wall-clock, including process start.

### E1. Sequential speed against C, SWI-Prolog and Python

Each benchmark uses the same algorithm in all four languages. All four print identical results.

| Benchmark | Size | What it stresses | Result |
| --- | --- | --- | --- |
| fib | fib(40), naive recursion | Calls, integer arithmetic | 102334155 |
| nrev | Naive reverse of a 400-element list, 3001 rounds | Allocation: about 240 million cons cells | head 400 |
| queens | 12-queens, all solutions, by backtracking over lists | Nondeterminism in Mercury and Prolog | 14200 |
| floats | 5,000,000 values × 50 dependent multiply-adds | A floating-point loop | 1.2499372516e+13 |

&#91;embedded content: measured 2026-10-26 · 2-vCPU VM · best of 3 runs · seconds in the chart's rows\]

A first run at one fifth to one tenth of these sizes (best of 5) gave the same ratios to within 0.1×. In C, nrev uses a bump-pointer arena, the best case for C. The Python and Prolog programs deliberately follow the same algorithms, for example linked lists made of tuples in Python, so they measure implementation speed rather than idiomatic code.

### E2. OpenMP pragma on mmc's generated C

The benchmark maps 200 dependent multiply-adds over 2,000,000 floats in a tail-recursive Mercury loop. mmc compiled the loop to `while (MR_TRUE) { … continue; }` with the threaded array copied through temporaries. That loop was rewritten by hand as a canonical `for` loop under `#pragma omp parallel for schedule(static)` and compiled with `gcc -fopenmp`.

| Binary | Time, 3 runs | Checksum |
| --- | --- | --- |
| mmc's generated C, unchanged | 0.99–1.01 s | 1.999599040e+12 |
| Patched, `OMP_NUM_THREADS=1` | 0.98–1.04 s | Identical |
| Patched, `OMP_NUM_THREADS=2` | 0.53–0.57 s | Identical |

- The loop body never allocates. Boehm's allocation counter, read just before and just after the same loop, showed 0 bytes for 2,000,000 elements (`allocprobe.m`), so the non-thread-safe Boehm heap was not used inside the parallel region.
- `array.unsafe_set` updates in place and returns the same pointer, so ignoring the chain of array versions needed no extra work.
- With `--intermodule-optimization`, mmc specialized `int.fold_up` into a local loop that calls the body directly, with array accesses inlined as `Array->elements[Index]`. That is the shape loop formation needs (Optimizations section).

### E3. Allocation and memory

Bytes allocated by the Boehm collector for 1,000,000 `int`s, measured with `GC_get_total_bytes`:

| Operation | Bytes per element |
| --- | --- |
| Build a list directly | 16 |
| Build a cord by `snoc` or by `cons` | 48 |
| `cord.list` of that cord | 48 |

- Boehm's smallest allocation on 64-bit is 16 bytes, so a one-word cell costs as much as a cons cell.
- For nrev, a 1 GB initial heap changed nothing (3.33 s against 3.34 s), and the collector's statistics showed almost no live data. The gap to C is the cost of each free-list allocation and sweep, not the number of collections.
- Consequence: the design bets on bump-pointer nursery allocation. A header word per cell would grow a list cell from 16 to 24 bytes; E7 measured it, and the cells stay headerless.

### E4. Code generation and checking observations

| Experiment | Finding | Used in |
| --- | --- | --- |
| One value of each kind of type, compiled, with the generated C inspected | Constants are integers, functor cells have no header, wrappers vanish, small enums are packed, ground terms are static | Lowering: type representation |
| A nondet `pick` and `pair_sum` in three grades | Low-level C uses nondet frames with a `redoip` slot; high-level C uses continuations; heap marks appear only without GC; trail tickets only in `.tr` grades | Lowering: nondeterminism |
| `double_all`, with and without `--optimize-constructor-last-call` | Off by default; with it, the cell is allocated first and its open field's address passed down | Lowering: last-call-modulo-constructors |
| A Prolog difference list, translated literally | Rejected: free-free unification is a mode error | Semantic analysis: mode analysis |
| Difference-list clauses with the tail as an input, and a DCG | Accepted; the compiler reorders the body and builds the list back to front | Semantic analysis: mode analysis |
| Actor API sketch and counter client | Pass type, mode and determinism checks; deleting the `stop` case is a determinism error | Language extensions |
| Polymorphic predicates, a type class and a `type_spec` pragma (`poly.m`) | One C function per predicate, with a hidden type-info argument per type variable and elements passed as one word each, `MR_Box` being only the word's C type; a `list(float)` costs 16 bytes per element, no more than a `list(int)`, so nothing is allocated for a float; type classes are passed as dictionaries; `type_spec` adds a copy that takes `int` and compares with `X == Y` instead of generic unify | Language extensions: generic processes |
| A generic router with an existential envelope (`router.m`, `routed.m`) | Passes type, mode and determinism checks; sending the hidden payload to a `mailbox(int)`, or wrapping a string for a `mailbox(int)`, is a type error; the envelope cell holds the type info, the destination and the payload | Language extensions: generic processes |
| Melbourne commit metadata (no file contents) | 3,991 commits in 5 years, about 99% by 3 people; LLDS `.par` grades disabled on 2026-03-26 | Risks; why parallelism is a gap |

### E5. Open-term representations (C model)

No compiler for open terms exists yet, so this experiment models in C the code each representation would produce, compiled with `gcc -O2`. Allocation is a bump pointer into an arena that is reset each round, like a nursery. Each variant builds a list of 1,000,000 ints with an open tail, closes the tail, and sums the list, 200 times. Times are the median of three runs, each the best of five, and all variants print the same checksum except the static-box row, explained below.

| Variant | Time | Words per element | Relative |
| --- | --- | --- | --- |
| Ground `list(int)`, built back to front | 0.607 s | 2 | 1.00× |
| Option 1: open layout, ints boxed | 0.714 s | 3 | 1.18× |
| Option 1, small ints from a static box table | 0.623 s | 2 | 1.03× |
| Option 2: small ints tagged | 0.617 s | 2 | 1.02× |
| Option 3: header bitmap, raw ints | 0.826 s | 3 | 1.36× |
| Ground `list(int)`, built front to back by destination passing | 0.975 s | 2 | 1.00×, baseline for the next two rows |
| Option 1, front to back through a hole bound at every step | 2.219 s | 4 | 2.28× |
| The same, with a trail entry per binding | 2.285 s | 4 | 2.34× |

- The ground rows are the same code under every option, because no option changes the ordinary layout. That is the cost rule's main requirement, and it holds by construction.
- Option 1's cost is the box: one more word per int and about 18% more time. Static boxes for small values remove nearly all of it, and so does option 2. The static-box row stores `i mod 1024` so that every box comes from the table, which is its best case.
- Building through a hole costs 2.3× the ground front-to-back build. Each step allocates a variable cell and a box, and the reader dereferences every tail. Trailing every binding added 3%, within the run-to-run spread of about 10%: the variables are the expensive part, not the trail.
- In this model a list is slower to read when it was built front to back, however it was built (0.975 s against 0.607 s for the same ground list), because the traversal starts at the cells written longest ago, which have left the cache. That is why the last two rows are compared with the front-to-back ground build.
- The program is a model, not our compiler; the ratios carry over, not the times. Source: `openrepn.c`.

### E7. Heap cell layouts (C model)

Measured on 2026-11-04, on another machine than E1 to E5: an AMD Ryzen Threadripper PRO 5965WX (32 KiB L1d and 512 KiB L2 per core, 32 MiB L3 per 8 cores), one pinned core, the build's clang at `-O2 -march=native`, medians of 5 runs. A C model of three layouts, each with 3-bit primary tags and bump allocation with a limit check, runs nrev at E1's sizes, monomorphic and polymorphic, and builds, sums and copies, as a minor collection would, lists, binary trees and lists of pairs from 1,000 to 16 million elements, so that the working set passes through every cache level. The program, its script and the full results are in `experiments/layout`; the decision is under Runtime system, "Memory management".

| | A: headerless | B: header word | C: pages of one shape |
| --- | --- | --- | --- |
| Bytes per list, tree, pair-list element | 16, 24, 32 | 24, 32, 48 | 16, 24, 32 |
| nrev, ns per cell, monomorphic | 1.95 | 2.17 (+11%) | 2.03 (+4%) |
| nrev, polymorphic | 1.97 | 2.31 (+17%) | 2.68 (+36%) |
| Summing, data in the caches | 1.22–1.60 ns per element | 0 to +21% | 0 to +12% |
| Summing, data beyond L3: list, tree, pair list | 1.25, 5.04, 1.82 | +16%, +50%, +45% | +1%, +4%, −22% |
| Building beyond L3 | 5.7–11.7 | +25% to +50% | −6% to +8% |

- B costs what its size predicts once the data leaves a cache, and little inside the caches.
- C keeps A's size, and its segregation can beat A: a list's spine apart from its elements packs 4 cons cells to a cache line. But polymorphic code chooses the shape, and so the bump pointer, at run time, and each heap needs a page for every shape it uses: 32.8 bytes per list element at 1,000 elements.
- The order of cells after a copy is the copier's, not the layout's: after a breadth-first copy, summing the 16M-node tree took 1.55 ns per node, against 6.09 after a depth-first one.
- Not modelled: real roots and stack maps, write barriers, our own code generation, and `send`'s copy, which must not overwrite the sender's cells.

### E6. Expectations for the design

- **Deterministic code:** match C. mmc already does, through gcc.
- **Allocation-heavy code:** mmc with Boehm is 3.5× C on nrev, which sets the bar. A nursery allocator should do better; that is unmeasured.
- **Parallel loops:** near-linear scaling for allocation-free bodies. Measured: 2× on 2 cores. Scaling beyond 2 cores is unmeasured.
- **Search code:** queens at 1.4× C with real backtracking, about 29× faster than SWI-Prolog.
- **Cords:** about 3× the memory of the list they hold, while the cord is kept alive.
- **Open terms:** about 1.2× ground speed for `int`-heavy open data under option 1, and nearly 1.0× with static boxes or tagged small ints. Building through holes costs about 2.3× the ground equivalent. Ground code pays nothing.

Published data points agree. Ralph Becket's port of the SPEC95 LZW compressor to Mercury ran 30–50% slower than C ([2001](https://lists.mercurylang.org/archives/users/2001-April/000898.html)). Fabrice Nicol's 2021 N-queens timings put Mercury between two naive C++ programs and about 2.5× faster than GNU Prolog ([mercury-reviews](https://lists.mercurylang.org/archives/reviews/2021-January/021741.html)).

## Architecture

The compiler is a straight pipeline of seven stages, and only the front end reads other modules, through interface files. All Mercury-specific checking happens before MLIR is generated.

&#91;embedded content: compiler pipeline · 7 stages, interface files and runtime\]

Semantic analysis writes each module's interface file, which the front end reads when compiling modules that import it; the runtime library joins only at link time.

## Front end

The front end turns source text into the program's AST, which has two parts: a parse tree that records the program exactly as written, and a semantic form that desugars each clause into a few goal kinds. Its structure follows Flang's front end more than Clang's. Source files are read unchanged; the parse tree's types mirror the grammar one to one and are immutable once built; a generic walker traverses them; and an unparser prints them back as source. Semantic results attach to the semantic form, which points back into the parse tree, much as Flang keeps symbols and typed expressions beside its parse tree. There is no lowering IR between the AST and MLIR (Semantic analysis). All behaviour follows the 22.01 reference manual.

Flang is licensed, like this project, under Apache 2.0 with the LLVM exception, so its design, and its code with attribution, may be reused. The clean-room rule covers Melbourne Mercury only (Clean-room rules).

| Stage | Input | Output |
| --- | --- | --- |
| Source manager | Source files | Each file's bytes, unchanged, with a provenance for every byte and for the end of the file |
| Lexer | One file's bytes | Tokens, with comments kept as trivia, one `directive` token per OpenMP directive, and line number directives recorded |
| Term reader | The tokens of one item | One term tree per item, in a per-item arena |
| Converter | One term | Parse-tree nodes, built by combinators over term shapes |
| Desugaring and quantification | Parse-tree clauses | The semantic form of each clause |
| Module loader | `import_module` and `use_module` | Imported declarations, as parse-tree declaration nodes |

### Source manager

- **Files are read unchanged.** Each file's bytes are kept exactly as read: carriage returns stay, since Mercury treats them as whitespace, and no final newline is added. A UTF-8 byte order mark is recognized and kept out of the text the lexer reads. Printing the text back therefore gives the file, byte for byte.
- **Provenance,** as in Flang's `AllSources`. Every byte of every source file, and every piece of text the compiler inserts, has a provenance: an offset into an unmaterialized concatenation of them all. Each file also has one provenance for its end, so that an error at the end of a file, even an empty one, has a location. A `CharBlock` points into a file's text, and `AllSources` maps between the two. Diagnostics and MLIR locations (`FileLineColLoc`) go through it to report the file, line and column. Line number directives and `pragma source_file` are recorded per file, from the line they apply to. The lexer records a directive with the file name of the line before it; a `source_file` pragma, applied as its item converts, names the file of the lines after it, numbered on from the pragma, and of the directives after it, until another pragma (reference manual, "Source file name"; `Parser/source-file.m`; until 2026-11-24 the pragma was parsed and ignored).
- **No prescanner.** Flang rewrites its input into a cooked stream first, because Fortran's directive lines, continuation lines and `#` lines can be found line by line. Mercury's cannot. Strings may contain raw newlines ("String literals may also contain embedded newlines", reference manual, Tokens), so a line inside a string can begin with `%$omp`; the same holds inside `/* … */` comments and quoted names. Line number directives "may occur anywhere a token may occur". And `0'"` is a character code, not the start of a string. Finding directives therefore needs most of the lexer, so the lexer finds them (below), and nothing rewrites the text.

### Lexer

- **Which manual.** The lexical rules are the 22.01 reference manual's (Tokens). Where 22.01 says nothing, the current manual's Syntax chapter fills the gap, because it describes what 22.01 already accepts: comments (2.4), graphic names and `;` as a name (2.7), the backquote token (2.9), and "letters" and "digits" meaning Basic Latin ones (2.2). Where the manual and mmc 22.01.9 disagree, mmc is followed, so that test programs compile with both; experiments with mmc settled the cases below. Other changes in the current manual are not adopted (Standard library, compatibility and testing, "Language version").
- **Implementation.** Hand-written, working on one source file's bytes with one character of lookahead. A token records its kind, the trivia before it and its spelling, as character ranges in the file; values are computed from the spelling by the term reader.
- **Token kinds** are those of the reference manual: names (alphanumeric, graphic such as `-->`, and quoted), variables, integers (with base prefixes, `0'c` character codes, underscores and size suffixes such as `7i8` and `42u32`), floats, strings with escapes, the backquote, `open`, `open_ct`, `close`, list and curly brackets, `|`, `,`, `end`, `eof`, and implementation-defined literals such as `$file`, `$line` and `$pred`.
- **Whitespace decides two tokens.** A `(` with no whitespace before it is `open_ct`, which makes `f(X)` a compound term, while `- (X)` is the prefix operator `-` applied to a parenthesized term. A `.` followed by whitespace, a `%` comment or end of file is the `end` token; any other `.` is the module-qualification operator. A graphic name continues through `/*`, as in mmc, so `+/*` and `./*` are each one name, and mmc reports `1 +/* c */ 2` as a syntax error at `+/*`.
- **Comments,** `%` to end of line and `/* … */`, are not tokens. A block comment ends at the first `*/`, so block comments do not nest, as mmc confirms. Each token records its exact spelling and the whitespace and comments before it, and the `eof` token holds whatever follows the last token. Printing every token's trivia and spelling in order reproduces the file byte for byte (Unparser and round-trip tests). This holds for directives too, because their continuation lines are joined only in the directive token's sub-tokens, never in the text.
- **The OpenMP sentinel.** When OpenMP is enabled (`-fopenmp`), a `%` comment that is the first non-blank text of its line, and that begins `%$omp` followed by whitespace, is a directive. Any whitespace but a newline counts as blank, including a form feed, so a sentinel is recognized whatever the indentation. Each following line whose first non-blank text is `%$omp&` continues it. The directive becomes one `directive` token holding its own sub-tokens, lexed with the normal rules. Without `-fopenmp`, these lines stay comments. A `%$omp` inside a string, quoted name or block comment is never seen, because the lexer is already inside that token.
- **Line number directives.** `#` followed by a positive integer and a newline, wherever a token may occur, sets the number of the next line (reference manual, Tokens). The lexer records it in the source file's line table and keeps the directive as trivia, so round trips still reproduce it. A carriage return before the newline is accepted, so files with CRLF line endings work.
- **Reserved:** lines beginning `%$` and a space, for conditional compilation like Fortran's `!$` lines, meaning code compiled only when OpenMP is enabled. They are not in the first version.

### Term reader

- **Output.** The reader reads one item, from its first token to the `end` token, into a term tree (`include/merkurius/Parser/term.h`). There is one node kind per way of writing a term: variables, integers, floats, strings, names, implementation-defined literals such as `$line`, compound terms (written `f(Args)` or with a prefix or infix operator), backquoted operators, list and tuple terms, higher-order applications (`Term(Args)`), parenthesized terms, and directive-annotated terms. Notation is kept for the exact unparser; the meaning is given by a canonical printer, in which lists are `'[|]'(H, T)`, tuples `'{}'(Args)`, a higher-order term `''(Term, Args…)` as the manual specifies, and parentheses vanish, so two terms mean the same when they print the same (round-trip test 4). Each node records its first and last token. Nodes live in an arena that is reset after each item is converted.
- **Variables** are numbered per item through a table from names to numbers. Each `_` is a fresh variable, and singleton warnings follow the manual's rules for names beginning with `_`.
- **Precedence climbing, hand-written** (`lib/Parser/term-reader.cpp`). `Parse(minPriority)` reads a primary term, then extends it with infix operators whose priority is at least `minPriority` (no builtin operator is postfix). An `x` argument must have a strictly higher priority than its operator, and a `y` argument a higher or equal one. Arguments of compound terms and list elements are read at the item priority, 300, with `,` as a separator rather than an operator, so `p(int::in, X)` needs no parentheses although `::` (325) binds less tightly than `,` (500). Inside parentheses `,` is an operator again. As in mmc, a tuple's contents are a single term in which `,` is an operator, and the elements are the operands of its top-level commas, looking through parentheses: `{a :- b, c}` has one element and `{a, (b, c)}` three. Nesting is limited to 10000 levels, counting brackets, arguments and operands, so `a, b, c` is three; a deeper item is an error, and `merkc -fc1` runs on a 64 MB stack so that the limit, not the stack, is what stops it. Flang writes Fortran's expression levels as a chain of combinators, one per level; Mercury's table has many more levels, so a table-driven reader is simpler and faster here.
- **Prefix operators.** A name that is a prefix operator is applied as one when the next token can begin a term; otherwise it is an ordinary name, so `-` alone is a name and `- X` is an operator term. The `fxy` operators, such as `some`, `trace`, `try` and `require_complete_switch`, take two arguments, as in `some [X] Goal`. A name immediately followed by `open_ct` is always a compound term, operator or not.
- **Operators as constants.** An operator used as a constant must be parenthesized or begin an argument, element, parenthesized term or item, and there be followed by a token that ends it, by `,` as an operator, or, for an operator with no prefix form, by an infix operator: `f(+)`, `X = (:)`, `- , a` and `; -> a` are terms, while `X = ':'`, `a = ; + b` and `- = a` are errors. The manual's examples show the first rule; mmc showed the rest.
- **Signs.** As in mmc, `-` before a number is the number's sign, whether `-` is quoted or not and whatever trivia separates them, so `- 1` is the integer `-1` and `- 1 ^ 2` is `(-1) ^ 2`; `-(1)` and `- (1)` are `'-'(1)`. An unsigned literal has no sign, so `-1u` is `'-'(1u)`, a negated zero is zero, and a negative number cannot be applied to arguments.
- **Higher-order terms and backquotes.** As in mmc, any primary term followed by `open_ct` is a higher-order term, `1(X)` and `"s"(X)` included, except that `[](X)` and `{}(X)` are the compound terms `'[]'(X)` and `'{}'(X)`. Backquoted operators are infix at priority 1380; a backquote is an operator only when `Name`, `Module.Name` or `Variable` and a closing backquote follow it, and where a term begins it is otherwise the name `` '`' ``.
- **The operator table** is data compiled into the front end. Its operators are 22.01's, numbered as in the current manual, where a higher priority binds more tightly. The current numbering is 1500 minus 22.01's, so the two describe the same parses; the current one is used because it is what Mercury programmers now read. The table, `lib/Parser/operators.def`, was generated from the 22.01 manual's table; all 131 of its rows have exactly the current manual's priority under that rule, and the current manual adds only `<<u` and `>>u`.
- **Literal values** are computed by the reader: escapes and doubled quotes are replaced in names and strings, and integers are read with arbitrary precision. As in mmc, the reader does not check that an integer fits its type; the converter reports `128i8` or `2^64`, through `IntegerTerm::InRange`. A float too large for a double is infinity, which mmc accepts.
- **Recovery.** On a syntax error the reader reports the token it expected and skips to the next `end` token, so one bad item does not hide errors in later ones. A language server uses the same recovery. This is a deliberate difference from mmc after a lexical error: mmc ends the item at the bad token and starts a new one after it, so `x = 1.5_ .` gives it two errors where we give one.

### Converter: combinators over terms

The converter is a small parser-combinator library in the spirit of Flang's, whose primitives match the shapes of terms instead of sequences of tokens:

- `functor("then", A, B)` matches a compound term with that functor and arity, and applies `A` and `B` to its arguments.
- `name`, `variable`, `literal`, `listOf(P)` and `anyOf(P1, P2, …)` match the obvious shapes.
- `construct<T>(…)` builds a parse-tree node of type `T` from the results and records the term's first and last token on it.
- `withValue(v, P)` records which alternative matched, as in `withValue(Section::Interface, functor("interface"))`, and `expect("a module name", P)` names a rule in error messages.
- `commaListOf(P)` reads the operands of `,` terms, as in `:- import_module io, list`; as in mmc, both operands may be lists, so `(a, b), c` has three elements.
- **Commitment, not backtracking** (`include/merkurius/Parser/term-combinators.h`). Each rule has a test on the term's shape, its top functor and arity, and a conversion that runs only on a term that passes it. Once a rule applies, every error below it is reported there, so a message always comes from the rule that applies and nothing is converted twice. Parentheses do not change a term's meaning, so every rule sees the term inside them.

A rule then reads like the manual's definition. In this example, `if C then T else E` is the term `else(if(then(C, T)), E)`:

```cpp
constexpr auto ifThenElse =
    sourced(construct<IfThenElse>(
        functor("else", functor("if", functor("then", goal, goal)), goal)));
```

- **One rule set per category:** items, goals, DCG goals, data-terms, types, insts and modes, each following its chapter of the manual. Declarations are in `lib/Parser/convert.cpp`, clauses, goals and data-terms in `lib/Parser/convert-goals.cpp`, and pragmas in `lib/Parser/convert-pragmas.cpp`. The rules they share are in `lib/Parser/convert-rules.h`. `anyOf` tries its alternatives' shape tests in order, which is enough for the declarations. Nearly every goal and special data-term is known by its top functor and arity, and any other term is a call or a functor term. So each of these categories is one function that tests the functor in turn. If profiling shows that this costs too much, the function can dispatch through a table.
- **Recursive categories,** types, insts and modes, are small classes declared before the rules that use them and defined after, because a `constexpr` rule cannot contain itself. `appliedName(P)` reads a possibly qualified name with its arguments, so `list.list(int)`, which is the term `'.'(list, list(int))`, is the name `list.list` applied to `int`.
- **Predicate, function and mode declarations** are read through their layers, outermost first: `all [Vs]`, `some [Vs]`, `<= Constraints`, `=> Constraints`, `impure` or `semipure`, then `pred`, `func` or `mode`, then `is Det`, `` `with_inst` ``, `` `with_type` `` (or `: Type`), and for a function `= Result`. mmc accepts the layers in this order only. `=>` binds less tightly than `<=`, which is why the manual's example of both is parenthesized. `<= c(T) is det` makes `c(T) is det` the constraint, as it does in mmc. The converter reports a declaration where some but not all of the arguments have modes, as mmc does. In a mode position a name is a mode, so `int::bound(a ; b)` is the mode `bound` applied to an inst, which mmc too reports as an undefined inst `;`/2.
- **Type, inst and mode definitions.** A discriminated union's constructors are the operands of its `;` terms, and `where` binds more tightly than `;`, so its attributes are taken from the last constructor. A constructor in braces is taken as written, so `{ int ; int }` is the constructor `;`/2 (reference manual, "Discriminated unions"). `Inst ---> Functors` is read as `bound(Functors)`. As in mmc, the function symbols of a bound inst may be numbers and strings, and the parameters of a definition must be distinct variables. Also as in mmc, an inst may be named `[]`, as the library's `exception` module's is. List syntax in a bound inst is term syntax: `[I]` is `[I | []]`, whose tail is the inst named `[]`. A longer list would need an inst named `'[|]'`, and is an error. Integer literals are checked against their type here, where they become `Literal` nodes, since the reader accepts one of any size.
- **Type classes.** A typeclass declaration's methods are converted by the same rules as `pred`, `func` and `mode` declarations, since a method is one of those without `:-`. Its constraints are superclasses and functional dependencies, `(A, B -> C)`, whose variables must be the class's parameters, as mmc requires. An instance's methods are `pred(Name/Arity) is Implementation` or clauses; the clauses are converted with the clauses of items. Without `where [...]` either declaration is abstract.
- **Clauses, goals and data-terms** are kept as written. DCG rules, state variables (`!X`, `!.X`, `!:X`), record syntax and `call`/`apply` are expanded later, by the transformations the manual defines over these forms. A clause is a `FactOrRule`, for a predicate or, with `Head = Result`, a function, or a `DcgRule` with a DCG goal for its body. Head arguments may carry modes, as in `f(X::in) = (Y::out)`. A DCG lambda's last two arguments are modes, as in `pred(X::in, in, out) is det --> G`, and are kept as its `dcgModes`. As in mmc, in `pred(!.S::in, !:S::out) is det --> G` the two are read as modes named `'::'`, which semantic analysis will report as undefined, as mmc does. As in mmc, either all of them have modes or none do. A function's head, in a clause or a `func` or `mode` declaration, may be written in field access syntax (reference manual, "User-supplied field access function declarations"). The converter gives it the function's own name and arguments: `T ^ f(A) = V` is `f(A, T) = V`, and `(T ^ f(A) := V) = R` is `'f :='(A, T, V) = R`. As in mmc, the field must be a name or a compound term, so the clause `X ^ Y = Z` defines `'^'/2`. The manual's mode declaration example `in ^ in = out` is, by this rule and in mmc, a mode for a function named `in`. Conjunctions and disjunctions are flattened through parentheses, and `C -> T ; E` within a disjunction is an if-then-else. These cases follow mmc's reading:
  - **Calls.** Any other non-variable goal is a call, including `` X `p` Y `` and a tuple, which calls `'{}'`. `try [] G` without `then` calls `try/2`.
  - **Errors.**
    - `->` without `;`, and `if ... then` without `else`.
    - The DCG-only forms `=(T)`, `:=(T)`, `T =^ F` and `^ F := T` in an ordinary goal, and `T ^ F := V` unless `T` is a state variable `!S`, which makes it a goal that updates the state variable's field (reference manual, "State variables").
    - `X = Y` and `X := Y` in a DCG body.
    - A `try` goal without `then`.
    - Trace and try parameters that are not of their documented forms, with a state variable for `io(!S)`.
    - Malformed lambda heads, such as `pred(X) :- G` without a determinism.
  - **Lambdas.** `pred(...)` or `func(...)` that is neither a lambda nor malformed is an ordinary functor.
  - **Left to semantic analysis.** mmc reports a goal construct used as a data-term, such as `X = (a, b)`, during type checking, so here it stays a `FunctorData`.
  - **Data-terms.** The special data-terms are their own nodes: conditional expressions, `@`, field selection and update, lambdas, `: Type`, `` `with_type` `` or `with_type(Term, Type)`, and `coerce`.
  - **DCG goals.** `{ G1, G2 }`, which the reader reads as a tuple, holds the conjunction of the goals. `&` is a DCG parallel conjunction, which mmc accepts. `if C then T` without an else has `[]` as its else, as in mmc (see the register); `C -> T` without `;` is an error.
  - **OpenMP.** A goal with a `%$omp` directive is an `OmpGoal` (OpenMP directives). A directive anywhere else draws a warning and is ignored.
  - **Atomic goals.** The reference manual lists `atomic` only as an operator, so `atomic [Params] G` follows what mmc 22.01.9 accepts: `outer` and `inner` are required, each `!S` or a pair `S0, S`, with an optional `vars([Vars])`, and none may be repeated. `G1 or_else G2` is an operator of goals only at the top of the goal, where the alternatives become a list; elsewhere it is a call, as in mmc.
- **Pragmas.** The pragma's name decides the forms of its arguments.
  - **Node kinds:**
    - one node kind per family;
    - `PredPragma` for the ten whose one argument names predicates or functions (`inline`, `promise_pure`, `terminates`, and so on);
    - `TablingPragma` for `memo`, `loop_check` and `minimal_model`;
    - one node each for the foreign language interface's pragmas.
  - **How predicates are named:** `p/1`, `pred(p/1)` or `func(f/1)`. A mode is named `p(in, out)` or `f(in) = out`; `type_spec`, the tabling pragmas, `obsolete_proc` and `foreign_export` take this form.
  - **Foreign code** is kept as uninterpreted text with its source range, or as an `include_file` path. The language is a `ForeignLanguage`: `"C"`, `"C#"` or `"Java"`, or the names `c`, `csharp` and `java`.
  - **Errors** follow the ones mmc reports while reading a pragma:
    - an unknown pragma name;
    - the wrong number of arguments;
    - attributes that are not in the manual's lists;
    - conflicting `foreign_proc` attributes, such as `may_call_merkurius` with `will_not_call_merkurius` (repeating one attribute is allowed, as in mmc). mmc's names, `may_call_mercury`, `will_not_call_mercury` and `can_pass_as_mercury_type`, are read as ours, so that Mercury code compiles;
    - a tabling or `foreign_export_enum` attribute given twice;
    - `disable_warning_if_ignored` outside `memo`;
    - `foreign_proc` arguments that are not `Var::Mode`, or a variable that appears more than once;
    - `where` on anything but `foreign_type`.
  - **mmc's undocumented forms.** The `size_limit` tabling attribute and the hidden-argument form of `specified` are accepted.
  - **Not yet implemented:** `require_tail_recursion`, `mode_check_clauses` and `oisu`. mmc accepts these, but the reference manual does not describe them.
- **Module directives, promises and solver types.**
  - `initialise` and `finalise`, also spelled `initialize` and `finalize`, name a predicate as `Name/Arity` only. As in mmc, `pred(p/2)` is an error.
  - **`mutable`** takes four or five arguments: the name, the type, the initial value as a data-term, the inst, and an optional list of attributes. As in mmc, these are errors:
    - an unknown attribute or a repeated one;
    - two foreign names for the same language;
    - the conflicting pairs `trailed` and `untrailed`, `constant` and `attach_to_io_state`, `constant` and `trailed`, `thread_local` and `trailed`, and `thread_local` and `constant` (the last one is from the manual).
  - **Promises.** `promise Goal` is a `PromiseDecl`. `all [Vars] promise_exclusive Disjunction` is a `PromiseDisjunctionDecl`, and so are the same forms with `promise_exhaustive` and `promise_exclusive_exhaustive`. The quantifier must be `all`, and the goal must be a disjunction.
  - **Solver types.** `solver type t` is an `AbstractTypeDecl` with `solver` set. `solver type t where ...` is a `SolverTypeDefn`, whose attributes must come in the manual's order. As in mmc, only `representation` is required, although the manual also requires `constraint_store`. A constraint store is one `mutable` or a list of them. Constructors and `==` are errors. Name resolution declares the type, and reports, as mmc does:
    - a definition in the interface, which may only declare it abstractly;
    - an abstract declaration and a definition that disagree on whether it is a solver type, a `foreign_type` included, at the declaration;
    - a second definition, solver or not.

    Type checking reports an abstract solver type with no definition, as for any type, and checks the equality and comparison predicates as a discriminated union type's. Not yet implemented: the four representation functions, whose names are reported as such; the constraint store's mutables, as mutables are; and the code generation of solver values (2026-11-24, before which a definition was ignored).
- **Trace conditions** are typed. At compile time a condition is `flag("Name")`, `tracelevel(shallow)` or `tracelevel(deep)`, or `grade(Test)`; at run time it is `env("Name")`. Either kind may be combined with `and`, `or` and `not`. The grade tests are the manual's, plus `rbmm`, which mmc also accepts. As in mmc, `compile_time`, `run_time` and `io` may each be given only once.
- **Names** are `SymName` nodes: a name and its module qualifiers, from `'.'(Qualifier, Name)` or from `__` within a name (reference manual, "The module system"), so `a.b__c` is `a.b.c`. A name that begins or ends with `__` is not split.
- **Errors.** A term that matches nothing is reported with the forms expected in its context and the start of its source, as in "expected a module name, but found '"string"'". An item with an error is left out of the tree, and conversion continues with the next item. Forms the converter does not handle yet, namely three pragmas, are reported as not yet implemented.
- **Items** convert one at a time: the reader's terms for an item live in an arena that is reset once it is converted, and the strings the parse tree keeps are copied into the parse tree's own arena. An item with a lexical error is not converted.
- **Kept small.** Rules are `constexpr` objects built from a few templates. Heavy template parsers are known for slow builds and high compiler memory, so the library stays minimal and nodes are allocated in an arena rather than moved around as values.

### Parse tree

- **Types mirror the grammar.** There is one C++ type per construct of the reference manual: each declaration kind, each goal form (`IfThenElse`, `Disjunction`, `SomeGoal`, `TraceGoal`, …), each data-term form (`FunctorTerm`, `FieldAccess`, `Lambda`, `StateVarRef`, …), and the type, inst and mode languages. A category with alternatives is a `std::variant` of its forms, so `std::visit` over it is checked for exhaustiveness, much as a `det` switch is.
- **Immutable.** Nodes are created once by the converter in the `ASTContext` arena and never change. The only fields filled later are annotation slots on names, as Flang's `parser::Name` carries a symbol pointer.
- **Generic walker.** `Walk(node, visitor)` visits every node, calling the visitor's `Pre` and `Post` for the node types it has them for, so a pass handles only the node types it cares about. Each node lists its fields once, in a `ForEachField` member, and the walker and the dump are written over that, so a new node type needs nothing else.
- **Unparser.** It prints a parse tree back as Mercury source, either exactly as written or in a canonical layout (Unparser and round-trip tests). Every node records its first and last token, literals keep their spelling beside their value, and parentheses, list notation and operator notation are recorded as written, so nothing needed to print the source back is lost.
- **Debug dumps.** Options print the parse tree and the semantic form, as Flang's do.

### Unparser and round-trip tests

The unparser is the first component to build, together with the source manager, lexer, term reader and converter it tests. Its round-trip tests then guard every later change to them. It has these modes:

- **Exact** (`-fdebug-unparse-exact`, `lib/Parser/unparse.cpp`). Prints the parse tree using the tokens it recorded, so every spelling, parenthesis, comment and space comes from the tree and the output equals the input, byte for byte. It is one generic walker over `ForEachField`: each node prints the tokens of its range, passing its children's subranges to them and printing the tokens between them itself. Every token is printed whatever the tree, so the output alone would prove nothing. What the walker checks is where the value is. It reports, as internal errors:
  - a node whose tokens are not within its parent's;
  - a node whose tokens overlap those of a node before it;
  - a variable or literal token that a node prints itself, but that none of its fields holds. A variable needs a string field equal to its name. A literal needs a number or string field, or, for a string such as `"C"`, an enum field such as a `ForeignLanguage`. Names and punctuation are a node's own syntax and are not checked.

  The last check catches a converter that drops part of a goal or an argument, if the dropped part has a variable or a literal. The tokens between items are checked only when no item was left out for an error. The first checks found that every `SymName` held the whole term it was read from, arguments included. A name's tokens are now its qualifiers and its functor's token, or the opening bracket of `{}` and `[|]`. For a qualified infix operator, as in `m.(X + Y)`, they are the qualifiers alone.
- **Minimal layout** (`-fdebug-unparse-exact-minimal-layout`). The exact mode without comments or line number directives, and with each token's layout reduced to one newline if it had one, one space if it had other layout, and nothing if it had none. It stood in for the canonical mode in test 4 before that mode existed, and remains a debugging aid.
- **Canonical** (`-fdebug-unparse-no-sema`, `lib/Parser/unparse-canonical.cpp`). Prints the same tree in a standard layout. This mode is the formatter. The tree does not record literal spellings, quoting or parentheses, so the printer takes each token's spelling from the tokens the tree recorded, and decides only the layout between tokens, from the tree:
  - four-space indentation, and one goal per line in a clause body, a disjunct or the branch of an if-then-else;
  - if-then-else, `else if` chains, `C -> T ; E` and disjunctions laid out as in the reference manual, and constructors aligned under `--->`;
  - a goal in parentheses on lines of its own when it is the goal of a scope, such as `trace` or `promise_pure`;
  - spaces around infix operators, except `::` and the `/` of `Name/Arity`;
  - line breaking by a Wadler-style pretty-printer, within 79 columns where possible: a bracketed list that does not fit puts each element on a line of its own;
  - at most one blank line between items, and none within an item.

  The layout cannot change how the text lexes:
  - nothing goes between a term and an open_ct, or after a `.` name;
  - an open keeps the layout before it;
  - two tokens whose spellings would run together, such as two graphic names, are kept apart;
  - within a name, variable or literal, such as `io.write`, `!.X` or `-1`, and after a graphic prefix operator, the layout is the source's.

  Comments keep their text, and stay attached to their token. A comment on the same line as the token before it stays at the end of that line; a comment on a line of its own precedes its token, at its indentation. Line number directives are dropped. An item that was left out for an error is printed as written.
- **Fully parenthesized** (`-fdebug-unparse-parenthesized-no-sema`). The canonical layout with every data-term, goal, type, inst and mode that is written as an operator term in parentheses. It shows how the reader grouped each operator, and test 4 checks it too.

Tests, run on every file of every corpus:

1. **Lexer round trip.** Printing every token's trivia and spelling gives back the file, byte for byte.
2. **Exact round trip.** Parsing a file and unparsing it exactly gives back the file, byte for byte, and the unparser reports nothing. `utils/round-trip/round-trip.py` runs this test and tests 3 and 4 on the test files that convert without errors (`test/Parser/unparse/round_trip.test`). The fuzz target runs them on every input that converts without errors, and this test on the rest too (`test/Parser/fuzz_corpus.test`). `test/Parser/unparse/canonical.test` checks the canonical layout of a module laid out carelessly against the expected one.
3. **Canonical fixed point.** Parse the file and unparse it canonically, giving C1; parse C1 and unparse it canonically, giving C2. C1 and C2 must be identical.
4. **Meaning preserved.** The parse trees of the file, of C1 and of its fully parenthesized form must be equal once locations and trivia are removed. Test 3 alone would pass a printer that consistently dropped something; this test catches it. The trees are compared through `-fdebug-dump-parse-tree-no-sema`, which prints neither. Writing the tests found that the converter read `t ---> a ; b where ...` as one constructor named `;`, because `where` binds less tightly than `;`.
5. **Against mmc's term parser.** A term oracle (`utils/term-oracle/term_oracle.m`) reads items with the Mercury library's term parser, through its documented interface, and prints them in our canonical notation; `compare-terms.py` requires it to agree with `merkc -fc1 -fdebug-dump-terms`, item by item. The lit tests under `test/Parser/oracle` run it on hand-written cases, on every pair of builtin operators (about 16000 items), and on random items from a grammar of the surface syntax, when mmc is found (`MMC`, or the `PATH`). Every rule above marked "as in mmc" came from a difference it found. Such a difference is a fact about mmc, settled by running it, never by reading its source.
6. **Against mmc's printer: not run.** Tests 1 to 4 compare our parser with itself, so a parser that is consistently wrong about an operator's priority would pass them all. The plan was to compare our parse of a file with our parse of mmc's `--convert-to-mercury` output, which parenthesizes every operator term. That output is too far from a reprint of the source to compare:
   - it expands DCG rules;
   - it renames `_` to `V_1`;
   - it module-qualifies field names;
   - it splits declarations and imports;
   - it even prints invalid syntax for some trace goals.

   Test 5 already catches what test 6 was for: it compares our reader with Mercury's own term parser, item by item, on every pair of builtin operators among other cases.
7. **Fuzzing.** `tools/merkurius-term-fuzzer` checks, for any input, that the lexer, reader, converter and desugaring do not crash, that the tokens unparse to the input, that tests 2 to 4 hold, with and without `-fopenmp`, and that each item's canonical term reads back as itself; `utils/fuzz/run-term-fuzzer.sh` runs it under libFuzzer with the address and undefined behavior sanitizers. Inputs that once failed go in `test/Parser/Inputs/fuzz`, and a lit test replays them and every Mercury file in the tests.

   **Running the fuzzer.** `utils/fuzz/run-term-fuzzer.sh [SECONDS] [JOBS]` builds the target with the build tree's clang and runs two fuzzers, one after the other, each for `SECONDS` (default 300) in `JOBS` processes (default 40), after it has loaded its corpus: first one of inputs up to 4 KB, then one of large inputs, up to 64 KB, with a corpus of their own. A run takes about 12 minutes.
   - **Building:** the script writes a ninja file, so the sources compile in parallel and only those that changed are recompiled: about 45 seconds from scratch, a few seconds after a typical change.
   - **Fork mode:** the fuzzer runs with libFuzzer's `-fork`, in which one parent process keeps the corpus and starts short fuzzing jobs. An input is added to the corpus only when it covers a new feature. Earlier runs used `-jobs`, where every process added its inputs to the shared corpus and replayed all of them at startup; the corpus grew to over 250,000 files, and replaying it took most of each run.
   - **Distilling:** features are many more than edges, so even in fork mode a corpus grows with every run, and loading it, which runs every input once in a single process before fuzzing starts, grew with it: by November 2026 the small corpus had 17,716 files and took 12 minutes to load, and the large one, 15,660 files and 195 MB, took over half an hour. Distilling them then kept 12,089 and 11,818 files, 49 MB and 131 MB, so loading is about a third faster: most of a corpus covers features no smaller set does. `utils/fuzz/distill-term-corpus.sh` keeps, with libFuzzer's `-merge=1`, a smallest set of inputs that covers all that a corpus covers. `run-term-fuzzer.sh` runs it before fuzzing, and it distills a corpus that has doubled since it was last distilled (`GROWTH`, default 2), keeping the corpus it replaces as `corpus.prev` until the next time; `--force` distills both at once.
     - *Rejected: distilling on every run.* Distilling runs every input once, as loading does, so it would add a load to every run for little gain; doubling bounds the load to about twice the distilled corpus.
     - *Rejected: capping the corpus size.* Dropping inputs by age or size would lose coverage that distilling keeps.
   - **Loading in parallel:** upstream libFuzzer, in fork mode, runs every input of the corpus once in one process before it starts a job, so that the parent knows every feature the corpus covers; even distilled, that took 8 minutes for the small corpus and 23 for the large one. Our libFuzzer (`compiler-rt/lib/fuzzer`, a local change marked "Merkurius (local, not upstream)") deals the inputs, by size, out to `-fork_load_jobs` processes, by default one per hardware thread, each with a merge control file of its own, and makes one greedy pass over all they recorded: each records the features new to it, so together they record every feature. The small corpus then loads in 46 s and the large in 97 s, held up by its slowest input, of 42 s. `run-term-fuzzer.sh` rebuilds the runtime with the runtimes' ninja and relinks the fuzzer when it changes.
   - **One fuzzer at a time:** measured on 2026-11-06, each configuration once, from the same distilled corpora, with 600 s of fuzzing for each fuzzer on 24 cores of 2 threads:

     | Configuration | Wall time | Load small / large | New features small / large |
     | --- | --- | --- | --- |
     | Upstream, 32 and 8 jobs at once | 33 min | 480 s / 1,363 s | 588 / 360 |
     | Parallel load, 32 and 8 jobs at once | 15 min | 60 s / 299 s | 478 / 226 |
     | Parallel load, 40 jobs, then 40 | 22.5 min | 46 s / 97 s | 366 / 1,155 |

     The large fuzzer gains the most from having every core: with 40 jobs it ran 2.8 times the inputs it ran with 8, and passed the first configuration's 360 new features in about 200 s. The small fuzzer gains nothing from 40 jobs over 32, since 8 more share the cores; its counts vary more from run to run than between these configurations. So the fuzzers run one at a time, for 300 s each.
     - *Rejected: `-keep_seed=1`.* It skips the load, but then the parent knows none of the corpus's features: a job's new inputs are almost all candidates, the parent merges them one job at a time, and it starts no new job meanwhile. With 32 and 8 jobs at once it ran about half the inputs, found 225 and 205 new features, and grew the small corpus from 12,089 to 18,940 inputs, of which 94 covered anything new.
     - *Rejected: two fuzzers at once.* While the large fuzzer loaded, in one process, the small one had the machine; once loading is fast, they share it, and the large one, with a fifth of the jobs, finds the least.
   - **Where:** the fuzzer, corpus, log and crash files are in `build-merk/fuzz/term`. Each run first copies every `.m` file in `test/` and `utils/` into the corpus.
   - **Reading the results:** the run's output is in `fuzz.log`. Its last `#N:` line gives the number of inputs run and the coverage, and it ends `INFO: exiting: 0` for a clean run. A failing check prints a line starting `merkurius-term-fuzzer:` and stops the run, which then exits with status 77, and the input that failed is saved in `artifacts/`, which should stay empty.
   - **Checking the run is fresh:** `fuzz.log` must be newer than the build. A build that fails leaves the previous run's log in place, so a run that silently did not start can look like a clean one.

**Corpora:** the reference manual's examples, our own test programs, and generated programs. Melbourne's library and test sources are not used, because nobody may read them to diagnose a failure (Clean-room rules).

### Semantic form

The semantic form is the desugared body of each clause, built from a small set of node kinds. Mode analysis and MLIR generation work only on these:

| Node | Meaning |
| --- | --- |
| `Conj`, `ParConj` | Conjunction, parallel conjunction |
| `Disj` | Disjunction |
| `IfThenElse`, `Not` | If-then-else, negation |
| `Unify` | `X = Y`, or `X = f(Y1, …, Yn)` with exactly one functor, including a closure built from a lambda |
| `Call`, `HOCall` | Call to a named predicate, call of a closure |
| `Scope` | One goal wrapped in a quantifier, `promise_*`, `require_*`, `trace`, a purity annotation or an OpenMP directive; or a `try` goal's expansion and the goal inside it (Try goals, below) |
| `Atomic` | An `atomic` goal: the outer state's versions before and after it, and each `or_else` alternative with its inner state's first and last versions |

Each node points back to the parse-tree node it came from, and diagnostics use that pointer, so an error found in the semantic form is reported at the construct the programmer wrote. Together, the parse tree and the semantic form are the AST.

Desugaring builds the semantic form in this order:

1. State variables (`!X`, `!.X`, `!:X`) become numbered variables, following the manual's scoping rules.
2. DCG rules become clauses with two extra arguments.
3. Field access and update become calls to the field functions; function applications and unification expressions become unifications with fresh variables.
4. Lambdas become closure constructions, with their captured variables made explicit.
5. `:- mutable` and `:- process` declarations become ordinary predicates, added as implicit declarations (Language extensions).
6. Bodies are put in superhomogeneous form: each unification holds at most one functor, nested functors become chains of unifications through fresh variables, and head arguments become distinct variables unified in the body.
7. Quantification computes each goal's nonlocal variables by the manual's implicit quantification rules, and renames apart variables that are local to different branches.

An instance's method clauses are desugared in the same way, into the form's method clauses, apart from the module's clauses, and a method defined by name becomes the clause that calls its implementation (see "Type classes" under type checking).

Desugaring also numbers the goals and unifications of each semantic form densely, once. Semantic analysis indexes its per-procedure tables by these numbers.

**Implementation** (`lib/Semantics`, `semantic-form.h` and `desugar.cpp`). Each clause is desugared on its own, in one pass over its parse tree:

- **Variables** are numbered densely per clause in a table of `VarInfo`s: program variables by name, each `_` as an anonymous variable of its own, and the fresh variables desugaring makes. Goals refer to variables by number.
- **Heads.** An argument that is a variable not already in the head stays as it is. Any other argument, or a repeated variable, becomes a fresh head variable, unified with the argument at the start of the body. A function's result is the last head variable.
- **Data-terms** are flattened into unifications with at most one functor. The dump quotes a name that is not a plain identifier, as Mercury does, so the character `'0'` and the integer `0` differ. A functor is a name, which type checking resolves to a constructor or a function, `[|]`, `[]`, a tuple, a literal, an implementation-defined literal such as `$line`, or `coerce`. Nested functors become chains through fresh variables, listed outermost first, as written. `X @ Y` unifies both sides with one variable, and `Term : Type` records a type qualification against the variable that holds `Term`.
- **Higher-order calls.** `P(X)`, unqualified `call(P, X)`, `Y = F(X)` and unqualified `Y = apply(F, X)` are `HOCall`s; a function's result is its last argument.
- **Goals.** `true` is the empty conjunction and `fail` the empty disjunction. A sequential conjunction absorbs the conjunctions inside it; a parallel one keeps its conjuncts. Following the manual's state variable rules, `G1 => G2` is `not (G1, not G2)`, `G1 <= G2` is `G2 => G1`, `G1 <=> G2` is both, and `all Vs G` is `not some Vs not G`; `X \= Y` is `not X = Y`. As in mmc, the negation of a negation is the goal inside, and the negation of a conjunction of negations is the disjunction of their goals, so `\+ (\+ A, \+ B)` is `(A ; B)` and `all [X] (A => B)` is `not some [X] (A, not B)`; the goal may then bind variables used after it, which the manual's `if Goal then fail else true` does not (see the register). The numbers of the dropped negations are left unused. `event p(...)` is a call marked as an event.
- **Scopes** keep their parse-tree goal, which holds their parameters, such as a trace goal's conditions or an OpenMP directive.
- **State variables** are threaded through the clause as it is desugared. This gives the result of the manual's `transform_goal` and `transform_clause` without their chains of `X1 = X2`. Each state variable in scope has a current version, numbered from 0 within the clause and printed as `S!0`, `S!1`, ….
  - **Calls.** In a call's arguments `!X` is `!.X, !:X`. An atomic goal that names `!:X` makes the next version, which is current after it; its `!.X` is the version before.
  - **Branches.** The arms of a disjunction or if-then-else that leave a state variable at different versions each end by unifying theirs with a new one. An if-then-else's condition updates are seen in its then part only, and a negation's updates are not seen after it.
  - **Scopes.** The head's `!X`, `!.X` and `!:X` bring it into scope for the clause. Its first version is the head's `!.X`, and its last becomes the head's `!:X`, with a unification only when the body leaves it at a version already in the head. `some [!X]` and a trace goal's `io(!X)` and `state(M, !X)` bring a new one into scope inside the goal, hiding any of the same name, with a warning, as in mmc, though the manual says nothing about it ("the new state variable !X shadows the one outside"); a lambda expression's head does not warn (`desugar/state-var-shadowing.m`). For a trace goal, its first and last versions are the scope's variables.
  - **Errors,** as mmc reports them: a state variable not in scope, `!X` as a side of a unification, `!X` anywhere but a call's or head's argument (mmc reads `f(!X)` as the functor `!` applied to `X`), `!X` as a function's result, and `!.X` or `!:X` among a quantifier's variables. Reading `!.X` before `X` has a value is a warning, as in mmc.
- **Lambda expressions** become the functor of a unification, `F = pred(X::in, Y::out) is det`, with the body desugared like a clause's, under it. The head's arguments become distinct variables, unified at the start of the body when they are not, and each keeps the mode it was written with. The variables in the arguments are local to the lambda (reference manual, "Lambda expressions"), so the dump prints such a variable with its number, as `X$2`, when the clause has another `X`. Variables of the result and the body that are not in the arguments may be shared with the clause; quantification decides which.
  - **State variables.** The state variables in scope outside a lambda may only be read in it, as `!.X`. `!:X`, or `!X` as an argument, is an error, as in mmc ("cannot use !:S here due to the surrounding lambda expression"). The head's `!.X` and `!:X` name state variables of the lambda's own, which hide those outside, as does `some [!X]` in its body. `!X` cannot be a lambda's argument, since a lambda has no syntax for the modes of its two parts.
  - **DCG lambdas.** `pred(X::in, in, out) is det --> G` has the DCG transformation applied to `G`, and its last two arguments, whose modes are the head's last two, are the first and last versions of the DCG argument.
- **Conditional expressions** follow mmc: `X = (if C then T else E)` is the goal `if C then X = T else X = E`, with state variables threaded as in that goal, so an update in `C` is seen in `T` and merged after the expression. The manual allows only `!.X` in a conditional expression; see "Where mmc and the manual disagree". Within a term, the expression is a fresh variable that the if-then-else binds.
- **Field access** follows the manual's transformation ("Record syntax"). `T ^ f(A) ^ g` is `g(f(A, T))`, as a chain of unifications with field access functions. `T ^ f(A) := V` is `'f :='(A, T, V)`. With more fields, `T0 ^ f ^ Rest := V` is `Old = f(T0)`, then `New` is `Old ^ Rest := V`, and the result is `'f :='(T0, New)`. The update function's name is the field's with ` :=` added, keeping its module qualifiers. `!S ^ Fields := V` is `!:S = !.S ^ Fields := V`. The DCG goal `T =^ Fields` is `T = V_in ^ Fields`, which leaves the DCG argument as it is, and `^ Fields := T` is `V_out = V_in ^ Fields := T`. Type checking later resolves each name to a field access function, generated or written by hand, or to another function.
- **DCG rules** thread their two implicit arguments as the versions of a hidden state variable, named `dcg`, which no Mercury variable can be, since a variable's name starts with a capital letter or `_`. This gives the result of the manual's DCG-transform: `Head --> Body` is `Head(V_in, V_out) :- Body`, with `V_in` and `V_out` the first and last versions. `[T1, T2]` is `V_in = [T1, T2 | V_out]`, `[]` and `{ G }` leave the version as it is, `=(T)` is `T = V_in`, `:=(T)` is `V_out = T`, and a call, a higher-order call, `call(P, …)` or a variable gets the two arguments appended. Disjunctions, if-then-elses, negations and quantifiers follow the rules for state variables.
- **Back pointers.** Each node records the tokens of the parse-tree node it came from, which is what diagnostics need; scopes also point to their parse-tree goal.
- **`try` goals** (reference manual, "Exception handling") keep their structure, since an exception is not a failure. The goal's updates of state variables are seen in the then part only, as in an if-then-else: a run of a test program shows that in mmc a catch branch sees the version from before the goal. An `io(!IO)` parameter's state is the exception, since the goal's I/O cannot be undone: it is threaded through the goal, and every branch continues from the version after it. A catch's pattern is unified with a variable for the exception, apart from its goal, because a pattern that fails to match chooses the next branch, while a goal that fails makes the branch fail.
- **`atomic` goals,** transactions of mmc's software transactional memory, follow mmc 22.01.9, since the manual lists `atomic` only as an operator. `outer(!IO)` reads the current version before the goal and makes the next one after it, and, as in mmc, `IO` is not visible inside. `inner(!S)` is a new state variable in each `or_else` alternative, with its own first and last versions; `outer(S0, S)` and `inner(S0, S)` name the versions as plain variables. The alternatives' updates of other state variables are merged as a disjunction's are.
- **A scope's list of variables** may name state variables: as in mmc, `!.S` in the list of `promise_equivalent_solutions` or `require_complete_switch` is the version before the goal, `!:S` the one after it, and `!S` both.
- **Quantification** runs on each clause once it is desugared, and records each goal's nonlocal variables in a table of the clause, indexed by goal number. A goal's nonlocals are the variables that occur in it and outside it. "Outside" leaves out the goals parallel to it, as the manual defines them ("Implicit quantification"): the other disjuncts, the else part for the condition and then part and the other way round, and the goals of other lambda expressions. The other branches of a `try` or an `atomic` goal are parallel too. A variable that occurs in a disjunct, an if-then-else's parts, a negation or a lambda expression's body, and not outside it, is local to it. Where it is local to two parallel goals, it is two variables: desugaring gives each name one variable, so quantification gives the later goal a copy, which the dump prints as `X$N`. mmc does the same: the program `( X = 2, ... ; X = "s", ... )` type-checks, with an `int` X and a `string` X.
  - **Lambda expressions.** Whether a lambda expression captures a variable is decided from the occurrences outside all lambda expressions, since two lambda expressions' goals are parallel. A goal beside a lambda expression then counts the variables it captures as occurrences, so `X = 1` before a closure that reads `X` has `X` as a nonlocal. Only a lambda expression's arguments are its own (manual, "Lambda expressions"): a variable result is not a head variable, since quantification makes those local, but a fresh one unified with it at the start of the body, so `K = 5, H = (func(C) = K :- K = C - 1)` tests the outer `K` and is semidet, as in mmc (`CodeGen/lambda-result-scope.m`; fixed 2026-12-17, when `H(9)` gave 8). The -O2 code of the tests with function lambdas is unchanged.
  - **`some`** quantifies new variables. Where the name is used outside the scope too, the variable is renamed within it and, as in mmc, reported with "variable X has overlapping scopes". The same warning applies to a lambda argument that has the name of a variable outside the lambda expression. At the top of an if-then-else's condition, `some` quantifies over the condition and the then part (manual, "Goals"), so the then part sees its variables.
  - **State.** The I/O state versions of a `try` and the outer versions of an `atomic` goal are occurrences at that goal. The state after a `try` goal is therefore shared with the catch branches, not renamed apart. Likewise a trace goal's variables, the first and last versions of the state variables its `io(!IO)` and `state(M, !S)` parameters bring into scope, are occurrences outside its body, so the branches of an if-then-else or switch in the body join one io state, even where a branch leaves it as it was (`CodeGen/trace-goals.m`; fixed 2026-11-16).
  - **Variable lists** of promises, `require_*` scopes and `atomic`'s `vars` are references, not occurrences, so they do not make a variable nonlocal. They are renamed with the goal.
  - `-fdebug-dump-nonlocals` prints the semantic form with each goal's nonlocals after `~`.
- **Singleton variables** (`check-singletons.cpp`; 2026-12-17). As mmc does by default, a named variable that occurs only once in its scope gets "variable X occurs only once in this scope", and an `_X` that occurs more than once "variable _X occurs more than once in this scope". Both name `-Wsingleton-variables`, and `-Wno-singleton-variables` turns them off, as mmc's `--no-warn-singleton-variables` does. A singleton is usually a misspelling or a leftover, and the explicit-variable version of a threaded state, `Q0`, `Q1`, `Q2`, is where a stray one shows.
  - **On the parse tree.** The check runs before desugaring and process expansion, since desugaring adds occurrences of its own (head unifications, DCG and state variable threading) and expansion adds generated clauses. Each occurrence is then one in the source, with its own location.
  - **Scopes** are the variables implicit quantification makes, counted in the source. A name whose occurrences are all inside one of a group of parallel goals (disjuncts, an if-then-else's condition and then part against its else part, a `try` goal's parts, an `atomic` goal's alternatives, a `receive` goal's arms) is split into a variable per goal, recursively; so is one whose occurrences are all inside lambda expressions or loops, which are parallel to each other. `some` and `all`, and a lambda expression's arguments (manual, "Lambda expressions"), make new variables of their names; the result and body are the clause's. A quantifier's list and an OpenMP directive's clauses name variables without being occurrences; the other variable lists, such as `promise_equivalent_solutions`', count, as in mmc. `disable_warnings [singleton_vars]` leaves out the variables that occur in its goal.
  - **Differences from mmc.** mmc warns about an `_X` at each of its occurrences, and merges identical messages on one line, so a name alone in each of two disjuncts on one line is one warning there; merkc warns once per variable, at the first occurrence, with its column. Loops are merkc's.
- **Not yet desugared:** `mutable` declarations, which are reported as not yet implemented and left out, and `process` declarations, which come with processes.

### Where mmc and the manual disagree

Where mmc 22.01.9 and the reference manual disagree, mmc is followed, so that test programs compile with both. The manual is more often the one that is wrong, since the compiler is what programs are tested against and the manual's examples are not; `in ^ in` below is one. The exceptions are mmc bugs, which we must not copy: an obscure corner case is the likeliest place for one. So each case is recorded here with its evidence, which is an experiment with mmc, never its source, and the side taken. Before a case is settled for mmc, the public reports are searched for the behaviour: the issues of the GitHub repository Mercury-Language/mercury (for instance with `gh search issues --repo Mercury-Language/mercury`), and the archives of the mercury-users and mercury-developers lists at lists.mercurylang.org. Only the descriptions and discussion are read, not any compiler code or patches quoted in them; the mercury-reviews list, which is mostly patches, is not used. The Mantis tracker at bugs.mercurylang.org that Mercury's `BUGS` file names refuses outside access, as of 2026-10-30. A reported bug reverses the choice.

| Case | Manual | mmc 22.01.9, and the evidence | Followed |
| --- | --- | --- | --- |
| State variables in a conditional expression | Those outside may only be read, as `!.X` ("State variables") | `!:X` and `!X` are allowed in the condition. `Y = (if q(!S) then 10 else 20), !:S = !.S + Y` threads `S` as the if-then-else goal does: run with `S` = 1, where `q` adds 1, it gives 12, so the update is seen after the expression | mmc, pending a check of the tracker |
| `:- mode in ^ in = out is semidet` | Given as the mode of the field access function `elem` ("User-supplied field access function declarations") | A mode for a function named `in`, by the rule that the field is the right operand of `^` | mmc; the manual's example is wrong, and `in ^ elem(in) = out` is what it means |
| Type-changing field updates | "The return value is a copy of the first argument with the value of the labelled field replaced by the second argument" ("Field update"), which says nothing of the copy's type | The copy's type may differ in a type parameter that occurs in the field's type and in no other field of the field's constructor, whatever the type's other constructors have: with `box(T) ---> box(contents :: T, count :: int)`, `box("s", 4) ^ contents := 5` is a `box(int)`, and with `u(T) ---> one(x :: T) ; other(y :: int, z :: T)`, `X ^ x := 1` takes a `u(string)` to a `u(int)`. A parameter of two fields, as in `two(T) ---> two(a :: T, b :: T)`, or of none, a phantom one, stays: `X ^ a := 1` on a `two(string)` is a type error | mmc (`Semantics/types/field-updates.m`, `CodeGen/field-retype.m`) |
| Lexical rules | See "Lexer" | | mmc, each case settled by an experiment |
| An `atomic` goal's alternative that does not use its inner state, as in `... or_else Y = 0` | Not described | A mode error: the inner state's final version is left free in that alternative, though it is the alternative's first. No report found among the GitHub issues | Neither side's text decides it; we accept it, since desugaring gives such an alternative an inner state that it leaves as it was. Check again when the STM is implemented |
| `require_switch_arms_<det> [X] Goal` whose goal is a switch on another variable | An error: "If GOAL is not a switch on VAR ... the compiler is required to generate an error message" ("Goals") | No such error; the arms of the switch on the other variable are checked against `<det>`, and their errors name that variable. `require_complete_switch` reports it. No issue on GitHub mentions it | mmc |
| A `promise_equivalent_solution_sets` goal without `arbitrary` | It must have at least one `arbitrary` goal inside it ("Goals": "of which there should be at least one") | No error or warning; the goal is as its own goal, with no cast. No issue on GitHub mentions it | mmc |
| A function mode with more than one solution | Any mode of a function whose arguments are all input can only be `det`, `semidet`, `erroneous` or `failure` ("Determinism categories") | Only the primary mode, `f(in, ...) = out`, is checked, and by its inferred determinism, not the declared one. A body with more than one solution is "Error: invalid determinism for \`f'(in) = out: the primary mode of a function cannot be \`multi'", naming the inferred determinism (`nondet` for a body that can also fail), whether the mode is declared in the `func` declaration or by a `mode` declaration. The declaration is then checked as usual. `:- mode g(in) = out is multi.` with a `det` body has only the warning that the declaration could be tighter. Other modes whose arguments are all input are not checked. No issue on GitHub mentions it | mmc |
| Comparing a NaN | "Implementations must throw an exception when comparing a 'not a number' (NaN) value" ("The standard ordering") | Only for a float reached through a `type_info`, and then the program ends with `Mercury runtime: incomparable floats in compare/3`, status 1, which `try` does not catch. `compare(R, N, 1.0)` gives `(=)`, and so does `compare(R, m2(N), m2(1.0))` for `:- type m ---> m2(float)`, while `compare(R, g2(N), g2(N))` for `:- type g(T) ---> g1 ; g2(T)`, a tuple, a list or an array ends the program. A notag type's `T` is the exception: `compare(R, pp(N), pp(N))` for `:- type pp(T) ---> pp(T)` gives `(=)`, through a `type_info` too. No issue on GitHub mentions it. | mmc, for where it raises: a float declared as one gives `(=)`, and a float a type variable stands for raises. Not for the notag type's `T`, which raises as the manual says, since matching it would take a test of the descriptor in `compare.T`. Merkurius's is `software_error("incomparable floats in compare/3")`, which `try` catches (`the-standard-ordering/differs-nan-type-variable.m`). |
| Overloading in a clause with many overloaded symbols | "There is a type ambiguity, and the compiler must report an error" ("Predicate and function type declarations") | After its warning `highly ambiguous overloading`, an ambiguity it would report in a small clause is not reported, and one type assignment is taken: in one clause with functions `a/0` and `c/0`, `io.write('a')` wrote the character and `io.print('c')` called the function. In a small clause, both are errors. No issue found among GitHub's for "ambiguous overloading". | Not mmc: merkc always reports it, since which is taken has no rule to follow. |
| The type_infos of a `foreign_proc` | Does not mention them | A polymorphic `foreign_proc`'s C code has `TypeInfo_for_T`, an `MR_Word`, for each type variable by the name in the declaration, including one that occurs only inside another type or is not used. | mmc. |
| The type `character` | The primitive character type is `char` ("Character type") | `character` is the primitive type, of no module: `:- pred p(character::in)` compiles without imports, and the library's `char` module defines `char` as `character`. `char` itself is not primitive: without `import_module char`, `:- pred p(char::in)` is "undefined type `char'/0" | mmc: `character` is the primitive type, and `char` a type only where `char` is imported (`resolve/undefined.m`) |
| Errors during type inference | A clause is in error when it has no valid type assignment ("Predicate and function type declarations"); an inferred type is the most general valid one ("Type inference" in the user's guide), so only the final types decide | mmc reports the type errors of the first pass of inference that has any, anywhere in the module, and stops there. An error that only later passes would find is not reported: with `q(Y) :- Y = "a"` inferred, `p(X) :- X = 1, q(X)` draws no error when some other clause has one. An "error" that only an early pass sees is reported: with `mymap` undeclared, `lengths(Ss) = mymap(string.length, Ss)` is "ambiguous overloading", because in the first pass `mymap`'s argument may still be `length/1` or `length/2`. Declaring `mymap` removes it. The `Inferred` lines it then prints are first-pass guesses, such as `func sum(T2) = T2`. merkc infers to the fixpoint quietly and then checks every clause by the final types. No report found among the GitHub issues | The manual: an mmc bug. The type oracle (utils/type-oracle) allows for it |
| Inferred declarations | `Inferred` lines are declarations ("Type inference" in the user's guide) | They name each type variable after its type's declaration, so two can print alike: `p(_, Y) :- Y = []` and `p(X, _) :- X = leaf`, with `tree(T) ---> leaf ; ...`, print as `pred p(tree(T), list(T))`, though callers may use `p` at `tree(int)` and `list(char)`, which declaring the printed line forbids | mmc's typing, which is the manual's; merkc names the variables T1, T2, ... |
| A fixpoint of type inference | Inference repeats until the types do not change ("Type inference" in the user's guide) | `f(H1, _, H3) = H4 :- H4 = f(H3, {H1}, H1)` exceeds the iteration limit, at any limit, though the signature, `func f(T1, T2, T3) = T4`, is the same in each pass and mmc accepts it declared. With two arguments, as in `f(H1, _) = H4 :- H4 = f(H1, {H1})`, it converges. No report found among the GitHub issues | The manual: an mmc bug. The type oracle allows for it |
| Ground constraints | Each constraint on a type class, an instance or a predicate must contain at least one type variable ("Type class constraints on predicates and functions", "... on type class declarations", "... on instance declarations") | `c(T) <= d(int)`, `instance d(s(T)) <= d(int)` and `:- pred p(int) <= c(int)` are accepted | mmc: the restriction has no evident purpose, and a ground constraint is merely checked where it is used |
| An instance that duplicates an imported one | "A program may not contain more than one instance declaration for a particular type ... and typeclass" ("Instance declarations") | With `classes` declaring `instance shown(int)`, a module that imports it and declares `instance shown(int)` again passes `--errorcheck-only`. Linking the two fails: "multiple definition of `<instance declaration for classes.shown(int/0)>'". An instance with other constraints than the imported one is reported, as "incompatible" constraints | The manual: the error is reported when the module is compiled |
| Instances that overlap through a repeated variable | The restrictions on instance types "ensure that there are no overlapping instance declarations" ("Instance declarations"), but `bintree(T, T)` is allowed, and overlaps `bintree(K, V)` | `instance d(p(A, B))` and `instance d(p(A, A))` pass `--errorcheck-only`; the C compiler then rejects mmc's code for the two methods ("conflicting types for `ovl__ClassMethod_for_ovl__d____ovl__p__arity2______ovl__name_1_1_f_0'"). mmc reports only instances that are the same up to renaming. No report found among the GitHub issues | The manual: an mmc bug. Instances overlap if their type constructors are the same |
| A constructor as a method's implementation | `func(M/N) is F`: "The FUNCNAME must name a ... function" ("Instance declarations") | mmc checks the definition as `M(X1, ..., XN) = F(X1, ..., XN)`, so a constructor of the right type is accepted, and compiled: `func(wrap/1) is box`, with `box(T) ---> box(T)`. No GitHub issue | mmc, since the constructor is a function of its fields' types (`test/Semantics/types/typeclasses/methods.m`) |
| Inferred constraints and functional dependencies | A constraint's variables need only be in the closure of the signature's under the functional dependencies ("Functional dependencies"), and inference gives the most general valid type ("Type inference" in the user's guide) | Inference keeps only constraints on the head's type variables: `hidden(X) = 0 :- _ = baz(X)`, with `baz(A, B) <= (A -> B)`, is reported as an unsatisfied `baz(A, B)`, though `:- func hidden(T) = int <= baz(T, U)` is accepted. No GitHub issue | mmc, since what merkc accepts should compile with mmc (`test/Semantics/types/typeclasses/improvement-undetermined.m`) |
| A crash in determinism analysis | Not described | `f = P :- P = ((func(X) = X) - 1), P = ((func(Y) = Y) - 2)`, declared or not, is "Software Error: ... det_infer_unify ... complicated_unify but no fail context". It should be the mode error for unifying higher-order values. No report found among the GitHub issues | Not followed. The type oracle compares only merkc's own checks for such a module |
| A closure of an existentially typed predicate or function | Not described ("Creating higher-order terms", "Existential types") | `P = e_foo`, with `:- some [T] pred e_foo(T::out)`, and `P = e_bar(1)` are "error: undefined symbol `e_foo'/0", declared or not. No GitHub issue | mmc, with the reason given: only a call determines the existential types, which the closure's type would need (`test/Semantics/types/existential/predicate-errors.m`) |
| Inferred existential declarations | `Inferred` lines are declarations ("Type inference" in the user's guide) | Two existential variables can print alike: `pairs(X, Y) :- e_foo(X), ec(Y)` is `some [T, T] (pred pairs(T, T) => (sh(T)))`, and that, declared, crashes mmc ("map.det_insert: key already present"). No GitHub issue | Not followed: merkc names them apart, `some [T, T_2]`, and reports a variable quantified twice as an error (`test/Semantics/types/existential/quantified-twice.m`). The type oracle settles such a difference by merkc's checks |
| Unifying values of a type with existential constraints | A unification of two bound values is a test ("Unifications") | With `box ---> some [T] (box(T) => showable(T))`, `B = 'new box'(42), C = B` is "error: implicit determinism declaration not satisfied" in mmc's own `__Unify__` for `box`, and in a larger module the same crashes mode checking ("modecheck_queued_proc ... found detism error"). No GitHub issue | Not a type error, so it does not concern merkc's checker; the type oracle's typed version does not qualify variables of such types, since its `V = (V : T)` goals set it off |
| A unification of two unique constants | A unification of two bound values is a test ("Unifications") | With `t ---> c(int) ; kk`, `S = kk, D = kk, ( if S = D then ... else ... )` is "mode error: argument 1 did not get sufficiently instantiated ... Final instantiatedness of `HeadVar__1' was `bound(kk)', expected final instantiatedness was `unique(kk)'" in mmc's own `__Unify__` for `t`, specialized to `in(unique(kk))`; when one side has been passed to an `in` argument first, it is "implicit determinism declaration not satisfied" there instead. A type of constants only is not affected. Found by `utils/codegen-oracle`, 2026-11-04. No GitHub issue | Not followed: the test succeeds (`test/CodeGen/unify-unique-constants.m`). The layout generator builds each value in a function of its own, so that mmc sees only ground values |
| An abstract type as a supertype | The supertype's definition must be "in scope where the subtype definition occurs, by normal module visibility rules" ("Subtypes") | `:- type public =< secret ---> secret.`, where `secret` is abstract in the imported interface, is accepted, and compiles, checked against the definition the module cannot see; an abstractly exported subtype is rejected ("cannot be a supertype because it is an abstract type"). No GitHub issue | The manual: an abstract type's constructors are not visible, so it cannot be a supertype (`test/Semantics/types/subtypes/abstract-supertype.m`) |
| Unresolved predicate overloading after type ambiguities | An ambiguity is an error ("Overloading") | A clause with type ambiguities, such as `show(solutions(g), !IO)` (the function `solutions/1` or the predicate `solutions/2` curried) and `show(list.length(L), !IO)`, that also passes `print_cc` as a closure where both `io.print_cc/3` and the module's own `print_cc/3` fit, is "unresolved predicate overloading ... You need to use an explicit module qualifier", then "Software Error: predicate `hlds.pred_table.find_matching_pred_id'/10: Unexpected: unresolvable predicate overloading", without the type ambiguities. Either alone is reported as an error. Found writing `CodeGen/solutions-library.m`, 2026-11-06; reduced to six goals of its `main`. No GitHub issue | Not compared: merkc's `io` has no `print_cc` yet |
| Coercing an abstract type | Both types must be discriminated union types ("Type conversions") | A coerce of an abstract type that the module imports, such as `secret(citrus)` to `secret(fruit)`, or to itself, crashes mmc ("build_type_param_variance_restrictions ... Unexpected: not du type"); one of the library's `map`, which is abstract, is accepted. An abstractly exported subtype is rejected. No GitHub issue | The manual: an abstract type is not a discriminated union type here, so it cannot be coerced (`test/Semantics/types/coerce/abstract.m`); merkc's stub library has no `map` |
| A coerce through a tuple parameter | A tuple is not among the places where a parameter must be the same ("Type conversions") | `in_tuple(T) ---> in_tuple({T, int})`, coerced from `in_tuple(citrus)` to `in_tuple(fruit)`, is type-correct, but mmc's mode analysis of it crashes ("modecheck_coerce_from_ground_make_bound_functor ... missing constructor for result type"). No GitHub issue | Type-correct, as both say; mode analysis will decide (`test/Semantics/types/coerce/tuple-parameter.m`) |
| A method and a predicate of one name and arity | A predicate or function is declared once ("Predicate and function type declarations") | Both report the later declaration as "multiply defined". When the method comes first, mmc also drops the method, so an instance that defines it is told "the type class has no predicate method named `mm'/1"; when the predicate comes first, both drop the method | Keep the first declaration, so a method declared first stays the class's, without mmc's cascading error; not compared |
| A pure declaration promised semipure | A purity pragma promises the declared purity ("Promising that a predicate is pure") | `:- pred p.` with `:- pragma promise_semipure(p/0).` is an error worded "declared pure but promised pure". No GitHub issue | The same error, worded "declared pure, but promised semipure" (`test/Semantics/purity/pragmas.m`) |
| Pragmas in the interface section | Only `foreign_export_enum` "may occur only in the implementation section" ("Using Mercury enumerations in foreign code"), and a `foreign_type` may be in the interface ("Using foreign types from Mercury"); nothing is said of the others | Each of `inline`, `no_inline`, `consider_used`, `no_determinism_warning`, `promise_pure`, `promise_semipure`, `promise_equivalent_clauses`, `memo`, `loop_check`, `fact_table`, `require_feature_set`, `foreign_decl`, `foreign_code`, `foreign_proc`, `foreign_enum`, `foreign_export_enum` and `foreign_export` is an error there, as "`:- pragma inline' declaration in module interface"; `terminates`, `does_not_terminate`, `check_termination`, `obsolete`, `obsolete_proc`, `type_spec`, `foreign_type`, `foreign_import_module` and `source_file` are accepted. Settled with one module per pragma under `mmc --make-interface`. No GitHub issue | mmc (`Semantics/modules/interface-pragmas.m`) |
| An unannotated impure_apply | "In addition to using an `impure` or `semipure` operator on the unification which invokes the higher-order function application, you must also use `impure_apply` or `semipure_apply`" ("Purity annotations on higher-order calls") | `Y = impure_apply(F, X)` without `impure` is accepted; the application still makes the clause impure. No GitHub issue | mmc: no annotation needed, and the clause is impure (`test/Semantics/purity/lambdas.m`) |
| A conditional expression in a term assigned to an unused variable | `_R = wrapper(if C then 0 else J + 1)` is a valid goal; the expression's variable appears outside the if-then-else, so it is not local to its branches ("Implicit quantification") | A mode error, "the variable `V_10` is ground in some branches but not others", though the same goal with a used `R` compiles. GitHub issue 120, reproduced with 22.01.9; the reporter closed it without an answer | The manual: an mmc bug. The desugared form binds the variable in both branches, and mode analysis must accept the program |
| A file whose name is not its module's | Says nothing of file names ("The module system") | "Error: file `palindrome.m' contains the wrong module. Expected module `palindrome', found module `fib'." The User's Guide asks for a file named after its module | Neither, for the file compiled: merkc compiles it, since lit's test files are named with `-`, which no module name has. An imported module is still looked for as its name with `.m`. A file with no `:- module` declaration, or items before it or outside a section, is an error (`Semantics/modules/module-start.m`) |

| Conflicting constraints on an inst parameter after `<=` | Not described ("Constrained polymorphic modes") | `:- (mode q(in(I), out(I)) is det) <= (I =< ground, I =< unique)` is accepted, and the first constraint is used: with `unique` first, a call with a ground argument is a mode error. The same conflict within the modes, `in(I =< ground), out(I =< any)`, is "inconsistent constraints on inst variable I". No GitHub issue | mmc (`test/Semantics/modes/constraints.m`) |
| A partially instantiated term unified with a bound one | Mode-correct: abstract unification binds the free parts ("Modes") | When an implied mode, or a test such as `V3 = V1` with `V1` of inst `unique(tb(free))`, unifies such a term with a ground one, mmc reports a mode error in its own `'__Unify__'` procedure, at the goal ("in argument 1 of unsafe_type_cast", or "mode error in unification of `HeadVar__1'"), or a determinism error in it, for a term of a bound inst such as `unique(ta)` ("implicit determinism declaration not satisfied"). GitHub issue 74, "Mode error in semidet list pattern matching without intermediate variable", open, shows the same message | The manual: an mmc bug. merkc accepts the programs, and `compare-types.py --error-lines` ignores mmc's messages about `'__Unify__'` (`test/Semantics/modes/random-modes-2.test`) |
| A unification of two partially instantiated terms after branches | A mode error, since their free parts would be aliased, and mmc does not track aliases (Overton, 3.2) | mmc's mode analysis crashes: "Software Error: predicate `hlds.instmap.merge_instmapping_delta_vars'/9: Unexpected: error merging var 7", on a module reduced from a generated one, where an if-then-else leaves a variable with free parts in both branches and a disjunction then unifies it with another such term. No GitHub issue | The manual: an mmc bug. merkc reports the mode error (`test/Semantics/modes/merge-crash.m`), and `compare-types.py --error-lines` notes the crash and goes on |
| A declaration with inconsistent inst constraints | One error for the declaration ("Constrained polymorphic modes") | After "inconsistent constraints on inst variable I", mmc drops the declaration, so each clause is also "clause for predicate `p'/2 without corresponding `:- pred' declaration" | The error only: merkc keeps the declaration, with each variable's first constraint |
| Modes that differ only in inst variables | Not described ("Constrained polymorphic modes"); `in(I)` gives a call more precise insts than `in` | Duplicates: `:- mode r(in(I), out(I))` with `:- mode r(in, out)`, or with `r(in(J), out(J))`, is "duplicate mode declaration", as if each inst variable were its constraint. No GitHub issue | mmc (`test/Semantics/modes/procedures.m`) |
| A higher-order call whose inst has inst variables | The inst variables of the called term's modes are bound by its arguments, as at a call (Overton, 4.2.5, HO-CALL) | They are taken to be the caller's own inst variables of the same number, whatever their names, which the arguments do not bind: with `P = p0`, `:- pred p0(int::in(I), int::in)`, `P(1, X)` is a mode error in a predicate with an inst variable of its own (`in(J)`), and accepted in one without. A first-order call renames them apart. No GitHub issue | mmc (`test/Semantics/modes/polymorphic-mode-errors.m`) |
| An inst variable narrowed by a unification, passed to an inst variable | The argument is a sub-inst of the constraint, so the call binds the callee's variable to it ("Constrained polymorphic modes"; Overton, 4.2.4) | After `X = a`, with `X::in(I)`, `id(X, Y)`, `:- pred id(T::in(I), T::out(I))`, is a mode error: "arguments `X, Y' have the following insts: ( I =< bound(a) ), free, which does not match any of the modes". `X` unnarrowed, or a plain `bound(a)`, is accepted. No GitHub issue | mmc (`test/Semantics/modes/polymorphic-mode-errors.m`) |
| A construction's argument used after | Both the term and the argument are shared when both are used after (Overton, definition 3.2.20); `unique` carries "the additional constraint that there can only be one reference to the corresponding value" ("Destructive update") | `X = [1], L = [X], d(X), usel(L)`, with `d(list(int)::di)`, is accepted: the argument keeps its uniqueness, and only the term's copy is shared, so `d` may clobber what `L` refers to; so are `P = p(T0, t(2)), updu(1, T0, T), gp(P)`, with `T0::di`, and `X = [1], L = [X]` with `X::uo` and `L::out`. mmc does not reuse such values ("Limitations of the current implementation"), so no program goes wrong yet; arrays, which it does update in place, are not checked for uniqueness at all, as `uniq_array` is `ground` (library manual, `array`). An assignment, `T1 = T0`, shares both copies, and a field taken out of a term used after is shared. No GitHub issue | Not mmc: unsound. By default, a live argument of a construction whose term is live too is shared, as the thesis has it and as an assignment's copies are (`uniqueness/aliased.m`); as with an assignment, `P = p(T0, t(2)), gp(P), updu(1, T0, T)` is then rejected too. mmc's behaviour is behind `-fmmc-uniqueness`, which the oracles use (`compare-types.py --modes` too). Until 2026-11-01 merkc followed mmc here |
| Goals after a call that infers a new mode | A call of a predicate whose modes are inferred continues with the final insts of the mode inferred for it (Overton, 3.4.2, step 7) | Without `--infer-modes`, mmc does not check them in any later pass: in `p(Z) :- q(1, Y), r(Z, Y)`, with `q` and `r` undeclared, `r` gets no mode, and mmc exits with status 1 without a message, even with `-E`. With `--infer-modes` it checks them in a later pass and infers `r(uo, di)`. No GitHub issue | Follow the thesis, as mmc does with `--infer-modes`, for predicates without a `:- pred` declaration too |
| A mode error in a declared procedure during mode inference | Not described: the thesis's fixpoint repeats until the inferred modes no longer change (Overton, 3.4.2) | mmc ends inference after the pass that finds it, so a call that made a mode in that pass leaves its caller's later goals unchecked, and their errors unreported. No GitHub issue | Follow mmc |
| Partial switches | "A disjunction is a _switch_ if each disjunct has near its start a unification that tests the same bound variable" ("Switches") | `( X = a, Y = 1 ; q(1, M), X = b, Y = M ; X = b, Y = 3 )` becomes a disjunction of a switch on `X`, with the first and third disjuncts, and the second; the HLDS dump after switch detection shows it. No GitHub issue | mmc, since it decides the determinism of the parts (`test/Semantics/determinism/switches.m`) |
| A nested disjunction within a nested disjunction | The test may occur inside a nested disjunction, "preceded only by other unifications, both inside the nested disjunction and before" ("Switches"), at any depth | mmc splits a disjunct at a disjunction one level down only: with a disjunction in a branch of the nested one, whose branches all test the variable, the disjunct is not part of the switch. No GitHub issue | mmc (`test/Semantics/determinism/random-switches-1.test`) |
| A variable that every disjunct tests against one functor | A switch on any variable each disjunct tests against a different functor ("Switches") | `( W = a, X = b, Y = 1 ; W = c(_), X = b, Y = 2 )` is no switch at first: mmc moves `X = b` out of the disjunction, and then switches on `W`. Without such a move, as when the functor's arguments are partly free, there is no switch; one on an `int`, or one that cannot fail, is still made. No GitHub issue | mmc, since the switch usually comes after the move (`test/Semantics/determinism/switches.m`) |
| The start of determinism inference | "The least fixpoint of the transformation which, given an initial assignment of the determinism `det` to all such procedures, applies those rules" ("Determinism checking and inference") | `loop(X) :- loop(X)`, undeclared, is inferred `erroneous` (the HLDS dump after determinism analysis says "mode number 0 (erroneous)"), which a start from `erroneous` gives; from `det` it would be `det`. No GitHub issue | mmc: a recursion that never returns has no solutions |
| An if-then-else whose condition has no solutions | "An if-then-else can fail if either the 'then' part or the 'else' part can fail ... It can succeed more than once if any one of the condition, the 'then' part and the 'else' part can succeed more than once" ("Determinism checking and inference"), with no exception for a then part that cannot run | `( if fl(X, Z) then nd(Z, Y) else Y = X )`, where `fl` is `failure` and `nd` `nondet`, is `det` in mmc, and so is the procedure; by the manual it would be `nondet`. Where mode analysis finds the condition cannot succeed, by declared determinisms, mmc leaves the then part out; where only inference does, mmc keeps it, with its errors, but the if-then-else is still its else part. No GitHub issue | mmc: the then part cannot run |
| A negation of negations | "`\+ Goal` ... equivalent to `if Goal then fail else true`" ("Goals"), so a negation binds nothing after it | `\+ \+ G` is `G`, and `\+ (\+ A, \+ B)` is `(A ; B)`: `p(Y) :- \+ \+ X = 1, Y = X` is accepted as `det`, `\+ (\+ X = 1, \+ X = 2), Y = X` is a `multi` disjunction ("Disjunction has multiple clauses with solutions"), and `\+ X \= 1` binds `X`. Mode errors in `G` then count what is used after the negation as live. No GitHub issue | mmc, which accepts more |
| A value an if-then-else's condition makes from one the else part needs | "A value is not considered `unique` if it might be needed on backtracking" ("Unique modes") | In the condition, the variables the else part uses are `mostly_unique`, but not what an assignment makes from them: `( if T4 = T0, updu(1, T4, T5), 1 > 2 then T = T5 else T = T0 )`, with `T0::di`, is accepted, though the else part uses `T0` after `updu` clobbered it. After a goal that can succeed more than once, an assignment does pass it on. No GitHub issue | Not mmc: unsound. By default, the variable is `mostly_unique` while the condition runs if the condition clobbers it or what it makes from it, and so is what it makes from it; then, since the else part is not run once the condition has succeeded, the then part starts from the condition checked without that (accepting `( if peek(T0, X), X > 1 then updu(1, T0, T) else T = T0 )`, which mmc does too, `peek` taking `T0::ui`). mmc's behaviour is behind `-fmmc-uniqueness`, which the oracle uses |
| A value used after an if-then-else | "A value is not considered `unique` if it might be needed on backtracking" ("Unique modes"); backtracking into a condition or a then part that can succeed more than once runs what follows the if-then-else again | Only what the then part uses counts as used after the condition, and nothing as used after the then and else parts: `( if m(X), X > 1 then Y = X else Y = 0 ), updu(Y, T0, T)` and `( if 1 > 2 then m(Y) else Y = 2 ), updu(Y, T0, T)`, with `m` `multi` and `T0::di`, in a `multi` procedure, are accepted, though backtracking into `m` runs `updu` on `T0` again; the same with a disjunction for the if-then-else is an error. No GitHub issue | Not mmc: unsound. By default, what is used after the if-then-else is used after each of its parts. mmc's behaviour is behind `-fmmc-uniqueness`, which the oracle uses |
| The determinism of a procedure with I/O state arguments | No rule: `io.state` "represents the state of the world", and predicates that do I/O are passed its only reference ("The state-of-the-world type"); "Unique modes" restricts only where unique values may be used | `:- pred p(io::di, io::uo) is semidet` (or `nondet`, `multi`, `failure`, `cc_nondet`), declared or inferred, is "error: invalid determinism for a predicate with I/O state arguments", for exactly two `io.state` arguments, one bound at the start and one free, of any uniqueness, `in` and `out` too; `det`, `cc_multi` and `erroneous` are accepted. No GitHub issue | mmc, which rejects more |
| Nested unique modes | "It is not possible to use nested unique modes, i.e. modes in which anything but the top level of a variable is unique. If you do, you will get unique mode errors when you try to get a unique field of a unique data structure" ("Limitations of the current implementation") | With `:- inst up == unique(p(unique, unique))`, a predicate taking `up >> dead` that takes out a unique field and updates it with a `di` call, and builds a new `up` from the result, is accepted, and so is taking out a unique field as `uo`. No GitHub issue | mmc, which is what the manual wants |
| A named unique inst passed to an `in` argument | "A value is not considered `unique` if it might be needed" again; `in` is `ground >> ground` ("Unique modes") | With `:- inst up == unique(p(unique, unique))`, a variable `P0` of inst `up` stays `up` after a call that takes it `in`, so `cp(P0, Q), pdi(P0, P)`, with `cp(P::in, Q::out) :- Q = P` and `pdi(p::di, p::uo)`, is accepted, though `pdi` destroys what `Q` refers to. `upn == unique(p(ut, ut))`, an unnamed `unique(p(unique, unique))` and `w(unique)` with `w(I) == unique(p(I, I))` are shared, as is a named `unique`. The library's `array_di` and `array_uo` are of such an inst, so the hole is visible at run time: after `array.init(2, 1, A0), B = keep(A0), A = put(A0, 5)`, with `keep(A) = A` taking `in` and `put` taking `array_di`, `array.lookup(B, 0)` is 5. No GitHub issue | Not mmc: unsound. The value is shared after the call whatever its inst (`modes/shared-named-inst.m`, not compared with mmc); the program generator avoids the case |
| An array clobbered in a negation | "A value is not considered `unique` if it might be needed on backtracking", and a negation's goal binds nothing after it ("Unique modes", "Goals") | A clobber in a negation of a value used after it is a mode error: `\+ (updu(1, T0, T6), updu(2, T6, _)), updu(1, T0, T)` makes `T0` `mostly_unique` (`uniqueness/backtracking.m`), and a `ui` use of such a value, as `not A ^ unsafe_elem(I) = 0`, is not. But an array's clobber is not caught: `not (A1 = A0 ^ elem(0) := 7, A1 ^ elem(0) = 3), A = A0`, with `A0::array_di`, is accepted, in a condition too, and `A ^ elem(0)` is then 7, not the 1 that `A0` held; `'elem :='(0, A0, 7)` and `array.set(A0, 0, 7)` are the same, while a function of a `di` argument of another type is rejected. `array_di`'s inst is a named one, as in the row above. No GitHub issue | Not mmc: unsound. Inside a negation, a value used after it that the goal clobbers, or clobbers what it makes from, is `mostly_unique`, of any type; a use that clobbers nothing leaves it unique, as in mmc (2026-11-13, `uniqueness/negation-ui.m`, found writing `benchmarks/life/life-places.m`, where merkc made every such value `mostly_unique` and so rejected `A ^ unsafe_elem(I) \= 0`) |
| A lambda expression's mostly clobbered argument | `mostly_clobbered` is "not referenced anywhere, but needed on backtracking" ("Backtrackable destructive update"); a value that `di` clobbered is not available on backtracking | mmc does not check a lambda expression's head variables' final insts when they are clobbered: `P = (pred(X::(unique >> mostly_clobbered), Y::out) is det :- updu(2, X, Y))` is accepted, though `updu` may destroy what the caller keeps for backtracking. Nor does it treat the head variables as used at the end, which is harmless only because one whose modes do not clobber it is shared in the body. No run-time effect yet, as mmc does not reuse such values | Not mmc: unsound, and mmc's rule is not clear (`X::in` clobbered by `ground >> clobbered`, then read, is also accepted). merkc checks the final insts with and without `-fmmc-uniqueness`, and the generator's `--array` lambda expressions take arrays `array_di` (`test/Semantics/uniqueness/lambda-clobbered.m`) |
| Arrays' uniqueness | Arrays are updated destructively ("Destructive update"; library manual, `array`: `set` takes `array_di`) | The library declares `uniq_array(I) == array(I) == ground`, "XXX work-around", so `array_di` takes any array: `A1 = A0, array.set(0, 5, A0, A)` compiles, and the program then prints 5 for `array.lookup(A1, 0)`, which is 0. Documented in the library itself, so not a bug to report | Not mmc: unsound. By default merkc loads a sound stub, with the insts the library's comments intend and `array_ui` modes for the predicates that read arrays (Standard library); mmc's declarations are behind `-fmmc-uniqueness` |
| Unique-input modes and fields of copied values | "It is also not possible to use unique-input modes; only destructive-input and unique-output modes work" ("Limitations of the current implementation"); a unique value has "only one reference" ("Destructive update"), which a copied value always has | A field taken out of a unique term and used after is shared in the term whatever its type, so the term no longer matches `unique`: `T = t(X)`, with `T::ui` and `X::out`, is "argument 1 did not get sufficiently instantiated. Final instantiatedness of `T' was `unique(t(ground))'", and `T0 = t(X), updu(X, T0, T)`, with `T0::di`, is an error at `updu`, for `int`, `float`, `char` and enumeration fields too; so a `ui` argument can only be passed on. No GitHub issue | Not mmc, which only rejects more. By default, a value of a type whose values are copied, a number, a character or an enumeration, matches a unique inst when it is shared or `mostly_unique`, not when clobbered, so reading such fields of a `ui` or `di` term keeps it unique (`uniqueness/copied.m`); a field of another type, as a string, which `string.set_char` may update in place, or a term, still makes the term shared in that part. In a predicate of several clauses, mmc unifies each head variable, `HeadVar__N`, with the clause's argument, and as both are used after, the argument is shared: no clause may pass a `ui` argument on to a `ui` call, nor, with the sound array stub, an `array_ui` one. By default, an argument that is a variable free until then stands for its head variable when sharing would lose its uniqueness, as a predicate of one clause's head variables are its arguments, so its final inst is the clause's (2026-11-13, `uniqueness/multi-clause-ui.m`, found writing `benchmarks/life/life-places.m`). mmc's behaviour is behind `-fmmc-uniqueness`, which the oracles use |
| `mostly_unique(...)` | Only `unique(...)` is described, "like `bound(...)`" ("Destructive update"), and `mostly_unique` "equivalent to `unique`" for backtracking ("Backtrackable destructive update") | `mostly_unique(p(mostly_unique, unique))` is accepted, and checked as a bound inst whose top level is `mostly_unique`: a field taken out of it as `uo` is an error. No GitHub issue | mmc |
| A `mostly_unique` bound inst with a bound argument | `mostly_unique` is `ground(mostly_unique)` of any value ("Unique modes") | `T6 = t(3), ( T = T6 ; T = T6 )`, with `T::muo`, is an error: "Final instantiatedness of `T` was `mostly_unique(t(mostly_unique(3)))`, expected final instantiatedness was `mostly_unique`". A constant, `T6 = e1`, is accepted, and so is such an inst matched to `ground` (`in`), or of a variable that was an argument of a call before, which mmc has found ground then. No GitHub issue | mmc, which only rejects more |
| A constructed unique value passed `in` after a `ui` call | "A value is not considered `unique` if it might be needed" ("Unique modes"); a callee may keep an `in` argument in an output | A term built in the clause becomes shared when it is passed to an `in` argument, but not after it has been passed to a `unique >> unique` (`ui`) argument: `T0 = t(1), ui(T0), wrap(T0, L), T = T0`, with `wrap(X, [X])`, `T::uo` and `L::out`, is accepted, though `L` holds `T`. Without the `ui` call, or with a `unique(t(ground)) >> unique(t(ground))` or `unique >> ground` one, it is an error. No GitHub issue | Not mmc: unsound, and mmc's rule is not clear. The value is shared after an `in` call either way (`uniqueness/ui-then-in.m`, not compared with mmc); `uisweep/s4/u304_21.m` differs from mmc for this reason |
| A negated call of an `any_pred` closure | "if any non-local solver type variable or higher-order variable with inst `any` is used in a negated context, the goal must be placed inside a ... promise" ("Solver types and negated contexts") | `P = (any_pred is semidet :- r(X)), not P`, with `X::ia`, is accepted with no promise. No GitHub issue | Follow mmc: only a nonlocal whose inst has an `any` part counts, not an `any_pred` closure |
| A type variable whose first constraint has it inside a type | A constraint is `TYPECLASS(TYPE, ...)`, with any type ("Type class constraints on predicates and functions") | For `cons(X, N) <= sh(list(T))`, mmc takes T's type_info from the typeclass_info's place for `list(T)`, and so passes `list(T)`'s as T's: `cons(42, S)` with `S = type_name(type_of(X))` prints `list.list(int)`, and `io.write(X)` for an `int` kills the program: "MR_expand_functor_args: invalid sectag_locn". It does so even when a later constraint has T itself, `<= (sh(list(T)), sh(T))`. No GitHub issue | Sound: the same constraint as mmc, and T's type_info is the argument of `list(T)`'s (`polymorphism/constrained-types.m`); not compared with mmc |
| Several clauses of a predicate with an existential constraint | Each clause gives the existentially quantified variables the same types, and satisfies the existential constraints ("Semantics of type quantifiers", "Existential class constraints"); a predicate may have several clauses | `:- some [T] pred multi(ab::in, T::out) is det => sh(T).` with `multi(a, 1). multi(b, 2).` is a mode error in mmc: "mode mismatch in disjunction. The variable `TypeClassInfo_for_sh' is ground in some branches but not others". mmc makes the typeclass_info in each clause, and gives it back once after their switch, under a variable that only one branch binds. One clause, an if-then-else in one clause, or no constraint (the type_info is made in every branch) is accepted. No GitHub issue | Not followed: merkc accepts it, and each clause gives the typeclass_info for its own proof (`polymorphism/existential-clauses.m`); not compared with mmc. The generator gives existentially typed predicates one clause |
| The quotient of the least integer by -1 | `//` and `rem` are `det` and throw only for a zero divisor; `X rem Y = X - (X // Y) * Y` (library manual, `int`) | With the operands known, mmc folds `min_int // -1` to `min_int` and `min_int rem -1` to 0. With them computed, as from a `no_inline` predicate, the program dies of SIGFPE, the x86-64 division's trap, for `//`, `rem`, `div` and `mod`, and for `int8` and the other signed types alike. No report found among the GitHub issues | The manual: it wraps, to `min_int` and 0, as mmc folds it, wherever the operands come from (`test/CodeGen/arithmetic.m`) |
| Negating a float zero | `- X` is unary minus (library manual, `float`), which in IEEE arithmetic makes 0.0 into -0.0 | `-Z`, with `Z` = 0.0, is 0.0, while `Z * -1.0` is -0.0: mmc's negation is `0.0 - X`. `max` and `min` decide -0.0 and NaN as `X >= Y` and `X =< Y` do, `round(X)` is `floor(X + 0.5)`, and `float.pow` multiplies by squaring, rounding as that does | mmc, as these are what programs print (`test/CodeGen/float-math.m`) |
| Mode inference of a unique array argument | Modes are inferred for a predicate without mode declarations with `--infer-modes` (user's guide); nothing restricts inferring unique modes | `zero(I, !A) :- ( if I < 0 then true else !A ^ unsafe_elem(I) := 0, zero(I - 1, !A) ).`, declared `:- pred zero(int, array(int), array(int)).`, called with an array from `array.init`, is "unique-mode error: the called procedure would clobber its argument, but variable `STATE_VARIABLE_IO_0' is still live", in a clause for `zero(di, (ground >> not_reached), out(not_reached))`: the array's inst at the call is `ground`, and the variable named is not one of that clause's. The same for the translation of `saxpy`'s loop written by hand. No GitHub issue | Not mmc: merkc infers `zero(di, di, uo)`, which is what a loop that updates an array in place translates to (Loops, "Translation"). The message's variable is an mmc bug either way |
| Mode inference of a unique argument that a choice point makes mostly unique | Not described: an inferred unique argument not used after the call is `di` (Overton, 3.4.2), and a value bound before a goal that can be backtracked into is mostly unique after it (reference manual, "Unique modes") | `mloop([], []). mloop([X \| Xs], [Y \| Ys]) :- ( Y = X ; Y = X * 10 ), mloop(Xs, Ys).`, called as `mloop([1], L)` from a `multi` predicate, makes `mloop(di, uo)`, whose recursive call gets the tail mostly unique, and mmc aborts: "Software Error: predicate `check_hlds.modes.modecheck_queued_proc'/8: Unexpected: found detism error". With `[1, 2]`, a ground term of five functors, which mmc builds as a static term, so shared, it infers `mloop(in, out)` and the program runs. The same for a do loop's translation with a body that has several solutions. No GitHub issue | Not mmc: where uniqueness checking finds such an argument mostly unique at a call of an inferred procedure, mode, determinism and uniqueness checking run again with it inferred shared, `in`, and that run is kept if it has fewer errors (Mode inference). The abort is an mmc bug |
| Comparing terms that hold closures | Unifying higher-order terms is an error; "indirect attempts (via polymorphic predicates ...) may result in an error at run-time rather than at compile-time" ("Higher-order") | A comparison or unification that reaches a closure ends the program with "Merkurius runtime: called compare/3 for \`pred' type" (or "unify/2"), status 1, for a function's closure too: `compare(R, P, P)`, `compare(R, [F, F], [F])`. But `compare(R, [F], [F])` gives `(=)`: the two lists are one cell, and a term is equal to itself without looking inside. No GitHub issue | mmc's message and status; not its shortcut, which depends on which terms its optimizations merge. merkc always reaches the closure (`test/CodeGen/closure-values.m`) |
| Clauses for one mode in an instance | An instance's clauses "are just like the clauses used to define ordinary predicates or functions" ("Instance declarations"), which may be for one mode ("Different clauses for different modes") | `(step(X::in, Y::out) :- Y = X + 1)` in an instance is an error for each argument: "undefined symbol \`::'/2", and "undefined symbol \`in'/0": mmc reads `X::in` as a term there. No GitHub issue | mmc: an error, once for the clause (`Semantics/modes/clauses-for-one-mode-errors.m`). The manual cannot be followed as written: clauses for one mode make a predicate impure unless a `promise_equivalent_clauses` or `promise_pure` pragma names it, and no pragma can name one instance's method. Nothing is lost: `pred(m/N) is p` in the instance, with `p`'s clauses for each mode and the pragma for `p`, does the same |
| A negative precision from an input in `string.format` | "The implementation uses the sprintf() function in C grades" (library manual, `string`), and a precision may be `.*`; C reads a negative one as if there were none | `format("%.*d|%.*f", [i(-1), i(5), i(-1), f(1.5)])` gives `%.0-1ld|%.0-1f`, the C format that mmc made with the number in it, not a conversion. A negative width from `*` is left-justified, as in C. No GitHub issue | C: the precision is absent, giving `5|1.500000` |
| An instance for an abstract equivalence type | "The types in an instance declaration must not be abstract types which are elsewhere defined as equivalence types" ("Instance declarations") | An instance for a type that another module exports abstractly and defines as `== int` is accepted, and its method runs. No GitHub issue | mmc (`type-classes/instance-declarations/run-abstract-equivalence.m`) |
| A constraint without a variable | "Each type class constraint in a predicate or function declaration must contain at least one variable" ("Type class constraints on predicates and functions") | `:- pred p(int::out) is det <= c(int).` is accepted, and the program runs. No GitHub issue | mmc (`type-classes/type-class-constraints-on-predicates-and-functions/run-ground-constraint.m`) |
| The order of type quantifiers | "If both universal and existential quantifiers are present, the universal quantifiers must precede the existential quantifiers" ("Syntax for explicit type quantifiers") | `some [T2] all [T3] pred foo(...)` is accepted, as are several quantifiers of each kind in any order, such as `all [T1] some [T2] all [T3]`. No GitHub issue | mmc (`existential-types/syntax-for-explicit-type-quantifiers/run-quantifier-order.m`) |
| A nested submodule's `end_module` | "`:- end_module` declarations for nested submodules are mandatory, not optional, even if the nested submodule is the last thing in the source file" ("Nested submodules") | A nested submodule that is the last thing in the file and has no `end_module` is accepted, and the program runs. No GitHub issue | mmc, once nested submodules are implemented (`modules/nested-submodules/nyi-no-end-module.m`) |
| Reserved mode names | `=`, `>>`, `any_func`, `any_pred`, `func`, `is` and `pred` are reserved, and "user defined insts and modes may not have names that have meanings in Mercury" ("Insts, modes, and mode definitions") | Only `>>` and `is` are rejected, "the mode name \`>>' is reserved for the Mercury implementation". `:- mode (=) == in.`, `any_func`, `any_pred`, `func` and `pred` are accepted, and a predicate with an argument of each mode compiles and runs. Every reserved inst name is rejected. No GitHub issue | mmc (`Semantics/modes/definitions.m`) |
| A range from `min_int` | `Lo .. Hi = [Lo, Lo + 1, ..., Hi] if Lo =< Hi, and [] otherwise` (library manual, `list`) | `min_int .. min_int` and `min_int .. min_int + 1` never return: the program grows until memory runs out (4 GB under `ulimit -v`, 380 GB without). `min_int + 1 .. min_int + 2` and `max_int - 1 .. max_int` are right. No GitHub issue | The manual: `[-9223372036854775808, -9223372036854775807]` (`CodeGen/list-library.m`) |
| An exported type's equality predicate that is not exported | "If the type is exported the equality predicate must also be exported", and the comparison predicate likewise ("User-defined equality and comparison") | An exported type whose equality predicate is declared in the implementation section is accepted, and unifications in an importing module call it. No GitHub issue | mmc (`user-defined-equality-and-comparison/run-equality-not-exported.m`) |
| A `nondet` equality predicate | The determinism may be "more specific" than `semidet`, such as `det`, `failure` or `erroneous` ("User-defined equality and comparison"), which `nondet` is not | Accepted, with the warning that the declaration could be tighter if the body is `semidet`; a unification commits to its first solution. No GitHub issue | mmc (`user-defined-equality-and-comparison/run-nondet-equality.m`) |
| Bindings of a try goal seen after it | "Any variables bound by GOAL are visible in THENGOAL only", and "CATCHANYVAR is visible in the CATCHANYGOAL only" ("Exception handling") | `( try [] X = 1 then true ), io.write_int(X, !IO)` prints 1, as does a goal's binding where every catch throws; and with `try [] throw(5)`, a catch_any's `E` is bound after the try. A catch that succeeds without binding the variable is a mode mismatch, as the expansion is a disjunction of the then part and the catches. No GitHub issue | mmc (`exception-handling/run-goal-bindings-after.m`, `run-catch-any-after.m`, `reject-goal-bindings-after-catch.m`) |
| An else part of a try goal that cannot fail | "The "else" part is mandatory if GOAL may fail; otherwise it must be omitted" ("Exception handling") | Accepted with a `det` goal, and never run. With a then part that passes the goal's binding in a list, as `io.format("%d", [i(X)], !IO)`, mmc aborts: "merge_instmapping_delta_vars ... Unexpected: error merging var 6". No GitHub issue | mmc, but for the crash (`exception-handling/run-else-det.m`, `differs-else-det-format.m`) |
| A unique nonlocal of a try goal | "The non-local variables of GOAL must not have an inst equivalent to unique, mostly_unique or any, unless they have the type io.state" ("Exception handling") | Accepted: `try [] array.set(0, 7, A0, A1)` with a unique `A0`. An io state in a goal without an `io` parameter is the error, "STATE_VARIABLE_IO_0 has instantiatedness ground, expected unique", as the manual's "GOAL may not perform I/O" says. No GitHub issue | mmc: only io states are shared in such a goal (`exception-handling/run-unique-nonlocal.m`, `reject-io-without-parameter.m`) |
| A try goal in a lambda expression | A try goal is a goal ("Exception handling"), which a lambda expression's body may be | mmc aborts: "simplify_goal_expr ... Unexpected: try_goal". No GitHub issue | The manual (`exception-handling/differs-lambda.m`) |
| An int beyond 32 bits to `char.from_int` | `to_int(out, in)` "fails for integer values outside of the Unicode range" (library manual, `char`) | Only the int's low 32 bits count: `from_int(0x100000041, C)` gives `'A'`, and `from_int(min_int, C)` gives `char.det_from_int(0)`; `-1`, `0x110000`, `max_int` and `0x80000041` fail. `to_int(out, in)` and `det_from_int` alike. No GitHub issue | mmc, as programs could depend on it (`CodeGen/char-library.m`) |
| `string.string` of a 64-bit integer | `string(X)` "returns a canonicalized string representation of the value X using the standard Mercury operators" (library manual, `string`) | It quotes a value of `int64` or `uint64`, alone or inside a term: `string(0u64)` is `'0u64'` and `string([3u64])` is `['3u64']`, which read back as atoms, though `io.write` writes `0u64`, and `string` of the narrower sized integers and `uint` is unquoted. No GitHub issue | The manual, as `io.write` writes them (`CodeGen/string-string.m`) |
| A mode with neither clauses nor a `foreign_proc` | Not described: a predicate is defined by clauses or, for each mode, a `foreign_proc` ("pragma foreign_proc") | Of a predicate whose other mode has a `foreign_proc` for C, the mode is inferred `failure`: declared `det`, it is a determinism error at its mode declaration, "inferred failure"; declared `semidet`, it fails at run time. No GitHub issue | mmc (`foreign-language-interface/pragma-foreign-proc/reject-empty-det-mode.m`, `run-empty-mode-fails.m`) |
| Clauses and a `foreign_proc` of a predicate with several modes | "Any clauses for a predicate are ignored when compiling to a backend that has a `foreign_proc` for it"; purity is said only of the `foreign_proc` ("pragma foreign_proc") | Impure unless promised pure or `promise_equivalent_clauses`, as clauses for each mode are ("Impurity"), even though the `foreign_proc` is `promise_pure`. With one mode, the `foreign_proc` is used and the predicate is pure. No GitHub issue | mmc (`pragma-foreign-proc/reject-mixed-impure.m`, `run-clauses-and-foreign-proc.m`) |
| `will_not_call_mm_tabled` with `will_not_call_mercury` | "A foreign_proc that will_not_call_mercury" may not have "either of these attributes", `may_call_mm_tabled` and `will_not_call_mm_tabled` ("Foreign code attributes") | Only `may_call_mm_tabled` is an error with it, "conflicting attributes in attribute list"; `will_not_call_mm_tabled` is accepted. No GitHub issue | mmc (`Parser/convert/foreign-errors.m`) |
| A `multi` or `nondet` `foreign_proc` | "A foreign_proc ... must not be ... multi or nondet" ("pragma foreign_proc") | Accepted if nothing calls it; a call aborts compilation, "ml_gen_foreign_proc ... unexpected code model". No GitHub issue | The manual (`Semantics/determinism/foreign-proc-nondet.m`) |
| A qualified constructor in `foreign_enum` | "The constructor names ... must not be module qualified" ("Using foreign enumerations in Mercury code") | `t.a` qualified with the type's own module is accepted, as `a`. No GitHub issue | mmc |
| `foreign_enum` of a type with parameters; `foreign_export_enum` of an imported type; `foreign_export` of a `semidet` or `cc_multi` procedure | Not forbidden, though "Using foreign enumerations" speaks of `t/0` types | All three accepted. merkc reports each as not yet implemented, after the checks the manual gives | mmc |
| `foreign_decl` and the other C pragmas in the interface | `foreign_decl` is not said to be implementation-only ("Adding foreign declarations") | An error, "`:- pragma foreign_decl' declaration in module interface"; `foreign_import_module` and `foreign_type` are accepted there (see "Pragmas in the interface section") | mmc (`adding-foreign-declarations/reject-interface.m`) |
| The manual's `foo(ImpurePred) = X1 + X2 :- impure ImpurePred(X1), impure call(ImpurePred, X2)` | Given as the example of impure higher-order calls ("Purity annotations on higher-order calls") | A mode error: the head's `X1 + X2` is a call of `int.+`, which may not wait past the impure goals that bind its arguments; only a head variable's unification may ("The goal could not be reordered, because it was followed by an impure goal"). The manual's `map` example, whose head is a construction, is accepted. No GitHub issue | mmc; the example is wrong (`impurity/impurity-semantics/reject-function-application-in-head.m`) |
| An exported solver type whose representation type or equality predicate is not exported | "If a solver type is exported, then its representation type, and, if specified, its equality and/or comparison predicates must also exported from the same module" ("Solver type definitions") | Accepted. No GitHub issue | mmc |
| A solver type definition without a `constraint_store` | "The `constraint_store` attribute is mandatory" ("Solver type definitions") | Accepted; only `representation` is required. No GitHub issue | mmc (`solver-types/solver-type-definitions/nyi-representation-functions.m`) |
| Two of `terminates`, `does_not_terminate` and `check_termination` for one predicate | Nothing is said of them together ("Termination analysis") | An error for each pair, "`:- pragma check_termination' declaration conflicts with previous terminates pragma"; the same pragma twice is accepted. No GitHub issue | mmc (`implementation-dependent-extensions/termination-analysis/reject-*-and-*.m`) |
| `fast_loose` with `specified` in one tabling pragma | Each is described as an attribute; nothing is said of both ("Tabled evaluation") | An error, "duplicate argument tabling methods attribute": both say how arguments are looked up. No GitHub issue | mmc (`tabled-evaluation/reject-two-lookups.m`) |
| An empty `require_feature_set` in the interface | "A `pragma require_feature_set` may only occur in the implementation section of a module" ("Feature sets") | Accepted; one that names a feature is "`:- pragma require_feature_set' declaration in module interface" | The manual: the empty one has no effect, so the difference is only whether a misplaced pragma is reported (`Semantics/pragmas/not-in-mmc-grade.m`) |
| A `multi` or `nondet` fact table | "The `--high-level-code` back-end does not support `pragma fact_table` for procedures with determinism `nondet` or `multi`" ("Fact tables") | In the hlc.gc grade, a crash, "ml_gen_foreign_proc ... Unexpected: unexpected code model", not an error. No GitHub issue | merkc: fact tables are not yet implemented, in any mode |
| A DCG if-then without an else | A DCG if-then-else is `if CONDGOAL then THENGOAL else ELSEGOAL`, and the else part is not optional ("DCG-goals") | `p --> ( if [1] then [2] )` is accepted, with `[]` as its else: `p([3], L)` succeeds with `L = [3]`. `( [1] -> [2] )` there is "`->' without `;'", and an if-then without an else outside a DCG body is "malformed if-then-else". No GitHub issue | mmc (`Conformance/syntax/dcg-goals/run-if-then-without-else.m`) |

Reports checked and found not to be mmc bugs: GitHub issue 31, "Lambda scoping error", which was the debugger's query translation; the same code compiles in a module. It shows a warning that quantification should give too, "variable `W` has overlapping scopes", when a lambda's argument has the name of a variable outside it.

### mmc bugs to report

The mmc 22.01.9 bugs found so far, to report to the Mercury developers once each has a small reproducer. The register above has the evidence for each; a row's name is given in quotes. Each was searched for among the GitHub issues when it was found. Those marked *test* have a reproducer in merkc's tests already; for the others, a small one is still to be written. Add each new one here when it is recorded in the register.

**Wrong at run time**

- **Comparing a NaN does not throw** ("Comparing a NaN"). `compare(R, N, 1.0)` gives `(=)`, against the manual's "must throw", and one that does stop, through a `type_info`, ends the program where `try` cannot catch it. The same two floats give either, by whether the compiler knew the type. Not reported.

- **An ambiguity goes unreported in a clause with many overloaded symbols** ("Overloading in a clause with many overloaded symbols"). The same goal means either of two things, or is an error, by how much else the clause overloads. Not reported.

- **A negative precision from an input in `string.format` writes the C format** ("A negative precision from an input in `string.format`"). `format("%.*d", [i(-1), i(5)])` gives `%.0-1ld`, where C, which the manual says the implementation uses, gives `5`. Not reported.

- **A range from `min_int` never returns** ("A range from `min_int`"). `min_int .. min_int` runs until memory runs out, where the manual gives `[min_int]`. Not reported. *test*: `CodeGen/list-library.m`.

- **`char.from_int` keeps an int's low 32 bits** ("An int beyond 32 bits to `char.from_int`"). `from_int(0x100000041, C)` succeeds with `'A'`, where the manual says an int outside the Unicode range fails. Not reported. *test*: `CodeGen/char-library.m`.
- **`string.string` quotes 64-bit integers** ("`string.string` of a 64-bit integer"). `string(0u64)` is `'0u64'`, which reads back as an atom, where `io.write` writes `0u64`. Not reported. *test*: `CodeGen/string-string.m`.

**Unsound: programs that are accepted, but are wrong**

- **Uniqueness of a value an if-then-else's condition makes from one its else part needs** ("A value an if-then-else's condition makes from one the else part needs"). `( if T4 = T0, updu(1, T4, T5), 1 > 2 then T = T5 else T = T0 )`, with `T0::di`, is accepted, though the else part uses `T0` after `updu` clobbered it. Not reported. *test*: `Semantics/uniqueness/sound.m`.
- **Uniqueness of values used after an if-then-else** ("A value used after an if-then-else"). Backtracking into a condition or a then part that can succeed more than once runs what follows again, but `( if m(X), X > 1 then Y = X else Y = 0 ), updu(Y, T0, T)` is accepted in a `multi` procedure. Not reported. *test*: `Semantics/uniqueness/sound.m`.
- **An array clobbered in a negation** ("An array clobbered in a negation"). `not (A1 = A0 ^ elem(0) := 7, A1 ^ elem(0) = 3), A = A0`, with `A0::array_di`, is accepted, and `A`'s element 0 is then 7, where `A0`'s was 1. Not reported. *test*: `Semantics/uniqueness/negation-ui.m`.
- **A named unique inst kept unique across an `in` call** ("A named unique inst passed to an `in` argument"). `cp(P0, Q), pdi(P0, P)` is accepted for `P0` of a named inst `up == unique(p(unique, unique))`, though `pdi` destroys what `Q` refers to. Not reported. *test*: `Semantics/modes/shared-named-inst.m`.
- **A unique value put in a term stays unique** ("A construction's argument used after"). `P = p(T0, t(2)), updu(1, T0, T), gp(P)` is accepted with `T0::di`. No run-time effect yet, as mmc does not reuse such values. Not reported. *test*: `Semantics/uniqueness/aliased.m`.

- **A lambda expression clobbers what its caller keeps for backtracking** ("A lambda expression's mostly clobbered argument"). `P = (pred(X::(unique >> mostly_clobbered), Y::out) is det :- updu(2, X, Y)), P(A, C)` is accepted. No run-time effect yet, as mmc does not reuse such values. Not reported. *test*: `Semantics/uniqueness/lambda-clobbered.m`.

- **A constructed unique value stays unique across an `in` call after a `ui` call** ("A constructed unique value passed `in` after a `ui` call"). `T0 = t(1), ui(T0), wrap(T0, L), T = T0`, with `T::uo`, is accepted, though `L` holds the same value. Not reported. *test*: `Semantics/uniqueness/ui-then-in.m`.

**Crashes**

- **Determinism analysis of a unification of higher-order values** ("A crash in determinism analysis"): "det_infer_unify ... complicated_unify but no fail context". Not reported.
- **Coercing an imported abstract type** ("Coercing an abstract type"): "build_type_param_variance_restrictions ... Unexpected: not du type". Not reported.
- **Unresolved predicate overloading after type ambiguities** ("Unresolved predicate overloading after type ambiguities"): "find_matching_pred_id ... Unexpected: unresolvable predicate overloading". Not reported.
- **Mode analysis of a coerce through a tuple parameter** ("A coerce through a tuple parameter"): "modecheck_coerce_from_ground_make_bound_functor ... missing constructor for result type". Not reported. *test*: `Semantics/types/coerce/tuple-parameter.m`.
- **Merging branches that leave a variable partly free** ("A unification of two partially instantiated terms after branches"): "merge_instmapping_delta_vars ... error merging var 7". Not reported. *test*: `Semantics/modes/merge-crash.m`.
- **Calling a `multi` or `nondet` `foreign_proc`** ("A `multi` or `nondet` `foreign_proc`"): "ml_gen_foreign_proc ... unexpected code model", where the manual makes the `foreign_proc` itself an error. Not reported. *test*: `Semantics/determinism/foreign-proc-nondet.m` (merkc's error).
- **A `multi` fact table in the hlc.gc grade** ("A `multi` or `nondet` fact table"): the same crash, "ml_gen_foreign_proc ... unexpected code model", where the manual says the high-level back end does not support it. Probably the same bug, as the fact table becomes a `foreign_proc`. Not reported. The reproducer: `:- pred age(string, int). :- mode age(out, out) is multi. :- pragma fact_table(age/2, "ages").`, called.
- **Mode analysis with constrained insts**: "check_hlds.modecheck_util.add_constrained_inst/4: Unexpected: SubInst differs", on `modes_25_24.m` from `generate-mode-programs.py --seed 25`. Not in the register yet, and not reduced. Not reported.
- **A try goal in a lambda expression** ("A try goal in a lambda expression"): "simplify_goal_expr ... Unexpected: try_goal". Not reported. *test*: `exception-handling/differs-lambda.m`.
- **An else part of a try goal that cannot fail, with the goal's binding in a list** ("An else part of a try goal that cannot fail"): "merge_instmapping_delta_vars ... error merging var 6". Not reported. *test*: `exception-handling/differs-else-det-format.m`.
- **Unifying values of a type with existential constraints** ("Unifying values of a type with existential constraints"): a determinism error in mmc's own `__Unify__`, and in a larger module a crash in "modecheck_queued_proc ... found detism error". Not reported.

**Wrong errors or wrong code**

- **A unification of two unique constants** ("A unification of two unique constants"): with `t ---> c(int) ; kk`, `S = kk, D = kk, ( if S = D then ... )` is a mode error, or a determinism error, in mmc's own `__Unify__` for `t`. Not reported. *test*: `CodeGen/unify-unique-constants.m`.
- **Mode inference loses an array's uniqueness** ("Mode inference of a unique array argument"): a recursive predicate that updates an array in place, with its types declared and its modes inferred, is a unique-mode error, which names a variable, `STATE_VARIABLE_IO_0`, that is not in the clause. Not reported.
- **Mode inference aborts on a unique argument backtracked over** ("Mode inference of a unique argument that a choice point makes mostly unique"): a recursive `multi` predicate without declarations, called with a small literal list, aborts the compiler with "Unexpected: found detism error". Not reported. *test*: `CodeGen/inferred-shared.m`.

- **Type inference reports the first pass's errors** ("Errors during type inference"), and **does not reach a fixpoint** ("A fixpoint of type inference") for `f(H1, _, H3) = H4 :- H4 = f(H3, {H1}, H1)`. Not reported.
- **Overlapping instances through a repeated variable** ("Instances that overlap through a repeated variable"): `d(p(A, B))` and `d(p(A, A))` pass mmc's checks, and the C compiler then rejects the generated code. Not reported.
- **An abstract imported type as a supertype** ("An abstract type as a supertype") is accepted. Not reported. *test*: `Semantics/types/subtypes/abstract-supertype.m`.
- **A conditional expression in a term assigned to an unused variable** ("A conditional expression in a term assigned to an unused variable"): a spurious mode error. Reported as GitHub issue 120, closed by its reporter without an answer.
- **A partially instantiated term unified with a bound one** ("A partially instantiated term unified with a bound one"): a mode error in mmc's own `__Unify__`. Reported as GitHub issue 74, open.
- **Several clauses with an existential constraint** ("Several clauses of a predicate with an existential constraint"): `multi(a, 1). multi(b, 2).`, with `=> sh(T)`, is "mode mismatch in disjunction" for mmc's own `TypeClassInfo_for_sh`. Not reported. *test*: `Semantics/polymorphism/existential-clauses.m` (merkc's version); the reproducer is that test's `multi`.
- **The type_info of a type variable constrained inside a type** ("A type variable whose first constraint has it inside a type"): with `<= sh(list(T))`, T's type_info is `list(T)`'s, so `type_of(X)` for an `int` is `list.list(int)`, and `io.write(X)` aborts the program. Not reported. *test*: `Semantics/polymorphism/constrained-types.m` (merkc's sound version); the reproducer is that test with `type_name(type_of(X))`.

- **The quotient of the least integer by -1** ("The quotient of the least integer by -1"): `min_int // -1`, `rem`, `div` and `mod` kill the program with SIGFPE when the operands are computed, though mmc folds them to `min_int` and 0 when they are known, and the manual makes them `det`. Not reported. *test*: `CodeGen/arithmetic.m` has merkc's result.

**The reference manual**

- `:- mode in ^ in = out is semidet` ("`:- mode in ^ in = out is semidet`"): the example is wrong; `in ^ elem(in) = out` is what it means.
- "Limitations of the current implementation" says nested unique modes cannot be used ("Nested unique modes"), but mmc accepts them.
- `mostly_unique(...)` is accepted by mmc, but not described ("`mostly_unique(...)`").
- "Instance declarations" forbids an instance for an abstract type defined elsewhere as an equivalence type, and "Type class constraints on predicates and functions" a constraint without a variable, but mmc accepts both ("An instance for an abstract equivalence type", "A constraint without a variable").
- "Syntax for explicit type quantifiers" says universal quantifiers must precede existential ones, but mmc accepts them in any order, several of each ("The order of type quantifiers").
- "Nested submodules" says a nested submodule's `end_module` is mandatory even at the end of the file, but mmc accepts one without it there ("A nested submodule's `end_module`").
- "User-defined equality and comparison" says an exported type's equality and comparison predicates must be exported, and that the determinism may only be more specific than `semidet`, but mmc accepts a predicate that is not exported and a `nondet` one ("An exported type's equality predicate that is not exported", "A `nondet` equality predicate").
- The same section's `set_compare_2` example, `builtin.compare(Result, list.sort(List1), list.sort(List2))`, is a type error in mmc: `list.sort(List1)` can also be a closure of `list.sort/2`, so the call is ambiguous. `list.sort(List1, Sorted1)` and so on is what it means. *test*: `user-defined-equality-and-comparison/run-set-compare.m`.
- Five of the seven reserved mode names are accepted by mmc as a mode's name ("Reserved mode names"). Either the list is too long or mmc does not check it.
- "Exception handling" says GOAL's bindings are visible in THENGOAL only and CATCHANYVAR in CATCHANYGOAL only, that the else part must be omitted if GOAL cannot fail, and that GOAL's nonlocals must not be unique unless they are io states, but mmc lets the goals after the try see what every branch binds, accepts the else part, and accepts a unique array ("Bindings of a try goal seen after it", "An else part of a try goal that cannot fail", "A unique nonlocal of a try goal").
- An instance's clauses are said to be just like a predicate's, but mmc rejects clauses for one mode there ("Clauses for one mode in an instance"). The manual is unclear rather than mmc wrong: its rule for such clauses needs a pragma that cannot name an instance's method. *test*: `Semantics/modes/clauses-for-one-mode-errors.m`.

### OpenMP directives

- **Definitions from LLVM.** Directive and clause kinds, and which clauses each directive allows, come from `llvm/Frontend/OpenMP/OMP.td`, which Clang and Flang share. Our directives therefore use the same `llvm::omp` kinds that the `omp` dialect's lowering already understands.
- **Syntax.** `%$omp` is followed by a directive in its Fortran spelling, such as `parallel do`, and then its clauses, which may be separated by commas, as in Fortran. Each continuation line begins `%$omp&`. A directive's last name may take arguments, as `critical(Name)` does. A clause is a name, perhaps applied to arguments, as in `nowait`, `private(X, Y)` or `schedule(dynamic, Chunk)`. Arguments are Mercury terms, read by the term reader, so `:` separates modifiers from a list as in Fortran: `map(always, to: A)`. A map clause may map a section of an array, `A(Lo .. Hi)`, with Mercury's inclusive range operator (Language extensions, "Target regions"). As in mmc, an operator before an infix operator must be in parentheses, so a reduction with a list is written `reduction((+) : X)`. Over a fold, the accumulator is the reduction's variable, so `reduction(+)` is the usual form. Two clauses of our own, `index(I)` and `upper(N)`, name the induction variable and the inclusive bound of a self-recursive counted loop (Language extensions). The directive covers the goal that follows it.
- **Fortran's spellings.** The directive is the longest run of names that OMP.td knows, as in Flang. A directive that OMP.td has only for C, such as `parallel for`, is an error that names the Fortran form, `parallel do`.
- **Attachment.** The term reader attaches a directive token to the term after it, read as one conjunct. The converter accepts the annotation only where that term is a goal. There it builds an `OmpGoal`, which holds the directive and its goal, as Clang's `OMPExecutableDirective` holds its associated statement; desugaring turns it into a directive `Scope`. Anywhere else, such as before a clause head, inside a data-term or in a DCG body, the directive draws a warning and is ignored.
- **Parse tree.** `convert-omp.cpp` reads the directive token's own tokens into an `OmpDirective` node, which holds the directive's kind, its arguments and its clauses. Flang has a parse-tree class for each clause, generated from OMP.td, whose fields are Fortran's expressions and object lists. We follow it for the clauses that later passes use: `schedule`, `reduction` and `map` have nodes of their own, with their modifiers, kinds and map types as enums, and a map clause's objects are `OmpMapObject`s, each a variable with the bounds of its section, if it has one. Every other clause of OMP.td is an `OmpGenericClause`, with its kind, its modifiers and its arguments as data-terms, for semantic analysis to interpret. A clause gets a node of its own when a pass needs one.
  - **Tokens.** A directive's nodes index the directive's own tokens, not the file's. The exact unparser prints a directive by unparsing its node over those tokens, so test 2 checks directives as it checks the rest of the file. The canonical unparser prints a directive as written, on a line of its own at the indentation of its goal, with its continuation lines at the same indentation.
  - **Variables.** A directive's variables are numbered as the item's, so `index(I)` names the same variable as the `I` of its goal.
- **Checking** is part of semantic analysis: the clauses must be allowed on the directive in the OpenMP version in use (`isAllowedClauseForDirective`), the associated goal must be a loop the compiler can form, and the clauses must make sense for it. For now, MLIRGen checks a `parallel do` loop's form, since it has the loop's translation and determinism at hand (Language extensions, "Loops", Translation).
- **Decomposition** (implemented). MLIRGen breaks each directive into its leaf constructs, `parallel do` into `parallel` and `do`, each with the clauses that apply to it, by LLVM's `ConstructDecompositionT`, as Flang (`flang/lib/Lower/OpenMP/Decomposer.cpp`) and ClangIR (`CIRGenOpenMPConstructDecomposition.h`) do. `lib/CodeGen/Decomposer.cpp` follows ClangIR's: a clause is converted only as far as the algorithm reads it, its objects are variables by name and its expressions data-terms, and each leaf keeps the clauses of the directive it got, so a leaf's generator reads them from the parse tree; the clauses the decomposition adds, which OpenMP implies, such as `shared` on `parallel` for a reduction's variable, are listed apart. A loop's counter is the decomposition's iteration variable. A clause that no leaf allows in the OpenMP version in use is an error, "the map clause is not allowed on the parallel do directive", the check of `isAllowedClauseForDirective`. Merkurius's own `index` and `upper` take no part. Each leaf but the innermost is `omp.combined`, as Flang marks it. Which clauses each leaf takes, in each kind of construct generated (parallel loops, `teams distribute` loops in GPU processes, target regions and target data regions), is listed in `include/merkurius/CodeGen/OpenMPClauses.h`, as ClangIR's `OpenMPClauseEmitter::emitNYI` lists them: those handled, and those not yet implemented, which are reported with their leaf, as "the collapse clause of the do directive". A unit test (`unittests/CodeGen/OpenMPClausesTest.cpp`) checks that the two lists of a leaf are disjoint and are together every clause that some OpenMP version allows on it, so that a clause a later OpenMP adds is a decision rather than an oversight. Of a loop's clauses, `reduction` is generated on the `do` and `teams` leaves the decomposition puts it on, with the `map` it implies on `target` (Language extensions, "Loops", Parallel do, *Reductions*), which written in the directive is not handled yet; `schedule` on `do`; `device` on `target`; and `private` is checked rather than generated (Language extensions, "Loops", Under a parallel directive): a variable that occurs only in the body, or the for's counter, draws the warning that naming it is redundant, and a shared one, a value carried from one iteration to the next or a name not in the body is an error. An added `shared` needs nothing, since the variable is shared already.
- **Without `-fopenmp`** the lexer leaves directive lines as comments, so the program's meaning is that of the sequential program, which is also what mmc compiles.

### Modules and interface files

- **Modules.** Interface and implementation sections, nested and separate submodules, and the 22.01 visibility rules for `import_module` and `use_module`.
- **Our own interface-file format,** not Melbourne's `.int`/`.opt`. It serializes the exported declarations' parse-tree nodes, with the signatures semantic analysis inferred or checked: types and their representation, insts, modes, predicate and function signatures with modes and determinism, type classes and instances. The module loader reads them back into the same parse-tree types, so imported and local declarations look alike to semantic analysis.
- **Type fingerprints.** Each exported type gets a fingerprint of its definition, stored in the interface file. The same fingerprints identify types in the distribution handshake (Distribution and wire format).
- **Optimization section.** An optional section carries the semantic forms of selected bodies, for intermodule inlining and specialization, and analysis results.
  - **What it exports.** A procedure's body goes in if the procedure is polymorphic, takes higher-order arguments or is small; otherwise only its signature does. Those are the bodies a caller gains from: without them a caller cannot specialize or devirtualize, and mmc without `--intermodule-optimization` calls `array.unsafe_lookup` out of line for each element. The interface section stays the export list: what the optimization section carries gives the importer's optimizer more to work with, and no new names to the importer's source.
  - **Two parts, two rebuild rules.** The signature part is the documented contract, and a change to it rebuilds every importer. The optimization section is the compiler's, and a change to a body in it rebuilds only the importers that inlined or specialized that body. The exception is a body exposed with `pragma inline`, which is part of the contract, as a C++ header is (Optimizations, "`pragma inline`"). This is designed, and depends on the interface-file format below; nothing reads or writes the section yet.
- **Build driver.** It computes module dependencies from imports and rebuilds only what changed, like `mmc --make` (Driver, Build mode).
- **Implementation so far.** Until there are interface files, the module loader reads an imported module's interface from its source. Name resolution needs only the declarations, as parse-tree nodes, and the source's interface section has them all; the interface-file format becomes necessary for what is not in the source, such as type representations, fingerprints and the optimization section, and for compiling against a library that ships without its source.
  - **Finding a module.** `name.m` is looked for in the importing module's directory, then the `-I` directories, then the library directory. A file whose `:- module` names another module is an error.
  - **What is loaded.** The interface section's items, except its imports, and, transitively, the modules that section imports and uses, since an imported module's declarations are resolved in its own scope. Its implementation's imports are not loaded. Every module but `builtin` imports `builtin` implicitly. Nested submodules are not loaded yet.
  - **The library** is declaration-only stubs of 13 modules (`library/`): `builtin`, `int`, `float`, `char`, `string`, `list`, `io`, `bool`, `maybe`, `pair`, `require`, `exception` and `univ`. Their declarations are those of the 22.01 library reference manual, which a module's interface must match for programs written for mmc to compile. The manual's comments are not copied. Declarations that need modules not stubbed yet are left out. `stm_builtin`, which mmc provides for `atomic` goals, is missing, because the manual does not document it.

### Running example

This fragment is followed through every stage below. mmc compiles and runs it, printing 30 for the array `[1, 2, 3, 4]`; to mmc the `%$omp` line is a comment.

```mercury
:- pred sum_squares(array(int)::in, int::in, int::out) is det.

sum_squares(A, N, Sum) :-
    %$omp parallel do reduction(+)
    int.fold_up(add_square(A), 0, N, 0, Sum).

:- pred add_square(array(int)::in, int::in, int::in, int::out) is det.

add_square(A, I, !Acc) :-
    array.unsafe_lookup(A, I, X),
    !:Acc = !.Acc + X * X.
```

**1. Source manager.** The file is read unchanged and given one provenance per byte, plus one for its end. `AllSources` maps each of them back to the file, line and column.

**2. Lexer.** The `add_square` clause becomes these tokens, one source line per row. With `-fopenmp`, the comment on line 4 is a directive, and becomes one token holding its own, with the text `parallel do reduction(+)`; without it, the line stays a comment. The `.` after `array` is followed by a name, so it is the qualification operator; the last `.` is followed by a newline, so it is the `end` token.

```text
name add_square · open_ct · variable A · comma · variable I · comma · name ! · variable Acc · close · name :-
name array · name . · name unsafe_lookup · open_ct · variable A · comma · variable I · comma · variable X · close · comma
name !: · variable Acc · name = · name !. · variable Acc · name + · variable X · name * · variable X · end

directive [ name parallel · name do · name reduction · open_ct · name + · close ]
```

**3. Term reader.** Precedence climbing gives one term per item: `:-` (300) is outermost, then `,` (500), `=` (800), `+` (1000), `*` (1100), and the state-variable prefixes `!`, `!.` and `!:` (1460). Variables are numbered in order of appearance, and the directive annotates the term that follows it.

```text
':-'( add_square(A, I, '!'(Acc)),
      ','( array.unsafe_lookup(A, I, X),
           '='( '!:'(Acc), '+'( '!.'(Acc), '*'(X, X) ) ) ) )
variables: A = 0, I = 1, Acc = 2, X = 3

':-'( sum_squares(A, N, Sum),
      <directive> int.fold_up(add_square(A), 0, N, 0, Sum) )
```

**4. Converter: parse tree.** Combinators turn each term into typed parse-tree nodes. Nothing is resolved yet: `+` and `*` are just functor terms, and `add_square(A)` could still be a constructor, a function call or a partial application.

```text
Clause add_square(A, I, !Acc)
├─ head  PredHead add_square [VarTerm A, VarTerm I, StateVarRef !Acc]
└─ body  Conjunction
         ├─ CallGoal array.unsafe_lookup [VarTerm A, VarTerm I, VarTerm X]
         └─ UnifyGoal
            ├─ StateVarRef !:Acc
            └─ FunctorTerm + [StateVarRef !.Acc, FunctorTerm * [VarTerm X, VarTerm X]]

Clause sum_squares(A, N, Sum)
└─ body  OmpGoal
         ├─ OmpDirective parallel do [OmpReductionClause +]
         └─ CallGoal int.fold_up [FunctorTerm add_square [VarTerm A], Literal 0,
                                  VarTerm N, Literal 0, VarTerm Sum]
```

**Round trip.** Unparsing this parse tree exactly gives back the source above, including the `%$omp` line and the blank lines. The fragment already follows the canonical layout, so canonical mode prints the same text. The fully parenthesized form prints `add_square` as follows, and parsing that gives the same tree:

```mercury
add_square(A, I, (!Acc)) :-
    (array.unsafe_lookup(A, I, X),
    ((!:Acc) = ((!.Acc) + (X * X)))).
```

**5. Desugaring: semantic form.** State variables become numbered variables (desugaring step 1). The nested arithmetic becomes one-functor unifications through a fresh variable, and constants become unifications too (steps 3 and 6). Quantification then records each goal's nonlocal variables (step 7). Nodes are numbered for `ProcInfo`, and each points back to the parse-tree node it came from.

```text
add_square(A, I, Acc_0, Acc_1) :-               came from
  #0 Conj                                       Conjunction
  #1   Call  array.unsafe_lookup(A, I, X)       CallGoal
  #2   Unify Acc_1 = +(Acc_0, V_1)              UnifyGoal
  #3   Unify V_1 = *(X, X)                      FunctorTerm *(X, X)

sum_squares(A, N, Sum) :-
  #0 Scope omp parallel do, reduction(+)        OmpGoal
  #1   Conj                                     CallGoal
  #2     Unify V_1 = add_square(A)              FunctorTerm add_square(A)
  #3     Unify V_2 = 0                          Literal 0 (first)
  #4     Unify V_3 = 0                          Literal 0 (second)
  #5     Call  int.fold_up(V_1, V_2, N, V_3, Sum)  CallGoal
```

**6. The two trees after name resolution.** Semantic analysis adds the "refers to" links beside the "came from" links. Neither tree contains the other: the parse tree is the trunk that holds every declaration and clause, and each clause's semantic form hangs off it with its own leaves, which are variables and inline literals.

```text
Parse tree (trunk)                                  Semantic form of add_square's clause
------------------                                  ------------------------------------
PredDecl array.unsafe_lookup (imported) <-refers to-- #1 Call  array.unsafe_lookup(A, I, X)
PredDecl int.+ (a function, imported)   <-refers to-- #2 Unify Acc_1 = +(Acc_0, V_1)
PredDecl int.* (a function, imported)   <-refers to-- #3 Unify V_1 = *(X, X)
Clause add_square (as written)
  ├─ CallGoal …                        <-came from-- #1
  ├─ UnifyGoal …                       <-came from-- #2
  └─ FunctorTerm *(X, X)               <-came from-- #3
```

**7. What happens next, for orientation** (Semantic analysis):

- **Types.** `A` has type `array(int)`, and every other variable `int`. In `sum_squares`, `#2` resolves to a closure of `add_square/4` with one argument supplied, and `#5` to `int.fold_up`.
- **Modes.** In `add_square`'s only mode, `#2` needs `V_1`, which `#3` produces, so the `ProcInfo` order is `#1, #3, #2`. `#3` and `#2` are calls of the functions `int.*` and `int.+`, and the procedure is `det`.
- **MLIR.** `#1` becomes `merk.call` with a type-info operand for `int`, `#3` becomes `arith.muli`, `#2` becomes `arith.addi`, and `Acc_1` is the procedure's result. In `sum_squares`, `#2` becomes `merk.closure`, and the directive scope becomes `omp.parallel` around `omp.wsloop` over `omp.loop_nest`, with `reduction(+)`.

## Semantic analysis

Semantic analysis decides what the program means: what each name refers to, every type, which way each unification runs, which procedures exist, and the determinism of every goal. It runs on the AST, resolving names in the parse tree and analysing the semantic form, and ends where MLIR generation begins. ClangIR is the model for that boundary, with `merk` in the role of CIR; Flang is the model for keeping results beside the parse tree instead of rewriting it. Mode and determinism analysis belong here rather than in an MLIR dialect, for three reasons:

- **No SSA before modes.** Before mode analysis, a unification has no direction, so values cannot be in SSA form. A dialect for this stage would hold variables as memory slots, like `alloca` before mem2reg, and would amount to the AST in another syntax.
- **Diagnostics.** Mode errors are Mercury's hardest diagnostics to explain, and they are best reported against the source structure.
- **Inference.** Inferring modes and determinism for local predicates iterates over the call graph, which is simplest on the AST.

### What semantic analysis writes

Semantic analysis never changes the structure of the parse tree or of the semantic form. One semantic form serves every procedure of a predicate, so it cannot be rewritten for any one of them: `X = f(Y)` can construct in one mode and deconstruct in another. Results go to three places instead: annotation slots on AST nodes, for results that hold in every mode; the predicate's declaration, for what is inferred about the predicate as a whole; and one `ProcInfo` per procedure, for results that differ between modes.

| Written to | What | Written by | Used by MLIR generation for |
| --- | --- | --- | --- |
| Names in the parse tree | The declaration each name resolves to | Name resolution | Nothing; it serves diagnostics and tooling, such as go-to-definition |
| `Unify` and `Call` nodes of the semantic form | The constructor, function or predicate chosen by overload resolution | Type checking | The constructor of `merk.construct`, `merk.deconstruct` and `merk.switch` arms; the callee of `merk.call` |
| Variables of the semantic form | Their types | Type checking | The MLIR type of each value |
| Goals of the semantic form | Purity | Purity checking | An `impure` attribute on calls, so optimizations neither move nor delete them |
| `PredDecl` | Inferred types, modes and determinism, and the list of the predicate's procedures | Type, mode and determinism inference | One `merk.proc` per procedure |
| New implicit declarations | Each type's unify and compare procedures, field selection and update functions, and the predicates behind `:- mutable` and `:- process` | Type checking and desugaring | Emitted like user predicates |
| `ProcInfo`, one per procedure | Conjunction order, unification kinds, the procedure chosen for each call, implied-mode tests, the variables each branching goal binds, switches, determinism, commits, type-info sources, and which arguments are consumed (`di`) | Mode, switch, determinism, uniqueness and polymorphism analysis | Operation order, operation kinds, branch results and attributes |

- **`ProcInfo` layout.** A `ProcInfo` is a handful of flat arrays indexed by the goal and unification numbers that desugaring assigned, plus the procedure's argument modes and determinism. Adding a mode to a predicate costs one more `ProcInfo`, not a copy of its body. Per-procedure additions, such as the test after an implied-mode call, are entries in these arrays, not new nodes.
- **Insts.** Instantiation states (`free`, `ground` with a uniqueness, `bound(…)` trees, `any`, higher-order insts and named insts) are hash-consed in the `ASTContext`, so equal insts are the same pointer. The operations mode analysis performs constantly, matching, merging at branch joins and abstract unification, are memoized on those pointers.
- **Types** are interned the same way: type constructors applied to arguments, type variables, higher-order types, and the opaque types that calls give their callees' existentially quantified variables.

### Passes, in order

Analysis takes one strongly connected component (SCC) of the call graph at a time, bottom up, so that every callee outside the SCC is finished first. Inference iterates within an SCC until it reaches a fixpoint, and independent SCCs can be analysed in parallel.

1. **Name resolution:** module-qualify every name, and record on its AST node the candidate declarations of each overloaded predicate, function or constructor (below).
2. **Type checking and inference:** the manual's type assignments, computed Hindley–Milner style with overloading, type classes (multi-parameter, functional dependencies, superclasses), existential types and equivalence types. Overload resolution picks one candidate per node. Types of local predicates without declarations are inferred, as mmc's `--infer-types` does; exported predicates must be declared.
3. **Purity checking:** `pure`, `semipure` and `impure` goals and `promise_pure` scopes. A predicate's purity is inferred from its body and compared with its declaration.
4. **Mode analysis,** per procedure (below).
5. **Switch detection and determinism analysis:** disjunctions whose arms unify the same input variable with different constructors become switches. Each goal's determinism is then inferred by the manual's rules (`det`, `semidet`, `multi`, `nondet`, `cc_multi`, `cc_nondet`, `erroneous`, `failure`). Local procedures without annotations get a fixpoint of those rules, starting from `erroneous`, as in mmc, where the manual says `det` (see the register). Incomplete switches in `det` code are errors, which is what makes catch-all receive clauses unnecessary. Commits are inserted where solutions are indistinguishable.
6. **Uniqueness checking** (below): enforce `di`/`uo` and `mostly_unique` modes, including for arrays, which needs to know where backtracking can happen, so it runs after determinism analysis. The reference manual says unique modes are not yet fully implemented in mmc; we implement them fully, because parallel loops and move-on-send depend on them. The first step matches mmc's second phase of unique mode analysis; nested unique modes come after it.
7. **Polymorphism analysis:** for each procedure, decide where every `type_info` and `typeclass_info` comes from: a hidden argument, a field of an existential constructor, a superclass of another dictionary, or a constant built at the call site. This runs after mode analysis, because the source can depend on the mode: a deconstruction yields an existential's type info, while a construction must supply one. MLIR generation materializes the arguments; the AST is not rewritten. Done: `type_info`s and `typeclass_info`s, existential types and closures included, for all but instance methods with existential types (below).
8. **Sendability analysis (new):** decide per type whether values may be sent, and check `sendable(M)` where mailboxes are created (Language extensions).
9. **OpenMP directive checks (new):** the associated goal must be a call to `int.fold_up`, `int.fold_down`, `array.map` or `array.generate`, or a self-recursive counted loop whose `index` and `upper` clauses name its induction variable and bound. Its body must be `det`, pure and free of `io`, and a `reduction` must apply to the loop's accumulator. Violations are errors, never a silent sequential fallback.

### Name resolution

Name resolution (`resolve-names.cpp`) finds, for each name, every declaration it may refer to, and records them on the `SymName`, in its `candidates` slot. Choosing among them is type checking's job.

- **Symbols.** Each module's declarations become `Symbol`s, identified by kind, module, name and arity, and a constructor or field by its type too, since types of one module may share constructors: types, constructors, insts, modes, type classes, predicates and functions, and each field as two functions, `f/1` to select it and `'f :='/2` to update it. A class method is a predicate or function of the module, with its class as its owner, as are a constructor's and a field's type. A type's abstract declaration in the interface and its definition in the implementation are one symbol, which is exported. The primitive types (`int`, the sized integers, `float`, `char`, `string`, and `character`; see the register) belong to no module, as in mmc, where `builtin.int` is undefined. With `char` imported, `char` therefore has two candidates, the primitive type and `char.char`, which are one type once the equivalence `char.char == character` is expanded. As in mmc, a qualifier on a name the module defines, its types, constructors, fields, insts, modes, type classes, methods, predicates and functions, and the names of its mode declarations, must name the module, fully or by its last components (`Conformance/modules/the-module-system/reject-definition-qualifier.m`).
- **Scopes,** by the manual's rules ("The module system"). A module's implementation sees all its own symbols and the exported symbols of every module it imports or uses; its interface sees only what it exports and the modules its interface section imports or uses. An imported module's declarations are resolved in its own interface's scope. A qualified name looks in the visible modules it names, as a suffix of their full names; an unqualified one in the module itself, the modules imported with `import_module`, and, for a type, the primitive types. A module imported with `use_module` is visible only qualified. `builtin` is imported by every module.
- **Uses.** A name is resolved by what it is used as: a type, inst, mode or class, the predicate of a call, or the function symbol of a data-term. A data-term `f(X1, ..., Xn)` may be a constructor or field of arity n, a function of arity n, or a closure of a predicate or function with n or more arguments, so `foldl(F, Xs, 0)` has both `list.foldl/3` and `list.foldl/4` as candidates, as mmc lists them. A clause's head and a mode declaration name a predicate or function of the module's own. A clause for a predicate or function without a declaration declares a local one, whose types are to be inferred (mmc's `--infer-all`).
- **Undefined names** are errors in mmc's words ("undefined predicate", "undefined symbol" for a data-term, "undefined type"), with a note for mmc's cases: the module named was not imported, or not in the interface; a declaration of the module's own that is not exported is used in the interface; a name of a module imported with `use_module` is written unqualified; and a name that exists with another arity.
- **Duplicate declarations** of the module's own are reported as mmc reports them, and the first is kept (`Duplicate`): a predicate or function declared twice, whatever its types, modes or `with_type`, a method and a predicate of one name and arity among them; a type, inst or mode defined twice, and a type as both a discriminated union type and an equivalence type, reported at the former. A field label used twice in one type, in one constructor or two, is an error, as the manual has it ("Discriminated unions"), reported at the later one, which gets no field access functions; a label may be used again in another type. A type declared abstractly twice is a warning. A type's abstract declaration and a `foreign_type` pragma go with its definition, which becomes the symbol's declaration and source. A duplicate type's constructors are not its type's, and a duplicate type class's methods are reported with the class only. Imported modules' duplicates are not reported.
- **Instance methods.** A method clause's name resolves to its type class's method of that kind, name and arity, and its body is resolved as other clauses are. A clause for a method the class does not have is not resolved further; type checking reports it.
- **Not resolved yet:** functors in `bound` insts, pragmas, and `__` as a qualifier.
- **List syntax and characters.** `[X | Xs]` and `[]` resolve to the `list` module's constructors `'[|]'/2` and `'[]'/0`, so `list` must be imported to use them, as in mmc ("undefined symbol `[|]'/2"). A name of one character with no arguments, such as `a`, may be a character constant; it is not undefined even if no constructor has the name.
- **`with_type` declarations.** `:- pred p(int) : foldl_pred(T, U)` has the arguments of the higher-order type that its type is, through equivalences, so its arity is known only once the types are; such a declaration's symbol is added after the module's others.

The resolver found gaps in the library stubs, which are now fixed: types whose definitions mention the sized integers had been dropped, such as `string.poly_type`, and `bool` and `exception` had not imported modules their interfaces use.

### Type checking

Type checking (`check-types.cpp`) follows the manual's definition ("Predicate and function type declarations") literally. A type assignment gives a type to every variable of a clause and chooses a declaration for every name in it. A clause is type-correct if it has a unique valid assignment, up to renaming.

The type system is the one Jeffery's thesis defines (Sources), which describes the one in mmc. Its base, section 2.3, is a higher-order version of the Mycroft–O'Keefe type system, which carries Hindley–Milner over to logic programs, and the checker follows its rules. A call instantiates its callee's universally quantified signature and unifies it with the arguments (MO-CALL). A unification unifies its sides' types (MO-UNIFY). Higher-order values are monomorphic within a clause (MO-HO-CALL). A predicate's declaration gives its clauses' types (MO-PRED). It differs from Hindley–Milner's Algorithm W in three ways:

- **No `let`-polymorphism.** A clause's variables are monomorphic, and types are generalized only for a whole predicate or function, by its declaration or, for an undeclared one, by inference.
- **Declarations are checked.** Callers use a declared signature, so a declared predicate may call itself at another type, which Hindley–Milner does not allow. Inferring the types of undeclared ones must iterate to a fixpoint over each strongly connected component of the call graph.
- **Overloading.** The thesis's rules give each name one type. Mercury allows several declarations with the same name and arity in different modules, and the manual's definition chooses among them. The assignment sets below do this; when every name has one candidate, there is one assignment, and the checker is the thesis's unification traversal.

Its chapter 3, with the typing rules of figures 3.3 to 3.10, is the reference for type classes, and chapter 4 for existential types, including how they combine with type classes. The thesis implements type classes by a source-to-source transformation that passes dictionaries. Here that transformation is not done to the AST: polymorphism analysis decides where each dictionary comes from, after mode analysis, and MLIR generation passes them (Passes, in order). Subtypes and `coerce` came after the thesis.

- **Types** are interned in a `TypeContext`: variables, type constructors applied to arguments, tuples, and higher-order types, with their purity. Equivalence types are expanded when a type is made, so `io.io` is `io.state` and `char.char` is the primitive `char`, which messages call `character`, as mmc does (see the register). A circular equivalence is an error.
- **Signatures.** Each predicate and function, constructor, field selector (`f/1`) and field update (`'f :='/2`) has a signature, made from its declaration. A field update's result has a type variable of its own for each type parameter that only its field has, which may then change (the register, "Type-changing field updates"). The module's own are made, and its equivalence types expanded, before inference starts, so that their errors are reported; an imported module's on first use. A function's result is its last argument. A `with_type` declaration adds its higher-order type's arguments. A signature has the declaration's class constraints (`<= c(T)`), and each of their variables must occur in the argument types. A method's signature has its type class's parameters as its first type variables, and its type class's constraint first, as if it were declared `<= c(T)`.
- **Assignment sets.** The checker keeps the set of assignments that are still possible. It starts from one, in which the head has the declaration's types, and takes the goals in order. Each goal keeps the assignments it is valid in. An overloaded name splits each assignment into one per declaration it may refer to. Name resolution gave the candidates: a data-term `f(X1, ..., Xn)` may be a constructor, a field, a function of arity n, or a closure of a predicate or function with more arguments. A unification of types binds type variables, with an occurs check. This is mmc's method too, as its "highly ambiguous overloading" warning shows, and it reports the manual's errors exactly. More than 1000 assignments is an error that asks for a type qualification.
- **Rigid variables.** The head must match the declaration exactly, so the declaration's type variables are rigid: they unify only with themselves and unbound variables. A type qualification's variable with one of their names is that variable. Its other variables are the clause's own, shared by all its qualifications, as in mmc.
- **Errors.** A goal that leaves no assignment is a type error. It is reported at the term, with the types involved and, for an overloaded name, each declaration it may refer to. The goal is then skipped, so one clause can report several errors. Assignments left that chose different declarations for a name are mmc's "ambiguous overloading causes type ambiguity". A variable whose type nothing determines draws mmc's "unresolved polymorphism" warning; its variables will be bound to `void`. The warning lists every such variable, a term's by the term, as `[]` in `length([])`. After an error or an undefined name in a clause, neither an ambiguity nor the warning is reported for it, since either may only follow from the error.
- **Results.** For each clause, `ClauseTypes` holds each variable's type and, by goal number, the declaration chosen for each name. These are side tables, as for `ProcInfo`, so the semantic form is not changed. To give errors a position, desugaring gives every unification with a functor the tokens of its term, `f(...)`, rather than of the goal `X = f(...)`.
- **Type inference.** The types of predicates and functions without declarations are inferred by default, as mmc does with `--infer-types`. `-fno-infer-types` is a pedantic mode that reports each one in mmc's words ("clause for predicate ... without corresponding `:- pred' declaration"), and still infers it. A clause of an undeclared one whose name is within two edits of a declared one with no clauses, of the same kind and arity, draws a warning that one of the names is likely misspelled (`types/misspelled.m`; 2026-12-17): its inferred type gives type errors at its calls, far from the typo, and the declared one's "has no clauses" comes only after type checking. Not an error, as the declared one may be a `foreign_proc`'s, which type checking does not see. Inference takes the call graph's strongly connected components, callees first. Each member's signature starts most general, a type variable per argument. Each pass checks the member's clauses with free head types and calls by the last pass's signatures. A clause's remaining assignments may give its head more than one typing, by choosing different declarations for a name. Each combination of one typing per clause, renamed apart and unified, is a candidate, and is generalized. A clause none of whose typings fits the others' is left out. The passes repeat until no signature changes, so a member may call itself at other types, as a declared one may.
  - **Ambiguity.** Clauses with more than one candidate signature at the fixpoint have more than one type assignment, even when one candidate is an instance of another. That is an error (reference manual, "Predicate and function type declarations"), as in mmc. `f(Xs) = list.append(Xs, [1])` may be the function `list.append/2` or a closure of the predicate `list.append/3`. `length(item) = 1` and `item = length(3)`, with `length/1` also a constructor of the type `item`, have two typings that are both fixpoints. Such a predicate or function is then left without a signature, so that its clauses report the ambiguity, as a declared one's would, and its callers are not checked by it. Until the fixpoint, an ambiguous member's next signature is the least general generalization of its candidates.
  - **Limit.** At most 60 passes, as mmc's `--type-inference-iteration-limit`, which `-ftype-inference-iteration-limit=N` sets. A component that does not settle, such as `p(X, Y) :- p([X], Y0), Y = [Y0]`, is an error, as in mmc. It is then left without signatures, so its last guess draws no more errors. A signature can also double in size in every pass, as for `p(_, _, S0, S) :- S0 = p, S = S0`, where `p` is a closure of itself. Inference therefore also stops when an argument type has more than 1000 nodes as a tree.
  - **Shared types.** Interned types share their parts, so a type can be exponentially larger as a tree than as a graph: `X1 = {X0, X0}, X2 = {X1, X1}, ...` doubles in each goal. Substitution, the occurs check, unification and size counting therefore visit each shared part once, and a message prints a type of more than 200 nodes as a placeholder.
  - **Errors.** The passes' messages are dropped. Afterwards every clause is checked once more by the final signatures, declared or inferred, and reports its errors as a declared one would.
  - **Mode and determinism inference** are not part of this; mode analysis infers modes later.
- **Testing against mmc.** `utils/type-oracle/compare-types.py` checks modules by merkc and by `mmc --errorcheck-only --infer-all`. mmc's inference is little used, and has bugs (see the register), so its checking of declared types settles differences:
  - **Errors** must agree by predicate. Where only one of them reports one, mmc checks the module again with merkc's other inferred signatures declared, and, for a recursive predicate, with its own too. With its own declared too when an error of mmc's first pass, in a caller, hides a constraint that mmc reports only without other errors.
  - **Signatures** must agree up to renaming. Where mmc's differs, mmc must reject its own, declared, and merkc's must be at least as general.
  - **Consistency.** With merkc's inferred signatures declared, merkc must give every variable the type that inference gave it.
  - **Soundness.** A typed version of the module must pass both checkers. It declares merkc's inferred signatures, qualifies each clause variable with its type (`X = (X : T)`) and each overloaded name with the module of its chosen declaration.

  With `--error-lines`, for modules of declaration errors, only the lines with errors and notes are compared, since mmc stops at the first phase with errors. With `--include DIR`, a module may import those in `DIR`. The lit tests under `test/Semantics/types/typeclasses` use both, each for one phase of mmc's checks; mmc reports constraints on undetermined types only in a module without other type errors, so those have tests of their own, and the oracle leaves merkc's out where merkc reports other errors. mmc may report such a constraint at the declaration, with the goal in a note, or with no goal; the oracle takes the goal's line, or the first clause's. The lit tests under `test/Semantics/types/oracle` run it on modules by kind of term and goal, on ambiguities and type errors, and on random modules from `generate-random-programs.py`. That generator gives predicates random types, some declared, and builds clauses that fit them, with a mutation in some; with `--classes`, the modules have type classes and instances, the types have constraints, and the clauses call the methods on types that satisfy them; with `--dependencies`, a type class with a functional dependency too, whose method's result only improvement determines; with `--existentials`, existentially typed functions, whose results only their existential constraints and polymorphic callees accept; with `--existential-constructors`, an existentially typed constructor too; with `--coerce`, a subtype and coerce expressions.
- **Type classes** (reference manual, "Type classes"). Before the clauses, the module's typeclass and instance declarations are checked by the manual's rules:
  - **Typeclasses.** The parameters are distinct variables (the parser checks this). A superclass constraint's arguments are type variables among the parameters, or ground types. The superclass relation is acyclic, and each cycle is reported once, with its classes. A type class is defined once, and an abstract declaration has a definition with the same superclass constraints, up to renaming of the parameters.
  - **Instance types.** Each, after equivalence types are expanded, is a type constructor or tuple applied to type variables, which may repeat, as in `p(T, T)`.
  - **Instance constraints** constrain type variables of the instance's types, or ground types.
  - **Overlap.** Since instance types' arguments are variables, two instances overlap if their type constructors are the same position by position. The module's instances must not overlap each other or those of the interfaces it loads; mmc reports the second only when linking, and misses some of the first (see the register).
  - **Abstract instances.** A non-abstract instance is not allowed in the interface section. An abstract one, in either section, needs a definition in the module with the same types and constraints, up to renaming. Variables are numbered in the order they occur, so these compare as interned types do.
  - **Methods.** Each method is defined once, by clauses or by naming a predicate or function, and each definition is of a method of the type class, with its kind, name and arity. A type class whose declaration is abstract where the instance is has no visible methods, so it can have no instances there.
  - **Method definitions** (reference manual, "Instance declarations"). Each of a valid instance's methods is an auxiliary predicate or function, a `MethodDefinition` of the result: its signature is the method's, with the instance's types in place of the class's parameters, the instance's type variables numbered first and the method's own after them. Its constraints are the instance's and the method's others; the method's first, its class's on the instance's types, is what the instance gives. The instance's method clauses are checked by it, as a declared predicate's are, with its constraints assumed. Desugaring makes `pred(M/N) is P` the clause `M(X1, ..., XN) :- P(X1, ..., XN)`, and `func(M/N) is F` the clause `M(X1, ..., XN) = Y :- Y = F(X1, ..., XN)`, whose goal has F's tokens. As in mmc, P or F must then be at least as general as the method; F is a data-term, so a predicate there is a closure, and a constructor is accepted (see the register). `-fdebug-dump-types` prints a method clause with its instance and signature, after the module's other clauses, and `-fdebug-dump-semantic-form` prints the desugared method clauses.
  - **Functional dependencies** (reference manual, "Functional dependencies"). The parser checks that a dependency's variables are the class's parameters; an abstract declaration has its definition's dependencies, in any order. In each of the module's instances, the domain's type variables, closed under the dependencies that the instance's constraints induce, include the range's; and two instances whose domains unify, renamed apart, have the same range by the unifier, each of the module's against the earlier ones (an overlap is reported as one). The constraints of a signature induce dependencies, with those of their superclasses, recursively, and a constraint's variables need only be in the closure of the argument types' under them, so a method need not use a parameter that a dependency determines.
  - **Improvement.** Once overloading is resolved, as in mmc, which does not use improvement to choose among overloadings, each assignment's constraints are improved to a fixpoint: a constraint with the domain of an assumed one, or of another wanted one, takes its range; one whose domain an instance's types match takes the instance's range, with the instance's other variables fresh, and the instance's constraints, so instantiated, are improved in turn. A unification that fails, or binds none of the assignment's variables, is undone, and the constraint's check then reports it, as mmc does: with `baz(int, string)`, `baz(1)` declared `int` is an unsatisfiable `baz(int, int)`. Inference keeps constraints on the head's variables only (see the register).
  - **Constraint satisfaction** (thesis, section 3.1.4). Applying a signature, in a call, a function application or a closure, instantiates its constraints with its types, and the assignment keeps them with the goal. They choose among overloadings only by ruling out: as mmc does, an assignment is dropped, if others are left, when one of its constraints reduces by the instances to a ground one that neither an instance nor the declaration gives, so `show(string.length(S))` takes the function, not the closure of the predicate. Once the clause has its unique assignment, each is resolved and entailed, in one of three ways:
    - **Assumed:** it is one of the declaration's constraints, or a superclass constraint of one of them, on its arguments.
    - **Instance:** an instance's types match it. Since instances do not overlap, at most one does. The instance's constraints, on the matched types, are then entailed in turn. A constraint that would need itself fails.
    - **Otherwise** it is an error at the goal, once per clause and constraint. A constraint on a type variable of the clause that nothing determines is mmc's "unsatisfied typeclass constraint", alongside the unresolved polymorphism warning. Any other is mmc's "unsatisfiable typeclass constraint": no instance fits, or the declaration does not assume it. When an instance reduced it, as `show([1.5])` to `show(float)`, the note names the constraint it came from.

    `ClauseTypes::constraints` records how each goal's constraint was satisfied, with the instances' premises below it, for polymorphism analysis; `-fdebug-dump-types` prints them. The instances are those of every interface loaded, as in mmc: an instance in a module that is loaded but not imported counts. An instance's superclass constraints, on its types, are entailed in the same way, with its own constraints assumed.
  - **Constraint inference** (thesis, section 3.2), for undeclared predicates and functions, with their types and as mmc does. A clause's typing has, with its head's types, its goals' constraints reduced by the instances: those that no instance matches and that have a type variable are kept, as `show(w(T))`, and a ground one is left to be checked. Of these, the constraints on the head's type variables are the typing's; the others, which nothing determines, are reported when the clause is checked. Repeats are removed, but a superclass constraint is kept beside its subclass's, as mmc keeps them. Combining the clauses' typings unifies their heads, and the constraints are reduced again; as in a clause, a combination with a refuted constraint is dropped if others fit, so one clause's constraint may decide another's overloading. The passes reach a fixpoint over the constraints as over the types: a pass changes nothing when each signature has the same arguments and the same set of constraints.
- **Existentially typed predicates and functions** (reference manual, "Existential types"; thesis, chapter 4).
  - **Declarations.** A signature numbers its existentially quantified variables last, after the universal ones, with its existential constraints (`=>`) apart from its universal ones (`<=`). An existential constraint may constrain only existential variables, and a universal one only universal ones; one that breaks the rule is reported and left out. A variable quantified twice is an error (mmc crashes on it; see the register). A quantified variable need not occur in the arguments, as in mmc.
  - **Callers.** A call, or a function application, gives each of its callee's existential variables a type of its own, an `Existential` type: an opaque type that unifies only with itself, so the caller cannot bind it, and two calls' types differ. The callee's existential constraints, on those types, are given to the assignment, which assumes them as it does the declaration's. The types are the same in each assignment, by goal, callee and variable, so that assignments that choose alike agree. No closure of an existentially typed predicate or function can be made, as in mmc (see the register).
  - **Callees.** In the callee's own clauses the existential variables are not rigid: the clause determines them, and must satisfy the existential constraints on what it determines, by instances or by its calls' existential constraints. Each clause must give them the same types (reference manual, "Semantics of type quantifiers"): the first clause's types, if determined, are bound in the later ones, so `bad_e_bar2("blah")` after `bad_e_bar2(42)` is a type error there, as in mmc. An instance's existentially typed method has its existential variables last, after the instance's and the method's own.
  - **Inference** gives an existential type only from a call's: the `Existential` types in an inferred head become its existential variables, named as their callees name them, with the existential constraints given on them. So `chained(X) :- constrained(X)` is existential too when `constrained` is only inferred to be, as the manual's "directly or indirectly" says. Signatures print as declarations: `some [T] pred p(T) => (c(T))`, or `some [T] (pred p(T, U) => (c(T))) <= (d(U))` with both kinds of constraint.
- **Existentially typed constructors** (reference manual, "Existentially typed data types").
  - **Definitions.** A constructor's existential variables are numbered after its type's parameters, and its constraints are existential constraints. No variable is both a parameter and existentially quantified; each existential variable occurs in the arguments or the constraints; and a constraint's variables are existentially quantified, and determined by the arguments' types, closed under functional dependencies. A constraint on a parameter is reported and left out.
  - **Deconstruction and construction.** A constructor without `new` is a deconstruction, and acts as an existentially typed function: each occurrence gives its existential variables opaque types, with its constraints given. Name resolution resolves `'new f'`, or `m.'new f'`, to the existentially typed constructors `f` of its arity; `new` on another constructor is an error, and no closure of `'new f'` can be made, since a constructor's arity is exact. Its signature is the universal version, whose constraints the construction must satisfy (`NewSignature`). Construction and deconstruction need no modes to tell apart.
  - **Fields.** A field's selection is a deconstruction. Its update constructs the field's existential variables, whose constraints it must satisfy, and keeps the others, so a field cannot be updated if another field shares one of its existential variables, as in mmc ("Field `a' cannot be updated").
- **Subtypes** (reference manual, "Subtypes"). A subtype is a type of its own: its constructors are its own symbols, which overload its supertype's, and its values are not its supertype's without a `coerce`. Its definition's rules:
  - **The supertype**, with equivalences expanded, is a discriminated union type whose definition is visible: not a type variable, a primitive, or an abstract type, even an abstractly exported subtype. mmc accepts an abstract type that is not a subtype (see the register). The chain of supertypes ends at a base type; each type on a circular chain is reported, with the chain.
  - **Constructors.** Each of the subtype's is one of its supertype's, by name and arity, with each argument's type a subtype of the supertype's, whose parameters are the supertype's arguments. A constructor defined twice in any discriminated union type is an error. Constructors in a different order from the supertype's draw a warning, as in mmc.
  - **Existential constructors** have the supertype's existential variables, one to one, and the same constraints.
  - **No equality or comparison** of its own.
  - **The relation** `S =< T` (`IsSubtype`): equal types; the same discriminated union type constructor, with each argument a subtype; or S's supertype, with S's arguments, a subtype of T. Any other types, higher-order ones among them, are subtypes only of themselves. `coerce` uses it.
- **Type conversions** (reference manual, "Type conversions"). `coerce(X)` binds no types: the clause records it, and once the clause's types are known its argument's and result's types are checked, as in mmc.
  - **Type-correct** when both are discriminated union types whose definitions are visible, whose base types (`BaseOf`, up the chain of supertypes, with the arguments) have the same type constructor; and for each of its parameters, the two arguments are the same, or, unless the parameter is invariant, one is a subtype of the other.
  - **Invariant parameters** (`InvariantIn`): those that occur in the base type's definition in a higher-order type, in another type constructor's arguments (a discriminated union type other than the base type's own exact recursion `base(B1, ..., Bn)`, or an abstract, foreign or primitive type), with equivalences expanded. A tuple's elements are not such a place, as neither the manual nor mmc has them.
  - **Undetermined types.** A coerce whose argument's or result's type nothing else determines is an error, as in mmc, which infers nothing through it. A rigid type variable is not a discriminated union type.
  - **Overloading.** Assignments with an invalid coerce are dropped at the end of the clause if others are left, as mmc does, so in `X = k, Y = coerce(X)` the result's type chooses `k`. Otherwise each invalid coerce is reported with the reason, and an ambiguity hides them.
  - **Modes.** A coerce to a subtype, or between sibling subtypes, is type-correct; whether the argument's inst allows it is for mode analysis.
- **Not yet:** the states of `atomic` goals, since `stm_builtin` is not stubbed. Instance methods' purity, modes and determinism are checked by purity checking, mode analysis and determinism analysis.

### Purity checking

Purity checking (`check-purity.cpp`) runs after type checking, by the callees it chose; a goal with a type error is not checked. It follows the reference manual's "Impurity declarations" and mmc. See also Becket, "Unclean! Unclean! or Purity Issues in Declarative Constraint Logic Programming" (2006), on purity and solver types.

- **Annotations.** A call of an impure or semipure predicate is annotated so. An impure or semipure function is applied in a unification of its own, so annotated: the unification whose result is a variable the program names, since a nested application's result is a fresh variable; nested pure functions are fine. A missing annotation, or `semipure` where `impure` is needed, is an error; one more impure than the callee is a warning. An annotation on a compound goal is an error, and its goals are taken to have it; one on a unification that applies no function is an error, except between two variables, as in mmc.
- **Goals' purity** is the least of their parts': a call's or function application's is its callee's declared purity, annotated or not; a `promise_pure`, `promise_semipure` or `promise_impure` scope's is the one it promises; a trace goal's is pure.
- **Predicates and functions.** One's purity is the least of its clauses'. Declared purer than that is an error, at the declaration, and less pure a warning. One without a declaration is pure, since mmc infers no purity, so its impurity is an error at its first clause. A `promise_pure` or `promise_semipure` pragma names a predicate or function of the module, a function by its arity without the result; it must promise the declared purity, and stands for the clauses' purity; one that is not needed is a warning.
- **Higher-order calls** (reference manual, "Purity annotations on higher-order calls"). A higher-order predicate call's annotation is the purity of the closure it needs, which desugaring records on the `HOCall`, and type checking makes the closure's type's, so a missing, unnecessary or too weak annotation is a type error, as in mmc. `apply` and `F(X)` apply pure functions, and `impure_apply` and `semipure_apply` impure and semipure ones; mmc needs no annotation on `impure_apply`'s unification (see the register). Making a closure, of an impure predicate or function too, is pure; a unification applies a function only with all its arguments.
- **Lambda expressions.** A lambda expression's body is at most as impure as its annotation, and an annotation less pure than the body is fine, as in mmc. The body does not count towards its clause's purity, and its goals are not under the annotation of the goal the lambda expression is in.
- **Instance methods** are at least as pure as their declarations in the type class, whether defined by clauses or by name; the call that a definition by name stands for has the method's declared purity, so it is reported unannotated only when the method is declared purer.
- **Type errors.** A predicate or function with a type error in a clause is not checked, as mmc checks purity only after type checking succeeds.
- **Clauses for one mode** (reference manual, "Different clauses for different modes"). A predicate or function with more than one mode, and a clause whose head arguments have modes, is impure unless it is promised pure or `promise_equivalent_clauses`; the latter does not promise the clauses' own goals pure. With one mode, mode annotations change nothing, as in mmc. Desugaring records the clause's modes, and mode analysis decides which procedures it is for (Mode analysis, "Clauses for one mode").
- **`foreign_proc`** (reference manual, "Foreign code attributes"). A `foreign_proc` is impure unless its `promise_pure` or `promise_semipure` attribute says otherwise, and its purity must be the declared one, as in mmc, which reports both the predicate and the `foreign_proc`; a pragma promise stands for the attribute. Only `foreign_proc`s for C count, as merkc's foreign code is C.
- **Goals with `any` nonlocals in negated contexts** need a purity promise; mode analysis checks this, since it needs the insts (Mode analysis, "The `any` inst").

### Mode analysis

Mode analysis runs per procedure, starting from the instmap that the argument modes give. It follows chapter 3 of Overton's thesis, mmc's system, and chapter 4, constrained polymorphic modes (Overton, "Precise and Expressive Mode Systems for Typed Logic Programming Languages", 2003); the constraint-based analysis of chapter 6 is not used. So far `check-modes.cpp` reads the insts, modes and procedures, reports the errors in their declarations, and checks the clauses made of conjunctions, disjunctions, if-then-elses, negations, unifications, calls, including function applications and field accesses and updates, higher-order terms and calls, constrained polymorphic modes, the first phase of unique modes, the `any` inst, type conversions, and the clauses of instance methods, and infers the modes of predicates without mode declarations. `-fdebug-dump-modes` runs type, purity and mode checking and prints each inst definition and procedure, and under each procedure its clauses' goals in execution order, each with what it does (a construction, deconstruction, assignment, test, call or higher-order call, with the procedure called, or for a higher-order term made from a name, its procedure), a branched goal's branches and a lambda expression's body indented under it, and the head's final insts; or "mode error"; or "not checked" with the reason; then the procedures inferred from calls, by predicate, as `pred m.p/2 inferred mode 0: p(in, uo)`, a rejected one with its final insts `not_reached`, as mmc writes them `...`; and then each instance method, by instance, in each of the method's modes, as `method m.c(m.t) pred m.p/1 mode 0`, the same way. A procedure is not checked yet when its predicate has type errors or mode-specific clauses, or a clause has a parallel conjunction, `trace` scope or `atomic` goal, or a field access function's name as a higher-order term, or a lambda expression whose inst variables have inconsistent constraints, or calls an inferred procedure that is not checked, or makes a higher-order term of a predicate whose modes or determinism are to be inferred, since neither mmc nor merkc infers higher-order modes. `utils/type-oracle/generate-mode-programs.py` writes random modules for `compare-types.py --modes --error-lines`, which compares the lines of mode errors with mmc's, and the inferred and rejected modes (`test/Semantics/modes/random-modes-*.test`); with `--undeclared`, some predicates have no declarations.

- **Insts** (`insts.h`) are interned, so equal insts are one pointer. Each inst but `free` has a uniqueness, from `unique` to `clobbered` (thesis, 3.2.3). A bound inst's functors are kept by name, sorted, and resolved against a variable's type when an operation needs their argument types, so `bound(a ; d)` is accepted where `d` is no constructor, as in mmc. A bound inst is `bound(...)`, or with a uniqueness `unique(...)` or `bound_unique(...)` (reference manual, "Destructive update") or `mostly_unique(...)`, which mmc has though the manual does not, and the insts below its top level may be unique too (see the register). A builtin inst with arguments it does not take, as `ground(a)` or `unique(a, b)`, is mmc's "the builtin inst ground should only be used with arity zero", and leaves the definition it is in undefined, as in mmc; mmc also drops a `:- pred` or `:- mode` declaration that has one, so its clauses are without a declaration, which merkc does not do. A named inst stays named and is expanded one level when an operation needs its body, so recursive insts such as `list_skel(I)` are finite. An inst parameter carries its constraint, `ground` if none is given, and the declaration it belongs to, so that a callee's are not its caller's. A variable's inst may be a constrained inst, `(I, J =< bound(a))` as mmc prints it: an inst known to be compatible with every inst that each of a set of inst parameters stands for (thesis, 4.2.3); an inst parameter is the constrained inst of itself and its constraint.
- **Operations.** Matching (⊑, thesis definition 3.2.15) and instantiatedness (≼, 3.2.14) are compared coinductively on recursive insts; merging is the least upper bound under ⊑, and abstract unification the greatest lower bound under ≼, with a recursive result tied as a generated inst. `free` does not match `any`. `ground` stands for every constructor of the variable's type where a bound inst is compared with it; for a type without a known set of constructors it does not. Two different higher-order insts merge to `ground`, and do not unify. Liveness and clobbering are left to the caller.
- **Procedures.** A predicate or function has one procedure for each mode: from a declaration that combines types and modes, from each separate mode declaration, including a type class's for its methods, with the arguments of a `with_inst` inst added, or, for a function without either, the default mode `f(in, ...) = out is det`. A predicate without a `:- pred` declaration has its modes inferred from its calls (Mode inference), as mmc does even without `--infer-modes`; with `-finfer-modes`, mmc's `--infer-modes`, so does a declared predicate without mode declarations, which is otherwise an error. A function without a declaration has the default mode, as in mmc. `-fmode-inference-iteration-limit=N` (default 30) is mmc's `--mode-inference-iteration-limit`.
- **Errors in declarations,** in mmc's cases: a mode declaration with no predicate or function of its name, arity and kind, with the arities there are, and a hint when it is a function's mode written without `= Mode` or the other way; a mode declared twice, whatever the determinism, at the first, with a note at the other; modes both in a `:- pred` declaration and separately; a mode declaration in the other section from its predicate's; an exported mode without a determinism, which a `with_inst` inst can give; a declared predicate with no modes, which is reported for an exported one even with mode inference; an inst parameter with two different constraints in one declaration (in a `<=` list the first is kept, as in mmc; see the register); and an inst declared `for` one type constructor applied to values of another, at an argument or within the expansion of a named inst there, once per argument.
- **Errors in definitions:** reserved inst and mode names (`ground`, `>>` and the others); an inst variable on the right-hand side that is not a parameter, which leaves the definition undefined, so its uses are "undefined inst" or "undefined mode", as in mmc; and an inst or mode that expands to itself, with the next definition of the cycle as a note.

- **Scheduling.** A conjunction's conjuncts, flattened, are tried in source order. One that cannot run yet, because a variable it needs is not bound enough, waits, on the variables whose change could let it run: for a call with one mode, the first argument that does not match, with and without an implied mode; for a call with several, every argument not yet bound; for a unification, its variables with free parts and its left side. When a goal runs, the waiting goals whose variables it changed are woken and run next, in the order they waited, before the other goals; one that still cannot run waits again, at the end of the queue. When no goal is left, every waiting goal is retried once, in order, since the goals that ran may have left its variables unused, and again while a retry runs one. A branched goal or negation waits as a whole, for what the goal inside that failed waits for, and a conjunction inside one for what any of its waiting goals waits for; a mode mismatch waits for its variable. A lambda expression with a mode error in it waits for no variable, so that only the retries try it again. After a goal in which some insts are not reached, as in a branch, condition or negation that cannot succeed, every waiting goal is woken, as if each of its variables had changed: in the order of the first variable each waits for, by number, those that wait for none last, and one of the latter that still cannot run is then not retried at the end, so that it stays first. A variable changes when its inst does, or when a construction puts it into a term, free or not, or when it is aliased to a free variable that is not used again; the last two can make a goal's variables dead, so that it can run. A goal that waits because it would clobber a variable used after it is also woken when any goal that uses the variable runs, as an assignment of it to another, even if its inst stays the same, as a `ground` one's does, but no other goal is (`modes/assignment-wakes.m`). After a goal that cannot succeed, every variable is `not_reached`, and the rest of the conjunction is not checked, so that goal is the last run, with mmc's warning that the unification cannot succeed. If goals are left waiting, that is a mode error, reported at the first waiting goal, with its own error; mmc's verbose message (`-E`) lists every waiting goal, in that order. This is mmc's order, found by experiment, with mmc's `--debug-modes` trace. It is not exact: about one generated module in a hundred has a goal that mmc does not wake when a construction puts its variable, free, into a term, where merkc wakes it, so that a different waiting goal is reported. A rule that tells the cases apart has not been found; not waking at all disagrees more often. With `-fopen-types`, when no goal can run, a waiting goal that needs a free variable of an open type makes that variable a fresh unbound variable, and scheduling continues (Language extensions, "Open terms").
- **Liveness.** A head variable is live after the clause unless its final inst is `clobbered`, as for `di`. Another variable is live after a goal if a goal of an enclosing conjunction that has not run uses it.
- **Unique modes, the first phase** (Overton, 3.2.1 and 3.2.3; reference manual, "Unique modes"). Liveness decides sharing: a test of two variables both used after makes both shared (definition 3.2.19); an assignment shares the value if its source and its target are both used after (one to a variable not used again mmc deletes); a deconstruction keeps the term's uniqueness, and a part that both the term and its variable use after is shared, in both (3.2.20). A field access or update is matched against the mode `in = out` but leaves the insts of the unifications it stands for: an access the field's part of the term's inst, shared in both if the term is used after, and an update a unique term of the term's other parts, shared if the term is used after, and the value's inst, shared if the value is (`uniqueness/fields.m`). The term's copy of a construction's argument is shared if the argument is used after, or if the term has more than one copy of it, as `p(A, A)` does; if the term is used after too, the argument is shared as well, as in the thesis, where mmc keeps its inst, unsoundly (see the register; `-fmmc-uniqueness`). A unique term's fields may be unique, and these rules apply to them as to any value: a field taken out of a term that is used after is shared in both, one passed to an `in` argument is shared after, and a term rebuilt from a shared field is unique only at its top, `unique(p(ground, unique))`. Passing a unique value to an `in` argument makes it shared after, since the final inst is `ground`, whatever its inst; mmc keeps some named insts unique there, unsoundly (see the register). A value of a type whose values are copied, a number, a character or an enumeration, has no other reference however it is used, so a shared or `mostly_unique` one matches `unique`: taking a number out of a unique term keeps the term unique, which makes `ui` arguments usable; mmc compares them as any other, and rejects that (see the register; `-fmmc-uniqueness`). A named inst is shared as its body is, unique parts below its top level too, and keeps its name if that changes nothing; a recursive one, as `ul == unique([] ; [unique | ul])`, becomes a generated recursive inst, printed unfolded once. A call whose mode clobbers an argument that is used after is "unique-mode error: the called procedure would clobber its argument, but `X` is still live", for a higher-order call too; with one procedure, mmc reports it before an argument's inst that does not match. `mostly_unique` and `mostly_clobbered`, and values needed on backtracking, are the second phase, after determinism analysis (pass 6); mmc reports those as mode errors too, so a test of this phase uses `det` code, or keeps a unique value's construction and its clobbering call free of choice points between them.
- **The `any` inst** (reference manual, "Solver types and negated contexts"). Negation as failure is unsound if a negated goal can constrain a solver variable, so a negation, or an if-then-else's condition, with a nonlocal whose inst has an `any` part, of a solver type or not, is a "purity error" unless it is inside a `promise_pure`, `promise_semipure` or `promise_impure` scope; as in mmc, a `promise_pure` pragma or an `impure` declaration does not count. The rule is checked after the goal inside, so an inner negation is reported first, as in mmc. A `pred` or `func` lambda expression is ground, so a nonlocal whose inst contains `any` is a purity error; an `any_pred` or `any_func` one, which the parser now accepts, may have them. As in mmc, a negated call of an `any_pred` closure needs no promise, though the manual asks for one (see the register).
- **Type conversions** (reference manual, "Type conversions", "Mode checking"). `Y = coerce(X)` waits until `X` is bound, and gives `Y` the inst the manual's traversal builds: a recursive inst node needs its type to be at most the result's; a bound node keeps its functors, each of which the result's type must have; a ground node of the same type stays, and one of a subtype becomes the bound inst of the subtype's constructors, down to a recursive type node, which is ground. A failure is mmc's message, with the path to the subterm ("in the first argument of function symbol `p`") and the reason: a functor the type lacks, or a ground value whose type is not a subtype. The result keeps the argument's uniqueness, and as for an assignment both are shared if `X` is used after. With `Y` bound, as in mmc, the converted value is unified with it, with a warning if that cannot succeed.
- **Mode inference** (Overton, 3.4.2; user's guide, `--infer-modes`; the reference manual does not describe it). A call of a predicate whose modes are inferred uses an inferred procedure whose initial insts its arguments match, as any call does, but not one that would clobber an argument used after, nor a rejected one; otherwise it makes a procedure. Its initial insts are the arguments', normalised: a ground inst becomes ground of the least unique uniqueness of its parts (definition 3.4.1), while a partly free inst or an inst variable stays, since mmc does not normalise below a bound inst either. A unique argument not used after the call is clobbered, `di`; the other final insts are those of the clauses, merged and normalised, so `p(X, Y) :- Y = X + 1` called with a shared `X` is `p(in, uo)`, and `id(X, X)` called with a unique list used after is `id((unique >> ground), out)`, as in mmc. The module is checked in passes, as mmc does with `--infer-modes`: each checks the declared procedures and then the inferred ones, those it made included, and a call of an inferred procedure not yet checked leaves the goals after it not reached in that pass, even when its final insts are known. Passes repeat until none makes a procedure or changes one's final insts, or, as in mmc, one finds a mode error in a procedure not inferred, which ends inference with that pass's errors; the iteration limit is an error, as mmc's "Mode analysis iteration limit exceeded", which a recursive mode with partly free insts can reach, since they grow with each pass, in mmc too (thesis, "Limitations of Mode Inference"). A procedure with a mode error is rejected, mmc's "REJECTED :- mode p(out(...))", and its error is not reported by itself: a call whose insts, normalised, are a rejected mode's waits, as a call that matches no mode does, so `bad(Y), Y = 3` makes `bad((unique >> ground))` instead; if nothing comes, the call is the error, with the rejected mode's error as a note, at the predicate's first clause, or in a lambda expression at it, as in mmc. Uniqueness checking, which comes after determinism, can find an inferred `di` wrong: after a choice point a recursive call gets the argument's tail only mostly unique. Each argument it finds so, at a call of an inferred procedure, is then inferred shared, `in`, and mode, determinism and uniqueness checking run again, with the messages of the last run only; a run is kept if it has fewer errors than the one before, so an error that sharing does not fix keeps its first message. mmc infers the unique mode only, and aborts (register, "Mode inference of a unique argument that a choice point makes mostly unique"); `CodeGen/inferred-shared.m`. Without `--infer-modes`, mmc checks a caller's goals after a call that makes a mode in no later pass, and may fail without a message; merkc does what `--infer-modes` does (see the register). Determinism is not inferred yet, so an inferred procedure has none, which pass 5 will give it.
- **Instance methods.** An instance's clauses for a method, and the clause that `pred(m/2) is p` desugars to, `m(HeadVar__1, HeadVar__2) :- p(HeadVar__1, HeadVar__2)`, are checked in each of the method's modes, as a predicate's clauses are, with the instance's types; an error says "in the clause for the method `m(in, out)` of instance `m.c(m.t)`", after mmc's "In clause for type class method implementation for `m(in, out)`".
- **Unifications** are classified by the insts of their two sides: construction when the left side is free, deconstruction when it is bound and the right side has free arguments, assignment, a test when both are bound, or a call to the type's unify procedure for tests on structured values. In a deconstruction or test, a bound argument is tested against a fresh variable for the bound variable's own argument, as mmc splits it, so the variable learns only the functor there: after `M = 1, S = c(M)`, with `S::in`, `S` is `c(ground)`, and `S = c(0)` after it can still succeed (`determinism/case-splits.m`). Without alias tracking, a value with free parts may not be copied while both copies stay live: unifying two free variables that are both live is an error, and so is assigning, or putting into a live term, a live value with free parts, as in mmc; a construction whose term is not used again may have free arguments. A constructed term is `unique`, and a shared copy of a live value is `bound`. A live argument of a construction whose term is live too is shared as well, as an assignment's copies are, which mmc does not do (see the register; `-fmmc-uniqueness` keeps mmc's rule). All of this is except at open types (Language extensions). At open types, a unification of an `any` value with a functor is a `get_structure`, and one of two `any` values is a full unification.
- **Calls** choose a procedure of the callee whose initial insts the arguments match, the most specific if several do, leaving out, as mmc does, one that would clobber an argument used after the call if another does not: `append(["a"], L1, L2)` with `L1` used after it is `append(in, in, out)`, run in place, not `append(di, di, uo)`, delayed until `L1` is no longer used (`modes/clobber-choice.m`). If none does, a bound argument may match a free initial inst: the call writes to a fresh variable and an implicit unification with the original follows; this is an implied mode, which mmc uses for arguments with free parts too. Determinism analysis counts the unification as a test, so the call can fail, and code generation calls the procedure into fresh values and tests each against the bound argument; both once ignored it, and such a call succeeded whatever the argument (2026-11-04, found by `utils/codegen-oracle`; `CodeGen/implied-modes.m`, `determinism/goals.m`). With one procedure, the error is at the first argument that an implied mode cannot fix, as in mmc. An argument that was free where the mode's initial inst is free gets the final inst; another is unified with it. A head variable's final inst must match the declared one; as in mmc the error says it "did not get sufficiently instantiated" if it has free parts, "became too instantiated" if the declared inst has, and otherwise "had the wrong inst", and it is reported at the last goal run, or at the clause for a fact. Only the first mode error of a procedure is reported, as by mmc, though its other clauses are still checked for the modes their calls infer. A function without mode declarations gets the default mode the manual defines: all arguments `in`, result `out`.
- **Branches.** Each branch of a disjunction starts from the instmap before it, as does the else part of an if-then-else, and its then part from the condition's; the branches' insts of the goal's nonlocals are merged after it (Overton, 3.1.4). `fail` is not reached after, and a branch not reached merges as nothing. A variable whose insts do not merge, because it is free in one branch and bound in another, or part of it is, is a "mode mismatch", reported at the goal run last, with a note at each branch, at the branch's first goal, and every other such variable in notes after them, as mmc reports each; with three or more branches, counting those not reached, where the variable is ground in all but one and free in that one, mmc says it is "ground in 2 out of 3 branches" and notes only that one. A variable that is free in some branch and not used after is not merged, as in mmc, but one with a bound inst that does not merge is still an error, even when not used after.
- **Negation and conditions.** While a negation, or the condition of an if-then-else, is checked, the nonlocals of the negation or of the if-then-else are locked: a unification or call that binds one that is free is a "scope error", at that goal, which waits, as a mode error does, for the variable to be bound outside. Quantification makes a variable of the condition and the else part two variables, so the condition may bind what it shares only with the then part. A goal may bind the free parts of a locked variable that is partially instantiated, as in mmc. A negation binds nothing after it. Open terms will be allowed to bind inside a promise scope, as the manual's rule for solver types requires.
- **Trace goals** (reference manual, "Trace goals"). A trace goal may not bind its nonlocals, since it may not be compiled in or not run: they are locked as a negation's are, so a goal outside that binds one runs first, and one that binds it inside is a scope error ("Y is bound inside a trace goal, but is not local to it"). The first version of its `io(!S)` state variable is `unique`, and the last is live at its end and must be `unique` again, as for mmc, which takes the io state with `io.unsafe_get_io_state` and gives it back with `io.unsafe_set_io_state(di)`: clobbering it first is a unique-mode error at the goal that clobbers it, and giving back a shared one is "the trace goal must give back a unique io state". Both versions are of type `io.state`, even if the goal does not use them. The state variable is a new one, and hiding one of the clause's warns, as in mmc ("the new state variable !IO shadows the one outside"). A trace goal is checked whether or not its `compile_time` condition holds, as in mmc; code generation leaves it out. A `state(M, !S)` parameter needs mutables, whose declarations desugaring reports as not yet implemented, so a procedure with one is not checked.
- **Clauses** of a predicate with several are the branches of a disjunction, as in mmc. Each is checked with new head variables, `HeadVar__N`, and head unifications `HeadVar__N = X` at the arguments, before the body; so an argument's variable is free at first, and used only until its head unification runs. A head unification that waits is reported only if no other goal waits, as mmc does, and so is the unification of a single clause's head argument that is not a variable, as `p(A, A)`, which desugaring puts at the start of the body. The head's insts at the end of the clauses are merged, with a mismatch noted at each clause's `:-`, and then compared with the final insts, at the last goal run in the last clause. A `true` that is a branch counts as a goal run, at its position, but one in a conjunction or as a clause's body does not.
- **Clauses for one mode** (reference manual, "Different clauses for different modes"). A procedure's clauses are those without modes and those whose head's modes are the procedure's, compared as duplicate mode declarations are, by what the modes mean, so `R::(ground >> ground)` is for an `in` argument, and a function's are for its default mode too. Name resolution resolves the modes' names, as it does a declaration's. A clause for a mode its predicate does not have is an error, as in mmc, and is then for every mode, as mmc takes it; a predicate whose modes are inferred has no declared mode for such a clause to be for, so it is always this error. A procedure that no clause is for fails: it gets a clause with its predicate's head and `fail` as its body, the empty disjunction, which determinism analysis infers `failure`, as mmc does. An instance's clauses cannot have modes, which mmc reports as a use of an undefined function `::/2` (see "Clauses for one mode in an instance" in the register); desugaring reports it, once for the clause, which is then for every mode. The error is kept, though the manual says an instance's clauses are like a predicate's, because the purity rule for clauses for one mode needs a pragma that names the predicate, which an instance's method does not have, and `pred(m/N) is p` with `p`'s clauses for each mode does the same. Rejected: leaving a procedure without a clause with no body, which its callers would fail to link against, and erroring on it, which mmc does not.
- **No clauses.** A predicate or function of the module, not a type class's method, with neither clauses nor a `foreign_proc` for C is an error, as in mmc ("no clauses for predicate"). Without it, the procedure had no body, and its callers failed to link. It is not reported after an earlier error, since a clause that did not desugar may have been for it and the compilation fails anyway, nor, until the option goes, with `-fstub-unimplemented`, since the library's modules have predicates that code generation builds in, such as `float`'s arithmetic, or that are not written yet (`Semantics/modes/no-clauses.m`).
- **Constrained polymorphic modes** (reference manual, "Constrained polymorphic modes"; Overton, 4.2). The operations on constrained insts are the thesis's: an inst matches one with inst variables if it is known to be compatible with each of them; a unification keeps the inst variables of each side whose inst the result is a sub-inst of, one that matches it with the same uniqueness, so `X = Y` of `(I =< ground)` and `(J =< ground)` is `(I, J =< ground)`, and `X = a` narrows `(I =< ground)` to `(I =< bound(a))`; and a merge keeps those of every branch. A clause starts from the head's insts with the inst parameters in them, and a final inst with an inst variable needs a value that has it; mmc says one without it "became too instantiated". At a call, the callee's inst parameters are bound by the arguments' insts at their occurrences in the initial insts, to the greatest lower bound of the argument's inst and the constraint, if it matches the constraint; as in mmc, an earlier argument's binding is kept, and only occurrences in one argument are merged, so `app([A], [B], L)` of `bound(a)` and `bound(b)` is a mode error, though the thesis merges them all. An argument whose inst there is an inst variable narrowed by a unification binds nothing, as in mmc (see the register). The modes, with the bindings, are then checked and passed as without inst variables; a callee's inst parameter left unbound stays in the outputs. A lambda expression's inst variables are its own. A higher-order term of a name has the procedure's own modes, since mmc makes it a lambda expression that calls it: its remaining arguments are passed from their initial insts, with what the curried ones bound, and must get their final insts, so `P = id(A)` is a mode error. A higher-order call binds the term's inst variables as a call does, but, as in mmc, those numbered as the procedure's own are its own (see the register). As in mmc, two modes that differ only in inst variables are the same mode.
- **Higher-order code** (reference manual, "Higher-order"; Overton, 3.2.5). A higher-order inst carries the modes and determinism of the term, and a higher-order call is checked against them as a call is against a procedure's, implied modes included; the closure must have a higher-order inst of its kind and arity, or for a function no higher-order inst, which means the default `func(in, ..., in) = out is det`. So a function's higher-order inst matches `ground` only if it is the default, and an error that expects `ground` there prints the default, as mmc's does. One higher-order inst matches another of the same kind, arity and determinism if its modes accept the other's, as in mmc (the manual does not say): for each argument the expected initial inst matches the closure's, and the closure's final inst matches the expected one. So `pred(di(uniq_array), out(uniq_array))`, a named inst that expands to `unique`, is passed for `pred(di, uo)`, and so is `pred(ground >> clobbered, uo)`, which asks for less; `pred(in, out)`, which gives less, is not, nor is `pred(di, uo)` for `pred(in, out)` (`test/Semantics/modes/closure-variance.m`). Unifying two higher-order terms, or a lambda expression or higher-order term with a bound variable, is an error ("attempt at higher-order unification").
  - A constructor's argument may have a higher-order type with modes and a determinism, as `job(pred(int::out, io::di, io::uo) is det)` (reference manual, "Combined higher-order types and insts"). Mode analysis converts it to a higher-order inst, once for each constructor and argument. A construction needs the argument to match that inst, and an argument extracted from a ground term, by a deconstruction or a field access, has it, so that it can be called. Only there: the type checker reports such a type anywhere else, as on the right of an equivalence, inside another type or in a declaration, as mmc does.
  - A lambda expression waits until its nonlocals are ground, as mmc requires. Its body is then checked as a clause is, from its arguments' modes and the nonlocals' insts made shared, since the closure may be called more than once, with the nonlocals not live, as in mmc, so that clobbering one in it is an error of its inst ("T0 has inst ground, but unique is expected"), and its arguments' final insts must match; an error is reported at the goal in it, or at the lambda expression for a final inst, naming the argument `LambdaHeadVar__N`. Its term gets the higher-order inst of its modes, unique, and the nonlocals are shared. A function's lambda expression without modes has the default ones.
  - A predicate's or function's name, with its first arguments, makes a higher-order term of one of its procedures. With several procedures, the one is chosen whose initial insts the arguments of higher-order types match, as the manual says; mmc does not look at the others, so `P = m(1)` of a predicate `m(in, out)`, `m(out, in)` is an error, which says that the modes match more than one. The arguments are passed as a call's are, implied modes included, and must then be ground, like a lambda expression's nonlocals; the term gets the higher-order inst of the remaining modes.

### Determinism analysis

Determinism analysis (`check-determinism.cpp`) works on each procedure's body in the form mmc gives it after mode analysis, which `-fdebug-dump-determinism` prints. The procedure has one set of variables; a procedure of several clauses is a disjunction of them over head variables `HeadVar__N`, with an argument's variable the head variable itself when desugaring made it for a pattern; conjunctions are flattened and in the order mode analysis ran them; and a unification of a bound `X` with `f(Y1, ..., Yn)` deconstructs `X` into new variables, each followed by a test against its `Yi` if that was bound, as mmc writes `U = u(V, A), Z = V`. As mmc's mode analysis does, the form leaves out a construction or assignment of a variable not used after it, replaces a unification that cannot succeed by `fail` and leaves out the goals written after it (the head unifications, which come first, are written before the body), leaves out a branch of a disjunction, or a clause, that is `fail`, makes a disjunction in a disjunction its branches, and a disjunction of one branch that branch. So far the pass detects switches, eliminates common subexpressions, infers the determinism of goals, checks declared determinisms, checks committed choice, determinism casts and determinism requirements, and infers the determinisms of procedures declared without one. It runs only if mode analysis found no errors, as mmc stops after them.

- **Switches** (reference manual, "Switches"; Henderson, Somogyi and Conway, "Determinism analysis in the Mercury compiler", 1996, section 3). The candidates of a disjunction are its nonlocals that are bound before it, in variable order. A disjunct tests a candidate if, after only unifications other than calls, a deconstruction tests it or a variable unified with it, either way round; a `some` scope is looked into, and a nested disjunction whose every branch, followed by the goals after it, tests the candidate is split into one disjunct for each, with those goals copied; mmc does not split a disjunction inside such a branch. A candidate that every disjunct tests, against at least two functors, makes a switch; if none does, one that some disjuncts test against at least two functors makes a partial switch, the others following it as a disjunction, in which switches are detected again. The disjuncts that test a functor are its case, a disjunction if there are several, those that test it directly first, in order, then the parts of split ones, the last split first; cases are in order of functor name and arity, integers by value. A disjunct that starts with a disjunction whose branches each only deconstruct the candidate itself, with arguments not used after, is in mmc the goals after it in the case of each of those functors, without the tests, and the cases that have only it are one case for all of their functors (`case b/0 or c/1`); one with goals before it, a `some` scope, an alias or any other goal in a branch is split as above. A disjunction is split on the candidate and the variables unified with it outside `some` scopes; a test after a scope may be of a variable unified with the candidate in it. A switch can fail if the variable's inst before it allows a functor of its type that has no case, as `bound(a ; b)` does not; one on a type without constructors, such as `int`, can always fail. Inside a case, a test of its variable against a constant is `true` in mmc, so it does not count for another switch, nor is a disjunction after it split, though a test after it counts (`determinism/case-splits.m`), and a switch on the same variable has only that case, which cannot fail, or is `fail`; a test of a variable unified with it is kept.
- **Choosing a candidate**, as mmc does, which the manual leaves open. Of full switches, the first that cannot fail, else the first on a type without constructors, else the first; of partial ones, the first that cannot fail, else the one with the most functors, else the first. If every disjunct tests some candidate against the same functor, there is no switch but a full one that cannot fail or is on a type without constructors, and if there is none the disjuncts are left as they are, for common subexpression elimination to take the test out (see the register).
- **Common subexpression elimination** (ibid., section 4). In a disjunction, or the cases of a switch, the first candidate that every branch deconstructs with the same functor, after only unifications, through aliases and passing over the tests of a switch's variable against constants (but not those of a variable unified with it, which mmc keeps: in a case of the switch on `X`, `Z = X, Z = 0, ...` and `V = X, V = 0, ...` both test `X` against 0, which moves out), is deconstructed before it instead, into new variables, which each branch assigns to its own; a variable whose inst has free parts in the functor's arguments is left alone. If anything moved, the body is simplified as mmc's mode analysis does when it runs again: knowing the functor of each switch's variable in its cases, and of variables deconstructed and assigned, it makes a deconstruction against another functor `fail`, with the rest of its conjunction, and deletes the goals of a case that cannot be reached; it deletes constructions and assignments of variables not used after them, where a compound goal after one uses the variables it had before its own goals were deleted, and a `fail` replacing a unification uses its variables, and it deletes the tests of a switch's variable against constants, and branches that are `fail`, and a conjunction left in a conjunction, as a disjunction with one branch, is part of it; then switches are detected again in the whole body, until nothing moves. A single-functor type, `u ---> u(t, int)`, is so switched on its arguments.
- **Goal determinism** (reference manual, "Determinism checking and inference"; Henderson, Somogyi and Conway, section 5.1). A determinism is whether a goal can fail and whether it has zero, one or more solutions. A call has its callee's declared or inferred determinism, a higher-order call its term's inst's, and a function application its function's. A field access or update is the unification the manual defines it by, which fails when the term's constructor is not the field's: det when the type has only that constructor, and semidet when it has others (`Semantics/determinism/field-access.m`). An assignment and a construction are det, and so is a lambda expression, whose body is inferred with the arguments its modes make inputs bound and checked against its declaration; a test of two variables is semidet, even of a type with one value. A deconstruction's argument bound before it is a test of the argument, unless the variable's argument is free, which the unification binds, as when mode analysis built the term first from free variables: `P = p(T3, mk(2)), P = p(T4, _)` with `T3` still free is det, as in mmc. A deconstruction is det if its variable's inst allows no other functor (an inst `bound(...)` of an `int` counts), if it is the test of a switch's case, or if a deconstruction before it, or a switch around it, gives that functor, passed on by assignments; that last only when common subexpression elimination changed the body, after which mmc checks its modes again, and so knows more than the first mode analysis did: without that, `Z = S` before `S`'s case test does not tell mmc `Z`'s functor. A construction gives none. A conjunction can fail if a conjunct can before one with no solutions; a disjunction can fail if all its disjuncts can, and has more than one solution if one disjunct has, or two have any; a switch takes the most of its cases and can fail if a case or the switch itself can; an if-then-else whose condition cannot fail is its condition and then part, else as both parts; a negation is det if its goal is failure, failure if det or multi, erroneous if erroneous, else semidet. A call of an erroneous or failure procedure makes the rest unreachable for mode analysis, as in mmc, so `( X > 0, Y = X ; error("no") )` binds `Y` in every branch that can succeed; mode analysis then leaves out the goals after it, and the then part of an if-then-else whose condition it is, so their errors are not reported, though their variables count as used until mmc quantifies the body again, as for a unification replaced with `fail`. An if-then-else whose condition has no solutions is its else part, as in mmc, where the manual counts the then part too (register). The negation of `true`, or of a conjunction of `true`s, is `fail` for mode analysis too, as in mmc, so the goals after it are not reached; a negation whose goal fails only by inference is not. A goal that fails only by inference cuts nothing: the goals after it are checked, and still give the reasons that a goal can fail, but not that it can succeed more than once, unless no solution is allowed.
- **After mode errors.** As in mmc, determinism analysis runs on the procedures without mode errors when other procedures have them; only errors before mode analysis, such as type errors, stop it (`CheckDeterminism`'s `analyse`). A procedure without a declared determinism that has a mode error is `erroneous` for its callers, since it stays at the fixpoint's start, as in mmc.
- **No outputs.** A goal with more than one solution, but no variable that it binds and that is used outside it, has at most one, unless it is impure (reference manual, "Interfacing nondeterministic code with the real world"). Used outside goes by quantification after switch detection: the head, the other conjuncts and the parent's, the condition and then part of an if-then-else for each other, but not the other branches of a disjunction or switch, so a goal that switch detection copied into several cases is counted once in each. The innermost such goal is pruned, as mmc does for disjunctions. mmc infers a conjunct other than a disjunction that has no outputs, such as a switch, in a context where only its first solution is wanted, and so marks it and the disjunctions inside it `cc_multi` or `cc_nondet` instead of pruning them; the procedure's determinism, and its errors, are the same.
- **Committed choice.** A committed choice call is allowed only where just its first solution is wanted (reference manual, "Committed choice nondeterminism"). That is the body of a `cc_multi` or `cc_nondet` procedure or lambda expression, and any goal with no outputs (as above), including a negated goal. Where a conjunction is in such a context, so is its last conjunct, and so is each conjunct before conjuncts that cannot fail. Where an if-then-else is, so are its then and else parts, and so is its condition if the then part cannot fail. Before a goal that mode analysis finds `erroneous`, by declared determinisms, only the first solution is wanted, as nothing after it asks for another; the manual says only that a goal after a committed choice call may not fail, and mmc does not count a goal `erroneous` only by inference. The parts of disjunctions, switches and scopes inherit the context. A committed choice call, higher-order call or function application anywhere else is an error at the call, as in mmc ("call to predicate \`p'/1 with determinism \`cc_multi' occurs in a context which requires all solutions"). Its notes are the goals after it that can fail, in the conjunctions around it and in an if-then-else's then part, found as for a declaration's notes; of one after it that cannot fail, those in its disjuncts, a switch's cases, an if-then-else's then and else parts (not its condition) and a scope's goal, as mmc records them. A goal with no outputs, where only the first solution is wanted, keeps the goals after it as notes, for a call in it that a goal in it makes need all its solutions, and so does a determinism cast's goal, but not a negated goal (`determinism/no-outputs.m`). The call then counts as having more than one solution. Where only the first solution is wanted, a goal with more than one is committed choice, as mmc marks it: a call if its callee is, and a compound goal if each of its parts with more than one solution is in such a context too. A condition outside such a context, whose then part can fail, makes its if-then-else `nondet` inside a `cc_nondet` procedure, for example. The procedure's own determinism is the committed choice one if its body has more than one solution. Two modes of a predicate may differ only in cc-ness, one `multi` and the other `cc_multi`, or one `nondet` and the other `cc_nondet` (ibid.). Mode analysis accepts the pair, and either may be the one it chose for a call. This pass then makes the call run the committed choice one where only its first solution is wanted, and the other elsewhere, with a copy of the call's modes that names it (`determinism/cc-twins.m`). A parallel conjunct must be `det` or `cc_multi` (ibid., "Goals"), but mode analysis does not check parallel conjunctions yet, so neither does this pass.
- **Determinism casts** (reference manual, "Goals"). `promise_equivalent_solutions Vars Goal` and `arbitrary Vars Goal` succeed at most once where their goal can succeed more than once, so `multi` and `cc_multi` become `det`, and `nondet` and `cc_nondet` become `semidet`; only the first solution of their goal is wanted, so it may make committed choice calls. `promise_equivalent_solution_sets Vars Goal` is as its goal; the `arbitrary` scopes in it are the casts. Each lists the variables its goal binds: those whose insts have free parts before it and that are used outside it, as mmc's quantification finds them after mode analysis, none if mode analysis finds that the goal's end cannot be reached (after a call or a unification that cannot succeed, in every branch). Mode analysis deletes a construction or an assignment of a variable used nowhere after it, so a variable used only there is not used outside (`R1 = M` in `( arbitrary [M] m(M), R1 = M ; R1 = 3 ), R = 0`). Which ones it deletes goes by its liveness, from before the deletions, as in mmc: an assignment of a variable that only a deleted one uses is kept, so in `( promise_equivalent_solutions [C] ( 3 > 1, C = A ), D = C ; D = A ), promise_equivalent_solutions [E] ( E = D )`, with `E` not used after, only `E` is extra (`determinism/before-deletion.m`). It turns a unification that cannot succeed into `fail`, but quantification still finds its variables, for the cast and for whether a goal has outputs, until mmc quantifies the body again: after it deletes an assignment (not a construction), or checks the modes again after common subexpression elimination. As in mmc, one that binds variables it does not list is an error ("the \`promise_equivalent_solutions' goal binds a variable that is not listed: Y"), and so is one that lists others, bound before, local to the goal, or not in it ("lists an extra variable: X"), each with the variables in their order. An `arbitrary` scope outside a `promise_equivalent_solution_sets` scope is an error, where a lambda expression starts afresh and `promise_equivalent_solutions` does not count, as is one that lists a variable of the scope it is in, and a `promise_equivalent_solution_sets` scope in another, with a note at the outer scope; the casts apply all the same. The errors do not keep the pass from checking the procedure's declared determinism, as in mmc. Where a cast's goal can succeed more than once, the reasons given inside it for a declaration not satisfied are only the goals that make it fail, as in mmc; where it cannot, they are as elsewhere. Switch detection and common subexpression elimination look into scopes of every kind, not only `some`, as mmc does, and stop at a call in one. Where no solution is allowed, a negation that can succeed is a reason too ("the negated goal can fail", in mmc's words). A scope that switch detection copies is checked once. `generate-switch-programs.py --casts` adds casts to the generated modules (`random-casts-*.test`, `casts.m`). Of 2,400 generated modules (1,600 with `--committed --casts`, 800 with `--casts`), every procedure's determinism and every error line agree with mmc; 58 differ only in the labels of their goals, as do 51 of the 2,400 modules without casts. (Two procedures whose determinism differed, c27_11 p1 and c3_19 p2, came from a test's bound argument and a split after a case's constant test, now fixed.) (A committed choice call in an if-then-else condition that mmc reported and merkc did not, c28_21, came from deleting assignments transitively, now fixed.) Not handled: mmc's common subexpression elimination of a case's own functor tests in a disjunction inside the case, which merkc splits instead, and so does not quantify the body again.
- **Trace goals** (reference manual, "Trace goals"). A trace goal must be `det` or `cc_multi`: only the first solution of its goal is wanted, so it may make committed choice calls, and as it binds nothing used outside, the goals around it see at most one. One that can fail is an error ("the trace goal has determinism semidet, but must be det or cc_multi"), with the committed choice determinism, `cc_nondet` for a goal that can also succeed more than once, and the procedure's determinism is then one that can fail, with the goals inside that make it so as the reasons, as in mmc. Whether its `compile_time` condition holds makes no difference. Its impurity does not leak (Purity checking).
- **Determinism requirements** (reference manual, "Goals"). The goal of `require_<det> Goal` must have that determinism exactly, a tighter one being an error too ("the goal in this scope is required to be det, but its determinism is semidet"), with the reasons of a declaration that is not satisfied. A goal with more than one solution is committed choice where only its first solution is wanted, as in mmc, so `require_cc_multi m(Y)` in a `cc_multi` procedure is met though `m` is `multi`. The goal of `require_complete_switch [X] Goal` must be a switch on `X`, not on a variable unified with it, nor a conjunction or a single disjunct ("the goal inside the require_complete_switch [X] scope is not a switch on X"), with a case for each functor `X` can be bound to there, by its inst ("the switch on X is required to be complete, but it does not cover c/1"; for a type without constructors, "but it is not"). The arms of the switch in `require_switch_arms_<det> [X] Goal` must make the promises `<det>` makes, as a declaration must; one with more than one solution is acceptable in a committed choice context only if only its first solution is wanted. Each arm that is not is an error at the arm, with its reasons; the switch need not be complete. As in mmc, a switch on another variable has its arms checked so too (register). A scope that switch detection copies is checked once. `generate-switch-programs.py --requires` adds the scopes to the generated modules (`random-requires-*.test`, `requires.m`). Of 1,600 generated modules (800 with `--requires`, 800 with `--committed --casts --requires`), every procedure's determinism and every error line agree with mmc but for one, r14_26, the gap noted under determinism casts: mmc's common subexpression elimination in a case, which merkc splits, so that merkc does not quantify the body again; 42 differ only in the labels of their goals.
- **Determinism inference** (reference manual, "Determinism checking and inference"). The determinisms of the procedures declared without one, all local to the module, are the least fixpoint of the rules above, starting from `erroneous`, as in mmc, where the manual says `det` (register), so that `loop(X) :- loop(X)` is `erroneous`. Each step infers every such procedure's body with the others' determinisms so far, joined with its own last one in the lattice, so that the steps end; then every body is checked once more, with its messages. Such a body is in a context where all its solutions are wanted, so a committed choice call in it is an error and makes it `multi` or `nondet`, as in mmc. A function's default mode is declared `det`. An exported procedure must have a declaration, an error of mode analysis, and so must the procedure of a higher-order term, as mmc makes the term a lambda expression with its callee's declared determinism before inference ("the predicate \`p' has no declared determinism, so a curried call to it may not be used as a lambda expression"; it reports this before mode analysis, and so without the mode errors elsewhere in the module). A procedure whose modes were not checked has no determinism, and neither has one that calls it without its being declared (`DeterminismUnchecked`). `generate-switch-programs.py --inferred` declares some generated predicates without a determinism, and adds predicates so declared whose bodies call the others and each other (`random-inferred-*.test`, `inference.m`, and `unreachable.m` for what the sweeps found). Of 3,200 generated modules (1,600 with `--inferred`, 1,600 with `--committed --casts --requires --inferred`), every procedure's determinism and every error line agree with mmc; 178 differ only in the labels of their goals, most of them the labelling of goals with no outputs above, or if-then-elses whose then part has no solutions, which mmc labels by the manual's rule though it infers the procedure's determinism by its own. The rules the sweeps brought in left the 6,400 earlier modules as they were, but for d50_30, which now agrees.
- **Checking a declaration.** An inferred determinism must be within the declared one in the lattice; if it is tighter, there is a warning that the declaration could be tighter (not for a function's default mode). An error is at the declaration, with a note at each goal that makes the difference (ibid., section 5.3): a call that can fail, succeed more than once, or both, or, with no solutions declared, succeed at all; a unification that can fail; a switch that does not cover functors of its variable's type, or can fail, for `int`; a disjunction with more than one disjunct with solutions, and the goals of each disjunct that can fail if the disjunction cannot; each conjunct; the condition of an if-then-else for its solutions and both parts unless the condition cannot fail; a negation that can succeed; goals in a case of a switch, prefixed with the case. A procedure that cannot succeed but is declared to has no notes, as in mmc. A disjunction made of a switch's case is where its first disjunct in the source is. A mode of a function whose arguments are all `in` and whose result is `out`, the primary mode, is an error if its inferred determinism has more than one solution, as in mmc, which goes by the inferred determinism and not the declared one; the declaration is then checked as any other (see the register).
- **Testing.** `utils/type-oracle/compare-switches.py` compares the structure of each declared procedure with mmc's after common subexpression elimination (`--dump-hlds 45`): its switches, with variable, whether they can fail and cases, disjunctions, if-then-elses and negations; `generate-switch-programs.py` makes random modules for it (`test/Semantics/determinism/random-switches-*.test`). Of the probes and about 1900 generated procedures (seeds 1 to 16), four differ, all from seeds 13 and 15, and all in a case of a switch where its variable is tested again against conflicting functors (`S = c(K1)` then `S = c(K2)` or `S = b` then `S = c(K)`): there mmc's order of deleting the goals that cannot be reached and detecting switches again gives a different nesting from merkc's. With `--determinism` it compares mmc's dump after determinism analysis (`--dump-hlds 50 --dump-hlds-options d`): each procedure's inferred determinism, each switch's, disjunction's, if-then-else's and negation's, committed choice ones included, and the lines of mmc's errors, which must be those of merkc's errors and notes; `generate-switch-programs.py --determinism` declares the predicates and lambda expressions with random determinisms and calls predicates of each determinism, some without outputs (`random-determinism-*.test`, `goals.m`, `goal-errors.m`). Of 800 generated modules (seeds 1 to 20) and the probes, every procedure's determinism and every error line agrees; 18 procedures differ only in the determinism of goals inside them, or in nesting: 6 are nesting differences like those above, 11 are disjunctions that mmc marks `cc_multi` or `cc_nondet` inside a goal with no outputs (see "No outputs"), and one is both. `generate-switch-programs.py --determinism --committed` also declares and calls committed choice predicates (`random-committed-*.test`, `committed.m`). Of 1600 such modules (seeds 1 to 40) and 800 without `--committed` (seeds 21 to 40), every procedure's determinism and every error line agrees; 55 procedures differ only in the labels of goals inside them or in nesting, as above. Two differences in determinism were in switch detection, and are fixed: tests through aliases that common subexpression elimination did not move out, and a disjunction left with one branch that was not part of the conjunction around it, so that switches in it were not found (`alias_common` and `one_left` in `switches.m`).

### Uniqueness checking

Uniqueness checking (`check-uniqueness.cpp`) is the second phase of unique mode analysis, which needs determinism analysis's bodies and goal determinisms (Overton, 3.2.3; reference manual, "Unique modes": "a value is not considered `unique` if it might be needed on backtracking"). It walks each body whose determinism was inferred, in execution order, with the variables bound so far and those that are `mostly_unique`, and checks each call's arguments, from their insts before it with the marks applied, and the head's final insts. As in mmc, only the first error of a procedure is reported, and a first-phase error in it comes first and suppresses its determinism checking. The rules, found by probing mmc, are mmc's but for two of the if-then-else's, where mmc misses values that are needed on backtracking; `-fmmc-uniqueness` has mmc's for those too, and the oracle uses it:

- **After a goal that can succeed more than once,** the variables bound before it and used after it are `mostly_unique`, since backtracking into it runs what follows again, and so are the outputs of a call that can, since the callee may need them for its next solution. A committed choice call is never backtracked into, nor, where only the first solution is wanted (a `cc_multi` or `cc_nondet` procedure or lambda expression, a negated goal), a goal with no goal after it there that can fail.
- **Commits.** A `promise_equivalent_solutions` or `arbitrary` scope, and a goal with no outputs, whatever its determinism (mmc infers such a goal where only its first solution is wanted), commit to their first solution: inside them, a goal is backtracked into only if a goal after it there can fail, and what follows them is not run again, so does not count as used. A `promise_equivalent_solution_sets` scope does not commit; the `arbitrary` scopes inside it do. A `require_<det>` scope changes nothing.
- **A disjunction** that can succeed more than once makes the variables bound before it that it uses `mostly_unique`, in every disjunct, the last one too. One where only the first solution is wanted, or that has at most one because its outputs are not used, runs a later disjunct only after an earlier one fails, so only a disjunct that can fail makes the values it uses `mostly_unique`, and only in it; the merge passes them on. Disjuncts whose end mode analysis does not reach are left out, and a disjunction with one left is a conjunction.
- **An if-then-else's condition** makes a variable bound before it that the else part uses too `mostly_unique` while it runs, if it clobbers it, or what an assignment, construction or deconstruction in it makes from it, and so what it makes from it is `mostly_unique` too. Once the condition has succeeded the else part is not run, so the condition is checked again without them for what the then part starts from. mmc looks only for a clobber of the variable itself, does not pass the mark on to what is made from it, and keeps it in the then part (see the register); with `-fmmc-uniqueness`, merkc does the same. A condition whose end mode analysis does not reach makes the if-then-else its else part.
- **After an if-then-else,** what is used is used after its condition, then part and else part, since backtracking into one of them runs it again. mmc counts only what the then part uses as used after the condition, and nothing as used after the then and else parts, so nothing used after an if-then-else is `mostly_unique` because of backtracking into it (see the register); `-fmmc-uniqueness` does the same. Where only the first solution is wanted, nothing after the condition is run again unless the then part, or something after the if-then-else, can fail, and then nothing counts as used after the condition, in both modes, as in mmc: `( if m(X), X > 1 then updu(X, T0, T) else T = T0 )` in a `cc_multi` procedure is accepted. It once counted the then part's uses, and rejected such a condition in `main`, which mmc accepts (2026-11-06, found by the first nondeterministic code; `Semantics/uniqueness/sound.m`).
- **A lambda expression's body** is checked where the closure is made, as mmc does, as a procedure of its own: its head variables are bound as their modes have them, those its modes do not clobber are used at its end, a committed choice one wants only its first solution, and its head's final insts are checked, from its modes' (mode analysis has checked that its own match them). A closure made from a name is a lambda expression whose body calls it, so a closure of a `multi` or `nondet` predicate with a `uo` argument is an error at the closure. A higher-order call's arguments are checked against its term's modes, as a call's against its callee's.
- **A negation's goal** has the variables used after the negation that it clobbers, or clobbers what it makes from, `mostly_unique`, and only its first solution is wanted; a use that clobbers nothing, as a `ui` argument, leaves them unique. In the first phase, inside a negation nothing outside counts as live, as for mmc's `if G then fail else true`; the values used after it are this phase's.
- **What is made from a `mostly_unique` value,** by an assignment, a construction or a deconstruction, is `mostly_unique` too, in the parts made from it: a term built from a `mostly_unique` value and a unique one is `unique(p(mostly_unique, unique))`, as in mmc, and a field taken out of a term is `mostly_unique` if its part is. So a unique term's fields are as any value: a field taken out of a term before a goal that can succeed more than once, or of one bound before it after it, is `mostly_unique` after it, a term rebuilt after it from fields taken before it is `mostly_unique` with them, and the if-then-else rules find a field that the condition clobbers and the else part needs through its term, which mmc's rules (`-fmmc-uniqueness`) miss (`nested.m`). A head variable is used at the end unless its mode clobbers it.
- **I/O state arguments.** A procedure with exactly two arguments of type `io.state`, one bound at the start and one free, whatever their uniqueness (`di` and `uo`, `mdi` and `muo`, or `in` and `out`), must be `det`, `cc_multi` or `erroneous`, by its declared determinism, or the inferred one if it has none: "invalid determinism for p(di, uo): a procedure with I/O state arguments must be det, cc_multi or erroneous, but it is multi", at the declaration, as in mmc ("invalid determinism for a predicate with I/O state arguments"). One with a single such argument, two inputs, two outputs or two pairs is not checked, nor a lambda expression, nor a procedure with mode errors; an instance method is. The manual has no such rule (see the register).
- **Instance methods.** As in mmc, a determinism error of an instance method is reported at its definition in the instance, its clause or its `pred(...) is` item, not at the type class's method declaration.
- **Arrays** are unique by default, through the sound array stub (Standard library, "Unique arrays"): `array_di` and `array_ui` take a unique array, so an array shared by an assignment, a construction or an `in` argument of the program's own cannot then be updated; the library's own predicates that read an array keep it unique. With `-fmmc-uniqueness`, the manual's stub makes them all `ground`, as in mmc. On realistic array code (`test/Semantics/uniqueness/arrays.m`: a sieve, a histogram, a bubble sort, folds over an index and over the array, closures, committed choices and field syntax) the sound default rejects what mmc accepts in two ways only: an array read by a predicate of the program's own that takes it `in`, which shares it, and then updated (the fix is to declare the reader `array_ui`); and an array updated after a choice point, which mmc lets every solution see, as `solutions` of `( X = 1 ; X = 2 ), array.set(0, X, A1, A)` gives two arrays whose element is 2. It accepts what mmc rejects where a closure over a unique array is folded by `array.foldl`, or a term of a number and a unique array is built by `di`/`uo`, since the array is then unique. `generate-unique-programs.py --array` makes random modules whose value is an array, which the oracle compares with mmc under `-fmmc-uniqueness`, where only clobbering is checked (`random-array-1.test`, `random-array-2.test`).
- **Messages.** A call's argument is "mode error in argument 2 of the call to pred m.p/3: T has inst mostly_unique, but unique is expected", and a head variable "mode error: argument 2, T, did not get sufficiently instantiated: its final inst is mostly_unique, but unique is expected", or "had the wrong inst", at the last goal run. As in mmc, a bound inst made `mostly_unique` that has a bound argument, `mostly_unique(t(mostly_unique(3)))`, does not match `ground(mostly_unique)`, though a constant does (see the register).

`utils/type-oracle/generate-unique-programs.py` makes random modules whose predicates thread a unique value through updates that clobber it (`di`, `uo`) or keep it for backtracking (`mdi`, `muo`), constructions, assignments and calls of each other, between goals that can succeed more than once or fail, for `compare-switches.py --determinism`, which compares every error line and determinism with mmc's (`test/Semantics/uniqueness/random-unique-*.test`; `backtracking.m` for the rules, and `determinism/deleted.m` for what the sweeps changed in pass 5). With `--scopes`, its goals may also be lambda expressions of each determinism, closures of helpers with unique arguments, `arbitrary` scopes in `promise_equivalent_solution_sets` scopes, `require_<det>` scopes and `all` goals (`random-scopes-*.test`; `scopes.m` for the rules). With `--io`, the value is the I/O state, and the helpers write or keep it (`random-io-*.test`; `io_state.m` for the rules). With `--ui`, the helper that reads the value takes it `ui`, so that it must still be unique there. With `--nested`, a goal may also put the value in a unique pair, `unique(p(unique, unique))`, with a new value, and take it out again after up to two goals on the pair: helpers that update its first field, keeping it for backtracking or not, or swap its fields, a deconstruction and a rebuild, or goals that can succeed more than once or fail (`random-nested-*.test`; `nested.m` for the rules). No pair is passed to an `in` argument (see the register). `sound.m` has the two if-then-else rules where merkc's default differs from mmc's. Of 430 generated modules, 800 with `--scopes` and 400 with `--io`, every error line and every procedure's determinism agree with mmc; 14 differ only in the labels of their goals, most in procedures with an error of this phase, where mmc's labels are not those its own rules give (`multi` and `failure` in a conjunction labelled `nondet`), or inside goals with no outputs. Of 480 with `--ui`, three differ: one reports the same final-inst error at another line, one has a determinism message mmc gives after a mode error and merkc does not, and in one mmc accepts a constructed value that a `ui` call has read and then a nested condition clobbers, but `-fmmc-uniqueness` rejects it, as mmc does the same with a head variable (merkc's default accepts both, rightly). Of 480 with `--nested` (seeds 401 to 412, a third with `--scopes` and a quarter with `--ui`), every error line and every procedure's determinism agree with mmc, after two fixes the first sweep found: the second phase now marks only the parts of a term made from a `mostly_unique` value, where it had marked the whole term, which reported a final inst error that mmc does not; and a construction wakes the goals that wait for any of its arguments, not only its free ones, which changed the waiting goal reported first.

### Polymorphism analysis

Polymorphism analysis (`polymorphism.cpp`) decides, for each procedure, which `type_info`s and `typeclass_info`s it takes as hidden arguments and which each of its goals passes, and where each comes from. It follows mmc's order and kinds of source, so that its dump (`-fdebug-dump-polymorphism`) can be compared with mmc's HLDS after its polymorphism pass; MLIR generation will build the type_infos from it. It is the representation of the manual's polymorphism by run-time type information, which the manual leaves to the implementation; the calling convention is mmc's (Jeffery's thesis, chapter 3 for `typeclass_info`s and chapter 4 for existential types).

- **Hidden arguments.** A procedure takes one `type_info` for each type variable of its signature that no class constraint has, before its other arguments, a function's result included, in the order of their first appearance in its declaration, so `rev(U, T)` takes U's first, whether its body uses them or not, and then one `typeclass_info` for each constraint, in their order: `mix(T, U, V) <= sh(U)` takes T's, V's and `sh(U)`'s. Equivalence types are expanded first, so `e(T) == pair(T, T)` gives one for T. A predicate whose signature is inferred takes them in the order of the inferred signature's variables, as mmc's. An instance method takes the instance's, for its type variables and its constraints, and then the method's: for `c(list(T)) <= sh(T)` and a method `m(T, U, V) <= sh(V)`, `sh(T)`, U's and `sh(V)`'s.
- **Constrained type variables.** A type variable that a constraint has has its `type_info` in the `typeclass_info` of the first constraint that has it, at the place of the type that has it, numbered from 1 after the type class's superclasses, as mmc numbers them: T's is the second of `sub(T)` for `sub(T) <= sh(T)`. If that type is not the variable itself, as in `sh(list(T))`, T's is that type's argument; mmc passes the type's as T's (see the register).
- **Typeclass_infos at a call,** one for each constraint of the callee, as the type checker proved it (Jeffery's thesis, 3.1.4): the caller's own; a superclass's, taken out of one of the caller's through as many superclasses as it takes, breadth first; a constant for a constraint without the caller's type variables, `sh(list(int))`; or a cell of an instance's, with the `type_info`s of the instance's type variables that its constraints do not have, the `typeclass_info`s of its constraints, proved in turn, those of its type class's superclasses on its types, which the type checker did not need and which merkc proves the same way, and the `type_info`s of its types. A method call is a call of the method's signature, whose type class's constraint is its first: `m(X, Y, Z, N)` passes U's, `c(T)`'s and `sh(V)`'s.
  A constant's fields are filled in as a cell's are, and only the dump tells them apart, so that code generation has the instance, its type_infos and its premises for either. The predicates made from do loops take the clause's constraints, the same array and so the same numbers, where the loop's body needs them. Only a loop that needs an existential type's constraint is not translated.
- **At a call,** the callee's type variables are bound by matching its argument types with those of the arguments, and for each, in order, the goal passes the caller's own hidden argument for one of its type variables, a constant for a type without them (`int`, `list(int)`), a cell built from its arguments' type_infos for another (`list(T)`), and `void` for a type variable nothing determines, which type checking reported as unresolved polymorphism; a type with only such variables is a constant, `list(void)`. A function application passes them for its result too, as does a field access or update, and a call in a lambda expression's body passes them from the enclosing procedure's.
- **Unifications.** A test of two values whose type has the procedure's type variables needs that type's type_info, to call its unification procedure; an assignment, construction or deconstruction needs none. mmc's HLDS after polymorphism shows no type_info at such a test, so these are merkc's own and are not compared. `builtin.compare` is a call like any other, and is.
- **Existentially typed procedures** (Jeffery's thesis, chapter 4) give their callers, after the hidden arguments they take, a `type_info` for each existentially quantified type variable that no existential constraint has, in the order of their first appearance, and then a `typeclass_info` for each existential constraint, in theirs: `all [U, W] some [T, V] (mix(T, W, V, U) => (two(T, V), sh(T))) <= sh(W)` takes U's and `sh(W)`'s, and gives `two(T, V)`'s and `sh(T)`'s. Each clause gives them for the types it chose, which are the same in every clause, as a call passes them: a constant, the clause's own hidden argument (`bound(U, U)` gives U's), a cell, or what one of its goals gave. The type checker proves the existential constraints at the goal number after the clause's goals; mode analysis's copy of a clause of a predicate with several, with its `HeadVar__N` unifications, keeps those proofs there, past the unifications. The dump prints what each clause gives as `results:`; mmc gives them once, after the switch of the clauses, so the comparison takes the different ones.
- **What goals give.** A call of an existentially typed predicate or function gets those `type_info`s and `typeclass_info`s, as outputs, for the opaque types the type checker gave its existential variables, and the caller then uses them as it does its own hidden arguments: a type's `type_info` is the one the call gave, or, for a constrained type, taken out of the `typeclass_info` it gave; the caller's constraints on such a type, the type checker's proofs from the call's existential constraints, are the `typeclass_info` it gave or a superclass's taken out of it, and an instance's cell can have it. The dump names such a type `E<n>`, or by the procedure's own existential variable when a clause gives it as that. A construction with an existentially typed constructor, `'new f'(...)`, passes the `type_info`s of the constructor's existentially quantified variables, in their declared order, and the `typeclass_info`s of its constraints, as a call passes them, but none for its type's parameters; a deconstruction gets them, as a call does, in a switch's case as elsewhere. mmc deletes a construction whose result nothing uses, and merkc leaves it out too. When common subexpression elimination moves the same deconstruction out of a switch's arms, the deconstruction it moved has the first arm's types, and each arm assigns its own variables from its fresh ones: such an assignment makes the arm's given types the moved deconstruction's, whose `type_info`s and `typeclass_info`s the arm then uses, as mmc's arms use the moved one's.
- **Closures.** mmc makes a closure of a predicate's or function's name, `P = two(T)`, a lambda expression whose body calls it with the curried arguments and the lambda's own, `P = (pred(V1::in, V2::out) is det :- two(T, V1, V2))`, and its polymorphism pass then makes the type_infos and typeclass_infos in that body, as for any call there. So a closure passes what that call would, its callee's type variables bound by the curried arguments' types and then by the closure type's arguments and result: `P = use` at `pred(list(U), int)` passes `sh(list(U))`'s instance cell. That holds in lambda expressions and instance methods, of methods, and for types that goals gave; a higher-order call passes nothing, since the closure has them. The dump prints such a goal as `closure`. A closure of a field access function needs a declared mode (reference manual, "Field selection"), as in mmc.
- **Not analysed,** and so left out of the dump and the comparison: instance methods with existential types.
- **What is not compared.** Where mmc makes the type_infos, and whether it reuses one made earlier in the procedure (within a conjunction, not across branches), are its own choices; only the hidden arguments and the types each call's type_infos describe are.

`utils/type-oracle/generate-polymorphic-programs.py` makes random modules whose polymorphic predicates and functions call each other and library predicates at types that bind the callees' type variables to the callers' own, to types without them, to types built from both and, now and then, to nothing, and test and compare values of type variables in if-then-elses. With `--classes`, the modules also have type classes, some with superclasses and one now and then with two parameters, instances for `int`, `string`, lists, maybes and pairs, with constraints on their type variables or not, whose methods call the method or a superclass's on their parts, and constraints on the predicates' type variables; bodies then call methods and constrained predicates at types that the caller's constraints or the instances satisfy. With `--closures`, which goes with the others, a call is now and then made through a closure, with some of its arguments curried, or through a lambda expression whose body makes it. With `--existentials`, the modules also have existentially typed predicates and functions, half with an existential constraint, and existentially typed constructors, half with a constraint; bodies call the former and take apart inputs made with the latter, use what they get as their own type variables' values, give it back as their own existentially typed outputs, and construct with `'new'`. `compare-polymorphism.py` compares each procedure's hidden arguments, outputs among them, where its constrained type variables' type_infos are, what its clauses give, and each call's, construction's and deconstruction's type_infos and typeclass_infos, each by what it describes and where it comes from, with those of mmc's HLDS dump after determinism analysis (`--dump-hlds 50 --dump-hlds-options vx`), instance methods by their instance, with the type variables named by their places among the hidden arguments, since inferred signatures and instance methods name them differently; `--infer` adds `--infer-all` and `-finfer-modes` (`test/Semantics/polymorphism/`: `type-infos.m`, `typeclass-infos.m` and `existential-types.m` for the rules, `constrained-types.m` and `existential-clauses.m`, which are not compared, `closures.m`, `random-polymorphism-*.test`, `random-typeclasses-*.test`, `random-existentials-*.test`, `random-closures-*.test`). They agree on 400 modules without type classes, 1,786 procedures, after one fix to mode analysis that the sweep found (the clobbering choice under Calls, above), and on 400 with them, 4,596 procedures, of which 143 calls take a superclass's typeclass_info and 86 build an instance's with others in it. The type class sweep also found that mmc does not warn that an instance method's determinism could be tighter, since its declaration is its type class's; merkc now does not either. With `--existentials`, they agree on 4,617 of 4,618 procedures in 400 modules, with 687 clause results, 1,491 calls that give type_infos or typeclass_infos, 167 deconstructions and 471 constructions with existentially typed constructors; the other passes, for a superclass in an instance's cell, the same `typeclass_info` that mmc does, `c0(T)`, but taken straight out of the caller's `c2(T)`, where mmc takes it out of `c1(T)`, which it took out of `c2(T)` for the instance's premise, a choice of path that is not compared further. That sweep found the renumbering of the existential constraints' proofs under several clauses, and the assignments that common subexpression elimination makes between given types (above). With `--closures`, alone and with each of the others, they agree on all 3,383 procedures of 400 modules, with 842 closures, 221 of them passing typeclass_infos, and 584 lambda expressions.

### Diagnostics

- **Format.** Modelled on Clang's: a severity, a location, highlighted ranges and attached notes, printed with the source line and a caret. Each message has an identifier, so warnings can be enabled, disabled or made errors one by one.
- **Reported against the parse tree.** A mode error inside a DCG rule, for example, points at the rule as written, not at the clause it expands to.
- **Analysis continues after errors.** A procedure with errors is excluded from MLIR generation, but other procedures and other SCCs are still checked, so one run reports as many problems as possible.
- **Warnings** follow the same passes: singleton variables, unused imports, suspected occurs-check failures, unifications that cannot succeed, and misplaced `%$omp` directives.
- **As implemented,** only `unselected-message` (Processes and mailboxes, "The `receive` goal") has an identifier, and the options `-Wunselected-message` and `-Wno-unselected-message`; it is the only warning mmc does not give. Its message ends with `[-Wunselected-message]`, as Clang's do.

### Mapping to `merk`

The output of semantic analysis is the annotated AST, one `ProcInfo` per procedure, and the module's interface file; there is no other intermediate form. MLIR generation reads them directly, one procedure at a time, as ClangIR's code generator reads Clang's AST:

- **Values.** Once modes are known, each variable is produced exactly once on each path. So a map from variables to SSA values, updated at each producer and read at each consumer, is all MLIR generation needs, and the output is in SSA form from the start.
- **Locations.** Each operation carries the location of the parse-tree node behind its semantic node, and variable names are recorded as `NameLoc`s for debug information.
- **Types.** `int`, `float`, `char` and the sized integers become builtin MLIR types such as `i64` and `f64`. Other types become `!merk.term<…>`, closures `!merk.closure`, and type infos `!merk.typeinfo`. `io.state` has no values to pass, so its arguments are left out.
- **Done so far:** the procedures, goals and constants listed in Lowering and code generation, "What is lowered so far". A string is `!merk.string`.

| Semantic form, as the `ProcInfo` classifies it | `merk` output |
| --- | --- |
| Procedure | `merk.proc` with a determinism attribute. Type-info and dictionary parameters come first, then the inputs as block arguments; outputs are results |
| Conjunction | The conjuncts' operations, in the `ProcInfo`'s order |
| Construction `X = f(A, B)` | `merk.construct` |
| Deconstruction that cannot fail | `merk.deconstruct` |
| Deconstruction that can fail | A one-arm `merk.switch` whose default fails |
| Assignment `X = Y` | No operation: `X` maps to `Y`'s value |
| Test of two integers, floats, characters or enum constants | An `arith` comparison |
| Test of two other values | `merk.unify_test`, which calls the type's unify procedure |
| Call | `merk.call` to the chosen procedure, with type-info operands first and consumed operands marked |
| Unification with a function application, `X = f(Y1, …)` where `f` resolves to a function | A call of the function's chosen procedure, as for a call; builtin arithmetic such as `int.+` becomes the matching `arith` operation |
| Implied-mode test after a call | `merk.unify_test` of the call's fresh result against the original value |
| Closure construction, including a partial application such as `add_square(A)`; higher-order call | `merk.closure`; `merk.call_closure` |
| Switch | `merk.switch`, one region per arm |
| If-then-else, negation, disjunction | `merk.ite`, `merk.not`, `merk.disj` |
| Commit | `merk.commit` around the committed goal |
| Parallel conjunction | `merk.par_conj` |
| OpenMP directive scope | The `omp` dialect's operations, built inside the `merk.proc`: `omp.target`, and `omp.parallel`, `omp.wsloop` and `omp.loop_nest` for a loop, with the clauses as their operands and attributes. There is no `merk` operation for them (Language extensions, "Loops") |
| `try`, `throw` | `merk.try`, `merk.throw` |
| Quantification, `promise_*` and `require_*` scopes | No operation; they only affect checking |
| `trace` scope | Its goal, if its compile-time condition holds; otherwise nothing |
| Unification of open values | `merk.open_unify` and the other open-term operations |

- **Branch results.** A switch, if-then-else or disjunction produces the variables its arms bind: those the `ProcInfo` records as going from free to bound across it. They become the operation's results, and each arm yields them in the same order, as `scf.if` does. This is why mode analysis keeps instantiation states at branch points.
- **Polymorphism.** Type-info and dictionary operands are materialized where the `ProcInfo` says they come from: a parameter, a field of a deconstructed existential, a superclass of another dictionary, or a constant type-info value.
- **Uniqueness.** Consumed (`di`) operands carry an attribute, so later passes can update in place, or move a message instead of copying it.

## Language extensions

Five extensions are added: processes with typed mailboxes, loops, parallel loop annotations, a sendability rule, and open terms. A program that uses none of them is plain Mercury and pays nothing for them.

### Processes and mailboxes

The API is a library module. This interface, with stub bodies, passes Melbourne Mercury 22.01.9's type, mode and determinism checks, together with a client that uses every part of it: a counter server with a selector over two mailboxes, the two-step priority receive, `request` and `send_request`. The `receive` goal (below) is sugar over it.

```mercury
:- type mailbox(M).                         % accepts messages of type M
:- type timeout ---> after(int) ; infinity. % milliseconds; after(0) polls

:- pred spawn(pred(mailbox(M), io, io)::in(pred(in, di, uo) is det),
    mailbox(M)::out, io::di, io::uo) is det.
:- pred spawn_with_stack(int::in,           % stack size in bytes
    pred(mailbox(M), io, io)::in(pred(in, di, uo) is det),
    mailbox(M)::out, io::di, io::uo) is det.
:- pred new_mailbox(mailbox(M)::out, io::di, io::uo) is det.
:- pred close_mailbox(mailbox(M)::in, io::di, io::uo) is det.
:- pred send(mailbox(M)::in, M::in, io::di, io::uo) is det.

    % Waiting on one or more mailboxes.
:- type selector(R).
:- func new_selector = selector(R).
:- func selecting(mailbox(M), func(M) = R, selector(R)) = selector(R).
:- func selecting_matching(mailbox(M)::in,
    pred(M, R)::in(pred(in, out) is semidet), selector(R)::in)
    = (selector(R)::out) is det.
:- type received(R) ---> message(R) ; timeout.
:- pred receive(selector(R)::in, timeout::in, received(R)::out,
    io::di, io::uo) is det.

    % One mailbox.
:- pred receive(mailbox(M)::in, pred(M, R)::in(pred(in, out) is semidet),
    timeout::in, received(R)::out, io::di, io::uo) is det.
:- pred any(M::in, M::out) is semidet.      % the selector that takes anything

    % Monitors.
:- type monitor_ref.
:- type down_reason.
:- type down_info ---> down_info(monitor_ref, down_reason).
:- pred monitor(mailbox(T)::in, mailbox(M)::in, (func(down_info) = M)::in,
    monitor_ref::out, io::di, io::uo) is det.
:- pred demonitor(monitor_ref::in, io::di, io::uo) is det.
:- func reason(down_info) = down_reason.

    % Request and reply.
:- type reply(Rep) ---> reply(Rep) ; timeout ; down(down_reason).
:- pred send_request(mailbox(Req)::in, (func(mailbox(Rep)) = Req)::in,
    mailbox(Rep)::out, io::di, io::uo) is det.
:- pred request(mailbox(Req)::in, (func(mailbox(Rep)) = Req)::in,
    timeout::in, reply(Rep)::out, io::di, io::uo) is det.
```

- **Send** never blocks. It deep-copies the message for the receiver and returns.
- **Receive** blocks until a message matches or the timeout expires, and returns `message(R)` or `timeout`, which only ever means that the time ran out. `no` would say less, and would also have covered what follows. A receive that can never get a message, from a closed mailbox, from another node's, or over a selector with no open mailbox, is a mistake in the program, as only a mailbox's owner receives from it and closes it, so it is a run-time error at once; on a device, which cannot see that a mailbox is closed, it is a timeout (Rejected: a third result, `closed`, which every receive would have to handle for a case that should never happen). It takes the oldest message for which the `semidet` selector succeeds; the rest stay queued in order. Erlang's `receive {reply, Ref, S} -> …` becomes the selector `(pred(M::in, S::out) is semidet :- M = reply(Ref, S))`. `receive/6`, on one mailbox, is `receive/5` over a one-mailbox selector.
- **Order is Erlang's.** Erlang's `receive` takes the first message in the queue that matches any clause; the order of the clauses only decides which clause handles a message that matches several (Erlang reference manual, Expressions, "Receive"; checked with OTP 24). Typed mailboxes never hold an unknown message, so a mailbox is a plain FIFO, and a selector keeps this rule across all its mailboxes: it takes the matching message that arrived first.
- **Exhaustiveness:** a receive loop declared `det` must handle every message constructor. Removing one case is a compile error: "the switch on Msg does not cover \`stop'/0".
- **No backtracking over messages:** send and receive thread the unique `io` state, so they cannot appear in nondeterministic code.
- **`any` is `det`** in fact, and mmc warns that its `semidet` declaration could be tighter. It is declared `semidet` only to fit the selector's mode; a `det` `receive_any` would avoid the warning.
- **As implemented** (2026-11-07, `library/process.m`): the mailboxes of one process, `new_mailbox`, `close_mailbox`, `send`, the one-mailbox `receive` and `any`, with this interface, which mmc accepts. A handle is a slot of the runtime's table and its generation (Message passing, "So far"). `receive` is written in Mercury over `foreign_proc`s: it waits for the message at a position, tries the selector on it, and removes it if the selector succeeds, or goes on to the next. Selectors too, with `new_selector`, `selecting`, `selecting_matching` and `receive/5`: a selector is a list of cases, each a mailbox and a function from its message type, existentially typed, so that each case keeps its own. Each case looks in its mailbox from where it last stopped, past the messages it rejected; the runtime stamps each message in the order of arrival over all mailboxes, and the receive takes the case's message with the lowest stamp. Of cases that accept the same message, which can happen only when they share a mailbox, the one added first takes it. If no case finds a message, the receive waits for any arrival or close after the count it read before looking, so it needs no registration with each mailbox; it finds nothing at once when every mailbox is closed or another node's. `spawn`, monitors and request and reply come with processes (`CodeGen/process-local.m`, `CodeGen/process-messages.m`, `CodeGen/process-selectors.m`). Since 2026-11-27 the compiler makes each call of the one-mailbox `receive` a `merk.receive`, which lowering makes the runtime's loop, so its body here runs only where the compiler leaves the call (Receive goals, "Compiled, `receive/5`"); `receive/3` over a selector value is still this library's. Each call of `send/4` is a `merk.send`, with the message in its own type, which on the host lowering makes one call of the runtime, `merk_send`, with the handle's cell, and on a device the device runtime's send, which names the message's type, by whose key the host knows it (`INPROGRESS.md`, Concurrency in merk, step 2 (a); `CodeGen/send.m`); `send` passed as a closure is still this library's. `new_mailbox`, `close_mailbox`, `stop`, `monitor` and `demonitor` are merk operations too (step 2 (b), `CodeGen/mailbox-ops.m`): on the host `close_mailbox` and `stop` are one runtime call each with the handle's cell, and the others stay this library's calls, as only this module can build a mailbox or a `monitor_ref`. Every spawn is a `merk.spawn`, which names the body the process runs, and which lowering makes this library's call, or a kind's `'spawn_at$Kind'`, again (step 2 (c1), `CodeGen/spawn-ops.m`). As mmc has no process module to compare with, `CodeGen/process-checks.m` checks itself: round trips of generated terms of every kind a message holds, checks that a message shares nothing with the sender's term, which `foreign_proc`s overwrite in place, and a run of random sends, receives, closes and stale handles against a model, a list of queues. `CodeGen/process-selectors.m` checks receives over random selectors in the same way, against queues whose messages carry their order of arrival. The runtime's unit tests (`unittests/Runtime/MailboxTest.cpp`) test what one thread cannot reach: receives woken by a send or a close, timeouts, many senders, a selective scan while messages arrive, the table of mailboxes growing, and a receive over two mailboxes woken by either, by a close, or by a message to neither, which it ignores, and taking messages in order while they arrive.

**Kinds of message.** The kinds of message a process handles are the constructors of one discriminated union, its protocol, as Erlang's tagged tuples are:

```mercury
:- type counter_msg
    --->    increment(int)
    ;       get(mailbox(int))
    ;       stop.
```

A constructor costs a tag in the pointer bits, as Erlang's atom tag costs a word in a tuple. A process cannot add constructors to a type it does not own, so it uses more mailboxes for three kinds of message: replies to its requests, `down` messages from monitors, and messages in another module's protocol. A selector waits on them together and maps each mailbox's type into one result type, as Gleam's `Selector` does:

```mercury
:- type server_event
    --->    message(counter_msg)
    ;       worker_down(down_reason).

    Sel = selecting(Self, (func(M) = message(M)),
        selecting(Downs, (func(D) = worker_down(reason(D))), new_selector)),
    receive(Sel, infinity, MaybeEvent, !IO)
```

The mapping happens in the receiver, so senders know nothing of it. Separate mailboxes also limit what each sender may say: a client that holds only `Self` can send `counter_msg` and nothing else. A selector is a value, so a loop can build it once; the compiler can build constant selectors statically.

**Priority** is Erlang's two-step receive: look for a high-priority message with `after(0)`, then wait for whichever message is oldest.

```mercury
    receive(Downs, any, after(0), MaybeDown, !IO),
    (
        MaybeDown = yes(D),
        MaybeEvent = yes(worker_down(reason(D)))
    ;
        MaybeDown = no,
        receive(Sel, infinity, MaybeEvent, !IO)
    )
```

A selector option for strict priority between its cases can be added later if programs need it. Strict priority can starve the lower cases, which is why it is not the default.

**Which receive to write.** There are three forms, and `select` belongs only to the last:

- **Every message, in order:** `receive(Box, any, Timeout, Got, !IO)`, with a match on `Got` after it. This is the form to use when one mailbox's messages are all handled as they arrive, since it says that no message is skipped. A message that fits no later pattern has been taken all the same, so the program must handle it. It is the only form a target region has today (Send and receive in a target region).
- **Selected messages of one mailbox:** `receive(Box, Selector, Timeout, Got, !IO)`, with a `semidet` predicate, such as `is_reply(Ref)`, to take a reply out of order. Messages it does not accept stay queued, in order, for a later receive.
- **Several mailboxes, or arms by pattern:** a selector built with `selecting` and `selecting_matching`, or the `receive` goal below, with `-freceive-goal`. Each arm of the goal is `select(Mailbox, Pattern) -> Goal`, even if there is only one mailbox; what its arms leave out stays queued.

**The `receive` goal.** Building a selector, a result type to map every mailbox into, and a switch on `message(...)` is boilerplate. The `receive` goal writes the same loop directly. The goal receives one message; each arm selects the messages it wants, by mailbox and pattern:

```mercury
loop(Count, Self, Downs, !IO) :-
    receive [timeout(after(5000)), io(!IO)] (
        select(Self, increment(N)) ->
            loop(Count + N, Self, Downs, !IO)
    ;   select(Self, get(ReplyTo)) ->
            send(ReplyTo, Count, !IO),
            loop(Count, Self, Downs, !IO)
    ;   select(Self, stop) ->
            true
    ;   select(Downs, _) ->
            io.write_string("worker died\n", !IO),
            loop(Count, Self, Downs, !IO)
    ;   timeout ->
            io.write_string("idle\n", !IO),
            loop(Count, Self, Downs, !IO)
    ).
```

- **Syntax.** `receive Params Arms`, shaped like `trace` and `try`. The parameters are `timeout(T)`, with a `timeout` from the library, and `io(!IO)`, the state variable that the wait and the arms thread. Each arm is `select(Mailbox, Pattern) -> Goal`, or `timeout -> Goal`, and the arms are joined by `;`. `select` is not an operator, so the arms are ordinary terms; the term reader needs only `receive` as a binary prefix operator, with `trace`'s priority. `receive(...)` written as a call, with no layout before the parenthesis, stays an ordinary call, qualified or not, so the library predicates keep their name. As with `trace`, `receive` as a name on its own is then an operator, so it needs parentheses, `(receive)`, and a module cannot be named `receive`.
- **The option.** The operator departs from mmc's operator table, so it exists only with `-freceive-goal`. Without it, a file reads exactly as mmc reads it, and test 5 (Unparser and round-trip tests) stays exact, as `-fopenmp` keeps plain files plain.
- **Conversion.** The converter reads the arms into a `ReceiveGoal` node with one child per arm, instead of an if-then-else chain. An arm that is neither form, a missing `io(!IO)`, a parameter given twice, more than one `timeout` arm, or a `timeout` arm without a `timeout` parameter or the other way round, is an error. With neither, the timeout is `infinity`. The canonical layout is a disjunction's, with each arm's goal on the lines below its head.
- **Meaning.** The goal is the selector code above:
  - Arms for different mailboxes may be written in any order, mixed freely. The compiler groups them by mailbox, keeping the order of each mailbox's arms, which is the only order that matters: a message is in one mailbox, so only that mailbox's arms compete for it. Each mailbox, by the text of its term, becomes one `selecting_matching` case, the first written added first, whose `semidet` predicate tries that mailbox's patterns in order and returns the arm and the pattern's variables. A predicate whose first arm takes anything, as `select(Downs, _)` does, accepts the first message, so its scan stops there, as a `selecting` case's would.
  - `receive/5` takes the oldest message, across the mailboxes, that some arm selects. A message that several arms select goes to the first of them, as in Erlang's clauses.
  - A switch on the result runs the arm's goal, with the pattern's variables bound. The goal is `det` if every arm's goal is.
  - **A pattern's variables.** One that occurs outside the goal, as `Ref` in `select(Replies, reply(Ref, S))`, is tested in the predicate, so it must be ground before the goal; mode analysis says so otherwise. The others are the arm's own: fresh copies in the predicate, which come back through the result. So an arm's pattern cannot bind a variable for the goals after the receive goal; its goal can. The rule goes by where a variable occurs because desugaring, before mode analysis, builds the selector and cannot know insts. Deciding by inst instead, Erlang's rule, comes later (`INPROGRESS.md`, The receive goal: later), and changes no program that compiles now: under this rule a variable of a pattern that is not ground before the goal, such as a hole of an open term, is a mode error, as for any lambda expression's nonlocal. One case gives a puzzling error under this rule: a tested variable bound only after the goal, as in `receive [io(!IO)] ( select(B, N) -> true ), N = 1`, lets mode analysis move the pure goals of the switch on the result before the call, whose implied mode then makes the goal `semidet`. The code is still right, since only pure goals move; the inst-based rule removes the error, since the variable is then the arm's own.
  - **The result** needs no type of the program's: `library/process.m` exports, for the expansion only, `receive_arms(A, B)`, whose `receive_rest` applied I times to `receive_arm` of the variables is arm I's result, the last arm's without `receive_arm`, with `receive_none` for no variables and a tuple for several, and `receive_goal`, which is `receive/5` with a result of process's own type, since the module need not import `maybe`. So the expansion names only process, which the module must import, or a receive goal is an error.
  - **Every mailbox closed.** A receive whose mailboxes are all closed would wait for a message nobody can send; with or without a `timeout` arm, it is the run-time error "receive: every mailbox is closed or another node's" instead.
- **Selective arms.** The arms need not cover a mailbox's type. A message that no arm selects stays queued for a later `receive`, as in Erlang. Since that can leave messages piling up, a mailbox whose arms leave a constructor out draws the warning `unselected-message`, unless some other `receive` in the same predicate selects it. `-Wno-unselected-message` turns it off.
  - **What counts as selected.** A mailbox is its term's text, as for grouping the arms, over all the clauses of the predicate, so `Self` in two clauses is one mailbox. An arm selects the constructor of its pattern's functor, whatever the arguments, so `select(Box, data(1, _))` counts for every `data/2`: the warning is for messages that nothing in the predicate is written to take, not a check that the patterns cover every value, which would warn about every receive that waits for a particular reply. An arm whose pattern is a variable of its own selects every message; a tested variable, one that occurs outside the goal, selects no constructor. A type without a known set of constructors, such as `int`, a type variable or an abstract type, is selected only by such a variable.
  - **Where.** Once per predicate and mailbox, at the mailbox of the first arm for it, listing the constructors left out in the order of the type's definition. A predicate with a type error is left out, since its arms' constructors are not known.
  - **When.** It needs the mailboxes' types, so it is a pass of its own after type checking (`lib/Semantics/check-receives.cpp`); it runs after mode analysis, whose table of the types' constructors it uses. Desugaring records each selector case's mailbox and which of its arms take every message on the case's lambda expression (`ReceiveCase`), and the pass reads the patterns' constructors from the conditions of the case's chain of if-then-elses, where type checking chose them.
- **Compiled** (2026-11-27): code generation makes the expansion's selector and call one `merk.receive`, which names each mailbox's predicate (`INPROGRESS.md`, Concurrency in merk, step 1), and lowering makes it a loop over the runtime's candidates (`merk.select`, `Lowering.cpp`, `LowerSelect`): the runtime offers the oldest untried message, by stamp, to its mailbox's predicates in order, each called directly, and takes the first one selected; no selector or closure is made. On the host each mailbox keeps a cursor at the last message passed, so a receive looks at each queued message once (`runtime/mailbox.cpp`, `merk_select_next`); a GPU process's receive does the same over its rings, in each mailbox's order but in no order across mailboxes. A GPU process's goal selects any message a GPU process may receive, cells and arrays too, and frees it and what its case made of it after the case's last use (The device runtime, "Selected messages in GPU processes"). `CodeGen/receive-goal-host.m`, `CodeGen/process-gpu-select.m` and `CodeGen/process-gpu-select-cells.m` test them; `benchmarks/receive-goal` measures the host's (Measurements, "Receive goals on the host"), and `benchmarks/gpu-select` a GPU process's against receive/5 (Measurements, "Receive goals in GPU processes").
- **Compiled, `receive/5`** (2026-11-27): every call of the one-mailbox `receive` is a `merk.receive` too, of one case, `plain`, giving `received(R)` (`INPROGRESS.md`, Concurrency in merk, step 1 (d)). A selector that is a named predicate or a lambda is its procedure, with the values its closure captured; any other selector is a closure, which the case calls. On the host it is the receive goal's loop, so a selector that rejects gets the cursor; `any` calls no matcher, and alone is one call of the runtime, `merk_select_first`, which takes the head of the queue and leaves anything else to the loop. On a device, `any` is the device runtime's `merk_device_receive` call, in any compile, as before; any other selector is not yet implemented there. A receive whose messages are a type variable's, as `open.receive`'s, keeps the message as its word, noted for the collector by R's type_info. `CodeGen/receive-plain.m` tests it; `benchmarks/receive-goal`'s receive/5 cases measure it (Measurements, "Plain receives on the host").
- **Tests.** `Parser/convert/receive.m` and `receive-errors.m` read the goal and its errors, with the canonical layout and round trips in the unparser's tests; `Semantics/desugar/receive.m` checks the expansion, and `Semantics/receive/` the errors of each pass and the warning; `CodeGen/receive-goal.m` runs the counter loop above and the other cases at -O0 and -O2, its output written by hand, since mmc has no receive goal.
- **Priority** is still the two-step receive: a `receive` with `timeout(after(0))` and only the urgent arms, whose `timeout` arm is the ordinary `receive`.
- **Guards, a later extension.** An arm may add a guard after its pattern, `select(Box, reply(R)), R > 0 -> Goal`, as Erlang's `when` does. The guard runs inside the mailbox's `selecting_matching` predicate, after the pattern matches; if it fails, the arm does not select the message, which the mailbox's later arms may still select, or which stays queued. A guard is any pure `semidet` goal. Erlang restricts guards to a fixed set of built-ins that have no side effects, so that choosing a message cannot change the world; purity checking gives the same guarantee with ordinary predicates. A guard sees the pattern's variables and those bound before the goal, and the variables it binds go to the arm's goal with the pattern's. It needs no new operator, since `,` binds more tightly than `->`.

**Request and reply.** `request(Counter, (func(R) = get(R)), after(1000), Reply, !IO)` asks the counter for its value:

1. It monitors the server, delivering any `down` message to a private mailbox. A server that is already dead delivers one at once.
2. It creates a fresh `mailbox(Rep)`, here `mailbox(int)`, builds the request by applying the function to it, here `get(ReplyTo)`, and sends it. These two steps are `send_request`.
3. It receives from the reply mailbox and the `down` mailbox, with the timeout.
4. It removes the monitor and closes both mailboxes, then returns `reply(N)`, `timeout` or `down(Reason)`.

As implemented (2026-11-08, `library/process.m`), the server's mailbox must be on this node, as a monitor's must, and a remote one reports that it is not supported yet; `send_request` works across nodes. A server whose process lives on but has closed the mailbox is not noticed, as a monitor watches the process: the request then waits for its timeout.

The server answers with an ordinary `send(ReplyTo, N, !IO)`. A fresh mailbox per request has four effects:

- **Each request has its own reply type.** A process can call servers that reply with different types without adding them to its own protocol.
- **No scanning.** The caller waits on a short queue of its own, and its other messages stay queued, untouched, until `request` returns.
- **No stale replies.** A reply after the timeout, or a second reply, goes to a closed mailbox and is dropped, so it can never surprise a later receive.
- **A dead server is noticed at once,** through the monitor, rather than after the timeout.

Erlang's `gen_server:call` works the same way: it creates a monitor that is also an alias, a temporary address for the caller, sends the request with it, and selectively receives the reply that carries it. The alias is deactivated afterwards, so late replies are dropped; Erlang added aliases in OTP 24 for exactly this. A fresh reply mailbox is a typed alias.

While a process waits in `request`, it handles no other messages, so two servers that call each other synchronously wait until one times out, as with `gen_server`. `send_request` avoids this: it returns the reply mailbox, which the caller adds to its own selector, and the caller closes that mailbox with `close_mailbox` when it is done with it (Distribution and wire format, "Remote calls").

A `:- process` declaration removes the boilerplate. It expands like `:- mutable` does today:

```mercury
:- process counter(int) receives counter_msg.

% expands to
:- pred counter(int::in, mailbox(counter_msg)::in, io::di, io::uo) is det.
:- pred spawn_counter(int::in, mailbox(counter_msg)::out, io::di, io::uo) is det.
:- pred spawn_counter_on(node::in, int::in,
    maybe_error(mailbox(counter_msg), spawn_error)::out, io::di, io::uo) is det.
```

The declaration is the process kind's contract: what it is spawned with and what it receives. A module may put it in its interface section and keep the definition of `counter` in its implementation, or in another program altogether (Distribution and wire format, "Remote spawn").

- **Several mailboxes.** `receives` may list more than one message type, each a mailbox of its own, in order. `:- process server(config) receives control_msg, data_msg` gives `server` and `spawn_server` one `mailbox(control_msg)` and one `mailbox(data_msg)` each, after the arguments. Clients can then be given only the mailbox they need: one that holds only the data mailbox cannot send `stop`. A process could create the second mailbox itself and send it out in a message, but every client would then have to receive it before using it, so the declaration says it directly.
- **No `sends` clause.** A process can send only to mailboxes it holds: those it was spawned with, those in messages it receives, and those it creates, which it can hand out only inside messages. Every type it can send is therefore reachable from its argument and message types, through the `mailbox(T)` types inside them, and the compiler computes that set from the declaration. A list of sent types would repeat it, and could not be complete, since the process may send to any mailbox it is given later. Two cases stay outside the set by design: an existential envelope's payload, which travels opaque (Opaque payloads at relays), and a mailbox found through a registry, whose type is in the registry's own declaration.

A module defines process kinds; it is not itself a process. Exporting the mailbox as an abstract type and keeping the message constructors private forces other modules through the module's API predicates, as Erlang's gen\_server does by convention.

**Process declarations as implemented** (2026-11-10, step 4a of GPU processes without `omp target`, docs/INPROGRESS.md):

- **Syntax and the option.** `:- process Kind(Types) receives Types`, with `on gpu` after it for a kind that runs on a GPU (decision D1). `process` is a prefix operator with the other declarations' priority, and `receives` and `on` are infix operators that bind less tightly than `,`, which separates several message types: the declaration reads as `process((Kind receives Types) on gpu)`. mmc has none of them, so they exist only with `-fprocess-declarations`, as `receive` exists only with `-freceive-goal`. Even then they are operators only in an item that begins with `:- process`, and `process` only there. **Rejected: operators everywhere**, as `do` and `receive` are. Every program with processes imports the module `process`, and `:- import_module int, process, string` would then be an error, an operator used as an operand; a constructor `on`, as in `turn ---> on ; off`, would be one too.
- **Conversion.** The converter reads a `ProcessDecl`: the kind's name, which is not module-qualified, its argument types, its message types in order, and whether it runs on a GPU. While the declaration's terms exist, it makes the expansion as the terms it would be written as, and converts them as items: the kind's `pred` declaration, and, for one message type, `spawn_Kind`'s declaration and its clause. The names in them are qualified, `io.io`, `process.mailbox`, `process.spawn` and the module's own kind, so that they mean the same whatever else the module declares. The node keeps the expansion out of its fields, so the parse tree prints and unparses as written. The canonical layout puts message types that do not fit on the line below it, indented.
- **Expansion.** `ExpandProcesses` (`lib/Semantics/expand-processes.cpp`) puts the predicates into the items, after the declaration, which stays: the declarations where the declaration is, so that a declaration in the interface exports them, and `spawn_Kind`'s clause in the implementation section, or at the end of the module. Every later pass sees ordinary declarations and clauses. The module loader expands an imported module too, without the clause. The module must import `io` and `process` where the declaration is, as for any declaration that names them; name resolution says so otherwise. A kind declared twice, or with its predicate declared as well, is a predicate declared more than once.
- **Spawning at a place** (step 4c): the declaration also declares `spawn_Kind_at(Place, Args, Mailbox, !IO)`, with a clause that spawns at `process.host` through `spawn_Kind`, and at `process.gpu(N)` in its module's kernel there, or with a software error for a kind that runs on the host (GPU processes, "Spawning on a GPU as implemented"). Where the place is known to be a GPU, name resolution reports a kind that runs on the host at compile time instead (2026-11-30): when a goal before the spawn, in the same conjunction or one around it, unifies the place with `process.gpu(N)`, whether written in the spawn or bound to a variable first. Bindings inside a disjunct, a negation, an if-then-else's branches or a lambda body do not count, so a place chosen at run time, or passed as an argument, keeps the run-time error. **Rejected: a warning.** The spawn can only fail, and an error in a branch that is never taken is reported as Mercury reports a determinism error there. **Not done: following variable-to-variable unifications and constants across calls,** which would need constant propagation over the clause; the run-time error covers those. `Semantics/processes/spawn-place.m` tests it.
- **Spawning names the kind** (2026-11-11). A program writes `spawn(Kind(Args), Mailbox, !IO)` and `spawn(Place, Kind(Args), Mailbox, !IO)`, one name with the place first, as Erlang's `spawn(Node, Fun)`. The first is the library's closure `spawn/4`, as a kind applied to its arguments is a closure of its predicate. Desugaring makes the second, a call of `spawn/5` (unqualified or `process.spawn`) whose second argument is a name applied to arguments, a call of the kind's spawn-at predicate, so that the kind and its arguments' types are known at compile time, which spawning on a GPU needs; name resolution reports a name that is no kind's. The generated predicates are named `'spawn$Kind'` and `'spawn_at$Kind'`, which an unquoted name cannot spell, so programs do not call them and they do not clash with the program's own names; their software errors name `process.spawn`. A closure in a variable goes to the library's `spawn/5`, which runs it at `host` and is a software error at a GPU. Below, `spawn_Kind` and `spawn_Kind_at` stand for the two generated predicates.
- **Not yet implemented,** each reported: several message types, and a call of `spawn_Kind_on`, which needs remote spawn. Name resolution reports the last instead of an undefined predicate when a `spawn_Kind` that a process declaration made, of one less arity, is visible.
- **Tests.** `Parser/convert/processes.m` and `process-errors.m` read declarations and their errors, with the canonical layout and round trips in the unparser's tests; `Semantics/desugar/processes.m` checks the expansion, and `Semantics/processes/` the errors after conversion; `CodeGen/process-declarations.m` spawns kinds of its own module and of another's interface, one polymorphic, at -O0 and -O2, its output written by hand, since mmc has no process declarations.

Failure handling follows Erlang. An uncaught exception ends the process with that exception as its exit reason. A monitor delivers a `down_info` message to a mailbox the watcher names, through a function into that mailbox's message type, so a process with one protocol needs no second mailbox for it. Links, deferred for now, would deliver exit messages the same way. The semantics are in Runtime system, "Exceptions, links and monitors".

### Loops

Writing a small recursive predicate for every loop is tedious, and a counted loop that OpenMP can take is easier to see written as a loop than recovered from a recursion. Loops are Schimpf's logical loops from ECLiPSe (J. Schimpf, "Logical Loops", ICLP 2002), adapted to Mercury's types, modes and quantification. Like his, a loop means its translation into a recursive predicate, so it needs no semantics of its own and no declarations: the translation's types come from the clause that holds the loop, and its modes and determinism are inferred. Two other designs were considered. Zhou's `foreach` for B-Prolog (N.-F. Zhou, "Declarative Loops and List Comprehensions for Prolog", 2010) nests its iterators and adds accumulators and list comprehensions, but Mercury's state variables already are accumulators, and its iterators skip elements that do not match their pattern, which a typed language does not want. SAC's with-loops (S.-B. Scholz, "With-Loop-Folding in SAC", 1997) build arrays whose elements are independent by construction, which makes parallel loops safe and fusion possible, but they cover only arrays. Instead, as in C and Fortran, a parallel loop is an ordinary loop under an OpenMP directive, which is the programmer's promise (Parallel loop annotations, below): in general a compiler cannot prove such loops safe, which is why OpenMP exists.

```mercury
:- pred sum_list(list(int)::in, int::in, int::out) is det.
sum_list(Xs, !Sum) :-
    ( foreach(X, Xs) do !:Sum = !.Sum + X ).

:- pred saxpy(float::in, array(float)::in,
    array(float)::array_di, array(float)::array_uo) is det.
saxpy(A, X, !Y) :-
    N = array.size(X),
    %$omp target teams distribute parallel do
    ( for(I, 0, N - 1) do
        !Y ^ unsafe_elem(I) := A * X ^ unsafe_elem(I) + !.Y ^ unsafe_elem(I)
    ).
```

- **Syntax.** `( Iterators do Body )`, where `Iterators` is a conjunction of iterators and `Body` is a goal. `do` is an infix operator, `xfx` with `;`'s priority, 400 (1100 in 22.01's numbering), so a body that is a disjunction or an if-then-else is parenthesized. `do(...)` written as a call, with no layout before the parenthesis, stays a call. As an operand, `do` is then written `(do)`, as other operators are: mmc rejects `X = mod` too.
- **The option.** mmc has no `do` operator (it reports "Syntax error at token 'do'"), so a program with loops is not a Mercury program, and the operator exists only with `-fdo-loops`. Without it, a file reads exactly as mmc reads it, as with `-freceive-goal`.
- **Parsing** (implemented). The term reader knows `do` only with the option (`ReaderOptions`), and the converter makes a `do` written as an operator into a `LoopGoal`, which holds its `LoopIterator`s, each with its kind and its arguments as written, and its body. The converter checks what needs no types: each iterator is one of the forms below, a loop has at most one `for`, the counter of a `for` or a `count` is a variable, and a `for`'s step is a nonzero `int` literal. A `param` or a `foreacharg` gets an error that says why it is left out, and a loop in a DCG body is an error, since its state would be threaded invisibly. A `%$omp` directive before a loop applies to it, as to any goal. The canonical unparser lays a loop out as above: the iterators on the line of its parenthesis, after a space, and its body on the lines below.
- **Desugaring and quantification** (implemented). A loop becomes a `Loop` goal of the semantic form: its iterators, each with a variable for each argument, the state variables it threads, and its body.
  - *Scopes.* Before a clause is desugared, a walk of its parse tree finds each loop's variables and the regions around it, by the rule of Variables, below; a variable of the loop that occurs in no region around it gets a new variable there, so loops one after another have different variables of the same name (printed `I$10`), and a quantifier around the loops, `some [X]`, makes `X` occur around them, so they share it.
  - *Arguments.* The arguments around the loop, `Lo`, `Hi`, the list, `First` and `Last`, are flattened into goals before it; the patterns of the loop's own arguments, such as `foreach(K - V, Pairs)` or an `Out` of `KS + K`, are unifications at the start of its body. A `fromto` whose `Last` has no variables is marked as ending the loop.
  - *State variables.* Each one in scope that the body updates with `!S` or `!:S`, outside lambda expressions, is threaded: versions before the loop, at the start and the end of an iteration, and after it. One the body only reads is shared. Threading one with no value yet draws mmc's warning for an uninitialized state variable.
  - *Quantification* treats the body as it treats a lambda expression's, with the iterators' and the states' variables as its arguments, so the loop's nonlocal variables are those around it and the variables of the body only are local.
  - *Warnings*, both from desugaring: an iterator's variable that also occurs around the loop, and two `fromto`s with a variable in the same place.
- **Types and purity** (implemented). A loop is typed in its clause, as a lambda expression is, by the constraints its translation would give: a counter and its bounds are `int`s, a `foreach`'s list is a `list` of its element's type, a `fromto`'s four arguments have one type, and a threaded state variable has one type before the loop, in each iteration and after it. The loop's own types are not generalized, but a predicate whose types are inferred may hold a loop and is generalized as usual. The types then choose the overloads, so `fromto(0.0, S0, S1, Sum)` makes `S1 = S0 + Y` float's `+`. A type error names the iterator or the loop, as in "type error in for(I, 1, N): variable N has type float, but a counter and its bounds have type int". `foreach` needs the list module, as list syntax does; without it, "foreach(X, L) needs the list module, which is not imported". A loop is as impure as its body, with no annotation of its own, as an if-then-else is; the calls in its body are annotated as anywhere, and mmc reports the same errors for the translation. Mode checking takes a loop's translation (below); a loop it never sees, in a predicate with a type error, is reported as "not yet implemented: mode checking loops".
  - *Tests.* `Semantics/types/loops.m` has typed loops and `Inputs/loops_translation.m` their translation, with the types merkc gives declared, which mmc accepts as `det` and infers the same signatures for (`loops-translation.test`); `loop-errors.m`, `resolve/loops.m` and `purity/loops.m`, with its translation, have the errors.
- **Translation** (implemented). After type and purity checking, each loop becomes a call of its *loop predicate*, `p__loop_L_C`, named after the predicate and the loop's line and column, which calls its *body predicate*, `p__body_L_C`, in each iteration. Both are local to the module, with the clause's types as their signatures and the loop's purity, and no modes: mode analysis infers their modes, and determinism analysis their determinism, as for any predicate without declarations. Their clauses share the clause's variables and goal numbers, with the new ones after them, so the clause's types are theirs.
  - *The loop predicate* takes each iterator's state, a `for`'s counter and remaining trip count, a `count`'s counter and `Hi`, a `foreach`'s remaining list, a `fromto`'s accumulator and `Last`; then each threaded state variable's version in the iteration and after the loop; then the shared variables the body uses. With a `for` it is `( if Count = 0 then Ends else Steps, Body, Next, Recurse )`, and without one `( Ends ; Steps, Body, Next, Recurse )`. `Ends` unifies each list with `[]`, each `fromto`'s `Last` with its accumulator, each `count`'s `Hi` with its counter minus one, and each state variable's version after the loop with its version in the iteration; `Steps` unifies each list with `[X | T]`. A `fromto` whose `Last` has no variables puts `Last`'s functor in `Ends` and takes `In`'s pattern from the start of the body into `Steps`, so that the disjunction is a switch on the accumulator, as for Schimpf's `fromto(L, [X | Xs], Xs, [])`.
  - *The trip count* of `for(I, Lo, Hi, S)` is computed before the call: 0 if `Hi < Lo`, or `Lo < Hi` for a negative step, and otherwise, with `M = |S|` and `Small` and `Big` the lesser and greater bound, `Big - Small + 1` for `M = 1`, which wraps only for the whole range of `int`, and `Big div M - Small div M`, plus one unless `Big mod M < Small mod M`, for a larger stride, which cannot overflow. `I` advances by the step beside it; its last advance may wrap, but its value is not used.
  - *The body predicate*'s arguments are those of the iterators' own variables, the variables of the patterns taken into `Steps`, the state variables' versions in the iteration, and the shared variables, that the body uses.
  - *Modules.* `int`, whose arithmetic the counters use, is loaded when a loop has a `for` or a `count`, without being visible to the module's names, as `builtin` is. `-fdebug-dump-loops` lists each translated clause and its loops' predicates, with their signatures.
  - *Lists in lockstep* (implemented 2026-11-24). The translation cannot tell a list bound before the loop from one it builds, which mode analysis decides, so a `foreach` list's `L = []` in `Ends` and `L = [X | T]` in `Steps` are unifications that must match (`Unify::mustMatch`): as a construction, an ordinary one; as a test, determinism analysis counts it as one that cannot fail, and code generation throws where it would fail, its `merk.guard`s becoming `merk.throw_if`s of their negations, with `software_error("mismatched list lengths in the loop at m.m:12")`, the loop's file and line. So a loop over two bound lists, or a `for` and a bound list, is `det` when its body is (`loops/determinism.m`, `CodeGen/loop-mismatched-lengths.m`). A `fromto` with a ground `Last` is still a test that can fail: its pattern is the user's, and a loop over it alone is a complete switch anyway.
  - *Not yet.* The error that nothing ends a loop: such a loop is `multi`, and reported as a determinism error of the predicate. Errors found in a loop's predicates name them and their variables, not yet the loop's.
  - *Tests.* `Semantics/loops/translate.m` (the translation), `loops/determinism.m`, `types/loops.m` (the inferred modes) and `CodeGen/loops.m`, which runs loops to `max_int`, with a negative step and with strides, and prints what mmc prints for their translation written by hand. mmc's mode inference rejects `saxpy`'s translation written by hand, which merkc accepts (register, "Mode inference of a unique array argument").
  - *Constructors.* Mode analysis needs the signatures of all of a type's constructors to see that a switch is complete, and type checking makes a constructor's signature where the program uses it. So at a `foreach`, type checking makes those of all of `list`'s constructors, `[]` among them, which only the translation uses (`loops/foreach-nil.m`).
- **Parallel do** (implemented for a loop without clauses, step 5). MLIRGen finds the loop's translation under the directive's scope: the goals of the bounds, the trip count's computation and the call of the loop predicate, which `TranslateLoops` describes for each loop (`TranslatedLoop`: its predicates, its step, the trip count's test, whose arguments are the bounds, and the argument positions of each threaded value). It generates `omp.parallel`, the bounds' goals in it, as Flang computes the bounds, and `omp.wsloop` over an `omp.loop_nest` from `Lo` to `Hi`, `inclusive`, by the step, whose body calls the body procedure with the counter, the threaded arrays as given and the shared variables; the trip count and the loop procedure are not used, and after the loop each threaded array is the one given. A negative step is the nest's own, with `Lo` above `Hi`. Lowering needs nothing new: it flattens the goals of every region of an `omp` operation, nested ones too.
  - *Checks,* each an error that leaves the procedure out: the directive is before a loop; the loop has a `for` and no `foreach`, `count` or `fromto` that ends it; each value it carries from one iteration to the next, a `fromto`'s or a state variable's, is an array or named in a `reduction` clause, and not the io state; its body procedure is `det` and pure. They are made in MLIRGen, which has the translation and its determinism at hand, rather than in a pass of semantic analysis (OpenMP directives, "Checking").
  - *Reductions* (implemented, step 7). Each value a `reduction` clause names, by the name of a `fromto`'s `Last` or of a state variable, or the one scalar the loop carries, for a clause that names none, is a slot of the procedure. It holds `First`, or the state variable's value before the loop, stored before `omp.parallel`, whose goals, `First`'s among them, are generated before it too. The slot is the `omp.wsloop`'s reduction variable, by value, as Flang's scalar is: the nest loads the copy, passes it to the body procedure as the value's `In`, and stores the body's result for it, the output that the loop predicate passes to its own call in `In`'s position. After the loop the slot is loaded as `Last`. Each operator and type has a module-level `omp.declare_reduction`, made once, whose names, identities and combiners are Flang's (`ReductionProcessor`): `add_reduction_i64` for `+`, `multiply_reduction_` for `*`, `max_` and `min_`, with the least and greatest value as identities, and `iand_`, `ior_` and `ieor_` for `/\`, `\/` and `xor`. A float sum depends on the order it is added in, and so on the schedule (Language extensions, "The promise").
    - *Checks:* each name is a value the loop carries, named in one clause; a clause without variables needs exactly one scalar; the value is an `int` or a `float`, and the bitwise operators are ints'; a qualified operator is the type's own, as `int.max`. Not yet: other operators, such as a function the programmer promises is associative, which would be a `declare_reduction` that calls it; other types; and modifiers.
    - *Tests.* `CodeGen/omp-parallel-do-reduction.m` checks the operations and runs π, a state variable, an unnamed clause, `min` and `max` beside an array updated in place, `*`, `xor` and `int.max` on four threads and as the sequential program; `omp-parallel-do-errors.m` has the checks.
  - *Not yet.* Clauses other than `reduction` (`collapse`, `schedule` and the rest), which are decomposed onto their leaves but not generated (OpenMP directives, "Decomposition"), `parallel do` in a target region, and removing the loop's predicates, which are generated though not called.
  - *Running.* `-fopenmp` links `libomp` (Driver, "Linking"). `CodeGen/omp-parallel-do.m` checks the operations, and `omp-parallel-do-run.test` runs it on four threads, `saxpy` and loops with a negative step, a stride and no iterations, and checks that it prints what the sequential program prints; `omp-parallel-do-errors.m` has the checks.
- **Target teams distribute parallel do** (implemented for a loop whose clauses are reductions, steps 6a, 6b and 7). The same loop, with the same checks, in a target region that maps what it uses as any target region does (Target regions), so an array the loop updates in place is mapped `tofrom` and one it reads `to`. The region holds `omp.teams` around `omp.parallel`, `omp.distribute` and `omp.wsloop` over one `omp.loop_nest`, as Flang lowers `!$omp target teams distribute parallel do`: `omp.target` and `omp.teams` are combined, and `omp.parallel`, `omp.distribute` and `omp.wsloop`, the parts of the composite `distribute parallel do`, are composite. The kernel is SPMD, as Flang makes it: the host computes the bounds and the step before `omp.target` and gives them to it as `host_eval` values, from which the host computes the trip count and so the teams and threads to launch, and the host's nest runs over them. The device compile has no `host_eval`, as Flang's has none: its nest runs over the bounds computed in the region. So the bounds' goals are generated in the region on both sides, and on the host before it too: the host and the device then map the same values, such as `N` in `for(I, 0, N - 1)`, which only the device's nest reads. The host's copy in the region is not used.
  - *Which kernel.* MLIRGen decides from the leaves, by Flang's patterns (`KernelTypeVisitor` and `HostEvalVisitor`), as ClangIR's `isTargetSPMD` decides from the directive: after `target`, `teams distribute parallel do` and `parallel do` are SPMD, with the bounds on the host; `teams distribute` is generic, with the bounds on the host too, from which the host computes the number of teams; anything else, such as a plain `target`, is generic. Flang also follows a target region whose body is a single directive, as a combined directive; that waits for directives in target regions.
  - *Where the bounds are computed* in the region. In `omp.parallel`, where the region also reads the values it is given, as Flang places them when they are not evaluated on the host. OpenMP allows nothing in the target region but `teams`, and on an AMD GPU a generic kernel traps when the parallel in its `teams` uses a value computed outside the parallel, in `teams` or before it. The OMPIRBuilder passes such a value through `__kmpc_alloc_shared` memory that the teams function allocates and the kernel frees after it returns; why that traps is not known yet, and a reduced case for the OMPIRBuilder is to be made. Flang never makes one, since its values are in memory and loaded where they are used.
  - *Bounds that can throw* (2026-11-29), as `N / 2 - 1` does when its divisor is zero: the check's throw is a block of its own, and `omp.parallel`'s verifier requires the combined loop to run on every way out of the region, which a block that ends in `unreachable` is. In a parallel or teams region the throw's block goes on to the block after the check instead (`Lowering.cpp`, `EndRaise`); the call does not return, so the path still ends there. Every thread computes the bounds, so every thread throws, and an uncaught exception that ends the program is reported once, by the first (`exception.cpp`, `merk_uncaught_exception`). Test: `CodeGen/omp-loop-bound-checks.m`.
  - *Reductions.* The decomposition puts a `reduction` on `teams` and on the `do`, and implies a `map` of its variable on `target`, as Flang has them: the slot is mapped `tofrom` by reference, the target region's argument for it is the `teams`' reduction variable, and the `teams`' copy is the `do`'s. The device combines the threads' and then the teams' partial results through the runtime (`__kmpc_nvptx_parallel_reduce_nowait_v2` and `__kmpc_gpu_xteam_reduce_nowait`), as Flang's does. `CodeGen/omp-target-teams-distribute-parallel-do-reduction.m` checks both sides and runs π, the `normalize` example below and a `min` and `max` of ints on the host's threads and sequentially; its `-gpu.test` runs them on the GPU and checks the maps, `!A` `to` in `normalize`'s first loop and `tofrom` in its second, which reads `Sum` `to`.
  - *A barrier after each round* (shared with Flang, in `OpenMPIRBuilder` and the device runtime). On the device, the loop is a call to the runtime's `__kmpc_distribute_for_static_loop`, which deals the iterations out in rounds: a team's threads take the next `threads` iterations, all the teams' threads `teams × threads` apart, as clang's lowering deals them out. Clang's has the implicit barrier of its inner worksharing loop after each round, and the runtime's had none, so a team's warps drifted apart. In a stencil, the warps of a team read the same rows of the input, and warps far apart read them from memory again instead of from the cache. The 4096² Game of Life read 24% more from memory than the same loop compiled by clang and was 26% slower, the reacting front 18% slower (Measurements, "Dense stencils"); Flang's build of the same Life was slower still. The runtime now goes round in lockstep, with a barrier across the team after each round, when the call's flags ask for it, which `OpenMPIRBuilder` does for a combined loop on the device unless it is `nowait` or `spmd_no_loop`, as clang has its barrier. Every thread goes round as often as the team's first, so that all reach every barrier, and only in SPMD mode with all the block's threads in the parallel region, which a barrier across the block needs. `LIBOMPTARGET_LOOP_BARRIER=on` or `off` overrides the flags for the whole program, to measure a loop both ways; any other value is reported and ignored.
    - *Why not the round loop in the kernel,* as clang's, with `OpenMPIRBuilder`'s own barrier in it: it would take the body out of the runtime's call and change much more of what Flang's tests check, for the same barrier. The flag keeps the decision per loop with the compiler, as clang's is, in one constant.
    - *Why not only the environment variable:* it would set every loop of a program alike, those that gain, such as stencils, and those that may lose, such as irregular loops whose warps would wait for the slowest, or pure streaming. *Why not in Merkurius only,* with its own loop around `omp.parallel`: it would give up what `omp.distribute` and `omp.wsloop` give, the trip count that sizes the launch, SPMD detection and the reductions, and leave Flang as slow.
  - *Not yet.* Its other clauses (an explicit `map`, `num_teams`, `thread_limit`, `dist_schedule` and the rest), reported for the leaf they apply to, of which `num_teams`, `thread_limit` and `num_threads` would be `host_eval` values too, and the directive in a target region.
  - *Running.* `CodeGen/omp-target-teams-distribute-parallel-do.m` checks the operations and the device's LLVM IR, and runs the program on the host's threads and as the sequential program; `omp-target-teams-distribute-parallel-do-gpu.test` runs it on the GPU, `saxpy` over 100000 elements, more than a team has threads, two arrays in one loop, and loops with a negative step, a stride and no iterations, and checks the maps and that each kernel is launched in SPMD mode, with one team for a short loop; `omp-parallel-do-errors.m` has its checks too.
- **Atomic updates of array elements** (implemented 2026-11-16). `%$omp atomic` on a goal that updates one element of an array, Fortran's `x = x op expr` with `x` the element: `!A ^ elem(I) := !.A ^ elem(I) Op E`, or `E Op !.A ^ elem(I)`, with `array.lookup`, `array.set` and their `unsafe_` forms as the same goal; `Op` is `+`, `-` or `*` of `int` or of a floating point type, `float`, `float32`, `float16` or `bfloat16`, or `int`'s `/\`, `\/` or `xor`, and `E` does not use the element. A 16-bit element, narrower than any atomic instruction for it on x86-64 or the gfx1030, is updated in a compare-and-swap loop, `lock cmpxchgw` on x86-64 and `global_atomic_cmpswap` on the 32-bit word that holds it on AMDGPU, as the backends expand `omp.atomic.update` (test/Conformance/extensions/openmp/target/run-atomic-floats.mt, for every floating point type, on the host and the GPU). `%$omp atomic capture` adds one read of the element, `V = !.A ^ elem(I)`, before the update for the old value or after it for the new, and gives `V` to the goals after it. It is what Quicksilver's tallies and vaults use, `#pragma omp atomic update` and `capture` (`QS_atomics.hh`).
  - *Meaning.* Without `-fopenmp` the directive is a comment, and the goal an array update, which mmc runs too. With it, the read and the write of the element are one atomic operation wherever the goal runs, in a parallel loop's body or a predicate it calls, in any module (OpenMP's orphaned `atomic`): the promise of a parallel loop allows iterations to update one element when every access to it is such an update. What a capture reads, and a float sum's last bits, then depend on the schedule, as a reduction's do.
  - *Generation,* as Flang's (`flang/lib/Lower/OpenMP/Atomic.cpp`), whose output for the Fortran equivalent has the same operations. The goals that compute `E` and the index are generated first; then the same bounds check as `array.set`'s; `merk.array_element_ref`, the element's address, which Lowering makes a generic pointer (cast out of the collector's address space on the host, with no safepoint before its use); and `omp.atomic.update` on it, whose region applies the operator's builtin to the block's argument, the old value, with Flang's default `atomic_control`. A capture wraps it in `omp.atomic.capture` with `omp.atomic.read` into a slot, before or after the update, and `V` is the slot's value. The array after the goal is the one before, updated in place. Translation makes an `atomicrmw`, or a `cmpxchg` loop where the target has none, with no runtime call, so the same operations serve the host's threads, target regions and GPU processes' loops, whose compile loads the omp dialect for them.
  - *Checks,* in MLIRGen, as the parallel loops' are, since they need the callees, the modes and the goal's nonlocal variables: the goal is a conjunction of unifications and calls, with one write of the array, an operator's result written, one operand an old value read from the array before the write at the same index (the same variable or the same constant) and the other not using the element; nothing else uses the values read; an update gives nothing but the array, and a capture one value read. Each error names the form expected. Clauses other than `update` and `capture`, among them `read`, `write`, `compare`, `hint` and the memory orders, are not yet implemented, and nor are elements other than `int`s and `float`s, and `min` and `max`.
  - *Rejected:* library predicates such as `array.atomic_add(I, E, !A)`, a predicate for each operator and type, opaque to the optimizer, beside OpenMP's way with its clauses; only replicated tallies, a copy for each worker team, which take teams times the tally's memory and leave appending to a shared array unsolved (replication stays a program's option for contention, as in Quicksilver); a vault per thread, merged after the loop; and OpenMP's array reductions, which replicate too.
  - *Tests.* `CodeGen/omp-atomic.m` checks the operations and the `atomicrmw`s, and runs a count of each digit, a float sum in a predicate the loop calls, `\/`, an operand before the element and `xor`, and captures of the old and the new value that append to arrays, on four threads and sequentially; without the directives the same program loses updates. `omp-atomic-errors.m` has the checks. `omp-target-atomic.m` and its `-gpu.test` run them in target regions, and `process-atomics.m` and its `-gpu.test` in a GPU process's loops, from one to a million iterations.
- **Iterators.** All the iterators of a loop advance together, in lockstep; a nest is a loop in a loop's body.
  - `for(I, Lo, Hi)` and `for(I, Lo, Hi, Step)`: `I` takes the integers from `Lo` to `Hi`, inclusive, `Step` apart. `Step` is a nonzero integer literal, so the direction is known; a negative step counts down to `Hi`. `Lo` and `Hi` are evaluated once, before the loop. A loop has at most one `for`.
  - `foreach(X, List)`: `X` takes the elements of `List` in order. A `List` bound before the loop is traversed; a free one is built, one element per iteration, which mode analysis decides, as it decides any unification.
  - `count(I, Lo, Hi)`: `I` counts the iterations from `Lo`, and the last value is unified with `Hi`, so `Hi` may be free. It never ends the loop.
  - `fromto(First, In, Out, Last)`: Schimpf's most general iterator, an accumulator, `In` in each iteration and `Out` for the next, from `First` to `Last`. When `Last` is a ground term, such as `[]` or `stop`, it ends the loop, as in `fromto(L, [X | Xs], Xs, [])`, which traverses a list; when it has variables, it is the accumulator's final value, as in `fromto(0, S0, S1, Sum)`. Schimpf's loop that ends on a condition, `fromto(continue, _, C, stop)`, is written `fromto(continue, continue, C, stop)`, so that the end and a step are exclusive (Meaning, below).
  - Schimpf's `foreacharg`, over a term's arguments, is left out, since a term's arguments have different types in Mercury, and so is `param` (Variables, below).
- **State variables** are the usual accumulators. A state variable of the clause that the body updates, with `!S` or `!:S`, is threaded through the iterations: the first gets the value of `!.S` before the loop, each later one the value the previous one gave, and `!.S` after the loop is the last one's. A body that only reads `!.S` shares it, as any variable from outside. `fromto` is for an accumulator local to a goal, whose final value is an ordinary variable, as in the inner loop of the matrix multiplication below, and for one that ends the loop.
- **Variables.** A variable of the body is shared by all iterations when it also occurs in the goal around the loop outside every loop's body: in the clause's head, in a goal before or after the loop, or in an outer argument of an iterator, `Lo`, `Hi`, `List`, `First` or `Last`, which belong to the goal around the loop. A shared variable must be bound before the loop; binding it in the body is a mode error that says so, at the loop: "`S` is shared by the iterations of the loop at line 9, since it occurs around it, so it must be bound before the loop; to give a value out of a loop, use `fromto(First, In, Out, S)` or a state variable". Mode analysis reports it at the call of the loop predicate, for each of its arguments that is a shared variable other than an iterator's outer argument or a state variable's version around the loop, which may be free; like any mode error, it waits for a later goal that binds the variable, which is then scheduled before the loop (`Semantics/loops/variable-errors.m`). Every other variable of the body is local to each iteration, so loops one after another may use the same names, each for its own. This is Zhou's rule, not Schimpf's, whose variables are local unless named by `param`: his rule keeps a loop's meaning independent of its context for meta-calls, which Mercury has none of, and quantification already finds the shared variables. The iterators' own variables, `I`, `X`, `In` and `Out`, are local to their loop; one that also occurs around it, outside every loop, is a different variable, with a warning, as the head variables of a lambda expression are. A value leaves a loop through an iterator, `foreach`'s built list, `count`'s `Hi` or `fromto`'s `Last`, or through a state variable.
- **Meaning.** A loop is replaced by a call of a new predicate, local to the module and named after the loop's position, as in Schimpf's Figure 1. Its arguments are each iterator's state, the threaded state variables and the shared variables. Its types are inferred with the clause that holds the loop, as a lambda expression's are, and are not generalized: inferred on its own, the translation of `sum_list`'s loop is ambiguous between `int` and `float`, as mmc reports for it. Its modes and determinism are inferred as for a predicate without declarations, so a loop may have several modes. Mercury has no cut, so where his auxiliary predicate's first clause commits to the end, ours makes the end and a step exclusive:
  - With a `for`, it is an if-then-else: `( if I > Hi then Ends else Steps, Body, Recurse )`, with `<` for a negative step. `Ends` unifies each list with `[]`, each `fromto`'s accumulator with `Last` and each `count` with `Hi`; `Steps` unifies each list with `[X | T]`, advances the counters and binds the accumulators. This is the meaning; the generated test counts down a trip count computed before the loop, so that a loop to `max_int` ends ("From a nest to `omp.loop_nest`", below).
  - Without one, it is the disjunction `( Ends ; Steps, Body, Recurse )`, which must be a switch on a list bound before the loop or on a `fromto`'s accumulator, by `Last` against `In`'s pattern, as in `fromto(L, [X | Xs], Xs, [])`. A loop whose disjunction is no switch has nothing that ends it, which is an error. This keeps the number of iterations determined, which is what Schimpf's cut was for, without committing to a choice: the loop has the solutions of its translation.
  - Lists of different lengths in lockstep are a software error that names the loop, as `list.map_corresponding` throws "mismatched list lengths". The other iterators that could end the loop, lists bound before it and `fromto`s with a ground `Last`, are matched by switches whose other arm throws it, both in `Ends`, for one not at its end, and in `Steps`, for one already at it. In ECLiPSe such a loop fails, which would make every loop over two lists `semidet`; here a loop is `det` when its body is.
- **Sequential code** is the translation: the recursive call is a last call, which LLVM makes into a branch.
- **Testing against mmc.** Each loop test has its translation beside it, written by hand as plain Mercury, with declarations; merkc's output for the loop must be mmc's for the translation.
- **Errors** name the loop by its position and the user's variables, never the translation's predicate or its extra arguments. A mode error in a loop's predicates, which are inferred and so rejected, is reported at the clause's call of the loop, where it is in the loop's body, as "in the clause for p(in, out): in the loop at line 9: ...", with one such part for each loop it is nested in, rather than as the call's mismatch with a rejected mode. A variable that is unbound because it is local says so: a local variable of a body that an error there waits for, and that has the name of a variable of another loop of the clause, gives "`Sum` is local to each iteration of the loop at line 12; to give a value out of a loop, use `fromto(First, In, Out, Sum)` or a state variable", naming that other loop. The translation records each loop's line, which of its loop predicate's arguments are shared variables, and its local variables with such namesakes (`TranslatedLoop`); mode analysis is given it (`Semantics/loops/variable-errors.m`).
- **Shared iterator variables draw a warning.** Two `fromto`s of one loop that have a variable in the same place, as `fromto(0, S0, S1, Sum), fromto(0, S0, S1, Count)` have `S0` and `S1` when one `fromto` is copied from the other, are one accumulator, so their bodies must agree, and `S1 = S0 + I, S1 = S0 + 1` fails unless `I = 1`. That is legal but almost always a mistake, so the warning names the variable and both iterators. Two accumulators need their own names, as in `fromto(0, S0, S1, Sum), fromto(0, C0, C1, Count)`. Other iterators that share a variable draw none: `foreach(K - V, Pairs), foreach(K, Keys)` builds the list of keys and `foreach(X, Xs), foreach(X, Ys)` copies a list. Nor does a variable in different places, which passes a value from one iterator to the other: in `fromto(L, [X | Xs], Xs, []), fromto(0, _, X, Last)`, after Schimpf's idiom for the last element of a nonempty list, `X` is the first `fromto`'s element and the second's `Out`.
- **Open questions:**
  - an iterator over an array's elements, and over a range of a two-dimensional array, with `array2d`'s `A ^ unsafe_elem(I, J)` instead of computing row-major indices by hand;
  - leaving a loop early: a `while(Goal)` iterator, which ends the loop before an iteration in which `Goal` fails, would replace the `fromto(continue, continue, C, stop)` idiom.

Scalars passed from one loop to the next, with no arrays and no directive. The first loop sums 1 to `N`, and the second counts the `I` whose square is below the sum:

```mercury
:- pred below_sum(int::in, int::out) is det.
below_sum(N, Count) :-
    ( for(I, 1, N), fromto(0, S0, S1, Sum) do
        S1 = S0 + I
    ),
    ( for(I, 1, N), fromto(0, C0, C1, Count) do
        ( if I * I < Sum then C1 = C0 + 1 else C1 = C0 )
    ).
```

Each loop has its own `I`, and `S0`, `S1`, `C0` and `C1` are local to each iteration. `Sum` occurs in the first loop's `fromto`, so it belongs to the clause, and the second loop shares it, as an input. The translation is two predicates, the second taking `Sum` as an argument; written by hand with declarations, mmc accepts them as `det`, and `below_sum(4, C)` gives 3:

```mercury
below_sum(N, Count) :-
    loop_1(1, N, 0, Sum),
    loop_2(1, N, Sum, 0, Count).

loop_1(I, Hi, S0, Sum) :-
    ( if I > Hi then
        Sum = S0
    else
        S1 = S0 + I,
        loop_1(I + 1, Hi, S1, Sum)
    ).

loop_2(I, Hi, Sum, C0, Count) :-
    ( if I > Hi then
        Count = C0
    else
        ( if I * I < Sum then C1 = C0 + 1 else C1 = C0 ),
        loop_2(I + 1, Hi, Sum, C1, Count)
    ).
```

**Reading `fromto`, and when it is needed.** `fromto(First, In, Out, Last)` is a value carried from each iteration to the next. In `( for(I, 1, N), fromto(0, S0, S1, Sum) do S1 = S0 + I )`, `S0` is the value coming into an iteration and `S1` the value it gives the next: the first iteration's `S0` is `0`, each later one's is the previous `S1`, and after the last iteration `Sum` is the last `S1`, or `0` if there were none. It is C's `sum = 0; for (i = 1; i <= n; i++) sum = sum + i;`, with `S0` and `S1` the values of `sum` before and after the assignment, each a variable of its own since a Mercury variable has one value.

- **No carried value, no `fromto`.** A loop that tests each element, `( foreach(X, Xs) do X > 0 )`, builds a list, `( for(I, 1, N), foreach(Y, Ys) do Y = I * I )`, or updates an array in place, as `saxpy` does, needs only `for` or `foreach`.
- **A state variable instead.** A value that a state variable of the clause holds is threaded without a `fromto`, as in `sum_list`; and so are an array updated in place and `!IO`. A `fromto` is for a value local to a goal, whose result is an ordinary variable such as `Sum`.
- **Ending a loop.** A `fromto` whose `Last` has no variables ends the loop when its value is `Last`: a loop can walk a structure by its own pattern, as here a list by its tail, or end on a condition, as `fromto(continue, continue, C, stop)` does. Two `fromto`s give the last element of a list, or `0` for an empty one; the first walks the list, ending at `[]`, and the second carries the element, `X`, which is its `Out`, so that `Last` is the last iteration's `X`:

  ```mercury
  :- pred last_or_zero(list(int)::in, int::out) is det.
  last_or_zero(L, Last) :-
      ( fromto(L, [X | Xs], Xs, []), fromto(0, _, X, Last) do true ).
  ```

  Its translation has no `for`, so it is a disjunction, a switch on the list. Written by hand with declarations, mmc accepts it as `det`, and it gives 3 for `[1, 2, 3]` and 0 for `[]`:

  ```mercury
  last_or_zero(L, Last) :-
      loop(L, 0, Last).

  loop(L0, A0, Last) :-
      (
          L0 = [],
          Last = A0
      ;
          L0 = [X | Xs],
          loop(Xs, X, Last)
      ).
  ```

- **Under a parallel directive** a `fromto` is a scalar carried from one iteration to the next, which the iterations, running at the same time, cannot share, so it must be named in a `reduction` clause, as `Sum` is in the π example below; and one that ends the loop is an error, since the loop has to be counted.

Under a parallel directive, a loop is compiled as a loop, not as its translation:

- **Form.** The loop's one iterator is a `for`, which gives the induction variable, the bounds and the step of an `omp.loop_nest`, with `inclusive` bounds. Its other values are its state variables and `fromto`s with a variable `Last`. Each of them is named in a `reduction` clause, or is an array, `array_di` to `array_uo`, that every iteration updates in place and which is shared, as an array is in C. Lists, `count` and a `fromto` that ends the loop are sequential by nature, so they are errors. With `collapse(N)`, the body of each of the outer `N - 1` loops is exactly the next loop, and the inner bounds do not use the outer induction variables.
- **The promise.** The iterations may run in any order and at the same time, each giving back the array it was given, updated in place. If they write the same element, or one reads what another writes, the result is undefined, as in OpenMP. The compiler checks only what it needs to build the loop: the form above, and the rules for every parallel loop, below. The sequential meaning is checked as without the directive: types, modes, determinism and uniqueness.
- **Reductions.** `reduction((+) : Sum)` names the `fromto` whose `Last` is `Sum`, or the state variable `!Sum` by its name, as a `map` clause does (Target regions, "Array sections"); with one threaded scalar, `reduction(+)` names it. `First`, or the state variable's value before the loop, is the value the partial results are combined with. The promise covers the body too: it combines `In`, or `!.Sum`, with the iteration's own value by the clause's operator. Each operator becomes an `omp.declare_reduction` of its type, as Flang declares them.
- **Lowering.** MLIRGen builds the `omp` dialect's operations straight into the `merk.proc`, as it builds `omp.target` for a target region: `omp.parallel` around `omp.wsloop` over an `omp.loop_nest`, as Flang lowers `!$omp parallel do`. A `merk` operation for parallel loops would only be translated into these one for one, so there is none (the example below follows a nest down). Under `target teams distribute parallel do`, the bounds and the step go to `omp.target` as `host_eval` operands, and the loop nest is wrapped in `omp.teams`, `omp.parallel`, `omp.distribute` and `omp.wsloop`, as Flang wraps a composite construct. This makes the kernel SPMD. A threaded array is mapped `tofrom`, and after the region it is the array given: the iterations updated it in place, so none of the comparisons of a goal that gives an array of its own are needed (Lowering and code generation, "What is lowered so far").

**Examples.** Temporaries in the body: the midpoint rule for π, the usual first OpenMP program.

```mercury
:- pred pi(int::in, float::out) is det.
pi(N, Pi) :-
    Step = 1.0 / float(N),
    %$omp parallel do reduction((+) : Sum)
    ( for(I, 0, N - 1), fromto(0.0, S0, S1, Sum) do
        X = (float(I) + 0.5) * Step,
        Y = 4.0 / (1.0 + X * X),
        S1 = S0 + Y
    ),
    Pi = Step * Sum.
```

- **Temporaries.** `X` and `Y` occur only in the body, so they are local to each iteration, what OpenMP calls `private`, with nothing to declare. A `private` clause naming such a variable is redundant and draws a warning; one naming a shared variable is an error, since a Mercury variable has one value. A variable bound in an if-then-else is bound in both branches, as anywhere in Mercury.
- **Shared.** `Step` occurs before the loop, so it is shared and read by every iteration. Giving a temporary the name of a variable of the clause makes it shared too, and binding it in the body is then the mode error of a shared variable (Variables, above); C avoids this by declaring temporaries in the loop's block.
- **Order.** Mode analysis schedules the body, as any conjunction, so the steps may be written in any order.
- **The translation** keeps `X` and `Y` inside the loop's predicate and passes only `Step` to it. Written by hand with declarations, mmc accepts it as `det`, and with `N = 1000000` it gives 3.1415926535897643.

A matrix multiplication, with row-major N×N matrices:

```mercury
:- pred matmul(int::in, array(float)::in, array(float)::in,
    array(float)::array_di, array(float)::array_uo) is det.
matmul(N, A, B, !C) :-
    %$omp parallel do collapse(2)
    ( for(I, 0, N - 1) do
        ( for(J, 0, N - 1) do
            ( for(K, 0, N - 1), fromto(0.0, S0, S1, Sum) do
                S1 = S0 + A ^ unsafe_elem(I * N + K) * B ^ unsafe_elem(K * N + J)
            ),
            !C ^ unsafe_elem(I * N + J) := Sum
        )
    ).
```

- **`unsafe_elem`.** The `array` module's `unsafe_elem` and `'unsafe_elem :='` are `elem` and `'elem :='` without the bounds check, as an array subscript in C or Fortran is. The parallel examples use them, as OpenMP code usually does: a failed check on a device is a trap, not an exception (Lowering and code generation, "What is lowered so far"), and the bounds are part of what the loop's author promises. Field syntax covers both, so they need no syntax of their own.
- **The nest.** `collapse(2)` applies because the body of the `I` loop is exactly the `J` loop, whose bounds do not use `I`.
- **The inner loop** is sequential, inside each `(I, J)` iteration. Its accumulator is a `fromto`, whose `Sum` occurs in the `J` loop's body and is therefore local to each `(I, J)` iteration, so it needs no `reduction` clause.
- **The array.** `!C` is threaded through both parallel loops, updated in place and shared. That each `(I, J)` iteration writes only element `I * N + J` is the directive's promise; the compiler does not check it.
- **Without the directive** this is a sequential triple loop, whose translation is three recursive predicates, one for each loop. Written by hand with declarations, mmc accepts them as `det`.

A Jacobi step on a device, over the inner points of an M×N grid:

```mercury
:- pred jacobi_step(int::in, int::in, array(float)::in,
    array(float)::array_di, array(float)::array_uo) is det.
jacobi_step(M, N, A, !B) :-
    %$omp target teams distribute parallel do collapse(2)
    %$omp&    map(to: A) map(tofrom: B)
    ( for(I, 1, M - 2) do
        ( for(J, 1, N - 2) do
            !B ^ unsafe_elem(I * N + J) := 0.25 *
                ( A ^ unsafe_elem((I - 1) * N + J) + A ^ unsafe_elem((I + 1) * N + J)
                + A ^ unsafe_elem(I * N + J - 1) + A ^ unsafe_elem(I * N + J + 1) )
        )
    ).
```

- **The map clauses** are what the modes give anyway, `to` for the `in` array `A` and `tofrom` for the threaded `!B`, so they may be left out. `B` names the state variable `!B`.
- **Lowering.** `omp.target` takes the bounds and steps of both loops as `host_eval` operands, and holds `omp.teams`, `omp.parallel`, `omp.distribute` and `omp.wsloop` around one `omp.loop_nest` with two induction variables and `inclusive` bounds.

A reduction, whose result a second loop reads:

```mercury
:- pred normalize(array(float)::array_di, array(float)::array_uo) is det.
normalize(!A) :-
    N = array.size(!.A),
    %$omp target teams distribute parallel do reduction((+) : Sum)
    ( for(I, 0, N - 1), fromto(0.0, S0, S1, Sum) do
        S1 = S0 + !.A ^ unsafe_elem(I)
    ),
    %$omp target teams distribute parallel do
    ( for(I, 0, N - 1) do
        !A ^ unsafe_elem(I) := !.A ^ unsafe_elem(I) / Sum
    ).
```

- **`Sum`** is the first loop's `Last`, so it belongs to the clause: the first loop gives it, combining the partial sums with `0.0`, and the second reads it as a shared `in` scalar, mapped `firstprivate`. `I`, `S0` and `S1` are each loop's own.
- **`!A`** is only read by the first loop, so it is shared there and mapped `to`; the second threads it, `tofrom`.

**From a nest to `omp.loop_nest`.** A collapsed nest, followed through each stage; stages 5 and 7 are implemented for one loop without `collapse` (step 5 of the implementation, Translation, "Parallel do", and its reductions, step 7), stage 6 for one loop (steps 6a and 6b, Translation, "Target teams distribute parallel do"), and `collapse` is planned.

```mercury
:- pred add(int::in, array(float)::in, array(float)::in,
    array(float)::array_di, array(float)::array_uo) is det.
add(N, A, B, !C) :-
    %$omp parallel do collapse(2)
    ( for(I, 0, N - 1) do
        ( for(J, 0, N - 1) do
            !C ^ unsafe_elem(I * N + J) :=
                A ^ unsafe_elem(I * N + J) + B ^ unsafe_elem(I * N + J)
        )
    ).
```

1. **Parse tree.** An `OmpGoal` (`parallel do`, `collapse(2)`) over a `LoopGoal` (`for(I, 0, N - 1)`) whose body is a `LoopGoal` (`for(J, 0, N - 1)`) whose body is a `StateVarFieldUpdate`.
2. **Desugaring and quantification.** Each loop is a `Loop` goal of the clause. An iterator's outer arguments are flattened into goals before its loop: `V1 = N - 1` before the outer loop, and `V2 = N - 1` in the outer loop's body, before the inner one. `!C`'s versions are threaded through both loops, from `C0` before them to `C` after. The inner body is `K = I * N + J, X = unsafe_elem(K, A), Y = unsafe_elem(K, B), Z = X + Y, Cout = 'unsafe_elem :='(K, Cin, Z)`. By the scoping rule, `N`, `A` and `B` are shared by both loops, `I` by the inner one, since it occurs around it, and `K`, `X`, `Y` and `Z` are local to an inner iteration.
3. **Types,** in the clause: `I`, `J`, `N`, `V1`, `V2` and `K` are `int`, the arrays and `C`'s versions `array(float)`, and `X`, `Y` and `Z` `float`.
4. **Translation.** Each loop becomes a `loop` predicate and a `body` predicate, local to the module, with the types fixed and the modes and determinism inferred. `add` calls the outer `loop`, which calls the outer `body` for each `I`. That `body` computes `V2` and calls the inner `loop`, which calls the inner `body`, `add_body_2(I, J, N, A, B, !C)`, for each `J`. These are ordinary predicates, so mode, determinism and uniqueness checking check the loop's sequential meaning, which is also the code generated without the directive.
5. **MLIRGen, with the directive.** `collapse(2)` takes the inner loop into the nest. The outer body holds only the inner loop and the goals of its bounds, and those use only shared variables, so they are computed before the nest. The nest is one `omp.loop_nest` with two induction variables, whose body calls the innermost `body` procedure. The other three predicates are not called and are removed:

   ```mlir
   merk.proc @add(%n: i64, %a: !merk.array<f64>, %b: !merk.array<f64>,
                  %c: !merk.array<f64>) -> !merk.array<f64> {
     %c0 = arith.constant 0 : i64
     %c1 = arith.constant 1 : i64
     %hi1 = arith.subi %n, %c1 : i64          // V1
     %hi2 = arith.subi %n, %c1 : i64          // V2, before the nest
     omp.parallel {
       omp.wsloop {
         omp.loop_nest (%i, %j) : i64 = (%c0, %c0) to (%hi1, %hi2)
             inclusive step (%c1, %c1) collapse(2) {
           %r = merk.call @add_body_2(%i, %j, %n, %a, %b, %c) : ...
           omp.yield
         }
       }
       omp.terminator
     }
     merk.return %c : !merk.array<f64>
   }
   ```

   The induction variables are block arguments, values rather than memory, so `omp.wsloop` needs none of the `private` clauses that Flang gives Fortran's loop variables. The values the region uses from outside, `%n` and the arrays, are captured when `omp.parallel` is outlined. `%r` is not used: by the promise, each iteration gives back the array it was given, so after the nest `C` is `%c`.
6. **On a device,** `target teams distribute parallel do collapse(2)` wraps the same nest as Flang wraps a composite construct: `omp.target`, with `%c0`, `%hi1`, `%hi2` and `%c1` as `host_eval` operands and `omp.map.info` for `%a` and `%b` (`to`) and `%c` (`tofrom`), as in 5b, around `omp.teams`, `omp.parallel`, `omp.distribute` and `omp.wsloop` over the `omp.loop_nest`. The bounds are computed on the host, before `omp.target`, so the kernel is SPMD. `omp-mark-declare-target` finds `add_body_2` through the `merk.call` and compiles it for the device.
7. **Lowering and translation.** Lowering makes the `merk` operations, including those in the `omp` regions, into the LLVM dialect, as it does in a target region, and the `omp` operations stay. MLIR's OpenMP translation then uses the OMPIRBuilder: it outlines `omp.parallel` into a function that `__kmpc_fork_call` runs, builds each loop with `createCanonicalLoop`, signed and inclusive, and joins the two with `collapseLoops` into one loop over `(hi1 + 1) * (hi2 + 1)` iterations, from whose counter it recovers `%i` and `%j`; `omp.wsloop` shares that loop out with the static schedule. LLVM then inlines `add_body_2`.

**Found by following it down,** to be handled in the steps named:

- **Hoisting inner bounds** (with `collapse`, not yet). Computing the inner loop's bounds before the nest is what OpenMP requires of a rectangular nest, and it is legal here because the bounds' goals use only shared variables. But it evaluates them even when the outer loop runs no iterations, which the sequential meaning does not. That matters only for a bound that can throw, such as `N // D` with `D = 0`, so the bounds' goals must be `det`, and a bound that throws is the promise's to keep, as a bound in C is. A bound that uses an outer induction variable, as a triangular nest's does, is not rectangular, which `omp.loop_nest` does not represent, so `collapse` of it is an error.
- **Counter overflow** (step 4, implemented). The translation's `if I > Hi` stops after `I = Hi` only if `I + 1` does not overflow, so with `Hi = max_int` it would never stop. Testing `I = Hi` instead would not do for a step other than 1 or -1, which may step over `Hi`. So the translation computes the trip count before the loop, as the OMPIRBuilder does in `calculateCanonicalLoopTripCount` (with a negative step, the bounds swapped, then the span divided by the step, unsigned, plus one), and its `loop` predicate counts it down, with `I` advancing beside it. Mercury's `int` has no unsigned division, so a stride above 1 divides each bound by `div` and corrects by `mod` (Translation, above). The OMPIRBuilder's own limit is a single loop over the whole `int` range, whose trip count of 2^64 wraps to 0, and a collapsed nest whose product of trip counts overflows; these are the programmer's to avoid, as in C.
- **Values from outside the parallel** (step 6a, implemented). In a generic kernel, a value that the parallel in `teams` uses from outside it made the kernel trap on the GPU, so the bounds' goals and the reads of the region's values are in the parallel (Translation, "Target teams distribute parallel do").
- **Negative steps** (step 5, implemented). `createCanonicalLoop` takes a signed loop with a negative step, `for(I, Hi, Lo, -1)`, by swapping the bounds, so it needs no rewriting; `CodeGen/omp-parallel-do.m` runs one.
- **Regions in Lowering** (step 5, implemented). Lowering flattens the goals of an `omp.target` region; the same must be done for the bodies of `omp.parallel` and `omp.loop_nest`, which end with `omp.terminator` and `omp.yield`, and for the wrappers between them, which hold one operation. It did already: Lowering flattens the goals of each region of any `omp` operation, and the operations in them, nested ones too.
- **Exceptions** (implemented 2026-12-07, `CodeGen/omp-parallel-do-exceptions.m`). A Mercury exception that leaves an iteration would leave the outlined region, which OpenMP forbids, and jumping out of the work-sharing loop would skip its end, its barrier and its reductions, so a thread's teammates would wait for it. So on the host a loop whose body may throw catches what it throws, once a block of iterations, and the loop goes on:
  - *Blocks.* A try entry costs about 11.5 ns, ten times a small body's iteration, so it is paid once a block, not once an iteration (Measurements, "Catching in parallel loops"). The work-sharing loop runs over blocks, numbered in the loop's order, as the schedule would hand out its iterations. With a static schedule and no chunk each thread has one block. With a chunk, each chunk is a block and the blocks are handed out one at a time. A dynamic schedule with no chunk has blocks of one iteration.
  - *The block* runs through `merk_try_iteration` (`runtime/exception.cpp`), a try entry as `try`'s are, which pushes a `TryFrame` on the thread's list and calls the iteration's procedure as a closure's entry. That procedure takes the loop's values from an environment on the thread's stack, filled before the loop, as no collection runs in a region to move them, and the thread's reductions' private copies, which each block stores there, as the loop's wrappers hold only the next operation. It runs a loop procedure over the block's iterations, which calls the body directly, so LLVM inlines it, and stores the reductions' values. Both procedures carry `merk.in_region`, so their calls have no roots, as calls in a region have none.
  - *What is thrown again:* a caught exception is recorded in the loop's record, in the frame of the procedure that runs the loop, if no block before it in the loop's order threw, under a spin lock, as it is rare. The first block that threw holds the first iteration that threw, and that iteration is the block's first throw, since a block runs in order. The rest of that block is not run; later blocks still run. Their work is dropped with the loop's results. After the join, the record's exception is copied into the process's heap with its type_info, as a message is, since a team thread made it in chunks of its own, and thrown again. It is the exception that the loop run sequentially throws, so the parallel and sequential builds agree, whatever the schedule and the number of threads.
  - *Only where the body may throw*, which is known once the module's procedures are made (`CatchIterations`, at the end of code generation): a least fixpoint over them finds those with a check that may throw (`merk.throw_if`, unless it compares constants, as a division by a constant does, and `merk.check_index`) or a call of another module's procedure, a closure, a method or foreign code. A body of unchecked accesses and arithmetic that cannot throw keeps its direct call, which LLVM can inline into the loop and vectorize, and costs nothing.
  - *Not yet:* the bounds' goals, which every thread of the team computes before the loop, are not in an iteration: a throw there still ends the program (`CodeGen/omp-loop-bound-checks.m`). A device's loops have no try entries yet (Exceptions, step 3).
- **The removed predicates.** The outer `loop` and `body`, and the inner `loop`, are generated, checked and then not called. They cost only compile time; removing them needs nothing more than not emitting procedures that nothing calls.

**Related work.** Loop syntax for logic programs comes from Schimpf's ECLiPSe loops and Zhou's B-Prolog `foreach`, whose successor, Picat, also compiles loops to tail-recursive predicates and makes variables that occur only in a loop local to each iteration, as ours are; none of them runs loops in parallel. Barklund and Bevemyr's bounded quantification over arrays ("Prolog with arrays and bounded quantifications", LPAR 1993) is the closest earlier parallel construct, run on shared-memory multiprocessors (PLILP 1993) with the abstract machine of Reform Prolog, which runs recursion in parallel (Bevemyr, Lindgren and Millroth). Two other lines have the compiler or the runtime find the parallelism: &-Prolog and Ciao prove independence by abstract interpretation, and Mercury's parallel conjunction `&`, an annotation that, like ours, keeps the sequential meaning, parallelizes recursive loops with Bone, Somogyi and Schachte's loop control ("Controlling Loops in Parallel Mercury Code", DAMP 2012), on CPU threads in Mercury's own runtime. On GPUs, logic programming has so far meant the engine, not the program, as in Martinez-Angeles, Dutra and Santos Costa's Datalog engine ("A Datalog Engine for GPUs", WFLP 2013). The nearest relatives in spirit are single-assignment languages for numerical work: Id's loops name each iteration's new value with `next`, as `fromto` names `Out`; Sisal's `for` loops return reductions and ran in parallel; and SAC's with-loops, above. What is new here is the combination: loops in a typed and moded logic language, with their sequential meaning fully checked, standard OpenMP directives as the parallel promise, maps inferred from modes, and lowering through the `omp` dialect to GPUs.

### Parallel loop annotations

- **Syntax:** a comment line `%$omp parallel do [schedule(…)] [reduction(Op)]` before a goal, mirroring Fortran's `!$omp`. A stock Mercury compiler ignores it, so the sequential meaning is the specification.
- **Targets:** `do` loops controlled by a `for` (Loops, above). Calls to `int.fold_up` and `int.fold_down`, and to the array iterators (`array.map`, `array.generate`), are treated as intrinsics. Self-recursive counted loops are also recognized, with `index(I) upper(N)` naming the induction variable and bound.
- **The promise:** iterations are independent, and writes to a threaded array touch disjoint elements. A reduction's operator is associative. Floating-point reductions may then vary with the schedule.
- **Checked by the compiler:** the body is `det`, pure, and threads no `io`. A violation is an error, not a silent sequential fallback.
- **Exceptions:** each iteration catches its own exception; the first in the loop's order is rethrown after the join, as the sequential loop would throw it (Loops, "Exceptions").

### Target regions

A target directive, such as `%$omp target teams distribute parallel do`, runs its goal on a device. A GPU is only useful on flat data, so only flat values cross into a target region. Implemented so far: `target` with no clauses, on integers, floats, enums and types of one functor of one argument, each crossing as its word (`CodeGen/omp-target-word-terms.m`, 2026-11-25), arrays of numbers and of constants of types of constants only, and terms whose cells hold only scalars, among them mailbox handles (Lowering and code generation, "What is lowered so far"). Our representation (Lowering and code generation, "Type representation") says which values are flat.

- **Scalars:** `int`, `uint` and the sized integers, `float`, `char`, and enums, which are small integers with no cell. A type with one functor of one argument, such as `meters ---> meters(float)`, is represented as its argument, so it is a scalar too.
- **Arrays of scalars:** `array(int)`, `array(float)`, `array(uint8)`, an array of a type of constants only and the like are a header and unboxed elements, narrow ones in their own widths, the contiguous buffer that `omp.map.info` maps, over its words, which `merk.array_words` reads from the header.
- **Tuples, by value:** a tuple is a cell, so `{X, Y}` is unpacked into its scalar fields at the region's boundary. An array of tuples is an array of pointers to cells and is not mapped; packing it into a flat layout can come later.

Lists, strings and other terms are not mapped. The region's goal may not allocate either (Lowering and code generation, "Parallel loops"), so none appear inside it.

**Map types from modes.** The variables that cross the boundary are the goal's nonlocal variables, which quantification computes, so they need not be listed. Each one's mode gives its map type:

| Mode | Map |
| --- | --- |
| An `in` array | `to` |
| An array threaded through the goal, `di` to `uo` | `tofrom`, updated in place, as in experiment E2 |
| An `in` scalar or tuple | `firstprivate` |
| An `out` scalar | `from`, or the variable of a reduction |
| An `out` array | Not allowed: the device would have to allocate it. The caller makes the array and threads it through the goal |

A `map` clause is therefore needed only to override the inferred map type or to map part of an array.

**Array sections.** `map(to: A(Lo .. Hi))` maps elements `Lo` to `Hi` of `A`, inclusive. Both parts are standard term syntax, a higher-order application and the builtin operator `..`, so it reads with no change to the parser, and `..` keeps the meaning it has in the `list` module, where `1 .. 3` is `[1, 2, 3]`. The reading as a section is ours: Mercury has no array sections, and to mmc the term is only part of a comment. A section with no map type takes the type the mode gives. Sections let work be split over several devices:

```mercury
    %$omp parallel do index(D) upper(NumDevices - 1)
    for_each_device(D, ...)

for_each_device(D, ...) :-
    Lo = D * Chunk,
    Hi = int.min(Lo + Chunk - 1, N - 1),
    %$omp target device(D) map(to: A(Lo .. Hi)) map(tofrom: B(Lo .. Hi))
    %$omp&    teams distribute parallel do index(I) upper(Hi)
    loop(Lo, Hi, A, !B)
```

- **Across devices, this is a promise.** Regions' written sections must be disjoint, and none may read what another region writes, and nothing checks it yet (docs/INPROGRESS.md, Who owns a mapped array). Work across several GPUs is better done by processes, which own their arrays and move data only in messages.
- **Indices are unchanged.** As in OpenMP, a section keeps the array's indices on the device, so the goal still uses `I`, with no offset. Only elements `Lo` to `Hi` are transferred, and for `from` and `tofrom` only those are copied back.
- **Overlap:** sections mapped `to` may overlap, as the halos of a stencil do. Sections that are written must be disjoint between regions that run at the same time. This is the promise a parallel loop already makes, that writes to a threaded array touch disjoint elements; uniqueness is not violated, because the array is still threaded once.
- **Bounds** are checked when the region starts, `0 =< Lo` and `Hi < size(A)`. A section out of bounds is a run-time error that names the array, not a silent write past its end on the device.

**Checked by the compiler,** after type and mode checking: every variable that crosses the boundary has a monomorphic type that can be mapped, or the error names it and its type, as in "`Xs` has type `list(float)`, which cannot be mapped to a device". Implemented (2026-11-25, `CodeGen/omp-target-errors.m`) for the types whose values can never be flat: strings, closures, terms of recursive types, such as lists and trees, and anything that holds one, as `array(string)`. A type that could be mapped but is not yet, such as a tuple or a term of several constructors of scalars, is "not yet implemented" instead. The goal must also satisfy the rules for a parallel loop: `det`, pure, no `io`, and no allocation. That it is `det` is checked (2026-11-25): a region has no way to fail, and a `semidet` goal that failed in one had given its outputs as if it succeeded.

**No run-time dispatch on the device.** After specialization, a generic `unify` or `compare`, or a closure call whose callee is not known, left in a target region's goal or in a procedure it calls, is an error that names the goal: device code does not depend on run-time type dispatch or function pointers. A polymorphic procedure called at known types is fine, since specialization gives it a clone for them (Optimizations, "What polymorphism costs"). Outside target regions the same goals in a `%$omp` loop are only a remark.

**Offload is mandatory** (2026-12-06). A program built with `--offload-arch` runs its target regions on a GPU or stops: the runtime sets `OMP_TARGET_OFFLOAD=MANDATORY` before libomptarget starts, unless the variable is set (`runtime/offload.cpp`, `MakeOffloadMandatory`, `CodeGen/omp-offload-mandatory-gpu.test`). In OpenMP's default mode, libomptarget chooses once for the whole program: mandatory if it finds a device it has an image for, else every region on the host. So a program built for another GPU, or run where the GPU is missing, gives the right results on the CPU, many times slower, and says nothing. "Performance comes first" makes that a failure to report, not a fallback to take. `OMP_TARGET_OFFLOAD=DEFAULT` gives back the fallback, and `DISABLED` runs every region on the host. A program built without `--offload-arch` has no image and is not affected: its regions run on the host as they always did. Because the choice is made for the whole program, a single region does not fall back on its own, so data regions stay sound: a region never computes from the host's copy of an array that a data region keeps on the device. The clauses that would let one region do so are not supported (below).

**No if and no nowait** (decided 2026-12-06). A target construct's code and data go together: its goal runs on a GPU, and ends before the goal after it. So the host-access check of data regions has no per-region fallback and no timing to reason about, and the program can be trusted to run where it says. Three things of OpenMP's are therefore errors for good, not "not yet implemented" (`lib/CodeGen/MLIRGenOpenMP.cpp`, `LeafClauses` and `DeviceNumber`; `CodeGen/omp-target-host-errors.m`):
- *`if` on a target construct,* `target`, its combined forms and `target data`, whose false condition runs the region on the host from the host's copies of arrays that a data region keeps on the device. An if-then-else between a target region and a host goal says the same in the language, where the check sees both. An `if` that names another leaf of a combined construct, `if(parallel: C)`, chooses only between parallel and sequential on the device, and an `if` on a host construct moves no data; both stay "not yet implemented".
- *`nowait` on a target construct,* which lets the host go on while the device still uses the arrays. Work runs at the same time in GPU processes, which own their arrays and trade copies by messages (GPU processes).
- *A device clause that names the host:* OpenMP 5.2's `omp_initial_device`, its value -1 or any negative number, and `omp_get_initial_device`, as written, at compile time; a variable that holds one of them, or, in a program with an image, the initial device's number, when the region starts, as a software error (`runtime/offload.cpp`, `merk_device_is_host`; `CodeGen/omp-target-device-host.m` and its GPU run). A program without an image runs every region on the host and takes the numbers as given, as the sequential build ignores the clause.

Rejected: supporting them with the check in step: an `if` whose condition is not constant made host code for the check, and `nowait` regions joined before any host use. Both keep a guarantee only by making the check reason about which regions run where and when, which the language can say plainly with an if-then-else and with processes.

**Open question:** `array2d`, which is flat too, with sections of rows or blocks.


**Data regions** (implemented for arrays, 2026-11-04). `%$omp target data map(tofrom: A, B)` before a goal keeps arrays on the device for the goal, so that the target regions in it, even in procedures it calls, find them there: their own maps then copy nothing. A map names a variable, or a state variable `!A`, whose version at the goal is mapped. The map types are `tofrom`, the default, `to`, `from` and `alloc`.

- **Lowering.** As Flang lowers `!$omp target data`: `omp.target_data` with the arrays' `omp.map.info` entries around the goal, in the procedure, each array mapped as a target region maps it, with bounds over its header's and its elements' words. What the goal binds and is used after it leaves through a word's slot, since a value in the region does not dominate what follows.
- **Checked by the compiler.** The goal is `det`, since failing would leave the region without unmapping its arrays. A state variable that the goal updates has a map type that copies it back. The goal may do I/O and allocate on the host, unlike a loop's body.
- **Checked at run time.** The end of the region copies the device's elements to the array that came in, so a state variable leaving as another array, which `array.copy` or `resize` would give, throws a software error, rather than leaving the program with stale elements. It does so without a device too, where nothing is mapped, so that a program does not work only on the host.
- **Exceptions.** A throw jumps to the innermost try, which would skip the region's end and leave its mappings, so that an array later at a leaked one's address would be found present, get no copy to the device, and be computed from stale elements. So code generation gives the runtime a record of the region in the procedure's frame, its device and each array's pointer and bytes as mapped, just before `omp.target_data` (`merk_target_data_push`) and takes it back just after. A throw releases the regions that started under the try it jumps to, or under none if nothing catches it, by libomptarget's end mapper with map type 0, which copies nothing back, as the goal's results are dropped (`runtime/exception.cpp`). A region costs a few stores and two calls that link and unlink the record; code without data regions, and a throw that leaves none, pay nothing more. Found 2026-12-04: on the gfx1030, eight regions of which four threw had exited four times and leaked four mappings (`CodeGen/omp-target-data-throw.m` and its GPU run, which counts eight entries and eight exits).
- **Collections.** The device copies back to the addresses the region mapped, and a state variable's array must leave as the one that came in, so a collection in the goal must not move a mapped array. The collector leaves the chunk of each array in an active region's record in place for that collection, as it leaves a large object's chunk: the cells beside the array stay too and are traced where they are, and the chunk is kept until a collection after the region moves what is live out of it. After the typed roots, it reaches each such array, so that one the frames no longer hold still receives the device's copy (`runtime/roots.cpp`, `KeepInPlace`). Nothing changes for a collection outside data regions. Found 2026-12-04: a list built in the goal moved a small array; the region then threw that the array had been replaced, or, with the array allocated just after another live list, silently lost the updates of one of its two loops (`CodeGen/omp-target-data-collect.m` and its GPU run).
- **Stopped and failed processes.** A process that is stopped, or fails, ends from any depth without unwinding, so the regions it is in do not reach their ends either. `Finish`, where every such process ends, releases the regions still in its list, while its stack holds their records (`runtime/process.cpp`, `LeaveAllDataRegions`). Found 2026-12-04: a worker stopped while it waited in a region left the region's mapping behind (`CodeGen/omp-target-data-stop.m` and its GPU run, which also covers a worker that stops itself and one that fails by an uncaught exception).
- **The host does not touch a mapped array** (checked, 2026-12-04). In the goal, the device's copy is the array's: a host write would be overwritten by the copy back at the region's end, and a host read would see the elements from before the region, but only on a GPU, so tests without one would not find it. Host array accesses carry no check, so the use is excluded at compile time (`lib/Semantics/check-host-access.cpp`, after the GPU-code check). Each procedure of the module gets a summary, found to a fixpoint over the module, as procedures may be recursive: which input arguments its host part uses the elements of, and which inputs each output may be a version of, as an array returned through an `in` argument is the same array though it is shared. A use is an array operation of another module but those that read only the header (`size`, `bounds`, `min`, `max`, `in_bounds`, `is_empty`); a call of the module's whose summary says so; a `foreign_proc`'s, whose C is not seen; an escape into a term or a closure; a closure call; a unification that tests the array; and any call of another module, as `send`, `throw` or `io.write`, whose generic code reads the elements. A target region's goal is not the host part. In a data region's goal the check follows the mapped array's versions: a state variable's, an assignment's, the outputs of a call of the module that its summary says may be the array, every array output of a call given the array whose code is not seen (another module's, a `foreign_proc`'s, a closure's), and those of a target region that was given it. A use is an error that names the array, the use, and through a chain of calls, the use at its end: "A is mapped to the device by a target data region, but poke_twice writes its elements on the host", with "array.set writes them here". The corrections are a target region for the write, or two regions around it (`CodeGen/omp-target-data-host-access.m`, `CodeGen/omp-target-data-host-write.m` and its GPU run). The check follows variables, so it relies on sound array insts: under `-fmmc-uniqueness`, where an array may have an alias, each data region warns that it is not a guarantee. A `foreign_proc` that does not use the elements of its arrays promises so with the attribute `no_host_access` in its attribute list, as `promise_pure` promises purity. The promise also covers device work: any work that its C starts on the device's copy of an array, as a call of rocBLAS on a stream of its own, has finished when it returns, or ran on OpenMP's own queue, obtained through an interop object. Otherwise the copy back at the region's end, on libomptarget's queue, which is not ordered with another stream, may copy elements before the library has written them. Its C is not seen, so the promise is not checked, and a procedure with clauses and a `foreign_proc` is judged by the `foreign_proc`, which code generation uses. A promise that is broken by replacing the array is still found at run time, by the replaced-array check (`CodeGen/omp-target-data-replaced.m`). mmc rejects the attribute, as it does process declarations. A procedure of another module has no summary yet, so a mapped array passed to it is a use (docs/INPROGRESS.md, step 6).
- **The promise.** The host does not use a mapped array's elements in the goal, which the compiler cannot see through calls. Without a device or OpenMP the elements are simply the host's, as the sequential meaning says. For a plain variable, as `map(tofrom: A0)` for a goal that binds `A`, the compiler does not know which output is which, so the run-time check is the state variable's alone.
- **Not yet.** Scalars, sections, map modifiers, the `if` and `use_device_*` clauses, and regions in target regions are "not yet implemented". The `device` clause is built (`CodeGen/omp-target-device.m`).

Rejected:

- **`target enter data` and `target exit data`** as BabelStream's OpenMP model uses. They have no enclosing goal, so they would have to thread through `io`, could be left unbalanced, and give no place to check that an array stays the same.
- **The output array taken to be the input one**, with no slots: true of a correct program, but it would hide a replaced array, the one error here that gives wrong answers silently.

**Group-private arrays** (open design, 2026-11-06). OpenMP 6.1 adds the `dyn_groupprivate` clause, "to support the use of small, fast memory on devices for data with dynamic lifetimes": AMD's LDS, CUDA's shared memory (Technical Report 15, the 6.1 public comment draft of 9 July 2026, sections 13.9 and 34.13; the release is expected in November 2026). On `target` or `teams`, `dyn_groupprivate(Size)` gives each contention group, a team, one uninitialized block of `Size` bytes, computed at run time, which lives exactly as long as the team's tasks. A size over the limit, which `omp_get_gprivate_limit` gives, does what the `fallback` modifier says: `abort` ends the program, `null` makes no block, and `default_mem`, the default, takes the block from an implementation-defined memory space instead. The team reaches its block through `omp_get_dyn_gprivate_size` and the routines beside it. mmc has nothing of the kind: one heap, Boehm's collector or none (`--gc`), and no way to direct an allocation to a kind of memory; only a `foreign_type` holding a pointer that foreign code manages.

- **Arrays only.** A group-private value is an array of scalars, flat and with no pointers in it, as everything else on a device is, so neither the collector nor a message copy ever looks inside one.
- **No collection and no reference counts.** OpenMP fixes the lifetime, the team's, so the array is allocated with its region and gone with it, as a stack frame is. What must be checked is that it does not escape: an array made group-private in a target region reaches no output of the region, no map back to the host and nothing that outlives the team. That is a scoped check of uniqueness, close to what `array_di` and `array_uo` already have, and its error names the array.
- **Generic pointers.** Under `default_mem` an array may be in group memory or in global memory, decided at run time, so code that uses it takes a generic pointer, to which `TargetInfo`'s workgroup-shared address space (3 on AMDGPU and NVPTX) converts. Using address space 3 directly, when the size is known to fit, is an optimization for later.
- **Lowering** follows Flang's, as the other directives do, once Flang lowers `dyn_groupprivate`: the omp dialect's operation for it, if it has one by then, and our lowering compared with Flang's output for the Fortran equivalent.
- **Not this:** arrays that outlive a region and move between kinds of memory, host, device and group, which reference counting might suit. They are large objects, and belong to the runtime's large-object space (Runtime system, "Memory management").
- **Open:** the syntax, whether a clause on the directive naming the array, `dyn_groupprivate(A)` with its size from the array's, or a library predicate in the goal that makes the array; and how `null`'s missing block appears in Mercury, where an array cannot be absent, which may mean allowing only `abort` and `default_mem`.

### Sendability

Because every send makes a deep copy, almost every type is sendable, including arrays: the receiver gets its own copy. The exceptions are values whose identity matters: the `io` state, `store` and mutable references, and foreign types without a copy hook. Open terms are sendable with copy semantics (Open terms, below). The compiler infers sendability per type, like Rust's `Send`, and rejects a `send` of anything else. Mailbox handles are sendable; they are identifiers, not pointers. Sending to another node adds one exception, closures, unless both nodes run the same binary (Distribution and wire format).

An optional later optimization lets `send` take a message in a `di` mode and move it without copying, since the sender provably gives it up.

### Generic processes and dispatchers

Polymorphic code is compiled once. Each type variable becomes a hidden type-info argument, and a value of type `T` is one word that the code does not look inside. In E4's `poly.m`, one C function served both `list(int)` and `list(string)`, and a `list(float)` built by polymorphic code used 16 bytes per element. A `send` therefore always has a type info for its message: a static descriptor in monomorphic code, or the hidden argument in polymorphic code. The message copier walks the message with it, so no message size has to be known at compile time.

A dispatcher that forwards payloads of many types uses an existential envelope. The type is hidden from the dispatcher, not lost: the process that builds the envelope knows it, and so does the receiving mailbox.

```mercury
:- type envelope
    --->    some [T] envelope(mailbox(T), T)
    ;       stop.

:- func wrap(mailbox(T), T) = envelope.
wrap(Dest, Payload) = 'new envelope'(Dest, Payload).

router(Self, !IO) :-
    receive(Self, any, infinity, MaybeMsg, !IO),
    (
        MaybeMsg = yes(Msg),
        (
            Msg = envelope(Dest, Payload),
            send(Dest, Payload, !IO),      % same hidden T
            router(Self, !IO)
        ;
            Msg = stop
        )
    ;
        MaybeMsg = no
    ).
```

- **The sender knows the type.** A client calls `wrap(CounterBox, increment(5))` with `T = counter_msg`. `wrap` checks that the payload matches the destination, so `wrap(IntBox, "hello")` is a type error at the client.
- **The router knows only that the halves match.** It sees `Dest : mailbox(T)` and `Payload : T` for one unnamed `T`, which is all `send` needs. Sending `Payload` to a `mailbox(int)` instead is a type error.
- **The receiver knows the type again.** The counter server receives from its own `mailbox(counter_msg)` and sees an ordinary `counter_msg`, with no casts.
- **At run time,** an envelope is a three-word cell holding the type info, the destination and the payload, and the router's `send` passes the stored type info on (E4).
- **Routing on content** needs a key beside the payload, such as `envelope(topic, mailbox(T), T)`. The alternative, carrying a `univ` and testing its type with `univ_to_type`, gives up the compile-time check.

**Sendability of hidden types.** The router cannot see `T`, so sendability needs a rule for polymorphic and existential sends. A `mailbox(M)` can only be created, by `spawn` or `new_mailbox`, where `M` is known to be sendable. This is expressed as a constraint `sendable(M)` that the compiler satisfies automatically for every sendable type, as Rust does for `Send`. Any existing mailbox then proves that its message type is sendable, so `send` needs no constraint of its own and the existential send above is safe. The class has no methods and is erased, so it costs nothing at run time.

In C++ terms, the envelope is type erasure: `wrap` is a templated constructor that runs where `T` is known, the stored type info plays the role of the vtable, and the router's `send` is the virtual call. Across nodes, a relay can forward such payloads without having their types compiled in (Distribution and wire format).

### Open terms (Prolog-style variables)

Mercury never unifies two unbound variables that both stay live, so no term can contain a hole that another term shares. That rules out difference lists and the other Prolog idioms that build a structure through a shared unbound tail; E4 shows mmc rejecting a literal difference list. Open terms lift the restriction for data the programmer marks, and only that data pays for it.

The most common reason Prolog code uses difference lists, building a list in order, needs none of this. Tail-as-input clauses, DCGs, cords and last-call-modulo-constructors already do it in ground code (E4), and they are the faster choice: building through holes costs 2.3× the ground version (E5). Open terms are for the rest: incremental construction where the order is not known in advance, and algorithms built on unification, such as type inference.

**Types.** For any type `T`, `open(T)` has the same constructors as `T`, but any argument at any depth may be an unbound variable; an argument of type `U` has type `open(U)` inside it. Values of an open type have inst `any`, Mercury's existing inst for values that may be partly unbound, and are passed with the existing modes `ia` (`any >> any`) and `oa` (`free >> any`). A free variable of an open type becomes a fresh unbound variable only when mode analysis cannot schedule its conjunction otherwise; the compiler then inserts the code that creates it (Checking rules). In constructor arguments, a ground `U` is accepted where `open(U)` is expected; elsewhere conversion is explicit.

**Operations.**

- `X = Y` on open values is full unification. It may bind variables on either side, including one variable to another, and fails on a constructor clash, so it is `semidet`. Construction into a variable that is still `free` stays `det`.
- `X = f(Y1, ..., Yn)` with `X` an `any` value is the WAM's `get_structure`. If `X` is an unbound variable, it is bound to a new cell, and the arguments that are still free become fresh variables (write mode). If `X` is bound to `f`, the free arguments are assigned its fields, and the others are unified with them (read mode). It is `det` when the type has one functor and every argument is free and open, and `semidet` otherwise. `X = closed(Y)` is therefore `semidet`: an unbound `X` has no ground value to give `Y`. Only the arguments that are not free need full unification.
- `to_open(X)` turns a ground `T` into an `open(T)`. It is free when the two types share a layout (Lowering) and copies otherwise.
- `impure from_open(open(T)::ia, T::out) is semidet` fails if any variable is still unbound or the term is cyclic. It is impure, as `var/1` is: it can fail on a term with a hole and succeed once the hole is bound, so it must not run before the goals that bind them, and no goal moves across an impure one. A predicate around it promises purity, as `close` and `dl_to_list` below do with `:- pragma promise_pure`. It returns the term itself when the walk meets no variable cell, bound or unbound, and otherwise copies it into `T`'s layout.
- Plain `=` omits the occurs check, as Prolog does; `unify_oc` performs it. `from_open` rejects the cyclic terms that can result, so ground code never sees one.
- `var`, `nonvar` and term identity are non-logical and therefore `impure`. Open types have no `compare` and no hashing, because the order of terms with variables changes as they are bound.

**Checking rules.**

- **Fresh variables are a last resort.** Mode analysis schedules a conjunction as usual, delaying goals whose inputs are not bound enough. Only when no goal can run does it create a fresh variable for a free open variable that a delayed goal needs, and then it continues. A conjunction inside a negation, a condition or a branch does not make fresh a variable that is nonlocal to it, which would bind that variable there: it waits, and the conjunction around it makes the variable fresh, once, before the whole goal. Ground parts of a clause therefore keep the ordinary order: a hole that a later goal fills with `[]` is constructed as `[]`, without a variable cell or a binding. The variable made fresh is one that no delayed construction makes, nor one that a delayed assignment aliases to such a variable, so that the hole is the variable and the terms around it are constructed: in `L : dlist(int) = [1, 2 | D] - D`, whose annotation is an assignment, `D` is the hole, not `L`, which would make each list cell a binding of an existing variable, which can fail (Determinism). For the same reason a construction whose term is not used again still waits for a free open argument that is used again, and a conjunction inside a scope does not make fresh a variable that a delayed assignment aliases to one nonlocal to it. Two delayed constructions of one variable with one constructor, as a pattern on the left makes in `L1 - L2 = [1 | D] - D`, are a construction and a deconstruction; the one with fewer arguments that other delayed constructions make takes the other's term apart once it is built, so its arguments, `L1` and `L2`, are not made fresh either while another variable can be. A delayed goal that waits only for variables of its own, which no other goal of the conjunction can bind, such as a condition's get_structure that takes a ground element out of an open list, takes its ground outputs before any variable is made fresh, since a fresh variable cannot help it and could be one it would have assigned: in `( if Front = [X1 | Rest0] then Rest = Rest0 else ... )`, `Rest` stays an assignment. A difference list written out is therefore `det` (`test/CodeGen/open-dlist-det.m`). `free` does not match `any`, as in mmc (Overton 2003, 3.2.2), so a merge never turns a variable that is free in one branch into `any`.
- **Negated contexts.** A negation or if-then-else condition that may bind a nonlocal `any` variable needs a `promise_pure` scope, the rule Mercury already applies to solver types. `\+ X = 1` with `X` unbound is the case Prolog answers wrongly.
- **Determinism.** Binding an existing variable is `semidet`, because the compiler cannot know it is still unbound. An inst for "known unbound" would make first bindings `det`; that is a later refinement. Without alias tracking the compiler cannot prove such an inst, since a hole is shared with the term around it, so it would be a promise in the mode declaration that the caller's code relies on, not a checked fact.
- **Sendability.** Open values are sendable, with the semantics of Prolog's `copy_term`. The receiver gets one fresh variable for each distinct unbound variable in the message, so sharing among variables is preserved. Bound variables arrive as their values, and later bindings on either side stay on that side.
- **Parallel loops.** A loop body may not bind an open variable that is nonlocal to the body. The trail belongs to the process, and two threads binding one variable would race.
- **Uniqueness.** Open values are never `unique`, and structure reuse skips them, because the trail may still refer to their cells.

**Example.** The difference list that E4 showed mmc rejecting, written with open terms:

```mercury
:- pred make_open(list(int)::in,
    open(list(int))::oa, open(list(int))::oa) is det.

make_open([], T, T).
make_open([X | Xs], [X | R], T) :-
    make_open(Xs, R, T).

    % Fill the hole with Tail and return the ground list.
:- pred close(open(list(int))::ia, open(list(int))::ia,
    list(int)::in, list(int)::out) is semidet.
:- pragma promise_pure(close/4).

close(Front, Hole, Tail, List) :-
    Hole = to_open(Tail),
    impure from_open(Front, List).

main(!IO) :-
    make_open([1, 2, 3], Front, Hole),
    promise_pure (
        if close(Front, Hole, [4, 5], List) then
            io.write_line(List, !IO)        % [1, 2, 3, 4, 5]
        else
            io.write_string("hole already bound\n", !IO)
    ).
```

`make_open` stays `det`. Its first clause unifies two free variables, which creates one fresh variable and makes the other refer to it, and the mode checker schedules the recursive call before the construction, as it does today. `close` is `semidet` because `Hole` might already be bound. Outside these predicates, `list(int)` keeps its ordinary unboxed layout.

**Example: appending difference lists.** The Prolog idiom `app(A-B, B-C, A-C)`, with a predicate that closes the result into an ordinary list, and a caller in ordinary Mercury:

```mercury
:- type dlist == open(pair(list(int), list(int))).   % Front - Hole

:- pred append_dl(dlist::ia, dlist::ia, dlist::oa) is semidet.
append_dl(A - B, B - C, A - C).

    % Close the hole with [] and return an ordinary list.
:- pred dl_to_list(dlist::ia, list(int)::out) is semidet.
:- pragma promise_pure(dl_to_list/2).
dl_to_list(F - [], L) :-
    impure from_open(F, L).

:- pred test(list(int)::out) is semidet.
test(L) :-
    D1 = [1, 2 | H1] - H1,
    D2 = [3 | H2] - H2,
    append_dl(D1, D2, D),
    dl_to_list(D, L).

:- pred first(int::out) is semidet.
first(X) :-
    test(L),
    L = [X | _].
```

`open(pair(...))` makes the pair open as well as the lists, so `A`, `B` and `C` are `open(list(int))`. Below, `<=` is a construction, `=>` a deconstruction, `?=` a `get_structure`, `~=` a full unification and `:=` an assignment, after the notation of Overton (2003, 3.3.1).

`append_dl` desugars to `V1 = A - B, V2 = B - C, V3 = A - C`. For the procedure `(ia, ia, oa)`, `V1` and `V2` start as `any` and `V3` and the locals as `free`.

| Goal | Kind | Determinism | Afterwards |
| --- | --- | --- | --- |
| `V1 = A - B` | `V1 ?= A - B`; `pair` has one functor and both arguments are free | `det` | `A`, `B`: `any` |
| `V2 = B - C` | `V2 ?= B' - C, B ~= B'`; `B` is no longer free | `semidet` | `C`: `any` |
| `V3 = A - C` | `V3 <= A - C` | `det` | `V3`: `bound(any - any)` |

No goal waits, because an `any` input is always bound enough, so the source order stands. `bound(any - any)` matches `any`, so the final insts satisfy the modes, and the procedure is `semidet`, as declared. Used correctly it cannot fail, because the hole `B` is unbound, but proving that needs the "known unbound" inst (Checking rules).

`dl_to_list` desugars to `V1 = F - H, H = [], from_open(F, L)`. `V1 ?= F - H` is `det`. `H` is then `any`, so `H ?= []` binds the hole or tests it, which is `semidet`, since `list` has two functors. `from_open(F, L)` is `semidet`: it still fails if an element, of type `open(int)`, is unbound. Its declared mode `(ia, out)` makes `L` `ground` and its type makes it an ordinary `list(int)`, so the open part ends there without a special rule.

In `test`, every goal waits at first. The constructions need `H1` or `H2`, the call needs `D1` and `D2`, and `dl_to_list(D, L)` needs `D`, because `free` does not match `ia`. With nothing able to run, mode analysis creates fresh variables:

```mercury
test(L) :-
    H1 := new_var, V1 <= [2 | H1], V2 <= [1 | V1], D1 <= V2 - H1,
    H2 := new_var, V3 <= [3 | H2], D2 <= V3 - H2,
    append_dl(D1, D2, D),           % semidet; D: any
    dl_to_list(D, L).               % semidet; L: ground
```

`H1` is in two cells, `V1` and `D1`, which plain Mercury forbids. Here it is a variable cell by then, and both cells refer to it. All the open variables are local to `test`.

In `first`, `L` is `ground` and has type `list(int)`, so `L = [X | _]` is the ordinary deconstruction `L => [X | _]`: a tag test and a field load. There is no dereferencing, no write mode and no trail, and the elements are unboxed again. `first` compiles exactly as it would in a module that never mentions `open`.

At run time, `append_dl` binds `_0` to `[3 | _1]` in constant time and returns `[1, 2, 3 | _1] - _1`. `dl_to_list` binds `_1` to `[]`, and `from_open` meets the two variable cells, so it copies the list into the ordinary layout: `L = [1, 2, 3]` and `X = 1`.

mmc 22.01.9, with `dlist == pair(list(int), list(int))` and modes `in, in, out`, accepts `append_dl`, but only as a test of ground pairs. It rejects building the difference list, at `D1 = [1, 2 | H1] - H1`: "mode error in unification of `D1' and `pair.(V_8 - H1)'. Variable `D1' has instantiatedness `free', term `pair.(V_8 - H1)' has instantiatedness `named inst pair.'-'(free, free)'". That is where the open version creates its fresh variables.

**Why option 1.** Three representations were considered for telling a variable from a value inside an open term. The first test was what each costs code that never uses open terms, and the second what it costs code that does, measured in a C model of the generated code (E5).

| Option | How a variable is recognised | Cost to ground code | Open `list(int)`, time and memory (E5) | Verdict |
| --- | --- | --- | --- | --- |
| 1. Separate open layout | A reserved primary tag in the open layout only; raw `int`, `float`, `char` and enum fields there are boxed or re-encoded | None | 1.18× time, 1.5× memory; 1.03× and 1.0× when small ints use static boxes | Chosen |
| 2. Tagged small integers | Small ints carry their own tag; large ones are boxed | None, if confined to the open layout | 1.02×, 1.0× | Adopt later, inside option 1's open layout |
| 3. Out-of-band bitmap | A header bit per field marks variables; ints stay raw | None, if only open cells get headers | 1.36×, 1.5× | Rejected |

- **Option 1 keeps ground code untouched.** The variable tag and the boxing exist only in the open layout, and a type gets an open layout only if some program uses it under `open(_)`. It is also the simplest to build: unification, the collector and printing all see a word that is either a variable reference or an ordinary tagged value.
- **Option 2 is a refinement, not a rival.** Tagging small ints removes most of option 1's boxing cost, but it adds a second encoding of `int` that every arithmetic operation and conversion in open code must handle, and it does nothing for `float`. Because it changes only the open layout, it can be added later without touching anything else.
- **Option 3 only moves the problem.** A value loaded into a register or passed as an argument has no header, so a loose `open(int)` still needs a tag or a box. Every field read loads the header first, and a variable cell needs a state word as well, since a raw int in it could not be told from a reference. In the model it was slower than boxing and used as much memory.
- **Alias tracking is the other way to accept difference lists.** Definite alias tracking (Overton, 2003) changes the mode checker for every predicate, is still missing from Melbourne Mercury (`LIMITATIONS.md`), and covers only aliasing the compiler can see at compile time. Unification-based algorithms need aliasing that depends on the data. Open terms cover both cases with a runtime mechanism, and the only mode checker change they need is `any` insts, which Mercury already has.

**Precedent.** Mercury's solver types already give values the inst `any`, and its reference manual already requires a promise scope when such a variable is nonlocal to a negated context; open terms reuse both. Undoing bindings on backtracking needs a trailing grade (`.tr`, user's guide). The user's guide also says modules link only if all were compiled in the same grade, so trailing reaches every choice point in the program; E4 saw trail tickets at each one. A solver-type library for Herbrand terms therefore fails the cost rule. HAL ran Herbrand constraints on Mercury with PARMA bindings. This design keeps the solver-type model, gives each open type a generated layout and unify procedure, and trails only where open variables can be bound. The runtime support is in Runtime system, "Support for open terms".

**`closed(T)`** (decided 2026-11-04) lets a type say which parts are open, where `open(T)` alone is deep: every argument at every depth becomes open, so filling a hole with a large ground value would mean `to_open` on all of it, a copy if it has raw fields, and `from_open` copying it back.

```mercury
:- type bundle ---> bundle(closed(big), closed(big), closed(big)).

    % open(bundle): a field may be unbound, but once bound holds a ground big.
Hole = closed(Chunk)    % one small box holding the pointer; Chunk is not touched
```

`closed(T)` is a library type, `:- type closed(T) ---> closed(T).`, so outside `open(_)` it is a notag type: `T`'s word, at no cost. Under `open(_)`:

| Where | What changes |
| --- | --- |
| Type checker | `closed(T)`'s argument under `open(_)` stays `T`; `open(closed(U))` is `closed(U)`, and a written `open(_)` inside `closed(_)` is an error |
| Mode analysis | That argument is `ground`, under inst `any` |
| Open layout | A one-word box of `T`'s word, with no descent into `T` |
| Descriptors | A notag's, marked `kClosed`, so the ordinary walkers need no new case |
| `to_open`, `from_open` | Add or remove the box; the value is shared |
| Unification | Both bound: `T`'s ordinary unify; the occurs check stops there |
| Collector, message copy, printing | The walker changes to the ordinary layout there |

- **`closed(open(U))`** cannot be ruled out in polymorphic code. The mode rule covers it, since a value with unbound variables is not `ground`, and the walker follows the `type_info`, back to the open layout.
- **A unique value put in `closed(T)` becomes shared,** so it can no longer be updated in place.
- **A message still copies the value:** `closed(T)` saves the copies inside a process. A hole cannot be filled from another process either, since open values are sent as `copy_term` does, so the process holding the hole binds it.
- **Not for building in order.** `foo(bundle(X, Y, Z)) :- recv(X), recv(Y), recv(Z).` needs neither: mode analysis constructs the bundle after the receives (checked with merkc and mmc), and values arriving in any order fit an ordinary term of `maybe`s. `closed(T)` is for a term that something must hold while it is still incomplete.

#### Open terms as built

Built 2026-11-21 and 2026-11-22, by the user's decision ahead of `try` and `atomic` goals, behind `-fopen-types`, on the host only: a device compile reports an open value, as GPU code makes no heap terms of its own (GPU processes). What is not built yet is in docs/INPROGRESS.md, "Open types: what is left". Lowering, "Open layouts", gives the layout and Runtime system, "Support for open terms", the runtime.

**The library module.** `open(T)`, `closed(T)`, `to_open`, `from_open`, `unify_oc`, `var` and `nonvar` are in a library module, `open`, as `mailbox` is in `process`: a program imports it, and importing it without `-fopen-types` is an error. No syntax is new, so the flag gates the type checker's and mode analysis's rules for `open(_)`, and the module. Its predicates are `foreign_proc("C")` calls of the runtime's walkers. `var`, `nonvar` and `from_open` are impure; so are `open.write`, `open.string` and `open.send`, which take terms with holes, `ia`, since what they print or send changes when a variable is bound, as `from_open`'s result does. `open.receive` is pure and gives `oa`. `io.write` and `process.send` keep `in`, and take ground open terms.

- *Rejected: an `ia` mode on `io.write` and `process.send`.* Purity belongs to a predicate, not a mode, so the observation would be pure, unlike `from_open`.
- *Rejected: an impure write but a pure send.* The sender's later bindings do not reach the copy, which tells when the send ran.

**How the type checker decides that a construction is open.** Each constructor `c` of a type `t(A1, ..., An)` with arguments `S1, ..., Sk` gets an open twin of type `(S1', ..., Sk') -> open(t(A1, ..., An))`, where `S'` is `open(S)`, or `closed(U)` unchanged when `S` is `closed(U)`; a tuple of n elements has twins `(S1', ..., Sn') -> open({T1, ..., Tn})` (`AddTupleTwins`). In a twin's arguments a ground `S` is accepted where `open(S)` is expected; elsewhere `to_open` converts. Every construction could then type-check both ways: `X = [1, 2], io.write(X)` has `list(int)` and `open(list(int))`. The rule: **a clause uses twins only if it does not type-check without them, and then as few as it can.** The checker checks a clause as before; only if that fails, and the module imports `open`, it checks the clause again with the twins and the coercions as candidates. Of its assignments it keeps those in which **each variable that can be open is**: whose set of open variables no other's strictly contains. Of those it keeps the fewest twins. Two left that differ are an ambiguity. `ClauseTypes::openTwins` records each twin and its ground arguments, and `-fdebug-dump-types` prints them.

- *Why each variable that can be open is, before the fewest twins:* in `D1 = [1, 2 | H1] - H1`, the fewest twins, only the pair's, would take `[1, 2 | H1]` and `H1` as ground values. Mode analysis needs the hole `H1` open to leave it unbound, which the twins of the list's cells give. Fewest coerced arguments first ties there instead.
- *If both passes fail,* the second's errors are reported if its first comes later in the clause, as the twins then took away the first pass's first error, such as "no declaration of `[|]/2` fits" for an open list, or if it has none, as an undefined predicate fails it, which name resolution has reported; otherwise the first's.
- *A limit:* only the first 6 openable arguments of a twin may take a ground value, as each doubles the twin's options. The checker prunes as it goes the assignments that `KeepMostOpen` would drop at the end (`PruneFinished`), over the variables whose goals have all been checked, so a list of open terms written out is not "too ambiguous" past about 10 elements.
- *Why:* ground code is typed exactly as before and pays nothing; a clause pays for the second pass only if it needs an open value, which a declared `ia` or `oa` argument, an `open(_)` type or a call of the module's predicates forces.
- *Rejected: twins as candidates in every clause.* Every construction doubles the assignments, and a ground clause is ambiguous unless ground is preferred anyway.
- *Rejected: `open(T)` as a supertype of `T`, by `coerce`.* The layouts differ, so a coercion that is free for subtypes would copy, and `coerce` is for subtypes the manual defines.

One open-type test, in `TypeContext` (`IsOpen`, `IsClosed`, `IsOpenOrClosed`, `MentionsOpen`), serves mode and determinism analysis, the GPU checker, code generation and the `parallel do` check; there were five copies, and one had drifted.

**Mode and determinism analysis.**

- Two `UnifyKind`s: `GetStructure`, `X = f(...)` with X `any` of an open type or `closed(T)`; and `Unify`, `X = Y` of a type mentioning `open` with an `any` part on either side. A solver type's unification of two `any` values stays a `Test`. A deconstruction whose argument has a ground type where the part is not ground is a get_structure too, so `L = [A, A, _], L = [9 | _]` binds the hole rather than testing its word.
- A get_structure's free arguments become `any`, or `ground` for `closed/1`'s own argument and a twin's ground argument. X becomes `bound(f(...))`. A free argument of a ground type waits for a goal of the conjunction to bind it, and is taken out of its field, failing if that is unbound, only when no goal can run otherwise: in `X = [1 | _]`, taking the head out first would make an unbound head fail rather than be bound to 1.
- Fresh variables are `GoalModes::fresh`, printed as `fresh V`. A stuck conjunction makes fresh a free open variable that a waiting goal waits for, avoiding one a waiting construction would make, so the hole is chosen rather than the list around it. Only the clause body's conjunction may make its nonlocals fresh; a nested one leaves them to the conjunction around it, so that a negation and the code after it see one variable.
- Impure goals stay in place: no goal moves across one (reference manual, "Impurity"). The goals waiting before it run first, with fresh variables if need be, or they are a mode error with mmc's note at the impure goal. A unification of a head variable may wait past it, as in mmc, since an impure procedure could not bind its outputs otherwise. In a clause of a predicate with several, that is the variable for a term of the head, not an argument that is a variable of the clause, and a function application is a call, which may not wait (`Semantics/modes/impure-barrier.m`; until 2026-11-24 every waiting goal was the error, which rejected the manual's own `map` example). Without this, `from_open` could run before the goals that bind its holes.
- `closed(X)` with X not ground is a mode error.
- `any` matches `ground` for a type that cannot hold an unbound variable: one with no type variable, solver type, `open(T)` or `closed(T)` in it, through its constructors' arguments. So an int or a mailbox taken out of a received message with open terms in it is ground, as mmc's rule for parts of solver terms has it (`InstTypes::MayHoldAny`; until 2026-11-25 every `any` was not ground, `Conformance/solver-types/the-any-inst/reject-any-parts-to-in.m`).
- **Determinism, not in mmc's rules:** a goal that binds no variable used outside is normally taken as having one solution. A goal that uses a variable from outside whose inst has `any` in it before some goal (`BodyVarInfo::any`) counts as binding one, since it may bind that variable differently in each solution: otherwise `( X = [] ; X = [_ | _] )` with X `ia` would be `semidet`, not `nondet`. A test of the type would miss `list(open(int))` and a type variable that is `open(U)` at the call, and would make ground polymorphic disjunctions nondet. A get_structure is never a switch.

**Other checks.**

- **Never unique:** a construction of an open-typed or `closed(T)` variable is shared, deeply, and so is a full unification's result, so an open term given to a `uo` argument is a mode error. A structure reuse pass, when there is one, must skip open cells.
- **Parallel loops:** a `parallel do` body may use an open value its iterations share only as `from_open`'s first argument; a get_structure, a call or a term made from it is an error, since each may bind it (`MLIRGenOpenMP.cpp`). It is conservative: a callee that only reads is still rejected.
- **GPU code:** the GPU code checker reports any goal using a value whose type has `open(T)` or `closed(T)` in it, in a GPU process kind's code, what it calls and target regions, in the host compile.

**Code generation** (`lib/CodeGen/MLIRGenOpen.cpp`).

- **Values.** An `open(T)` value is a `!merk.word` in T's open layout. Each open type used has a `merk.type_def` of its own, `open.open(T)`, marked `open`, with T's constructors and every field a word, which lowering lays out by the open rule, so the ordinary construction, deconstruction and functor test lower to open cells, static cells included. No descriptor tables were needed: the runtime derives the layout from the ordinary descriptor, and `CodeGen/open-construct.m` passes compiled cells to the runtime and back to keep the two in step.
- **Arguments.** An open argument is its word. A ground one, a twin's coerced argument or a `closed(U)`, goes through `to_open`, which boxes a `closed(U)`. A free ground argument that a read takes out of a field goes through `from_open`, and fails if the field is not ground. `to_open` and `from_open` of scalars are inline (`OpenScalar`): an enumeration, a narrow integer or a character is shifted past the tag, an int, float, string or `closed(U)` is boxed. Other types go through the walkers.
- **get_structure** derefs X and tests for tag 7. An unbound X is bound to a new cell whose free arguments are new variables, or the goal fails if one of them is ground. A bound X is read: its functor tested, free arguments given their fields, bound ones unified with them. Deconstructions and tests deref X first, since its word may be a bound variable's reference.
- **Inline runtime.** Lowering expands `merk_open_deref`, `merk_open_bind`, `merk_open_new_var`, `merk_open_box`, `merk_open_unbox`, the trail marks and their release inline on the host (`Lowering.cpp`, `LowerOpenCall`), each with the runtime function as its slow path. Bind reads the thread's trail through a stand-in like the heap's (`merk.trail_address`) and calls the runtime only when a mark is live. A new variable and a box are bump allocations; the runtime's own allocations never collect, so the slow paths are not safepoints. Deref is one step inline, all of a variable bound to a value, and the runtime for a longer chain: a loop's back edge had a stack-limit check at every step. The slow paths take and return heap pointers, not integers, since the optimizer, which runs before statepoints are made, merged an integer of a word across an allocation; `Statepoints.cpp` reads a root's bits again at each use that needs its address (`ReadAtUses`).
- **Notes for the collector.** An open word's note is `open(T)`'s `type_info`: a static `merk.type_info` for a ground T, and for a T with type variables one the runtime keeps for each type, built one argument at a time by foreign calls, which are no safepoints (`merk_kept_type_info_begin`). Making it on the heap at each procedure's entry was 46% of the benchmark's instructions, and would be a safepoint itself. A `closed(U)` box's note is `open(closed(U))`'s.
- **Full unification** (`UnifyKind::Unify`) of a ground open type calls `unify_open.<type>(x, y, walk...)`, semidet (`OpenUnifyProc`): it derefs both words, binds an unbound side to the other, and switches on the functor. A scalar field is unified inline, a field of a type with known constructors by that type's procedure, the last by a tail call. Any other field, `closed(U)`, and types with type variables go to the runtime's walker. A notag is its argument (`OpenUnifiedAs`). A comparison that reaches an open type stops the program (`merk_open_compared`).
  - **Cycles:** unification without the occurs check makes cyclic terms, which must still unify in finite time. Along last fields, Brent's method finds a pair of cells met again: the procedure passes on the pair saved at each power of two of steps, and a pair met again is one being unified already, so it succeeds. Other fields go one level deeper with a walk of their own, and past 16384 levels the walker takes the rest. An endless run has either endless depth or an endless loop at one level, so it ends either way.
  - *Rejected: counting cells and handing the rest to the walker after 16384,* as the walker itself does. Past that count the walker remembers every pair, which was 58% of the instructions on a list of 300,000 elements.
- **Trail marks** go only around goals that may bind a variable older than them: a disjunction, an if-then-else's condition or a negation's goal takes a mark only if it names a variable bound before it whose type mentions open types or whose inst has `any` in it (`BindsOlder`). What a goal binds of its own variables is unreachable once it has failed. A semidet if-then-else marks before its condition, releases at the then part, and undoes and releases at the else part; a disjunction undoes before each later branch and releases at the last; a negation undoes and releases on both paths. With `-fopen-types` every commit on the host saves `merk_open_trail_marks()` and releases to it after the solution, whatever the procedure's variables, since a callee's choice point may have marked; inline, that is two loads of the trail when there is nothing to release.
  - *Rejected: a flag on `Body` from the insts before each goal.* Switch detection and cse rebuild conjunctions and disjunctions without copying such a flag, so a disjunction's binding went unundone; code generation knows which variables are bound before a goal anyway, from its values.
- **`closed(T)` values that may be unbound** have two representations. A `closed(T)` variable whose inst has `any` in it before some goal, or one given an open word, holds `closed(T)`'s open word: a box, or a variable's reference. A ground one keeps T's word, at no cost. A parameter whose mode has `any` in it takes the open word (`OpenParameter`). After each atomic goal a ground value of such a variable is boxed, and at calls and at the exit a value is boxed or unboxed to the parameter's representation (`ClosedAs`); unboxing a still unbound one stops the program, which mode analysis rules out. `X = closed(Y)` with X bound unboxes X; as a get_structure, an unbound X is bound to a box of Y, or fails if Y is free. A free `closed(U)` argument of a get_structure takes the field's word, so a hole can be taken out of an open term, passed around and filled elsewhere. An ordinary term holds a `closed(U)` as U's word, which is ground there, and unifies by its own unify entry.
- **Reported at compile time where the type is concrete**, and stopped at run time with a message through a type variable: an open term holding an array, a higher-order value or an existentially typed constructor, at calls of `open`'s predicates and at full unifications (`OpenShapeNotYet`), and a receive by `process` of a message type with open terms in it (`ReportOpenMessages`).
- **Code without open types is unchanged:** 134 programs, the benchmarks and the CodeGen tests without open types, gave the same assembly at -O2 after each step but the collector's, which changed 3 of them by a spill or a reload each.

**Tests.** `Semantics/types/open/`, `Semantics/modes/open/`, `Semantics/modes/impure-barrier.m`, `Semantics/purity/open-from-open.m`, `Semantics/processes/gpu-open.m`; `CodeGen/open-*.m`, each runtime test also run collecting at every allocation, among them `open-dlist.m`, the examples above and a queue that adds at its end, and `open-infer.m`, a type inferencer for a small functional language with let-polymorphism, by unification with the occurs check; `CodeGen/omp-parallel-do-open.m`; and `unittests/Runtime/OpenTest.cpp`. Measurements, "Open terms built through holes" and "Unification of open terms", compare them with E5's C model.

## MLIR dialects

Two new dialects carry Mercury semantics until upstream dialects can take over: `merk` for terms and control, and `mrt` for runtime operations. MLIR has no standard dialect for algebraic data types, determinism or backtracking, so these are ours; everything below them is upstream.

| Level | Dialects | What it represents |
| --- | --- | --- |
| Mercury | `merk` | Procedures with determinism, terms by constructor, switches, disjunction, commits, closures, `type_info` values, parallel loops |
| Runtime | `mrt`, plus `cf`, `scf`, `arith`, `math` | Concrete layout: tagged words, allocation, fields, safepoints, send/receive, exceptions |
| Parallel | `scf.parallel`, `omp` | Formed loops, reductions, OpenMP regions |
| Target | `llvm` | LLVM IR with GC statepoints |

**`merk` types** are Mercury types, not layouts: `!merk.term<"list.list(int)">`, `!merk.closure`, `!merk.typeinfo`, and builtin `i64`, `f64`, `i8` for Mercury's primitive types. Layout is chosen when lowering to `mrt`, so representation work never changes the dialect.

**`merk` operations**

| Operation | Meaning |
| --- | --- |
| `merk.proc` | A procedure: one mode of a predicate or function, with a determinism attribute |
| `merk.construct` | Build a term from a named constructor and its arguments |
| `merk.deconstruct` | Take apart a term whose constructor is known, binding the constructor's arguments |
| `merk.switch` | Branch on a term's constructor; a case of one constructor takes the term apart with `merk.deconstruct` |
| `merk.has_functor` | Test a term's constructor, for `merk.guard` |
| `merk.type_def` | A type's constructors and their arguments' types, from which lowering chooses its layout |
| `merk.call`, `merk.call_closure`, `merk.closure` | First-order calls, higher-order calls, closure construction |
| `merk.receive` | A receive goal: its mailboxes, each with the procedure that selects its messages, and the timeout (`INPROGRESS.md`, Concurrency in merk) |
| `merk.send` | `send/4`: the message, the mailbox, and the message type's type_info, or for a device's send the type's name, whose key its message carries, and how the message travels (`INPROGRESS.md`, Concurrency in merk, step 2) |
| `merk.new_mailbox`, `merk.close_mailbox`, `merk.stop` | A new mailbox, given its messages' type_info; a mailbox closed; a mailbox's owner stopped (`INPROGRESS.md`, Concurrency in merk, step 2 (b)) |
| `merk.monitor`, `merk.demonitor` | A monitor of a mailbox's owner, sending the watcher its function's message when the owner ends, and its removal (step 2 (b)) |
| `merk.spawn` | A new process: the body it runs, a procedure with its captured values or a closure, the place, a stack's size, and a declared kind's name (`INPROGRESS.md`, Concurrency in merk, step 2 (c)) |
| `merk.select` | Internal: a receive goal in lowering, a loop over the runtime's candidates (the host's or a GPU process's) that calls each case's matcher directly; in a GPU process it gives the arms by type and each case's message, for the merk.free pass |
| `merk.ite`, `merk.not`, `merk.disj` | If-then-else, negation, disjunction |
| `merk.succeed`, `merk.fail`, `merk.commit` | Produce a solution, fail, prune remaining solutions |
| `merk.throw`, `merk.try` | Exceptions |
| `merk.par_conj` | Parallel conjunction. OpenMP directives use the `omp` dialect's operations instead of `merk` ones |
| `merk.entry` | Names the program's main procedure, which the runtime calls through `merk_main` |

Defined so far (`Dialect/Merk/IR`): `merk.proc`, `merk.call`, `merk.succeed`, `merk.entry`, `merk.constant` and `merk.foreign_call`, with the type `!merk.string` and the attributes `#merk.determinism<det>` and `#merk.address_spaces<…>` (Lowering and code generation, "Target information" and "What is lowered so far"). For branching, `merk.ite`, `merk.switch`, `merk.not`, `merk.fail` and `merk.yield`, and two that the table does not have:

- `merk.guard %flag` continues if a test succeeded and fails if not; a comparison or a unification of two bound primitive values is an `arith` comparison and a guard, and a test of a term's constructor a `merk.has_functor` and a guard.
- `merk.throw_if %flag, "exception"` throws one of the library's exceptions, such as a division by zero's, until `merk.throw` and terms exist.

For terms (decided 2026-11-04), `!merk.term<"T">`, a value of the type `T` names, which is a type defined by constructors, or a tuple type, written fully qualified with its arguments, as `!merk.term<"list.list(int)">`; `merk.type_def "T" [...]`, one in each module for each such type its procedures use, its own or imported, which lists the type's constructors in their declared order, each a `#merk.constructor<"name"(argument types)>`; and `merk.construct`, `merk.deconstruct`, `merk.has_functor` and `merk.switch`, which name a constructor by `#merk.functor<"name", arity>`, since a type may have two of one name:

```mlir
merk.type_def "list.list(int)" [#merk.constructor<"[]">, #merk.constructor<"[|]"(i64, !merk.term<"list.list(int)">)>]
%l = merk.construct #merk.functor<"[|]", 2>(%h, %t : i64, !merk.term<"list.list(int)">) -> !merk.term<"list.list(int)">
%is = merk.has_functor #merk.functor<"[]", 0> %l : !merk.term<"list.list(int)">
%h2, %t2 = merk.deconstruct #merk.functor<"[|]", 2> %l : !merk.term<"list.list(int)"> -> i64, !merk.term<"list.list(int)">
```

`merk.deconstruct` is not speculatable: another constructor's term has no such arguments. A unification of two terms is a call of the type's unify procedure, `unify.T`, a private `semidet` `merk.proc` that code generation makes the first time a module needs it, in `merk`: it switches on the first term, tests that the second has the same constructor, and compares their arguments, integers and floats by `arith` and terms by their types' unify procedures. These were chosen over three alternatives:

- **Constructors in the type itself**, as parameters of `!merk.term`, would have made each type self-contained, but a recursive type such as `list(int)` names itself among its arguments' types, which an MLIR type can do only as a mutable, identified type, as LLVM's named structs are, and every value's printed type would carry the whole definition. A name and a definition beside the procedures is how LLVM's named structs and CIR's records print too.
- **A layout in the type**, such as tags or a cell size, would make representation work change the dialect, which the rule above forbids: `merk.type_def` lists only what the program says, and lowering chooses the layout.
- **A `merk.unify_test` operation**, expanded by lowering, was the first plan. Lowering would then have to build the recursive comparison in the LLVM dialect itself, with its own recursion, branches and tail calls; as a `merk.proc`, the comparison is lowered by the code that lowers every other procedure, and its recursive call on a list's tail is a `musttail` call. The polymorphic unify of chunk 1's step 4 is then the same procedure taking `type_info`s. The cost is a copy of the procedure in each module that needs it, with internal linkage.

A type with a user-defined equality or comparison has its predicates called by these procedures (Lowering, "User-defined equality and comparison"). Not yet: types with type variables, subtypes, and unifications of terms with `string` or array arguments, which are reported as not yet implemented. Existentially typed constructors are under Lowering, "Existentially typed constructors".

For polymorphic code, the types `!merk.word`, a value of a type variable, and `!merk.type_info`, with `merk.type_info` to make one from a type constructor and its arguments, `merk.type_info_word` to take one out of a cell, `merk.to_word` and `merk.from_word` to convert a value at a call where its callee has a type variable, `merk.type_ctor` for a constructor's descriptor, `merk.unify_word` for a unification by a `type_info`, and `merk.compare_word` for a comparison by one.

For type classes, `!merk.typeclass_info`, a dictionary, and:

- **`merk.instance`,** a symbol at the module's level, with the table of an instance's dispatch procedures, or with none for another module's instance or a class without methods.
- **`merk.typeclass_info`,** a dictionary made from an instance's symbol and its type_infos and premises.
- **`merk.typeclass_info_word`,** a word taken out of one, typed as what is there, a type_info or a superclass's dictionary.
- **`merk.call_method`,** a call of a slot of a dictionary's table.
- **`merk.nondet_call_method`,** such a call of a nondet or multi method, whose region is the rest of the code, as for `merk.nondet_call`.

These stay in the dialect, and do not become loads and indirect calls until lowering, so that a `merk`-level specializer can see which instance a dictionary is.

For arrays, the type `!merk.array<T>` and the library's `array` predicates as operations, until the library can be compiled with type_infos: `merk.array_new` (a size and an initial element, or none for an empty array), `merk.array_size`, `merk.array_get`, `merk.array_set`, `merk.array_fill` (from one index to another), `merk.array_copy`, `merk.array_resize` (with an element for the new places, or none to shrink), `merk.array_from_list` (of a `list.list(T)`'s elements, in order) and `merk.check_index %a[%i], "array.lookup"`, which throws `index_out_of_bounds` with mmc's message, as `index_out_of_bounds("array.lookup: index 4 not in range [0, 3]")`. Those that update an array do it in place and give the same array, since uniqueness checking has made sure its old version is dead; the others allocate. None checks an index itself.

The regions of `merk.ite`, `merk.switch` and `merk.not` have one block each. A region that succeeds ends with `merk.yield`: the condition yields what it binds that the then part uses, as the then part's arguments, and the branches yield the operation's results, the variables that every branch that succeeds binds. A branch can instead end with `merk.fail`, or with `merk.succeed` when the operation is the procedure's last goal. The then part of a condition that cannot succeed, such as a unification mode analysis replaced with `fail`, is only `merk.fail`, so that the variables after the operation are the else part's; it once counted as a branch that succeeds and binds nothing, and they had no values (2026-11-04, found by `utils/codegen-oracle`; `CodeGen/condition-cannot-succeed.m`). Failure goes to the innermost condition's else part or negation, or else out of the procedure, which then can fail. `merk.switch` is on an integer or a term: its `cases` attribute lists each case's integer constants or functors, and with `can_fail` a value that no case has fails. A switch on a string or a float is instead a chain of `merk.ite`s, one for each case, whose condition compares the value with the case's constants, by `merk.string_equal` or by `arith.cmpf oeq` as `==` does, so that `0.0` is `-0.0`'s case; after the last case it fails, or, for a complete switch, the last case is what is left (`CodeGen/switch-strings.m`). Hashing or binary search over the constants is left to switch optimization (Optimizations). Arithmetic is the `arith` dialect's, which `merk` depends on. `merk.foreign_call` with `can_fail` is that of a `semidet` `foreign_proc`, whose first result is `SUCCESS_INDICATOR`.

A deterministic procedure, as code generation makes it:

```mlir
merk.proc private @m.double_all_f1_0(%arg0: !merk.term<"list.list(int)">) -> !merk.term<"list.list(int)"> attributes {determinism = #merk.determinism<det>} {
  %0 = merk.switch %arg0 : !merk.term<"list.list(int)"> -> !merk.term<"list.list(int)"> cases [[#merk.functor<"[]", 0>], [#merk.functor<"[|]", 2>]] {
    %1 = merk.construct #merk.functor<"[]", 0> -> !merk.term<"list.list(int)">
    merk.yield %1 : !merk.term<"list.list(int)">
  }, {
    %1:2 = merk.deconstruct #merk.functor<"[|]", 2> %arg0 : !merk.term<"list.list(int)"> -> i64, !merk.term<"list.list(int)">
    %2 = merk.constant 2 : i64
    %3 = arith.muli %2, %1#0 : i64
    %4 = merk.call @m.double_all_f1_0(%1#1) : (!merk.term<"list.list(int)">) -> !merk.term<"list.list(int)">
    %5 = merk.construct #merk.functor<"[|]", 2>(%3, %4 : i64, !merk.term<"list.list(int)">) -> !merk.term<"list.list(int)">
    merk.yield %5 : !merk.term<"list.list(int)">
  }
  merk.succeed %0 : !merk.term<"list.list(int)">
}
```

In a `nondet` procedure, a call to another `nondet` procedure has generator semantics. The operations after it run once per solution, and `merk.fail` resumes the most recent choice. Verifiers enforce the determinism rules, so a `det` procedure may not contain an unpruned `nondet` call.

**`mrt` operations:** `mrt.alloc` (bump allocation in the process nursery), `mrt.tag` and `mrt.untag`, `mrt.field_load` and `mrt.field_store`, `mrt.safepoint`, `mrt.yield_check`, `mrt.spawn`, `mrt.send`, `mrt.receive` (a suspension point, over the mailboxes of a selector), `mrt.throw`, `mrt.landing`, and `mrt.rtti` (address of a static type descriptor).

Defined so far (`Dialect/Mrt/IR`, 2026-11-04), for terms' cells: `mrt.alloc N`, a cell of N words on the heap, whose fields are undefined until stored; `mrt.tag %cell, T` and `mrt.untag %term, T`, which add a primary tag to a cell's pointer and take a known one off; `mrt.primary_tag %term`, the tag of a term's word, which the list above did not have, for switches and tests; and `mrt.field_load %cell[W] : T` and `mrt.field_store %v, %cell[W] : T`, a field of a word or less in word W. A store is only into a cell just allocated, since terms are immutable once made. Their values are the LLVM dialect's: a cell or a tagged term is an `!llvm.ptr`, a constant's word an `i64`:

```mlir
%cell = mrt.alloc 2
mrt.field_store %h, %cell[0] : i64
mrt.field_store %t, %cell[1] : !llvm.ptr
%l = mrt.tag %cell, 1
```

Three choices were made against alternatives:

- **The LLVM dialect's types**, rather than `mrt` types of its own such as a word and a cell, since `mrt` is where layouts are concrete: an operation's operand is what LLVM will see, and lowering needs no casts between `mrt` values and the LLVM operations around them, such as the `select` of a secondary tag's address.
- **`merk.switch` on a term stays `merk`'s until lowering flattens it into blocks**, where it becomes `llvm.switch`es on `mrt.primary_tag` and on words that `mrt.field_load` reads, as `Dispatch` makes them. Lowering it to nested switches on integers in the regions of `merk` instead would copy a case's body into each tag that reaches it, as when a case lists two constructors of different tags, where blocks share it.
- **A field is untagged, then loaded at its word**, `mrt.untag` then `mrt.field_load`, rather than one operation of a tagged pointer and a word. Each operation then means one thing, and LLVM folds the two `getelementptr`s into one at `-O1` and above, as the design asks.

**Open terms** need no new `merk` type, because `open(T)` is an ordinary Mercury type. They add `merk.open_unify` (full unification, `semidet`), `merk.to_open` and `merk.from_open` to `merk`, and `mrt.new_var`, `mrt.deref`, `mrt.bind` (which trails when a trail is live), `mrt.trail_mark` and `mrt.trail_undo` to `mrt`. Only procedures with `any` variables contain them.

## Lowering and code generation

Lowering fixes the data layout first, then turns each determinism category into plain control flow, then hands LLVM IR and GC metadata to LLVM. The numbered steps below run in this order.

### Target information

Code generation knows the target through `TargetInfo` (`CodeGen/TargetInfo.h`), made from the triple, CPU and features with LLVM's `TargetMachine`, as Flang's frontend makes it. It gives the LLVM data layout; the address spaces it names for allocas, globals and code; each address space's pointer size and alignment; the word, which `int`, `uint` and `float` fill, a generic pointer wide; and the free tag bits of a cell pointer, 3 for 8-byte words.

- **Address spaces of Mercury code.** Besides the data layout's, `TargetInfo` names the target's numbers for the generic address space, which every pointer converts to, and for global, workgroup-shared, constant and per-thread private memory, as target regions will need: all 0 on a CPU; 0, 1, 3, 4 and 5 for AMDGPU and NVPTX; 4, 1, 3, 2 and 0 for SPIR-V, OpenCL's. ClangIR so far records only the default address space.
- **Recorded on the module.** As in ClangIR, the module records its target, so that a module read back from its text lowers as it would have when written, with no command line: `llvm.target_triple`, `llvm.data_layout` and its DLTI form `dlti.dl_spec`, `merk.target_cpu`, `merk.target_features`, `merk.optimization_level` and `merk.address_spaces`. `-fc1` reads a `.mlir` file written by `-emit-merk` or `-emit-mlir` back, and lowers it for the target it records; a module that records none is an error.
- **Each function names its GPU.** On an AMD GPU every function that LLVM IR gets carries `target-cpu` and its GPU's features as Clang gives them (`llvm::AMDGPU::fillAMDGPUFeatureMap`), then `-target-feature`'s, set on the `llvm.func`s before translation (`TranslateToLLVMIR`). The GPU is `-target-cpu`'s or the triple's subarchitecture's (`TargetInfo::gpu`), since the driver gives the latter. OpenMP's lowering copies them to the kernels and outlined functions it makes, and takes the wavefront's size from them (`OpenMPIRBuilder`'s `getGridValue`): without `+wavefrontsize64` it assumes 32 lanes. Until 2026-11-14 the functions had none, so reductions in target regions were right on gfx1030, whose waves are 32 lanes, and wrong on gfx90a, where each wave's upper 32 lanes were counted again (a `parallel do` sum of 100 threes was 492).
- **Not Clang's `TargetInfo`.** ClangIR rebuilds Clang's `TargetInfo` from the module's triple, for C's type sizes and ABI. Mercury needs few of those facts, and calls into C, such as libc's and libm's, pass only words, floats and pointers. `foreign_proc("C")` and `foreign_type` will need C's `long`, `size_t` and struct ABI exactly as Clang has them; `TargetInfo` can then be built on Clang's without changing what the module records.

### What is lowered so far

Code generation (`CodeGen/MLIRGen.cpp`, with the `MLIRGen*.cpp` files beside it for type information, calls, unification, control flow, built-in calls and OpenMP) makes `merk` for procedures of every determinism that have no hidden arguments, and whose values are of primitive types, `io.state`, arrays of values a word wide at most, or types defined by constructors and tuple types without type variables, whose bodies are conjunctions, assignments, constants, tests, constructions and deconstructions of terms, calls and function applications, if-then-elses, disjunctions, switches on integers, characters and constructors, negations and `fail`, or that have a `foreign_proc` for C. A value of type `io.state` is not passed, so `main(!IO)` takes no arguments, and neither is an argument of mode `free >> free`, which carries nothing either way, as with mmc; a closure's entry takes a word for it, as for every argument, and does not pass it on. Such a disjunction, whose determinism determinism analysis records as `det`, `semidet`, `cc_multi` or `cc_nondet`, is an if-then-else whose condition is its first branch and whose else part is the rest, so the last branch's call is a tail call; one with more solutions, which a goal after it may backtrack into, is nondeterministic code (Lowering, "Nondeterministic code"), as are nondet and multi procedures and their calls, and if-then-elses whose condition has more than one solution. Anything else is reported as not yet implemented, at the first such construct of a procedure, and so is a procedure whose clauses mode analysis did not check, such as one with a trace goal's `state` parameter, which has no body to generate; none is left out silently, for its callers to fail to link. Lowering (`CodeGen/Lowering.cpp`) lowers terms to `mrt`, choosing their layouts, and then `merk` and `mrt` to MLIR's LLVM dialect, in one pass over the module, as ClangIR's DirectToLLVM lowers CIR. Then MLIR translates it to LLVM IR, LLVM's pipeline for `-O0` to `-O3` optimizes it, and the `TargetMachine` writes assembly or an object file.

- **Symbols.** A procedure's symbol is its module, then its name, its arity, with an `f` before it for a function, and its mode number, joined by `_`: `hello.main_2_0`, `list.length_f1_0`. Other characters than letters, digits and `_` in a name become `$` and two hex digits, so `int.+` is `int.$2b_f2_0`. A procedure defined and not exported has internal linkage.
- **Entry.** `merk.entry` names the main module's `main/2`; it becomes `merk_main`, a C function that calls it, which the runtime's `main` calls (Runtime system).
- **Constants.** An integer literal, in any base, with `_` and a size suffix, or `0'c`, is a `merk.constant` of its type's width; a float is an `f64`; a character is its code point, an `i32`; a string is a `!merk.string`, with its escapes replaced, and becomes a private constant global of its bytes and a NUL, one for each distinct string in a module. In C a string is `MR_String`, a `char *`, as the reference manual's "C data passing conventions" has it.
- **Foreign code.** A procedure with a `foreign_proc` for C runs its C code instead of its clauses. Mode analysis gives each `foreign_proc` the procedure whose modes its arguments have, and reports one with no such procedure, or two for one procedure, as mmc does. Code generation puts the code in a C function, `merk_foreign_` and the procedure's symbol with `_` doubled, `.` as `_D` and `$` as `_S`, which the procedure calls with `merk.foreign_call`: the function takes the inputs as parameters, as the manual's C types, and returns the only output, or stores several through pointers after the inputs; a variable of a type with no values, such as `io.state`, is an `MR_Word` set to 0. On a polymorphic procedure, a value of a type variable is an `MR_Word` holding its canonical word, and the function's first parameters are its type_infos, `MR_Word TypeInfo_for_T` by the declaration's names, as in mmc; an existential type or a class constraint is still "not yet implemented". The prelude defines the manual's `MR_word_to_float`, `MR_float_to_word` and the same for `int64` and `uint64`. It includes the standard headers that mmc's foreign code sees without including them, which programs written for mmc rely on: `assert.h`, `ctype.h`, `errno.h`, `limits.h`, `stdarg.h`, `stddef.h`, `stdint.h`, `stdio.h`, `stdlib.h`, `string.h` and `time.h`, but not `math.h` or `stdbool.h`, which mmc's does not see (`foreign-language-interface/pragma-foreign-proc/run-standard-headers.m`). It also defines `MR_Bool` with `MR_YES` and `MR_NO`, and `MR_Comparison_Result` with the three `MR_COMPARE_` names. These are the constructors' numbers, since `bool` and `comparison_result` are passed as every enumeration is, as in mmc (`foreign-language-interface/c-data-passing-conventions/run-enumerations.m`). The list macros, such as `MR_list_head`, are not yet implemented: each expands to a `GCC error` pragma, so clang reports "not yet implemented" where it is used. A Merkurius list's layout is not mmc's, and foreign code allocates without collecting (`docs/INPROGRESS.md`). The module records its C code in its `merk.foreign_code` attribute: the C types `MR_Integer`, `MR_Unsigned`, `MR_Float`, `MR_Char`, `MR_String` and `MR_Word`, then the `foreign_decl`s for C that are not `local` of the modules it imports or names in a `foreign_import_module`, then its own `foreign_decl` and `foreign_code` for C, and the functions, with `#line` directives, so that clang reports errors at their lines in the Mercury source. When the module is translated to LLVM IR, `-fc1` writes the code to a temporary file, has `clang`, beside `merkc` or else on the `PATH`, compile it to bitcode for the module's target and optimization level, links it into the module and makes the functions internal, so LLVM's inliner can put the C code into its procedure. A module without foreign code does not need clang. The C function of a `foreign_proc` of a procedure that can fail has `MR_bool SUCCESS_INDICATOR`, set to `MR_TRUE` first, returns it as C's `int`, 32 bits on the targets so far, and stores every output through a pointer; its `merk.foreign_call` has `can_fail`. An imported module's shared `foreign_decl`s are what mmc's header of the module, its `.mh` file, gives the modules that import it; a `local` one stays the module's own (`adding-foreign-declarations/run-shared-with-importers.m`, `CodeGen/foreign-decl-local.m`). A mode with neither clauses nor a `foreign_proc`, of a predicate whose other mode has a `foreign_proc`, is inferred `failure` and its code fails, as in mmc (see the register). Clauses and a `foreign_proc` of a predicate with several modes make it impure, unless it is promised pure or `promise_equivalent_clauses`.
- **Pragmas** (reference manual, "Pragmas"; `check-pragmas.cpp`, after mode analysis). `obsolete` and `type_spec` name a predicate or function of the module, and `obsolete_proc` and the mode form of `type_spec` one of its modes, which mode analysis matches as it matches a `foreign_proc`'s. A `type_spec` substitution gives only the declaration's type variables a type, each one type, which may not mention the variables replaced; a new variable on the right is accepted, as in mmc. The specialization itself is a hint that merkc does without (Optimization, "Specialization is automatic"). A call or function application of an obsolete predicate, function or procedure, the module's or an imported one's, and a closure made from its name, is warned of with the replacements the pragma suggests, except in a predicate that is obsolete itself, as in mmc (`Semantics/pragmas/`). Until 2026-11-24 these pragmas were parsed and ignored. The pragmas that name a predicate by name and arity only, such as `inline`, are checked with purity.
- **Implementation-dependent extensions** (reference manual, "Implementation-dependent extensions"; `check-pragmas.cpp`). The tabling pragmas, `memo`, `loop_check` and `minimal_model`, and `fact_table` are checked as mmc checks them, and then reported as not yet implemented. A tabling pragma names a predicate or function of the module, or a mode it has, which mode analysis matches; at most one names each procedure; none names a procedure with unique modes; a `specified` attribute gives one method per argument, `output` exactly for the outputs; `fast_loose` and `specified` are not both given; and `minimal_model` names only procedures declared `nondet` or `multi`. A fact table's arguments are `int`, `float` or `string`. mmc reports a unique mode, a `minimal_model` procedure that cannot succeed twice, and a fact table's argument type at the declaration, so merkc does too, with a note at the pragma. A predicate's fact table counts as its clauses. Of the termination pragmas, a predicate may have one kind only, as in mmc (see the register); there is no termination analysis, so they change nothing. A `require_feature_set` may ask for `concurrency`, `double_prec_float` and `strict_sequential`, which merkc's one build has. `single_prec_float` and `conservative_gc` are errors, since merkc's floats are double precision and its collector is precise. `memo`, `trailing` and `parallel_conj` are not yet implemented. The two pairs that the manual says conflict are errors. The C trailing interface, `MR_trail_value` and the rest, is in the foreign prelude with its types, and each macro reports trailing as not yet implemented where it is used (`CodeGen/foreign-trailing.m`). mmc's installed grade, hlc.gc, has neither trailing nor minimal model tabling, so these are tested against merkc only (`Semantics/pragmas/not-in-mmc-grade.m`). Until 2026-11-24 all these pragmas were parsed and ignored, so a `memo` function ran unmemoized and a `loop_check` predicate looped.
- **Foreign checking** (`Semantics/check-foreign.cpp`, after determinism analysis) reports what the manual forbids of the chapter's pragmas, with mmc's errors at mmc's lines. A `foreign_proc` or a `foreign_export` may not be `multi` or `nondet`, and an `erroneous` `foreign_proc` may not be `will_not_throw_exception`. A `foreign_type` needs a `:- type` of its type, abstract or a discriminated union, no more visible than itself, neither a subtype nor a subtype's supertype. A `foreign_enum` is for an enumeration the module defines, at most once for each language, and gives each constructor a value of its own. A `foreign_export_enum` is for an enumeration and gives distinct names. Mode analysis matches each `foreign_export` to its procedure. A pragma that passes these checks and is not yet implemented is reported as such: `foreign_export`, `foreign_enum`, `foreign_export_enum`, a `foreign_type` of a discriminated union type, and a `foreign_import_module` of a module that has `foreign_export`s or is not loaded. These are reported only when no pragma is in error, so that the error shows first. Not yet: values of foreign types (code generation reports them), and the pragmas above (`test/Conformance/foreign-language-interface`).
- **Branches.** Lowering makes each `merk.ite`, `merk.switch` and `merk.not` blocks of the procedure, outermost first: a guard is a conditional branch to the next goal or to where failure goes, a switch is `llvm.switch`, a yield is a branch to the block after the operation, whose arguments are its results, and a block that only succeeds is copied into the branches that go to it, so that a call before it is in tail position. Failure at the top of a procedure that can fail returns false; in a `det` one it cannot happen, and is `unreachable`. Blocks that no branch reaches, such as the else part of a condition that cannot fail, are then erased, since the conversion of the `arith` dialect to LLVM skips them and would leave their operations behind (`CodeGen/unreachable-branch.m`).
- **Calling convention.** A procedure that can fail, `semidet` or `failure`, returns its success flag, alone as an `i1` or first in a struct with its outputs; one that fails leaves its outputs undefined. A call of one is a test of the flag. A call whose results are the procedure's own, of a procedure that can fail as the caller can or cannot, is `musttail`: with `tailcc`, LLVM requires only that the return types match, so a procedure's last call does not grow the stack, across modules too. A back end returns a result that needs more registers than its convention has in memory itself, through a hidden pointer, and then cannot make a `musttail` call of the procedure (x86-64 aborts with "failed to perform tail call elimination"). So a procedure whose outputs, after its flag, need more registers than the target returns results in (`TargetInfo::Results`: on x86-64 three words and two floats, as `RetCC_X86_64_C` has them; on AArch64 eight of each; on AMDGPU sixteen words, floats among them; elsewhere two of each) returns them in memory itself: it takes a pointer to a struct of its outputs before its inputs, stores them there, and returns only its flag. A tail call passes on the pointer it was given, since the callee's outputs are the caller's; any other call gives a slot of its own, where a foreign call's slots go, and loads the outputs after the call. Whether a procedure does is a matter of its signature and the target alone, so modules agree on it. `CodeGen/results-in-memory.m` checks it on x86-64 and AArch64 and runs loops of ten million tail calls. LLVM's tail recursion elimination turns a procedure whose recursive calls' results are combined after them, as `2 * f(N - 1)`, into a loop with an accumulator, and so rewrites each of its returns to combine the accumulator, or to select a return value; a return after a `musttail` call must stay next to it, so this tree's `TailRecursionElimination.cpp` keeps such recursive calls, in a function with such a return, instead of rewriting it, which `-O2` failed on with "failed to perform tail call elimination on a call site marked musttail" (2026-11-04; `llvm/test/Transforms/TailCallElim/musttail-other-returns.ll` and `CodeGen/musttail-accumulator.m`). No upstream report of it was found; the fix is one to send upstream.
- **Arithmetic.** The functions and comparisons of `int`, `uint`, the sized integer modules and `float` are built into code generation as `arith` operations, which MLIR's `ArithToLLVM` lowers; `float`'s others are called, and the integer modules' others, such as `int.pow`, are not yet implemented. The reverse modes of the integer modules' `+`, `-` and `xor`, `X + Y = R` with `X` or `Y` the output, are built in too, wrapping as the others, since a unification of two applications, `A + B = C + D`, calls the second with its result bound when an argument of it is computed after it, as in mmc (`CodeGen/reverse-modes.m`). As in mmc's programs: integers wrap; `//`, `rem`, `div`, `mod` and `float./` throw `domain_error("int.'//': division by zero")` and the like for a zero divisor; `<<` and `>>` throw for an amount outside 0 to the width; `abs` of the least integer throws; `div` and `mod` round toward minus infinity; `-X` of a float is `0.0 - X`. The least integer by -1 gives itself and 0, as mmc folds it, though mmc's programs die of SIGFPE (the register, "The quotient of the least integer by -1"). A conversion between integer types keeps the low bits, and extends by the sign of a signed source. A sized module's `from_int` fails, and its `det_from_int` throws mmc's "Software Error: function `int8.det_from_int'/1: cannot convert int to int8", for an int outside the type's range: one that converting the narrow value back does not give again, extended by the type's sign, or for `uint64` and `uint` a negative one (`CodeGen/from-int.m`). `X = X` succeeds even for a NaN, as with mmc; otherwise float equality is IEEE's. The functions of `math` and of the sized floats' math modules, `math_float32` and the others, called directly, are built in too, as `math` operations after the library's domain check, a `merk.throw_if` of the `domain_error("math.ln")` its C throws, so that MLIR's passes can see them (`docs/INPROGRESS.md`, Math on the GPU); a 16-bit type computes in `f32`, its `fma` in `f64`, and rounds once. Lowering makes them LLVM's intrinsics on the host, and on an AMDGPU device intrinsics for `sqrt`, `floor`, `ceil`, `trunc` and `fma` and calls of libm's functions, `tanhf` and so on, for the rest, which LLVM libc resolves, as the library's C did (`CodeGen/math-operations.m`, `openmp/target/run-math.mt`). A closure of a math function is a wrapper, `merk.builtin.math.ln_f1_0$closure0`, holding the same operations; only `have_fma` calls the library, and the math modules define nothing else (2026-12-17), so `libmerkstd` has no dead math code.
- **Polymorphism.** A procedure takes a `!merk.type_info` first for each type variable of its signature, and a value of a type variable is a `!merk.word`. A call passes what polymorphism analysis says: the caller's own, or `merk.type_info`, which lowers to a static value when its arguments are and otherwise to a new cell. An argument at a callee's type variable goes through `merk.to_word`, and an output through `merk.from_word`: a narrow integer is zero-extended and a float keeps its bits, as in a field. A value with no bits, such as `io.state`, is the word 0, and an output of it is dropped. A term has one layout for all its type's instances, so `list(int)` is passed as `list(T)` through its word: `merk.to_word`, then `merk.from_word`. An array's layout depends on its elements' type, narrow or a word each, which its header records, so `array(uint8)` is passed as `array(T)` as it is: polymorphic code reads and writes an element by the header's width, as a word zero-extended from a narrow one, and makes an array as wide as the type_info of what its type variable stands for says (Lowering, "Arrays"). `list(T)` has its own `merk.type_def`, whose field of a type variable is a `!merk.word`, which is why a field must be a whole word however it was stored. A unification at a type variable is `merk.unify_word`: it loads the descriptor from the `type_info`, by its tag, and calls the descriptor's unify entry, a generated procedure taking the `type_info` and two words, which takes the arguments' `type_info`s out of it and calls `unify.T` for the most general instance, whose `type_info`s come first. A unification at a known type calls the monomorphic `unify.T` as before. An array's elements are compared the same way, by `unify.array`, whose loop is a tail call, and strings by `merk.string_equal`. A descriptor's table goes with the type wherever the descriptor does. A comparison has the same shape, with `merk.compare_word`, `compare.T`, `compare.array` and `merk.string_compare` ("Type descriptors"). A descriptor's entries are not compiled for a device, so `merk.unify_word` and `merk.compare_word` are errors there, though a comparison at a known type is not.
- **Existentially typed procedures.** A procedure's first results are the type_infos of its quantified variables that no existential constraint has, then a `!merk.typeclass_info` for each existential constraint, as polymorphism analysis lists them; its other outputs follow. A clause has the type it chose, where the declaration and so every caller have a type variable, so its procedure takes its types from the declaration, and at the end of the body its outputs become words, and a dummy one a zero word.
  - **What goals give** are kept in `values_` under variable numbers beyond the body's. An if-then-else or a switch then treats them as it does a variable: a branch's own stay its own, as the types they describe do, and if the other branches cannot succeed they leave with the branch. Keeping them in a map of their own would have needed the same branch logic again.
  - **At the end of a body,** the clauses give the same types, but one that cannot succeed there may have had its goals in a branch left behind, so the first clause whose values all exist gives them.
  - **Tests and comparisons** of a type containing a given type have no procedure of their own, as `list(E)` has no variable for one to take: they use `merk.unify_word` and `merk.compare_word` with the type_info the goal passes.
  - **A call that never succeeds,** erroneous or failure, ends its branch with `merk.fail`, which is never reached after an erroneous one, so that the branch need not bind what others bind.
  - **Not yet:** `foreign_proc`s and instance methods with existential types, the second being what polymorphism analysis leaves out; and a do loop using a value whose type a goal gave, as its predicate's signature would need a type variable for that type ("this procedure's type_infos"). A do loop inside an existentially typed procedure, using only other values, works.
  - **Rejected.** Hidden outputs last: nothing depends on the order, but polymorphism analysis's list, and mmc, have them first. Choosing one clause's results by position: a clause whose arm fails has none to use at the end.
- **Existentially typed constructors.** A constructor's cell has, before its arguments, a `!merk.type_info` for each of its existentially quantified type variables that no constraint has, then a `!merk.typeclass_info` for each of its constraints, in polymorphism analysis's order, which is mmc's: mmc's generated C for `box ---> some [T] box(T) => sh(T)` has the typeclass_info in field 0 and the value in field 1. `merk.type_def`'s `#merk.constructor<"box"(!merk.typeclass_info, !merk.word) hidden 1>` says how many fields are hidden, and the functor keeps its Mercury arity: `merk.construct` and `merk.deconstruct` take or give the hidden fields' values first, and lowering finds the functor by its arity without them. An argument of an existential type is a `!merk.word`; one whose type has one, such as `list(T)`, is the term of that type with the variable, and a construction or deconstruction coerces its values to and from those types through their words. A construction stores what polymorphism analysis passes, and a deconstruction gives what it gets to the goals after it, as a call's outputs are given, unless nothing uses its arguments. In code generation's types, a constructor's existential variables are numbered past every variable of the type it is in, from `kCellExistential`, so that a term of an existentially typed constructor inside another's, as `nest ---> some [B] nest(tagged(B))`, keeps their variables apart; the cost is type_def names such as `list.list(T536870913)`.
- **User-defined equality and comparison** (reference manual, "User-defined equality and comparison"). A type's `unify.T` procedure calls its equality predicate, or, with only a comparison, the comparison and a test for `(=)`, as the manual's generated `set_equals` does; its `compare.T` calls the comparison predicate, or, with only an equality, is `merk.throw_if` with the type's `type_info`, which throws `` software_error("call to compare/3 for non-canonical type `M.set(int)'") ``, the runtime writing the type's name from the `type_info` (`merk_library_error_typed`). The predicate is called at the procedure its modes make `in`, binding its signature's type variables against the type's, so a predicate as general as `pred(T, T)` gets `T`'s `type_info`; a `nondet` one, which mmc accepts, is committed to. Since these procedures are the type's descriptor entries, a unification or comparison through a type variable calls the predicates too. The descriptor is marked `kUserEquality` (`runtime/descriptor.h`): the runtime's walkers that compare values themselves, the unification of open terms and `closed(T)`'s ground equality, cannot call a `tailcc` entry, and stop with "not supported yet" at such a type rather than compare its representation. The checks are the type checker's (the predicates' module, signature and purity, and a type of one value) and determinism analysis's: a deconstruction or switch that cannot fail is `cc_multi`, and one that can is an error, as in mmc. The comparison predicate's procedure that gives the result and takes the values in must be `det` or `erroneous`, since `compare/3` is `det`: one declared to fail or to have more solutions is reported at the type's definition, as mmc reports its generated `__Compare__`'s determinism (`test/Semantics/determinism/comparison-determinism.m`; before 2026-11-24 it was accepted and committed to its first solution, and a `failure` one crashed).
  - **Unify and compare.** `unify.T` fails if the two terms' existential types differ, by `merk.compare_type_info`, and then unifies the arguments with the first term's type_infos. `compare.T` compares, before each argument's value, the types of the existential variables it has that no argument before it has, so `tagged(1, 2)` is less than `tagged(2, 'c')`, though `int` is greater than `character`, as mmc's `typed_compare` does for an argument (`CodeGen/existential-constructors.m`). `merk.compare_type_info` calls the runtime's `merk_compare_type_infos`, which orders types as mmc does, found by experiment: by their constructors' modules, then names, then arities, then their arguments in order, a primitive type's module being `builtin` and a tuple's name `tuple`, so `'x' < 1.0 < 1 < 1i8 < "a" < {1, 2} < 1u < [1]`, `aa(1) < bb`, and `{"z", "z"} < {1, 2, 3}`. The runtime is the host's, so `merk.compare_type_info` is an error on a device, as dispatch on a type class is.
  - **A constrained variable's type_info** is in the typeclass_info of the first constraint that has it as an argument, after its method table and its superclasses' typeclass_infos; one only inside a constraint's argument's type is "not yet implemented".
  - **Rejected.** Hidden fields after the arguments: the order is free, but mmc's cells and polymorphism analysis's lists have them first. A functor arity counting the hidden fields: the switches, `merk.has_functor` and the descriptor would each need the Mercury arity back. The constructor's own numbers for its existential variables, as mode analysis's constructor table keeps them: they clash with the variables of a type such as `t(V1)`, where `some [E] f(A, E)` would have `V1` for both. Comparing all the existential types before the first argument, which was the first version: mmc compares an argument before it first.
- **Type classes.** A procedure's hidden arguments are its type_infos, then a `!merk.typeclass_info` for each constraint; an instance's method takes the instance's first, then the method's own. The first dictionary of a method call is its class's, and chooses the procedure.
  - **A dictionary's layout.** Word 0 is the instance's method table; then the superclasses' dictionaries; then the type_infos of the class's types; then the type_infos of the instance's type variables its constraints do not have; then its constraints' dictionaries. The places of superclasses and types do not depend on the instance, which is what lets polymorphic code find them. A dictionary whose arguments are all static is a static global, like a type_info; any other is a new cell.
  - **A table's slots.** Word 0 is the shape of the instance's dictionaries, how many superclasses, type_infos and constraints they hold, for the message copy and the collector. Then one slot for each mode of each method of the class, in declaration order. Each slot holds a dispatch procedure for that instance, which takes the dictionary, the method's own hidden arguments and the arguments as the class declares them, takes the instance's hidden arguments out of the dictionary, converts words to the instance's representations, and calls the instance's method procedure. The call through a table keeps tail calls: 3,000,000 iterations through a method run in constant stack, while mmc's `hlc.gc` overflows its stack on the same program. A nondet or multi method's dispatch procedure is nondet or multi, and passes its continuation on to the instance's procedure; a call through the table is `merk.nondet_call_method`, whose region is the rest of the code, which outlining makes a semidet `merk.call_method` whose last inputs are a continuation and its environment, as for a closure (`CodeGen/nondet-methods.m`).
  - **Known instances.** A method call at an instance the caller knows, whose body this module has, calls the method's procedure directly, with the instance's hidden arguments as values, and makes no dictionary for it. An imported instance still goes through its table, since its method procedures are private to its module.
  - **OpenMP.** A parallel loop's body procedure is given the procedure's own hidden arguments. On a device, a known instance's method without premises needs no dictionary, and runs (`omp-typeclass-gpu.test`); making a dictionary or dispatching through one in a procedure the device compiles is an error, as there are no tables there, and so is a target region in a procedure with hidden arguments, or passing a dictionary into a region: nothing maps one yet. On the device the tables are empty, so that the filter that removes host procedures is not stopped by their symbols.
  - **Rejected.** Having the table hold instance procedures themselves, each taking the dictionary and finding its hidden arguments there: a direct call of a known instance would then have to make a dictionary, which a device cannot, and the method's arguments would be words in every call, so a float would leave its register even when the instance is known. A dispatch procedure gives the indirect path that cost alone. Leaving the direct calls to LLVM: gcc did not devirtualize even a constant closure in the side measurement below, and our compiler knows dictionaries as values, without having to recover them from loads.
- **Try goals** (reference manual, "Exception handling"). Desugaring expands a `try` goal as mmc does before its mode analysis, which an HLDS dump shows (`--dump-hlds`), so that every pass checks it as the goals it is made of:

  ```
  exception.magic_exception_result(Result),
  ( Result = succeeded(V), V = {},
    ( if Goal then Then else Else )        % Goal, Then without an else part
  ; Result = exception(Univ),
    ( if exc_univ_to_type(Univ, X1), X1 = Pattern1 then Catch1
      else if ...
      else Any = exc_univ_value(Univ), CatchAny   % or rethrow(Result)
    )
  )
  ```

  inside a `Try` scope, whose variables are the result and each `io(!S)`'s state before and after the goal, with the goal in a `TryGoal` scope, whose variables are the io states it may use. `magic_exception_result` is `cc_multi`, as mmc's is (`library/exception.m` declares it and the two helpers, as mmc's interface does), so the try goal is `cc_multi`; a goal that can fail without an else part, or a `nondet` one, is the error mmc gives, at the try goal, about the call of `magic_exception_result` in a context that requires all solutions. The goal's bindings reach the goals after the try where every catch binds them or cannot succeed, as in mmc (see the register), and the catches start from the io state before the goal. Mode analysis shares the io states in a goal without an `io` parameter, so that I/O there is a mode error ("If no io parameter exists, GOAL may not perform I/O"), as mmc's lambda expression of the goal captures them. Desugaring records the names it makes in `exception`, which name resolution finds and the front end loads whether or not the module imports `exception`, as mmc does.

  Code generation makes the goal a closure, as for a lambda expression (`OutlineClosure`), which gives a tuple of the variables the goal binds that the goals after it use, and the io state after it. A call of `exception.try` or `try_io`, in the mode of the goal's determinism, replaces `magic_exception_result`, and a `merk.switch` on its result runs the catches, with `Result` as their input; the then part, with the tuple's values; and, for a goal that can fail, the else part. The succeeded case of a goal that cannot succeed fails, so the catches alone bind what comes after (`test/CodeGen/try-goals.m`). Rejected: checking the try goal natively in each pass, as the goal's outputs depend on modes and the synthetic call needs goal numbers; and making the closure before mode analysis, which would hide the then part's dependence on the goal's bindings. A try goal on a GPU calls `exception.try`, which the device library does not have, and is reported so.
- **Closures.** A closure is a `!merk.closure`, which has no type parameters and lowers to a pointer to a cell: its entry's code address, the address of a static layout that says what it captured (null on a device), and those values, a word each. `merk.closure @entry(...)` makes one, `merk.closure_word` reads a captured word, and `merk.call_closure` calls one: it passes the closure and then a word for each input, and gets back a word for each output, with a semidet call's success flag first as a semidet procedure returns it. `test/CodeGen/closures.m`, `closure-tail-calls.m` and `closure-values.m` check them against mmc's output.
  - **A word for every argument,** a type with no values too: an `io.state` is word 0. A polymorphic caller of `pred(T)` does not know whether `T` is `io`, so a dummy argument cannot be left out of the call as a first-order call leaves it out. `!merk.closure` has no type parameters, as the call's argument types say what the closure takes and the words do not depend on them.
  - **Entries.** One entry for each procedure and number of captured values, `<symbol>$closure<N>`, private, shared by every closure of that procedure with that many captured. It takes the closure and the other inputs as words, reads the captured words, converts each word to the procedure's representation, calls the procedure, and gives back words.
  - **Lambda expressions** are procedures of their own, `<symbol>$lambda<k>`. They take the values they capture, in their own representations: the type_infos of the enclosing body, by type variable, then its typeclass_infos, then the values goals gave, then the variables bound before the expression that its body uses, each in order of its number. Then they take their inputs. They give a word for each output, so that a closure call as their last goal is a tail call. The entry calls the procedure like any other. A word copy's body has the same lambda expressions as the procedure's, and uses the procedure's procedures for them.
  - **Closures of named procedures** capture what a call would pass, the type_infos and typeclass_infos polymorphism analysis gives the call, and then the curried arguments. A closure of a procedure built into code generation, such as `int.+`, has an entry `merk.builtin.<symbol>$closure<N>` whose body is code generation's for a call. The closure captures a polymorphic one's type_infos first, as for any closure, and its entry's body takes them from it, so that `unify(1)` and `(@<)` unify and compare by them (`CodeGen/builtin-closures.m`).
  - **Word copies.** `musttail` requires the caller's and the callee's return types to be the same, but an entry and a lambda's procedure return words, and the procedure they call returns its outputs typed: an `f64`, a `ptr`, nothing for `io`. So a procedure of this module that an entry or a lambda calls last, or that a word copy calls last, also gets a copy, `<symbol>$words`, with the same inputs and each output a word, `io`'s as word 0; its body is the procedure's, and calls those last from there go to copies as well. Every loop through closures within a module then runs in constant stack, whatever its types. The words of outputs of types with no values go through the branches of a word body with the others, as a zero word in a branch that has none. A nondet or multi procedure's copy is nondet or multi too, and in a body that gives words, `merk.each`'s continuation takes the body's outputs as words, so that a call in a disjunction's branch or a soft cut's then or else part that gives them on unchanged passes its continuation on, through the continuation, which only gives them as the body's solution (`CodeGen/nondet-word-copies.m`). A call in a commit's generator or a soft cut's condition calls no copy, as its solutions go to the code after it, not to the body's continuation.
  - **Lowering's tail calls.** A call whose results reach the procedure's `merk.succeed` only through `merk.to_word` and `merk.from_word` of them, each to the type the procedure returns at that position, with no other use, is still a call in tail position: the conversions lower to nothing or cancel, and are erased with the call. A block that only converts and succeeds is copied into the branches that go to it, as one that only succeeds is. Code generation folds a word converted to a value and straight back.
  - **Higher-order type_infos.** The type constructor is `pred/N` or `func/N`, where `N` counts a function's result too, of variable arity as tuples are. Its descriptor has the kind `closure`, no module and the name `pred` or `func`. Its unification and comparison procedures call the runtime's `merk_higher_order_called`, which writes mmc's message, "Merkurius runtime: called unify/2 for \`pred' type" or "called compare/3 ...", \`pred' for a function's closure too, and exits with status 1. A comparison at a closure type goes through the same procedure, with the type's type_info (register, "Comparing terms that hold closures"). `io.write` writes `'<<predicate>>'` or `'<<function>>'`, as mmc does.
  - **OpenMP.** Making or calling a closure in a procedure the device compiles is an error, as a device does no run-time dispatch. It is checked before `omp-function-filtering`, which removes an entry, as a host procedure, and leaves its closure a poison value. Higher-order specialization will make such calls direct, and needs a typed procedure for each lambda expression to call.
  - **Nondet and multi closures.** A nondet or multi lambda expression's procedure is nondet or multi, as is the entry of a closure of a nondet or multi procedure, which calls it with `merk.nondet_call` and gives each solution in words. A higher-order call of such a closure is `merk.nondet_call_closure`, whose region is the rest of the code, as for `merk.nondet_call`; outlining makes it a semidet `merk.call_closure` whose last inputs are a continuation and its environment, and makes the entry, as every nondet procedure, take them. An entry passes its continuation on as a tail call, as its procedure gives words: a lambda expression's procedure, or the word copy of a procedure of this module; one of an imported procedure, which gives typed outputs, converts them in a continuation of its own.
  - **Not yet:** closures of methods; a closure of an imported procedure calls its typed procedure, so a loop through another module's closures grows the stack; `io.write_list` to a stream; `int.fold_up` and the library's other higher-order predicates (step 6).
  - **Rejected.** *An entry for each `merk.closure` operation*: simplest to make, but the same entry again for each closure of a procedure. *A lambda expression's procedure as its own entry*, taking the closure and words and reading what it captured from the cell: no wrapper, and its last closure call a tail call for free, but a second way of making procedures, with its own reading of hidden arguments and results in memory, and no typed procedure for higher-order specialization or a device to call directly; with entries shared, LLVM inlines the lambda's procedure into its one entry at -O2 anyway. *Tail calls only where the representations agree*, ints, enums and words: the smallest change, but a loop through a float, a string, a cell or `io` would grow the stack a frame per round. *Every procedure returning words*: uniform, but every float result would go through an integer register, `io` would take a register in every call, and results in memory would change for all code. *`!merk.closure<…>` with the closure's argument types*: the cell and the call do not depend on them, and polymorphic code would have to convert between closure types.
- **Field accesses.** A call of a field's function or its update function, which no module defines, is the unifications the manual defines it by ("Field access functions are implemented directly as unifications", "Field selection"): `merk.deconstruct` of the term by the field's constructor, after `merk.has_functor` and `merk.guard` when the type has other constructors, and for an update `merk.construct` of the constructor again with the new value in the field's place (`CodeGen/field-access.m`, of another module's types `CodeGen/field-imports.m`). With the result bound too, as in `X ^ f = Y ^ f`, where mode analysis gives the access the mode `(in, in)`, it is a test: the field, or the updated term, must equal the result (`Equal`, as a test unification; added 2026-11-16).
- **Implementation-defined literals** (reference manual, "Implementation-defined literals") are constants, as mmc gives them: `$file`, the source's path as the compiler was given it; `$line`; `$module`, the module's name; and `$pred`, as ``predicate `m.p'/2`` or ``function `m.f'/1``, a function's arity without its result, and within a lambda the clause's own (`CodeGen/implementation-literals.m`; added 2026-11-16). `$grade` names one of mmc's grades, which Merkurius has no equivalent of, and is not yet implemented. An update may change the type of a type parameter only its field has (the register, "Type-changing field updates"), and the new value goes in the cell as the other fields stay, since none of them has that parameter (`CodeGen/field-retype.m`).
- **Arrays.** The library's `array` predicates and functions that make, read and update an array, which need no type_info, are built into code generation as `merk`'s array operations: `init`, `make_empty_array`, `size`, `max`, `min`, `bounds`, `in_bounds`, `is_empty`, `lookup`, `elem`, `semidet_lookup`, `set`, `'elem :='`, `semidet_set`, `slow_set`, `semidet_slow_set`, `swap`, `fill`, `fill_range`, `copy`, `resize`, `shrink`, `array` and `from_list`, and the `unsafe_` ones, which check nothing. `generate`, `generate_foldl`, `generate_foldl2`, `foldl` to `foldl5`, `foldr` to `foldr5`, `map`, `to_list`, `sort`, `append`, `binary_search` and `approx_binary_search` are `array.m`'s, in Mercury over these, compiled into `libmerkstd`, which compiles the sound stub, as calls are numbered by its modes; a module checked with `-fmmc-uniqueness`, whose numbers are `array.m`'s, reports their calls as not yet implemented (`CodeGen/array-folds.m`, `array-sort-search.m`). `sort` is a bottom-up merge sort between the array and one copy, as fast as mmc's on a million ints; the searches take mmc's middle, so that among duplicates they find the copy mmc's do. The others, such as `map_foldl`, `fetch_items` and `from_reverse_list`, are not yet implemented. They check as mmc's library does, with its messages: an index out of range is `index_out_of_bounds("array.set: index 9 not in range [0, 1]")` (`array.lookup` for `elem`, `first argument of array.swap`, `second argument of fill_range`), and a bad size or range is a software error, `Software Error: predicate `array.init'/3: Unexpected: negative size`, `array.fill_range'/5`'s "empty range" when the first index is past the last (checked before either index), `array.resize'/4`'s "cannot resize to a negative size", and `array.shrink'/3`'s "cannot shrink to a larger size" and "cannot shrink to a negative size". An index is checked as an unsigned comparison with the size, so a negative one fails too. An array is a pointer to its header and its elements (Type representation): the header's low 56 bits are the size, and its top byte the elements' width, 0 for a word each, which every type has but those below, so that a word array's header is its size; 1, 2 or 3 for 1, 2 or 4 bytes each, for `int8` and `uint8`, `int16` and `uint16`, and `int32`, `uint32`, `char` and types of constants only. These are as C holds them, so a `uint8` image is `uint8_t` cells, and only the width is recorded, not the signedness: as a word, in polymorphic code, a narrow element is zero-extended, as a narrow integer always is, and the element's type says how to read it. `merk.array_size` masks the header. `merk.array_get` and `merk.array_set` of a known element type lower to a load or store after the header, of a word, an element converted to its word (a float's bits, a pointer's address), or of the element's own width. Of a type variable's, or of another module's abstract type's, whose layout lowering does not see, they call `merk.array_load` and `merk.array_store`, functions lowering adds to the module, always inlined, which branch on the header's width (`Dialect/Merk/arrays.mlir`, `CodeGen/narrow-arrays.m`). A mailbox is the exception: its type is abstract outside `process`, but it is always that module's cell, a word, so an array of mailboxes, as a GPU process's peers, is read and written in place; through the polymorphic path, the frames of a Monte Carlo place's procedures kept room for the branch that boxes records, and its stack went over a GPU process's 1536 bytes (`CodeGen/process-mailbox-arrays.m`). The rule that gives a type its width is the descriptors' kinds' (`ArrayWidthOfKind`), so that a polymorphic array and a monomorphic one of the same type agree: a notag of an `int8` is a word, as its descriptor is a notag's. The others lower to the runtime's `merk_array_new`, `merk_array_copy`, `merk_array_resize`, `merk_array_fill` and `merk_array_from_list`, the first and last with the width, a constant, or for a type variable's elements their `_typed` forms, which take its type_info, as `merk.array_new` and `merk.array_from_list` do (`width of %ti`), and find the width from it, which allocate on the heap, as `mrt.alloc` does (The heap, below). They allocate in the runtime rather than in the generated code because they fill or copy many elements, a loop that is the runtime's either way. `merk_array_from_list` counts the list's cells, then stores their heads' words, in the array's width, following the tails while a word's primary tag is that of `[|]`, which lowering passes from the list's layout (`CodeGen/array-from-list.m`). *Arrays of flat records* (step 2a, 2026-11-12; docs/INPROGRESS.md, Flat records) have width code 4, and a second header word, the record's bytes, C's `sizeof`; the records start at word 2, each as C lays it out, its padding zeros, so that equal records have equal bytes. The size stays in word 0, and the whole array's words follow from the two words, which the collector, the copies and the maps read (`ArrayWords`); the collector and a copy move it as one block and scan nothing in it. Monomorphic code loads and stores a record in place, at word 2 plus the index times its bytes, so a loop that reads one field reads it alone; making, filling and resizing pass the record's bytes by pointer to `merk_array_new_bytes`, `merk_array_fill_bytes` and `merk_array_resize_bytes`, and `from_list`, whose elements are cells, its type_info. In polymorphic code, `merk.array_get`, `array_set`, `array_fill` and `array_resize` carry the element's type_info (`of %ti`): a get of an array of code 4 polls the collector and boxes the record by the runtime (`merk_array_load_record`, `runtime/record.h`), and a set unboxes it (`merk_array_store_record`), which allocates nothing; other codes branch as before. `io.write` boxes each record, and the encoder sends the records' bytes, which the decoder checks: each character a code point, each enumeration's number one of its constants', and the padding zeros. An array of records crosses into a target region by its words, as an array of numbers does. `CodeGen/record-arrays.m`, `record-imports.m`, `omp-target-record-arrays.m` and its GPU run, `process-record-arrays.m`, and `encode-checks.m`. An element's load and store are not `mrt` operations yet: `array.set` is a destructive update, which chunk 3's write barrier will need to see. `merk.check_index` calls `merk_index_out_of_bounds`, which formats the message and reports it as `merk_uncaught_exception` does; on a device it is `llvm.trap`. A set updates in place, which is safe because merkc's declarations of `array` are sound (the register, "Arrays' uniqueness"); with `-fc1 -fmmc-uniqueness` a program that keeps an old version, `A1 = A0, array.set(0, 5, A0, A)`, sees the update in `A1`, as mmc's do.
- **Terms.** Lowering first chooses each `merk.type_def`'s layout (Type representation) and erases it, and then lowers the term operations while their operands still have `merk`'s types, which name their layouts: a value is cast to its LLVM type where it is still `merk`'s, and the cast goes once the value is lowered. `merk.construct` of a constant is the constant's word, and of a constructor with arguments an `mrt.alloc` of the cell, the secondary tag's `mrt.field_store` if it has one, an `mrt.field_store` of each argument in its word, as its own LLVM type, and `mrt.tag`. A construction whose arguments are all known at compile time, constants or static cells themselves, is a static cell instead: a private constant global of its words, which the term points to with its tag, one global for each cell's contents, whatever its type, since a cell is never updated. `[1, 2, 3]` is three such globals, each pointing to the next. `merk.deconstruct` is `mrt.untag` and an `mrt.field_load` of each argument. `merk.has_functor` compares a constant's word, or the primary tag, and for a shared tag also the secondary tag, which it reads through a `select` of the cell's first word or of `merk_no_secondary_tag`, a static word that is no secondary tag, since a constant has no cell to read: one block, no branch, as a region of `merk` has one block. `merk.switch` on a term switches on the primary tag (`mrt.primary_tag`), and from tag 0 on the constants' words, unless the type has only one, and from the shared tag on the secondary tag; on a type of constants only, on the word, and on a type of one constructor of one argument it branches to its case. A type's layout is chosen alone, from its `merk.type_def`, so modules agree on it.
- **Records.** After the layouts, before last call modulo constructor and safepoints, `MakeRecords` makes every value of a flat record's type a `!merk.record` (Type representation): procedures' signatures, block arguments, results and environments' fields. Every indirect call passes words already, so only direct calls' signatures change. At each boundary where a word or a cell is wanted it boxes the record, a `merk.deconstruct` of the record and a `merk.construct` of the term, and unboxes the other way, so liveness and safepoints see only the operations they know. A record's `merk.construct` lowers to `insertvalue`s, its `merk.deconstruct` to `extractvalue`s, and a test of its functor to true. An array of records' `merk.array_get` and `merk.array_set` are a load and a store of the struct, kept as records, not boxed. `CodeGen/flat-records.m` and `CodeGen/process-records.m`. A flat union's values are `!merk.record`s too (Type representation), made by the same rewrite; it is boxed by a `merk.switch` on the value whose cases construct the cell, and unboxed by a switch on the cell, and also at an array's operations, since an array holds a union's cells. Its `merk.construct` inserts the constructor's number and fields into a zero struct, its `merk.deconstruct` extracts that constructor's slots, a test of a functor compares the number, and a `merk.switch` on it becomes a switch on the number (`LowerUnionOp`). `CodeGen/flat-unions.m`.
- **The heap.** `mrt.alloc` loads the thread's heap pointer, `merk_heap.next`, adds the cell's size, and compares it with the heap's limit, `merk_heap.limit`; if the cell fits, it stores the new pointer, and if not, which the branch's weights say is rare, it calls the runtime's `merk_alloc_slow`. The runtime (`runtime/heap.cpp`) defines `merk_heap` in thread-local storage, so that the threads of an OpenMP region each allocate on a heap of their own, with no lock; it is null before a thread's first allocation, which then takes the slow path. The slow path takes a new chunk of 1 MiB from `malloc`, wasting the rest of the old, or gives an allocation of more than 128 KiB, such as a large array, a block of its own, so that the chunk is not wasted. Nothing is freed yet. For testing, `MERK_HEAP_CHUNK_BYTES` sets the chunk's size, and an allocation of more than half of it has a block of its own: with `MERK_HEAP_CHUNK_BYTES=64 llvm-lit`, which lit passes on, every program in the tests runs with nearly every allocation on the slow path. The runtime's own allocations, arrays', bump the same heap through `merkurius::runtime::Allocate` (`runtime/heap.h`), with the same slow path, so that a collector need only hook that. A field is loaded and stored with the word's alignment. On an OpenMP device, which has no heap yet, a construction that allocates is an error at it, in the device compile, while a static cell is not. `CodeGen/heap.m` allocates many chunks' worth, a large array among cells and static cells, with mmc's output; `CodeGen/omp-heap.m` builds a list in each iteration of a parallel loop, on four threads; `CodeGen/omp-target-term.m` checks the device's error.
- **Last call modulo constructor.** Before the term operations lower, the pass of "Deterministic and semidet code" below rewrites the calls whose results go into cells. `merk.hole` lowers to null, `merk.field_ref` to the field's address in the cell, from the term's untagged pointer, and `merk.ref_store` to a store of the word there, a narrow integer zero-extended as a field is (`Dialect/Merk/holes.mlir`, `CodeGen/last-call-modulo-constructor.m`).
- **Initialisers and finalisers.** The procedures of a module's `initialise` and `finalise` directives (reference manual, "Module initialisation", "Module finalisation") are `merk.initialise` ops, in the directives' order, with `final` for a finaliser. Semantic analysis has checked that each names a predicate of the module with a procedure that is a pure `pred(io::di, io::uo)` or an impure predicate without arguments, declared `det` or `cc_multi`, as mmc does; one with other modes too is accepted, and the `(di, uo)` one runs. The directive may not be in the interface. Lowering gives each procedure a C function that calls it, as it does main's, and one C constructor of the module, in `llvm.global_ctors`, registers them with the runtime's `merk_register_initialiser`, in order. The runtime's main calls the initialisers before `main/2`, on the same process, and the finalisers after it: C constructors run before the runtime has started, so they cannot run Mercury code themselves. Modules' constructors run in no order that the manual promises, as it allows. An uncaught exception in either ends the program, so what follows does not run. A mutable's initial value, which is set as though by an initialiser in its place, will take the same path once mutables are implemented.
- **Exceptions, for now.** Until `merk.throw` and `catch` exist, an exception is not caught: `merk.throw_if` calls the runtime's `merk_uncaught_exception`, which flushes the standard output, writes "Uncaught Merkurius exception:" and the exception to the standard error as mmc's programs do, and ends the process, or the program with status 1 (Runtime system, "Exceptions, links and monitors"). The library's C code calls it too. With `-fmercury-messages` the header is mmc's, "Uncaught Mercury exception:", for the conformance tests that compare a program's output with mmc's. It is not the default, as Merkurius's exceptions cover things Mercury does not have, such as a GPU process's. The flag marks `merk.entry` with `mercury_messages`, and lowering then defines `merk_mercury_messages` as 1 in the main module, which replaces the runtime's weak definition of 0. Only messages that mmc's programs have too change; the runtime's own, "Merkurius runtime: ...", do not.
- **Library.** `libmerkstd` compiles `io`, `float`, `math`, `require`, `pair`, `maybe`, `bool`, `list`, `solutions`, `process`, `string`, `char` and part of `array` (Lowering, "Nondeterministic code", "Collecting solutions"), with `-fstub-unimplemented`, which gives a procedure code generation cannot make yet, such as a nondet mode, a body that reports it at run time (`docs/INPROGRESS.md`, step 6). `require`'s errors throw `software_error` with mmc's messages. `list` is written in Mercury, every mode of it, with clauses of their own for modes such as `reverse(out, in)`; its behaviour where the manual leaves it open is mmc's, found by running mmc's programs: `sort` and `merge` are stable, `merge` takes the first list's element on a tie, `remove_dups` and `sort_and_remove_dups` keep the first of equal elements, a negative or too large count fails in `split_list`, `take` and `drop`, `duplicate` of a count that is not positive is `[]`, `zip` ends with the rest of the longer list, and the `det_` predicates and `take_upto` throw mmc's messages, `det_index1` as `det_index0` and the functions `det_index0` and `det_last` as their predicates. Its constructing recursions, such as `append` and `map`, are tail calls by last call modulo constructor (Lowering, "Deterministic and semidet code", "Last call modulo constructor"), so it runs on a million elements in an 8 MB stack, as mmc's library, compiled with `--optimize-constructor-last-call`, does; `foldr` and `filter/4` overflow there in both. `float`'s functions are `foreign_proc`s calling C's math library, with mmc's rounding: `round(X)` is `floor(X + 0.5)`, `float.pow` multiplies by squaring, and a float out of `int`'s range converts to `min_int`. `math`'s functions, and the sized floats' math modules', have no definitions: code generation builds every call and closure of them, with mmc's domain checks, as `domain_error("math.sqrt")` (Code generation, Arithmetic); the modules define only `have_fma`. `bool` is written in Mercury, `or_list` and `and_list` stopping at the first element that decides (`CodeGen/bool-library.m`).
- **OpenMP target regions.** With `-fopenmp`, a goal after `%$omp target` with no clauses becomes an `omp.target`, a generic kernel, as Flang makes a target region with no loop in it (`target teams distribute parallel do` is SPMD, Language extensions, "Loops", Translation), as Flang and ClangIR lower target regions to the `omp` dialect; the other directives, but `parallel do` and `target teams distribute parallel do` before a loop (Language extensions, "Loops", Translation), are not yet implemented. The goal is generated in the region; the values it uses from outside are mapped `to`, by copy, and the variables it binds that are among its nonlocals are mapped `from`, by reference, each through a stack slot of the procedure (an `llvm.alloca`, in the target's alloca address space and cast to a generic pointer), as Flang maps a scalar: the region loads its inputs and stores its outputs, and the procedure loads the outputs after it. Only integers, floats, enums and types of one functor of one argument, which cross as their words, arrays of numbers and of constants of types of constants only, and terms whose cells hold only scalars cross so far (Language extensions, "Target regions"). Such a term is of a type of one constructor, of two or more integers or floats, so its pointer has no tag, and is mapped `to` as an array is, by its pointer, with its cell's words as the section; a ground one known at compile time, a static cell, too. A mailbox handle is one, `process.mailbox`'s cell of five words, whose layout code generation knows, as it knows an array's, since the type is abstract outside the library. A region gives only scalars and arrays: a cell the device makes, with the device runtime's `merk_device_alloc` (Send and receive in a target region, As implemented), is in device memory, which the host cannot read (`CodeGen/omp-target-cells.m` and `omp-target-mailbox.m`, with their GPU runs; 2026-11-07). An array is mapped as ClangIR maps a pointer's section, `p[0:n]`: by its own pointer, as `var_ptr`, with `omp.map.bounds` over its header's and its elements' words, as many as `merk.array_words` reads from its header (`CodeGen/omp-target-narrow-arrays.m`), which only the host compile gives, since only the host copies; the region's argument is then its pointer on the device. An array the region only reads is mapped `to`; one it gives, updated in place, `tofrom`, and after the region the variable is the given array. An array the device made in the region is copied to the host as the region ends, since the device's arena ends with it (`merk_device_give_array`). When the region's own `merk.array_set` or `merk.array_fill` shows which array it updated, that is all; when it does not, as when the region calls a procedure that updates one, the region compares the array it gives with each given array of its type, by pointer, and gives the number of the one it is, or -1, and the pointer too, each through a slot mapped `from`; the host takes the given array of that number, or else the pointer, which is a new array only when the region ran on the host, where a procedure it calls may allocate one. The given arrays of its type are mapped `tofrom`, then, so a read-only one may be copied back unchanged. Making or filling an array in the region itself is not yet implemented, since the device has no runtime for it, and a procedure the region calls that does is an error at its call in the device compile. Arrays of strings or of arrays do not cross, since their elements are host pointers. `builtin.unrealized_conversion_cast` converts between `!merk.array` and the `!llvm.ptr` that `omp.map.info` takes; lowering removes the casts once arrays are pointers. The `omp` dialect's passes run as ClangIR and Flang run them, the first two on the `merk` module, so that a device compile lowers only what the device runs: `omp-mark-declare-target` marks the procedures the regions call, which it finds through `merk.call`, a `CallOpInterface`, on `merk.proc`, which has the dialect's `DeclareTargetDefaultModel` as `llvm.func` does (a private procedure only regions call is `nohost`, as Flang's are; the host keeps it, for running the region there); `omp-function-filter` removes the others on the device, except those that hold regions. It replaces what a call of a removed procedure gave, outside the regions, by a poison value: `ub.poison` for a type that is not the LLVM dialect's, such as an array's (this tree's change to the filter, which made `llvm.mlir.poison`, of LLVM types only); lowering gives it the type it lowers to and keeps it `ub.poison`, so that `omp-host-op-filter` makes it an argument of the function, as the `var_ptr` of a map entry must be: an LLVM poison constant has no uses of its own, so translation could neither tell two entries' apart nor replace it by the kernel's argument (`CodeGen/omp-target-host-made.m`; found 2026-11-07, with no upstream report found). The filter kept the arguments of every block of the host procedure as they were, but only the entry block's go with the procedure it rebuilds, so a region in a branch, given a value that the branch's block took as an argument, stopped the compile on an assertion; it now replaces those of other blocks by placeholders too, as its documentation says (this tree's change; `CodeGen/omp-target-branch.m`; found 2026-11-07). Lowering then flattens the region's goals into blocks of the region, which ends with `omp.terminator`, keeps each procedure's mark on its `llvm.func`, and runs `omp-mark-declare-target` again, for what lowering calls, then `omp-host-op-filter`, which keeps only the regions of the host procedures that hold them, and `omp-stack-to-shared`, which, being the LLVM dialect's, run after lowering, as in ClangIR. The module records the offload attributes (`omp.is_target_device`, `omp.target_triples` and the rest, set with `mlir::omp::setOffloadModuleInterfaceAttributes`), which the `omp` dialect's translation to LLVM IR reads; the host compile, with `--offload-targets=` (or Clang's alias `-fopenmp-targets=`), makes the region an offload entry that it launches with `__tgt_target_kernel`, and without device triples it calls the outlined region directly. The device compile, `-fopenmp-is-target-device` with `-fopenmp-host-ir-file-path`, keeps only the region and the procedures it calls. The directive belongs to the caller: a target region in a procedure that a target region calls would run on the device, as reverse offloading would, so it is an error, found on the `merk` module after `omp-mark-declare-target` has marked what the regions call. On a device:
  - procedures use the C calling convention, since AMDGPU has no `tailcc` (`TargetInfo::HasTailCallConvention`); a call in tail position is still `musttail`, which AMDGPU makes a jump. Neither Flang nor ClangIR sets a convention for OpenMP device functions, which are C's; a kernel's `amdgpu_kernel` is `OpenMPIRBuilder`'s;
  - the module has AMDGPU's metadata from the target info, as ClangIR's `emitAMDGPUMetadata` gives it: the code object version, recorded on the module as `merk.amdgpu_code_object_version` (600, Clang's default and ROCm's device libraries'), which becomes the `amdhsa_code_object_version` module flag, and the PIC level 2 of Flang's device compile;
  - a failed check of `merk.throw_if`, such as a zero divisor, or of an array index calls the device runtime's `merk_device_uncaught_exception` or `merk_device_index_out_of_bounds` (`runtime/device/device.cpp`), which report it through the RPC, as the host's `merk_uncaught_exception` and `merk_index_out_of_bounds` do. In a GPU process they end only the process, which jumps back to its kernel's slot loop, as an uncaught exception on the host ends only its process (docs/INPROGRESS.md, Exceptions, step 3); elsewhere, in a target region, they end the program. They were `llvm.trap` until 2026-11-16: `llvm.trap` is not `nocallback`, so no function that calls it, nor any above it, could be `norecurse`, and a GPU process kernel then had the plugin's dynamic stack, whose scratch can keep some of its teams from starting (Measurements, "GPU processes' stacks"). `runtime/device/wave.ll`'s functions are marked `norecurse` for the same reason, since the whole-wave call intrinsic is not `nocallback` either;
  - only the module's own procedures are compiled, so a call of another module's, such as the library's, or of foreign code is an error at the call.

  `merkc -fopenmp --offload-arch=gfx1030` runs the jobs that compile and link for offloading (Driver, "Linking and offloading"); its programs run their regions on a gfx1030 GPU, as offload is mandatory (Target regions, "Offload is mandatory").
- **Tests.** `test/CodeGen` checks the `merk`, the LLVM dialect and the LLVM IR of Mercury modules in one file each, and runs the programs that print, checking their output (`hello.m`, `foreign-proc.m`, `foreign-proc-semidet.m`, `count.m`, `factorial.m`, `fib.m`, `switch.m`, and `io-output.m`, `arithmetic.m` and `float-math.m`, whose output is mmc's; `arithmetic-errors.m` checks an uncaught exception's report and exit status; `arrays.m` uses the array predicates, with mmc's output, and `array-errors.m` each of their checks' exceptions, with mmc's messages and exit status; `omp-target.m` checks a target region's host and device compiles, each offload job's output, and runs it on the host; `omp-target-gpu.test` runs it on the machine's GPU, when `amdgpu-arch` finds one and the OpenMP runtime libraries are built; `omp-target-nested.m` checks that a region cannot be in what a region calls, and `omp-target-errors.m`, `omp-target-device-call.m` and `omp-target-array-made.m` what is not implemented yet; `omp-target-arrays.m` checks arrays' maps, host and device, and runs it on the host, with mmc's output, and `omp-target-arrays-gpu.test` on the GPU, checking what each kernel copies); `Driver/compile.test` builds and runs a program, and `Driver/offload.test` checks the offload jobs. `terms.m` uses each layout, switches on constructors, semidet deconstructions and unifications of terms, with mmc's output; `heap.m`, `omp-heap.m` and `omp-target-term.m` the heap (The heap, above). `utils/codegen-oracle/compare-runs.py` compiles programs with mmc and with merkc, at each optimization level asked for, runs merkc's with each heap chunk size asked for, and checks that each prints what mmc's prints, with its exit status; `generate-layout-programs.py` writes random modules for it, of types of every layout, with constructors with arguments around the primary tags' boundaries, 7 to 9 of them with and without constants, so that some share the last tag, and fields of ints, floats, chars, other types, the type itself, lists and tuples, which print every constructor by a switch, code each one by clauses, and print, unify and take apart values built both static and, with some integers known only at run time, allocated, each in a function of its own, so that mmc's mode analysis sees only ground values. `CodeGen/oracle/layouts-1.test` runs twenty of them at `-O0` and `-O2` and with chunks of 64 bytes; 200 more, seeds 2 to 11, agreed on 2026-11-04. `generate-run-programs.py` writes modules of int functions whose bodies are arithmetic, division by constants, bit operations, shifts, `min` and `max`, if-then-elses and calls of the earlier procedures, det predicates of two outputs, semidet predicates, semidet switches on ints, tail recursive and other recursive functions, float functions, and functions that build values of the layout generator's types from an int and fold them back, by clauses; values are kept small, results modulo a prime and products by small constants, since the language leaves overflow to the implementation. `main` calls each procedure on constants and in a loop on values computed at run time, and prints the results. It found the implied-mode, condition and unreachable-block bugs, and the reverse modes that code generation lacked (2026-11-04); `CodeGen/oracle/runs-1.test` runs twenty, and 200 more, seeds 2 to 11, agreed after the fixes. It leaves out what code generation does not do yet: disjunctions other than switches, including a negated conjunction of negations, which becomes one; strings other than literals, chars other than literals and tests, and the library modules without an implementation, such as `bool`, whose calls fail only when the program is linked. `test/Dialect/Merk` checks the dialect alone: that `.mlir` modules print as they parse and lower for the target they record (`ops.mlir`, `arrays.mlir` for the array operations, and `terms.mlir` for the term operations, each layout and static cells), and its verifiers' errors, at file:line:column (`invalid.mlir`); `test/Dialect/Mrt` the same for `mrt` (`ops.mlir`, with `mrt.alloc`'s fast and slow paths, and `invalid.mlir`).

### 1. Type representation

The starting point is the scheme Melbourne Mercury uses, confirmed by inspecting the C that mmc 22.01.9 generates on x86-64 (experiment E4):

| Kind of type | Representation |
| --- | --- |
| Constants only (an enum) | A small integer, no cell |
| Constant inside a type with functors | A small integer in the word, primary tag 0 |
| Functor with arguments | Pointer with a 3-bit primary tag to a cell of just its arguments; no header word |
| More functors than primary tags | The last tag is shared; a secondary tag sits in the cell's first word |
| One functor, one argument | The argument itself, no cell (notag) |
| Small enum fields | Packed into one word |
| `int`, `float`, `char` | Unboxed, one word |
| `array(T)` | Pointer to a block of a header word, the size in its low 56 bits and the elements' width in its top byte, then the elements: one word each, or, for `int8` to `uint32`, `char` and types of constants only, 1, 2 or 4 bytes each, as C holds them, padded to a word; or, for flat records, a second header word, the record's bytes, and the records inline, as C's array of structs (`runtime/array.h`) |
| Ground terms known at compile time | Static data, never allocated |
| A flat record (Merkurius, not mmc) | An LLVM struct by value, with no cell, except where a word or a cell is wanted (below) |
| A flat union (Merkurius, not mmc) | An LLVM struct by value of the constructor's number and every constructor's fields, with no cell, except where a word or a cell is wanted, an array's element among them (below) |

These cells are not self-describing: the collector and a message copy find their layout from their types (Runtime system, "Memory management", where the alternatives and the reasons for rejecting them are).

**As implemented** (2026-11-04, lowering from `merk.type_def`; Lowering, "What is lowered so far"):

- A type of constants only is a word, each constant its number in declaration order. Packing such fields into one word is not done yet.
- A type of one constructor of one argument is the argument's representation: a `temp ---> temp(celsius)`, `celsius ---> celsius(float)` is a float. A cycle of such types, which has only infinite values, is a pointer.
- In any other type, a constant is its number among the constants, in declaration order, shifted past the 3-bit tag, so its tag is 0; a constructor with arguments is a pointer to a cell of its arguments, a word each, its tag in the pointer's low bits. The constructors with arguments take the tags in declaration order, from 1 if there are constants and from 0 if not; if they need more tags than are left, the last tag is shared by the rest, whose cells' first words are their secondary tags, 0, 1 and so on. A tuple is a cell of its elements with tag 0.
- A field is at its word less the tag, so a field's load is one `getelementptr` and one load of the tagged pointer.
- An abstract type of another module, whose constructors a module cannot see, has no `merk.type_def` there, and its values are pointers: they are passed and stored as they are, and unified, compared, written and copied through the type's descriptor, which the module that defines it makes (Type descriptors). That module's `merk.type_def` of a type its interface declares abstractly is marked `abstract`, and lowering reports as not yet implemented one whose layout does not pass as a pointer does: a pointer, or a word, as an enum is, which goes in the same registers. A notag of a float, which goes in a float register, or of a narrower integer or a character is reported (`CodeGen/abstract-type-errors.m`). Giving such a type a word, the float's bits in it, would lift that (`CodeGen/abstract-types.m`).
- An abstract type that its module defines as an equivalence is, once types are checked, the type it is, in every module (2026-11-23). While types are checked it is a type of its own, so a client cannot use a `float` as a `weight` (`Semantics/types/hidden-equivalences.m`); after, the type checker replaces it, in every clause's and signature's types, by its definition, which the loader keeps from the implementation section of the module that defines it, with the modules that section imports, and the resolver resolves in that section's scope. A client therefore passes, stores and describes its values as that module does: a `weight == float` in a float register, with `float`'s type_info, so `univ_to_type` to `float` succeeds, and `bag(T) == list({T, int})` as a list (`CodeGen/hidden-equivalences.m`). mmc does the same, by the equivalences its `.int` files carry. Before, a client referred to a descriptor of the abstract type that its module, which expands the equivalence, never made, and did not link. An equivalence of a type of the implementation section, which no client can see, is reported as not yet implemented (`Semantics/types/hidden-private.m`); mmc's `.int` files carry such types abstractly, which would lift it.
- A field narrower than a word, a `char`, a sized integer or a `float32`, is its whole word, zero-extended (a `float32` from its bits), in a store and in a static cell alike, and a load truncates it. Until 2026-11-28 a `float32` field was stored as 4 bytes, and a static cell packed two of them into one word, which moved the fields after them (`CodeGen/float32-fields.m`). Polymorphic code passes a value as one word it does not look inside, so every field must be a whole word that does not depend on how it was made. Zero extension needs no signedness, which `merk` and `mrt` types do not have, and only the value's bits have to be determined: a descriptor says how to compare them. A narrow store leaving the other bytes unset, as at first, was the alternative: monomorphic code cannot tell, but a polymorphic read of the word would see them.
- A *flat record* is a value, not a cell (2026-11-12; docs/INPROGRESS.md, Flat records, step 1). It is a type of one constructor of two or more fields, with no hidden ones, not exported abstractly, every field an integer, a float, a character, an enumeration not exported abstractly, a notag of one of those, or such a record, or a tuple of those. Its values are `!merk.record<"name">`, an LLVM struct of its fields as C lays them out, in registers, procedures' arguments and results, and environments: `int8` to `int32` at their sizes, `char` and an enumeration in 4 bytes, as C's `enum` is, `int`, `float` and the 64-bit integers in 8, a notag as its argument, and a nested record inline; a narrow field is truncated at construction and zero-extended at deconstruction. Its cell, the layout above, is what the runtime, polymorphic code and other cells see: a record is boxed into one where a word or a field of a cell wants it (a list, `io.write`, a closure, unify and compare through `type_info`s, and until step 2b a message and a target region's map of a record), and read back out of it at the reverse. An array of records holds them inline (step 2a, Lowering, "Arrays"). The rule reads only `merk.type_def`s (`lib/CodeGen/Records.h`, which lowering and MLIRGen share), so every module that sees the constructors decides alike (`CodeGen/record-imports.m`); a descriptor's flag carries it to the runtime. A record is no root, so it costs the collector nothing. *Rejected:* records in GPU code only, which needs two layouts of one type and a conversion at every boundary; boxing during lowering, after safepoints are placed, where a collection would miss what it made; a record type in MLIRGen, where every place that handles terms would need a second case.
- A *flat union* is a value too (2026-11-16; docs/INPROGRESS.md, Flat records, flat unions). It is a type of two or more constructors, at least one with fields, with no hidden fields, not exported abstractly, whose fields are all flat, as a record's are, and at most 8 over all its constructors (`kMaxUnionFields`), such as a crossing that is `transit(Cell, Facet)`, `escape` or `reflect`, or `maybe(int)`'s instance. Its `!merk.record<"name">` is an LLVM struct of the constructor's number, an `i64` in the type's order, then each constructor's fields in turn, as a record holds them, each constructor in slots of its own, so no field is reinterpreted, and LLVM drops the slots nothing reads. Its cell is boxed where a record's is, and also as an array's element, since arrays and records do not hold unions inline yet; a union is not a flat field. The runtime and the descriptors are unchanged. It removes the cell that a procedure returning a small result of several kinds made at each call: the Monte Carlo port's crossing, 70% of a GPU place's tracking time (Measurements, "Flat unions in a GPU process"). *Rejected:* unboxed returns, a worker for each procedure whose returns all construct, as GHC's CPR: any type, but returned values only, and across modules only where bodies are copied; an allocator LLVM could remove, which the tag in the pointer and the arena's free keep escaping.

Two choices were made against the alternatives. Tag 0 goes to a constructor when the type has no constants, rather than always being kept for constants, so a type of eight constructors with arguments needs no secondary tag. A test of a shared tag reads the secondary tag through a `select` with a static word, rather than branching around the read, since a constant has no cell; it keeps `merk.has_functor` one operation in one block. Ground terms known at compile time are static cells (2026-11-04; Lowering, "What is lowered so far", Terms), which a collector knows by their addresses, outside every heap (decision D6 of `INPROGRESS.md`).

**Open layouts.** A type used under `open(_)` gets a second layout, used only by open values (Language extensions). It is a fixed function of the type's ordinary descriptor, so that the runtime can derive it for a type whose module never mentions `open`, which polymorphic code can receive (`runtime/open.h`). Primary tag 7 is a reference to a variable cell in every open layout, so that `deref` and `bind` need no `type_info`, and every word is a tagged word. Each value is encoded by its type's kind (2026-11-21):

- **Cells and tuples** stay pointers to cells, each field encoded by its own type. The functors' tags follow the ordinary rule with 7 tags instead of 8, so a type that needs tag 7 moves one more functor under the shared tag, which is then 6.
- **Shifted:** an enum's constants, integers of 32 bits or fewer and characters, zero-extended and shifted past the primary tag, as a constant among cells is. No box, since they always fit. The first plan boxed characters too.
- **Boxed:** `int`, `uint`, the 64-bit integers, `float` and `string`, whose words may have any low bits. A box is a pointer, tag 0, to a one-word cell of the ordinary word. The ints from −128 to 1023 have static boxes, a table in the runtime.
- **`closed(T)`** is a one-word box of `T`'s ordinary word, which may have tag 7. Its descriptor is a notag's, marked `kClosed`, so the ordinary walkers need no new case.
- **A notag type** other than `closed(T)` has its argument's encoding, and a dummy type keeps 0.
- **Arrays, closures, `type_info`s and `typeclass_info`s** are not held by open terms yet.

Compiled code makes and reads open cells inline (2026-11-21). Code generation gives each open type it uses a `merk.type_def` of its own, `open.open(T)`, marked `open`, with T's constructors and every field a word, and lowering lays it out by the rule above, so the ordinary construction, deconstruction and functor test lower to open cells unchanged. A `get_structure` derefs its term and tests for tag 7: an unbound variable is bound to a new cell, and a bound term is read.

A descriptor marked `kOpenSame` has an open layout equal to its ordinary one if its arguments' are, as with `tree ---> leaf ; node(tree, tree)` or `list(T)`; `list(tree)` then needs no copy in `to_open`, and `list(int)` does. Lowering marks a type whose layout is cells that keep their tags, without hidden fields, whose fields are type parameters or such types, a recursive type assumed to while its fields are checked; a type it cannot see is not marked, which only makes `to_open` copy. The ordinary layout never gives up a tag, so ground code is compiled exactly as before.

### 2. Calling convention

- `det` procedures return their outputs, as a struct when there are several.
- `semidet` procedures return an `i1` success flag plus outputs: the flag alone, or a struct of the flag and the outputs (What is lowered so far).
- `type_info` and `typeclass_info` arguments come first.
- Mercury relies on tail calls between procedures, not only self-recursion. Every call in tail position is emitted `musttail` with LLVM's `tailcc` convention, so the guarantee holds across modules. AMDGPU has no `tailcc`; there the convention is C's, whose `musttail` calls AMDGPU makes jumps (What is lowered so far, "OpenMP target regions"). NVPTX makes no tail calls, so it will need loops instead.
  - **Tail calls between types on AMDGPU** (2026-11-12). With C's convention LLVM takes a `musttail` call only between functions of one type, so a GPU process's states that call each other last, with different arguments, made ordinary calls, which grew its stack. Lowering marks such a direct call, and `UnifyTailCallTypes` gives the functions that marked calls join, with the `musttail` calls between them, one type: for each parameter type as many parameters as the member that has the most, a function's own in its order, poison at its calls for the rest. Then the marked calls are `musttail`. Only a group whose members are all internal and called only directly changes, since a closure's entry is called through a pointer and another module calls an exported procedure by its type; a marked call in another group stays an ordinary call, which the recursion warning reports (`CodeGen/gpu-tail-calls.m`).
  - **No tail call from a frame that outlives it.** A `musttail` call ends the caller's frame first, so `DropTailCallsFromEscapingFrames` makes the tail calls of a function ordinary calls when the address of one of its stack slots reaches a tail call, memory other than its slots, or anything but loads, stores, memsets, copies and other calls. A memset or a copy reads or writes a slot's bytes, not its address: the memset that zeroes a record's slot for its padding, before its bytes go to `merk_array_new_bytes` and the like, once made every tail call of a procedure that made, filled or resized an array of records an ordinary one, so a loop of such a procedure overflowed the stack, on the host and in GPU processes (fixed 2026-11-16, `CodeGen/record-array-tail-calls.m`). A process's entry once passed its kind the mailbox it built in its frame: as a `musttail` call, the kind used a freed frame, and in testing the process hung (the entry now builds it in the arena, below). An address stored in a slot, as a continuation's environment holds the one it is nested in, goes where loads from that slot go. Another call may take a slot, since a callee keeps no pointer into its caller's frame once it returns. CallCode cannot tell, since it sees allocations of the `merk` dialect, which become stack slots later; the check runs after lowering and before `omp-stack-to-shared`, which frees shared memory before a `musttail` call.
  - **A GPU process's start tail-calls its kind** (2026-11-12). The start, `merk_process_<kind>`, builds the kind's mailbox handles in cells of the process's arena (`merk_device_alloc`), which goes when the process does, rather than in its own frame, so its call of the kind is a `musttail` call: the start's frame, and the dispatch's, are not below the process's for all its life. The start joins the kind's group in `UnifyTailCallTypes`, and dispatch passes poison for the rest of its parameters. The starts stay out of line, as dispatch does: inlined into dispatch, whose type the runtime fixes, the call would be an ordinary one again. With the stack accounting below, the work-stealing example's stack went from 2032 to 992 bytes a lane, and `mandel-places.m`'s from 1232 to 1056.
  - **A GPU process's code runs on one lane** (2026-11-12, values 2026-11-13). A process runs on its wave's first lane alone (`runtime/device/device.cpp`, `RunProcess`), so every value of its code is the same in every active lane, but LLVM's divergence analysis cannot know that: it takes arguments, calls' results, atomics and loads through flat pointers as divergent, so the values sat in vector registers, spilled to scratch a lane at a time, and branches on them were divergent. `SI annotate control flow` then stops with "failed to annotate CFG" on a `musttail` exit in such a branch (LLVM bugs to report), which tail calls between types made common. `MarkProcessCodeSingleLane` marks `"amdgpu-single-lane"` the functions that `merk_process_dispatch` reaches and that no loop function (`merk_process_loop`, `_start`, `_reduce`, `merk_team_loop`) reaches, whose code runs on every lane. AMDGPU's code generation, after LTO, reads each divergent source of a function so marked from the first active lane, by `llvm.amdgcn.readfirstlane` (`llvm/lib/Target/AMDGPU/AMDGPUSingleLane.cpp`, documented in `AMDGPUUsage.md`), so that what is computed from them is uniform: kept in scalar registers, which spill to lanes of a vector register rather than to scratch, with uniform branches. An aggregate's parts are read where they are extracted, and a tail call's result, which only the return uses, is left so that the call stays one. The pass runs at every `-O`, `optnone` included, since the branches must be uniform, and after the code generator's inliner, before the passes that read uniformity. A marked function inlined into an unmarked one loses the reads, which is only slower; an unmarked one inlined into a marked one runs on its one lane too. The pass first marks each local function whose every use is a direct call from a marked one, as the device runtime is once LTO has internalized it (`CopyTyped`, `merk_device_send_term`, `merk_array_load_record`), optimistically, so that a recursive one is marked too; what a worker loop also calls is not. `merk_process_dispatch` is `noinline`, so no marked code reaches `RunProcess`. It shrank `merk_place`'s stack from 1968 to 1376 bytes a lane in `life-places.m` (Measurements, "GPU processes' stacks"), within GPU processes' 1536. A procedure that both reach keeps divergent values and branches, so a `musttail` exit in it could still meet the bug.
    - **Rejected:** *`readfirstlane` in merkc, before LTO*, on branches' conditions first and then on every divergent source: LTO inlines the device runtime afterwards, whose code had none (253 of `agree`'s 410 loads in `life-places.m`), and the reads were in the IR the optimizer worked on. *Passing a process's procedures' arguments `inreg`*: loads and calls' results stay divergent. *A uniformity analysis that takes all of a marked function's values as uniform*: a load through a flat pointer and a call's result are still made in vector registers, and code generation would have to move them to scalar ones without a `readfirstlane` to say how.
  - **A tail call's frame is not nested in AMDGPU's stack sizes** (2026-11-12, `llvm/lib/Target/AMDGPU/AMDGPUResourceUsageAnalysis.cpp`, `AMDGPUMCResourceInfo.cpp`). AMDGPU's resource analysis added every callee's stack to its caller's, a tail callee's too, whose frame replaces the caller's. A function's private segment is now the larger of its own frame and its ordinary callees' largest, added, and its tail callees' largest. The kernel's figure is what the runtime checks a process's stack against. A fix to send upstream.
  - **Rejected:** *a wrapper with the group's type for each function*: the wrapper's call of the function is itself a call between types. *One type for the whole module*: every call would pass the largest frame's arguments.

### 3. Deterministic and semidet code

- Switches become `cf.switch` on the primary tag, then on the secondary tag when needed. Those on integers and characters already become `llvm.switch`.
- If-then-else and semidet failure become branches; unifications become loads, stores and compares.
- **Trace goals** (reference manual, "Trace goals"). One whose `compile_time` condition does not hold is left out. `flag(Name)` holds with `--trace-flag=Name`, as with mmc's option; `tracelevel(shallow)` and `tracelevel(deep)` never hold, as there is no execution tracing; and of the grade tests only `c` and `mlds` do, as in mmc's default grade on Linux, `hlc.gc`, since the foreign language is C and the code is high level, as mmc's MLDS back end's is: the others name what Merkurius does not have, though `trail` should hold once there is a trail (`docs/INPROGRESS.md`, item 3). One with a `run_time` condition is in `merk.ite`, whose condition is `and`, `or` and `not` as `arith` operations on the runtime's answer for each `env(Name)`, `merk_env_at_start`, whether the variable existed when the program started, whatever its value, even empty, as the manual says; main saves a copy of the environment before the program runs, so that the program's own changes do not count (Runtime system). mmc reads each variable into a global when the program starts; asking each time the goal runs costs a search of the saved environment, which a trace goal that does I/O hardly notices. The io state has no value to pass, so the goal is its own code. One whose goal has more than one solution is in `merk.commit`, as any goal that has at most one solution to the goals around it is (`CodeGen/trace-goals.m`).
- **Last call modulo constructor** is on at every optimization level (decided 2026-11-06). A recursion followed by a construction allocates the cell first and passes the address of its open field (destination passing), so list-building recursions become loops. mmc 22.01.9 does this only with `--optimize-constructor-last-call`, which its library is compiled with; without it a user's `append` of a million elements overflows mmc's stack.
  - **How.** A `merk` pass in lowering (`CodeGen/LastCall.cpp`), run once the types' layouts are known, so that it knows which constructors are cells, rewrites a call whose results go into cells the procedure returns. The procedure makes each cell before the call, with `merk.hole`, null, where the result goes, takes the field's address with `merk.field_ref`, a `!merk.ref`, and calls the callee's variant, `<proc>.lcmc`, which takes the procedure's inputs and then a reference for each output it stores; it returns the others, such as an accumulator's final value. In the variant, each output it stores is stored through its reference with `merk.ref_store` where it is made, in every branch: a cell made the same way is stored there first and then its own hole is passed on, so the recursive call is last and `musttail`; a call whose result is the output itself passes the variant's own reference on, also as a `musttail` call.
  - **Which calls.** A det or semidet procedure's output, or outputs, made through if-then-elses and switches whose results only the procedure's success uses; in a branch, a call each of whose results either goes into one cell of a constructor stored on the heap (not a constant or a no-tag type), which the branch returns, or is an output itself; with nothing after the call but operations free of effects, so that the call can go last. A callee gets a variant when such a call of it is in its own strongly connected component of the call graph; which of its outputs the variant stores are those that go into cells at such calls, and, found to a fixpoint, those that a call in another variant passes on, so that in mutual recursion such as `odd_pos` and `even_pos` (`CodeGen/last-call-modulo-constructor.m`) both variants call each other last. Of two calls whose results go into one cell, as a tree's `node(double(L), X, double(R))`, the last one is.
  - **What it covers, against mmc.** Every list operation of the library and of the test runs on a million elements in an 8 MB stack. mmc, with the option, needs a bigger stack for the mutual recursion, for a constructor with an existentially typed argument and for the tree, and its library's `zip` overflows; `foldr` and `filter/4`, whose recursive call comes before the test of the element, overflow in both. A call before an if-then-else whose branches construct is not last in either, so the library's `filter/3` and `filter_map` test first and then call (mmc's need the same, as `filter/4` shows).
  - **Rejected: only with an option, as mmc,** or only at `-O2`: a program that runs at one level and overflows its stack at another is a difference in what a program does, not in how fast it is, and processes have fixed stacks (Runtime system, "Processes and scheduler"). **Rejected: the library written with accumulators and `reverse`,** which would leave users' own recursions overflowing, allocate every list twice and be a workaround for a missing compiler feature. **Rejected: in MLIRGen or on the semantic form,** before the layouts are known; and in LLVM, which cannot see that a field of a fresh cell is the only use of a call's result.

### 4. Nondeterministic code

Nondet procedures use continuation passing, as mmc's high-level C back end does. A nondet procedure takes a success continuation; producing a solution calls it, and failing returns. One change makes this fit our runtime: each continuation returns an `i1` meaning "stop". A commit is a `true` returned up the chain, so there is no `setjmp`/`longjmp`, and every frame stays visible to the stack maps.

The main alternative is an explicit choice-point stack in the process heap, as mmc's low-level back end has. Continuation passing is chosen because each process has its own stack (Runtime system section), so a deep native stack can be suspended. That stack has a fixed size, so a deep search needs a process spawned with enough of it.

**In `merk`: regions, then outlined** (decided 2026-11-06). MLIRGen emits nondeterminism structured, as it does if-then-else and switch: a nondet or multi procedure keeps its outputs as results, `merk.succeed` in it gives a solution and failure backtracks; `merk.nondet_call` has a region, the rest of the computation, run once per solution with the callee's outputs as arguments; `merk.disj` runs its branches in turn, each ending as the code around it does; `merk.each` runs a goal with more than one solution, such as a disjunction or a switch or if-then-else whose branches have more than one, whose solutions, given by `merk.solution`, go to one continuation region the branches share, so the goals after it are not copied into each; `merk.soft_ite` is an if-then-else whose condition has more than one solution, whose then part runs for each of them, given by `merk.solution`, and whose else part runs only if there is none, even when the then part fails; and `merk.commit` runs a goal for its first solution only, failing if there is none. Code generation emits each goal after a nondet one into its continuation, so the rest of the procedure ends up in the innermost region. A `merk` pass (`CodeGen/Outlining.cpp`) then outlines each continuation into a procedure, named after the one it came from with `.cont.` and a number, that returns `i1` "stop", with the values it uses from outside in an environment, and lowering sees only that explicit form: a nondet or multi procedure becomes a semidet one with no outputs that takes a `!merk.cont` and a `!merk.env` after its inputs; a solution is `merk.call_cont` of the continuation, then `merk.succeed`, which returns true if the continuation asked to stop; and failure, as in a semidet procedure, returns false or goes to the next branch of `merk.disj`. A region that only gives its arguments as its own solution is not outlined: the call passes on its caller's continuation, as a `musttail` call, so `member(out, in)` runs in constant stack (`CodeGen/nondet-tail-calls.m`).

```mlir
merk.proc @pairs(%l: !merk.term<"list.list(int)">, %k: i64) -> (i64, i64)
    attributes {determinism = #merk.determinism<nondet>} {
  merk.nondet_call @m.member_2_1(%l : !merk.term<"list.list(int)">) {
  ^bb0(%x: i64):
    merk.nondet_call @m.member_2_1(%l : !merk.term<"list.list(int)">) {
    ^bb0(%y: i64):
      %s = arith.addi %x, %y : i64
      %eq = arith.cmpi eq, %s, %k : i64
      merk.guard %eq
      merk.succeed %x, %y : i64, i64
    }
  }
}
```

- **Where a commit goes.** Determinism analysis records each goal's determinism as the goals around it see it, which has at most one solution for a goal with no outputs and for one where only the first solution is wanted. A goal that has at most one solution so seen but a part with more, such as a call of a nondet procedure, a conjunction with such a call, or a switch or if-then-else with such a branch or condition, is in `merk.commit`, which gives the values of the variables it binds; so is the body of a committed choice procedure or lambda expression. A disjunction with at most one solution so seen is an if-then-else chain already. Only the values that the code after `merk.each` or `merk.commit` uses stay in their solutions.
- **A soft cut's then part** is outlined as a continuation whose environment has one slot more, after the values it uses, which it sets on entry: that the condition has a solution. In place of `merk.soft_ite`, the slot is cleared and a `merk.disj` runs the condition, which gives its solutions to the then part, and then, once the condition has no more, the else part if the slot is still clear. mmc's high-level C back end does the same: in the C it generates for our test program, a flag in the environment struct in the procedure's frame is cleared before the condition, set first thing in the then part's continuation, and tested after the condition's call. The rejected alternative, a then part that returns whether it was entered alongside "stop", would change every continuation's type for one construct.
- **A commit's generator** is outlined too, into a procedure that takes an environment of the values it uses and slots for the solution: its first solution is stored there, and it stops. The code around the commit calls it as a semidet procedure and reads the slots.
- **Collecting solutions** (decided 2026-11-06). `merk.aggregate` folds a step over the solutions of a goal: its operands are the accumulators' first values; its generator gives solutions with `merk.solution`; its step takes a solution's values and the accumulators and ends with `merk.yield` of an `i1`, whether to go on, and the new accumulators; its results are the accumulators after the last solution or after a step said not to go on. The step runs on each solution as the generator gives it, in the generator's order, and backtracking into the generator does not undo it, which is the one thing Mercury cannot express; the operation succeeds exactly once. Outlining gives the generator and the step one environment, in the caller's frame: the values either uses, then a slot for each accumulator. The step becomes a continuation that reads the accumulators from their slots, writes the new ones back, and fails, so that the generator goes on, unless the step said not to, when it succeeds, which stops the generator. The generator becomes a procedure, as a commit's does, since a solution ends the procedure it is in; it is called in the condition of a `merk.ite`, since it fails when it has no more solutions and succeeds when stopped, and either way the code after it reads the results from the slots (`Dialect/Merk/aggregate.mlir`). Each accumulator is threaded through the steps and never copied, so `di`/`uo` accumulators such as `io` are sound, and a `muo` solution is used by its step before the generator backtracks over it.
  - **The library.** `solutions.unsorted_aggregate/4`, `unsorted_aggregate2/6` and `do_while/4` have no clauses: code generation makes each of their procedures, one per declared mode, a `merk.aggregate` whose generator calls the generator closure and whose step calls the step closure, with the closure's determinism, `det` or `cc_multi`; `do_while`'s step goes on if the closure gives `yes`, the others' always. Every mode has the same body, as every value but the closures is a word, of a type variable. The rest of `solutions` is Mercury on them: `unsorted_solutions` folds `list.cons` from `[]`, so its list is in the reverse of the order the solutions came in, as mmc's is; `solutions` sorts it with `list.sort_and_remove_dups` inside `promise_equivalent_solutions`, as the sorted list does not depend on that order; `aggregate` and `aggregate2` fold over `solutions`' list with `list.foldl` and `foldl2`. The `multi` modes of `solutions` and `unsorted_solutions`, which promise `non_empty_list`, have clauses of their own. mmc calls `unsorted_aggregate`'s and `do_while`'s steps in the order the solutions come, and `do_while` stops at the first `no` (`CodeGen/solutions-library.m`, run against mmc's output).
  - **Rejected.** A private builtin, `builtin_aggregate`, that the public predicates call: the three predicates are already folds over a generator's solutions, so they are the operation's own users, without hidden names or forwarding clauses, and the interface stays the manual's. `solutions.m` in plain Mercury on a mutable heap cell updated by impure `foreign_proc`s in a failure-driven loop: it needs no compiler construct, but allocates a cell for each collection, updates the heap destructively, which the collector's write barrier must then see, and needs `unsafe_promise_unique` for `di`/`uo` accumulators. The fold as C `foreign_proc`s: C cannot call the `tailcc` continuations, and it would tie the C code to the calling convention. An attribute that makes the step's flag optional: the steps that never stop yield a constant `true`, which folds away, and one form keeps the verifier and outlining simple.
- **Environments are in the frame that makes the call,** not on the heap: a continuation is called only while that frame is live, since nothing stores one, so nondeterminism allocates nothing. Its roots are in frames, but in memory, not in SSA values, so statepoints do not find them on their own; how they are recorded is under GC metadata and safepoints, below. A call that passes an environment of its own frame is not a tail call; one that passes on its caller's continuation is.
- **The structured form is kept for optimizations that need the whole procedure:** inlining a nondet callee into its continuation, so that `member(X, L), X > 3` becomes a loop over `L`; a commit over a search becoming a search that returns at its first match; and removing a continuation once a goal is known to have one solution. None is done yet.
- **Rejected: MLIRGen emitting the explicit form,** continuation procedures and environment operations, directly. It allows no optimization the structured form does not, since outlining produces it, but the reverse needs structure that would be gone; and one Mercury procedure would be spread over several `merk.proc`s, as would its tests.

### 5. Exceptions

Mercury's `throw` and `catch` use LLVM's zero-cost exception handling: `invoke` and landing pads. Statepoints support `invoke`, so exception edges keep precise roots. An exception that leaves a process body ends the process.

### 6. Parallel loops

A parallel loop is a counted loop: induction variable, inclusive bound, step. A `do` loop under a directive is one already (Language extensions, "Loops"); the other targets (the `fold_up` intrinsics and counted recursive predicates) are rewritten into one. MLIRGen builds it as `omp.wsloop` over an `omp.loop_nest`, with `omp.declare_reduction` for reductions, as Flang lowers `!$omp do`, with no `merk` operation in between. Outlining and the libomp calls come from MLIR's OpenMP-to-LLVM translation. In version 1, a parallel body may not allocate; the compiler checks this after inlining.

This is the transformation that experiment E2 applied by hand to mmc's generated C, where it ran 2× faster on 2 cores with a bit-identical result.

### 7. GC metadata and safepoints

- Calls use LLVM statepoints, so the collector can find and relocate every live heap pointer.
- Safepoints sit at calls and at allocation slow paths. Preemption forces a slow path by lowering the heap limit, so loops that allocate need nothing more; loops that do not allocate get `mrt.yield_check` on their back edge.
- Heap cells are headerless, so every stack map also records where each polymorphic root's `type_info` lives, and the compiler keeps that `type_info` live as long as the root.

Six points follow from how LLVM's statepoints work, found on 2026-11-06 and to be checked in chunk 3. Statepoints came from Azul's Falcon, an LLVM JIT tier for a JVM with a moving collector (2014–2015). Azul and GraalVM's Native Image, which compiles ahead of time as we do, use them in production, and the code is maintained: fixes in 2026 include relocations of constants and `alloca`s across blocks. Go's LLVM compiler, gollvm, uses a fork of the rewrite (`GoStatepoints.cpp`, BSD licence, last changed in 2024) for a collector that does not move, so it never relocates. It still shows two of the answers below working.

- **Which pointers are roots.** `RewriteStatepointsForGC` asks the function's `GCStrategy` which pointer types the collector manages. LLVM's built-in strategies say `ptr addrspace(1)`; gollvm's says every pointer. Ours must tell heap pointers from the other pointers a frame holds (continuations, environments, string literals, type descriptors), and the type is all it sees, so heap pointers move to `ptr addrspace(1)` and everything else stays in address space 0. Today every one lowers to plain `ptr`. Three consequences:
  - Static ground terms are globals in address space 0, so a static term used as a heap pointer needs an `addrspacecast`, which the rewrite does not track since it is a constant, as D6 needs. Code generation cannot emit an `addrspacecast` inside a static initializer, such as a static cell that points to another; gollvm's `RemoveAddrSpace` pass replaces those with `ptrtoint` and `inttoptr`, and we would do the same.
  - `merk.word`, the boxed value of polymorphic code, lowers to `i64`. A heap pointer held as an integer is invisible to the rewrite, so a word that may point into the heap becomes `ptr addrspace(1)` too, with unboxed integers and floats put in it by `inttoptr`, and the collector telling them apart by `type_info` as it does fields.
  - A tagged term is a pointer derived from its cell, which statepoints relocate correctly, but only if the tag is added on the pointer itself, by a GEP or `llvm.ptrmask`. A round trip through `ptrtoint` and `inttoptr`, as lowering does for constant words today, hides the base.
- **Roots in frame slots.** Statepoints track SSA values only. A heap pointer *stored* in a frame slot is not a root to them, and we keep some there: the environments of nondeterministic code (`merk.env_new`, a struct `alloca` in the caller's frame) and the slots callees write their outputs into. The fix is to give each live slot's address to the statepoint as a deopt operand: the stack map records it as a "Direct" location, a frame register plus an offset, which needs no relocation, since the slot itself does not move. The collector reads and updates the slot in memory, by the environment's `layout` attribute; since its address is passed to the callee, LLVM reloads it after the call. This is how gollvm records its `alloca`s, with a liveness analysis of slots and a pointer bitmap for each aggregate. A polymorphic value in a slot needs its `type_info` recorded as well.
- **`musttail` calls.** The rewrite turns `musttail call @f` into `musttail call @llvm.experimental.gc.statepoint(...)`, which the verifier rejects (tested 2026-11-06 with `opt -passes=rewrite-statepoints-for-gc`). A real tail call needs no statepoint, because it replaces the caller's frame, leaving nothing in it to scan, and the callee's own safepoints cover the arguments. So lowering marks every `musttail` call `"gc-leaf-function"`, which the rewrite skips; it still compiles to a `jmp`. A plain `tail call`, though, becomes a statepoint and loses its tail call (`callq` and `ret`), so with the collector on, LLVM no longer turns calls into tail calls on its own. Every tail call we need must therefore be a `musttail` from lowering, as last calls of nondeterministic code and tail recursion are now.
- **Holes of last call modulo constructor.** A `!merk.ref` lowers to the address of the hole, a pointer into the middle of a cell. Within one function, statepoints relocate it as a pointer derived from the cell, with `gc.relocate`'s base and derived pair. But a variant gets it as an argument, without the cell, and a cell has no header from which the collector could find its start, so the variant's own safepoints cannot relocate it. So a `!merk.ref` is two arguments, the cell's tagged pointer, which is a root like any other, and the hole's offset in bytes from that pointer, and `merk.ref_store` adds them; the variant's signature has a pair for each reference. Built 2026-11-08. Rejected: one LLVM struct of the two, as the statepoint rewrite does not take a struct that holds a heap pointer. The hole is null from the cell's allocation until it is filled, so a collection in between, as the variant's own allocations can start, finds no pointer there.
- **The hole's store and the remembered set.** Filling a hole is the one store into a cell after it is made. A collection between the cell's allocation and the store can promote the cell to the old generation, and the value stored, a cell the variant made after the collection, is young, so the store needs the write barrier that destructive updates and bindings have: if the hole's cell is old, the hole is recorded in the remembered set. Usually no collection has happened in between and the cell is still in the nursery, which a comparison with the nursery's bounds tells, so the barrier costs a compare and a branch.
- **Walking the stack.** `.llvm_stackmaps` holds one record per safepoint, found by the call's return address. The runtime builds a hash table from them at startup and walks a process's stack frame by frame, scanning what each frame's record lists. Mercury code is compiled with frame pointers (`"frame-pointer"="all"`) and the walk follows their chain. Frames without stack maps (C frames of the runtime, of `foreign_proc` code and of libomp) hold no roots, because the runtime's C++ holds no raw heap pointer across a safepoint, but the walk must get past them, and a chain breaks at a C frame built without frame pointers. So every call from Mercury into C records the last Mercury frame's stack pointer and return address in the process record, as OCaml does, and the walk jumps from there to the next Mercury frame.
- **Roots that only the optimizer makes.** Merk's liveness lists the values it sees live at each safepoint, with their types. At -O2 LLVM adds others: it moves a load of a cell's field past a call, so the loaded pointer is live there in place of the cell, and tail-recursion elimination makes a loop's phi of the arguments. The statepoint pass traces each root back to a value whose type it knows. Lowering tells it two more things, which it removes before the IR is printed or compiled:
  - The type of each monomorphic root argument, as a `"merk.root_type"` parameter attribute. A word argument takes the type of the `merk.from_word` that reads it.
  - The type of each field lowering reads, by the cell's type and the field's offset from the tagged pointer, as the module's `merk.field_types` metadata. A pointer loaded from a field of a cell of known type takes that field's type.
  - The type of each result of a monomorphic root type that a call makes, as a `"merk.result_types"` string attribute of the call, "position:index" for each (2026-11-13). Lowering notes it as its rewriter's listener when it replaces an op's result by a call's, or by a field of the struct a call returns, and the merk dialect's translation interface carries it to the LLVM call. LLVM may sink a call that only reads a pointer's bits, as a pure foreign function may, past the allocation that follows it, so the array the call reads is live at that safepoint, where liveness did not list it (`test/CodeGen/gc-root-call-result.m`).
  
  A static cell gives its type to a phi of it, as in a loop down a static list, but only if every bundle gives it the same type: equal ground terms of two types share one cell. Found 2026-11-12 by the codegen oracle, which stopped 70 of 120 programs at -O2 with "a root ... has no type at a safepoint" (`test/CodeGen/sunk-field-roots.m`). A polymorphic root the pass adds needs its `type_info`s too, which it takes from a bundle that lists the value with them. The optimizer merges equal values that had their own `type_info`s, as two words of one float hidden behind two typeclasses, so the pass takes the first list whose `type_info`s are all available at the call (`test/CodeGen/merged-type-infos.m`).

  A root the bundle does not list, and that is not a tagged term, is only updated: it is a base the rewrite keeps for a pointer into the same cell, which says what the cell holds. Most such roots are bases, but not all. LLVM computes the address of an array's elements once before a loop, and the rewrite carries it round the loop as a pointer derived from the array. When the array is a phi of two arrays, the rewrite also makes a phi of their bases, as it does whenever a phi's inputs have different bases, even if each input is its own base. Neither phi is in the bundle, and the derived one points 8 bytes into the cell. So the runtime moves a pair's update-only derived pointer whose base is in another slot by its offset from that base. Before the typed roots move, the slot holds `derived - base`, and after the update-only roots move, `base + offset` again (`runtime/roots.cpp`, `InteriorSlot`). Before this, the collector took the elements' address for a cell and stopped with "an update-only root whose cell nothing else reaches". Found 2026-11-13 by Life on sparse tiles with two places (`test/CodeGen/gc-interior-root.m`). Rejected:
  - Making the rewrite reuse a phi that is its own base. Then it would rematerialize the address after the safepoint, and the frame would have fewer roots. It is worth doing in LLVM, but other interior pointers it cannot rematerialize would remain.

  Such a base need not have a pair of its own. The rewrite relocates a value only where code after the safepoint uses it, and the code after the last safepoint before a store through the interior pointer may read the cell from the bundle's root, a different slot. The base is then named only as the interior pointer's base, and no phase moved it, so the pointer was rebuilt from the old cell's address and the store went to the freed copy. So after the update-only roots, the runtime also moves each interior pointer's base whose slot no pair moves (`VisitLoneBases`). Found 2026-11-17 by the Monte Carlo transport's credits: a count reset to 0 kept its value, and the backlog doubled at each credit until memory ran out (`test/CodeGen/gc-lone-base.m`).
  A phi or select of pointers into cells, as GVN's PRE makes of a field's address in a static term and in a cell, has no one cell to list (2026-11-25). Listed, the rewrite took it for a base, and the collector for the start of a cell of the type found through it, 24 bytes into the cell in `mandel-recover.m`, which a collection then copied from there. Left out, the rewrite made it a base phi of the cells, null for the static term, which is only updated, so nothing kept the cell. So when its pointers are the same distance into their cells, it becomes that distance into a merge of the cells, as before PRE, marked as a base for the rewrite, which would otherwise take a static cell's base to be null and make a phi of its own. The merge of the cells is then the one root, of their type, and the address is made again from it after the safepoint. Pointers at different distances, live at a safepoint, are not yet implemented.

  These cases arise from the optimizer by chance, and a program that has one fails by chance. So `-fdebug-dump-statepoints` prints the module after the rewrite, and from IR that `-emit-llvm-bc` wrote and `llvm-dis` printed, which keeps the notes above and says it is optimized, it runs the rewrite only: `test/CodeGen/Collector` holds such IR, written by hand, and checks what the rewrite makes of it. `read-back.test` checks that a module read back compiles to the same object file as its source. `-mllvm` passes options on to LLVM, as Clang's does, and both of merkc's pass managers, the optimizer's and the rewrite's, register LLVM's standard instrumentation, so `-mllvm -print-after=rewrite-statepoints-for-gc` shows the rewrite's own output, before the root types are found and dead code is removed, and `-print-after`, `-print-changed` or `-opt-bisect-limit` reach the optimizer's passes.
- **A frame that reserves room for its tail calls' arguments.** A `tailcc` function whose `musttail` call passes more stack arguments than it received reserves the difference, before it pushes the frame pointer, so that the callee's arguments can overwrite its own and its return address can move down. This happens when the callee takes more than six integer arguments, as a continuation with many outputs does. Its return address is then not next to its saved frame pointer, and nothing in the stack map says how far away it is. The call frame information does: in the function's body the canonical frame address is the frame pointer plus 16 plus the reserve. So the runtime, as it builds its table of safepoints, finds each safepoint's FDE through `.eh_frame_hdr` and runs its CFA instructions up to the call (`runtime/frame-info.cpp`). Lowering marks Mercury functions `uwtable`, so every one has an FDE, and a safepoint whose function has no rule giving the canonical frame address from the frame pointer is a fatal error. The walk reads a frame's return address at the frame pointer plus 8 plus the reserve, and its stack pointer as the frame pointer minus the stack size, less the reserve and the saved frame pointer. Before this, the walk took a word of the reserve for the return address, found no safepoint there and stopped, so the roots of every frame above were missed. At -O0, a statepoint's slot in such a frame also hit an assertion in X86's `getFrameIndexReferencePreferSP`, which only guarded the reserve; the reference from the stack pointer holds, since the stack size includes the reserve. Found 2026-11-12 (`test/CodeGen/tail-call-reserve.m`, `llvm/test/CodeGen/X86/statepoint-tail-call-reserve.ll`). Rejected:
  - Giving the slots from the frame pointer in such a frame. This was tried, and it leaves the return address where the walk cannot find it.
  - Having merkc compute the reserve from the signatures. That repeats the calling convention's lowering of arguments to registers and stack slots, which the back end decides.
  - Moving the return address down at the function's entry. That breaks the call frame information that unwinders and debuggers read.
  
  Two more frames the walk mistook for Mercury's, found the same day. An OpenMP region's outlined function is not Mercury code, but code generation makes a stack map record of any call with a deopt bundle. So its call of the region's procedure, whose bundle only marks it as in a region, was a "safepoint" in a frame with no frame pointer of its own. The statepoint pass now removes those bundles, and the walk of a worker's stack ends at the region's procedure. And `merk_gc_poll` called `CheckRoots` last with its own frame address, which the C++ compiler made a tail call that popped the frame `CheckRoots` then read.

### 8. Native code

The LLVM dialect is translated to LLVM IR, optimized by LLVM, and compiled by the normal LLVM back ends. The result is linked with the runtime library into one executable.

## Driver

The compiler is one program with two layers, as Clang and Flang are. The driver reads the command line, works out the jobs and runs them. The frontend, `-fc1`, compiles one module and is what the driver runs for each module. The command line follows Clang and GCC (`-c`, `-o`, `-O2`, `-g`, `-fopenmp`), so the compiler fits Make, Ninja and CMake and behaves like the C, C++ and Fortran compilers next to it; Mercury-specific options follow the same `-f`, `-W` and `-m` conventions. `merkc` and `libmerkrt` are working names for the binary and the runtime library.

Flang's driver cannot be reused as it stands. It is Clang's driver library, `clangDriver`, running in a Flang mode: the Fortran jobs are built in `clang/lib/Driver/ToolChains/Flang.cpp` and the options live in Clang's `Options.td` and `FlangOptions.td`, and a project outside llvm-project cannot add a mode to that library. We write a small driver on LLVM's Option library, imitate Flang's frontend layer, and run Clang's own tools for linking and offloading (Reuse from LLVM and Flang).

### Command line

| Option | Meaning |
| --- | --- |
| `-c`, `-S`, `-o` *file* | Stop after the object file or the assembly; name the output |
| `-fsyntax-only` | Parse and run semantic analysis only |
| `-O0` to `-O3`, `-Os` | Choose the MLIR and LLVM pass pipelines. Without one, code generation for an AMD GPU is at `-O2`, as Clang's linker wrapper compiles OpenMP's device code, since AMDGPU's code generation is not well tested at `-O0`; the passes before it are at `-O0` (`CodeGen/target.m`). For the same reason, the tests that run on a GPU (`-gpu.test`) build at `-O2` only, from 2026-11-11, while the other runtime tests build at `-O0` and `-O2`: our lowering is the same at both and the host's runs check it at `-O0`, and the GPU's `-O0` code took twice the stack and met AMDGPU's bugs, not ours |
| `-g`, `-gline-tables-only` | Debug information (Debugging) |
| `-fopenmp`, `-fopenmp-version=` | Read `%$omp` directives (Front end, Lexer) |
| `--trace-flag=`*name* | Compile in the trace goals whose `compile_time` condition needs `flag("`*name*`")`, as mmc's option of the same name (Lowering, "Deterministic and semidet code") |
| `-freceive-goal` | Read `receive` goals (Language extensions, "Processes and mailboxes") |
| `-fprocess-declarations` | Read `:- process` declarations (Language extensions, "Processes and mailboxes") |
| `--offload-arch=` | Compile target regions, with `-fopenmp`, and process kinds that run on a GPU, with `-fprocess-declarations`, for the GPUs named (Linking and offloading, below) |
| `--target=`, `-march=`, `-mcpu=` | Target triple and CPU |
| `-I` *dir*, `-module-dir` *dir* | Where interface files are searched for, and where they are written; Flang uses the same two options for `.mod` files |
| `-W`*name*, `-Wno-`*name*, `-Werror=`*name* | Per-message control, by the identifiers in Semantic analysis, Diagnostics |
| `-L`, `-l`, `-fuse-ld=`, `-static` | Passed to the link step |
| `-frtlib-add-rpath`, `-fno-rtlib-add-rpath` (the default) | Record the runtime libraries' directory, such as LLVM's offload library's, in the program, as Clang's option of the same name does (Linking, below) |
| `-MD`, `-MF` *file* | Write a Make-style dependency file listing the interface files read |
| `-mllvm`, `-mmlir` | Pass options to LLVM and MLIR |
| `-v`, `-###`, `-save-temps`, `-ftime-report` | Show the jobs as they run, print them without running, keep intermediate files, time each stage |

There are three ways in:

- **`merkc -c foo.m`** compiles one module. It reads the interface files of the modules `foo` imports, which must already exist, and writes `foo.o` and `foo`'s interface file. This is the mode for Make, Ninja and CMake; `-MD` tells them which importers to rebuild when an interface changes.
- **`merkc -o prog main.m`**, without `-c`, builds a program, like `mmc --make`. Starting from the modules named, the driver finds the modules they import, compiles what changed and links (Build mode, below).
- **`merkc -o prog a.o b.o`** only links.

### Build mode

- **Module graph from headers.** The driver reads only each module's `:- module`, `:- include_module`, `:- import_module` and `:- use_module` items, with the term reader (Front end), and finds source files by module name in the directory of the first source and the `-I` directories.
- **Interfaces before code.** Interface files are written in stages before any module is compiled, as the user's guide describes for mmc: a short interface for every module first, from its interface section alone, then the full interfaces, which need only the short interfaces of the modules imported. The reference manual does not forbid modules that import each other, and staging handles them without an order. After that, each compile needs only interface files, so all compiles can run in parallel (`-j`).
- **Rebuild only what changed.** An interface file is rewritten only when its contents change, as mmc does (user's guide), so editing the body of a predicate recompiles that module and relinks.
- **The standard library** ships compiled, with its interface files in the installation directory, which the driver adds to the search path.

### No grades

Melbourne compiles a whole program in one grade, and modules link only if all were compiled in the same grade (user's guide; Language extensions, Open terms). This design has no grades. The cost rule keeps each feature's cost in the code that uses it, so no option changes data representation or the calling convention, and modules compiled with different options link together: `-fopenmp` on one module leaves the others unchanged. Each interface file records the target triple and the compiler version, and the driver rejects a mismatch.

### Frontend (`-fc1`)

`-fc1` runs one action on one module. Its structure follows Flang's `Frontend` and `FrontendTool` libraries:

- **`CompilerInvocation`** turns the `-fc1` command line into option structures. Code generation options are listed in a `.def` file, as in Flang's `CodeGenOptions.def`.
- **`CompilerInstance`** owns the source files and provenance table, the diagnostics, the MLIR context and the output files.
- **Actions** are classes layered by how far they run, as Flang's are (`PrescanAction`, `PrescanAndParseAction`, `PrescanAndSemaAction`, `CodeGenAction`); ours start from reading the source, since there is no prescan, chosen by an `ActionKind` in `ExecuteCompilerInvocation`.
- **Diagnostics** go through our own engine (Semantic analysis, Diagnostics) with Flang's `message.h`. Flang's frontend uses Clang's `DiagnosticsEngine`, which would mean linking Clang's Basic library, so that part is not imitated.
- **Options** for the driver and `-fc1` are in one TableGen file, each marked for the driver, for `-fc1` or for both, as Clang marks its options for the driver and `-cc1`.

| Runs through | Actions |
| --- | --- |
| Source manager | `-E` (the source as the lexer reads it, which is the file unchanged), `-fdebug-dump-provenance` |
| Lexer | `-fdebug-dump-tokens`, `-fdebug-unparse-tokens` (every token's trivia and spelling, which is the file byte for byte) |
| Term reader | `-fdebug-dump-terms` (each item's term in canonical notation, or `error`) |
| Parser | `-fdebug-dump-parse-tree-no-sema` (implemented: the parse tree, one node or field per line), `-fdebug-unparse-no-sema`, `-fdebug-unparse-parenthesized-no-sema`, `-fdebug-unparse-exact` and `-fdebug-unparse-exact-minimal-layout` (implemented: Unparser and round-trip tests) |
| Desugaring | `-fdebug-dump-semantic-form` (implemented: each clause's semantic form, one goal per line; Front end, "Semantic form") |
| Name resolution, type, purity and mode checking | `-fdebug-dump-resolved-names`, `-fdebug-dump-types` (implemented: through purity checking) and `-fdebug-dump-modes` (implemented: through mode checking, with each inst definition and procedure) |
| Semantic analysis | `-fsyntax-only`, `-fdebug-unparse`, `-fdebug-dump-parse-tree`, `-emit-interface` |
| Code generation | `-emit-merk`, `-emit-mlir` (lowered to MLIR's LLVM dialect), `-emit-llvm`, `-S` and `-emit-obj` (implemented: Lowering and code generation, "What is lowered so far"; `-fc1` also reads a `.mlir` file they wrote), `-emit-mrt`, `-emit-llvm-bc` |

The unparser's exact, canonical and fully parenthesized modes (Front end, Unparser and round-trip tests) are chosen with `-funparse-mode=`. The `-fc1` layer with the source and parser actions comes first, in M1, because the round-trip tests run through it; the build mode and linking follow with code generation.

### Linking and offloading

- **Linking** goes through `clang` as the link driver. It is given the objects, the object files and libraries named on the command line (`.o`, `.a`, `.so`), the runtime library, `-fopenmp` when any module used it (so Clang links its OpenMP runtime), and the user's `-L`, `-l` and `-fuse-ld=` options, the libraries after the objects that use them (`Driver/compile.test`; `-l`, libraries and `-fuse-ld=` added 2026-11-24). Clang supplies the C start-up files, the C library and the sanitizer runtimes, as `cc` does for rustc and GHC. Implemented so far: without `-E`, `-S` or `-c`, the driver compiles each module to a temporary object file and runs `clang`, beside `merkc` or else on the `PATH`, with the objects, `--target=` if given, and `-L` for the `lib` directory beside `bin`, where `libmerkstd.a` and `libmerkrt.a` are, `-lmerkstd`, `-lmerkrt` and `-lm`, since the library's foreign code may call C's maths library; object files on the command line are linked too. With `-fopenmp`, `clang` is given `-fopenmp` too, so it links `libomp`, as Flang's driver does for any `-fopenmp` link; `-L` names its directory when it is not beside Clang. A program that loads the runtime libraries of the target's directory, `lib/`*triple* of the build or the install, where `libomp`, `libomptarget` and `libLLVMOffload` are, as a program of GPU processes loads the offload library, finds them through `LD_LIBRARY_PATH`, which names that one directory: the offload library finds the LLVM libraries it needs through its own run path. With `-frtlib-add-rpath` (or Clang's `--offload-add-rpath`) `clang` is given `-frtlib-add-rpath`, which records the directory in the program, so that it runs without `LD_LIBRARY_PATH`. Off by default, as in Clang and Flang: the path is absolute, so a program breaks if the install moves, and one copied to another machine points at a directory that may not be there (`Driver/process-images.test`; added 2026-12-18, on by default for an afternoon). LLVM's own runtime tests do either: offload's add `-Wl,-rpath` for each library directory to their compiles on Linux, and libomp's and flang-rt's set `LD_LIBRARY_PATH`, as merkc's lit tests do (`%libomp-env`, `%gpu-env`). `libmerkstd` is the standard library's modules that have an implementation so far, such as `io`'s output predicates, its reading of lines from the standard input and its exit status, which the runtime's `main` returns, compiled by `merkc` for the host when merkc is built; so a program for another target links only if it calls none of them.
- **Offloading** follows the jobs Flang's driver runs for `-fopenmp --offload-arch=`, which are Clang's for ClangIR too. With `-fopenmp --offload-arch=gfx1030` (a comma-separated list, or repeated), each source's object file comes from:
  1. host `-fc1 -emit-llvm-bc`, with `--offload-targets=amdgpu-amd-amdhsa`, so that its regions are offload entries;
  2. one device `-fc1 -emit-llvm-bc` per GPU, with `-fopenmp-is-target-device` and `-fopenmp-host-ir-file-path` naming the host bitcode, for the GPU's triple, which has its subarchitecture as Clang and Flang give it (`amdgpu10.30-amd-amdhsa`, from `llvm::AMDGPU::getSubArch`), with no `-target-cpu`;
  3. `llvm-offload-binary`, beside `merkc` or on the `PATH`, packages the device bitcode, one `--image=` per GPU;
  4. host `-fc1 -emit-obj -fembed-offload-object=` naming the package, from the host bitcode read back with `-x ir`, as in Flang: the module's triple and data layout are the compile's, the package goes into `.llvm.offloading` as Clang's `EmbedObject` puts it, and the module is optimized and compiled.

  The link is Clang's, with `-fopenmp --offload-arch=` and the `-O` given, which runs `clang-linker-wrapper`, which compiles the GPUs' code at that `-O`, or at `-O2` without one, as Clang's and Flang's links do: it extracts the device bitcode, links it with `libompdevice` and compiles it for each GPU, adds the code that registers it with the offload runtime, and links the host with `libomp` and `libomptarget`. `-L` adds library directories for the link, such as those of the OpenMP runtime when it is not beside Clang. `-v` is passed on to the link, so that Clang shows its own jobs, such as the linker wrapper's for the GPUs' code, as Flang's `-v` does. With `-c` the jobs stop after step 4; `-E` has no offload jobs; `-S` and GPUs other than AMD's are not supported yet. The link adds Merkurius's device runtime, `libmerkdevice-amdgcn.a` beside `libmerkrt.a`, bitcode for any AMD GPU that this build's Clang compiles from `runtime/device`, with `-Xoffload-linker-amdgcn-amd-amdhsa`, so that the linker wrapper links it into the device image beside `libompdevice` (Send and receive in a target region, As implemented). Not yet done, as Flang does: linking the device libraries (`-mlink-builtin-bitcode` with ROCm's `ocml` and the rest), which device code that calls maths will need, and `-flto=full` for the device compile.
- **Images of GPU process kinds** (docs/INPROGRESS.md, GPU processes without `omp target`, step 4b). With `-fprocess-declarations --offload-arch=`, each source first gets, for each GPU:
  1. device `-fc1 -emit-llvm-bc -fprocess-kernels`, for the GPU's triple and without OpenMP, with the GPU's defaults for its kernel's registers unless the program's options say otherwise (`-fgpu-process-waves=2 -fgpu-process-no-callee-saved` on gfx90a, none elsewhere; `defaultProcessWaves` and `defaultProcessNoCalleeSaved` in `tools/merkc/driver.cpp`, as Clang's driver gives a GPU's defaults to `-cc1`; Measurements, Shallow water, second order), which compiles a start `merk_process_<kind>` for each kind marked `on gpu`, which loads the kind's arguments from the process's words and calls its predicate, and `merk_process_dispatch`, which starts a kind by its number, its place among the module's kinds marked `on gpu`; it keeps only what `merk_process_dispatch` reaches, and hides it all; its bitcode is named `.o`, so that Clang hands it to the linker as it is;
  2. `clang --target=amdgcn-amd-amdhsa -mcpu=<gpu> -flto -O2`, which links the image, a shared object, from it, `merk-process-start-amdgcn.o` (the start object, which defines the image's one kernel, `merk_place`, and libc's RPC client and `merk_device_number`, so that LTO exports them), `libmerkdevice-amdgcn.a`, and libc and libm for the GPU, which Clang finds beside itself. It optimizes at the `-O` given, or else at `-O2`, as the linker wrapper does for OpenMP's device code: AMDGPU's code generation is not well tested at `-O0`, and fails at `-O0` and `-O1` on a `musttail` call in divergent control flow (LLVM bugs to report, below).

  The host's compile, the object's or with `-fopenmp` the host bitcode's, gets `-fembed-process-image=<gpu>:<image>` for each, and embeds the image of a module that has such kinds as a constant, which a constructor registers with the runtime (`merk_register_process_image`), with the names of its kinds in the order that numbers them. The link is the host's alone without `-fopenmp`, and adds `-lLLVMOffload`, through which the runtime launches the kernels (step 4c). A module without such kinds gets an image without kernels, which its host compile leaves out.

#### LLVM bugs to report

Bugs found in LLVM, to report upstream once checked against its main branch. Each was searched for among the GitHub issues when it was found.

- **AMDGPU: whole-wave functions refused on HSA, and asserting at -O0** (found 2026-11-14, worked around here, `llvm/lib/Target/AMDGPU/SIISelLowering.cpp`, `SIFrameLowering.cpp`). A function of the `amdgpu_gfx_whole_wave` calling convention, called by `llvm.amdgcn.call.whole.wave`, runs on every lane of the caller's wave and keeps the inactive lanes of the VGPRs it uses, which is what a GPU process's one lane needs to copy with its wave (device/wave.ll). On `amdgcn-amd-amdhsa` instruction selection stopped with "unsupported non-compute shaders with HSA", as for every graphics calling convention; it is now let through for this one. At -O0, the fast register allocator spills SGPRs to lanes of a VGPR with WWM spills, which need a register for a copy of EXEC, and `determineCalleeSaves` asserted "Whole wave functions can use the reg mapped for their i1 argument"; the assertion is dropped and a register is reserved as for any function, redundant since EXEC is all ones in the body (`test/CodeGen/AMDGPU/whole-wave-functions-hsa.ll`). Not handled: a whole-wave function keeps the inactive lanes of VGPRs, not of AGPRs, which at -O0 held a spilled VGPR on gfx90a; ours say `"amdgpu-agpr-alloc"="0"`. Clang has no attribute for the calling convention. No issue matched; to report with the fix, or with the i1 register used for the copy.

- **AMDGPU: lane intrinsics of i8 and byte vectors stop SelectionDAG** (found 2026-11-13, fixed here, `llvm/lib/Target/AMDGPU/SIISelLowering.cpp`, `lowerIllegalLaneOp`). `llvm.amdgcn.readfirstlane` takes any type, and i1 and i16 work, as legal types that reach `lowerLaneOp`, but i8 stopped with "Do not know how to promote this operator!" and `<2 x i8>` and `<4 x i8>` with "Do not know how to split the result of this operator!": an illegal type goes to `ReplaceNodeResults`, which had no case for lane ops. They are now done on the integers of their size, in 32 bits if narrower (`test/CodeGen/AMDGPU/lane-op-illegal-type.ll`). GlobalISel still fails: `<2 x i8>` asserts "invalid extend/trunc" in `MachineIRBuilder::validateTruncExt`, and `<4 x i8>` did not finish in two minutes; not fixed, as Merkurius uses SelectionDAG. No issue matched. A fix to send upstream, and the GlobalISel failures to report.

- **AMDGPU: "failed to annotate CFG" on a `musttail` call in divergent control flow** (found 2026-11-10). `llc -O0` or `-O1` for `amdgpu10.30-amd-amdhsa` stops in `SI annotate control flow` on this, which `llvm-reduce` made from a GPU process's kind; `-O2` compiles it. Issue 170830 is the same error from a `callbr`, not this. Not reported. It met GPU processes' code at every `-O` once tail calls joined procedures of different types; their branches are now uniform (calling convention, "A GPU process's code runs on one lane"), which is correct in its own right, as a process runs on its wave's first lane, and `SI annotate control flow` then has no divergent exit. In OpenMP target code an explicit `-O0` or `-O1` still meets it, as LLVM's bug, not worked around: of the GPU tests' programs, `omp-target-arrays.m`, `omp-target-receive-ring.m`, `omp-target-two-nodes.m` and `omp-target-team-arrays.m` do not link at `-O0` (the GPU tests now build at `-O2` only).

  ```llvm
  define void @f(i64 %0, double %1, ptr %2, ptr %3) {
    %5 = icmp eq i64 %0, 0
    br i1 %5, label %6, label %9
  6:
    %7 = icmp eq i64 %0, 0
    br i1 %7, label %9, label %8
  8:
    musttail call void @f(i64 0, double 0.0, ptr null, ptr null)
    ret void
  9:
    ret void
  }
  ```

### Example

The running example (Front end) built as a program. This is the intended output, not output from a working compiler; `<install>` is the installation directory.

```text
$ merkc -### -fopenmp -O2 -o sumsq sumsq.m
 "merkc" "-fc1" "-triple" "x86_64-unknown-linux-gnu" "-emit-obj" "-O2" "-fopenmp"
   "-I" "<install>/lib/mercury" "-module-dir" "." "-o" "/tmp/sumsq-3f9a1c.o" "sumsq.m"
 "clang" "-fopenmp" "-o" "sumsq" "/tmp/sumsq-3f9a1c.o" "-L<install>/lib" "-lmerkrt"
```

- `sumsq` imports only standard library modules, so there is one compile job; their interface files come from `<install>/lib/mercury`.
- The job writes `sumsq`'s interface file into `.`, though nothing imports it.
- Without `-fopenmp`, both jobs lose the flag, the `%$omp` line stays a comment, and the program links without the OpenMP runtime.

## Debugging

Programs carry standard DWARF debug information, so gdb, lldb, IDE debuggers, `perf` and sanitizers work on them. Melbourne's own debugger and deep profiler are non-goals; the standard tools take their place. The links to the source survive because locations come straight from the parse tree and MLIR carries them through every stage, whereas Melbourne's high-level C grades pass through C. MLIR's LLVM dialect has the DWARF attributes needed: compile units, subprograms, local variables and composite types. Flang's `AddDebugInfo` pass, which attaches them to FIR, is the model.

### What maps to what

| Mercury | DWARF |
| --- | --- |
| Module | Compile unit and source file |
| Procedure, one per mode of a predicate | Subprogram named like `add_square/4 (in, in, in, out)`, with a mangled linkage name |
| Goal | Line-table rows at the location of the parse-tree node it came from |
| Variable | Local variable under its source name. The numbered versions that desugaring makes of a state variable, such as `Acc_0` and `Acc_1` for `!Acc`, are one variable, `Acc`, with a different value at different points |
| `int`, `float`, `char` and the sized integers | Base types |
| Any other type | A word described as an opaque value named by its Mercury type, and printed by a debugger script |
| A suspended process's stack | Unwound by a debugger extension; DWARF alone cannot find it |

### Three tiers

1. **Line tables (M1).** Every `merk` operation already carries the location of its parse-tree node (Semantic analysis, Mapping to `merk`). Lowering keeps locations through rewrites, using fused locations when it merges operations, and gives each procedure a subprogram. MLIR's `ensure-debug-info-scope-on-llvm-func` pass creates minimal subprograms for exactly this. This gives breakpoints by Mercury file and line, stepping, Mercury backtraces, and source lines in `perf` profiles and sanitizer reports.
2. **Variables (M2).** MLIR generation ties each SSA value to its Mercury variable through debug-value records, using the `NameLoc`s it records. Primitive types are described directly.
3. **Terms and processes (M4).** A term is a tagged word whose low bits select the constructor. DWARF has no ready way to describe that, since its tagged unions select on a field's value, and MLIR's debug attributes do not cover them anyway. So, as Go and Rust do, we ship debugger scripts: LLDB data formatters and GDB pretty-printers that call a runtime routine to print a term from its type descriptor, the same descriptors `io.write` uses. A polymorphic variable's script finds its type info in the hidden type-info variable beside it. A second extension lists processes and unwinds the stacks of suspended ones, which no OS thread holds; Go's `runtime-gdb.py` does the same for goroutines.

### Example

The running example (Front end) compiled without `-fopenmp`, with a breakpoint in `add_square`. This is the intended session, not output from a working compiler; line numbers are those of the fragment.

```text
(lldb) breakpoint set --file sumsq.m --line 10
Breakpoint 1: where = sumsq`add_square/4 (in, in, in, out) at sumsq.m:10
(lldb) run
   9   add_square(A, I, !Acc) :-
-> 10      array.unsafe_lookup(A, I, X),
   11      !:Acc = !.Acc + X * X.
(lldb) frame variable
(array(int)) A = array([1, 2, 3, 4])
(int) I = 0
(int) Acc = 0
(lldb) thread backtrace
  * frame #0: add_square/4 (in, in, in, out) at sumsq.m:10
    frame #1: int.fold_up/5 (in(pred(in, in, out) is det), in, in, in, out)
    frame #2: sum_squares/3 (in, in, out) at sumsq.m:5
    frame #3: main/2 (di, uo)
(lldb) next
-> 11      !:Acc = !.Acc + X * X.
(lldb) frame variable X Acc
(int) X = 1
(int) Acc = 0
```

- **`A` prints as a Mercury value** through the term formatter, while `I`, `X` and `Acc` are base types.
- **`Acc` is one variable.** At line 10 it is `Acc_0`; after line 11 it would be `Acc_1`, the procedure's result.
- **Execution order.** Line 11 holds two goals, `#3` (`V_1 = X * X`) and `#2` (`Acc_1 = Acc_0 + V_1`), run in the order the `ProcInfo` gives. `V_1` is a compiler-made variable and is not shown.
- **With `-fopenmp`,** the calls of `add_square` run on OpenMP worker threads, and their backtraces end in the outlined parallel region of `sum_squares`, as in C and Fortran.

### Mercury-specific behaviour

- **Stepping follows execution order.** Mode analysis reorders conjunctions, so stepping can jump between lines even without optimization, much as in optimized C. The order is part of the program's meaning, so it cannot be turned off; the line table makes the jumps explainable.
- **Nondeterminism.** Continuation passing (Lowering, Nondeterminism) puts continuation frames in backtraces. A debugger command that lists live choice points is a later addition.
- **Tail calls.** Loops written as tail recursion leave no frames, as loops in C leave none.
- **The moving collector.** The statepoint rewrite must keep variable locations right for the pointers it relocates. This is a risk to test early, with GC torture mode switched on.
- **Optimized code** degrades as in any LLVM compiler: variables may show as optimized out, and inlined procedures appear as inlined frames.

## Runtime system

The runtime gives each process its own stack, heap and mailboxes, schedules processes M:N over one worker thread per core, and never stops every process at once. It is written in C++, like the compiler, and linked into every executable. So far `libmerkrt` (`runtime/`) is only the program's C `main`, which saves a copy of the environment, for the `run_time` conditions of trace goals (`merk_env_at_start`), calls `merk_main` and returns exit status 0, `merk_uncaught_exception`, which reports an exception and exits with status 1, and the array functions, which allocate with `malloc` and never free, and report an index out of range (Lowering and code generation, "What is lowered so far"); output goes through C's stdio, which is flushed when the program exits.

### Processes and scheduler

- **Process record:** identifier, stack, heap, mailboxes, links and monitors, reduction budget, scheduling state.
- **Stacks (decided 2026-11-04):** each process has a native stack of a fixed size that never moves, a slot of an `mmap` with `MAP_NORESERVE`, a growing run of slots for each size, committed by the kernel a page at a time as it is touched. Its size is given when the process is spawned (Language extensions, "Processes and mailboxes"), with a default of 64 MB, and is rounded up to a size class, each with a free list, so that spawning a process reuses a slot without a system call. Suspension can happen anywhere: in `receive`, at a preemption check, or at a GC. Since a stack never moves, C frames, `alloca`s and `sret` slots on it are safe, and foreign code and libomp run on it directly. A slot that recursed deeply keeps its pages until they are released with `MADV_DONTNEED`.
- **Stack overflow:** a procedure on a cycle of non-tail calls compares the stack pointer with the process's limit on entry, and overflow ends that process with an error, which its monitors see. A tail call does not grow the stack, so for the stack alone loops and tail recursion would need no check (they have one for preemption). Separate compilation cannot see a cycle through another module or through a closure, so a procedure that makes a non-tail call out of its module or to an unknown procedure is checked as well; a leaf, or a procedure that calls only unchecked procedures of its module, is not. The runtime's walkers (`io.write`, generic `unify` and `compare`, the message copy) check the same limit, since they recurse on a term's depth. The limit lies a margin above the bottom of the slot, which costs only address space until touched, for the frames that are not checked and foreign code. Foreign code that goes past the margin is not caught.

Measured on x86-64 in a C model, 2026-11-04: a stack touched once costs 8.25 KB in a 64 MB slot (a page and 4.25 KB of page tables, which stacks this far apart do not share), 6 KB at 1 MB and 4.1 KB at 64 KB, and about 2 µs for the first touch. A million slots of 64 MB took 61 TB of address space, in one `mmap`. Switching stacks and callee-saved registers took about 6 ns each way. Erlang's process is about 2.7 KB, so we expect about 10 KB with a heap and a record, which is three to four times as much, in exchange for stacks that need no copying.

The check is added to LLVM IR after the optimizer (`AddStackChecks`), since that is where the calls that remain can be seen: a recursion LLVM turned into a loop needs none, and a procedure inlined into its caller cannot take its check away. A cycle may go through tail calls, so the components of the call graph count them, but only a caller that makes a call that is not a tail call in its component is checked, as every cycle that grows the stack has one. A procedure that may leave the module through tail calls counts as unknown to its callers. A thread that runs no process has a null limit, and passes. The first process has the limit of its thread's stack until it has a process stack.

Rejected:

- **The check at a procedure's start in the MLIR lowering,** before the optimizer, as first built. It stopped LLVM from turning `fib(N - 2)` into a loop, and naive Fibonacci took 2.3 times as long, against 1.37 afterwards.
- **Growing a small stack by copying**, as first planned here and as Go does. Relocating a stack needs every pointer into it, and LLVM's stack maps list only GC roots, not the addresses of `alloca`s, `sret` slots and saved frame pointers, and foreign frames have no maps at all. Go can do it because it owns its compiler.
- **Guard pages** as the way to find an overflow. They cost nothing at run time, but each splits the mapping, and at Linux's default `vm.max_map_count` of 65530 `mprotect` failed at 32,754 processes. Raising the limit needs administrator rights, and users must be able to run these programs without them.
- **Segmented stacks** (LLVM's `split-stack`), which grow without copying and start smaller. Untried with `musttail`, and a hot call on a segment boundary is slow, the reason Go and Rust left them.
- **Scheduling:** one worker thread per core, each with a run queue, plus work stealing.
- **As built, 2026-11-08** (`runtime/process.cpp`): a worker for each core, or `MERK_WORKERS`, runs each process until it blocks, with a queue for each worker and stealing, and a lock for each mailbox (How the scheduler was built). `main` is a process too, on a 64 MB stack. A process that ends closes its mailboxes, and the program ends when `main` does, whatever others are doing: its meaning is what `main` does, and a forgotten server should not keep it alive. Only a mailbox's owner receives from it. Rejected: *any process may receive*, since a send would have to find waiters for each mailbox, and two receivers on one mailbox have no order. *Waiting for every process at the end of `main`*: one process waiting for ever would keep the program alive. The runtime calls a closure through a small assembly stub, which restores the stack pointer as the tail calling convention's callee may pop from the stack.
- **Preemption:** rides on the check of the stack's limit, as Go's does. A ticker thread, started with the first spawn, wakes every 10 ms; if a process waits for a worker, it stores a value above any stack in each worker's `merk_stack_limit`, so that the next check fails and its slow path, `merk_stack_limit_passed`, yields. The same check finds a stack overflow. It is added after LLVM's optimizer to the procedures that need it for the stack, to any on a cycle through tail calls or that tail calls unknown code, and to the header of each loop LLVM made, where a heap address moved out of the loop is taken again after the check. The ticker also fires timers when every worker is busy. A process in a target or parallel region does not yield, as libomp ties those to the thread. **Rejected: lowering the heap limit, with `mrt.yield_check` on loops that do not allocate,** as first planned. That is two mechanisms, a process would also have to be able to move at every allocation, including the runtime's own in C++, which keep thread-local addresses across calls, and a tail recursion needs a check for the sake of the other anyway.
- **Blocking work:** I/O should not block a worker. Built on a pool of threads, as Erlang's dirty schedulers do: the process moves to one of them for the call (OpenMP cooperation). The operating system's asynchronous interface is not used so far.
- **Timers:** planned as a timer wheel for each worker; built as one binary heap under a small lock, as nothing has needed more.

#### How the scheduler was built

Done 2026-11-08, as route step 3, chunk 2. The order, and what was decided on the way.

**Where it starts.** A program is one process. Each OS thread has a heap in
thread-local storage (`merk_heap`). Mailboxes have one global lock and a
condition variable, and a receive blocks its OS thread. An uncaught exception
ends the program. `spawn`, links and monitors do not exist.

**Steps,** each its own commit, tested on the CPU first, in the order built:

1. **A process's context.** A record for each process, with its heap's pointer
   and limit (`runtime/process.h`). `merk_heap` holds the running process's
   heap, saved to its record when another runs. `main` is the first process.
   Nothing else changes. Done.
2. **Stacks and switching.** Slots with `MAP_NORESERVE`, size classes with free
   lists, and a switch of stack and callee-saved registers, x86-64 only so far
   (`runtime/stack.h`), are done. Each size class maps a growing run of slots
   rather than one mapping for all, since a limit on the address space can
   refuse a large one, and it then asks for less. The limit check is done too,
   added after LLVM's optimizer. Done.
3. **`spawn` on one worker.** Done. A process runs a closure on its own stack,
   and `main` is one too, on 64 MB. The program's first thread runs them all,
   each until it blocks: `receive` switches to the next runnable process, and
   the thread spins and then sleeps when there is none. A send wakes the
   mailbox's owner. Only the owner receives from a mailbox, as with Gleam's
   subjects, since a send must know whom to wake and two receivers would have
   no order; it closes when its owner ends. The program ends when `main` does.
   A heap starts at 4 KB and doubles. Node connections and device bridges stay
   OS threads, which wake processes. Benchmark: `benchmarks/processes`.
4. **Workers.** One for each core or `MERK_WORKERS`, started as there is work
   for them, so a program that spawns nothing has only its first thread. Done
   so far: reading the heap's address again after a call (D1), and several
   workers under the one lock, with one run queue. A worker with nothing to run
   does so on its thread's own stack, since another may resume the process it
   last ran. A process in a target region stays on its thread and blocks it, as
   libomp ties the region to the thread. Each worker now has a run queue with
   its own lock, and steals half of another's when its own is empty. Timers are
   a binary heap under one small lock, rather than a wheel for each worker, which
   has not been needed. Each mailbox has a lock, each process a lock for whether
   it is asleep, and names and free slots one more. A process's messages are
   stamped from its own count, as the design has it. Slots are in chunks that
   never move, so that finding one takes no lock. Measured 2026-11-08 before the
   locks were split: at 24 workers over half the 3.84 million acquisitions of the
   one lock were contended, with about 10 threads waiting on it at any time. Why 16 independent pairs still did not scale
   was found on 2026-11-08: a fragment took a 4 KB chunk for every message, so
   each message cost a page fault, 85% of a round on one worker, and with many
   workers the faults contended in the kernel. Chunks now start at 256 bytes and
   double. Lock-free queues are not needed for now: to be measured again if many
   senders to one mailbox show the lock.
5. **Preemption.** Done, through the check of the stack's limit (design
   document, Processes and scheduler). A ticker thread, started with the first
   spawn, makes the running processes yield every 10 ms if another waits. Still
   to do: a compile option to leave out what only preemption needs, for programs
   that do not spawn.
6. **Ending a process.** Each piece its own commit. Done: an uncaught exception
   or a stack overflow is reported and ends only its process; in `main`, on a
   thread with no process, or in a target or parallel region it ends the
   program. `throw` and `catch` are not needed first (decided 2026-11-08): a
   process has nothing to unwind, and until they exist the exit reason is the
   exception's text, which becomes a `univ` with them; `down_reason` is abstract
   so that programs do not change. Monitors are done (design document, Exceptions,
   links and monitors), on one node. Links are deferred (decided 2026-11-08): two monitors give the same two-way message, and they can be added later if something needs them. `request` is done, so this step is. Monitors
   across nodes are done too (2026-11-22); a monitor of a GPU process
   reports that it is not supported yet.
7. **What blocks.** Each piece its own commit. Done: target regions and parallel
   regions, on a blocking pool, the latter with the claim of a team's size
   (design document, OpenMP cooperation). Blocking I/O is done too, by the same
   move: `listen`, `connect`, `lookup`, and reading the standard input when it
   would wait. Not moved: a send to another node when its socket is full,
   whose write blocks its worker for up to a tick time. Node
   connections stay OS threads, which wake processes.
8. **The GPU with processes.** Done: a region's launch does not hold a worker
   (step 7); regions of several processes at once on one device, with
   `device(N)` (`process-target-many.m`); and benchmark modes `cpu-process` and
   `gpu-process`, `main` against a process of its own node. The numbers are
   in the design document. Not a worker's job: the send ring, if it is built
   (The send ring), since workers may all be busy. Regions on
   several devices at once are the same code, but need a machine with two GPUs
   to run.

**Decisions:**

- **D1, how code reaches the current process's heap.** A process moves between
  OS threads, and LLVM may keep the address of a thread-local variable across a
  call within a function, so after a switch to another thread it would use the
  old thread's. Options: (a) a register reserved for the context, as GHC's
  `BaseReg`, which is the fastest and which foreign code keeps if it is
  callee-saved, but needs a calling convention and changes to the back end for
  each target; (b) a hidden argument to every procedure, which needs no back-end
  change but costs a register and every signature; (c) keep the thread-local
  variable, and have lowering read its address afresh after each call, through
  an operation LLVM cannot merge, which is the smallest change and costs a read
  after each call. Chosen (the user, 2026-11-08): (c) first, measured at the
  nrev gate, leaving (a) for later. Built: compiled code calls a stand-in,
  `merk.heap_address`, which LLVM knows reads only inaccessible memory, so that
  its calls merge unless something between them may write that memory, as a call
  that can switch the process may. `llvm.threadlocal.address` would be merged
  across such a call. The stand-in becomes that intrinsic after the optimizer,
  and nothing after the optimizer merges the reads across calls. Inline assembly
  would have needed each target's thread-pointer sequence. nrev did not change.
- **D2, spinning under the scheduler.** Decided: a worker with an empty queue
  spins for the same 50 µs, with a yield, before it sleeps.

### Message passing

- **Mailbox handle:** process identifier, mailbox index and generation number. Handles are values, never pointers into another heap.
- **Send:** find the receiver, deep-copy the message into a fresh heap fragment, and push the fragment onto the mailbox's lock-free multi-producer queue. Wake the receiver if it is waiting. The receiver's heap is never locked.
- **Arrival order:** each message is stamped, as it is queued, with the receiving process's arrival count, taken with one atomic increment by the sender. The stamps order messages across all of a process's mailboxes.
- **Receive:** in each mailbox of the selector, find the oldest message its case accepts: the head of the queue for `selecting`, or the first message for which the selector succeeds, scanning in arrival order, for `selecting_matching`. Take the candidate with the lowest stamp, if it was queued before the mailboxes were looked at; one queued while they were looked at may be younger than a message that arrived in a mailbox already looked at, so they are looked at again. The matched fragment joins the receiver's heap and is merged at its next GC. Unmatched messages keep their order. A process waiting in `receive` is woken by a send to any of its mailboxes.
- **Mailbox lifetime:** a mailbox lives until `close_mailbox` or the owner's exit. Closing it drops its queued messages and makes its handle dead.
- **Dead mailboxes:** a send to a handle whose generation no longer matches, or whose process has exited, is dropped. This is what discards late replies. Generations make handles of closed mailboxes dead forever, even when the mailbox's slot is reused.
- **Cheap mailboxes:** every `request` creates one, so creating and closing a mailbox must cost about as much as a small allocation: a slot in the owner's mailbox table and a new generation number.
- **Observability:** a process can read its own queue lengths, since non-blocking send gives a slow consumer no backpressure.
- **Later:** remember a scan position for repeated selective receives on the same reply, as BEAM does.
- **So far** (2026-11-07, `runtime/mailbox.cpp`): a program is one process, so one table of mailboxes, one lock and one condition variable on the monotonic clock serve every mailbox, and a receive that waits blocks its thread on the condition variable. A mailbox is a queue of messages, each in a fragment of its own, which is never freed until the collector merges fragments. `send` copies the message by its `type_info` before taking the lock, as the collector will trace (Type descriptors): a constant, number or character is its word, a string and an array are copied, an array's elements by its element type, and a cell field by field with its tags, the secondary tag too, the last field of the term's own type in a loop rather than a call, so that a long list uses no stack. A closure or a value of an existentially typed constructor cannot be sent to another node yet, and the runtime reports them. A closure is copied by its layout. An existentially typed constructor's hidden fields are copied too: a type_info cell by its descriptor, and a typeclass_info by its method table's shape. Each queued message has a stamp, its place in the order of arrival over all mailboxes, and a count of arrivals and closes lets a receive over a selector wait for any of its mailboxes on the one condition variable. A receive over a selector reads the last stamp given before its cases look, and takes the oldest message they find only if its stamp is not later; otherwise they look again, from where they stopped, and the next look takes that message or an older one, so it ends even while another thread sends. Taking it at once lost the order under a concurrent sender: 1 arrived in the first mailbox after it was looked at, 2 in the second before it was, and 2 was taken first (`CodeGen/process-selectors-sending.m`, found by `MailboxTest.SelectorTakesTheOldestWhileSending`, which failed about 3 runs in 100; 2026-11-07).

### Memory management

- **Per-process heap:** a bump-pointer nursery and an older generation. Minor collection copies survivors out of the nursery; major collection compacts the old generation.
- **Collection runs in the owning process,** at its safepoints, with no global pause.
- **Roots:** the process stack (from stack maps), message fragments received but not yet merged, and the process record.
- **Write barrier:** destructive updates (array `set`, mutables, `store`) record old-to-young pointers in a remembered set. Immutable terms need no barrier.
- **Large objects** (big arrays, long strings) live in a separate space and are never copied by minor collections.
- **Process exit** frees the whole heap at once. Built 2026-11-08: a process has one list of chunks, its heap's and those of the messages it has read. A message's chunks become its reader's at the first read, even if the message stays in the mailbox, as a selective receive looks at messages without taking them. Rejected: freeing a message's chunks when it is removed, since the value it was read for may still be in use.
- **Static data** (ground terms, type descriptors, string literals) is outside every heap and never traced.
- **So far** (2026-11-04): a heap for each thread rather than each process, in chunks that are never freed, and large blocks of their own (Lowering, "What is lowered so far", The heap). Where a process's heap pointer and limit live is decision D2 of `INPROGRESS.md`, made with chunk 2's context switch; until then they are thread-local, which keeps the threads of OpenMP regions apart, and only `mrt.alloc`'s lowering and `runtime/heap.h` read them.

**How the collector finds pointers: by type (decided 2026-11-04).** Heap cells have no header, as in the type representation above. The collector and the message copy know a cell's layout from its type: the type of each root comes from the stack maps, which record where each polymorphic root's `type_info` is, and the type of each field from the type descriptors. Forwarding marks during a copy live in a side bitmap, one bit per heap word, and the to-space is scanned through a work stack of typed fields, since it cannot be scanned linearly.

Two alternatives were measured in a C model (experiment E7) and rejected:

- **A header word per cell**, giving its size, which fields are pointers and its constructor, was the first recommendation: a simple Cheney collector and deep copy that need no types, a self-describing heap for debuggers, and room for the secondary tag. It was rejected for its size. It makes a list cell 24 bytes instead of 16, a tree node 32 instead of 24, and a list of pairs 48 instead of 32 per element, and that cost is paid by every program on every traversal once its data leaves a cache: +16% on a large list, +50% on a large tree, +45% on a list of pairs, up to +50% on building, +11% on nrev and +17% on polymorphic nrev, where the header's pointer bits come from a `type_info` at run time. Its advantages are engineering effort, paid once; its cost would be paid on every run.
- **Pages of cells of one shape** (a big bag of pages), with the shape in the page table, keep the headerless size and need no types to trace, and segregating cells by shape even made a list of pairs 22% faster to sum. They were rejected because polymorphic code knows a cell's shape only at run time, so it must choose among bump pointers there (+36% on polymorphic nrev), and because every heap needs a page for each shape it uses, which with a heap per process is the wrong cost for many small processes.

What the choice costs instead: a `type_info` must be findable for every polymorphic root at every safepoint; the tracer is type-directed, with descriptors for every type; and `send`, which must not overwrite the sender's cells, copies by the message's `type_info`, which it receives as a hidden argument anyway. `mrt` hides the layout, so the decision can be revisited: the nrev gate of chunk 1 measures it again on our own compiler.

How the collector finds roots in the stack, and the four points it rests on (which pointers are roots, roots in frame slots, `musttail` calls, walking the stack), is under Lowering, "GC metadata and safepoints". Two alternatives were considered and not chosen:

- **Walking the stack with the DWARF unwinder**, as gollvm does: every call becomes an `invoke`, its stack map is attached to the landing pad as its type info, and the runtime finds it through the unwinder's tables. It gets past C frames for free, since they have unwind tables too, but each frame costs a table lookup and an unwinder step, and every call must be an `invoke`. Frame pointers cost a register in each frame but make the walk a chain of loads. If the record kept on calls into C proves fragile, this is the fallback.
- **Environments on the heap** would make their roots ordinary heap fields, but every choice point would allocate, which the frame keeps free, and a continuation never outlives the frame that made it.

#### Closures that say what they captured

Done 2026-11-08. The first thing the collector needs: `spawn` and `monitor` do not share cells with another process, and closures can be sent between the processes of a node. A monitor's function is copied only if the watcher's mailbox is another process's, so `request` costs no copy.

**Before it.** A closure's cell is the entry's code, the number of
captured values, and the values, a word each. The captures are, in order, the
type_infos and typeclass_infos, and then the values. Nothing says what a value's
type is, and entries cannot say: `<symbol>$closure<N>` is shared by every
closure of a procedure with N captures.

**As built:**

- **Word 1 of the cell becomes the address of a static layout,** in place of the
  count, which nothing reads. A layout is the count and a type for each capture.
  The cell stays its size, a closure is as cheap to make, and a call is the
  same. One layout for each distinct content, as `linkonce_odr` or private
  globals, made from an attribute on `merk.closure`.
- **A capture's type is a field's type word, as in descriptors,** with a type
  variable as the place of its type_info among the captures. That is what an
  existentially typed constructor's hidden fields do already (`kHiddenTag`: a
  place, and a word within a typeclass_info if the variable is constrained), so
  `Resolve` needs nothing new. With the closure's captures as the cell.
  - A lambda expression's variables are places in its captured type_infos, or
    in its captured dictionaries.
  - A closure of a named procedure uses the callee's declared types, whose
    variables are its hidden arguments in order. A specialised callee has
    concrete types and no hidden arguments.
- **Marks in a layout, for the captures that are not values:** a type_info, a
  typeclass_info, and "unknown", which cannot be copied. The hidden fields of existentially typed constructors
  are the same two, so that a value of such a type can be sent, which is refused
  now.
  - A type_info: tagged 0, static, kept as it is; tagged 1, a cell of a
    descriptor and arguments, copied.
  - A typeclass_info: its shape depends on the instance. The method table gets
    a prefix, before its slots, with the counts of superclasses, class types,
    other type_infos and constraints. Tables already exist per instance, so
    this costs nothing at run time.
- **The message copy learns `Closure`,** by reading the layout: a new cell with
  the same code and layout, and each capture copied by its type, type_infos and
  dictionaries first as the values' types use the original cell's. The collector
  will trace the same way.
- **`spawn` copies** the closure and the handle's cell into a fragment that the
  child owns, and `monitor` the function, which removes both Temporary comments.
- **On a device the layout is null.** A device never copies a closure (design
  document, GPU processes: closures do not cross), and it has no descriptors for
  most types.
- **To another node stays "not supported yet".** The design has closures cross
  between nodes running the same binary, as procedure references. That is a
  separate piece, and not on the way to the collector.

**Rejected:**

- **A layout for each entry,** as prefix data before its code, which would leave
  the count alone. The entry is shared by closures of different sites. It would
  need an entry for each site, and prefix data on every target.
- **The layout in word 0, with the code in the layout.** Every closure call pays
  one more load.
- **A third word.** 8 bytes on every closure, when the count is unused.
- **Keeping shared closures, and having the collector not move them.** A
  closure's captures are in the parent's heap, which its collector moves.

**Decision:**

- **D1, what `spawn` does with a capture it cannot copy,** such as a foreign type
  with no descriptor. Decided 2026-11-08: it reports an error at the spawn, as a
  send does. Rejected: copying such a word as it is, which is convenient but
  assumes that a foreign value never points into a heap.

### Type descriptors

Static type descriptors describe each type's constructors, names, arguments and layout. Generic printing (`io.write`), `compare`, `unify` at polymorphic types, `univ`, the collector and the message copy all use them. A descriptor has its header, its kind, arity, module and name, the entries that unify and compare two words of the type, and a table of its functors, in the order declared. Each functor has its name, arity, tag, number of hidden fields, secondary tag, constant's word and fields' types, and `byTag`, `constants` and `shared` map a word to its functor. An existentially typed constructor's cell has its hidden fields, the type_infos and typeclass_infos of its existential variables, before its arguments, and the fields' types are its arguments'. A field's type is a `type_info`'s word, with a tag of 2 for a type parameter of the term's type, which is its number in the high bits, so `[|]`'s fields are `var 0` and a static cell of `list` and `var 0`, and a tag of 3 for an existential variable, whose type_info is in the cell: in the hidden field of the low 16 bits of the number, or, if its high bits are not 0, in that word of the typeclass_info there. So `box`'s field is hidden field 0, word 1, and a walker, which keeps the cell with the environment of its fields, finds the type there (`runtime/descriptor.h`). A walker does not allocate, so it does not make a `type_info` for each field: it keeps each type's arguments on its own stack, with the type they were made in. The `flags` byte, for the collector's `PointerFree`, is still 0, until something reads it.

A module defines the descriptors of the types it exports, whether or not it uses them, for the modules that import them. Primitive types', arrays' and tuples' are `linkonce_odr` where they are used, since their entries are `tailcc` procedures, which the runtime's C++ cannot define.

Comparison is the standard ordering (reference manual, "The standard ordering"). `compare.T`, like `unify.T`, is made for each instance a module compares, taking a `type_info` for each type variable left in it. Its constructors compare by their position in the type's declaration, which a `merk.switch` gives whatever their layout, and then their arguments from the first, with the last one's comparison a tail call, so that comparing long lists does not grow the stack. Integers compare with their sign, or without it for `uint`s and characters, strings by C's `strcmp`, and arrays by size and then elements, as mmc's do. `builtin.compare`, `ordering`, `array_compare` and the operators `@<`, `@=<`, `@>` and `@>=` are built in on it. A float that a type variable stands for raises on a NaN, even in a monomorphic instance, as `g(float)`'s `compare.T`, where one declared as a float gives `(=)` (see "Comparing a NaN" in "Where mmc and the manual disagree").

`io.write`, `io.print` and their `_line` forms are the first walker, `merk_write` in `runtime/write.cpp`, which `io.m` declares as polymorphic `foreign_proc`s. It writes terms as mmc's programs do, with its operator table being the parser's `operators.def`. An operand's context allows it a priority, of 999 for an argument, and any for the whole term, a list's tail and the argument of a tuple of one, written `{ X }`; an operator atom in any other context is written in parentheses without quotes, as `f((+))`. A list's elements are written in a loop while its tail has the list's own type, so its length uses no stack, though the depth of other terms does, as with mmc: a term nested 100,000 times overflows an 8 MB stack with both. The walker is the host's, so calling these on a device is an error, as for any procedure not compiled for the device.

### Exceptions, links and monitors

- `throw` and `catch` work within a process.
- An uncaught exception ends the process, with the exception as its exit reason. So does a stack overflow. It is reported on the standard error, and the program goes on. Nothing is unwound, as a process's stack and heap go as a whole. In `main`, on a thread that runs no process, or in a target region, it ends the program with status 1, as a device's region cannot be abandoned on its own. An exception in an iteration of a parallel loop on the host is caught there and thrown again after the join, in the process (Loops, "Exceptions"), so it ends only its process; one in a parallel region's bounds still ends the program, as libomp's team cannot be abandoned by one thread.
- **Links are deferred** (decided 2026-11-08): two monitors, one each way, give the two-way message, and supervisors are built on monitors. They can be added if something needs them. The rest of this item is what they would be. A link is two-way: the death of one process delivers an exit message to the other. A monitor is one-way and delivers a `down_info` message. Both go to a mailbox the watcher chose, through a function into that mailbox's message type (Language extensions, "Processes and mailboxes").
- Monitoring a process that has already exited delivers a `down_info` message at once, so `request` cannot miss a server's death.
- **Monitors as implemented** (2026-11-08, `runtime/mailbox.cpp`, `library/process.m`). A monitor watches the process that owns the target mailbox, and a closed mailbox counts as an ended process, with the reason `noproc`. A process closes its mailboxes first and tells its monitors after, so that a watcher told of its end finds its mailboxes closed. The function is applied by the receiver, when it reads the message: the ending process queues what happened, and the first read replaces that with the function's result, on the receiver's heap. **Rejected: applying the function in the ending process,** which would run a watcher's code on a stack that may just have overflowed, and read a closure in another process's heap; **and a helper process for each monitor,** which costs a spawn for each `request`. A monitor is in a table by id, in shards with a lock each, and on its target's list, so that `demonitor` is safe against the target ending. As with Erlang's `demonitor` without `flush`, a message already queued stays. The reason's text is `normal`, `noproc`, or the report of the failure, until exceptions can be caught and it can carry the exception. Monitors of GPU processes, and a monitor's message to a mailbox a device receives from, report that they are not supported yet; monitors across nodes came later (Monitors and stops across nodes, below).
- **Typed reasons and `process.stop`** (2026-11-22, docs/INPROGRESS.md, Failure, step 1). `down_reason` is `normal`, `noproc`, `failed(string)`, `killed`, `kernel_ended` or `noconnection`: Erlang's reasons for a monitor's `DOWN` message, but for `kernel_ended`, as a trap ends every GPU process of its kernel, and `failed`, whose text becomes the exception once exceptions can be caught. `process.stop(Mailbox, !IO)` ends the process that owns the mailbox with `killed`, as Erlang's `exit(Pid, kill)` does. It sets a flag and makes every worker's next stack check fail, as a tick does, since which worker runs the process is not known without a lock. The process ends at once if it is blocked, else at its next stack check or at the start of its next send, receive or spawn, which check the flag too, as a stack check comes only at the entry of a procedure on a cycle and in loops; one waiting for a worker starts with a check that fails. Inside a parallel or target region it ends after the region, since libomp's team cannot be abandoned, and a foreign call or a send finishes first. Its mailboxes close and its monitors fire, as at any end, with nothing unwound. Stopping the main process ends the program, as its failure does. A GPU process is reported as not supported yet (`CodeGen/process-stop.m`, `process-stop-region.m`).
- **Monitors and stops across nodes** (2026-11-22, docs/INPROGRESS.md, Failure, step 2). A monitor of another node's process sends a `monitor` frame with the watcher's id for it and the target's handle. The target's node keeps a proxy on the target's list, as a local monitor is kept, and sends a `down` frame with the reason and its text when the target ends, or `noproc` at once if it has ended. The watcher's node keeps the function and applies it as for a local `down`. `demonitor` sends a `demonitor` frame, and a `down` that crosses it is ignored; `stop` sends a `stop` frame. Monitor frames keep their order with the messages on the connection, so a `down` comes after what the target sent before it ended. A target on a node this one is not connected to is `noconnection` at once, and a stop of it does nothing, as a send to it is dropped. When the last connection to a node is lost, that node is down: every monitor of its processes fires with `noconnection`, and its proxies go. A connection replaced by a newer one is not a loss. The node is then fenced, as with Erlang's `dist_auto_connect once`: a connection with its id is refused from then on, both ways, so a node that was only cut off cannot come back after its processes were counted dead, and must start again with a new id. Epochs per connection, which would let it rejoin, were rejected: every message would carry and check one, and a rejoined node's processes would not know that their peers had counted them dead. The handshake's version is 2 (`CodeGen/process-remote-monitor.m`, with two and three nodes, a stopped node and a killed one).
- **The fault injector** (2026-11-22, docs/INPROGRESS.md, Failure, step 3), outside what the program supervises, to test and measure recovery. In the runtime (`runtime/faults.cpp`), `MERK_FAULTS` sets a seed, a mean time between faults in milliseconds, and the faults: `fail=` kinds of process, named by their spawn mailbox's message type, which a fault ends with `failed("injected")` through `stop`'s flag; and `partition`, which silences every connection to a random peer node. Nothing more is written to them, and what is read is dropped and not heard, so the ticks lose them, and both nodes fence each other as for a real loss. Faults come at exponentially distributed times. Each picks a kind at random, then a target that is not already ending. A process's kind is its message type because the runtime keeps no name for a process, and a process kind's declaration ties it to its message type too. The schedule (`log=`) gives each fault's time, kind and target: a process by its number among those of its kind in spawn order, a peer by the order this node first connected to it, since ids are new in each run. `replay=` repeats it, which names the same targets in a program that spawns and connects in the same order, though not the threads' interleaving. A spawn and a process's end each cost a load when it is off. The harness `utils/faults/kill-nodes.py` runs a program's nodes and kills them with `SIGKILL` on a seeded schedule that it writes and replays. `kernel` ends every process of a random GPU's kernel together, with `kernel_ended`, through their stop words (docs/INPROGRESS.md, Failure, step 4), its schedule line `kernel` and the GPU's number (`CodeGen/process-faults.m`, the `partition` case of `process-remote-monitor.m`, `Utils/kill-nodes.test`).
- Supervisors are library code built on monitors.

### Input and output

Each process threads its own `io` state. The standard streams are shared, with internal locking.

### Foreign code

Melbourne Mercury's `foreign_proc` code assumes heap pointers never move. With a moving collector, two kinds of foreign procedure are allowed:

- Those marked `will_not_call_merkurius` that do not allocate get raw pointers; no safepoint can occur inside them.
- All others receive handles, which the collector updates.

Foreign code written for Melbourne Mercury therefore needs review before it runs on this runtime.

### OpenMP cooperation

Decided 2026-11-04, for chunk 2; none of it is implemented, and today's parallel loops simply use libomp's pool. Processes run on the scheduler's workers and loop teams on libomp's threads, and the only bridge between them is the process that enters a region. Two facts keep this simple: a parallel body is `det`, pure and threads no `io` (Language extensions, "Parallel loop annotations"), so a team thread never sends, receives, spawns or blocks in the scheduler and need not be a process; and the sequential meaning is the specification, so a team of one is always correct.

**Entering a region:**

1. *The process is pinned* to its OS thread until the join, since libomp ties a team's primary thread to that thread. It is not preempted, and a request to end it waits for the join. Between regions it may move: each OS thread that forks is its own libomp root.
2. *The worker hands off its scheduling role and run queue*, as Go does on entering a system call, and a spare thread takes them, so processes queued there are not held up by the region. Blocking foreign calls can share this mechanism.
3. *The team's size is claimed atomically*: 1, plus as many idle workers as a shared count allows, capped by a `num_threads` clause, and passed as `num_threads`. The claim is released at the join. The claimed workers stay parked while libomp's threads use their cores. Two regions at once get smaller teams, and one that claims nothing runs alone on its thread.

A process that wakes while a team holds the cores unparks its worker, and the operating system shares the cores for a while. Latency stays bounded without preempting a team thread. libomp's waiting at barriers suits that badly, so the blocktime is to be short or 0, which makes starting a loop slower.

The region runs on the process's own stack, which never moves (Processes and scheduler). A team thread has a stack of libomp's, which must be large enough for what the body calls, set with `kmp_set_stacksize_s` or `OMP_STACKSIZE`, and has its own stack limit for the overflow check.

**Heap.** Each version of a parallel body's allocation is a step from the one before:

- Version 1: bodies do not allocate, so no safepoint occurs inside a region.
- Version 2: each team thread allocates from chunks of its own in the process's heap, there is no collection during the region, and the chunks join the heap at the join, followed by a collection if one is due. A team thread starts with a null `merk_heap`, so its first allocation takes the slow path, which attaches it to the region's process. Array stores record their old-to-young pointers in per-thread buffers, merged at the join. This needs no roots from inside the region, where heap values in the structs of shared variables and in reductions' private copies are hidden from stack maps. A long loop that allocates a lot can use a lot of memory.
- Version 3, only if version 2's memory use proves a real problem: the process's collector stops its region at a barrier, which needs safepoints and root maps through outlined code.

**Target regions.** A `target` region can block for seconds, so it does not hold a worker: it runs on a thread of the blocking pool with the process suspended. Mapped arrays cannot move meanwhile, since only the process itself collects its heap.

As implemented (2026-11-08, `runtime/process.cpp`): a process can change OS threads at any call, so at `merk_region_enter` it moves, on its own stack, to a thread of the pool, and the worker goes on with its queue; at `merk_region_exit` it goes back on a run queue. The pool's threads are created as needed and reused, so each is a long-lived libomp root. A program that has never spawned does not move, so a program of only OpenMP pays for none of this. The move costs about 7 µs a region (Measurements). A process in a parallel region does not move either, as libomp ties that to its thread.

A parallel region on the host moves too, once the program has spawned, which is the hand-off above: rather than a spare thread taking the worker's queue, the process goes to the spare thread and the worker keeps its queue. Its team's size is what `merk_parallel_enter` returns, passed as `num_threads`: 1 and the cores that no worker is busy on and no other region has claimed, at most `omp_get_max_threads`, claimed atomically and released at the join. A claimed core is not kept from the workers: as above, a process that wakes shares it for a while. With `MERK_WORKERS=1` a team is one thread. A program that has not spawned gets libomp's team, and a parallel region within a target region or on a device neither moves nor claims.

Blocking calls move the same way, once the program has spawned: `listen`, `connect` and `lookup`, and reading the standard input if a refill of its buffer would wait, so that input already there costs nothing. A send to another node does not move, as most do not wait and the move would add about 7 µs to each, so when the socket is full its write holds its worker for up to a tick time.

The program ends when `main` does, which can be while another process is in a region. `exit` would then tear down libomptarget under it. So once the program is ending, a region neither starts nor cleans up, and if one is running, standard output is flushed and the library's destructors do not run. A failure that ends the program goes the same way; the runtime's own fatal errors (`Fail`) do not yet.

Other processes may be writing when the program ends, as an escript's do when its `main` returns. Their output must not be lost. `exit` flushes the C streams without taking their locks, so a write on another worker during the flush could be lost: in a ping-pong program, the line the other process printed when told to finish was missing about half the time. So the program's end first stops the other workers (`QuiesceWorkers`, `runtime/process.cpp`). It preempts them, and a process on another thread parks its worker at its next check, while the ending thread goes on. The ending thread waits until no other worker runs a process, at most 100 ms for one that reaches no check, as in a long foreign call. Processes that wait, as in a `receive`, hold no worker and cost nothing. What a process wrote before then is whole in the output, and it writes nothing after (`CodeGen/process-end-flushes.m`). Whether a process gets to run at all before `main` ends is still a race, as in an escript; `main` must wait for what it needs.

A program may also end by C's `exit`, as a `foreign_proc` may call it, which the runtime does not see coming. The exit handlers registered before it then ran under the regions and GPU processes still running. liboffload's handler freed the device memory a GPU process's kernel used, the kernel faulted on it, and the plugin aborted the program. So neither the status nor the buffered output survived, and the kernel logged page faults. The runtime therefore registers its own handler, with glibc's `on_exit`, which gives it the status. If a region or GPU process is running, the handler flushes the output and ends the program with `_Exit`, as above. Handlers run in the reverse order of their registration, and each library registers its teardown when it starts. libomptarget's comes before `main`, and liboffload's when the first GPU process looks for the GPUs. So the runtime registers its handler after each: as offload starts, and again after `devices.cpp` has started liboffload. Found 2026-11-13, when Life on sparse tiles reported a full pool and exited while its places were still ending (`test/CodeGen/process-exit-running.m`, with its GPU test).

**Rules that follow.** `threadprivate` cannot be offered as it stands, since a process can change OS threads between regions. Clauses are per region, rather than set with `omp_set_num_threads`, whose state belongs to the thread. A program with processes and no directives pays for none of this.

**Measured** on the in-tree libomp, in C with `pthread`s standing in for workers, on 48 cores, 2026-11-04. Each concurrent root gets its full team with correct reductions, so libomp needs nothing more for two processes in regions at once. But it does not share the cores: two roots asking for 48 got 48 each, 94 workers in all. `OMP_THREAD_LIMIT` does not cap the total, two roots with a limit of 4 each getting 4, so it cannot be our cap. A root's team threads are kept while the root lives, and are not lent to another root: 4 roots of 8 left 28 idle threads, and a further root of 8 started 7 more. They stay in the pool after a root exits. So the idle threads can reach workers × (team size - 1), 2,256 on 48 cores if every worker thread once ran a full team, which costs memory rather than CPU. Long-lived workers and spare threads keep the roots few and reused. Still to measure, on Merkurius programs: the blocktime's cost to starting a loop, the idle threads' memory, and how far oversubscription hurts.

Rejected:

- **One pool, with a region borrowing the scheduler's workers**, as first planned here. It would avoid oversubscription, but libomp creates its workers itself, with `pthread_create` in `__kmp_create_worker`, and offers no way to supply them, so we would carry a patch to libomp or write our own `__kmpc_*` runtime. `target` regions depend on libomp too. To be revisited only if oversubscription is measured to hurt.
- **Sizing a team from the idle count alone**, without a claim. Two processes can read the same count and take the same workers.
- **Running a region on the worker's system stack**, as Go does for foreign calls, proposed while process stacks moved. Stacks no longer move, so it has no use.

### Support for open terms

Open terms need new runtime functionality, listed below. None of it runs, or takes space, in a program that never uses `open(_)`: these routines live in their own part of the runtime library, and ground code never calls them.

- **Variable cells.** An unbound variable is a standalone one-word cell in the process heap that refers to itself, with the open layout's variable tag. Fields and registers hold references to it, and binding overwrites it. Because variables are separate cells, every heap pointer still points at the start of a cell, so the moving collector needs no interior pointers. Binding never writes into a constructor cell either, so a cell that `to_open` shares with ground code is never changed.
- **Binding scheme: WAM-style reference chains.** A binding writes one cell and one trail entry; a read follows the chain to its end, and the collector shortens chains as it copies (below). PARMA cycles, as HAL used on Mercury, were the alternative: reads take at most one hop, but a binding writes and trails every cell in the cycle. Chains are simpler and fit the trail and collector described here.
- **Unification.** The compiler generates a unify procedure for each open type. The runtime supplies a generic one that walks type descriptors, for polymorphic code, and the occurs-check variant behind `unify_oc`.
- **Value trail.** Each process gets a trail of (address, old value) pairs, allocated on first use. A binding is trailed only while a choice point or `try` that can bind open terms is live, which costs one compare against a per-process counter. The mode system tells the compiler which those are, because only goals with an `any` variable can bind. Each one saves the trail top; backtracking, and catching an exception as ISO Prolog's `catch/3` does, undo entries down to it; when the last one is gone, the trail is emptied. E5 found an unconditional trail push per binding within noise, so the first runtime skips the WAM's age test and the way it interacts with a moving collector.
- **Collector.** Trail entries are roots and are updated when cells move. The collector recognises variable cells by their tag and short-circuits references to bound variables whose binding is not on the trail, as WAM collectors collapse reference chains. A copying collector handles cyclic terms through its forwarding pointers. As built (2026-11-22, `runtime/roots.cpp`): it traces an open(T) value by T's open layout, which it reads from the descriptors, so a program without open terms links none of `open.cpp`. It updates the trail's entries after every root has been traced, and an entry whose cell nothing reached points at a scratch word, which keeps the marks, which are trail tops. A polymorphic root's type_info, such as open(list(T))'s, is one the runtime keeps for each type, built without a safepoint (`merk_kept_type_info_begin`). `bind` has no barrier yet: the heap has no older generation, so there is no remembered set (docs/INPROGRESS.md, Open types: what is left).
- **Type descriptors.** Each type used under `open(_)` gets a descriptor for its open layout. Generic unify, `from_open`, printing and the collector use it.
- **Conversion.** `from_open` walks the term with cycle detection, fails at the first unbound variable, and copies only if it met a variable cell. `to_open` copies when the two layouts differ.
- **Printing.** `io.write` prints unbound variables as `_0`, `_1` and so on, numbered within one call in the order the write meets them, and stops on cyclic terms. The numbering is the library's `term_io.write_term`'s for unnamed variables, `_N` from 0 (decided with the user 2026-12-14). Holes have no names at run time, and the numbers show which holes are one variable while staying the same from run to run. Rejected: a cell's address or heap offset, as most Prologs print (ISO leaves the characters after `_` to the implementation), which the collector changes as it moves cells; and numbering from 1, as built first. As built (2026-11-22, `runtime/write.cpp`): a term with holes is printed by the impure `open.write` or `open.string`, as what they print changes when a variable is bound; `io.write` takes ground open terms. A cell already on the path from the root prints as `...`.
- **Message copying.** The copier follows reference chains and copies bound variables as their values. It creates one fresh variable for each unbound source variable, keeping an old-to-new map during the walk, either a forwarding word in the source cell that it restores afterwards or a small hash table. It marks visited cells, so cyclic terms terminate. Message types that cannot contain `open(_)` keep a copier with no variable checks. As built (2026-11-22, `runtime/copy.h`): the copy keeps a small hash table, for the whole message, from each variable cell and each copied cell to its copy, on the host only. A message with holes is sent by the impure `open.send`, since the sender's later bindings do not reach the copy, and received by `open.receive`, as `process.receive` gives its message `ground` (docs/INPROGRESS.md, Open types: what is left).
- **As built** (2026-11-21 and 2026-11-22, `runtime/open.h`, `open.cpp` and `trail.h`).
  - *Variables:* `merk_open_new_var` makes a one-word cell that refers to itself, tag 7; `merk_open_deref` follows a chain; `merk_open_bind` overwrites an unbound variable's cell. Binding a variable to itself is the caller's to avoid. Characters and integers of 32 bits or fewer are shifted in the open layout, not boxed, since they always fit, which costs no allocation and adds no second encoding of a type.
  - *The trail* is one per process, a growable `malloc`ed array of (address, old word), allocated at the process's first mark and freed when it ends. `merk_trail` is thread-local and swapped in `RunProcess` as `merk_heap` is. A binding is trailed only while a mark is live, at the cost of one load and compare, with no age test. The marks are a stack: `merk_open_trail_mark` pushes the trail's top and returns the mark's index, `undo(mark)` undoes to that top, `release(mark)` pops it and every mark above it, so releasing twice does nothing, and `merk_open_trail_marks()` gives the depth, which a commit saves and releases to. A count of live marks, the first version, could not release the marks a commit skipped. When no mark is live, the trail is emptied.
  - *Try goals* (2026-12-07, `CodeGen/open-try-trail.m`). A try goal that may bind a variable older than it is in a mark, taken before the call of `exception.try` (`MLIRGenCalls.cpp`, `Try`): the exception case and the failed case undo to it and release it, as an if-then-else's else part does, and the succeeded case releases it. A `TryFrame` records the count of live marks when it is made, and a throw to it releases those above, which the goal's own conditions, disjunctions and choice points took and the jump passed by; the runtime does that inline on `merk_trail`, so a program without open terms links nothing of `open.cpp` for it. Before, a try took no mark, and nothing undid anything: a caught exception left the goal's bindings of older variables in place, and a throw from inside a condition left its mark live, so a process at its top level trailed every later binding for the rest of its life. Explicit calls of `try`, and the aggregators such as `solutions`, need no mark: their closures are `pred(out)`, and a lambda's nonlocals must be ground, so they cannot bind an older variable.
  - *Walkers,* driven by T's `type_info`: `merk_open_unify` and `merk_open_unify_oc`, `merk_open_to_open`, `merk_open_from_open` and `merk_open_is_var`. A unification or occurs check that walks more than 2^14 cells remembers the pairs it has seen, so cyclic terms end; `from_open` copies a shared cell once and a list's spine in a loop. The runtime has no C++ library, so they use a small `malloc`ed hash table and arrays, not std containers or LLVM's ADT, which would bring in `operator new` and `libLLVMSupport`. Each type's open layout is made on its first use on the thread from the ordinary descriptor (`LayoutOf`).
  - *Variable cells in the collector:* an unbound one is copied and refers to its new self. A reference to a bound one is replaced by its binding, unless the binding is on the trail: undoing must find the references still going through the cell, so such a cell is copied with its binding. So is a cell that an update-only root points at, such as the untagged cell that statepoint lowering keeps as the base of a hole's tagged reference: the root follows the cell to where it moved, which it could not if a typed root had skipped it (2026-11-25, `CodeGen/open-gc-bound-base.m`; before, the collector stopped with "an update-only root whose cell nothing else reaches"). A bitmap per chunk, made only when there are such cells, marks them. *Rejected: removing dead trail entries,* which would renumber the marks.
- **Later, optional: attributed variables** for `freeze`, `when` and constraint solvers. An unbound variable cell would point to an attribute record, and binding it would wake the attached goals. No second tag is needed, because the cell's contents distinguish a plain variable from an attributed one. This is how open terms would grow into Mercury's solver types.

**Who pays**

| Mechanism | Cost | Paid by |
| --- | --- | --- |
| Variable tag | One primary tag | Open layouts only; a type that uses all 8 tags moves one functor to a secondary tag there |
| Boxed raw fields | One box per `int`, `float` or `char` field; none for small values with static boxes | Open values |
| Dereferencing | A tag test per field read, plus a loop for chains | Open code |
| Trail | Two words per binding | Bindings made while an open choice point or `try` is live |
| Trail top | One load and one store | Choice points and `try` whose goals have `any` variables |
| Variable-aware copying | An old-to-new variable map during a send | Messages whose type can contain `open(_)` |
| Descriptors and routines | Static data and code | Programs that use `open(_)` |
| Nothing | — | Ground code |

## Distribution and wire format

Processes on different machines exchange messages with the same `send` and `receive`. A local send copies the message straight into the receiver's heap. A remote send encodes it into bytes, and the receiving node decodes them into the receiver's heap, so local sends never pay for encoding. Distribution is designed now, because handle and wire formats are hard to change once programs depend on them, and built in milestone M6, after processes.

### Wire format

Messages use a self-describing, pointer-free encoding modelled on Erlang's external term format, which Erlang uses for both `term_to_binary` and distribution. The sender walks the message with its type info and writes it in order, with no addresses; the receiver allocates cells as it parses. The encoding does not depend on word size, endianness or tag layout. The receiver decodes with its own type info for the mailbox's message type, which validates the input as it goes, so a malformed or hostile message is rejected rather than turned into bad pointers. Three additions to Erlang's format:

- **Variables.** The first occurrence of an unbound variable is encoded as "new variable k", and later ones as "variable k". The receiver creates a fresh variable when it first meets k, so sharing among variables survives without patching (Open terms, copy semantics).
- **Back-references.** Erlang's format has no tag for shared subterms, so shared data is expanded. Erlang loses sharing even in local sends: its efficiency guide shows a 22-word structure growing to 4,094 words. A back-reference tag keeps sharing when the term is cyclic, as open terms can be, or when the sender asks for it.
- **Constructors by type.** A constructor is encoded as a type index and a functor number, instead of an atom (below).

### Types instead of atoms

Mercury has no atom table. A Prolog-style atom is a constructor of a declared type, compiled to a small integer that means something only within that type (E4). At connection setup, each side sends a table of the types it will exchange: the name, a fingerprint of the definition, and the functor names in order. The receiver builds a translation array for each type, from the sender's functor numbers to its own; when the fingerprints match, it is the identity. Decoding a constructor is then an array lookup, and a type or functor the receiver does not know rejects the message.

- **Versions.** Matching functors by name tolerates constructors that were added or reordered between versions. Changing a constructor's argument types needs a new version of the type, known to both sides during a rollout. Hot code loading is a non-goal, so there is no in-place upgrade to support.
- **No table to exhaust.** The type tables are fixed at compile time, so a remote peer cannot grow them. Erlang's atom table is never garbage collected, which is why Erlang code must not create atoms from untrusted input.
- **Strings** travel as data and are not interned.

### Opaque payloads at relays

A dispatcher never looks inside an existential payload; it can only forward it (Generic processes and dispatchers). So a node that decodes an envelope whose hidden type is not in its own tables keeps the payload encoded: the bytes as they arrived, with the type's name and fingerprint. Forwarding copies those bytes into the next message, and only the destination decodes them.

- Relays need only the envelope types, so endpoints can add payload types without rebuilding relays.
- Nodes that do know the type can skip the decode and re-encode as well.
- Generic operations on an opaque value, such as `io.write` or equality, either work from the encoded form or report that the type is unknown on this node. With a canonical encoding, equality of ground payloads is byte equality.

### Remote mailboxes, sendability and failure

- **Handles.** A mailbox handle carries a node identifier and a place within the node, its host or one of its GPUs (GPU processes, below), besides the process, mailbox and generation numbers. Within a node, handles cannot be forged. Across nodes they must be unguessable, or anyone who can reach a node could send to it, so remote handles include a random secret. This is stronger than Erlang, where any connected node that knows the shared cookie can do anything.
- **Jobs** (2026-12-05, docs/INPROGRESS.md, Nodes, step 1). `utils/merkrun -n N PROGRAM` starts N copies of a program, locally or over ssh, each with its rank, the job's size and node 0's address (`MERK_RANK`, `MERK_SIZE`, `MERK_ROOT`), a new cookie in the environment, and its share of the GPUs. Slurm's, Open MPI's or a PMI launcher's rank variables serve too, with `MERK_ROOT`. Before `main`, every node listens, the others join node 0 with their rank and address, and node 0 sends them the table, so that every node knows every other's id and address, and a send, lookup or monitor to one that has no connection connects first. A handle that came from a third node then works. `process.nodes/3` lists the job's nodes by rank, and `node_rank/4` gives a node's rank; a program not started as a job is a job of one node. `MERK_HOST` or `MERK_SOCKET_IFNAME` chooses the address a node listens on. A `node` is the node id, never an address. Only node 0 runs `main`; the other nodes are workers, which run their initialisers and finalisers, serve what is sent to them, and end when node 0's `main` ends, or fail when node 0 is lost. Every node runs its initialisers before the nodes meet, so that what they register on any node can be looked up as soon as `main` starts. With `merkrun --spmd` (`MERK_SPMD=1`) every node runs `main`, as MPI's ranks do. A process kind is spawned at another node's place with `spawn(at(Node, Place), kind(Arguments), Mailbox, !IO)`: each node of a job runs a server for each kind, registered as `"$spawn:Module.Kind"` by an initialiser that the process declaration makes, and the spawn looks it up, whose fingerprint check is the kind's, and sends it the place and the arguments as a request. A closure cannot be spawned at another node. A running program starts a node with `start_node(Command, Options, Result, !IO)`, as Erlang's peer module does: the command (none for this machine, ssh or srun for another) runs the program, which reads the starter's address, the cookie, a one-time token and its environment, such as a CU mask, from its standard input, runs as a worker for its starter and connects back with the token; its output comes back after its name, and it ends at `stop_node`, at its starter's end, or when its starter or standard input is lost (`runtime/start.cpp`). A started node listens and tells its starter its address; a node that has a handle on a node it cannot reach, neither in its job's table nor its address book, asks its peers for the address with a `where` frame, so a started node's sibling, and a node that a started node started, are reached through their starter. `CodeGen/process-start-node.m` and `process-start-node-gpu.test` test it. `CodeGen/process-job.m`, `process-job-workers.m`, `process-job-spawn.m`, `process-job-spawn-gpu.test` and `Utils/merkrun.test` test it.
- **Closures** contain code addresses, so they can cross only between nodes running the same binary, which the handshake checks, encoded as procedure references. The compiler cannot tell a local mailbox from a remote one, so sending a closure to a node with a different binary raises an exception at the send.
- **Failure.** Monitors work across nodes (Exceptions, links and monitors). Losing the last connection to a node gives `noconnection` to everything watching a process on that node, and the node is never connected to again. The delivery guarantees are Erlang's, plus what the fence adds:
  - Messages between a pair of processes arrive in order, across a change of connection too.
  - Delivery is at most once. A message written before a loss may be lost, with no error at the send.
  - Every message from a lost node that arrives comes before its `noconnection`, and none comes after it. The reader that delivers a connection's messages is the one that fires the monitors once the last connection ends, and the fence lets no new one in. So a process that has seen `noconnection` for a node can give that node's work to another without receiving the first node's results later.

### Remote spawn

`spawn/4` takes a closure, and closures cross only between nodes running the same binary, so a process on a node running another program is spawned by its kind's name instead, with `spawn_counter_on` from the `:- process` declaration (Processes and mailboxes).

- **Only the declaration is needed.** A program that imports a module with `:- process counter(int) receives counter_msg` in its interface can spawn counters on another node without containing the code of `counter`. The node that runs it must contain the definition, registered under the kind's module-qualified name.
- **Fingerprint.** A process kind has a fingerprint of its name, its argument and message types, and the fingerprints of the types reachable from them (Processes and mailboxes, "No `sends` clause"). That set is the table of types the two nodes exchange for it. The spawning node sends the name, the fingerprint and the arguments, encoded in the wire format. The other node checks the fingerprint against its own kind of that name before it decodes the arguments.
- **Nodes.** A `node` names a node this one is connected to, from the library's connection API. That API, and how nodes find each other, are still to be designed.
- **Arguments** must be sendable, and closures among them only between nodes running the same binary, as for any message.
- **Result.** `spawn_counter_on` returns `ok(Mailbox)`, with remote handles, or `error(E)`, where `spawn_error` is `node_down`, `unknown_process` or `version_mismatch`. With several mailboxes, the `ok` value is a tuple of them, in the declaration's order.
- **Versions.** Since functors are matched by name, adding a constructor to a message type keeps the kind compatible, as for any message (Types instead of atoms). Changing an argument type, or a constructor's argument types, makes a new version of the kind, which both nodes must know during a rollout.
- **Mercury on both sides.** Processes are written in Merkurius only. A process that needs code in another language calls it through the foreign language interface, inside the process, so the wire format needs no schema for other languages and no foreign peer has to implement it.

### Remote calls

Remote procedure calls need no new mechanism. They are request and reply over `send` and `receive`, exactly as between local processes, and they work across nodes because mailbox handles do.

- **Blocking:** `request` monitors the server, sends the request with a fresh reply mailbox and waits for the reply, returning `reply(R)`, `timeout` or `down(Reason)`.
- **Non-blocking:** `send_request` does only the first half and returns the reply mailbox. The caller carries on, then collects the reply later with `receive`, with `after(0)` to poll or with a real timeout when it needs the answer, or adds the reply mailbox to the selector of its main loop. This is the same pattern as Erlang's `erpc:send_request`.

```mercury
:- pred send_request(mailbox(Req)::in, (func(mailbox(Rep)) = Req)::in,
    mailbox(Rep)::out, io::di, io::uo) is det.

send_request(Server, MakeRequest, ReplyTo, !IO) :-
    new_mailbox(ReplyTo, !IO),
    send(Server, MakeRequest(ReplyTo), !IO).

request(Server, MakeRequest, Timeout, Reply, !IO) :-
    new_mailbox(Downs, !IO),
    monitor(Server, Downs, (func(D) = D), Ref, !IO),
    send_request(Server, MakeRequest, ReplyTo, !IO),
    Sel = selecting(ReplyTo, (func(R) = reply(R)),
        selecting(Downs, (func(D) = down(reason(D))), new_selector)),
    receive(Sel, Timeout, MaybeReply, !IO),
    demonitor(Ref, !IO),
    close_mailbox(ReplyTo, !IO),
    close_mailbox(Downs, !IO),
    (
        MaybeReply = yes(Reply)
    ;
        MaybeReply = no,
        Reply = timeout
    ).
```

- **Replies cannot mix.** Each call has its own reply mailbox, so replies to different calls stay apart, and a reply that arrives after a timeout lands in a mailbox nobody reads.
- **Failure.** The monitor on the server turns a lost node, or a server that dies, into a `down` message, and `request` waits for the reply and the `down` message together, so it returns as soon as either arrives.
- **Later, if wanted:** a `future(T)` library that wraps the reply mailbox and resolves it on first read; syntactic sugar as a front-end rewrite into these calls; and promise pipelining, as in E and Cap'n Proto, which would need support in the wire format. None of these is needed for remote calls to work.

Both predicates pass mmc 22.01.9's type, mode and determinism checks against the API in Language extensions, "Processes and mailboxes".

### GPU processes

A process may run on a GPU and exchange messages with processes on the CPU
over PCIe, starting with a restricted version (decided 2026-11-05). It
builds on OpenMP offload, and comes before processes on the CPU are
complete: its first form is a target region that sends and receives, whose
partner is on another node (decided 2026-11-07; The route there, below).
This is the direction; how it works in detail is still to be designed.
Decided 2026-11-10: a GPU process is a kernel that the runtime launches through
liboffload, not a target region, while OpenMP stays the model for parallelism
(docs/INPROGRESS.md, GPU processes without `omp target`).

**A GPU is a place of its host's node.** The design already has remote
mailboxes and remote spawn ("Remote mailboxes, sendability and failure" and
"Remote spawn" above), and a GPU fits them as a place within a node: the
node's host is one place and each of its GPUs another. A GPU shares its
host's connections, handshake and security, and only the node's place table
names it (decided 2026-11-06). Rejected: a GPU as a node of its own, which
would give it connections and a handshake of its own though it reaches the
rest of the world only through its host.

- **Handles** carry the node and the place, so a mailbox on the GPU is named
  by a value like any other, as the invariant "a mailbox handle is a value"
  allows (Handles, routing and places, below).
- **Closures do not cross.** The device image is another binary, so closures
  are not sent, and a GPU process is spawned by its kind's name from its
  `:- process` declaration, as on a node running another program. `spawn`'s
  closure form is not used for the GPU. Later, since the device image is
  compiled from the same source in the same compile, the procedures compiled
  for both could share a table of procedure references, so that closures over
  them cross between the places of one node, though not to a node running
  another binary; the handle and wire formats should not rule this out.
- **Messages are copied**, as `send` on the host deep-copies into a
  fragment by the message's `type_info` (Memory management, decided
  2026-11-04). One-word messages and arrays of one-word elements go as a
  word or a block. Any other message is copied by its `type_info` with the
  host's own walk (`runtime/copy.h`), which the GPU's runtime runs too: the
  GPU copies a message it sends into host memory, from which the host
  queues it, and the host copies a message for the GPU into host memory, from
  which the GPU copies it into its arena (Spawning on a GPU as implemented,
  "Messages"). Decided by the user 2026-11-10, for the functionality: "If
  this is an inefficient way of doing things we will have to revisit and
  come up with something more optimal". **Rejected for now: a copy that
  code generation specializes for each message type**, as first planned,
  which has no dispatch on the GPU but repeats the terms' layout, which
  Lowering decides, in generated code, and would have covered flat types
  first; it may come back for the types where the walk is too slow. The
  sendability rule applies, and the GPU adds to what cannot cross: foreign
  handles, `io`, `store` and mutable references are already excluded, and
  closures and existentially typed values are too, as they name procedures
  and descriptors of the other image.
- **The protocol is the message type.** `mailbox(M)` says which messages may
  be sent, and a message's constructor stands for the kind of communication.
  The order of messages is not checked, as between CPU processes; session
  types could be considered later.

**The transport is LLVM libc's GPU RPC** (`libc/shared/rpc.h`): a `Client` on
the device and a `Server` on the host exchange fixed-size buffers through
ports in pinned host memory, with an opcode header, and the offload plugins
already run its server (`offload/liboffload/plugins/common/src/RPC.cpp`). It
builds for amdgpu, so it covers gfx1030. A host thread bridges its server to
the CPU scheduler's mailboxes. Rejected: a transport of our own, which would
redo libc's handling of lanes, ports and memory ordering; and one heap shared
through unified memory, which needs fine-grained coherence that not every
platform has (PCIe atomics), and breaks the invariant that a message lives in
a fragment of its own.

**The restricted first version:**

1. `send` and `receive` on the device for flat message types only (no
   pointers), over libc's RPC, with the host bridge.
2. A target region that threads `io`, which sends and receives in its
   sequential part (Send and receive in a target region, below). Decided
   2026-11-07: this form comes first, and a GPU process spawned by its
   kind's name, as a persistent kernel, from the CPU only, comes later, as
   it needs `:- process` declarations through semantic analysis.
3. Deep-copied messages, the copy specialized at the message type, with
   sendability checked at compile time.

Not in it: spawning from the GPU, monitors and links, selectors over several
mailboxes, timeouts other than polling, and garbage collection on the device.

**Questions for the design:**

- **Waiting.** A GPU process cannot block; it polls its mailbox, sleeping
  between polls (`s_sleep` on AMD), and occupies a compute unit while it lives.
  The host's server thread must always run, or a host waiting for the kernel
  and a kernel waiting for the host deadlock.
- **What a process is on a GPU:** a wavefront or a work-group, not a lane,
  with one lane using the mailbox for all of them or one port slot per lane as
  libc's RPC does. Between messages it may run data-parallel loops. The
  first version: a kernel of one team, whose initial thread communicates
  (The device runtime, below).
- **Its heap:** chunks of device memory reserved at launch, bump-allocated.
  Without a collector on the device, a process is short-lived or resets its
  heap between messages (The device runtime, below). Decided 2026-11-10:
  a GPU process makes no cells but arrays, so it needs neither (Messages
  and memory on the device, below).
- **Memory coherence:** fine-grained host memory with system-scope atomics
  where the platform supports PCIe atomics, and coarse-grained memory with
  explicit fences and polling otherwise.
- **Latency:** a round trip over PCIe takes microseconds, so messages should
  carry work items and results, not fine-grained traffic.

**Later: GPU to GPU.** Two GPU processes on different devices exchange messages
the same way, as two places. The first version relays them through the host;
direct transfers over peer-to-peer PCIe, or AMD's Infinity Fabric links, need
mailboxes in device memory that the other device maps, and are designed when
that is added. Routing (below) chooses them where they exist, so programs do
not change when they are added.
Collectives across GPUs are an open proposal (`docs/INPROGRESS.md`,
Collectives and direct GPU transfers).

**Spawning on a GPU as implemented** (2026-11-10, steps 4c and 4d of GPU processes without `omp target`, docs/INPROGRESS.md):

- **The library.** `process` has `:- type place ---> host ; gpu(int)` and `gpus(Count, !IO)`, how many GPUs the node has for processes (decision D2), and `set_gpu_units(gpu(N), Percent, !IO)`, the share of a GPU's usable compute units that its next processes' kernel takes, 100% by default or `MERK_GPU_PROCESS_UNITS` (docs/INPROGRESS.md, Open after (p1)); and `set_worker_teams(Place, Teams, !IO)`, with `:- type worker_teams ---> all_free ; share(int)`, how many of the kernel's teams a kind that runs loops across teams takes as its workers when spawned there from then on: every team no process holds, by default, or with `share(K)` the first of them up to a K'th of the kernel's teams, at least one, so that K such processes run loops at once (the runtime's `ReserveWorkers`, `merk_gpu_set_worker_teams`). It may change at any time, as it applies only to later spawns; at the host, whose loops run on its threads, it does nothing; `share(K)` below 1 is a software error (`CodeGen/process-worker-teams.m` and its GPU run; docs/INPROGRESS.md, step 4 of the demo, (m1)). A process declaration declares `spawn_Kind_at(Place, Args, Mailbox, !IO)` beside `spawn_Kind` (Process declarations as implemented). At `host` it is `spawn_Kind`. At `gpu(N)`, a kind declared `on gpu` calls `process.spawn_kernel` with the module's and the kind's names and its arguments' words, which `process.gpu_words({A1, ..., An})` gives, built into code generation (`KindWords`, `MLIRGenProcesses.cpp`): one for an integer, a float (its bits), a character or an enumeration, five for a mailbox (its handle), and for a record, a tuple or a notag its fields' words in turn, nested records too (2026-12-06). The kind's start, `merk_process_<kind>`, follows the same rule to make the values again, so a record crosses as its fields, with no cell on either side. An argument of another type is reported as not yet implemented at the process declaration, in the host's compile and the kernels' (`CodeGen/process-record-arguments.m` and its GPU run, `process-kernel-errors.m`). *Rejected:* a record as its C bytes, which the runtime could copy by its descriptor: the start would read a struct at an offset, and the host's packing would go through a polymorphic call for each spawn; the type class `process.gpu_argument`, the first version's, which needs an instance for each record type. A kind that runs on the host is a software error at `gpu(N)`, as is a GPU that does not exist, or a module without an image for that GPU's architecture.
- **Sleeping** (2026-12-18). `process.sleep(Milliseconds, !IO)` waits without receiving, as Erlang's `timer:sleep`, which is `receive after T -> ok end`: the messages that come meanwhile stay in the mailbox, which a receive with a timeout on the process's own mailbox would take. On the host the process parks as a receive's wait does (`Block`, `runtime/process.cpp`, `merk_process_sleep`), so its worker runs others, and a message that wakes it early parks it again; a thread that cannot suspend sleeps itself. On a GPU it looks at its GPU's clock about every 8 microseconds, checking for a stop and giving back the blocks of messages it freed, as a waiting receive does (`merk_device_sleep`). A stop ends a sleeping process as it ends a receiving one. 0 returns at once and a negative time is a software error (`CodeGen/process-sleep.m` and its GPU run).
- **The GPUs** (`runtime/devices.cpp`). The first use calls liboffload's `olInit` and takes its devices other than the host, each with a context and its name and UID. A GPU's number is OpenMP's for it, found by UID with `omp_get_device_from_uid`, so that a region and a process name a device alike; one that libomptarget does not number, or every GPU without libomptarget, is numbered after OpenMP's devices in liboffload's order. liboffload itself has no numbers, only handles in `olIterateDevices`' order, and libomptarget numbers devices in the order that compatible images are first registered. The runtime's RPC callback is registered with each platform. Memory and copies use libomptarget for OpenMP's devices and liboffload for the others. liboffload's functions are declared weakly in `runtime/liboffload.h`, from its `.td` files, since its generated header is built after merkrt; a program with GPU kinds links `-lLLVMOffload`.
- **A spawn** (`runtime/gpu-processes.cpp`) loads the module's image on the GPU the first time (`olCreateProgram`), and sets its `merk_device_number`. A GPU's processes run in one kernel, the image's `merk_place`, a wave for each process (2026-11-11, docs/INPROGRESS.md, GPU processes that run loops, one kernel for a GPU's processes). The first spawn of one of a module's kinds launches it cooperatively, with as many teams of 256 threads as are resident at once on the GPU's compute units for processes (`runtime/compute-units.h`), on a queue limited to them that the GPU keeps for the program's life. Each team counts itself started (`PlaceTable::started`). The plugin counts the teams that fit by their registers and local memory, as if the units were the kernel's alone. But other programs' waves can take some of the room, such as the desktop's on a GPU that drives the display, and the GPU may not hold every team's scratch. So when some teams have started and no other starts for 200 ms, the spawn ends the kernel and launches it again with as many teams as started; each relaunch has fewer, so it ends. Each shrink is said on the standard error ("Merkurius runtime: GPU 0 started 57 of the 80 teams ...; launching it again with 57"), as fewer teams may make a program slower, as a benchmark on a shared machine. On the gfx1030 with a desktop, 80 teams on 40 units started whole in about 4 of 5 launches with only the desktop, and fewer with Firefox and Steam open; 57 to 73 started otherwise (2026-11-16). The spawn fails only if no team starts within `MERK_TEAMS_STALL_MILLISECONDS` (`process-teams-gpu.test`, whose 16 KiB stack on one pair of units starts only some teams). The kernel's table (`runtime/place.h`), in host memory, has a slot for each wave. A spawn makes the process's mailbox on the host, owned by the process's record there (`NewGpuProcessRecord`), which is never run but lets monitors watch the process, writes the process's kind, arena and words, its arguments and then its mailbox's handle, into a free slot, also in host memory, and sets the slot running. Lane 0 of the slot's wave, which polls it with `s_sleep`, starts the process through `merk_process_dispatch`, and when it ends sets the slot idle and tells the host (`rpcProcessEnded`), which frees the slot, ends the kernel if it was the last, closes the mailbox and fires the record's monitors, in that order, so that a watcher may spawn the next module's kind at once. A spawn fails, rather than waits, when no slot is free, or when the GPU runs another module's kernel, as the processes running there could be waiting for the new one. The kernel ends when its last process has ended, and the next spawn launches it again, after it on the queue. The GPU receives from the mailbox through its ring, as a region does. The handle's place is still the host's, 0, until handles are routed by place. Messages between GPU processes, regions and host processes all go through the host's mailboxes, so a device's number only chooses memory.
- **Memory.** Each GPU process has an arena of its own: the host allocates its words on the device and writes their address into the process's slot, and the wave clears them and keeps the address in LDS while the process runs, where the device's runtime finds it in a process's image. A region's cells and its table of rings go when it ends (The arena, below). When a GPU process ends, the host, on the plugin's thread, closes its mailbox and takes the mailbox's ring and the copy of a message there (`merk_mailbox_close_ended`); that thread must not call liboffload, so a thread of the runtime's, the reaper, frees them, the arena and its chunks and the process's words, and a kernel's table once a host function queued after the kernel says it has ended. The process counts as a user of its mailbox's ring until then (The mailbox's ring, below). The program ends at once when main does, even while GPU processes run. With `MERK_CHECK_DEVICE_MEMORY` set, the program's normal end reports how many chunks of the devices' arenas and how many rings are still allocated, for tests. Rejected: freeing the shared arena when the last GPU process ends, as a server whose GPU processes overlap would never free it.
- **Messages** (step 4e). A message that is neither one word nor an array of one-word elements, of a ground type with no higher-order argument, is copied by its `type_info` (`runtime/copy.h`, the host's copy, templated on where the cells go), between GPU processes or target regions and the host's mailboxes. The device's compile passes the message type's `type_info` to `merk_device_send_term` and `merk_device_receive_term`, and keeps its descriptors' functors, by which the copy walks, though not their unify and compare entries. A send copies the message into chunks of host memory that the host gives (`rpcPinnedChunk`), and the host queues it from there (`rpcSendTerm`) and frees them. A mailbox that a device receives such messages from has a ring of terms, whose slots only say that a message is there: the device asks the host to copy the oldest into host memory (`rpcTakeTerm`), copies that into its arena, and moves the ring's head, after which the host frees its copy (`merk_mailbox_copy_for_ring`). A mailbox that closes frees the copy if the head has passed its message, as it has when a GPU process ends after its last receive; a copy the device may still be reading goes with the ring, when the last region or GPU process that attached it ends. A message that a device has taken from its ring is freed when the host next trims the ring, and those still in it when its mailbox closes are freed then: a device reads a word in the ring, and the host copies any other message, an array as a term, with the mailbox's lock held, so nothing reads a message after its lock is released. With `MERK_CHECK_PINNED` set, the program's normal end waits up to ten seconds for running regions and GPU processes and reports how many chunks of such copies are still allocated, and with `MERK_CHECK_MESSAGES` how many queued messages neither a process read nor a mailbox freed, leaving out those still in open mailboxes, whose processes may still run, for tests. A copy for the other image refuses a closure and an existentially typed constructor's `type_info`s and `typeclass_info`s, which name the other image's procedures and descriptors ("cannot copy a closure between the host and a GPU"); since step 5a a message type that is not flat is reported at compile time, which leaves the refusal as the runtime's own check. A team mailbox still holds only one-word messages and arrays.
- **Tests.** `CodeGen/process-gpu-messages.m` and `-gpu.test`: a counter that takes `add(N)` and `get(Reply)`, a ping-pong of a hundred rounds between two GPU processes through the host, a list and a string to a GPU process and back, and a closure that cannot cross; `CodeGen/omp-target-term-messages.m` and `-gpu.test`: a target region that receives and sends a point, a string, a list and an array of strings. `CodeGen/process-spawn-at.m` spawns at the host and checks the software errors; `CodeGen/process-spawn-at-gpu.test` spawns on the GPU with an `int`, a `float`, a `character` and a mailbox, ends a program while its GPU process waits, and runs a program compiled for another GPU. `CodeGen/process-places.m` and `-gpu.test`: a module's processes one after another in its kernel, a spawn of another module's kind while that kernel runs, and spawns until no wave is free. GPU tests that spawn GPU processes run under `%gpu-env`, which limits the offload plugin's queues to compute units 0-39 (`LIBOMPTARGET_AMDGPU_CU_MASK`), so that a GPU that drives the display keeps units for it.

#### Handles, routing and places

A mailbox handle says where the mailbox's queue is, so that `send` can choose
how to reach it, and a message can travel from a GPU to its host, to another
node and on to a GPU there, without the program naming the path. Systems that
let GPUs communicate address a flat rank instead: NVSHMEM and rocSHMEM put and
get on a symmetric heap from device code, GPU-aware MPI is driven from the
host, and NCCL's device API is newer and addresses ranks too (What the
hardware offers, below). Realm, Legion's runtime, is the closest: its ids
for processors and memories encode the node and the kind of place, but it
runs tasks rather than passing messages.

**The handle** is small and fixed in size: the node id, the place, and the
process, mailbox and generation numbers and the secret (Remote mailboxes,
sendability and failure). What else is known about a node or a place is in
tables that nodes exchange when they connect, as they exchange their type
tables (Types instead of atoms).

- **Node id.** A random 128-bit id chosen at start-up, with an incarnation
  number, as Erlang's `creation`. Discovery maps it to the node's transports,
  such as TCP, a Unix socket or later RDMA, so a node that reconnects or
  changes transport keeps its handles valid. Rejected: an IP address and a
  process number, since an address is not an identity: machines have several
  interfaces, NAT and containers rewrite addresses, and process numbers are
  reused.
- **Place.** A small number into the node's place table, 0 for the host.
  Each entry gives the place's kind, host or GPU, its architecture, such as
  `gfx1030`, its OpenMP device number, and a stable physical identity, the
  device's UUID or PCI address. Rejected: the OpenMP device number alone,
  which depends on the process and on `ROCR_VISIBLE_DEVICES` or
  `CUDA_VISIBLE_DEVICES`, so another node cannot interpret it. The physical
  identity lets two nodes on one machine see that they share a GPU, or that
  two GPUs are peers, which is what makes a direct path possible. OpenMP 6.0's
  `omp_get_uid_from_device` and `omp_get_device_from_uid` map a device number
  to a unique id string and back, and libomptarget implements them
  (`offload/libomptarget/OpenMP/API.cpp`; on the device they return nothing).
  Its plugins form the id from the vendor's UUID, `cuDeviceGetUuid` or HSA's
  `HSA_AMD_AGENT_INFO_UUID`, prefixed with the plugin's name. An AMD agent
  without a UUID reports `GPU-XX`, and the plugin then falls back to the device
  number, which is not stable; the Radeon RX 6950 XT (gfx1030) of our test
  machine is one. For such a device the place table uses its PCI address from
  HSA instead. The host's id is not unique, so the host place is named by the
  node id alone.

**Routing.** `send` compares the handle's node and place with its own:

- **The same place:** the message is queued locally, as now.
- **Another place of the same node:** from a device to the host over libc's
  RPC; from the host to a device by writing into the mailbox's ring in
  host-pinned memory, which the device reads directly (memory of the device
  itself would need the plugin to map it for the host); from a device to another device peer to peer where
  `hipDeviceCanAccessPeer` allows it, and through the host otherwise.
  `omp_target_memcpy` between two devices is a portable first version.
- **Another node:** to the next hop of the node's route table, encoded once at
  the source. Each hop forwards the bytes without decoding them (Opaque
  payloads at relays), and only the destination decodes them; a GPU there gets
  them from its host.

Each node computes its route table at the handshake from the place tables.
It is the only thing that changes when direct paths, such as GPUDirect RDMA,
are added, and programs never see it.

**What the hardware offers** (checked 2026-11-06). A GPU runs no network
stack, so it never speaks IP itself, and connections, addresses and the setup
of every transport stay with its host. The data, though, often bypasses the
host's CPU and memory, and on some systems the GPU starts the transfer
itself. From the most common to the most direct:

1. **The host sends from GPU memory.** With GPUDirect RDMA, or AMD's
   ROCmRDMA, the NIC reads and writes GPU memory directly over PCIe, but the
   CPU posts each operation. This is what GPU-aware MPI does, such as Cray
   MPICH on Slingshot. On Frontier each of a node's four MI250X modules has a
   Slingshot NIC attached to it. On Aurora the eight NICs of a node hang off
   PCIe switches at the CPUs, not at its six GPUs, yet data still passes
   between the GPUs and the NICs without going through CPU memory. On El
   Capitan each MI300A has a x16 link to its NIC. AMD documents ROCmRDMA for
   Instinct accelerators, with a large BAR and the IOMMU off or in
   pass-through; nothing found says that a consumer Radeon supports it.
2. **The GPU starts the operation.** The host creates the NIC's queues once,
   in GPU memory or mapped into it, and kernels then post work and ring the
   NIC's doorbell themselves, with no CPU proxy. NVSHMEM's IBGDA transport does
   this on InfiniBand, with Mellanox NICs; NVIDIA's guide notes that a GPU
   thread fills in a work request more slowly than a CPU thread, so each
   message takes longer, though throughput at scale is better. rocSHMEM's GDA
   backend does the same on AMD GPUs with Mellanox, Broadcom Thor and Pensando
   Pollara NICs, and falls back to a host proxy when it cannot; AMD provides
   it with limited support. NCCL has a device-side API for GPU-initiated
   networking since 2.28.7, still marked experimental, over GDAKI or a CPU
   proxy. HPE's stream-triggered operations on Slingshot 11 are a step short of
   this: the CPU queues operations on the NIC as triggered operations, in
   advance, and the GPU's stream triggers them, so the CPU is out of the
   control path when they run. A 2026 implementation for MPI's
   point-to-point operations over the CXI libfabric provider ran on up to
   8,192 of Frontier's GPUs. All of these address registered memory at a
   rank, not a mailbox.
3. **Loads and stores between GPUs.** Within a node, GPUs joined by NVLink or
   Infinity Fabric read and write each other's memory directly, as Frontier's
   and El Capitan's do. NVIDIA's GB200 NVL72 makes one NVLink domain of the 72
   GPUs of a rack.
4. **Memory shared by the CPU and the GPU.** The MI300A's CPU and GPU cores
   share the same HBM, with one virtual address space, though memory from
   `hipMalloc` is faster for the GPU than memory from `malloc`. On Grace
   Hopper (GH200) each has its own memory, and either reads the other's over
   NVLink-C2C, coherently, including memory from `malloc`. There, a message
   between the host and the device is a write to memory, and the round trip
   over PCIe and the coherence questions above largely go away.

**Places say what they can do.** Routing needs to know which of these a pair
of places can use, so each entry of the place table also gives:

- whether the place's memory can be registered with which of the node's NICs
  (level 1), and whether the GPU can post to their queues itself (level 2);
- which of the node's other GPUs it can reach by peer loads and stores, and
  over which link (level 3);
- whether it shares memory with the host, coherently or not (level 4).

The route table then has five kinds of hop: through the host, which works
everywhere; a send from GPU memory posted by the host; a send posted by the
GPU into a mailbox's queue in the remote GPU's registered memory; a peer
store; and a write to shared memory. In every case the host keeps the
control path: it makes the connections, registers the memory, creates the
NIC's queues and does the handshake. A GPU is a place of its host's node even
on the most direct hardware. The transports under the node id are libfabric,
as Slingshot's CXI provider, UCX or verbs endpoints, with TCP as the fallback.
Only the relay through the host can be tested on our machine, whose gfx1030
is a consumer GPU; the direct paths need Instinct or NVIDIA datacenter GPUs
with RDMA NICs.

**What choosing among links adds** (discussed 2026-11-08; not built). With two
GPUs joined by Infinity Fabric, or by NVLink and NVSwitch, the program still
names only a mailbox, and the route depends on the pair of places. Going
faster than through the host needs four more things than the table above:

- **Where the mailbox's queue lives.** Every queue is on the host today. To
  gain from a fast link, the queue must be in memory that the sending GPU can
  write directly, normally the receiving GPU's. So the queue's place is part of
  the choice, made when a device first uses the mailbox.
- **Several senders.** The host's queue is protected by a lock, and the ring it
  fills has one producer. GPUs writing straight into a peer's ring have no such
  lock, so that ring needs its slots reserved atomically.
- **The order of messages.** Messages from one sender to one mailbox stay in
  order, and mixing routes can break that: small messages through a ring and
  large ones through a copy can overtake each other. Either a sender and a
  mailbox keep one route, or messages carry sequence numbers.
- **The size of the message.** A small message suits a direct store into the
  ring. A large one suits a DMA copy, with only its address and size going
  through the ring. So the lookup is by source, destination and size class.

#### Send and receive in a target region

A target region whose goal threads `io` may send and receive. It is then, in
effect, a short-lived process on the device, beside the persistent GPU
processes above. It is the restricted first version's form, and has its
limits until they are lifted. Handles are flat values, so they are mapped into the region
`to` as any other value.

- **Before there is a scheduler,** the thread of the process that launched
  the region waits for it, and the host's bridge thread forwards the
  region's messages. The region's partner is then a process elsewhere: in
  the first slice, the main process of another node (The route there).
- **The launch does not block,** once there are processes. A region that waits for a message from a CPU
  process of its own node would deadlock if the thread that launched it
  waited for it and was the one that runs that process. A region that
  communicates is launched asynchronously, as with `nowait`, and the Mercury
  process that launched it is suspended until it completes; its thread goes
  back to the scheduler.
- **Only the sequential part sends and receives.** `io` threads through the
  sequential part of the region, its initial thread in a generic kernel, and
  there `send` and `receive` work as on the CPU. The iterations of a
  `teams distribute parallel do` have no `io`, so they cannot. This is
  wanted: a receive in an iteration depends on forward progress between
  teams, which GPUs do not guarantee beyond the teams that fit at once, so
  a team could wait for a message that only a team not yet running would
  send.
- **Loops produce messages as values.** An iteration's messages are its
  results, in an array or a reduction into an outbox, which the sequential
  part then sends. Messages are batched, as their latency asks (Latency,
  above), and nothing sends from each lane. Rejected: `send` from each lane,
  which needs `io` in the iterations and contends for the RPC's ports.
- **No spawn in a region** (decided with the user 2026-12-16). A region is
  code on a GPU, so a spawn in it, or in what it calls, would be a GPU
  spawning a process. The GPU code checker reports it in the host compile,
  so that it is an error whether or not the program is compiled for a GPU,
  where the region would run on the host (`Semantics/processes/gpu-spawn.m`).
  Work that spawns is spawned before the region, or is a process kind
  declared `on gpu`; a GPU process cannot spawn yet either
  (docs/INPROGRESS.md, Spawning from a GPU process: later), which the
  checker reports in the same way.
- **Mailboxes made in a region live as long as it does.** A message that
  arrives after the region has ended goes to a mailbox nobody reads, as for
  a closed mailbox; the generation number tells them apart.
- **A kernel that faults** sends a `down` message to whatever monitors the
  region's process, with a reason saying that its place failed.

- **As implemented** (2026-11-07, docs/INPROGRESS.md, The device's side
  of the first slice): a target region sends one-word messages, integers,
  floats, characters and constants of a type of constants only, with
  `process.send` in the region or in a procedure it calls: in the device's
  compile every procedure runs on the device. A handle crosses as a cell
  of five words (Lowering, "OpenMP target regions"). The send is a call of
  `merk_device_send` with the handle's cell, the message type's key and
  the message as a word. The key is a 64-bit hash (xxh3) of the type's
  name, computed by code generation, since the host encodes the message by
  the host's `type_info` if the mailbox is another node's, and a procedure
  that a region calls has no host value to take it from: the host's
  compile of a module with target regions registers each key of its
  sends' ground one-word message types with the type's `type_info`, in a
  procedure that runs at start-up (`merk.constructor`, a C constructor in
  `.init_array`), and the callback looks the key up; two types with the
  same key stop the program at registration. Rejected: the device sending
  its own `type_info`'s address, which the host maps back through
  libomptarget's table of declare target globals, which has no reverse
  lookup, so the host needs a registry anyway; and giving procedures that
  regions call the `type_info` as an argument, which changes their
  signatures in both compiles and every caller's. Outside a region, a send
  that the device does not have, such as a polymorphic one, stays the call
  of `process.send`, an error only if a region calls its procedure. On a
  GPU, `merk_device_send` is the device's
  runtime's (`runtime/device/device.cpp`), which sends the opcode
  `'m' << 24 | 1` (`runtime/rpc-opcodes.h`) over the offload plugin's RPC
  server; `merkrt` registers a callback for our opcodes with
  libomptarget's `__tgt_register_rpc_callback` at start-up, weakly, so
  that programs without offloading link without it
  (`runtime/offload.cpp`). The callback queues the message with
  `merk_mailbox_send`, which sends it on if the mailbox is another node's,
  and answers, so that the device's send returns once the message is
  queued: without the answer, a region ended before the host had queued
  its messages, and a later send could take another port and be served
  first. On the host, `merk_device_send` is `merkrt`'s, which queues it
  directly. Arrays of one-word elements are sent too (The device's
  communication, below); a message of another type is not supported yet.
  `CodeGen/omp-target-send.m`, `omp-target-send-call.m`, each with its GPU
  run, `omp-target-send-errors.m` and `omp-target-send-polymorphic.m`.

  The first slice (`CodeGen/omp-target-two-nodes.m`, with its GPU run):
  node 1's region exchanges integers with node 2's `main` over TCP, node 2
  having been given node 1's mailbox by node 1's host. A send to another
  node's mailbox is encoded and written to the connection by the callback,
  on the plugin's server thread, which TCP's flow control can then stall
  for every device of the process. The benchmarks did not show this as a
  limit (The device's communication, below); ping-pong has one message in
  flight, and large arrays are limited by the encoding and TCP.

  A region receives with `receive(Mailbox, any, Timeout, Result, !IO)`,
  one-word messages, in the region or in a procedure it calls: in the
  device's compile every procedure runs on the device, and a receive needs
  nothing of the host's, as a send needs its `type_info`; outside a
  region, a receive the device does not have stays the call of
  `process.receive`, an error only if a region calls its procedure, which
  may run only on the host. It is a call of
  `merk_device_receive` with the handle's cell and the timeout's
  milliseconds, a `merk.switch` on the `process.timeout`, which succeeds
  with the oldest message as a word; the result is `yes` of it, or `no`.
  `any`'s closure is not made. On a GPU, the device's runtime reads the
  mailbox's ring in host-pinned memory (The device's communication, below);
  between looks the device sleeps (`s_sleep`, about 8 microseconds), and it
  stops when the timeout passes by `omp_get_wtime`, the OpenMP device
  runtime's steady clock. On the host, `merk_device_receive` waits on the
  mailbox as `receive/5` does. A cell made on the device, such as `message(N)`,
  comes from `merk_device_alloc`, the device's arena. Another selector, or a
  message of another type, is an error at the receive; a selector over
  several mailboxes is an error at its closures in the device's compile.
  `CodeGen/omp-target-receive.m`, with its GPU run,
  `omp-target-receive-errors.m`, `omp-target-receive-selector.m`, and
  `omp-target-term.m`, with its GPU run.

#### The device's communication, as built

What runs today (2026-11-08) for a region's messages, within a node and
between nodes, and why. The numbers are in Measurements.

**The path of a message.** Between two nodes' regions, a message goes from
the device to its host over RPC, is encoded there, crosses TCP, is decoded by
the other node's reader thread, and is shown to the other device in a ring in
host memory. Nothing was added for GPU to GPU beyond the two halves: a
region's send to another node's mailbox and a region's receive of what arrives
are each the first slice's. Both hosts stay on the path; a copy from the device
straight to a network card is not built.

**What LLVM's offload runtime gives.** An RPC server for every device, on a
host thread while a kernel runs, speaking libc's protocol
(`libc/shared/rpc.h`); it tries registered callbacks first, then its own
opcodes, then libc's. A callback is registered with
`__tgt_register_rpc_callback`, and on the device
`rpc::Client __llvm_rpc_client`, a weak symbol of `libompdevice`, opens a port
for any opcode. `omp_target_memcpy` works from a callback, after a fix below.
One server thread serves every device under a lock, so **a callback must never
wait for a message**: it would stop every device's RPC, `printf` included.

**`parallel do` in a target region,** directly or in a procedure the region calls,
as Flang has it: a generic kernel with an `omp.parallel` in it. On a device the
thread that starts the loop has a stack the rest of the team cannot read, so the
loop's reduction variables and the scalars it uses from outside are in
`__kmpc_alloc_shared` memory, as Clang's globalization has for a shared variable
(`SharedSlots`, `ShareCapturedScalars`); pointers pass as they are. The host's slot
for a reduction is inside the region, or it would be an argument of the kernel that
the device's compile does not have. The driver turns off OpenMPOpt's SPMD conversion
at the device's link (`-openmp-opt-disable-spmdization`): its guarded form of such a
kernel faulted at address 0 when a value read from memory before the region reached
the region through a call. Not reduced further or reported; a kernel we mark SPMD,
such as `target teams distribute parallel do`, is not affected, though a generic
kernel does not get the speed of the conversion. `teams` cannot be used this way:
OpenMP does not allow statements beside it in a `target`.

**Output from a region.** On a device, `io.write_string`, `io.write_int` and `io.nl`
are io's procedures, copied into the region's compile with their foreign code
(Library code on the device, below). Their C is the host's,
`fputs(S, stdout)` and so on, which on a GPU is LLVM's libc. Its `stdio` sends each
call to the host over libc's own RPC opcodes. The offload plugin's server writes the
text into the host's `stdout` and answers once it has. So a region's output is in
order with what the host prints, through the same buffer, and is flushed as the
host's is: at the end of a line on a terminal, in blocks into a pipe or file, and
when the program exits, also after a device's error. A region on the host calls the
same C.

Each write is a round trip on the plugin's one server thread, so it is for messages,
not for a loop that is being timed. Several teams' writes may interleave within a
line, as several threads' do on the host.

Rejected:
- *Output opcodes of our own* (`rpcWriteText`, `rpcWriteInt`, until 2026-11-10),
  whose callback flushed at the end of each line. The flush was not needed for order,
  since both go into the host's one `stdout` buffer. It cost a system call per line
  into a pipe. libc's `stdio` is developed and improved upstream, and ours would not
  be.
- *Flang's I/O over RPC* (`flang-rt/lib/runtime/io-api-gpu.cpp`), which buffers each
  statement on the server, which Mercury's separate write calls do not map to.

**The transport is opcodes of our own,** `'m' << 24 | n`
(`runtime/rpc-opcodes.h`), in `runtime/device/device.cpp` and the callback in
`runtime/offload.cpp`:

| n | Name | What |
| ---: | --- | --- |
| 1 | `rpcSend` | a one-word message, by the type's key; answered once queued |
| 2 | `rpcAttach` | the mailbox's ring: its address and head |
| 3 | `rpcChunk` | a chunk for the device's arena |
| 4 | `rpcGiveArray` | an array the device made and copied into host memory, copied again for a region's output |
| 5 | | unused: was a send of an array that the host copied from the device |
| 6 | `rpcDrain` | move messages waiting on the host into the ring |
| 7 | `rpcTakeArray` | the oldest array message, copied into host memory that the device reads |

Rejected: libompdevice's host call (`__llvm_omp_host_call`), which needs a host
function's address passed into each region and allocates a copy of the
arguments for each call; and a server thread of our own, which would redo the
plugin's.

**Encoding happens on the host,** by the host's `type_info`, found by the
message type's key (As implemented, above). The device does no run-time
dispatch and never reads a `type_info`.

**A send waits for the host.** Without the answer, a region could end before
its messages were queued, and the next send could take another port, which
the server, scanning from port 0, may serve first, out of order. It costs an
RPC round trip per send, and it is what the GPU has left over the CPU between
nodes, with the wait on the ring. Removing it needs another way to keep sends
in order, such as a send ring in host memory drained by a host thread (not
designed).

**The arena.** The device bump-allocates cells and arrays with an atomic add,
in chunks of at least 1 MiB that the host allocates on the device when asked
(`rpcChunk`, `omp_target_alloc` in the callback). One thread asks at a time,
since a GPU has thousands, and the others sleep. Each region is bracketed on
the host by `merk_region_enter` and `merk_region_exit`, which count the
running regions and give each a slot, one of 256 (`kRegionSlots` in
`runtime/device-ring.h`); a region that starts while all are taken waits for
one. The region passes its slot to the device as its first input, and each of
its teams gives it to `merk_device_region_enter` before it makes a cell,
which keeps the slot's words in the team's local memory: in `omp.teams`, and
in a parallel region nested in it, where an SPMD kernel's operations are. A
region's image has, by slot, the current chunk, whether a wave is asking for
one, a target teams region's table of its teams' rings, and the table of the
mailboxes' rings the region has attached (The mailbox's ring, below). A
chunk request carries the slot, and `merk_region_exit` takes back the slot's
chunks on each device, so a region's cells go when it ends, though other
regions or GPU processes still run (2026-11-10;
`CodeGen/omp-target-region-arena-gpu.test` runs 40 regions beside a waiting
GPU process within a 32 MiB limit).

A short region pays for its arena only once (2026-11-11). The host keeps up
to 16 chunks of 1 MiB a device that regions have finished with, counted
towards the limit and freed if an allocation would pass it, and gives them to
the next to ask, without `omp_target_alloc` or `omp_target_free`. The slot's
words are cleared by the next region of the slot on the device, not by the
host: the host gives the slot with a generation, new each time, in the high 32
bits of the region's word, and the first lane of each wave compares the slot's
generation with it as the region starts; the first to find it older swaps in a
mark that it is clearing, clears the words, and stores the new generation,
while others that see the mark wait. It is the first lane of each wave, so
that no lane spins waiting for a lane of its own wave, which is masked off
beside it. `CodeGen/omp-target-region-slot-reuse-gpu.test` reuses one slot
600 times, with team tables and rings in it; without the clear it hangs. Each
region that allocated cost about 45 µs more than one that did not, the
allocation, the free and the host's copy to clear the slot; now it costs about
the chunk's RPC (Measurements, Target regions). Rejected: the host clearing
the slot as before, a synchronous copy to the device of about 12 µs per
region; clearing it at `merk_device_region_enter` without a generation, since
a team that starts late would clear what earlier teams of the region had
made; and the device keeping freed chunks itself, which needs a free list on
the device shared by regions and processes, for the same saving. Rejected: one arena for the image, freed
when the last running region ends, as it was, since regions that overlap, or
any region beside a GPU process, which lives as long as it likes, never let
it end; a table on the device keyed by a launch id, its entries in the
image's arena, since the entries then pile up while anything runs; an arena
that the host allocates on the device at each launch, which costs a device
allocation and copy per region and needs the device before the region has
chosen it; and keying by the launch's kernel-argument address, which the host
cannot match to the region's end. The chunks are limited to 8 GiB in all, or `MERK_DEVICE_ARENA_BYTES`, past which
the program stops with an error: a runaway allocation otherwise fills the VRAM
and can make the driver reset a GPU that also drives the display, as one did.
`Fail` there uses `_Exit`, since `exit` on the server thread hangs.

**Arrays of scalars,** `array(T)` for a one-word `T`. `runtime/array.cpp` is
also compiled for the device, allocating in the arena. The wire format is
8-byte little-endian items, the length and then the elements.

- **A send** copies the array into host memory (`rpcPinnedChunk`), and
  `rpcSendTerm` gives the host the copy, which the send copies into the
  message's fragment or encodes. The host keeps the chunks of host memory
  that it frees, for the next message of their device and size, as
  allocating one took about 85 µs from 8 KiB. On a GPU whose waves have 64
  lanes, gfx9's, an array of 8 KiB or more (`rpcDmaBytes`,
  `MERK_GPU_DMA_BYTES`) goes by its address instead
  (`rpcSendArrayFromDevice`): the device's release at system scope writes
  it back from the L2, and the host copies it out of the device's memory
  with `olMemcpy`, 512 KiB at a time, and sends that. On gfx90a it raised
  a send within a node from 130 to 170 MB/s to 2.4 to 3.8 GB/s from 2^16
  words (benchmarks/array-messages, "On gfx90a").
- **A receive** is the ring giving the size, `rpcTakeArray` copying the message
  into host memory that the device reads, and the device copying that into an
  array in its arena. The device decides the place, so the arena's accounting
  stays on one side. On gfx9, from the same 8 KiB as a send, the device makes
  the array first and gives the host its address (`rpcTakeArrayInto`), the
  host copies the message straight into it with `olMemcpy`, and the device
  makes an acquire at system scope: on gfx90a a receive within a node went
  from about 115 MB/s to 3.1 to 7.0 GB/s.
- **Rejected: copying into or out of the device's memory while it runs**
  (`omp_target_memcpy`, `olMemcpy`), as both did until 2026-11-10. The
  arena is coarse-grained memory, whose lines the device's L2 cache keeps
  without regard to a DMA copy; a system-scope fence on gfx10 invalidates
  the L0 and L1 caches but not L2. A GPU process that took an array, the
  first thing in an arena whose memory another process had used, read old
  cells, and a GPU page fault followed (`process-gpu-arrays-gpu.test`).
  Regions met it less as they start as kernels, when the caches are
  invalidated. The copy was faster: a send from a GPU within a node reached
  about 1.2 GB/s. One lane copying word by word is slower, until messages
  travel as their bytes and a wave's lanes copy them together
  (docs/INPROGRESS.md, GPU processes without omp target, step 5). Both came
  back for arrays of 8 KiB and more on gfx9: a copy out of the device's
  memory, as its release at system scope writes back the L2
  (`buffer_wbl2`), and a copy into it, as a probe found the copy engine's
  writes reaching the L2 of a running gfx90a kernel, though its acquire
  invalidates no L2 lines of the device's own memory (AMDGPUUsage, Memory
  Model GFX90A; INPROGRESS, Messages between GPU processes on one GPU,
  step 4).
- **Copied and encoded as blocks.** An array of scalars is copied into a
  message with one `memcpy`. An array of `int`, `uint` or `float` (64-bit
  ones) is encoded and decoded as one, its bytes on the wire being its bytes in
  memory; other scalars are not, as `char`s and enumerations are checked when
  decoded, and narrower integers masked. An element-at-a-time encode by
  `type_info` had capped sends between nodes at 300 to 700 MB/s.

**The mailbox's ring** (`runtime/device-ring.h`). The device looks for a message
by reading host-pinned memory (`llvm_omp_target_alloc_host`) directly, with no
RPC and no host thread involved.

- **One ring for each mailbox a device receives from,** 64 slots. The first
  receive attaches it (`rpcAttach`); the device keeps its address in a table
  in the arena, by the mailbox's slot, chaining entries that collide, as
  replacing one would call the host at every look.
- **The host's list stays the mailbox's queue;** the ring shows the device its
  oldest messages. A slot is a word message itself, or an array's size. The
  device moves `head` when it has taken a message, and the host drops it from
  its list.
- **What does not fit waits on the list,** in order, and a flag tells the
  device to ask (`rpcDrain`), after which it looks again, so that a receive
  with no time to wait still finds it.
- **A ring lives while something running has it attached:** the regions
  that attached it, each counted once by its slot, which the attach request
  carries, and the GPU process whose mailbox it is. As the last of them
  ends, the ring is detached and freed, and the mailbox is its list alone,
  holding what the device did not take, so a mailbox can pass between
  regions and the host. A region keeps its table of rings in its slot, so a
  later region attaches again, with one RPC, and never finds a ring that has
  gone. A mailbox that closes while a region still reads its ring hands the
  ring, and the copy of a message the device may still be taking, to an
  orphan, by the mailbox's slot and generation, which the last user frees
  (`merk_mailbox_region_ended`, `merk_mailbox_close_ended`). Nothing waits
  for a moment when nothing runs, which beside a GPU process may never come
  (2026-11-10; `CodeGen/omp-target-region-rings-gpu.test` runs 40 regions,
  each receiving from a mailbox of its own, beside a waiting GPU process).
  Rejected: freeing every ring when the last running region ends, as it
  was; keeping the regions' tables of rings in the image, whose entries
  would outlive the rings they point to; and a pool of rings for reuse,
  until a measurement asks for it, as a region that receives allocated a
  ring before too.
- **One device for each mailbox:** a second device attaching to a mailbox
  while its ring is in use stops the program with an error. A ring has one
  consumer.

Why host-pinned memory (chosen by the user, 2026-11-08). The first design
had a queue in device memory that the host writes. A probe measured a one-word
round trip between a host thread and a kernel through host-pinned memory at
2.0 µs, against 7.5 µs for an RPC round trip and about 10 µs for
`omp_target_memcpy`, so a queue the host could reach only by copying would
be slower than the poll it replaced. Rejected: device memory mapped for the
host (a large BAR), which needs the plugin to offer it, a change to take
upstream, and depends on the machine; its gain would be the device's looks not
crossing PCIe. **On an APU** there is one memory, so this choice is the better
one there too.

**Unified shared memory** (not built, not measured; no APU here) would go
further for arrays: the device could read a received array where the host has
it, with no copy into the arena, and a send could give a pointer in place of
the host's copies. The message's memory must then live as long as the device
holds it.

**The host spins before it blocks.** A round between nodes had three blocking
wakes, each node's reader thread and the receiver's wait, and a wake costs more
than the round's other steps (this machine's deepest idle state alone takes
18 µs to leave). A thread about to block for a message spins first, for 50 µs,
or `MERK_SPIN_MICROSECONDS`, 0 for none: on the socket with `MSG_DONTWAIT`,
and on the count of arrivals. **It yields as it spins:** without that, a round
with both nodes on one core took 237 µs in place of 39, as the spinner kept the
core from the thread it waited for; with it, 28. A receive with no time left
does not spin. The cost is up to 50 µs of a core for each wait.

**Choosing a device.** `device(N)` on `target`, on a combined target loop and
on `target data`, on the target leaf, as Flang's: the operand `device` of the
operation, evaluated on the host. N is a non-negative integer, or an integer
variable bound before the directive; a stock compiler reads the clause as a
comment, so such a variable should have another use, or it warns of a singleton.
Other terms and `ancestor` are reported as not yet implemented. A number the
machine does not have stops the program in libomptarget, with or without
`OMP_TARGET_OFFLOAD=MANDATORY`. A number that names the host is an error,
at compile time when written and when the region starts for a variable
(Target regions, "No if and no nowait"). Only device 0 has been run, on this machine's
one GPU.

**Using several devices at once.** A target region blocks the thread that
launches it, so `main` alone runs one at a time. Two ways are open with
`device(N)`: regions launched from the threads of `omp.parallel`, or from
Merkurius processes, once the scheduler exists (`nowait` is not supported,
Target regions, "No if and no nowait"). The rest of a node with several GPUs is still to do: each GPU as a place
of its own, with a place table and a stable identity, and a direct path between
two GPUs, which goes through the host's mailboxes today. A mailbox's ring has
one device at a time (above).

**Fixes this needed in LLVM,** candidates for upstream:

- The AMD plugin queued a small copy behind a running kernel's own copy back
  on the same copy engine, so `omp_target_memcpy` from a callback waited for
  the kernel, which waited for it. A copy with a pending dependency is now
  submitted once the dependency completes.
- MLIR's `omp-stack-to-shared` freed shared memory between a `musttail` call
  and its return.
- MLIR's `omp-host-op-filter` kept the arguments of every block of the host
  function, which broke regions in branches.

**What the plugins lack, for later.** A stable identity for a GPU (the gfx1030
has no UUID, and liboffload no PCI address), which the place table needs once a
node has two GPUs or nodes compare places. RPC on the host plugin, so the
device's transport does not run on the CPU, and a region on the host calls the
host's runtime directly (Testing on the CPU, below).

**Tested.** `omp-target-receive-ring.m` (more messages than the ring holds, a
mailbox passing between regions and the host, colliding table entries),
`omp-target-two-nodes.m` (one region, or both nodes in regions, each on the CPU
over TCP too), and their GPU runs. Two processes on one machine stand for two
machines, over loopback, sharing its one GPU: two GPUs, two machines and a real
network are still to be tried.

#### Testing on the CPU

With the CPU as the offload target, everything above runs on one machine,
for tests and for debugging. libomptarget has a host plugin
(`offload/liboffload/plugins/host`) that runs target regions on the CPU as on a
device, which Clang and Flang use with
`-fopenmp-targets=x86_64-unknown-linux-gnu`:

- **Four devices** (`NUM_DEVICES`), and so four places like GPUs on one
  machine, enough to route between places.
- **Device memory of its own,** buffers from `malloc`, so maps copy: a map
  that is missing or wrong gives a wrong result, as on a GPU.
- **Kernels are host code,** so gdb, rr, ASan and TSan work in device code,
  where none of them work on a GPU. Mailbox queues, the host bridge and
  routing are debugged so.

What it takes:

- **The driver.** `addOffloadJobs` in `tools/merkc/driver.cpp` offloads to
  AMDGPU only; it is to accept the host's triple as an offload target too,
  and make a device image for it.
- **A device keeps a GPU's restrictions.** No allocation in a region, no
  run-time dispatch and only flat values crossing hold in the device compile
  for any device triple, not only `amdgcn`, so that a test that passes on the
  CPU does not fail on a GPU.
- **The same transport.** A CPU place sends over libc's RPC protocol between
  threads, not through the host's own mailboxes, so that tests run the code
  that the GPU runs. `rpc.h` is generic over the number of lanes, so a client
  of one lane on the CPU should work; that is to be checked.
- **Capabilities can be faked.** A CPU place can be declared in the place
  table with any of the capabilities above, peer access, NIC registration or
  memory shared with the host, carried out by plain copies, so that each kind
  of hop of the route table is tested on one machine, including those our
  gfx1030 lacks. Several nodes are several processes on the machine. A
  message from a GPU through two hosts to another GPU then runs on the CPU,
  under a debugger.

What it cannot show:

- **Forward progress.** CPU threads always progress, so a receive that would
  deadlock between teams on a GPU completes on the CPU. A test mode runs a
  region's teams one at a time, so that waiting on a team that is not running
  hangs instead of passing.
- **The memory model.** x86 orders memory more strongly than a GPU, so a
  missing fence in the queues goes unnoticed; TSan finds races but not an
  order too weak for a GPU. Tests on a GPU are still needed for that.
- **Asynchronous launch.** The host plugin runs a kernel in the thread that
  launches it (`launchImpl`), and a `nowait` region runs as a task on libomp's
  hidden helper threads. That tests that the launching Mercury process is
  suspended, though not with a GPU's timing.

#### The device runtime

Discussed 2026-11-07. Code on a device that uses only scalars and arrays of
scalars, with lifetimes known at compile time, needs almost none of the
runtime a CPU process has, so the device's own runtime is a few hundred
lines beside the OpenMP device runtime, which a target region needs anyway.

**What the device does without:**

- **A collector.** An array of scalars holds no pointers, so nothing is
  traced, and with known lifetimes nothing has to be found: no stack maps,
  safepoints or write barriers on the device.
- **Type information at run time.** `type_info`s and `typeclass_info`s serve
  polymorphic code and generic unification, comparison and writing. Device
  code is monomorphic, so code generation specializes all of it.
- **General allocation.** A device's `malloc` is slow and fragments memory.

**What it keeps:**

1. **The arrays a region uses,** which the host allocates and maps in with
   `map` clauses, as target regions do now.
2. **An arena for arrays made on the device,** one for each launch or each
   process: allocation bumps a pointer, and everything is freed at once when
   the kernel ends or the process resets it. This is region-based memory
   management in its simplest form; mmc had a region grade (`rbmm`, after
   Phan and Janssens), which is why `grade(rbmm)` is a trace goal's test. If
   the sizes are known when the kernel starts, the host sizes the arena
   exactly, and it cannot overflow.
3. **Uniqueness for the rest.** An `array_di`/`array_uo` update is in place,
   and the last use of a unique array is known at compile time, so the
   compiler can reuse or free its space (compile-time garbage collection, as
   Mazur's thesis on structure reuse for Mercury has it). A `send` of a unique
   array hands it over: the sender cannot use it again, so nothing waits for
   the send to finish before the array is reused, and nothing is copied
   defensively.
4. **Mailboxes:** a small ring in host-pinned memory that the host writes into,
   and `send` and `receive` over libc's RPC. Flat messages are copied with
   `memcpy`, so the host and the relays forward bytes without reading them.
   libc's RPC moves a small buffer for each lane on each round trip, so a
   large message is written by the host straight into device memory, and
   only its address and length cross by RPC.
5. **Errors.** An index out of range, or an exception nothing catches,
   reports through the RPC, as `printf` does, and traps; the first version
   does not unwind on the device. A process that traps is a place's failure
   for its monitors (Send and receive in a target region, above).
6. **A small stack** for each thread. Tail calls and last call modulo
   constructor keep loops flat; recursion that is not a tail call is kept
   shallow, as a device thread's stack does not grow.

**Messages and memory on the device.** Decided by the user on 2026-11-10.
The GPU is for fast parallel execution of work that splits easily, not for
pointer structures such as lists and trees; where two places share no
memory, copying a message and sending it is the better option. Step 4e
(`INPROGRESS.md`, GPU processes without `omp target`) had let GPU processes
and target regions send and receive any ground term, copied by its
`type_info`, which moved away from the flat messages and known lifetimes
above. This brings them back.

- **Messages to and from GPU code are flat,** in GPU processes and target
  regions alike: a fixed-size value of scalars, enumerations and mailboxes,
  such as `add(int) ; get(mailbox(int))`; or one block of variable size, an
  array of scalars, a multi-dimensional array or a view of one, or a
  string; or a fixed part followed by one such block, as
  `edges(int, array(uint8))`; or a shared array's handle (below). No
  message holds a pointer,
  so any sender writes it where the receiver reads it, as bytes, and the
  receiver reads it in place. A message type of another kind in a GPU
  kind's or a region's `send` or `receive` is an error at compile time.
  Messages between the host's processes keep any type.
- **Flat records** (added by the user on 2026-11-10), as Fortran's derived
  types and C's structs are used in GPU code, such as the element of an
  array of particles, or the accumulator of a reduction that OpenMP's
  `declare reduction` combines: a type of one constructor, not recursive,
  whose fields are flat, that is scalars, enumerations, mailboxes, other
  flat records, which are inline, and arrays of a size fixed by the type
  (INPROGRESS, step 5, "Flat records"). A tuple of flat types is one too.
  It has a layout of its own, C's for the target, so that its bytes are
  the same on the host and the GPU and in C or HIP code. In GPU code it is
  a value, never a cell: it is kept in registers or on the stack, passed
  and returned by value, and an array of them holds them inline, so
  nothing made in one iteration of a loop, or one call of a recursion,
  outlives it but by being copied into the next by value, or stored into an
  array. A flat record is a fixed-size message, and an array of them a
  one-block message.
- **A GPU process's code makes only such values,** checked by type: a goal
  that makes a value of another type, by a construction or as a call's
  result, is an error at compile time that names the type. GPU code is
  monomorphic, so every type is known. A GPU process then allocates only
  arrays, which are freed at their last use where uniqueness shows it, as
  compile-time garbage collection does, or when the process ends. It needs
  no collector, no turns and no check of what lives across a `receive`.
- **As built (step 5a, 2026-11-10),** `lib/Semantics/check-gpu-code.cpp`,
  after uniqueness analysis, on the bodies that determinism analysis builds.
  A value is flat when it is a scalar (the integers, `float`, `char`), an
  enumeration, a mailbox, a value of a type with constructors that is not
  recursive, has no existentially typed constructor and whose fields are
  such values, or a tuple of them; or, as a whole value only, a string or
  an array of scalars, enumerations or flat records, or a value of a type
  whose constructors' fields are such values of a fixed size but for each
  one's last, which may be a string or such an array (2026-11-13, for step 5 of
  the demo's halos: `test/CodeGen/process-block-messages.m`, at the host
  and on the GPU). `received(T)` is flat when `T` is. A
  type variable passes, as GPU kinds are monomorphic. An abstract or
  foreign type is not flat, as its representation is unknown here.
  - The messages: of a GPU kind's own mailbox, at its declaration; of each
    `send` and `receive` in a GPU kind's code or a target region, and in
    the module's procedures that they call.
  - The values: every variable that a GPU kind's code, or a procedure of
    the module that it calls, makes, but for `io.state`, `any`, a receive's
    selector, which code generation removes, and what a send or receive
    passes, which is checked as a message. A procedure of another module is
    checked by what it gives back. An array of mailboxes is such a value
    too, though no message: it holds handles, each a cell of the message
    that brought it or of the process's words, and the code keeps it to
    send to its peers by their numbers, as the places of step 5 of the demo
    do (2026-11-13, `test/CodeGen/process-mailbox-arrays.m`, a ring of
    processes, at the host and on the GPU). Freeing at the last use leaves
    alone the messages whose handles such an array holds, as storing a
    value in an array joins it to the array's class (Memory that a GPU
    process gives back), and frees the array alone.
  - Each problem is reported once, at the goal, naming the type and why:
    "recursive", "a higher-order type", "has no fixed size, which only a
    whole message may have", and so on. Tests:
    `test/Semantics/processes/gpu-flat.m` and the region cases in
    `omp-target-send-errors.m`.
  - Arrays of flat records (step 2b, 2026-11-16): a GPU process makes,
    reads, sets, fills and resizes them in place, and sends and receives
    them, alone or as a message's last field, copied by their `type_info`s
    as one block, the header's two words and the records' bytes
    (`runtime/copy.h`). The checker decides what is a flat record by
    lowering's rule (`lib/CodeGen/Records.h`), from the type's
    constructors: one constructor of two or more fields, of no type
    parameters, each a scalar, an enumeration, a notag of one, or such a
    record. A tuple is none for this, nor an array of one, which is safe,
    as it is rejected. `CodeGen/process-record-arrays.m` and its GPU run,
    and `Semantics/processes/gpu-flat.m`.
  - Fields that are arrays of a fixed size wait for flat records' step 3.
    A record message, and a target region's map of a record, still travel
    by their `type_info` copies (step 4e, above), as a cell, marked
    Temporary, until a program needs them as their bytes.
- **A GPU process's blocks** (2026-11-13, `runtime/device/device.cpp`,
  `Block`): its cells and arrays come from LLVM libc's allocator on the
  GPU, those of 1 MiB or more from a cache of large blocks that each GPU's
  image keeps, as libc asks the host for those, rounded to 2 MiB. Each
  block has a header before it, on the process's list, or for what its
  worker teams make, a list of theirs; a message it receives is a group of
  blocks, freed together. All go when the process ends, and
  `merk_device_free` frees one before (INPROGRESS, Memory that a GPU
  process gives back), which `merk.free` calls in a GPU process's image:
  a term's cell from its word without the tag, nothing for a constant's
  word. Static cells and string literals are in the image's `merk_static`
  section, which `merk_device_free` leaves alone. `MERK_CHECK_PROCESS_MEMORY`
  reports the most that a GPU process held at once.
- **Freeing a GPU process's values at their last use** (2026-11-13,
  `lib/CodeGen/Frees.cpp`): a pass on the merk dialect, in a compile of
  GPU process kinds, sorts a procedure's cells, arrays, strings and words
  into classes that live and die together, by union-find, and frees each
  class's new blocks after their last use on each path (below), and never
  between a tail call that may come back to the procedure and its return.
  A class is freed only when everything in it is the procedure's own: not
  an argument, or given to a call that may keep it; one that is returned
  is kept on the paths that return it. Summaries of
  the module's procedures, found by iterating to a fixed point, say which
  arguments a result may be or hold, whether it is a new block, and which
  arguments a procedure keeps. A block held by one cell alone, as a
  received message is by its `message(...)`, is freed through the cell,
  and so is one that a callee's new result holds, as its summary says.
  A process that answers many messages holds a bounded number of blocks
  (INPROGRESS, Memory that a GPU process gives back, f3).
- **A procedure frees what it takes by mode `di`** (2026-11-17, the same
  pass). MLIRGen marks such an input `merk.clobbered`; it is owned when
  every call of the procedure gives it a whole block of the caller's own,
  never a part of another. Then the callee takes it, always: it frees it
  on the paths that do not give it back, and its callers never free it.
  Every call is in the module: a device's compile copies what it calls of
  other modules and calls nothing it has not compiled.
  - Why: a tracking pass makes the next pass's array and gives it to a tail
    call of itself, and a class whose last use is a tail call is not freed
    by its caller. Each pass's array stayed until the process ended, 1.9 GB
    a cycle for Quicksilver's 32³ problem on one place, which ran out of
    the GPU's memory in five cycles.
  - Whole blocks: a value is whole when it is a new or static block, an
    owned argument, an update in place of a whole one, every part's of a
    branch, or a result that its callee's summary says is whole, given
    whole inputs. Recursion is taken at the greatest fixed point, as a
    result is only what its other paths give. A received message's array
    is part of the message's group of blocks: freeing it would free the
    message's other parts.
  - A result that the callee gives back in owned inputs' place is the
    caller's to free, not the inputs: the callee returned one of them, or
    freed them and returned a new block. It may stand for several, as a
    procedure that swaps two arrays each round gives back either. A
    procedure that gives such a result back itself gives it back in place
    of its own inputs that the callee took, so its callers have it too.
  - A resize that clobbers its array (`merk.clobbers`, from
    `array.resize`'s and `array.shrink`'s `array_di`) frees the old one
    right after it, when it is a whole block of the procedure's own; its
    class does not free it again on the paths through the resize.
  - Rejected: freeing `di` arguments in every callee whatever its callers
    pass, which frees a message's other parts with one of its arrays;
    leaving `di` arguments to the caller, as the pass did first, which
    leaks every block that a tail call is given; and leaving an owned
    input to the caller when a result may be it, which freed it twice
    when the callee had freed it on another path.
- **Frees on each path** (2026-11-17, the same pass). Where a block is
  freed is found for each block alone, by where values come from rather
  than by its class: a part, a construction or an update holds what its
  operands hold, a branch's result what its yields hold, a call's result
  the inputs that the callee's summary names. On each path the block is
  freed after its last use there, unless what the path gives on may hold
  it: the procedure's result, or a branch's result that a later operation
  uses. A tail call of a procedure that does not call back (the call
  graph's strongly connected components) is no loop, and the caller frees
  after it at the cost of one frame.
  - Why: Quicksilver on two places leaked about 50 MB a cycle at 16³, and
    ran out of the GPU's 16 GB in the first cycle at 32³. Classes join
    every path's values: a place that returns a driver's message on one
    path kept every batch message that it received on the others, and a
    branch whose result held the message joined it with the recursive
    call's result, so its last use was the tail call. A message received
    in a procedure kept out of line (`pragma no_inline`) left its group
    behind, as the caller freed only the `message(...)` cell, and a
    backlog's copies given to a last call that does not loop stayed too.
    With these, a place's memory is flat across cycles: 82 MB at one place
    and 44 MB at two at 16³, and 1.6 GB of the GPU at 32³ for ten cycles
    at either.
  - Rejected: placing by class, which frees nothing on any path when one
    path returns a block; and freeing after every tail call, which keeps a
    frame for each round of a process's loop.
- **Selected messages in GPU processes** (2026-12-18, the same pass and
  `Lowering.cpp`). A receive goal's `merk.select` in a GPU process gives
  each case's message besides the arms, which its matchers give by type
  (`TypedSelectEntry`, a copy of the word entry named `$value`), and the
  goal's switch on `receive_message` and `receive_nothing` becomes the
  select's `merk.ite` (`FuseReceiveSwitch`), so the cases run in its then
  part, where the arms and the message are block arguments. The pass:
  - A selected message is a new block, and the arms hold what the
    matcher's summary says of its message input (`VisitSelect`). A block
    that a condition makes is the then part's from there on, so the then
    part's argument is freed, not the condition's value.
  - The arms are a new block whose shape is the matchers' (`ShapeOf`), so
    the cells that a matcher made for them, a tuple of a pattern's
    variables inside `receive_rest(receive_arm(...))`, are freed through
    them.
  - Shapes merge by functor: each path to a block freed through a value
    also says which functors that block may have, so the parts of a
    branch that disagree on what a cell of one functor holds are told
    apart by the functors below it (`MergeNodes`), and only when they
    cannot be does nothing go through it. A receive goal of three cases
    gives `receive_rest(receive_arm(T))` and `receive_rest(receive_rest(N))`,
    whose paths through `receive_rest` disagree.
  - A block is hidden in a cell even when a branch also yields it as a
    result that nothing uses, as code generation yields a part's
    variables.
  - A new cell that holds an argument that the caller keeps, as a ping
    holds the process's mailbox, is not kept for it: the cell and the
    argument are not joined, and a summary still says that a result that
    is the cell holds the argument, and that the argument is kept if the
    cell is (`heldArgs_`).
  - A flat record's fields are numbers, enumerations and records, so
    taking one apart or making one keeps nothing.
  - Why: a receive goal that selected a ping with a mailbox could not be
    compiled for a GPU, and one that selected `add(N)` or `stop` leaked
    three cells a message. A pinger that sent `ping(Self)` kept each ping,
    since the cell held its mailbox argument. Now a ping-pong's processes
    hold the same blocks after 1000 rounds as after 10
    (`CodeGen/process-gpu-select-cells-gpu.test`).
  - Rejected: freeing the message in the select's loop, as for a flat
    record, since the arms may hold its parts; and following the message
    through the word the matcher gives, which the pass cannot name after
    the condition.
- **A target region's code may make terms,** as code compiled from ordinary
  procedures does, in an arena that lives as long as the region. A region
  is a computation and ends; a GPU process is an actor and may live for
  ever. Messages handled for long belong in a GPU process.
- **Portions of arrays travel by value:** `send_slice` sends a range of a
  one-dimensional array and `send_tile` a tile of a multi-dimensional one,
  each as a dense array of its own, copied straight from the sender's array
  into the receiver's queue, by a rectangular DMA or a strided copy kernel,
  with no packing in the program.
- **Multi-dimensional arrays** have their rank in their type, and a view of
  one is a strided descriptor, as MLIR's `memref` has: a handle, an offset,
  and an extent and a stride for each dimension, so a tile is a view, not a
  list of ranges, and views of views compose. Code generation follows
  `memref`'s semantics, so that MLIR's tiling, vectorization and mapping to
  GPUs apply. A layout stored tile by tile, which makes each tile one
  block, may come later, if measurements ask for it.
- **Shared arrays,** `shared_array(T)`, made from a unique array, are
  read-only and counted: the sender increments the count before the
  message leaves, each holder decrements it when done, and the array is
  freed at zero. An array of scalars holds no reference, so no cycle can
  keep one alive. It lives in a heap of its own on the device, not in a
  process's memory, from LLVM's GPU libc's `malloc`. Within a GPU,
  processes read it in place, as workers of a reduction that each send
  back a scalar do; another place copies it unless peer access lets it
  read it. A view of a shared array holds a reference to the whole array.

Rejected:
- **Terms in messages to GPU code,** step 4e's, which needs a walk of
  `type_info` on the device, pointers fixed up for each place, and memory
  whose lifetime the compiler does not know.
- **Turns,** decided earlier the same day: a GPU process's memory reset at
  each `receive`, with a check at compile time that nothing that has cells
  lives across one. Without cells in GPU processes there is nothing to
  reset, and the check by type is simpler than one by liveness.
- **A collector on the device,** copying with stack maps, or collecting at
  each `receive`: time on every turn, which the GPU's performance does not
  allow, and known lifetimes need none.
- **Pointers to parts of arrays in messages:** the receiver may have another
  address space, and the sender may free or update the array.
- **Counting every array once it is sent:** a cost that the program does not
  see. Only shared arrays are counted.

**Who communicates.** In a generic kernel, the code outside every
`parallel` runs on each team's initial thread only, while the other threads
wait in the runtime's state machine, so `send` and `receive` in the
sequential part (Send and receive in a target region) already run on one
thread for each team, with no directive. The first version runs a GPU
process as a kernel of one team, `num_teams(1)`, so that a process is one
team and one thread talks to the host. Later, a process for each team in an
SPMD kernel would use `masked` (OpenMP 5.1's replacement for the deprecated
`master`, `omp.masked` in MLIR's dialect, as Flang lowers it), with a team
barrier after a `receive` whose message the other threads read. Either way,
the threads that wait do so at a barrier or in the state machine, never by
spinning on a flag the talking thread sets: lanes of one wavefront spinning
while another lane must progress can deadlock on AMD.

**The subset this needs,** checked in the device compile and reported as
not supported on the device rather than run slowly: scalars, arrays of
scalars and tuples of them; no strings, no terms built from constructors,
which need a heap and a copy that knows their shape, no closures and no
polymorphism. The checks, and proving the sizes an arena is made for, are
the work; the runtime itself stays small. Futhark and Accelerate keep about
as little on the GPU: neither has a collector there, and both plan memory
statically, Futhark reusing memory blocks by its size analysis.

#### Library code on the device

Built 2026-11-10 (`lib/CodeGen/DeviceLibrary.cpp`). A target region calls the
library's procedures as it calls the module's own: the device's compile copies
in what its regions reach, from the library's `merk` bytecode, with their
foreign code compiled for the GPU. Before, a region could call only its own
module's procedures and the runtime's `merk_device_` functions, and MLIR
generation turned the few library predicates a region needed into special
cases. On the host, programs link `libmerkstd` as before.

**The library as bytecode.** The library's build writes each compiled module's
`merk` dialect as MLIR bytecode, `lib/merkurius/device/<module>.merkbc`
(`-emit-merk-bc`), compiled as for a device. That is the form before lowering:
each procedure's body with its types, `type_info`s and closures, and the
module's foreign C as text (`merk.foreign_code`). The 12 modules give 4 to 61
KB each, about a quarter of their text. A module compiled from its bytecode gives
the same LLVM IR as from its source (`emit-merk-bc.m`).

**Copying what regions reach.** After MLIR generation, the device's compile
follows the calls from its target regions:
- **Procedures:** a declaration that the regions reach is replaced by the
  library's procedure, found by the longest module name its symbol begins
  with. What the copy refers to comes from the same module: procedures,
  transitively and across modules, closures' entries, and instances without
  their methods. Copies are private.
- **Types:** the descriptor of each type whose `type_info` the module makes
  and only declares comes from its module, as `linkonce` without its unify and
  compare entries, since no library is linked into a device's image. The
  copies' constructors (`merk.type_def`) come with them.
- **After it,** everything works on the copies as on the module's own code:
  `MarkRegionsForTeamMailboxes`, omp-mark-declare-target, and the checks for
  closures and type classes. Polymorphic first-order code works as it is:
  a `type_info` is a constant in device memory, so `list.length` runs with
  its `type_info` argument.
- **Not copied:** the module's own procedures, and `array`'s under
  `-fmmc-uniqueness`, whose procedures are numbered by `array.m` rather than
  the sound stub.

**The program's other modules** (built 2026-11-16). GPU code may call the
procedures of the program's other modules as it calls the library's: a
physics module called by a GPU process kind of the main one, say. Given
several sources and GPU code, the driver first writes, for each GPU and for
each kind of device compile the program has (GPU processes' kernels, target
regions), every source's `merk` module as bytecode, `<module>.merkbc`, in a
temporary directory: compiled as that device compile compiles it, so the
copies are what the module's own device compile would make. Each device
compile then searches those directories (`-device-module-dir`) before the
library's.
- **Order does not matter.** The bytecode is written without copying other
  modules' procedures (`-fno-copy-device-procedures`), so no module waits for
  another's. The device compile follows the copies' calls across modules:
  where a copy calls a procedure that its own module only declares, as a
  helper module calling `float`, the declaration is replaced by the
  definition, as the module's own declarations are.
- **Found by name.** A module's bytecode is named after its source, as the
  module loader finds sources, so a source must be named after its module.
- **Each source compiled on its own** (`-c` in separate runs) still has no
  directory, and a call of another module's procedure from GPU code is an
  error at the device's compile (`omp-target-other-module.m`).
- **Tests:** `Driver/device-modules.test` for the jobs;
  `process-other-module.m` and its `-gpu.test` for a GPU process and a target
  region calling another module's procedures, which call a procedure that
  module's interface leaves out, recursion, the library, and make values of
  that module's type.

**Errors come at compile time, at the call.** Each copy records the procedure
that first reached it and where. What cannot run on a device is reported with
a note for each call back to the module's own code, also from the check after
lowering, as in "list.filter's closure" (`omp-target-library-errors.m`). The
frontend prints MLIR's notes, without MLIR's own note of the operation.

**Foreign code on the device** (`CompileDeviceForeignCode`):
- **Which C:** each `foreign_proc`'s C function in a module's foreign code is
  guarded by `#if !defined(MERK_DEVICE) || defined(MERK_WANT_<name>)`. Lowering
  compiles the module's own foreign code, and that of each library module a
  copied `foreign_proc` came from, as separate translation units, defining
  `MERK_WANT_` for the functions the device's module calls. The bitcode is
  linked after translation with `LinkOnlyNeeded`, so other functions of a
  `foreign_code` block, which may be for the host alone, stay out.
- **How:** as clang compiles a C file's declare target functions: `-fopenmp
  --offload-arch=<gpu> --offload-device-only -nogpulib -nogpuinc`, with the code
  inside `#pragma omp begin declare target`. The GPU comes from `-target-cpu` or
  the triple's sub-architecture (`amdgpu10.30-amd-amdhsa`, as the driver gives
  it). Without either, it is an error, as clang would look for a GPU on the
  machine. Library C that differs on a device chooses with `__AMDGPU__`.
- **What the device has:** what a compiled function needs, following the
  functions it calls, must be an intrinsic, the device runtime's
  (`merk_device_`, `merk_array_`), OpenMP's, or defined in the GPU's `libc.bc`
  or `libm.bc` beside clang, which the device's image links. Anything else is
  an error at the `foreign_proc`, "its foreign code calls X, which is not on the
  device", with the chain of calls: `io.write` needs `merk_write`. The
  library's exceptions in C, `require`'s software errors and the domain
  errors of `float` and `math`, call `merk_uncaught_exception`, which is
  `merk_device_uncaught_exception` under `__AMDGPU__` (2026-11-16), so a
  GPU's code reports them as `merk.throw_if`'s failed checks. C that does not compile for the device gets
  clang's errors and "<module>'s foreign code does not compile for the device".

**What moved out of the compiler.** `io.write_string`, `write_int` and `nl` need
no special case: their C, `fputs(S, stdout)` and so on, is LLVM's GPU libc on a
device (Output from a region, above). `process.team_number` and
`number_of_teams` are `foreign_proc`s that call `omp_get_team_num` and
`omp_get_num_teams`, on the host through weak references, so a program without
OpenMP's runtime gets team 0 of 1. `send`, `receive` and `team_mailbox` stay
builtins, as they need the message type's key, and `send` and `receive` choose
by the type between a word and an array.

**`process.team_barrier`** waits until every team of the region has called it as
often. It is a counter, not messages: both runtimes keep, in the region's team
table, the teams that have arrived in this round and the rounds that have
ended. A team reads the rounds before it arrives, and the last to arrive clears
the count and ends the round. The others wait for the rounds to change, on a
device with `s_sleep`, on the host spinning for `MERK_SPIN_MICROSECONDS` and then
on a condition variable. A region whose code reaches it waits for its teams to
start, as one with team mailboxes does, so teams that cannot all run at once are
reported and do not hang the GPU. The teams wait while others still start, and
the region is reported once none has started for ten seconds
(`kTeamsStallMilliseconds`). Rejected: a second from each team's own start,
the first version, which a full test run broke now and then, when other
programs' kernels, such as hundreds of GPU processes, filled the GPU and the
region's last teams started only as those ended. Waiting longer did not help:
with one GPU test per lit worker, the GPU had more programs' queues than its
scheduler holds, and a region's later teams did not start for more than ten
seconds, though the first had (the kernel logs "Runlist is getting
oversubscribed"). Once, too, a queue could not be taken off the GPU in time and
the driver reset it. So lit runs at most four `-gpu.test` files at once
(`MERK_LIT_GPU_JOBS` changes it, `test/lit.cfg.py`), spread over the GPUs
it sees, each test on one by `ROCR_VISIBLE_DEVICES`
(`utils/lit/merkurius_lit.py`, `GpuShTest`): four on a machine with one GPU,
one each on four of a machine with more. On gfx90a, four at once on one GPU
still failed now and then. A program that shares a
GPU with others can still be reported, which is the error's purpose. On the GPU it costs 1 µs or less at up to 64
teams, against 29 µs for a tree of messages (Measurements, "Barriers between
teams"). libc has nothing for teams to wait for each other.

**Tests:** `omp-target-library.m` (`list.length`, `reverse` and `append` on
`list(maybe(int))`), `omp-target-foreign.m` (the module's C with `printf`,
`sin` and `hypot`, `math.ceiling`, `string.length`, and a host-only function in
`foreign_code` that calls `getpid`), `omp-target-team-barrier.m` (team 0 polls
for every team's message after the barrier: without it, 150 of 200 polls fail
on the host and 189 on the GPU), each with a `-gpu.test`; and the error tests
`omp-target-library-errors.m`, `omp-target-foreign-errors.m` and
`omp-target-foreign-c-error.m`.

**Rejected alternatives.**
- **A device archive of LLVM bitcode,** compiled once from the whole library,
  as the OpenMP device runtime and libc for GPUs are. Every procedure of every
  module would have to compile for a device, or be a stub that fails when it
  runs; an error would come at link time, as a missing symbol, not at the call;
  and polymorphic and higher-order bodies would reach no specializer. It can
  come back for large monomorphic procedures, if compile time needs it.
- **Reading the library's source in each device compile,** as the module loader
  reads interfaces. Each compile would type-check and mode-check the library's
  bodies again; bytecode costs one write when the library is built.
- **The type-checked semantic form,** which this document has for the interface
  file's optimization section and `pragma inline`. Nothing serializes it yet,
  while MLIR bytecode exists, and the specializer is a `merk` pass
  (Optimizations, "`pragma inline`"), which this form feeds directly.
- **Indirect calls for closures on a device.** AMDGPU has them, but a call to an
  unknown function keeps OpenMPOpt from making a kernel SPMD, and its register
  use follows the calling convention. A specializer removes the call instead.
- **Compiling foreign C as plain `--target=amdgcn-amd-amdhsa` C.** The GPU libc
  has no `unistd.h` and others, so the host's are found and do not parse.
  Foreign code is the host's C, which OpenMP compiles for the device with the
  host's headers.
- **clang's GPU wrapper headers** (left out by `-nogpuinc`). Their maths
  functions call ROCm's `__ocml_` functions, which no device image here links.
  The GPU's libm defines the C names.
- **Special cases in MLIR generation** for each library predicate a region
  needs, and copies of library code in programs, as before: each new predicate
  would have added another.

#### Data-parallel arrays: an OpenACC-like module

Proposed 2026-11-07; not designed in detail yet. OpenACC's model has two
parts, levels of parallelism and data regions, and both have a simple
counterpart: the levels map onto OpenMP, and the data regions become a
type.

| OpenACC | OpenMP on a GPU | OpenMP on a CPU |
| --- | --- | --- |
| `gang` | `teams distribute` | `parallel do` |
| `worker` | `parallel do` | none |
| `vector` | the team's threads (`simd` on a GPU is mostly lanes) | `simd` |

Translating OpenACC into OpenMP has been done before: Clacc, from Oak Ridge
National Laboratory, implements OpenACC in Clang that way. Flang instead has
an `acc` dialect of its own. A translation suits Merkurius, which already
lowers `%$omp target teams distribute parallel do` loops.

**Data regions as a type.** OpenACC's `copyin`, `copyout`, `create` and
`present` say where an array lives across kernels. Here that is the type:

```mercury
:- type device_array(T).          % an array that lives on the device

:- pred to_device(array(T)::array_di, device_array(T)::uo) is det.
:- pred from_device(device_array(T)::di, array(T)::array_uo) is det.
```

While an array is on the device the host holds no handle to it, so it
cannot read stale data, and no `present` clause is needed, since the type
says where the data is. Uniqueness does what OpenACC leaves to the
programmer.

**Operations** on `device_array`: `map`, `zip_with`, `generate` (an array
from its indices), and `reduce` and `scan` with an operator promised to be
associative, as reduction clauses are. Each is pure, with no order between
elements, so each is one `target teams distribute parallel do` loop. Hints
for the levels, as gang and vector sizes, can become `num_teams` and
`thread_limit`, but the defaults should serve most code: OpenACC's own
experience is that the levels are mostly a tuning knob.

**How.** The module can be written in Mercury, each operation a `do` loop
with an OpenMP directive (`-fopenmp -fdo-loops`), so that the same source
runs on the CPU too, with or without `-fopenmp`, as the OpenMP tests do.
Rejected for now: building the operations into code generation, as the
array operations are, which needs more code for the same loops. Either way
the operations take closures, which the device does not have, so the
prerequisite is **specializing higher-order calls**: a call such as
`map(func(X) = X * 2.0, A0, A)` becomes a loop whose body is the lambda's
code, with no closure left, as mmc's `--higher-order` does for calls whose
closure is known. That is useful well beyond the device. The same
specialization lets a GPU process use selectors over several mailboxes,
whose `selecting` takes a closure; until then a GPU process has the
one-mailbox `receive`, specialized at its type.

**Order:** higher-order specialization; then `to_device`, `from_device`,
`map`, `zip_with`, `generate` and `reduce`; then `scan` and the level hints,
once there are programs to tune.

#### GPU to GPU across hosts: why, and how it is measured

Decided 2026-11-07: messages between processes on GPUs of different hosts,
GPU0 to CPU0 to CPU1 to GPU1, are the use case the implementation works
towards. Routing needs no table for it: a device sends everything not for
itself to its host, hosts are connected to each other directly, and a host
delivers to its own places, so each hop finds the next from the handle's
node and place (Handles, routing and places). Messages between a pair of
processes take one path, so they stay in order.

**What it replaces.** On a cluster today this takes MPI between hosts, CUDA
or HIP, or OpenMP offload, on the devices, and often OpenMP threads on the
hosts. GPU-aware MPI and NCCL or RCCL move the data, but ranks, tags,
streams, device pointers and synchronization are the programmer's, and the
common bugs are:

- a send and a receive that do not match in tag, size or order, which hangs;
- a buffer reused before a non-blocking send has finished, or read before a
  receive has;
- host and device pointers confused, or a copy synchronized on the wrong
  stream;
- a failed rank aborting the whole job, MPI's default; ULFM, the proposal for
  surviving failures, is not part of the standard.

**What the design gives instead:**

- **One operation:** `send` to a handle, wherever its mailbox is, on this
  GPU, another GPU of the host, or a GPU of another node.
- **Typed messages and selective receive** instead of tags, so a mismatch is
  a type error at compile time, not a hang.
- **Uniqueness instead of completion tracking:** a sent unique array belongs
  to the receiver, and a received one is complete when it arrives (The
  device runtime).
- **Robustness:** a GPU process that dies, a lost device or a lost host is an
  exit or `down` message to whatever monitors it, and a supervisor restarts
  the work, moves it to another GPU or reports it, in ordinary code.

**Performance decides whether it matters,** since programmers accept MPI's
difficulty for its speed. The acceptance criteria, each measured against an
MPI+HIP program doing the same:

1. **Ping-pong between GPUs of two hosts:** latency and bandwidth over
   message sizes. The hop from the device to its host and the relay are the
   extra costs, so large messages go into device memory directly with no
   copy at each hop; GPUDirect RDMA, later, skips the hosts' memory.
2. **A halo exchange:** a stencil on a grid split across GPUs, the common
   pattern of HPC communication, which shows whether communication overlaps
   computation.
3. **Recovery:** a GPU process killed during the halo exchange, and a
   supervisor that recovers, which the MPI program cannot do.

#### The route there

Decided 2026-11-07, and ahead of the rest of chunk 1 in `INPROGRESS.md`.
Deferred until the use case works or something on the way needs them: `try`
and `atomic` goals, open types, closures of methods, and the library's
array predicates (chunk 1, step 6 (d)); `io.command_line_arguments`, step
6 (e), came first, as node 1 connects to an address on its command line. Calls with hidden arguments are not needed first either: mailboxes of
concrete types have specialized `send` and `receive`, and only generic
processes need them.

The order takes the part with the most risk first, the GPU's side, where
performance is decided, and builds it together with as much distribution as
it needs, so that the first thing to work is the use case itself, GPU to
node 1 to node 2. Processes on the CPU come after.

1. **The first slice: GPU to node 1 to node 2.**
   - **On the device:** `send` and `receive` in the sequential part of a
     target region (Send and receive in a target region), the device
     runtime, and flat messages.
   - **On node 1:** the region's launching process, its main, waits for it,
     while the host forwards the region's messages to node 2 and shows node
     2's replies to the region in the mailbox's ring in host memory (The
     device's communication).
   - **On node 2:** main is the region's partner, with `send` and `receive`
     on a mailbox of its own. With one process on each node, a `receive`
     that blocks waits on a condition variable, so no scheduler is needed.
     Done: mailboxes, `send` and `receive` within one process (Processes
     and mailboxes, "As implemented"), remote handles over TCP, with the
     cookie (`INPROGRESS.md`, Remote handles and TCP), selectors and the
     `receive` goal.
   - **Between them:** TCP, with handles carrying the node and the place.
     The handshake and the handle's format are designed properly now, since
     they are hard to change once programs depend on them (Handles, routing
     and places). How node 1 gets node 2's mailbox is the smallest part of the
     connection API that is still to be designed (Remote spawn, "Nodes"):
     node 1 connects to an address given on its command line, and asks for a
     mailbox that node 2's main registered under a name.
   - **Then, before the device's side:** selectors over several mailboxes
     and the `receive` goal (Processes and mailboxes). The slice does not
     need them, as node 2's main receives from one mailbox, but the device's
     `receive` is designed once what a full `receive` lowers to is known.
     They do not depend on TCP, since a process receives only from its own
     mailboxes.
   - **First benchmark:** ping-pong between the GPU and node 2, over loopback
     on one machine, then between two machines. Done on one machine, and
     also between a GPU region of each of two nodes, processes sharing the
     machine's GPU (Measurements); two machines are still to do.
2. **Exceptions, enough to end a process:** `throw`, and an exception nothing
   catches ends the process with it as the exit reason. `catch` comes later;
   ending a process needs no unwinding.
3. **Processes on one host** (chunk 2, leaking): `spawn`, mailboxes, `send`
   and `receive` with the copy into a fragment, the scheduler, stacks of a
   fixed size, and links and monitors, which robustness needs. A region's
   launch becomes asynchronous, its process suspended until it completes,
   and ping-pong between main and a GPU of its own node works.
4. **The other benchmarks:** the halo exchange, and recovery, with
   node-down and a place's failure delivered to monitors.
5. **As they are needed:** GPU processes spawned by kind name, as persistent
   kernels; higher-order specialization, which gives the device selectors
   over several mailboxes and the data-parallel array module.

**Rejected orders:**

- **Bottom-up,** processes complete with the scheduler first, then the GPU,
  then distribution: nothing temporary, but the part with the most risk
  comes last, and the scheduler, a large piece, is not on the use case's
  critical path.
- **A thin slice with a process for each OS thread,** then each layer done
  properly: the earliest end-to-end test, but the stand-in for the scheduler
  is thrown away, and threads share a heap where processes need their own.
- **Distribution first,** between two mains: the least novel part first, and
  for flat arrays the wire format proves little.
- **GPU processes spawned by kind name first,** which would let main and a
  GPU of its node talk without a second process, but needs `:- process`
  declarations through semantic analysis first.
- **A minimal `spawn` first,** so that main and a GPU of its node talk with a
  target region: a stand-in for processes before the scheduler.

**The collector stays deferred** (chunk 3). A long ping-pong that receives a
new array with every message leaks, though; if that stops the benchmarks,
freeing a unique array at its last use, which the compiler can find, comes
first, as it needs no collector.

**Open:**

- **Hardware.** One machine with one GPU tests the whole route: GPU to
  node 1 to node 2, with the nodes two processes on the machine over
  loopback, and the reply back. That has every kind of hop: device to host,
  host to host with a relay, and host to device; a GPU on node 2 would only
  repeat the last, and the GPU cannot tell whether node 2 has one. Other
  machines, which are available, are for the performance figures, which
  loopback cannot give, and for a last check with a GPU on each host.
- **The transport between hosts.** TCP first, which keeps failure handling
  ours, and libfabric, UCX or verbs later (What the hardware offers). MPI
  underneath, hidden from programs, would bring RDMA, cluster interconnects
  and GPU-aware transfers on HPC machines, but adds a dependency, and by
  default MPI aborts the job when a rank fails.

### Security

Connections between nodes are encrypted and authenticated, as with TLS. For data that must stay secret from relays, a library type `sealed(T)` holds ciphertext tagged with its plaintext type:

```mercury
:- func seal(public_key, T) = sealed(T).
:- pred unseal(secret_key::in, sealed(T)::in, T::out) is semidet.
```

- **Forwarded like any payload.** `sealed(T)` is ordinary sendable data, so dispatchers and relays forward it like any opaque payload. The type parameter stops a `sealed(order)` from being unsealed as a `payment`.
- **Type hidden from relays.** The payload's type name and fingerprint go inside the ciphertext, not in the per-connection tables, so relays learn nothing about the type. After decrypting, the receiver checks them against `T` before decoding.
- **Authenticate, then decode.** `seal` uses authenticated encryption, and `unseal` verifies before the decoder sees a byte. It fails on a wrong key or a tampered message.
- **Keys in handles.** A remote mailbox handle can carry its owner's public key, so sends to it can be sealed automatically.
- **What stays visible:** sizes, timing and routing fields. Padding hides sizes where that matters.
- **No home-made cryptography.** Ciphers come from an established library such as libsodium.

## Optimizations

Most general-purpose optimization comes from LLVM. The Mercury-specific work that matters most removes allocation, polymorphism and closure overhead, and exposes loops for parallelization.

| Optimization | Level | Notes | Priority |
| --- | --- | --- | --- |
| Guaranteed tail calls | LLVM | `musttail` with `tailcc`; Mercury expresses loops as recursion, so this is correctness, not speed | Required |
| Standard pipeline: inlining, CSE, constant propagation, LICM, vectorization | MLIR canonicalization, LLVM | Comes from upstream | Required |
| Last-call-modulo-constructors | `merk` to `mrt` | Destination passing turns list-building recursion into loops; on by default | High |
| Higher-order specialization | `merk` | Closures become direct calls. In mmc this turned `fold_up` into a local loop calling the body directly | High |
| Type specialization | `merk` | Removes `type_info` passing and boxing; automatic at `-O2`, plus the `type_spec` pragma (below) | High |
| Intermodule inlining and specialization | Interface files | Bodies of polymorphic, higher-order, small and `pragma inline` procedures travel in the optimization section | High |
| Parallel loop formation | `merk` | From `%$omp` on `fold_up`, array iterators and counted recursion | High |
| Switch optimization | `merk`, `cf` | Jump tables, lookup tables, string switches | Medium |
| Escape analysis | `merk` | Cells that never leave a procedure go on the stack, saving nursery traffic | Medium |
| Accumulator introduction | `merk` | Uses associativity `promise` declarations, as mmc has since 1999 | Medium |
| Deforestation, unused-argument and dead-procedure elimination | `merk` | Classic Mercury passes | Later |
| Structure reuse (compile-time GC) | `merk` | Reuse dead cells in place, after Mazur's analysis; off by default in mmc | Later |
| Move instead of copy on send | `merk`, runtime | Messages passed in a `di` mode skip the deep copy | Later |
| Remembered scan position in selective receive | Runtime | Avoids rescanning old messages when waiting for one reply | Later |

### What polymorphism costs

The same membership test was written five ways and run with mmc 22.01.9 (`hlc.gc`): a 1,000-element `list(int)` searched 200,000 times for a missing value, best of five runs. A 1,000,000-element list searched 200 times showed the same pattern, 0.41 s against 1.22 s.

| Version | Time |
| --- | --- |
| Monomorphic, `int` only | 0.32 s |
| Polymorphic with `pragma type_spec(T = int)` | 0.32 s, the same code as the `int` version |
| Type class: a method call through a dictionary | 0.32 s |
| Higher-order: a closure call for each element | 0.32 s |
| Polymorphic, `X = Y` on `T` | 1.00 s |

- **Passing a `type_info` is nearly free:** one more argument, in a register.
- **Indirect calls are cheap in such a loop.** Every call goes to the same target, so branch prediction handles it, and the loop waits on loading the next cell anyway. What they cost is inlining and vectorization, which matter in numeric loops.
- **The 3× comes from generic operations.** In the polymorphic version `X = Y` is a call to the builtin `unify` with the `type_info`, which inspects it to find how to compare. `compare`, used for every `map` and `set` key, hashing and deep copy work the same way, and so do `send`'s deep copy and the wire format, which walk a message by its type.

That loop hides the cost of a call, because it waits on the chain of cell loads anyway. The same operations over an array, where the load is cheap, show it (nanoseconds per element, measured with mmc):

| Version | List | Array |
| --- | --- | --- |
| Monomorphic | 1.6 | 0.77 |
| Type class | 1.6 | 1.64 |
| Closure | 1.6 | 2.25 |
| Polymorphic `unify` | 5.0 | 5.30 |

So a method or closure call costs two to three times the monomorphic loop over an array, and also blocks vectorization, whose cost this scalar table does not show. In the C that mmc generates, gcc did not devirtualize even a constant closure, so specialization has to happen in our compiler, where closures and dictionaries are known values.

Two rules follow.

- **Specialization is automatic.** At its default options mmc did not specialize the polymorphic version; it needed the `type_spec` pragma. At `-O2`, when a call passes a `type_info` or `typeclass_info` known at compile time, merkc clones the callee for that type, within a module and across modules through the optimization section of interface files: C++ templates, with the compiler choosing the instances. Polymorphism analysis already finds these calls, those whose `type_info`s and `typeclass_info`s are all constants and cells of constants (Semantic analysis, "Polymorphism analysis"). A user who cares about speed then writes ordinary polymorphic code, and the pragma stays for a type the compiler cannot see, such as one a caller in another program uses.
- **What exists so far.** Only the simplest case: a method called at an instance known in the caller, whose body is in the same module, is a direct call (Lowering, "Type classes"). A polymorphic callee given a known dictionary is not cloned yet, so a loop in it still dispatches. No chunk's steps schedule the clones, `pragma inline` (below) or the optimization section they need across modules ("Modules and interface files"); they are one piece of work.
- **Failures are visible.** If a `%$omp` loop still contains a generic `unify`, a generic `compare` or a closure call that specialization did not resolve, merkc emits a remark naming it, as Clang's `-Rpass-missed` does. Inside a target region it is an error (Language extensions, "Target regions").

Some code stays dynamic: existential types, such as the generic dispatchers, `univ`, and data structures that store closures. That is the same as virtual calls and `std::function` in C++, and under the cost rule only code that uses those features pays for them.

**For later:** packed arrays, such as `array(int8)`, or `array(float32)` if that type is added, would make polymorphic code over `array(T)` read the element size from the `type_info`. Specialization removes that cost in hot code too.

### `pragma inline`

Automatic specialization decides for itself, so a programmer cannot rely on it to remove polymorphism. `pragma inline` is how to ask for that and be told if it did not happen. This is designed, and only its first part is built (2026-11-17): within a module, a procedure of a predicate or function marked `pragma inline` is LLVM's `alwaysinline`, and one marked `pragma no_inline` is `noinline` (`test/CodeGen/inline-pragmas.m`). merkc has no inliner of its own, so LLVM's inlines it at every optimization level, as LLVM runs its always-inliner at `-O0` too. Clones for known types, the remarks and the bodies in interface files are not built. A pragma must name one of the module's predicates or functions, and one may not be both inline and no_inline, as mmc requires.

- **The promise.** At a call whose types are known, a procedure marked `pragma inline` is inlined or cloned for those types, and the call passes no `type_info` or `typeclass_info` for them. Which of the two is the compiler's choice: a recursive procedure cannot be expanded completely, so it is cloned, and the clone calls itself directly.
- **When it cannot be kept.** A call's types may be unknown even after its caller has been specialized, a type may have polymorphic recursion, whose instances have no end, or a `foreign_proc` may not be duplicated (below). merkc then compiles the ordinary call and gives a remark naming it, as with "Failures are visible" above. Inside a target region it is an error, since a device has no dictionaries (Language extensions, "Target regions"). A polymorphic caller's own call is not reported as long as the caller's clones resolve it; only what is left after specialization is.
- **At every optimization level.** The promise does not depend on `-O`, so a target region that compiles at `-O2` also compiles at `-O0`, and a program does not change which of its calls dispatch when it is debugged. Automatic specialization of unmarked procedures stays at `-O2`.
- **Duplication.** The manual tells a `foreign_proc` with labels or static variables to have `pragma no_inline` or `may_not_duplicate`, because inlining would duplicate its C code. merkc therefore never inlines or clones such a procedure, whatever else is marked. `pragma no_inline` on a procedure without foreign code stops inlining but not a clone, since a clone is what removes the dictionary without growing each call site.
- **Across modules.** A marked exported procedure's body goes in the interface file whatever its size, and is part of its contract, so a change to it rebuilds every importer ("Modules and interface files"). What the body calls becomes a visible symbol for the linker, but not a name in importers' source, as with Swift's `@usableFromInline`; the interface section stays the export list. A marked procedure in the implementation section is inlined within its module.
- **The form in the interface file.** The type-checked semantic form, with its names resolved. Inlining substitutes the known types into it, which gives the same monomorphic code that re-inferring it would, and it means the same in every importer.
- **How close to one file.** A marked procedure's body reaches the same specializer in an importer as in its own module, so at a call with known types the expected code is the same as if it were in one file. That holds as far as bodies travel. An unmarked procedure that a marked body calls, if it is not polymorphic, higher-order or small, has only its signature in the interface file, so it stays a real call, where in one file LLVM could inline it. That is deliberate: the promise reaches inner calls only if they are marked too, and merkc does not mark them on its own, so what crosses a module boundary stays the programmer's choice. C in a `foreign_proc` is compiled by Clang and stays a call in either case. Link-time optimization could also close those gaps, but this design does not need it. None of this has been measured, as nothing is implemented; once it is, the comparison to run is the same program in one module and in two.
- **The pass.** Inlining and cloning happen in the `merk` specializer, the same pass as automatic specialization, because that is where instances are still visible (MLIR dialects). `pragma inline` makes the pass act on a procedure and report the outcome; it is not a second mechanism. `pragma type_spec` stays for a type no call in the program shows.
- **Compatibility.** The manual calls `pragma inline` "a hint to the compiler", so doing more than mmc does is within it, and a program means the same under both compilers: only its speed differs. No new syntax is needed, so the same source compiles with mmc.

**Rejected alternatives**

- **A hint, as in mmc.** Nothing tells a programmer that a hot loop still dispatches, which is the problem this solves. The compiler's own inlining of small procedures remains the unmarked case.
- **Source in the interface file,** so that type inference works on the body in each importer, as Swift does for `@inlinable`. Re-checking repeats work in every importer, and a body's overloads could resolve differently in the importer's scope, so the check has to be made against the defining module's declarations anyway. It would gain only what substituting types into a typed body already gives. Swift needs textual interfaces for binary compatibility across compiler versions, and that does not apply here.
- **A new keyword or syntax.** Programs would stop compiling with mmc, which our tests compare against, and the pragma already exists with a compatible meaning.
- **Separate pragmas for inlining and cloning,** as GHC has `INLINE`, `INLINABLE` and `SPECIALIZE`. What the programmer wants is that the polymorphism goes; the choice between the two depends on recursion and size, which the compiler knows.
- **LLVM's `alwaysinline`.** By then a dictionary is loads and an indirect call, which LLVM would have to recover, and it knows nothing of a recursive procedure's clones. gcc did not devirtualize even a constant closure in the measurement above.

**What other languages do,** from their documentation rather than from measurements here:

| Language | Construct | What crosses the module boundary |
| --- | --- | --- |
| Swift | `@inlinable`, `@usableFromInline` | Source text in `.swiftinterface`, or serialized SIL in `.swiftmodule` |
| GHC Haskell | `INLINE`, `INLINABLE`, `SPECIALIZE` | Typed Core in `.hi` files, which is what this design most resembles |
| Rust | Generics, `#[inline]` | MIR in crate metadata |
| C++ | Templates, `inline` | Source, in headers |
| Kotlin | `inline`, `reified` | Bytecode of the inline function |
| Mercury (mmc) | `pragma inline`, `pragma type_spec` | `.opt` files, with `--intermodule-optimization` |

## Standard library, compatibility and testing

The language target is the Mercury 22.01 reference manual. The standard library is the main compatibility cost, because all of it is reimplemented.

**Language version**

- Version 1 implements 22.01 semantics.
- Development snapshots since 22.01 change some things. These are tracked as a separate list and adopted deliberately. The lexical ones, from the current manual's Syntax chapter:
  - **Inverted operator priorities.** A renumbering only (new = 1500 − old), so it is adopted (Front end, Term reader).
  - **The `\e` escape,** for ESC (U+001B), in strings and quoted names. Not adopted: it is an error, so that our test programs still compile with mmc 22.01.9.
  - **Underscores before an exponent,** as in `1.5_e10`. Accepted, because mmc 22.01.9 already accepts it after a fraction (it reads `1.5_e10` as 1.5e10) although the 22.01 manual forbids it. mmc rejects `2_e3`, with no fraction, and so do we.
  - **`<<u` and `>>u`,** unsigned shifts. Not adopted: under 22.01, `A <<u` is `A << u`, as mmc confirms, so the change is not purely additive, and the current manual does not say how `<<uint` splits.
  - Submodule visibility rules also changed; they are not lexical.

**Standard library**

- The whole library is reimplemented from the library reference manual, so the project controls its behaviour, performance and licence. Melbourne's library, LGPL-2 with a linking exception, is neither read nor shipped (Clean-room rules).
- Runtime-coupled modules are reimplemented clean-room from the library reference manual: `builtin`, `int`, `float`, `char`, `string`, `array`, `io`, `exception`, `time`, `benchmarking`, and processes in place of `thread`. Their behaviour is tied to a runtime that is new here, and their sources are not read (Clean-room rules).
- **Unique arrays.** The manual's `array` module declares its unique insts as `ground`, `:- inst uniq_array(I) == array(I).  % XXX work-around`, because, its comment says, "the current Mercury compiler doesn't support `ui` modes", and it takes the array `in` in every predicate that reads one; its header warns that "arrays are currently not unique objects". So mmc checks no array's uniqueness (see the register). merkc's library has two stubs: `array.m`, the manual's declarations, and `sound/array.m`, which `library/make-sound-array.py` makes from it at build time, with the insts the manual's comments give, `uniq_array(I) == unique` and `mostly_uniq_array(I) == mostly_unique`, and each mode that takes arrays `in` preceded by copies that take them `array_ui`, every mix, those with more first, so that reading a unique array keeps it unique, as copied values make possible (Uniqueness checking). The `int` stub has the manual's `array_di`/`array_uo` modes of `fold_up`, `fold_down` and their variants, and so imports `array`. merkc searches `lib/merkurius/sound` first unless `-fmmc-uniqueness` is given (`library/README.md`).
- Pure-Mercury modules (`list`, `map`, `set`, `cord` and others) are reimplemented the same way. Where the manual leaves behaviour unstated, such as which exceptions are thrown, exact output formats, unstated orderings and performance, differential tests against mmc decide.

- **What is declared but not written yet is an error at compile time,** at
  the call: "not yet implemented: code generation for calls of
  io.format/5, which its module declares but does not define yet". The
  module loader records what each imported module's file defines: a
  clause, counting a state variable `!X` as two arguments; a DCG rule; a C
  `foreign_proc`; a process kind's `'spawn$Kind'` and `'spawn_at$Kind'`; and
  `solutions`' aggregates, which code generation makes. Code generation
  checks a call or closure of another module's predicate or function
  against it, after the calls it generates itself. A sound stub
  (`library/sound/`) declares what another file defines, so its module is
  not checked. Before this, such a call compiled and failed when the program
  linked, as `io.format` did (test `undefined-calls.m`).

**Compatibility promise**

- Source compatibility with Melbourne Mercury for the supported language.
- No binary or ABI compatibility.
- Unsupported features (see Non-goals) are rejected with a clear error, never silently miscompiled.

**Testing**

- **Differential testing:** compile each test program with mmc 22.01.9 and with our compiler, and require identical output. Melbourne's test suite is run as an external oracle, not copied into our repository.
- **Pass tests:** unit tests per pass, and FileCheck tests for every dialect and lowering.
- **Diagnostics tests:** expected type, mode and determinism errors, such as the missing-constructor error in Language extensions. To do: a test whose expected errors are `ERR-DAG` lines, checked with `--implicit-check-not=error:`, misses an extra error that falls between two of them, as FileCheck checks the implicit pattern only outside the `DAG` group's matches. Such tests should also check the number of errors, for example with a RUN line that counts them (`grep -c error: %t.err`, compared with the number of `ERR-DAG` lines). Pass 6 found two that passed this way, `uniqueness/backtracking.m` and `scopes.m`; an audit of the error counts then found no others.
- **Runtime stress:** a GC torture mode that collects at every safepoint, and randomized scheduling.
- **Benchmarks:** the four baseline programs (fib, naive reverse, 12-queens, float loop) already exist in C, Mercury, SWI-Prolog and Python. Add the classic Prolog suite (deriv, tak, crypt, poly), parallel-loop scaling runs, and process benchmarks: ring, ping-pong, spawn rate, receive latency. The first parallel-loop benchmark is `benchmarks/bandwidth`, BabelStream's five kernels (copy, mul, add, triad and dot) under `target teams distribute parallel do`, built sequentially, for the host's threads and for a GPU; its GPU numbers measure the maps of each kernel's arrays until there are `target data` regions (benchmarks/bandwidth/README.md).

## Measurements

The speed tests' numbers, so that a change can be held against them. How each
is run, and what is learned from it, is in its README in `benchmarks/`
(`pingpong`, `array-messages`, `bandwidth`, `team-barrier`).

Most were taken on one machine: an AMD Ryzen Threadripper PRO 5965WX (24 cores,
48 threads) and an AMD Radeon RX 6950 XT (gfx1030) on PCIe, with the programs at
-O2. "Between nodes" means two processes over TCP on loopback, so no real
network is in these numbers, and "GPU / GPU" means two processes sharing that
one GPU. Runs between nodes vary from one to the next, by up to a third before
the spin, so only differences of several microseconds mean anything. Each table
gives the date and the commit of the tree it was measured on; a later change
may have moved its numbers. Those marked "On gfx90a" are from one die of an
AMD Instinct MI250, 104 compute units, in a shared machine of eight such dies
and 128 host cores; each says which die, and other users' jobs may have run
on the others.

### Target regions

2026-11-11, gfx1030, the build of this tree at -O2: the time of a target
region by what it does, from a loop of 500 regions on the host, after 20 to
warm up. The probe was written for this and is not kept; `benchmarks/life`'s
two-node Life is what pays these each step.

| The region | Before | After the chunk pool and the device's clear |
| --- | --- | --- |
| does nothing | 17.9 µs | 17.6 µs |
| sends an int | 25.8 µs | 26.5 µs |
| makes an array of one int and sends an int | 54.0 µs | 38.5 µs |
| returns an int to the host | not measured | 44.8 µs |

- **A region that makes a cell** costs about 12 µs more than one that does
  not, from 28 µs: the chunk's RPC, about 8 µs, and the slot's clear on the
  device.
- **A region's scalar output** is mapped `from`, which costs a copy from the
  device and a wait, about 27 µs. It is what is left of the two-node Life's
  exchange beyond its send and receive, and is not addressed yet.

### Dense stencils

2026-11-11, gfx1030, 4096 × 4096 cells, 100 steps, at -O2: the average step,
the median of five rounds, of `benchmarks/life` and `benchmarks/front` against
their C programs, built by the same tree's clang. The first column is the tree
of 6eb3f50c92be with the barrier after each round of a combined loop
(Translation, "Target teams distribute parallel do"), on by default;
`LIBOMPTARGET_LOOP_BARRIER=off` gives the runtime's loop as it was. Life in
Fortran is a program written for this and not kept, the same step as
`life.c`'s, built by the same tree's flang. Every build gives the same cells
and sums.

| Program | With the barrier | Against C | Without | Against C | C |
| --- | --- | --- | --- | --- | --- |
| Game of Life, Mercury | 0.671 ms | 6% slower | 0.822 ms | 29% slower | 0.635 ms |
| Game of Life, Fortran | 0.699 ms | 10% slower | 0.933 ms | 47% slower | 0.635 ms |
| Reacting front, Mercury | 2.402 ms | 5% slower | 2.700 ms | 17% slower | 2.298 ms |

C's own loops have the barrier as clang builds them, so its time is the same
either way.

- **Without the barrier,** a profile of Life's step (rocprofv3) gave the
  same launch as C's, 320 teams of 256 threads, and the same 4.2 million
  memory instructions, but 24% more
  64-byte reads from memory, 2.66 million against 2.15 million, and 27% more
  requests to L2. The kernels' loops are nearly instruction for instruction
  the same. A C loop written as the runtime's, with no barrier, was slower
  than Mercury's, 0.96 ms, and with a barrier after each round 0.67 ms.
- **Not the cause:** clang's fused multiplies and adds (C built with
  `-ffp-contract=off` is as fast, 2.34 ms for the front), the arrays starting
  8 bytes past a cache line after their size word (C's shifted so is as
  fast, with the same reads), the claim of the region's slot, and the
  arrays' places on the device.
- **What is left** of the gap, 6% for Life and 5% for the front, is not
  diagnosed. Life's C program with 1-byte cells takes 0.258 ms, which narrow
  fields in flat records would give Mercury.

On gfx90a, 2026-11-14 at 693f7c3053d4, one die of an AMD Instinct MI250,
all 104 compute units, the same sizes, the median of five rounds' average
step: Life, Mercury's target regions 0.857 ms against C's 0.441 (94%
slower); the front, 1.684 ms against 1.129 (49% slower). The gap of 5 to
6% on gfx1030 is far wider here. C's steps are 1.4 to 2 times as fast as
on gfx1030, while Mercury's Life is slower (0.857 ms against 0.671) and its
front 1.4 times as fast; that the runtime's loop and
its barrier after each round use system-scope atomics, which on gfx90a
write back and invalidate the L2 ("Barriers between teams"), is the first
thing to check.

`benchmarks/bandwidth`'s kernels, which reuse nothing, gained too. Against
`bandwidth.c`, built by the same tree's clang, at 5192433284b7, Mercury and C
taking turns, three rounds, the median of each kernel's best of 100, in MB/s,
2^25 elements:

| Kernel | With the barrier | Without | C | With the barrier, against C |
| --- | --- | --- | --- | --- |
| Copy | 332087 | 303421 | 530183 | 37% slower |
| Mul | 317131 | 274011 | 456577 | 31% slower |
| Add | 371603 | 317882 | 63243 | 5.9 times as fast |
| Triad | 368700 | 323441 | 62671 | 5.9 times as fast |
| Dot | 476855 | 424203 | 521129 | 8% slower |

- **C's Add and Triad** were as slow on 2026-11-04 (`benchmarks/bandwidth`'s
  README), so it is clang's code, not the barrier, that is slow there; why
  is not known.
- **Copy and Mul** are what is left to close: a kernel that reads one array
  and writes another, where C is near the card's peak.

**Where an array's elements start.** The two programs launch the same teams
and threads, deal out the same iterations, and their loops are the same load
and store; the kernels themselves differ (rocprofv3: Copy 1.57 to 1.70 ms,
C's 1.00 ms). A Mercury array's size word comes first, so on the device its
elements start 8 bytes past the 2 MB boundary that libomptarget gives the
mapped block. `bandwidth.c` built with its arrays moved, by mapping elements
before them under `target data`, two rounds, in GB/s, 2026-11-11 at
5192433284b7:

| The elements' offset from the block | Copy | Mul | Dot |
| --- | --- | --- | --- |
| 0, as `bandwidth.c` is | 530 | 457 | 523 |
| 8 bytes, as Mercury's are | 405 | 352 | 437 |
| 16 to 128 bytes | 386 to 455 | 345 to 392 | 419 to 441 |
| 256 bytes, 512 bytes, 4 KB | 530 | 458 | 523 |
| Mercury | 336 | 320 to 335 | 476 |

- **Streaming wants elements on 256 bytes,** not on a cache line: 128 bytes
  off still loses 15% of Copy. Off by 8, C loses a quarter of Copy and Mul.
- **Not for stencils:** Life's C program with its arrays 8 bytes off took the
  same time and fetched the same bytes (Dense stencils, above), since its
  rows are read from the cache again.
- **Off by 8, Mercury is 17% below C** on Copy, but aligned it is level
  with C (below), so the misalignment costs Mercury's loop more than C's;
  why is not known. Its Dot is above C's off by 8, 476 against 437.
- **On the device, aligned** (2026-11-13): a GPU process's array, or a
  target region's, of 4 KiB or more is made with its header words just below
  256 bytes, so its elements start on them, at a cost of at most 248 bytes
  (`runtime/array.cpp`, `AllocateArrayBytes`; Memory bandwidth, below, for
  what it gains). A copy of a message's array that a GPU process receives is
  not aligned yet.
- **On the host, not changed yet.** Aligning a large array's elements would
  pad it before its size word and map it from the padding, and every allocation of an
  array on the host would have to pad, the heap's, a message's and a
  collection's copies, or a map would copy another object's bytes. In-place
  slices (`docs/INPROGRESS.md`, Split and join) bear on how arrays are laid
  out, so it waits for them. A program can align a kernel's elements itself
  meanwhile: element 31 of an array is at 256 bytes on the device, as the
  size word is at the block's start, so an array 31 elements longer, indexed
  from 31, has its elements aligned.

`bandwidth.m` with its arrays 31 elements longer and its loops from 31, a
copy written for this and not kept, against `bandwidth.m` as it is and
`bandwidth.c`, three rounds taking turns, the median of each kernel's best of
100, in GB/s, 2026-11-11 at 5192433284b7; its check passed:

| Kernel | Mercury | Indexed from 31 | C | From 31, against C |
| --- | --- | --- | --- | --- |
| Copy | 340 | 542 | 531 | 2% faster |
| Mul | 326 | 470 | 456 | 3% faster |
| Add | 372 | 474 | 89 | 5.3 times as fast |
| Triad | 370 | 486 | 89 | 5.5 times as fast |
| Dot | 475 | 486 | 521 | 7% slower |

With its elements aligned, Mercury's streaming kernels are as fast as C's,
and Add and Triad gain about 30% too. Only Dot, a reduction, stays behind.

**Game of Life in a GPU process,** 2026-11-12, on 6df5223c0873 with
`benchmarks/life/life-process.m`, not committed: the same steps, each a loop
across a GPU process's teams (docs/INPROGRESS.md, GPU processes that run
loops), against `life.m`'s target regions and `life.c`, by `compare-c.sh`,
all at -O2 and on compute units 0-39
(`LIBOMPTARGET_AMDGPU_CU_MASK`), half the GPU, unlike the table above. The
median over the rounds of each program's fastest step and its average step;
every build gave the same cells. The GPU process times its steps by the
device's clock, the others from the host, a target region's start included.

| Program | 4096², 100 steps, 5 rounds | Average step | 1024², 200 steps, 3 rounds | Average step |
| --- | ---: | ---: | ---: | ---: |
| Mercury, target regions | 21.7 Gcells/s | 0.809 ms | 27.3 Gcells/s | 46 µs |
| Mercury, GPU process | 24.6 Gcells/s | 0.755 ms | 29.8 Gcells/s | 42 µs |
| C, `int64_t` cells | 20.5 Gcells/s | 0.851 ms | 23.7 Gcells/s | 47 µs |
| C, `uint8_t` cells | 31.7 Gcells/s | 0.539 ms | 23.3 Gcells/s | 49 µs |

The GPU process is 20% faster than C with cells as wide as Mercury's at
4096², and 26% at 1024², where it is faster than C's narrow cells too. C's
narrow cells are 29% faster at 4096², where the grid is bandwidth's: they
wait for flat records' narrow fields (docs/INPROGRESS.md).

**Game of Life in a GPU process with `uint8` cells,** 2026-11-12, on
7e1a961fceb6 with `benchmarks/life/life-process8.m`, not committed: the GPU
process above with arrays of one-byte elements (Lowering and code
generation, "Arrays"), measured as above, all five programs in turn; every
build gave the same cells. The earlier programs' numbers are this run's.

| Program | 4096², 100 steps, 5 rounds | Average step | 1024², 200 steps, 3 rounds | Average step |
| --- | ---: | ---: | ---: | ---: |
| Mercury, target regions | 21.8 Gcells/s | 0.814 ms | 28.3 Gcells/s | 39 µs |
| Mercury, GPU process | 24.7 Gcells/s | 0.798 ms | 30.0 Gcells/s | 38 µs |
| Mercury, GPU process, `uint8` cells | 37.3 Gcells/s | 0.466 ms | 32.8 Gcells/s | 33 µs |
| C, `int64_t` cells | 20.6 Gcells/s | 0.834 ms | 23.7 Gcells/s | 47 µs |
| C, `uint8_t` cells | 31.8 Gcells/s | 0.542 ms | 23.6 Gcells/s | 48 µs |

With cells of C's width, the GPU process is 17% faster than C's `uint8_t`
at 4096², where a step is bandwidth's and narrow cells gain 51% over
Mercury's 8-byte ones, and 39% faster at 1024², where a step is short and
the GPU process starts no kernel. The device's code loads and stores single
bytes, and LLVM merges a row's neighbours' loads.

**Game of Life on sparse tiles,** 2026-11-12, on 426e6dcfb065 with
`benchmarks/life/life-sparse.c` and `compare-sparse.sh`, not committed
(docs/INPROGRESS.md, sparse tiles on one place, s6), on compute units 0-39:
`life-sparse.m`, the active tiles stepped and their bookkeeping done in one
GPU process; `life-sparse.c`, the same tiles in C, a kernel a step, with
the step's results copied back and the bookkeeping on the host; and dense
`life.c` with `uint8_t` cells over the whole world. A soup of 256² at the
world's centre, 1000 steps, 5 rounds in turn, the median of each program's
average step but the first; all gave the same cells, and the sparse ones the
same active tiles at every step. Bookkeeping is the part of the step after
the cells are stepped: in the GPU process, the loop that decides the tiles'
fates and the lane's starting and ending of tiles; in C, the copies both
ways, the host's bookkeeping and the zeroing kernel.

| World, tile | Active tiles, most | Mercury, GPU process | Its bookkeeping | C, sparse | Its bookkeeping | C, dense |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8192², 64² | 45 | 33 µs | 12 µs | 62 µs | 28 µs | 2000 µs |
| 8192², 32² | 126 | 42 µs | 18 µs | 64 µs | 35 µs | 1999 µs |
| 8192², 128² | 21 | 59 µs | 15 µs | 88 µs | 28 µs | 1998 µs |
| 2048², 64² | 57 | 37 µs | 13 µs | 65 µs | 31 µs | 138 µs |

- *Sparseness:* at the default world, about 45 of its 16384 tiles are
  active, and the GPU process's step is 61 times faster than dense C's. At
  2048², a world 16 times smaller, it is still 3.7 times faster.
- *Against sparse C:* the GPU process is 1.5 to 1.9 times faster. It starts
  no kernel and copies nothing, and its bookkeeping takes about half of
  C's, which copies the step's results back over PCIe every step, and the
  neighbours forward when tiles change.
- *The cells' part* (the step less the bookkeeping): the GPU process 21 µs
  at 64², against C's 34 µs, for 184 thousand cells, about 9 Gcells/s, a
  quarter of the dense rate, since some 40 teams leave most of the GPU
  idle and each team's step is latency's.
- *The tile size:* 64² is the fastest. Tiles of 32² cover the gliders more
  closely, 126 tiles of a quarter the cells, but each team's tile is too
  small to hide its latency and there are more fates to decide; 128² tiles
  step 4 times the cells of a 64² tile with the same team, and a step is
  longer than the gain in bookkeeping.
- *Over time:* the active tiles go from 36 at the soup's start to 32 as it
  burns down, then 43 to 45 as gliders fly out, each one's tiles starting
  ahead of it and ending behind (`compare-sparse.sh`'s traces).

### Uneven work

**A deep Mandelbrot zoom,** 2026-11-12, on 88484930b646 with `benchmarks/mandel`,
committed as 2b7515c39b85 (docs/INPROGRESS.md, step 4 of the demo, (m2)), on compute
units 0-39: `mandel.m`, each frame a loop across all a GPU process's teams,
against `mandel.c`, a kernel a frame, both doubles without fused multiplies
and adds; 40 frames, the width halving from 3 to 5.5e-12, escape limits from
256 to 2752; `compare-c.sh`, 5 rounds in turn, the median of the whole
zoom's time, the spawn and the launches included. Both gave the same
iterations, as `mandel.py` does on small frames; rounds varied by 0.2%.

| Frames | Iterations | Mercury, GPU process | C, a kernel a frame |
| --- | ---: | ---: | ---: |
| 2048² | 133.8 × 10⁹ | 3.45 s, 38.8 Giterations/s | 3.57 s, 37.4 Giterations/s |
| 1024² | 33.5 × 10⁹ | 0.90 s, 37.0 Giterations/s | 0.98 s, 34.0 Giterations/s |

The GPU process is 3% faster than C at 2048² and 9% at 1024², where frames
are shorter and C's launches count more. The work is the double-precision
iterations alone, whose cost a pixel varies from 1 to 2752. In the GPU
process, consecutive pixels go to the teams' threads in rounds, so that
each round spreads a few rows over every team; in C, the hardware starts a
work group as a compute unit frees. Either way no part of the GPU is left
with the costly region alone. It is the bar for the places of
`mandel-places.m`, which split the teams.

**Places that balance the zoom's tiles,** 2026-11-12, on ac2371997431 with
`mandel-places.m`, not committed (docs/INPROGRESS.md, step 4 of the demo,
(m3)), on compute units 0-39: four places, GPU processes with a quarter of
the kernel's teams each, the host as the coordinator, a tile a loop across
a place's teams; the same zoom; `compare-places.sh`, 5 rounds in turn of
the two dense programs and the three policies, the median. All gave the same
iterations. Balance is the busiest place's busy time, by the device's
clock, over the average; handed, the tiles moved over the zoom, of 10240 at
2048² in 128² tiles, 40960 in 64², 2560 at 1024².

| Frames, tiles | Mercury, dense | C, dense | Static | Steal | Pool |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2048², 128² | 3.45 s | 3.57 s | 4.28 s, 1.23 | 3.97 s, 1.04, 2362 handed | 3.94 s, 1.02, 10240 handed |
| 2048², 64² | 3.45 s | 3.57 s | 4.77 s, 1.21 | 4.43 s, 1.02, 10005 handed | 4.49 s, 1.02, 40960 handed |
| 1024², 128² | 0.90 s | 0.98 s | 1.11 s, 1.23 | 1.09 s, 1.11, 404 handed | 1.06 s, 1.02, 2560 handed |

- **Stealing evens the places.** Under the static split the two places of
  the lower rows, nearer the set's interior, are busy 4.0 and 4.2 s, the
  upper two 2.6 and 2.8 s (2048², 128²). Stealing brings them within 3.6 to
  3.9 s, and the zoom takes 7% less time. At 1024² a place starts a frame
  with 16 tiles, so the back halves it gives are coarse, and the balance is
  1.11. The pool, whose coordinator is the host on the same machine, is as
  good or slightly better on one GPU; stealing needs no coordinator, which
  matters across GPUs (step 6).
- **Splitting costs 9%, before any balance.** Balanced, the places are busy
  3.72 s on average under steal, against the dense process's 3.45 s for the
  whole GPU. Each tile is a loop of its own that waits for its slowest
  pixel, then a barrier between the place and its workers, while dense
  frames have one such end a frame. 64² tiles, four times as many ends,
  cost 0.5 s more. The coordination, the zoom's time less the busiest
  place's, is about 0.1 s over 40 frames.
- **So on one GPU the hardware's balancing wins:** the best policy is 14%
  behind the dense programs, which the GPU balances as work groups free.
  The places' loops would end less often with larger tiles that a place
  splits when a thief comes, or with a place's teams taking the next tile
  while the last one's slowest pixels finish.

### Message latency

The round trip of a one-word message, in microseconds: 20000 rounds, after 100
to warm up. Five runs each, 2026-11-08, at a0a56a9a0a10, without the spin
(`MERK_SPIN_MICROSECONDS=0`) and with its default of 50 µs:

| Between | No spin | Spin |
| --- | ---: | ---: |
| GPU and node 2 | 47.5 to 67.7 | 33.9 to 36.0 |
| CPU and node 2 | 38.5 to 64.4 | 21.9 to 25.7 |
| GPU and a thread of its node | 23.3 to 25.8 | 19.2 to 19.4 |
| CPU and a thread of its node | 11.8 to 16.7 | 6.8 to 6.9 |
| CPU and node 2, both on one core | about 39 | about 28 |

Between regions of two nodes, with the spin, five runs, 2026-11-08, at the tree
of 2dbae6c632a3:

| Node 1 / node 2 | Microseconds a round |
| --- | --- |
| GPU / GPU | 45.2, 45.7, 46.4, 44.9, 44.4 |
| GPU / CPU | 35.8, 34.3, 33.0, 36.5, 35.8 |
| CPU / GPU | 33.7, 35.9, 37.7, 38.0, 37.4 |
| CPU / CPU | 25.3, 25.6, 24.5, 25.3, 21.6 |

The floors, plain round trips with nothing of ours, three runs, 2026-11-07,
except the last line:

| Floor | Microseconds a round |
| --- | --- |
| TCP on loopback, two processes (`tcp-floor`) | 15.4, 15.1, 15.3 |
| Two threads through condition variables (`condvar-floor`) | 8.8, 9.1, 9.0 |
| A region's RPC with the host (`rpc-floor`) | 7.5, 7.6, 7.5 |
| A word through host-pinned memory, a host thread and a kernel, 2026-11-08 | 2.0 |

What the mailbox's ring for the device did, the committed runtime before it
(dc7a2eb76c55) and the ring (a3601dcc7e7d) run in turn, four runs each, before
the spin:

| Between | Before | With the ring |
| --- | ---: | ---: |
| GPU and a thread of its node | 28 to 32 | 24 to 26 |
| GPU and node 2 | 45 to 53 | 49 to 65 |

Between GPU processes of two nodes on one machine, with and without the
direct path between them (docs/INPROGRESS.md, Direct sends between the
nodes of one machine, step 2): `benchmarks/pingpong/run.sh`'s `processes`
runs, 10000 rounds, three runs each, 2026-12-05, at 91d652eece15, on the
gfx1030 with the desktop running, each node's kernel on four units (0-3,
4-7). The direct path is `MERK_GPU_PEER=1`. Only the echo's answers, ints,
go directly: the pinger's pings are terms, `ping(N, Self)`, which go
through the hosts, so a round is one direct message and one through the
hosts. Microseconds a round:

| Run | Through the hosts | With the direct path |
| --- | --- | --- |
| `processes gpu gpu` | 88.6, 88.1, 86.6 | 65.4, 65.4, 65.4 |
| `processes gpu host` | 51.5, 52.6, 52.4 | 55.2, 55.2, 53.3 |
| `processes host host` | 19.4, 20.4, 20.5 | 17.3, 19.8, 18.8 |

The direct answer saves about 22 µs a round, nearly half of the round
through the hosts. `gpu host` cannot go directly, as its partner is a host
process; its 1 to 3 µs more with the peer path is the look at the peer
queue in every poll of the receive, which the in-node peer path pays too.

With terms direct too (docs/INPROGRESS.md, Direct sends between the nodes
of one machine, step 4): the sender writes a term's copy with its cells'
addresses as the receiving node maps its pool, so the pings go directly as
well, and a round is two direct messages. The same runs, 2026-12-05, on
5dd694ec72cf with the change uncommitted, same machine and masks.
Microseconds a round:

| Run | Through the hosts | With the direct path |
| --- | --- | --- |
| `processes gpu gpu` | 90.9, 89.5, 87.7 | 28.4, 28.1, 28.3 |
| `processes gpu host` | 50.2, 52.5, 53.7 | 52.5, 55.2, 55.8 |
| `processes host host` | 19.0, 19.0, 18.9 | 18.1, 18.6, 19.6 |

A round between GPU processes of two nodes is 3.1 times faster than
through the hosts, and 37 µs faster than with only the answers direct: a
message through the hosts costs about 30 µs more than a direct one here, a
GPU-to-host RPC, two host threads and TCP on loopback, against about 14 µs
a direct message, the remote stores and the receiver's polling at
`s_sleep`. A round between two host processes over TCP is still faster,
19 µs. `gpu host` and `host host` do not change.

What the direct path between nodes costs messages within one GPU, which do
not use it: `benchmarks/gpu-pairs` (64 MiB) and `benchmarks/gpu-link`'s
`A>A` (256 MiB) on the gfx1030, built with the runtime of a36bb9e77b08,
before the path, and of 1c622eb1644c, with steps 2 to 4; three runs each,
alternating, 2026-12-06, `MERK_GPU_PEER` unset. `merk_place` needs 118
VGPRs instead of 114, which round to the same 120, so as many waves fit;
its spills do not change, and its scratch grows by 16 bytes a lane in
gpu-pairs. Median µs a message, old and new:

| Row | 1 word | 256 words | 4096 words | 2^20 words |
| --- | ---: | ---: | ---: | ---: |
| `A-A` ping | 51.6, 50.5 | 54.7, 52.9 | 114.1, 113.5 | 19413, 18411 |
| `A-A` stream | 30.9, 30.4 | 32.5, 32.5 | 67.6, 67.3 | 11619, 11321 |
| `AA*4` ping | 117.3, 117.5 | 130.6, 130.3 | 241.1, 239.1 | 38841, 40306 |
| `AA*4` stream | 27.5, 27.3 | 31.1, 30.5 | 65.9, 65.6 | 14182, 15346 |
| `A>A` | 6.69, 6.54 | | 10.86, 10.66 | 2435, 2385 |

Up to 4096 words, every row is the same or up to 3% faster with the new
runtime, within the spread of the runs. From 2^18 words the runs vary by
10 to 30% each, both ways. No cost shows.

### Receive goals on the host

2026-11-27, on a263b380e95c with the host's receive goals compiled as a loop
(`INPROGRESS.md`, Concurrency in merk, step 1 (c)), the Threadripper at -O2:
`benchmarks/receive-goal`, nanoseconds a message from main's first send to the
consumer's sum, main and the consumer running at once. "Library" is the
receive before (c), over a selector of closures; "loop" is (c). Three rounds
each, alternating, the range:

| Case | Messages | Library | Loop |
| --- | ---: | ---: | ---: |
| One mailbox | 1000000 | 351–365 | 297–314 |
| Two mailboxes | 1000000 | 441–457 | 375–389 |
| 100 unselected in front | 100000 | 11671–11759 | 2534–2554 |
| 1000 unselected in front | 10000 | 1122145–1125299 | 21364–22278 |

With every message selected, the loop saves 50–70 ns a message, about the
closures and the selector the library's receive made for each receive. With
messages left queued in front, the library's receive read each one by its
position, walking the queue from its head, so a receive cost K² for K
messages in front; the loop's cursor makes it K, about 22 ns a message passed,
which each receive still pays: the matchers are tried again on every message
left queued, as Erlang's receive does.

### Receive goals in GPU processes

2026-12-18, on 28b8f0fc2216 with the changes of "Selected messages in GPU
processes" (The device runtime), the RX 9070 XT (gfx1201) at -O2:
`benchmarks/gpu-select` (run.sh), microseconds a round trip between two GPU
processes on one GPU, each ping `ping(From, N)`, seven alternating runs of
100000 rounds, the median and range:

| Case | Round trip |
| --- | ---: |
| Receive goals | 30.8 (30.1–34.8) |
| receive/5 with `any` | 28.0 (27.0–39.0) |

Receive goals are about 10% slower. Runs that mixed the two, a goal in one
process and receive/5 in the other, put the difference in the pong's
goal, whose matcher makes a `{From, N}` tuple and a `receive_arm` cell for
each message, which the case frees, where receive/5 makes one
`message(...)` cell; the pinger's goal, whose arms are a flat union, costs
nothing. The cells are not the cost, though: tried the same day and
dropped, each measured as above (median, microseconds, goal against
receive/5), and run-to-run medians move by up to 3:

| Tried | Goal | receive/5 |
| --- | ---: | ---: |
| Arms without cells: the matchers give the arm's number and its variables, no tuple or `receive_arm` (`merk.select` with several values, about 650 lines of lowering) | 31.2 | 29.2 |
| The select's polls sleeping 127 (8 µs) between sweeps, as receive/5's, against 16 | 32.6 | 28.0 |
| A zero wait polling once, without the clock or the stop's flag (`Wait`), which each of the select's polls was | 31.5 | 28.6 |

None moved the goal past the noise; the gap, about 1.5 µs a receive, is
somewhere else in the select's steps (`INPROGRESS.md`, Concurrency in
merk, step 1 (f)). The kernel's registers and scratch are unchanged (118 VGPRs, 572
bytes, 12 waves); the pong itself takes 66 VGPRs against 64 and 444 bytes
of scratch against 396, through `merk_device_select_next`, which the
pinger's goal already calls.

### Plain receives on the host

2026-11-27, on 0c21b827768d with every `receive/5` a `merk.receive` (`INPROGRESS.md`, Concurrency in merk, step 1 (d)), the Threadripper at -O2. `benchmarks/receive-goal`'s receive/5 cases (run.sh), nanoseconds a message as for receive goals above; "library" is 0c21b827768d's, whose receive/5 was the library's, over positions; "loop" is (d). Three rounds each, alternating, the range:

| Case | Messages | Library | Loop |
| --- | ---: | ---: | ---: |
| `any` | 1000000 | 350–380 | 286–296 |
| A selector, every message selected | 1000000 | 347–373 | 318–330 |
| 100 rejected in front | 100000 | 7854–8072 | 2599–2670 |
| 1000 rejected in front | 10000 | 575411–575918 | 21183–21461 |

The receive goals' cases above were unchanged, within 3%. With messages that the selector rejects in front, the library's receive read each by its position, from the queue's head, so K² for K; the loop's cursor makes it K, as for receive goals.

`benchmarks/pingpong`'s local cases at 30000 rounds (fewer than 32663, past which 0c21b827768d's echo thread read a freed handle, below), microseconds a round, five alternating runs, the median and range:

| Case | Workers | Library | Loop |
| --- | ---: | ---: | ---: |
| `cpu-local`, main against a C thread | 1 | 2.14 (2.05–2.35) | 2.20 (2.05–2.36) |
| `cpu-local` | all | 2.98 (2.75–3.31) | 3.05 (2.78–3.16) |
| `cpu-process`, two processes | 1 | 0.65 (0.63–0.67) | 0.60 (0.58–0.63) |
| `cpu-process` | all | 3.86 (2.91–3.91) | 4.53 (3.58–4.71) |

With one worker, which runs both processes, a round costs 8% less. With every worker, `cpu-process` costs 17% more: the receive, being faster, blocks before the partner on another worker answers, where the library's often found the answer there, and each block is a futex sleep and wake (about 11000 voluntary context switches in a run against 9000). So now, on 8f6408267d36, a process about to block when no other process could run spins first, until a message arrives, something becomes runnable, the deadline, or the spin's time, `MERK_SPIN_MICROSECONDS` (50 by default), yielding as a worker's idle spin does, in every wait of the host's receives (`runtime/mailbox.cpp`, `SpinBeforeBlock`; step 1 (e)). Three alternating runs, the median and range:

| Case | Workers | Loop | Loop, spinning |
| --- | ---: | ---: | ---: |
| `cpu-local` | 1 | 2.05 (2.05–2.15) | 1.91 (1.90–1.96) |
| `cpu-local` | all | 2.86 (2.74–2.96) | 1.98 (1.95–1.99) |
| `cpu-process` | 1 | 0.62 (0.60–0.63) | 0.59 (0.58–0.59) |
| `cpu-process` | all | 4.38 (3.61–4.72) | 1.83 (1.82–1.87) |

Every worker's case is now faster than the library's receive was: `cpu-process` 1.83 µs against 3.86. The throughput cases and pingpong's `cpu` over TCP did not change. A spin with a pause instruction rather than a yield was 11% faster on `cpu-process` (1.63 µs), but with fewer cores than threads it would hold the core of the process it waits for. With one worker, nothing spins, as the partner is always runnable, and the check comes before the mailbox's lock is given up, so the receive costs nothing more.

The pingpong benchmark's echo thread kept pointers to its mailboxes' handle cells, which are on the collector's heap, where nothing the thread holds is a root: after the first collection, about 32700 rounds in with the library's receive, which allocated at each, it read freed memory and stopped with "a message was read that is not in its mailbox". It copies the handles' words now, and `Benchmarks/pingpong.test` runs it with a collection at every allocation.

With every send a `merk.send` (step 2 (a)), on 1d156deb233b, a send on the host is one call of the runtime, `merk_send`, rather than the library's procedure and its foreign call. Against (e), alternating runs, the median: `any` 271 ns a message against 276, `selector` 287 against 301, `two` 366 against 382; skip1000 20.9 µs against 20.5 (1% more, in eight runs); pingpong `cpu-local` 1.80 µs against 1.94 with one worker or all; `cpu-process` with one worker 0.62 against 0.61, and with all 1.96 (1.18–2.13) against 1.87 (1.81–2.04) in eight runs each, whose ranges overlap. The send does no more work than the library's did, so the last two are taken as noise and code layout.

### Barriers between teams

A barrier between the teams of a target teams region, from team mailboxes
(`benchmarks/team-barrier`), in microseconds a barrier: 10000 rounds, after 100
to warm up. `central` has every team report to team 0, which releases each;
`tree` is a binary tree. Medians of three runs, 2026-11-10, at 801205c01704 with
the benchmark added. The runs differed by under 3% on the GPU:

| Teams | GPU, central | GPU, tree | Host's teams, central | Host's teams, tree |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 3.79 | 3.74 | 2.03 | 2.05 |
| 4 | 6.72 | 7.99 | 8.15 | 8.61 |
| 16 | 33.4 | 17.1 | 90.1 | 53.7 |
| 64 | 152.9 | 28.7 | 2251 | 1567 |

- **On the GPU, a hop of a real message costs about 1.2 µs,** from central's 126
  hops in sequence at 64 teams. The estimates in docs/INPROGRESS.md assumed the
  240 ns of a word written to memory and polled, so both shapes are 5 to 10
  times those estimates: 153 µs against 30, and 29 µs against 3. Where the
  rest goes is not measured yet. Each receive also checks the handle, reads the
  clock, and makes its result's cell in the arena by an atomic add that all the
  teams share.
- **The tree pays off from 16 teams.** At 64 it is 5 times faster than central.
- **The host's teams are threads with condition variables,** so a hop costs a
  thread's wake-up. At 64 teams there are more threads than the machine's 48
  hardware threads, and a barrier takes milliseconds.
- **On gfx90a every shape on the GPU is 2.5 to 30 times slower**
  (`benchmarks/team-barrier`, "On gfx90a"; 64 teams: central 2383 to 3047,
  tree 516 to 520, library 30 µs), from the runtime's atomics: `__atomic_*`
  is at system scope, and on gfx90a a release at system scope writes back
  the whole L2 (`buffer_wbl2`) and an acquire invalidates it
  (`buffer_invl2`), each poll of a wait included. gfx1030 makes the same
  code at either scope. The barrier's counters are now at device scope
  (`ArriveAndWait`, and the fences of a GPU process and its worker teams
  around it, 2026-11-14), as only one GPU's teams touch them: `library`
  takes 1.43 µs at 64 teams, and a GPU process's loops, which cross the
  same barrier with hundreds of worker teams, went from milliseconds to
  microseconds (Shallow water, A pipeline of GPU processes, and
  `benchmarks/life`, `benchmarks/bandwidth`, `benchmarks/mandel`). Which
  of the runtime's other atomics may be at device scope, those on memory
  that only the GPU touches, is to sort out.
- **The device's clock on gfx90a ticks at 25 MHz,** where libc took it to
  be 100 MHz, as it is on gfx1030, unless the loader says otherwise: every
  time read on the device was four times too short, and the device
  runtime's waits four times too long. The offload plugin now gives libc
  the device's frequency when it loads an image (`setupLibcClock`). The
  first gfx90a measurements of GPU processes, timed on the device, are
  corrected in their places; those timed by the host, as these barriers,
  frees, pingpong, array messages and mandel, were right.

With `process.team_barrier` (`library`, Library code on the device, above)
beside them, medians of three runs, 2026-11-10, at 6a90cadd2fac. The runs
differed by under 4% on the GPU, but 9% for `library` at 2 teams, and by up to
half on the host's teams below 64:

| Teams | GPU, central | GPU, tree | GPU, library | Host's teams, central | Host's teams, tree | Host's teams, library |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 3.76 | 3.74 | 0.68 | 2.02 | 2.02 | 0.27 |
| 4 | 6.85 | 7.93 | 0.76 | 9.11 | 8.40 | 1.09 |
| 16 | 34.0 | 17.2 | 0.79 | 105.7 | 48.2 | 10.1 |
| 64 | 151.4 | 28.8 | 0.97 | 2264 | 1541 | 35.4 |

- **On the GPU, the library's barrier hardly grows with the teams:** 0.68 µs at
  2 and 0.97 at 64, 5 times faster than the tree at 2 and 30 times at 64. The
  design expected about one atomic round trip per team. The teams' adds to one
  counter overlap rather than queue, so the cost stays near one round trip and
  the wait's poll.
- **On the host's teams it is 5 to 8 times faster than the tree up to 16
  teams, and 43 times at 64,** and still grows with the teams: past the
  machine's 48 hardware threads, the teams that wait block, and the last to
  arrive wakes them all.
- **The shapes from messages are unchanged** from the first table, within the
  runs' spread, so the change from our output opcodes to libc's and the library
  copies did not slow messages.

### Array bandwidth

Arrays of ints as messages, in MB/s, the median of three runs, 64 MiB a
measurement, every message checked. 2026-11-08, at dc7a2eb76c55: before the
ring and the spin, which change the cost of a message, not of its bytes.

From node 1 (`to`), where `memcpy` is `omp_target_memcpy` alone, from the
device to the host:

| Words | `memcpy` | GPU, its node | CPU, its node | GPU, node 2 | CPU, node 2 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.8 | 0.4 | 4.9 | 0.3 | 1.4 |
| 16 | 13 | 5.9 | 79 | 5.0 | 23 |
| 256 | 203 | 93 | 1240 | 68 | 319 |
| 4096 | 2550 | 753 | 2151 | 917 | 1242 |
| 65536 | 8565 | 1471 | 2008 | 1256 | 1422 |
| 262144 | 8360 | 1174 | 2199 | 1504 | 1662 |
| 1048576 | 7338 | 1184 | 2234 | 1127 | 1416 |

To node 1 (`from`), where `memcpy` is from the host to the device:

| Words | `memcpy` | GPU, its node | GPU, node 2 | CPU, node 2 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.9 | 0.3 | 0.3 | 1.4 |
| 16 | 14 | 5.0 | 4.2 | 23 |
| 256 | 226 | 79 | 68 | 310 |
| 4096 | 3397 | 1098 | 677 | 1271 |
| 65536 | 10539 | 4181 | 1179 | 1252 |
| 262144 | 20404 | 6572 | 1242 | 1363 |
| 1048576 | 23715 | 10384 | 821 | 680 |

Between regions of two nodes, in the same way, 2026-11-08, at the tree of
2dbae6c632a3:

| Words | GPU / GPU, `to` | GPU / GPU, `from` |
| ---: | ---: | ---: |
| 1 | 0.3 | 0.3 |
| 16 | 4.7 | 4.7 |
| 256 | 69 | 72 |
| 4096 | 776 | 843 |
| 65536 | 1315 | 1347 |
| 262144 | 1488 | 1283 |
| 1048576 | 1179 | 835 |

What copying and encoding arrays of scalars as blocks did at 2^20 words (MB/s,
b0a0770703e9 and dc7a2eb76c55; at 2^18 words, GPU to node 2 went from 335 to
1504):

| Between | Element by element | As a block |
| --- | ---: | ---: |
| GPU to its node | 1024 | 1184 |
| CPU within its node | 1301 | 2234 |
| GPU to node 2 | 380 | 1127 |
| CPU to node 2 | 590 | 1416 |
| GPU from node 2 | 640 | 821 |
| CPU from node 2 | 517 | 680 |

### Memory bandwidth

Five array kernels modeled on BabelStream, in MB/s, one run of `run.sh` with the
default sizes, 2026-11-04. The card's memory is rated at 512 GB/s.

| Kernel | Sequential | OpenMP, host (48 threads) | OpenMP, GPU |
| --- | ---: | ---: | ---: |
| Copy | 27,876 | 99,676 | 297,358 |
| Mul | 27,728 | 96,123 | 264,506 |
| Add | 31,355 | 105,249 | 309,747 |
| Triad | 30,239 | 106,687 | 324,757 |
| Dot | 20,316 | 127,659 | 417,102 |

Against the same program in C with OpenMP on the GPU, built by the same clang,
the median of 7 rounds, each a kernel's fastest of 100 runs, 2026-11-04. C's Add
and Triad vary the most over the rounds, from 70,000 to 141,000 and from 69,000
to 97,000:

| Kernel | Mercury | C |
| --- | ---: | ---: |
| Copy | 311,982 | 531,733 |
| Mul | 271,219 | 456,067 |
| Add | 308,900 | 78,069 |
| Triad | 324,071 | 78,711 |
| Dot | 413,621 | 515,025 |

The stack's overflow check, 2026-11-08, on 6d58c6434fe0 and its change, -O2, the same compiler with the check on and off, 7 alternating runs, median seconds. nrev is 30000 rounds of a 400-element list; Fibonacci is `fib(42)`, the worst case, a small procedure that is nearly all calls.

| Program | No check | Check |
| --- | ---: | ---: |
| nrev | 18.19 | 18.20 |
| Fibonacci | 0.82 | 1.12 |

Processes on one worker, 2026-11-08, on e742eaaa8b15 and its change, `-O2`, `benchmarks/processes`.

| Measurement | Result |
| --- | ---: |
| Ping-pong between two processes, a round | 3.5 µs |
| The same between `main` and a thread, as before processes (`pingpong cpu-local`) | 7 µs |
| Spawning a process, 64 MB stack, one million | 2.8 µs |
| Spawning a process, 64 KB stack, one million | 2.2 µs |
| A process's first run | 1.8 to 2.1 µs |
| A message to it and its end | 3.7 to 3.9 µs |
| Resident memory of a waiting process | 8 KiB |

Ping-pong with the GPU did not change: `gpu-local` 19.5, CPU and CPU between nodes 22.7, GPU and CPU 35.0, GPU and GPU 44.8 µs a round, the median of 5.

Reading the heap's address again after each call (How the scheduler was built, D1), 2026-11-08, on f67539332be0 and its change, `-O2`, nrev as above, 5 alternating runs: 18.14 s before and 18.14 s after, the median.

Several workers under one lock, 2026-11-08, on f42910dd8074 and its change, `-O2`, `benchmarks/processes`, on 24 cores with 48 threads. `work` is 48 processes each computing `fib(34)`; `pairs` is 16 pairs playing ping-pong, the time for a round over all of them.

| Workers | Ping-pong, µs a round | `work`, ms | `pairs`, µs a round in all |
| ---: | ---: | ---: | ---: |
| 1 | 3.6 | 1088 | 3.6 |
| 2 | 5.6 | 545 | 3.7 |
| 8 | 5.3 | 138 | 3.8 |
| 24 | 5.1 | 61 | 7.1 |
| 48 | 5.3 | 37 | 9.7 |

Work that does not communicate scales, 29 times on 48 threads. Messages do not: the one lock makes 16 pairs slower with more workers. With all workers, spawning a process took 9 µs against 2.8 µs on one worker's earlier numbers, and a message to it and its end 13 µs against 3.8.

A run queue for each worker, with stealing, 2026-11-08, on db41894a8ce6 and its change, the same conditions as the table above.

| Workers | Ping-pong, µs a round | `work`, ms | `pairs`, µs a round in all |
| ---: | ---: | ---: | ---: |
| 1 | 3.6 | 1108 | 3.7 |
| 2 | 5.3 | 544 | 3.1 |
| 8 | 6.2 | 139 | 2.5 |
| 24 | 5.9 | 56 | 7.3 |
| 48 | 5.8 | 39 | 8.2 |

With 48 workers, spawning a million processes took 7.0 µs each, and a message to one and its end 6.6 µs.

A lock for each mailbox, 2026-11-08, on 69694be5f5a1 and its change, the same conditions.

| Workers | Ping-pong, µs a round | `work`, ms | `pairs`, µs a round in all |
| ---: | ---: | ---: | ---: |
| 1 | 3.6 | 1097 | 3.6 |
| 2 | 5.4 | 548 | 2.6 |
| 8 | 5.9 | 138 | 2.1 |
| 24 | 6.3 | 56 | 3.8 |
| 48 | 6.3 | 35 | 4.2 |

With 48 workers, spawning a million processes took 3.9 µs each, and a message to one and its end 5.4 µs.

Once a receive from a thread that runs no process used the same counts as its senders, `pairs` was 2.3 µs at 8 workers and 4.0 at 48. Ping-pong with the GPU, the median of 5, against the numbers before the mailbox locks: `cpu-local` 7.1 (7.0), `gpu-local` 21.3 (19.5), CPU and CPU between nodes 24.6 (22.7), GPU and CPU 37.7 (35.0), GPU and GPU 48.4 (44.8) µs a round. Run alternately with the runtime before the mailbox locks, 9 runs each, the GPU paths matched (`gpu-local` 21.6 and 20.7, GPU and GPU 49.0 and 49.1), so the difference was what else the machine was doing.

Fragments that start at 256 bytes and double, 2026-11-08, on 8d0d2c124bb6 and its change, the same conditions with the machine otherwise idle. A 4 KB chunk for every message had cost a page fault each: 975,000 faults and 1.73 of 2.05 s in the kernel for 16 pairs on one worker; 75,000 and 0.13 of 0.28 s with 256 bytes.

| Workers | Ping-pong, µs a round | `work`, ms | `pairs`, µs a round in all |
| ---: | ---: | ---: | ---: |
| 1 | 0.57 | 1098 | 0.56 |
| 2 | 1.26 | 550 | 0.56 |
| 8 | 1.47 | 138 | 0.52 |
| 24 | 1.40 | 55 | 0.45 |
| 48 | 1.50 | 41 | 0.64 |

A ping-pong round leaks 0.64 KB. Ping-pong between mailboxes, the median of 5, µs a round: `cpu-local` 4.2, `gpu-local` 13.2, CPU and CPU between nodes 18.2, GPU and CPU 32.1, GPU and GPU 40.4. Linear scaling of `pairs` would be 0.035 µs at 16 pairs; what limits it now has not been looked at.

The checks that only preemption needs, 2026-11-08, on 9a2c1eb88c40 and its change, `-O2`, 5 alternating runs, median seconds without and with them: nrev 18.25 and 18.50, naive Fibonacci 1.12 and 1.17, a tail-recursive loop of a billion iterations 3.42 and 3.42.

`request`, 2026-11-08, on 8fd150e06965 and its change, `-O2`, one process asking one server 300,000 times, with a new monitor and two new mailboxes each time: 1.8 µs at 1 worker, 2.7 at 2, 3.7 at 8, 3.6 at 48. Single runs. It leaks about 1.1 KB a request, which the collector is to take care of.

A target region on the blocking pool, 2026-11-08, on ae27a5dcd1f5 and its change, `-O2`, a loop of nearly empty regions, 7 alternating runs, median µs a region, in a program that has not spawned (no move) and one that has: on the GPU 27.0 and 34.4 with the default workers, 26.8 and 34.3 with one worker; falling back to the host 0.03 and 8.7, and 0.03 and 6.8 with one worker.

Thread-local addresses read by an asm the backend cannot move, 2026-11-08, on ae27a5dcd1f5 and its change, `-O2`, alternating, median, before and after: nrev 18.80 and 18.65 s, naive Fibonacci 1.12 and 0.97 s, a tail-recursive loop 3.42 and 3.42 s; `work` with 48 processes 1155 and 968 ms on one worker, 151 and 121 on 8, 42 and 35 on 48; ping-pong 0.58 and 0.58 µs on one worker, 1.88 and 1.72 on 8; 16 pairs 0.73 and 0.59 µs on 48. Not hoisting the address may free a callee-saved register, which would explain the gain; that is not established.

Ping-pong with processes, 2026-11-08, on d7d31eff1a49, `-O2`, 20000 rounds, 9 runs, machine otherwise idle, median µs a round: `cpu-process` 5.83 (0.63 with one worker), `gpu-process` 13.26 (12.82), `cpu-local` 3.68, `gpu-local` 13.27, CPU and CPU between nodes 18.47, GPU and CPU 31.77, GPU and GPU 40.74. So a GPU answering a process of its own node costs the same as answering a thread.

A receive with a timeout, on the same commit: `cpu-process` with `after(10000)` and with `infinity`, median µs a round, 6.03 and 1.77 with the default workers, 6.03 and 1.69 with 8, 1.98 and 1.08 with 2. A timer for each receive costs about 4 µs across workers, which `request` with a timeout pays too. The cause was the order in `Block`: the timer was added before the next process was taken off the local queue, and a spinning worker stole it meanwhile. With 8 workers 81% of blocks then found nothing local, against 16% for `infinity`. Wakes of sleeping workers (0.16 futex calls a round) and false sharing of the timer's variables (separating them changed nothing) were tried and are not the cause.

Taking the next process first, 2026-11-08, on top of 06f2d398af98, `cpu-process`, 20000 rounds, 9 runs, median µs a round, `after(10000)` before and after: default workers 6.01 and 3.81, 8 workers 5.83 and 3.55, 2 workers 2.15 and 1.55, 1 worker 0.65 and 0.64. `infinity` with the change: 1.67, 1.51, 1.73 and 0.54. `gpu-process` did not move (13.13 and 13.33). About 2 µs of the cost remains with several workers, and has not been explained.

The send ring's prototype against the RPC, 2026-11-08, on a5efa6819f86, `-O2`, 20000 rounds, 9 alternating runs, median µs a round, RPC and ring: `gpu-local` 13.29 and 13.48, `gpu-process` 13.22 and 12.61, GPU and CPU between nodes 31.96 and 26.41, GPU and GPU between nodes 41.39 and 36.37. The ring is not built; see INPROGRESS, The send ring.


A token between a kernel's teams through device memory, 2026-11-09, on 51e6275ebfde, a C++ OpenMP probe at `-O2`, gfx1030 (RX 6950 XT), 200,000 one-way hops, 3 runs, machine otherwise idle apart from the desktop on the same GPU, ns a hop on the device's clock, polling teams: 2 teams 200, 4 to 64 teams 240, 256 teams 264, 1024 teams 520, 2048 teams 1125. Teams of 64 idle threads cost the same as teams of one (2 and 16 teams). One word with a cache line to itself, not yet a message with a queue; proposed in `INPROGRESS.md`, "Processes as teams".

The kernels run by a GPU process across its worker teams
(`bandwidth-process.m`, `distribute parallel do`, Dot a loop with a reduction),
against target regions (`bandwidth.m`), 2026-11-11, on 63760df5b0a8, `-O2`,
gfx1030 with all 80 compute units, 2^25 elements, MB/s from each kernel's fastest
of 100 runs. Three alternating rounds agreed within 2%; the best of each:

| Kernel | Target regions | GPU process | Process, kernel at 128 VGPRs | Same, no barrier after each round |
| --- | ---: | ---: | ---: | ---: |
| Copy | 338,857 | 260,663 | 395,153 | 333,137 |
| Mul | 334,895 | 241,856 | 326,786 | 274,912 |
| Add | 371,831 | 349,192 | 360,994 | 313,862 |
| Triad | 375,357 | 341,018 | 342,905 | 320,839 |
| Dot | 480,000 | 277,183 | 411,875 | 378,665 |

- The processes' kernel, `merk_place`, has every kind's code, the runtime's
  and the loops' bodies inlined into it and takes 205 VGPRs, so at most 4
  waves a SIMD (1024 VGPRs for wave32), where the target regions' kernels
  take 8 (Dot 43) and run 16. Capped at 128 VGPRs (`"amdgpu-num-vgpr"` on
  `merk_place`, by hand), with 195 spills in the process's code, 8 waves a
  SIMD are resident, and Copy passes the target regions; 96 and 91 (the
  floor, `CopyTyped`'s, which is not inlined) measured the same as 128.
- Without the barrier across a team after each round (d2), every kernel was
  8 to 17% slower, though no wave reads another's elements: the waves of a
  team that stay together keep the memory's accesses close.
- What a loop costs, at 1024 elements and 1000 runs, µs from the fastest:
  a target region 15 to 17 (Dot 36), a loop of a GPU process 1.9 to 2.0
  (Dot 6.5), 2.2 (Dot 10.6) with the kernel at 128 VGPRs.

Each loop's rounds in a generated procedure of its own, with its barrier,
and the kinds' code, the loops and the runtime's `Work`, `RunProcess` and
team combine out of line (docs/INPROGRESS.md, GPU experiments, 2026-11-11),
on 75e58a86b854 with those changes, not committed: `merk_place` 95 VGPRs, no
spills, 10 waves a SIMD. 2^25 elements, three alternating rounds, MB/s, the
best of each:

| Kernel | Target regions | GPU process before | GPU process after |
| --- | ---: | ---: | ---: |
| Copy | 380,743 | 260,855 | 485,469 |
| Mul | 336,875 | 241,642 | 391,602 |
| Add | 357,983 | 349,489 | 429,983 |
| Triad | 355,311 | 341,446 | 426,892 |
| Dot | 434,637 | 276,225 | 479,811 |

Copy is 95% of the card's rated 512 GB/s. At 1024 elements a loop took 2.2
to 2.5 µs, but Dot 25 µs, against 6.5 before: the team combine of the
partial results, not the loop, as Dot took 4.4 µs with the combine skipped.
It scales with the number of teams (2 a compute unit now, 1 before): 25 µs
at 100% of the units, 13.6 at 50% and 11.2 at 25%. Combining the teams'
partials in the last team to finish, its threads loading them in parallel,
rather than one after another on the process's lane, did not change it; the
combine's code does 214 scratch accesses, its partial results being in
arrays whose addresses reach the generated combine as integers.

The team combine, 2026-11-12, on 232e9ac212a1 with its changes, not
committed. Its partial results reach the generated combine as pointers, and
it handles all 8 words, so that the indices are constants: 20 scratch
accesses, against 214. That first gave wrong sums, from an Attributor
miscompile that 232e9ac212a1 fixes (docs/INPROGRESS.md, GPU experiments).
Dot at 1024 elements, 1000 runs, µs from the fastest, three alternating
rounds, with the combine cut short at each step (the variants that skip work
give wrong sums):

| Combine | Dot |
| --- | ---: |
| before the loops left the kinds' registers | 6.6, 6.7, 6.6 |
| 75e58a86b854's loops (c28370a011ce) | 27.5, 28.6, 25.9 |
| pointers, constant indices | 13.5, 12.0, 11.8 |
| returning at once | 6.4, 6.5, 6.4 |
| the wave's lanes only | 5.1, 4.5, 6.7 |
| and the waves', to the team's barrier | 5.1, 6.2, 6.8 |
| and the first thread adding the waves' | 10.9, 10.0, 11.2 |
| and the team's store and count | 11.1, 12.8, 11.4 |
| all but the last team's own combine | 13.5, 13.1, 12.5 |
| all, the count relaxed between fences | 12.4, 11.3, 13.9 |

The first wave combining the waves' in parallel, rather than the first
thread one after another, gave 12.1, so the step between the third and
fourth variants is not that loop alone. Even returning at once, Dot takes
6.4 µs at 100% of the units, 2.6 at 50% and 2.3 at 25%, while Copy stays at
2.1 to 2.2: a loop with reductions has a cost that grows with the number of
teams outside the combine, not yet found. Copy, Mul, Add and Triad took 2.2
to 2.5 µs throughout.

Against `bandwidth.c` (README, Compared with C), the same clang, 2^25
elements, five alternating rounds, the median MB/s:

| Kernel | C | GPU process | GPU process, c28370a011ce |
| --- | ---: | ---: | ---: |
| Copy | 440,463 | 494,083 | 485,609 |
| Mul | 388,031 | 389,307 | 391,100 |
| Add | 86,763 | 427,708 | 428,035 |
| Triad | 63,600 | 421,749 | 424,560 |
| Dot | 526,052 | 484,767 | 477,201 |

Dot is 8% below C. At this size a run of Dot takes 1.1 ms, of which the
combine is under 1%: the difference is in the loop.

A GPU process's large arrays with their elements on 256 bytes
(`merk_device_alloc_aligned`, "Where an array's elements start", above),
2026-11-13, on fb0c92e1a521 with the change, `-O2`, compute units 0-39,
2^25 elements, three alternating rounds, the median of each kernel's best of
100, GB/s:

| Kernel | Before | Aligned |
| --- | ---: | ---: |
| Copy | 484 | 537, +11% |
| Mul | 388 | 455, +17% |
| Add | 428 | 462, +8% |
| Triad | 425 | 472, +11% |
| Dot | 487 | 495, +2% |

Copy is level with C's 531 (target regions with elements at 0, above).
`life-process.m` and `life-process8.m`, at 4096² for 100 steps and 1024² for
200, the same rounds, did not change (within 0.5%), with the same cells: a
stencil reads a cell's neighbours from the cache, and those at x-1 and x+1
are 8 bytes off however a row starts.

The same at 2^28 elements, 2 GB arrays, 20 runs a kernel, three alternating
rounds, the median MB/s, with the target regions of `bandwidth.m` too; the
GPU process's arena 8.6 GB (`run.sh`'s sizing):

| Kernel | C | GPU process | Target regions |
| --- | ---: | ---: | ---: |
| Copy | 386,444 | 435,536 | 268,985 |
| Mul | 383,335 | 315,069 | 269,776 |
| Add | 78,420 | 378,987 | 302,070 |
| Triad | 83,212 | 377,415 | 302,918 |
| Dot | 564,379 | 548,995 | 472,818 |

Dot is 2.7% below C: its fixed costs spread over a run of 8 ms. Mul, Add
and Triad in the GPU process are 10 to 19% below their 2^25 numbers, where
C's Mul is not; a thread goes round 6,500 times rather than 800, each round
ending with the team's barrier, and the arrays start where the arena puts
them (Dense stencils, on elements not on 256 bytes). Not yet told apart.

The lane's copy in batches of 8 words rather than 32 (`runtime/copy.h`,
`CopyWords`), 2026-11-18, on 2052307d5f1c with the change, `-O2`, compute
units 0-39, 2^25 elements, three alternating rounds, the median MB/s. The
copy is inlined into `CopyTyped`, which took 136 VGPRs with batches of 32
and pieces from 16; AMDGPU allocates registers across calls, so the
processes' kernel, `merk_place`, took 149 VGPRs and ran at most 6 waves a
SIMD. With batches of 8 it takes 76:

| Kernel | Batches of 32 | Batches of 8 |
| --- | ---: | ---: |
| Copy | 375,077 | 544,671, +45% |
| Mul | 361,062 | 449,626, +25% |
| Add | 463,246 | 453,837, -2% |
| Triad | 451,648 | 469,884, +4% |
| Dot | 448,814 | 487,320, +9% |

Copy and Mul are back to their numbers of 2026-11-13 (above), which the
batches of 32 (2026-11-13) and the pieces of 16 (2026-11-15) had cost.
`life-sparse.m`, `life-places.m` and `swe-sparse.m` (`compare-sparse.sh`,
`compare-places.sh`, `compare-swe.sh`, 5 rounds) did not change, within 3%:
their kernels take 225 and 248 VGPRs with either copy, set by their loops
under `parallel do` inside distribute loops (`Work`, `merk_process_loop`,
`TeamShare`, `merk_team_loop`, each a caller over its callee's registers).

### Idle waves of GPU processes' kernels

`process-loops.m`'s worker run without `-fopenmp`, so its process runs its
loops itself on one lane, up to arrays of a million elements, on the gfx1030
with `LIBOMPTARGET_AMDGPU_CU_MASK=0-39`, 2026-11-11, at bf6f8562948b plus the
change that made the kernel's units a percentage. Seconds for the whole
program, one run each:

| Kernel's units | Every lane polls every 3.5 µs | First lane only | First lane, backoff to 225 µs |
|---|---|---|---|
| 1 pair (old default) | 5.4 | | |
| 50% (20 units) | 58.0 | 45.8 | 2.3 |
| 100% (40 units) | over 120 | | 2.3 |

Every idle wave of the kernel reads its slot of the table, in host memory,
at system scope; with a kernel on all its units, those reads slowed the one
process tenfold. An idle wave now doubles its sleep up to 64 `s_sleep 127`
between looks, and resets when its slot changes, so a spawn waits for its
wave at most about 225 µs.

### A GPU process's blocks

`benchmarks/frees`, on the gfx1030 with `LIBOMPTARGET_AMDGPU_CU_MASK=0-39`,
2026-11-13, at 209a84465edc (the change to `Frees.cpp` after it touches no
code the benchmark runs), Firefox closed. One GPU process; the host times
each measurement less one round trip; microseconds a round, the median of
3 runs, which were within 3% of each other.

| Each round | gfx1030, µs | gfx90a, µs |
|---|---|---|
| A message to the process and its answer, through the host | 26.2 | 79.0 |
| 4 KiB block, `merk_device_alloc` and `merk_device_free` | 3.97 | 11.2 |
| 4 KiB, libc's `malloc` and `free` alone | 3.07 | 8.86 |
| 4 MiB block, from the cache of large blocks after the first | 2.03 | 7.46 |
| 4 MiB, libc alone, which asks the host for each | 61.2 | 74.5 |
| 4 MiB, a size no cache has: libc's `malloc`, then into the cache | 46.7 | 58.3 |
| 4 MiB, a size no cache has, libc alone | 65.3 | 86.5 |
| `array.init` of 512 ints, freed at its last use | 6.86 | 20.1 |
| `array.init` of 524288 ints (4 MiB) | 2597 | 8308 |

The gfx90a column: one die of an AMD Instinct MI250, all 104 compute
units, two AMD EPYC 7713, 2026-11-14 at 693f7c3053d4, the median of 6 (two
runs of `run.sh` of 3 each).

- A small block costs about a seventh of a message's round trip: a
  process that makes a few arrays for each message spends little of its
  time on them. libc's own `malloc` and `free` cost 2 to 3 µs from one lane,
  in the latency of its atomics on global memory.
- The runtime's path adds about 1 µs to libc's, at any size: of that,
  about 0.15 µs are the atomics that count the bytes a process holds (a run
  without them gave 3.80 µs), and the rest is the chain of dependent loads
  and stores of the block's header, the process's arena and its list, from
  one lane.
- The cache of large blocks makes a 4 MiB block 30 times cheaper than
  libc's, which asks the host for each; it is cheaper than a small block,
  since it takes no atomics but its lock's.
- Filling a 4 MiB array from the process's one lane takes 2.6 ms, a
  thousand times what its block costs: `array.init` stores each element in
  turn (INPROGRESS, Memory that a GPU process gives back, "Open").
- **On gfx90a everything from one lane is about 3 times slower,** the
  round trip too, except what the host does: the runtime's atomics are at
  system scope, which on gfx90a write back the whole L2 at a release and
  invalidate it at an acquire (Measurements, "Barriers between teams", and
  `benchmarks/team-barrier`), and its global memory's latency is longer.
  The round trip depends on the host's socket, and against what one would
  expect: about 78 µs with the program's threads on the other socket's
  cores than the GPU's, 120 to 130 µs on its own socket's (GPUs 0, 1, 2 and
  4 tried, each on its own NUMA node's cores and on the other socket's, the
  machine otherwise idle). Unbound, a run lands on either, which is the
  spread of the medians' runs. Not understood yet.

### Life on several places

`benchmarks/life/life-places.m` on the gfx1030 with
`LIBOMPTARGET_AMDGPU_CU_MASK=0-39`, 2026-11-13, at 20354c788a89 with the two
changes below, Firefox closed. The default world, 8192 cells square in tiles
of 64, a soup of 256, 1000 steps (45 active tiles at most); the average step
in microseconds, the median of 3 runs, which were within 3% of each other.
`life-sparse.m`, one GPU process with no directory, is 39 µs.

| Places | At 20354c788a89 | With both changes |
|---|---|---|
| 1 | 242 | 235 |
| 2 | 1283 | 448 |
| 4 | 1600 | 680 |

A probe of the 2-place run, in a build with the probe and
`MERK_GPU_PROCESS_STACK_BYTES` at 4096, so a little slower, splits a place's
step (place 0, µs a step):

| Part of the step | Before | After both |
|---|---|---|
| `array.init` of a halo, 3.6 KB (2 per step: in `send_halos` and `pack`) | 387 | 9.7 |
| Copying messages into host memory, sends | 228 | 68-89 |
| Copying messages out of host memory, receives | 282 | 51-62 |
| The RPCs of a send and a receive, together | 74 | 72-77 |
| The loops across the place's teams | | 36 |
| Choosing the tiles a halo carries (`select`) | 40 | 36 |

- `array.init` filled a narrow array by `StoreElement`, which read the
  array's header for each element; from a GPU process's one lane each read
  is a load from global memory that the next store waits on. Its fill now
  reads the width once (`runtime/array.cpp`, `Fill`).
- A GPU process copies a message to and from host memory on one lane, and
  memcpy's loop waited for each word's load, a round trip over PCIe of about
  0.4 µs. `CopyWords` (`runtime/copy.h`) has 32 loads in flight before their
  stores. The copies stay on one lane until messages travel as their bytes
  and a wave's lanes copy them (INPROGRESS, "Flat records").
- What is left of a step at 2 places: about 140 µs of copies, 75 µs of
  RPCs, the directory's round trip, which 1 place pays too, and waiting for
  the other place. The next gains are the wave copying a message, and
  agreeing every k steps (INPROGRESS, step 5, "Open").

### What places agree on, and what it costs

Step 5's p4 (INPROGRESS, "A demo: a stencil whose active region moves"):
`life-places.m` against `life-sparse.m`, on the gfx1030 with
`LIBOMPTARGET_AMDGPU_CU_MASK=0-39`, 2026-11-13 at 402305729130, Firefox
closed; the average step in microseconds, the median of 3 runs, which were
within 7% of each other. The default world, with the default soup of 256 (45
active tiles at most) and a soup of 1024 (376); `LIFE_MOVES` 4, and 0 for
fixed owners.

| | Soup 256 | Soup 1024 |
|---|---|---|
| `life-sparse.m` | 39 | 177 |
| 1 place | 219 | 1040 |
| 2 places, moves | 460 | 2651 |
| 2 places, fixed owners | 452 | 2595 |
| 4 places, moves | 708 | 3317 |
| 4 places, fixed owners | 670 | 3196 |

On a 128-cell world (`LIFE_WORLD=128 LIFE_SOUP=128 LIFE_STEPS=2000`, 4
tiles, 4 places), 524 with moves and 254 without.

A build with a clock read around each part of a place's step
(`__builtin_readsteadycounter`) and of the directory's splits them, µs a
step, place 0 (the others alike):

| Part | Soup 256, 1 place | Soup 256, 2 places | Soup 1024, 1 place | Soup 1024, 4 places |
|---|---|---|---|---|
| Its tiles | 38 | 19 | 346 | 87 |
| The step, across the teams | 25 | 23 | 139 | 134 |
| The summary, built | 14 | 8 | 110 | 40 |
| The summary, sent | 50 | 55 | 92 | 66 |
| Waiting for the map | 58 | 73 | 108 | 468 |
| The map applied (`apply_map`, `moves`) | 19 | 34 | 122 | 285 |
| The halos' places (`expected`) | 51 | 27 | 459 | 122 |
| The halos, chosen, packed and sent | 0 | 132 | 0 | 1335 |
| Waiting for the halos | 0 | 87 | 0 | 689 |
| The halos applied | 0 | 19 | 0 | 230 |

The directory's own work is small: 9 to 13 µs deciding and 4 to 12 µs
sending the maps at soup 256, 57 and up to 232 at 1024; the rest of its step
is waiting for the summaries.

- **The agreement costs more than the step, and grows with the tiles.** At 1
  place there are no halos, and still 1 place is 5.6 times `life-sparse.m`
  at soup 256 and 5.9 times at 1024. Besides the summary's and the map's
  round trip, the place walks its tiles on its one lane several times a
  step: `summary`, `apply_map`'s `end_own` and `drop_ghosts`, `expected`,
  and, for each place it sends a halo to, `select`. Each tile's walk is a
  chain of loads from global memory that the one lane waits on, 0.1 to 0.15
  µs each: `expected` reads `Actives`, `Pos` and 8 of `Owner`, 1.3 µs a
  tile. Computing a tile's row and column once rather than for each
  direction changed nothing (459 to 444): it is the loads, not the
  divisions. `expected` as a `distribute` loop across the teams, each tile's
  places into an array that the lane then ORs, took it from 459 to 45 µs,
  and 1 place at soup 1024 from 1040 to 611 µs (219 to 176 at soup 256).
- **Moving tiles balances them, but does not pay yet.** With moves, the
  places' tiles stay within 1 of each other (4 places, soup 256: 10, 11, 11,
  11 at the end, against 16, 6, 9, 12 with fixed owners; soup 1024: 94, 94,
  93, 94 against 111, 81, 81, 102). But the step across the teams is a
  small part of a place's step, so a balanced one gains little, and moving
  gives each place more neighbours to trade halos with: on the 128-cell
  world, moves spread 4 tiles over 4 places, each with 3 neighbours rather
  than 1, and doubled the step. The directory balances tiles; the halos it
  makes are what cost.
- **More places are slower,** as the places share one GPU here: each place
  adds its own summary, halos and waits. Several GPUs, one place each, are
  what places are for; on one GPU they show the protocol's costs.

**Again, 2026-11-17** at df5d90f09362, the same settings and machine,
Firefox closed, the median of 3 interleaved runs, within 4% of each other;
the populations and checksums `life-sparse.m`'s. Since p4: the queue
between GPU processes of one GPU, relaxed polls of idle waves (INPROGRESS,
Direct sends between the GPUs of a node, step 4), scalar registers and
single-lane code, flat unions, frees at last use.

| | Soup 256 | Soup 1024 |
|---|---|---|
| `life-sparse.m` | 37 | 169 |
| 1 place | 199 | 1039 |
| 2 places, moves | 290 | 1374 |
| 2 places, fixed owners | 279 | 1373 |
| 4 places, moves | 341 | 1372 |
| 4 places, fixed owners | 310 | 1430 |

- Several places are 1.6 to 2.4 times faster than at p4 (4 places at soup
  1024: 3317 to 1372 µs), as their messages no longer go through the host
  and polls no longer empty the L2.
- One place is unchanged, still 5.4 to 6.1 times `life-sparse.m`: its step
  is its walks of its tiles on its one lane, which nothing since has
  touched.

### Shallow water on sparse tiles: the work a tile

The showcase that followed p4 (INPROGRESS, "A showcase with more work per
tile"): `benchmarks/swe/compare-swe.sh`, `swe-sparse.m` in one GPU process
against `swe-sparse.c` (OpenMP offload) and `swe-sparse.hip`, on the gfx1030
with 40 compute units (`LIBOMPTARGET_AMDGPU_CU_MASK=0-39` and
`HSA_CU_MASK=0:0-39`), 2026-11-13 at 18c6579d3f13, Firefox closed. Case 0,
1000 steps; the average step in microseconds, the median of the rounds (5,
3, 3), which were within 2% of each other, and the bookkeeping's part of it.
All three gave the same checksum in every run.

| World, tile | Active tiles, most | Mercury, GPU process | C, OpenMP | HIP |
|---|---|---|---|---|
| 2048, 32 | 472 | 280 (45) | 311 (76) | 269 (48) |
| 2048, 64 | 128 | 351 (32) | 382 (54) | 350 (37) |
| 8192, 64 | 520 | 1387 (40) | 1368 (76) | 1316 (46) |

The GPU's time a tile a step, from each step's time less its bookkeeping
in the first round's traces: a least-squares slope against the active tiles
on the 2048-cell world, and the average step at 440 to 460 tiles over 450
on the 8192-cell world, where the GPU is full.

| | Mercury | C | HIP |
|---|---|---|---|
| 2048, tiles of 32, slope | 0.73 | 0.66 | 0.64 |
| 2048, tiles of 64, slope | 3.09 | 2.93 | 2.92 |
| 8192, tiles of 64, at 450 tiles | 3.55 | 3.36 | 3.31 |

- **A tile is 4.6 times Life's work, not 20 to 50.** Life's tile of 64
  cells square is about 0.65 µs a step (p4); a shallow water tile of the
  same size is 3 to 3.5. A cell is about 0.8 ns of the GPU's time, against
  Life's 0.16: the gfx1030 runs double precision at a sixteenth of single's
  rate, and a cell's work is mostly double divisions and square roots. A
  GPU with full-rate doubles, as the gfx90a, shortens the step and so
  weakens the case for distributing it.
- **Distributing pays only on a large world.** On the 2048-cell world one
  GPU's whole step, 280 to 350 µs, is less than one place's agreement a
  step alone (200 to 450 µs at 1 place, p4). On the 8192-cell world a step
  is 1.4 ms with 520 tiles, and a place's agreement grows with its tiles
  by about 1.3 µs each (`expected`'s walk), against 3.5 µs of work: the
  places version needs that world, and a place's walks of its tiles on
  many lanes (INPROGRESS, A demo: a stencil whose active region moves,
  Open).
- **Mercury is within 5% of HIP** on every world, and ahead of C with
  OpenMP offload on the small ones. Its bookkeeping, on the process's lane
  on the GPU, is 32 to 45 µs, the host's in HIP 37 to 48 and in C 54 to 76,
  which includes OpenMP's copies to and from the device.

**Again, 2026-11-17** at df5d90f09362, the same cases, rounds and masks,
Firefox closed; the same checksums. Average step, µs (bookkeeping):

| World, tile | Mercury, GPU process | C, OpenMP | HIP |
|---|---|---|---|
| 2048, 32 | 474 (36) | 485 (76) | 446 (48) |
| 2048, 64 | 548 (22) | 559 (52) | 535 (39) |
| 8192, 64 | 2674 (36) | 2528 (70) | 2465 (48) |

All three are 1.6 to 1.9 times their times above, the GPU's work alone:
the bookkeeping is unchanged. Not the compiler: `swe-sparse.hip` built by
ROCm 7.2's own clang takes the same 2.464 ms at 8192 as ours does. Most
likely the earlier runs had the whole GPU, 80 units, though they set the
masks: HIP at 8192 takes 6.00 ms on 20 units and 2.47 on 40, so about
1.2 to 1.3 ms on 80, the earlier 1.32. An unmasked run, which would
settle it, is not safe on this GPU, which drives the display. Each time
all three programs had the same units, so the comparison holds: Mercury
stays within 4 to 8% of HIP and ahead of C on the small worlds.

**Shared memory in HIP, 2026-11-18,** after 3e0b1311408a, the 2048-cell
world with tiles of 32, the same mask, Firefox closed, five runs each, the
median of the step's kernel by HIP's events, in µs (range within 1 µs).
`SWE_KERNEL` picks `swe-sparse.hip`'s kernel. All gave the same checksum.

| Kernel | Kernel | Average step |
|---|---:|---:|
| `step`, each cell's five reads from global memory | 390 | 451 |
| `step_staged`, the tile and a cell around it in shared memory first | 387 | 449 |
| `step_faces`, each face's flux once, through shared memory | 313 | 374 |

- **Staging the tile gains nothing.** The step is bound by double
  divisions and square roots at a sixteenth of single's rate, and the
  caches already serve a cell's neighbours.
- **Sharing the faces gains 20%.** Each cell computed its four faces'
  fluxes, so every face was computed twice; once is half the HLL work, and
  20% of the kernel, as the rest (a cell's speed, the bed, the reads) stays.
- For the compiler (INPROGRESS, "Group-private arrays"): `step_faces` is
  what a Mercury program would write as an array of faces made in the
  `teams distribute` body, filled and read by two `parallel do` loops, and
  dead after it, which is the array to place in a team's local memory.

**Group-private arrays in Mercury, 2026-11-18,** after a861f123c2fb with
the change that adds them (INPROGRESS, GPU processes that run loops, (s5)),
the same world, tiles and mask, Firefox closed; `compare-swe.sh`, 3 rounds,
the median, which were within 2%. `SWE_KERNEL=2` runs `swe-sparse.m`'s
`step_faces`, whose `Faces` and `Diffs`, 58 KB a tile, are group private,
and `swe-sparse.hip`'s. All gave the same checksum. Average step, µs
(bookkeeping):

| Kernel | Mercury, GPU process | HIP |
|---|---:|---:|
| `step` | 457 (27) | 453 (51) |
| `step_faces` | 438 (29) | 380 (54) |

- **Mercury gains 4%, HIP 16%.** The launch gave each team 64256 bytes
  of local memory, the compute unit's 64 KiB less the kernel's own 1200
  bytes rounded up, as its 145 VGPRs already hold it to one team a unit;
  both arrays fit.
- **Zero-filling the arrays cost 46 µs** when the team's first wave did it
  alone, 7296 words a tile: 464 µs, against 418 with the fill skipped (an
  experiment; the program writes every element before it reads it). The
  team's threads now fill an array of a team's threads' worth of words or
  more, as a loop across them: 437 to 438 µs.
- **The rest, about 40 µs, is not yet explained.** Candidates: the three
  more loops across the team's threads a tile, each a barrier and its
  words through local memory; the arrays reached through generic pointers,
  whose loads wait on both of a wave's counters, where HIP's `__shared__`
  are `ds_read`s; and the fill's own barrier, which HIP does not have, as
  its shared memory is not initialized.

**Where the rest went, 2026-11-18,** same setup. A copy of `swe-sparse.hip`
(kept outside the tree) gave `step_faces` Mercury's ways one at a time:
the local memory reserved whole, so a block a compute unit as Mercury's
one team; the arrays through flat pointers; the zero-fill and its barrier;
`Diffs` in local memory by a loop of its own; a barrier and words through
local memory before each loop, as a team loop's start; and a persistent
grid of 39 blocks, as the process's 39 worker teams, its tiles dealt
`blockIdx.x` apart, as `Distribute` did, or taken from a counter. One
binary, two runs within 4 µs; average step, µs:

| HIP `step_faces` with | µs |
|---|---:|
| nothing (HIP's own) | 375 |
| a block a compute unit | 382 |
| and Mercury's four code differences | 397 |
| a block a unit, persistent, tiles dealt | 405 |
| and the code differences: Mercury's shape | 419 |
| a block a unit, persistent, tiles taken | 383 |
| and the code differences | 396 |

- **Dealing the tiles cost 23 µs:** 472 tiles over 39 teams is 13 for
  some and 12 for the rest, and tiles' times differ. Taken from a counter,
  the persistent grid is as fast as HIP's own launch.
- **Mercury's four code differences cost 15 µs together,** none more
  than 6 alone. Mercury's shape in HIP, 419 µs, left 19 µs of 438 to
  Mercury's code itself: the calls through `merk_team_loop`, and 248
  VGPRs in `merk_place` against `step_faces`' 108.
- **`Distribute` now takes iterations from a counter in the process's
  control block,** one at a time, as OpenMP leaves the schedule to the
  implementation without `dist_schedule`, and a distribute loop has no
  reductions whose order could change. `compare-swe.sh`, 3 rounds, the
  same checksums:

| Kernel | Mercury, dealt | Mercury, taken | HIP |
|---|---:|---:|---:|
| `step` | 457 (27) | 428 (27) | 452 (50) |
| `step_faces` | 438 (29) | 412 (28) | 376 (51) |

  Mercury's `step` is now 5% faster than HIP's, by its bookkeeping; its
  `step_faces` is 10% slower than HIP's, 36 µs, about the code
  differences and Mercury's own above.
- **`array.unsafe_noinit`, 2026-11-18,** after 267d3b96cb53 with the
  change that adds it (a Merkurius extension, `library/array.m`):
  `step_faces` makes `Faces` and `Diffs` with it, as every element is
  written before it is read. `compare-swe.sh`, 3 rounds: 390 µs (27)
  against HIP's 374 (50), from 412; the same checksum. Single runs, two
  rounds each, to find where the fill's 22 µs went:

  | `step_faces`, group-private arrays | µs |
  |---|---:|
  | `array.init`, as before | 412–413 |
  | `array.init`, elements 256-byte aligned, as large arrays' in global memory | 411–412 |
  | `array.init`, the team's hand-off kept, its stores skipped | 407 |
  | `array.unsafe_noinit` | 390–392 |

  The arrays' alignment costs nothing: their elements start on 8 bytes in
  local memory, after a 16-byte-aligned header, and `ds_write_b64` needs no
  more; aligned to 256 they took the same time, so the runtime keeps 16 and
  its 248 bytes an array. Of the fill's 22 µs, 6 are its stores; HIP's
  fill, by its threads already running, cost 2 µs (above). The rest is not
  the hand-off to the team's threads: doing both arrays' fills by one
  hand-off rather than one each (a queue in local memory, flushed before
  the arrays' first use, which merkc placed) took 411 µs against 412, and
  was not kept. Skipping the fill of local memory's arrays at points along
  its path, one at a time (experiments, not kept), two runs each:

  | `step_faces` with `array.init` | µs |
  |---|---:|
  | as it is | 412–413 |
  | skipped at `TeamMainFill`'s start: no hand-off, no stores | 401 |
  | skipped at `merk_device_bulk_fill`'s start | 400 |
  | `merk_array_new` returning after `Allocate`, no `Fill` | 397–398 |
  | `merk_array_new` never inlined (`noinline`), fill done | 413 |
  | `array.unsafe_noinit` | 390–391 |

  So the hand-off and the stores are 11 µs and `Fill`'s path to them 3 µs;
  `merk_array_new`'s own work is not 0.5 µs a call. The last 7 µs are
  between a `merk_array_new` that only allocates and `merk_array_alloc`,
  which does the same, and are not explained: not the call (an
  out-of-line `merk_array_alloc` took 390), not inlining (LTO inlines
  `merk_array_new` whole into `merk_process_loop`, whose spills it nearly
  doubles, 464 bytes a lane against 352, but `noinline` changed nothing),
  and not where the hot functions lie (all on 256 bytes).
- Not measured: an odd `HSA_CU_MASK` such as `0:0-38` on the gfx1030
  (80 compute units) runs on more units than it names, as the mask is
  taken by whole WGPs; a run of fewer teams needs fewer blocks, not a
  narrower mask.

**On gfx90a.** 2026-11-14, one die of an AMD Instinct MI250, GPU 7, all
104 compute units, the host's threads on the other socket, with the GPU
process's barriers at device scope and the device's clock right ("Barriers
between teams"); the same cases, 5 rounds, the median. All three gave the
same checksum in every run.

| World, tile | Active tiles, most | Mercury, GPU process | C, OpenMP | HIP | Mercury on gfx1030 |
|---|---|---|---|---|---|
| 2048, 32 | 472 | 196 (74) | 159 (74) | 110 (53) | 280 (45) |
| 2048, 64 | 128 | 178 (52) | 170 (56) | 130 (41) | 351 (32) |
| 8192, 64 | 520 | 457 (74) | 356 (83) | 290 (53) | 1387 (40) |

- **The large world's step is 3 times faster than on gfx1030** for
  Mercury and 4.5 for HIP, from the gfx90a's full-rate doubles. Mercury is
  now 1.6 times HIP there, where it was within 5%.
- **On the small worlds Mercury is 1.4 to 1.8 times HIP,** and its
  bookkeeping on the process's one lane, 52 to 74 µs against 32 to 45 on
  gfx1030, is as long as C's, which includes OpenMP's copies. A lane's work
  is about three times slower on gfx90a (A GPU process's blocks).
- The first run on gfx90a gave Mercury 243 to 331 µs, from the device's
  clock, which libc took to tick at 100 MHz where gfx90a's ticks at 25:
  four times too short, with the barriers then at system scope.

### Shallow water, second order

`benchmarks/swe-muscl`: `benchmarks/swe` with second-order MUSCL-Hancock
and HLLC fluxes in place of first-order HLL (its README). A cell's step
reads 13 cells and makes 5 predictions of a cell's faces. Thacker's error
is 7.6 to 13.6 times smaller than first order's at 128 to 1024 cells, and
falls 2.3 to 2.5 times when the cells halve.

`compare-swe-muscl.sh`, the gfx1030 with 40 compute units, 2026-11-18
after 3f8f8dbe60e4, Firefox closed. Case 0, 2048 cells in tiles of 32,
1000 steps, 484 tiles at most. The average step in µs, the median of 3
rounds, with the bookkeeping's part in brackets, and HIP's kernel by its
events. All three programs gave the same checksum in every run.

| Kernel | Mercury, GPU process | C, OpenMP | HIP | HIP's kernel |
|---|---:|---:|---:|---:|
| `step` | 1118 (28) | 1144 (77) | 1110 (48) | 1050 |
| `step_faces` | 1405 (28) | — | 1267 (51) | 1204 |

- **On `step`, Mercury is within 1% of HIP for the whole step, and 2.6% for
  the kernel work** (1090 against 1062 µs without bookkeeping). With first
  order the kernel work was even, and the step 4% faster than HIP's
  (Shallow water on sparse tiles). The step is 2.6 times first order's
  (428 µs), so the fixed costs of a tile weigh less.
- **`step_faces` doesn't pay here, in either program.** It computes each
  flux once, but its last loop predicts each cell's faces again for the
  bed's source, so a cell still makes 5 predictions. The predictions are
  most of the work, and the extra loops, barriers and local memory traffic
  cost more than the 2 fluxes saved a cell. Mercury's `step_faces` is 13%
  behind HIP's on kernel work (1377 against 1216 µs), as with first order.

Register budgets (INPROGRESS, Register pressure in GPU processes, step 2):
the same, 2026-11-18 after a424a2694886 with `merk_place` made by merkc,
Firefox closed, 5 rounds, by `MERKC_FLAGS=-fgpu-process-waves=<n>`. The
uncapped kernel takes 253 VGPRs, 4 waves a SIMD; 6 waves give 160, 8
give 128, with more spills.

| Kernel | Uncapped | 6 waves | 8 waves | HIP |
|---|---:|---:|---:|---:|
| `step` | 1113 (27) | 1184 (28) | 1142 (34) | 1112 (48) |
| `step_faces` | 1404 (28) | 1401 (28) | 1327 (34) | 1266 (51) |

- **`step` loses under a cap**: 6% at 6 waves and 3% at 8. Its spills
  cost more than the waves gain.
- **`step_faces` gains 5% at 8 waves**, from 11% behind HIP to 5%. Its
  barriers leave waves idle, which more waves hide.
- **The bookkeeping costs 6 µs more at 8 waves**: the runtime's own code
  is capped with the rest.
- So no cap is right for every program, and the gfx1030 has none by
  default.

No callee-saved registers in the code of GPU processes, 2026-11-18 after
754e85b354f8 with the uncommitted AMDGPU support, Firefox closed, 5
rounds, by `MERKC_FLAGS=-fgpu-process-no-callee-saved` (docs/INPROGRESS.md,
"Register pressure in GPU processes", step 4):

| Kernel | Default | No callee-saved | 8 waves | 8 waves, none saved | HIP |
|---|---:|---:|---:|---:|---:|
| `step` | 1114 (27) | 1106 (28) | 1143 (34) | 1147 (34) | 1112 (48) |
| `step_faces` | 1405 (27) | 1362 (29) | 1328 (34) | 1330 (34) | 1267 (51) |

- **`step_faces` gains 3% uncapped**, `step` under 1%.
- **Nothing at 8 waves**: the cap's 128 VGPRs bind before the saved
  registers do.

With the loops' team-uniform parameters in SGPRs (`inreg`), the same day
and machine, uncommitted on 2b5a81e2cd4a:

| Kernel | Default | No callee-saved | 8 waves | HIP |
|---|---:|---:|---:|---:|
| `step` | 1124 (28) | 1107 (28) | 1148 (34) | 1113 (48) |
| `step_faces` | 1405 (29) | 1362 (29) | 1332 (33) | 1267 (51) |

No change from without it: on the gfx1030 its fewer spills under a cap
don't show.

**On gfx90a.** 2026-11-20 at 987ff6231755, GPU 4, the same case, 5
rounds, the median; µs a step. Every program gave the same checksum.
(docs/EXPERIMENTS.md, 3 to 4.)

| Kernel | 2 waves | 3 waves | 4 waves | 2 waves, no callee-saved | 3 waves, no callee-saved | C, OpenMP | HIP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `step` | 304 | 361 | 573 | **231** | 323 | 228 | 310 |
| `step_faces` | 556 | 745 | 757 | **394** | 645 | — | 250 |

- **2 waves is best, by 19 to 88%.** Uncapped, the backend takes AGPRs
  beyond a SIMD's half of the registers, one wave a SIMD; 2 waves keep the
  half's 256 VGPRs. More waves only add spills.
- **Without callee-saved registers `step` is 24% faster and `step_faces`
  29%.** `step` then beats HIP and ties C. Every team loop of a module runs
  in one `merk_team_loop`, 63 KB in swe-muscl, whose prologue saved 50
  VGPRs to scratch and 37 SGPRs into lanes, and whose epilogue restored
  them: about 18 µs a team loop. A microbenchmark's team loops, run inside
  swe-muscl's `merk_team_loop`, took 21.1 µs a tile for 5 rounds of filling
  an array in LDS, against 2.0 alone and 2.35 without callee-saved
  registers. Both 2 waves and no callee-saved registers are gfx90a's
  defaults, chosen by the driver since 37fadfa451a3; on the gfx1030 neither
  helps (above).
- **`step_faces` is still 1.56 times HIP's.** Timed by phase on the device
  (the steady counter), before the change above:
  - At 2 waves a team's share of LDS is 31,232 bytes, so `Faces0`
    (33,800 B) goes to the GPU's malloc and free in every tile, 28 µs of a
    268 µs tile. At 1 wave it fits, but `step` loses 20%; HIP's asks for
    its faces in dynamic LDS, one block a CU.
  - The barrier after each round costs 1 to 3%. Neither registers (248
    VGPRs against HIP's 120), nor spills, nor flat addressing explains the
    rest: loop by loop the code is HIP's size, and flat addressing costs HIP
    7% when forced on it.
  - `x_diffs` is a team loop of its own, where HIP keeps the differences in
    registers.

  What is left to try is in docs/INPROGRESS.md, From the gfx90a runs.

### SERGHEI's shallow water, ported

The merkurius-serghei-swe repository ports SERGHEI's shallow-water solver
(SERGHEI-SWE, Kokkos, here with its HIP backend) to Mercury, in one GPU
process. Kernel 0 computes each face's solver twice, once for each cell;
kernel 2 computes each face once a tile, into a group-private array; kernel
3 is kernel 2 on the tiles that are wet only. Two cases at 2048²: a circular
dam break for 8 s (252 steps) and a valley flood for 600 s, where 12.6% of
the cells start wet.

**On gfx90a.** 2026-11-20 at f08750271e46 with `-fgpu-process-no-callee-saved`,
today's default, SERGHEI at 2728883; the dam break on GPU 6, 5 rounds, the
valley on GPU 2, 3 rounds, SERGHEI and the port taking turns; the median ms a
step. SERGHEI's time is its `swe.solve` timer, which leaves out its volume sum
each step and its output: its best case. (docs/EXPERIMENTS.md, 1 to 2e and 4.)

| 2048², ms a step | Dam break | vs SERGHEI | Valley | vs SERGHEI |
|---|---:|---:|---:|---:|
| SERGHEI (Kokkos, HIP), `swe.solve` | 2.594 | 1.00× | 1.992 *(no FMA)* | 1.00× |
| SERGHEI, whole run | 15.565 | | 2.972 | |
| Port, kernel 0 | **1.732** | **1.50×** | **1.094** | **1.82×** |
| Port, kernel 2, tiles of 32 | 2.839 | 0.91× | 2.012 | 0.99× |
| Port, kernel 2, tiles of 64 | 2.976 | 0.87× | | |
| Port, kernel 3, tiles of 32 | | | 1.413 | 1.41× |

- **Same results:** every run of a case ends at the same volume. On the
  valley the port takes 7270 steps and SERGHEI 7182, from a cube root that
  differs by an ulp, so the times are per step.
- **SERGHEI's default build stalls on the valley:** its time step goes to
  exactly 0 at 470.27 s, and it runs on without moving. Its build without
  FMA (`-ffp-contract=off`) finishes, so it is the baseline there. Not
  reported upstream yet.
- **SERGHEI's whole run** is 9 times kernel 0's step on the dam break and
  2.7 times on the valley: every array is managed memory
  (`Kokkos::SharedSpace`).
- **Faces-once reverses:** on the gfx1030 kernel 2 was 1.64 times faster
  than kernel 0; here kernel 0 is the port's fastest, and both tiled
  kernels lose to it (docs/INPROGRESS.md, Each shared call once a tile,
  paused).
- **Kernel 3 took 30.6 ms a step before f08750271e46.** Its cell update
  captured an 88-byte record of parameters, which merkc boxed once a tile
  to pass to the team loop; a worker team's first wave got the box from
  the GPU's malloc, onto one list by compare-and-swap, freed only when the
  process ends, about 13 million blocks a run. merkc now passes a flat
  record to a process loop a word per field (docs/INPROGRESS.md, GPU
  processes that run loops), and kernel 3 went to 1.57 ms.
- **The kernels share their code, so they move each other.** That change
  made kernel 2 with tiles of 32 10% slower on the dam break, though its
  own code hardly changed: every loop body of a module is inlined into one
  `merk_process_loop`, and the team loops into one `merk_team_loop`.
  Without callee-saved registers it came back (2.84 ms against 3.15).
- **No callee-saved registers** made the tiled kernels 3 to 10% faster and
  left kernel 0, which has no team loops, as it was.

**On several GPUs.** 2026-11-20, r11, ROCR 4–7 (two MI250s), before
46ec1d0c8074; one run each (merkurius-serghei-swe, docs/INPROGRESS.md).
The port's kernel 0 runs a strip of rows on each GPU, one GPU process each
(`serghei-swe-gpus.m`), with `MERK_GPU_PEER=1`: each step's time steps go
through strip 0 and the ghost rows to the neighbours, all as messages
between the GPUs, directly. SERGHEI runs `mpirun -np R`, a rank on each
GPU, in strips of rows the same way. ms a step:

| 2048² | GPUs | SERGHEI, `swe.solve` | of it, `swe.halo.mpi` | Port, step | Port vs SERGHEI |
|---|---:|---:|---:|---:|---:|
| Dam break | 1 | 2.536 | 0 | 1.741 | 1.46× |
| | 2 | 5.295 | 2.116 | 1.167 | 4.54× |
| | 4 | 5.670 | 2.700 | 0.867 | 6.54× |
| Valley *(SERGHEI without FMA)* | 1 | 1.947 | 0 | 1.100 | 1.77× |
| | 2 | 5.515 | 2.140 | 1.006 | 5.48× |
| | 4 | 5.759 | 2.729 | 0.844 | 6.82× |
| | 4, fixed split, tuned | | | 0.739 | 7.79× |
| | 4, rebalanced as it runs | | | **0.711** | **8.10×** |

- **The port scales; SERGHEI as built here doesn't.** On 4 GPUs the port
  is 2.0 times its one-GPU step on the dam break, and 1.55 times on the
  valley once balanced. SERGHEI's fluxes scale (1.14 to 0.38 ms), but its
  halo trade goes from 0.19 to 2.7 ms a step, and the halo pages migrate
  to the host and back each step. Two causes:
  - **SERGHEI's own design:** every array, its halo buffers among them, is
    managed memory (`Kokkos::SharedSpace`, src/define.h), and it computes
    a mass balance with MPI reductions every step, for its output. That is
    the code as published, and the convenient path in Kokkos.
  - **The setup:** r11's MPI (Ubuntu's Open MPI 4.1.2) is not ROCm-aware.

  So the 4.5 to 8 times is the published code against the port, as the
  baseline policy has it, with the setup's share not yet separated. Still
  to be measured: SERGHEI with the port's technique applied back, device
  arrays and halo buffers with a ROCm-aware MPI, as it is run on machines
  like Frontier. The port's own scaling stands either way.
- **Through the host, the port's 4 GPUs take 1.43 ms (dam break) and 1.39
  (valley),** against 0.87 and 0.84 directly: direct messages between GPUs
  are worth 1.6 times.
- **The valley's equal strips are unbalanced:** the reservoir's strip has
  three times the fluxes of the dry south's. A split fixed from measured
  times gains 1.15 times. Rebalancing as it runs
  (`serghei-swe-rebalance.m`), every 20 to 100 steps, gains 1.19 times, 4%
  more than the best fixed split, and starts from equal strips. Strip 0
  decides from each strip's fluxes and update times, which come to it as
  messages, and a boundary's rows change owner as messages between the
  GPUs: the balancing runs inside the running kernels, with no host in it.
  On the dam break, already balanced, it costs 1.5%.
- **What is left is the exchange:** 0.27 to 0.30 ms of every strip's step
  is waiting in the two rounds of small messages a step, about 13 µs of
  each process's time a message at each end (docs/INPROGRESS.md, Direct
  sends, the release at the device's scope).

### A pipeline of GPU processes

`benchmarks/pipeline`: three GPU processes on one GPU, each with a third of
its teams, passing frames of floats on in messages, against the same three
stages in one GPU process with all the teams, and against HIP's three
kernels a frame in one stream (INPROGRESS, A pipeline of processes). On the
gfx1030 with 40 compute units, 2026-11-13 at 80a26a741615 with the
benchmark, Firefox closed; 40 frames, the median of 3 rounds taking turns,
µs a frame. Rounds were within 6% of each other but one at 2^20 words (20%).
Every configuration gave one checksum in every run.

| Words | Rounds | Feedback | Pipeline | Single | HIP |
|---|---|---|---|---|---|
| 4096 | 16 | none | 612 | 72 | 12.6 |
| 4096 | 16 | 1 | 1410 | 73 | 12.6 |
| 4096 | 4096 | none | 801 | 381 | 319 |
| 4096 | 4096 | 1 | 1738 | 381 | 319 |
| 65536 | 16 | none | 6329 | 594 | 28 |
| 65536 | 256 | none | 6481 | 830 | 267 |
| 65536 | 4096 | none | 8682 | 4615 | 3911 |
| 65536 | 4096 | 1 | 21028 | 4613 | 3897 |
| 1048576 | 16 | none | 100546 | 8941 | 288 |
| 1048576 | 256 | none | 98564 | 12809 | 3844 |
| 1048576 | 4096 | none | 146610 | 73148 | 60965 |
| 1048576 | 4096 | 1 | 334364 | 73145 | 60942 |

With no work a stage (`PIPE_WORK=0`): 2^17 words, pipeline 12620, single
1125, HIP 17.5; 2^20 words, 84422, 8780 and 53.

- **The pipeline loses everywhere, by 2 to 26 times against one process.**
  Its frame's time is the middle process's: a message in, a frame made, a
  message out. A message between two GPU processes on one GPU goes through
  the host's memory, copied by the sender's one lane and again by the
  receiver's, with 32 loads in flight (Life on several places): about 200
  MB/s a hop, 40 ms for a frame of 8 MiB. Even at 4096 rounds, when a
  stage's work is 20 ms, the messages double the time.
- **Feedback with one frame in flight more than doubles it,** as the
  source waits for each frame's round trip through all three processes and
  back: the messages' latency is then all on the path, as in the stencil's
  agreement. HIP's feedback, through the stream's order, costs nothing.
- **One process is 1.2 times HIP when the work is large,** and up to 31
  times when it is small: each frame makes three arrays, and `array.init`
  fills each from the process's one lane, 2.9 ms for 8 MiB (INPROGRESS, A
  demo: a stencil whose active region moves, Open after f4), against HIP's buffers made once. With no
  work, the fills are nearly all of the single process's 8.8 ms a frame.
- **What a pipeline needs on one GPU** is what INPROGRESS's Processes as
  teams has proposed and not yet built: a send within a GPU into a queue in
  its memory (steps 5c and 5d), and a unique array that moves by its pointer
  rather than its bytes. A token between teams through device memory took
  0.2 to 0.5 µs a hop (the probe of 2026-11-09, above); a frame's
  hop would then cost about that, and the pipeline would approach the
  single process. Between GPUs, a frame would cost a peer copy.

**With the queue in the GPU's memory.** 2026-11-13 at 5ba30fd311b8, where a
message between GPU processes on one GPU goes into the receiver's queue in
the GPU's memory with no call of the host (INPROGRESS, Messages between GPU
processes on one GPU, step 1). Same machine, settings and sweep, Firefox
closed; rounds within 8% of each other. Every configuration gave one
checksum in every run, the same as before.

| Words | Rounds | Feedback | Pipeline | Before | Single | HIP |
|---|---|---|---|---|---|---|
| 4096 | 16 | none | 87 | 612 | 69 | 12.6 |
| 4096 | 16 | 1 | 222 | 1410 | 70 | 12.7 |
| 4096 | 256 | none | 97 | | 88 | 29.9 |
| 4096 | 4096 | none | 357 | 801 | 379 | 319 |
| 4096 | 4096 | 1 | 533 | 1738 | 379 | 319 |
| 65536 | 16 | none | 907 | 6329 | 567 | 28 |
| 65536 | 256 | none | 1055 | 6481 | 807 | 267 |
| 65536 | 4096 | none | 5030 | 8682 | 4590 | 3906 |
| 65536 | 4096 | 1 | 8115 | 21028 | 4592 | 3898 |
| 1048576 | 16 | none | 16003 | 100546 | 8593 | 288 |
| 1048576 | 256 | none | 20255 | 98564 | 12395 | 3844 |
| 1048576 | 4096 | none | 84750 | 146610 | 72796 | 61004 |
| 1048576 | 4096 | 1 | 133910 | 334364 | 72768 | 61045 |

- **The pipeline is 1.7 to 7 times faster than before,** and within 1.1 to
  1.9 times of one process without feedback; at 4096 words and 4096 rounds
  it is faster than one process (357 against 379 µs), its first win.
- **What is left is the copies.** An array still travels as a copy into a
  detached block, made by the sender's one lane, so a frame of 8 MiB costs
  milliseconds a hop (16 ms against the single process's 8.6 at 2^20 words
  and 16 rounds). Moving the array at its last use, by its pointer
  (step 2), takes that away; copies that remain, and `array.init`, then
  need many lanes (step 3).
- **Feedback with one frame in flight** lets no stage overlap another, and
  each stage has a third of the GPU's teams, so the pipeline can be up to
  three times one process there, plus the hops: 1.4 to 1.8 times at 4096
  rounds, 3 to 4 at little work, where the copies count; before, 4.6 to 19
  times.

**With arrays moved at their last use.** 2026-11-13 at df3b04728e91, where a
send that is its arrays' last use gives their blocks to the receiver
rather than copying them (merk.foreign_call's `moves`; INPROGRESS,
Messages between GPU processes on one GPU, step 2). Same machine, settings
and sweep, Firefox closed. Rounds were within 6% of each other, but for
the shortest frames, of 4096 words and little work (pipeline 10%, HIP up
to 35% of 13 µs). Every configuration gave one checksum in every run.

| Words | Rounds | Feedback | Pipeline | Copied | Single | HIP |
|---|---|---|---|---|---|---|
| 4096 | 16 | none | 45 | 87 | 68 | 13.0 |
| 4096 | 16 | 1 | 145 | 222 | 70 | 12.6 |
| 4096 | 256 | none | 56 | 97 | 87 | 30.3 |
| 4096 | 4096 | none | 334 | 357 | 379 | 319 |
| 4096 | 4096 | 1 | 456 | 533 | 380 | 319 |
| 65536 | 16 | none | 259 | 907 | 573 | 28 |
| 65536 | 16 | 1 | 654 | 1861 | 572 | 28 |
| 65536 | 256 | none | 442 | 1055 | 806 | 267 |
| 65536 | 4096 | none | 4848 | 5030 | 4590 | 3896 |
| 65536 | 4096 | 1 | 6840 | 8115 | 4592 | 3908 |
| 1048576 | 16 | none | 3705 | 16003 | 8595 | 285 |
| 1048576 | 16 | 1 | 8757 | 35116 | 8558 | 288 |
| 1048576 | 256 | none | 6431 | 20255 | 12429 | 3847 |
| 1048576 | 4096 | none | 75413 | 84750 | 72900 | 61062 |
| 1048576 | 4096 | 1 | 106085 | 133910 | 72948 | 61055 |

- **The pipeline now beats one process** when a stage's work is small or
  middling, by up to 2.3 times (259 against 573 µs at 2^16 words and 16
  rounds; 3.7 against 8.6 ms at 2^20): its three stages overlap, and a
  frame's hop costs about a queue's slot. Moving made it 1.9 to 4.3 times
  faster than copying at little work. At 4096 rounds, when the work fills
  the GPU either way, it is within 6% of one process.
- **Against HIP** it is 1.2 times at much work and 1.7 times at 256 rounds,
  but still 3 to 13 times at little: each stage makes its frame's new array
  with `array.init`, which fills it from the process's one lane, as the
  single process's three fills are most of its time (step 3).
- **Feedback with one frame in flight** costs 1.0 to 2.1 times one process,
  against 1.4 to 4.1 with copies: what is left is the stages run one after
  another, each on a third of the teams.

**With worker teams filling and copying.** 2026-11-14 at ad7d8f8a653c, where
a GPU process with worker teams has them do its fills and copies of 64 KiB
and more (INPROGRESS, Messages between GPU processes on one GPU, step 3).
Same machine, settings and sweep, Firefox closed. Rounds were within 6% of
each other but for five, by 11 to 25%: the shortest frames, the pipeline
at 2^20 words and 16 rounds (16%), and one round of the single process at
2^20 words and 4096 rounds (25%), which the median leaves out. Every
configuration gave one checksum in every run.

| Words | Rounds | Feedback | Pipeline | Moved | Single | Single before | HIP |
|---|---|---|---|---|---|---|---|
| 4096 | 16 | none | 46 | 45 | 69 | 68 | 12.5 |
| 4096 | 4096 | none | 333 | 334 | 380 | 379 | 319 |
| 65536 | 16 | none | 73 | 259 | 67 | 573 | 28 |
| 65536 | 16 | 1 | 159 | 654 | 67 | 572 | 28 |
| 65536 | 256 | none | 319 | 442 | 308 | 806 | 268 |
| 65536 | 4096 | none | 4579 | 4848 | 4089 | 4590 | 3899 |
| 65536 | 4096 | 1 | 6341 | 6840 | 4091 | 4592 | 3904 |
| 1048576 | 16 | none | 687 | 3705 | 453 | 8595 | 289 |
| 1048576 | 16 | 1 | 798 | 8757 | 453 | 8558 | 287 |
| 1048576 | 256 | none | 4733 | 6431 | 4238 | 12429 | 3843 |
| 1048576 | 4096 | none | 70699 | 75413 | 64783 | 72900 | 61278 |
| 1048576 | 4096 | 1 | 98052 | 106085 | 64675 | 72948 | 61181 |

- **One process gained most,** up to 19 times at 2^20 words and 16 rounds
  (8.6 ms to 453 µs): its three array.inits a frame were nearly all of its
  time. From 2^16 words it is now 1.05 to 1.15 times HIP at 256 rounds and
  more, and 1.6 to 2.4 times at 16, where a frame's few µs of work leave the barriers
  and the process's own steps in view.
- **The pipeline gained up to 5.4 times,** 11 with feedback, but no longer beats one
  process from 2^16 words up: 1.04 to 1.5 times it without feedback. Not
  yet found why; a likely part is that each stage fills its frame on a
  third of the teams, so a stage's fill is no shorter than the single
  process's, while its barriers and hops are its own. At 4096 words, below the fills' 64 KiB,
  it still beats one process (46 against 69 µs).
- **Against HIP** the pipeline is 1.04 to 1.23 times at 256 rounds and more,
  and 2.4 times at 2^20 words and 16 rounds, against 13 before.

**Why the pipeline trails one process.** 2026-11-14 at bafae0ac2eee, a copy
of `pipeline.m` with each process timing its steps by the device's clock
(kept in `$CLAUDE_JOB_DIR`, not in the tree), 40 frames, µs a frame, one run
each.

| 2^20 words, 16 rounds | Wait, receive | array.init | Loops | Send or checksum | Total |
|---|---|---|---|---|---|
| Source (make) | 1 | 83 | 235 | 41 | 360 |
| Middle (stage) | 15 | 46 | 444 | 22 | 527 |
| Sink (stage, then checksum) | 15 | 27 | 312 | 212 | 566 |
| One process, all teams | 1 | 50 | 324 | 85 | 452 |
| One process, a third of the teams | 1 | 58 | 565 | 105 | 727 |

At 2^16 words (200 frames, 63 µs a frame) each process's send took 16 to
21 µs, its receive about 12, its array.init 10 to 13, and its loop 14 to
22.

- **The work is bound by memory, so splitting the GPU adds no throughput.**
  One process on a third of the teams alone runs its loops 1.7 times
  slower than on all of them, not 3 times. When the three run at once,
  each stage's loop is 2.4 times slower again (the middle's stage 444 µs,
  against 188 for one stage on a third of the teams alone). The three
  processes' loops together, 1202 µs of their time a frame, are about 400
  µs of the GPU's, the same as one process's 409. Overlap paid while a
  stage's time was its lane's fills, which waited on latency; it does not
  pay for loops that wait on memory.
- **The stages are not even.** The sink runs a stage and the checksum,
  523 µs of loops a frame, the source only `make`, 235, with the same
  share of the teams. The pipeline goes at its slowest process's pace, 566
  µs, the average being 484.

- **Each hop costs 25 to 35 µs** of fixed work, which matters at small
  frames. Not yet timed inside; likely most of it is blocks: a moving send
  makes two small ones (the message's envelope and its copied cell) and
  frees the sent cell, and the receiver later frees three, each through
  libc's allocator on the GPU, which took 3 to 4 µs a block (A GPU
  process's blocks, above).
- **What follows.** On one GPU a pipeline of stages bound by memory can at
  best match one process; it wins between GPUs, where each stage has its
  own GPU's memory, which is the goal. On one GPU, teams shared by the
  stages' work rather than evenly, and a message with fewer blocks, or a
  process's own list of free small blocks, would take it nearer one
  process.

**On gfx90a.** 2026-11-14, one die of an AMD Instinct MI250, GPU 4, all
104 compute units, the host's threads on the other socket, with the
barrier between a GPU process and its worker teams at device scope and the
device's clock right ("Barriers between teams"); the same sweep, 40
frames, the median of 3 rounds, µs a frame, beside gfx1030's last table.
Every configuration gave one checksum in every run. The rows of 4096 words
are from a later run, the same way, where the worker teams fill and copy
from 2 KiB on gfx9 rather than 64 KiB (INPROGRESS, Messages between GPU
processes on one GPU, step 3); before it, they were 260 and 269, 544 and
270, and 309 and 404 µs, pipeline and single.

| Words | Rounds | Feedback | Pipeline | Single | HIP | gfx1030 pipeline | gfx1030 single |
|---|---|---|---|---|---|---|---|
| 4096 | 16 | none | 126 | 99 | 9.1 | 46 | 69 |
| 4096 | 16 | 1 | 357 | 101 | 9.2 | | |
| 4096 | 4096 | none | 173 | 237 | 114 | 333 | 380 |
| 65536 | 16 | none | 158 | 127 | 9.8 | 73 | 67 |
| 65536 | 16 | 1 | 371 | 127 | 9.9 | 159 | 67 |
| 65536 | 256 | none | 174 | 144 | 23.6 | 319 | 308 |
| 65536 | 4096 | none | 383 | 419 | 245 | 4579 | 4089 |
| 65536 | 4096 | 1 | 789 | 421 | 245 | 6341 | 4091 |
| 1048576 | 16 | none | 277 | 193 | 40.9 | 687 | 453 |
| 1048576 | 16 | 1 | 583 | 194 | 40.8 | 798 | 453 |
| 1048576 | 256 | none | 423 | 407 | 195 | 4733 | 4238 |
| 1048576 | 4096 | none | 4282 | 3995 | 2835 | 70699 | 64783 |
| 1048576 | 4096 | 1 | 6673 | 3995 | 2835 | 98052 | 64675 |

- **Where the work is large, gfx90a is 10 to 16 times gfx1030,** and one
  process 1.4 times HIP at 2^20 words and 4096 rounds, against 1.06 on
  gfx1030.
- **Small frames have a floor of 100 to 280 µs a frame,** against HIP's 9
  to 41, and at 4096 and 65536 words 1.4 to 2.7 times gfx1030's: one process's frame makes three
  arrays and runs four loops, and what its lane does between them, and
  each crossing of the barrier with all its worker teams, cost more here
  (A GPU process's blocks). At 4096 words the lane filled the arrays
  itself, below the bulk fills' 64 KiB, until they went from 2 KiB on
  gfx9: one process 269 to 99 µs, the pipeline 260 to 126.
- **Before the barrier went to device scope,** each frame took 8 to 16 ms
  without feedback, whatever its size and work: every crossing of the barrier by a GPU
  process and its hundreds of worker teams wrote back and invalidated the
  L2. The first run on gfx90a reported 2 to 4 ms, from the device's clock,
  which libc took to tick at 100 MHz where gfx90a's ticks at 25.

### Record fills of a GPU process

2026-11-16, at 4b52c14a590b with this change, on the gfx1030 with
LIBOMPTARGET_AMDGPU_CU_MASK=0-39 (40 units, 39 worker teams): the Monte Carlo
transport port's place (merkurius-mc, mc-transport/bench/e11.m) on P1 with
16^3 cells and 40,960 particles, one cycle. Each pass of the cycle makes its
extras vault, array.init of 4N particles of 15 words. The lane filled it
record by record (array.cpp, FillBytes), at some tens of MB/s:

| | the cycle's 50 passes | their loops | the rest |
|---|---|---|---|
| record by record | 1.511 s | 0.163 s | 1.348 s |
| by the worker teams (Bulk) | 0.169 s | 0.164 s | 0.005 s |

The figure of merit, segments a second of tracking, over two cycles, rose from
1.8e6 to 2.0e7. The loops alone ran at about 2.1e7 throughout: the place
was slow only in its fills. Every count was qs-cpu's in both.

### Flat unions in a GPU process

2026-11-16, on the gfx1030 with LIBOMPTARGET_AMDGPU_CU_MASK=0-39, the Monte
Carlo transport port's place on P1 with 16^3 cells and 40,960 particles, two
cycles, built from merkurius-mc's sources with no change to them. Each
segment that reaches a facet calls `qs_mesh.crossing`, which returns
`transit(Cell, Facet)`, `escape_crossing` or `reflect_crossing`, in another
module from its caller.

| crossing | segments a second of tracking |
|---|---|
| a cell, an arena block made and freed at each segment | 6.36e6 |
| a flat union, by value | 2.02e7 |

The same as a version of the port that returned the cell and facet as two
integers instead (2.03e7), and every count was the same in all three.

### Monte Carlo transport against Quicksilver

2026-11-20 at 987ff6231755, on gfx90a, GPU 4: the place of merkurius-mc's
port (`bench/e11.sh`, E1.1) against LLNL's Quicksilver at eb68bb8 with the P4
patch, built for gfx90a with HIP (`qs-hip`, run with `HSA_XNACK=1`). P1
(CTS2), 10 particles a cell, one rank, 10 cycles; segments a second of
tracking, one run each. (docs/EXPERIMENTS.md, 5.)

| E1.1 | 16³ | 32³ |
|---|---:|---:|
| The place, a Mercury GPU process | 1.457e7 | 3.491e7 |
| Quicksilver, HIP | 1.262e6 | 3.701e6 |
| **Place / Quicksilver** | **11.6×** | **9.4×** |

- **About 10 times Quicksilver's HIP build,** against 4.77 times on the
  gfx1030. Quicksilver's checks all pass: absorption, fission and scatter
  ratios, no particles lost, and homogeneous fluence.
- **Without callee-saved registers, now gfx90a's default, the place was 2
  to 3% slower** (1.435e7 and 3.417e7, against 1.462e7 and 3.516e7 in a
  run the same morning), within what one run each can tell: its tracking
  runs in the process itself, not in team loops. Not rerun with the
  default.

### GPU processes' stacks

2026-11-13, at bddf7bd56f9a with the change that marks a GPU process's code
`"amdgpu-single-lane"` (calling convention, "A GPU process's code runs on one
lane"): the private segment of `merk_place`, the stack a lane that the
runtime checks a GPU process's stack against, from the image's assembly at
-O2 for gfx1030, with the attribute and with it stripped from the image's
bitcode before the link. Scratch accesses are those of the whole image.

| Program | Without | With | Scratch accesses, without → with |
|---|---|---|---|
| `life-places.m`, loops in the image (`-fopenmp`) | 1968 | 1376 | 2655 → 1965 |
| `life-places.m`, sequential | 1872 | 1296 | 2209 → 1672 |
| `work_stealing.m` | 1152 | 912 | 1244 → 1278 |

In `life-places.m`'s directory agreement, `agree`, its own frame went from
752 to 448 bytes and the place's, `merk_process_place`, from 560 to 320. What
was left of `agree`'s frame was mostly the 78 callee-saved vector registers
it saved (it used 220), many holding constants made once at the entry and
kept across its 51 calls rather than made again where used, and its
arguments past those that registers carry. The work-stealing example's
scratch accesses did not fall: its frames shrank, but it saves more
registers. The step times are still to be taken.

The constants were MachineLICM's: it hoisted each `v_mov_b32` of a constant
out of the loops of `agree`, which make calls, so the constant lived across
them in a callee-saved vector register. AMDGPU's `SIInstrInfo::shouldHoist`
now leaves a vector register's value that is as cheap as a move, and
rematerializable, in a loop that makes calls, where it costs an instruction
an iteration (`test/CodeGen/AMDGPU/machine-licm-vgpr-call-loop.ll`); a loop
without calls still has it hoisted. With it, `merk_place` went from 1376 to
1056 bytes a lane in `life-places.m` with the loops in the image, and
`agree`'s frame from 448 to 240, its vector registers from 220 to 118: the
same as turning MachineLICM off altogether. Of AMDGPU's lit tests, three
changed, each to the constant made in the loop and fewer saved registers.
A change to send upstream.

The device runtime's functions that only a process's code calls were not
marked, as merkc marks only its own; the pass now infers the attribute for
them, which took `merk_place` from 1056 to 912 bytes a lane: `CopyTyped`'s
frame went from 208 to 96 bytes and `merk_device_send_term`'s from 112 to
96.

The deepest call then ended in an error's report: the device built an
error's text in a buffer of 160 characters on the stack (`Text`), 176 bytes
a lane of `OutOfDeviceMemory`'s frame, which every process's stack had to
leave room for, though the report ends the program. The device now sends a
constant format, up to six numbers in the RPC buffer's words, and a detail,
and the host puts the numbers at the format's `%d` and the detail at its
`%s` (`runtime/device/device.cpp`, `FailWith`; `runtime/offload.cpp`,
`Format`). With all three changes, 2026-11-13 at the commit before this one
and the change:

| Program | `"amdgpu-single-lane"` | And the three |
|---|---|---|
| `life-places.m`, loops in the image (`-fopenmp`) | 1376 | 784 |
| `life-places.m`, sequential | 1296 | 784 |
| `work_stealing.m` | 912 | 496 |

The step times hardly moved. 2026-11-13 at 391751dc676f, Firefox closed,
`LIBOMPTARGET_AMDGPU_CU_MASK=0-39`, the default world of "Life on several
places", the average step in microseconds, the median of 6 runs in two
rounds, interleaved: the build as it is, against the same build with
`"amdgpu-single-lane"` stripped from the image's bitcode, which turns off
the reads and the inference but keeps the other two changes (1552 bytes a
lane, so run with `MERK_GPU_PROCESS_STACK_BYTES=2304`).

| Places | Stripped | As built |
|---|---|---|
| 1 | 228 | 215 |
| 2 | 448 | 459 |
| 4 | 713 | 702 |

The rounds differed by up to 4% (2 places, stripped: 437 in the first,
456 in the second), so only 1 place's 6% is clearly real; a place's step is
mostly copies of messages over PCIe, RPCs and waiting for the other places
("Life on several places"), which the registers do not change. Leaving a
loaded value that is only stored in a vector register, so that a copy does
not read each word into a scalar register and move it back, changed nothing
(2 places: 461) and grew the stack to 848 bytes; not kept. The change is
for the stack, which every wave of a GPU process's kernel reserves.

### Heap pointers in an address space of their own

Measured on 2026-11-08, commit 559bb24685ad against 5df05bc20023, the commit
before the change, and 38f0d96813d1 between them. nrev of 400 elements, 30000
rounds, about 2.4 billion cells, at `-O2` on one pinned core; user time in seconds,
median of 5 runs.

| | Before | Terms in address space 1 | Words too |
| --- | --- | --- | --- |
| Monomorphic | 4.05 | 4.01 | 3.97 |
| Polymorphic | 4.01 | 3.97 | 4.00 |

The spread of the runs of one build, about 0.2 s, is larger than any difference, so
the change costs nothing here. User time only: until the collector, a process
never reuses its heap, so the run takes 37 GB and spends a further 15 s in the
kernel, which hides the code.

A hole as the cell's pointer and an offset, measured the same way on 2026-11-08
against 559bb24685ad, with the change not yet committed: 4.00 s against 4.00 s
monomorphic, and 4.01 s against 4.02 s polymorphic. The extra argument costs nothing
here.

The `deopt` bundles of what is live at each safepoint, still unused and taken off
before code generation, measured the same way on 2026-11-08, commit 0de549515905
against 4a8a4296f7f2: 3.99 s against 4.06 s monomorphic, and 4.02 s against 3.99 s
polymorphic. Within the spread of the runs. nrev has little for an optimizer to
inline or remove, so this says little about code that does.

Statepoints and stack maps, measured the same way on 2026-11-08, commit 91cf88a7b539
against 0de549515905: 4.00 s against 3.90 s monomorphic, and 3.97 s against 4.03 s
polymorphic. Within the spread of the runs, with the differences in both directions.
nrev's work is in append, whose loop has safepoints only on allocation's slow path, so
this says little about code with many calls and live values across them. The program's
text grew from 150 KB to 164 KB, library included, with 94 KB of stack maps.

Every root's type and `type_info`s in the bundles, measured on 2026-11-08, commit
7c4ca12cb257 against 91cf88a7b539, nine runs of each on one core. These are medians
of elapsed time, kernel included, so they are not comparable with the user times above:
18.635 s against 18.606 s monomorphic, and 18.607 s against 18.566 s polymorphic.
The monomorphic program's text grew from 298 KB to 318 KB, and its stack maps from
94 KB to 107 KB, with 0.6 KB of root table. nrev has few live values at its safepoints,
so as before this says little about code with many calls.

### UTS on one GPU

2026-11-18, the unbalanced tree search of the merkurius-uts repository on
the gfx1030 at 40 of its 80 compute units, quiet machine, `bench/gpu1.sh`,
five runs, median million nodes a second. S4 is the Merkurius place: each
round two loops under `distribute parallel do`, one counting each node's
children with an atomic capture, one pushing the children, a SHA-1 each.
S2 is the HIP baseline, the same two kernels with a readback between. S1 is
the reference `uts-omp` on 48 host threads. Each change below took S4 from
the row before; the HIP and host numbers did not change.

| Change, llvm-project commit | T1L, best K | T1L, K = 65536 | T3L | G2 |
|---|---:|---:|---:|---:|
| Before, `2052307d5f1c` | 831 | 628 | 288 | 753 |
| A wave's atomic updates of one element made one, `5c3181eb39cf` | 1058 *(probe)* | | | |
| The SHA-1 inlined, then `schedule(dynamic)` on the push loop | 1406 | 961 | 286 | 962 |
| The team's size a constant in `merk_place`'s code, after `350493a307f8` | **1397** *(K = 256K)* | | **351** | **1110** |
| S2, HIP | 1457 | 708 | 148 | 614 |
| S1, host, 48 threads | 225 | | 254 | 243 |

- The atomic capture was a generic pointer, and the loop's values came
  through memory, so each lane did its own atomic add on the one counter:
  the counting loop took twice HIP's time (44 ms against 22 ms of a T1L run
  at K = 1M, timed with probes in a copy of both programs).
- The SHA-1 was called, not inlined, as its other caller made it too big to
  inline into both. On AMDGPU a call waits for the stores before it
  (`s_waitcnt vmcnt(0)`), so each child's stores could not overlap the next
  one's hash: 10 ms of the push loop's 68. UTS's `compress` now has
  `pragma inline`, as the HIP baseline's is `inline`.
- The barrier after each round made a team wait for its slowest wave: a
  node has from none to many children. `schedule(dynamic)` (Loops, GPU
  processes that run loops, docs/INPROGRESS.md (s3)) has none: 7.5 ms of
  the push loop's 59, and a little more on the other trees.
- The runtime's code in `merk_place` read the team's size with
  `__gpu_num_threads_x()`. That loads the dispatch's sizes from the
  kernel's implicit arguments, which the plugin keeps in host memory, so
  each read crossed the bus. Timed with clock reads in the kernel on T3L,
  one such read made the reduction of a loop across a team take 3.4 µs, of
  which the read was 2.5 µs; the team's size is fixed (`kPlaceTeamThreads`),
  so the code now uses the constant. T3L gained 23% and G2 16%, against
  S2r (merkurius-uts K6, every round in one HIP kernel) 0.65 and 0.92 times
  from 0.53 and 0.80. Before the change, the other T3L costs a round, in
  µs: a reducing loop's body 3.5, the store of its team's result and the
  count 0.5, the last team's combine of all teams 1.6, and the wait at the
  barrier after each loop 3.5 to 4 for the slowest team.

S4 is now 3.5% behind S2 on T1L, 1.6 times it on G2 and 1.9 times on the
narrow T3L, where S2's readback each round dominates. Against the host's
48 threads, S4 is 6.2 times on T1L, 4.0 on G2 and 1.1 on T3L.

**On gfx90a.** 2026-11-20 at 987ff6231755, merkurius-uts at 99ecaef, all 104
compute units of GPU 4, five runs, median million nodes a second; every
tree's size matches the reference's. S2r is resident HIP, every round in one
kernel. Before no callee-saved registers became gfx90a's default; not rerun
with it. (docs/EXPERIMENTS.md, 6.)

| Tree, K | S4, place | S2, HIP | S2r, resident HIP | S4 / S2 | S4 / S2r |
|---|---:|---:|---:|---:|---:|
| T1L, 65536 | 505 | 452 | 572 | 1.12 | 0.88 |
| T1L, 262144 | 1166 | 1068 | 1348 | 1.09 | 0.86 |
| T1L, 1048576 | 1594 | 1555 | 1778 | 1.03 | 0.90 |
| T3L, 262144 | 131 | 109 | 194 | 1.20 | 0.68 |
| G2, 262144 | 443 | 370 | 520 | 1.20 | 0.85 |

- **The place beats the HIP baseline everywhere,** by 3 to 22%, and loses
  to resident HIP everywhere, by 10 to 33%. T3L doesn't change with K;
  G2 is 10% slower at K = 65536 (400).
- **Against resident HIP, about as on the gfx1030,** which ran on half the
  card after the team size's change: T3L 0.67 against 0.65 there, G2 0.85
  against 0.92. (EXPERIMENTS.md compares with the gfx1030's figures from
  before that change, 0.53 and 0.80.)
- **T3L, the deep binomial tree with little work a round,** stays the
  place's worst case.

### The collector

Measured 2026-11-08 at commit d1d4d913b2f8, -O2, one process pinned to one core
of an otherwise idle machine, five runs each, median seconds. "No collection" is
the same program linked with a runtime whose threshold is never reached, so its
chunks are only freed at the end.

| Program | Collecting | Peak | No collection | Peak |
| --- | --- | --- | --- | --- |
| nrev, monomorphic | 3.01 | 6 MB | 18.84 | 36.9 GB |
| nrev, polymorphic | 3.03 | 5 MB | 18.81 | 36.9 GB |
| Garbage under 300,000 frames | 16.25 | 41 MB | 4.58 | 8.4 GB |
| Garbage with a live list of 128 MB | 18.72 | 499 MB | 9.34 | 17.5 GB |

The spread between runs was under 1%.

- **nrev is six times faster collecting.** Almost nothing survives, so a
  collection costs little, and reusing a few MB avoids the page faults of touching
  37 GB of new memory. The polymorphic program costs the same.
- **A deep stack is the worst case: 3.5 times slower.** A collection each 4 MB
  walks all 300,000 frames, whatever survives. A stack watermark, which skips
  frames that have not run since the last collection, needs generations: here
  every collection moves every live object, so every frame must be updated.
  The threshold below pays for the walk instead.
- **A large live heap costs twice the time.** Each collection copies what is
  live. Generations are what would remove this, so they stay deferred until a
  program that matters looks like this one.
- Comparing with no collection flatters neither side simply: its page faults
  are part of its time, so the collector's own cost is more than the difference
  in the last two rows shows.

With the next collection due only after allocating four times the bytes of
stack just walked, as well as 4 MB and twice what is live (2026-11-09, at commit
b4d7d9366528, same method):

| Program | Collecting | Peak | Before the change | Peak |
| --- | --- | --- | --- | --- |
| nrev, monomorphic | 3.01 | 6 MB | 3.01 | 6 MB |
| nrev, polymorphic | 3.03 | 6 MB | 3.03 | 5 MB |
| Garbage under 300,000 frames | 3.47 | 96 MB | 16.25 | 41 MB |
| Garbage with a live list of 128 MB | 18.69 | 499 MB | 18.72 | 499 MB |

The deep stack now runs faster than with no collection (4.58), for 55 MB more
at its peak, and the others do not change. The factor of 4 is a round number, not
tuned. Frames whose size the stack map does not give are not counted.

**Cheaper copying** (2026-11-22, uncommitted on commit a7f4e9f8b568, same
method; docs/INPROGRESS.md, "Copying made cheaper"). A cell whose other
fields hold no pointers is copied along its last field in a loop, a cell
of two words is copied inline, the chunk lookup tries the last chunk first,
and freed chunks are reused instead of going back to the system. The first
three programs are `benchmarks/gc`, written again from the descriptions
above, since those programs were not kept, so their times are not
comparable with the tables above.

| Program | Before | Peak | After | Peak |
| --- | --- | --- | --- | --- |
| nrev, 3001 × 500 | 3.76 | 7 MB | 2.94 | 7 MB |
| Garbage under 300,000 frames | 1.98 | 64 MB | 1.94 | 64 MB |
| Garbage with a live list of 128 MB | 15.93 | 512 MB | 4.10 | 512 MB |
| `open-holes`, ground (`ground-holes.m`), 10^6 × 200 | 2.78 | 52 MB | 0.79 | 65 MB |
| `open-holes`, through holes, 10^6 × 200 | 1.96 | 95 MB | 1.37 | 97 MB |
| `open-unify`, 10^5 × 100 | 0.36 | 27 MB | 0.28 | 24 MB |

- **A live list is copied four times faster.** About 96 instructions a cell
  remain, against 510, in a loop with no calls.
- **Page faults were most of what was left.** glibc mapped each 1 MB chunk
  on its own, or gave the top of its heap back when a collection freed the
  chunks there, so the next chunks were faulted in again: 400,000 faults
  and 0.6 s of system time in `ground-holes`, then 16,000 and 0.02 s once
  `main` set malloc's thresholds. Spare chunks then save the open program
  12% more, for 12 MB more peak in the ground one.
- The deep stack does not change: its collections walk frames, not cells.

### Open terms built through holes

Measured 2026-11-22, -O2, pinned to one core of the machine above, five runs
each, median seconds (`benchmarks/open-holes`). A list of 100,000 ints is built
front to back through a hole bound at every step and summed as an open term,
100 times: 10 million elements. Every binding is trailed, since the round's
condition is live, and one heap chunk holds the run, so its page faults, about
0.13 s, are in the elapsed time.

| Compiler | Elapsed | User | ns per element, user |
| --- | --- | --- | --- |
| Step 4(c), commit fd63a79895be | 0.78 | 0.65 | 65 |
| Step 4(d) part 1, uncommitted on fd63a79895be | 0.28 | 0.15 | 15 |
| Step 4(d) part 2, uncommitted on 6f258218e85f | 0.19 | 0.07 | 7 |
| Step 4(d) part 3, uncommitted on da37055728d7 | 0.17 | 0.055 | 5.5 |

The spread between runs was under 5%.

- **Most of the old time was not the term's.** Each procedure entry asked the
  runtime for open(int)'s `type_info`, under a lock, to describe its roots:
  46% of the instructions. A ground T's is static now.
- **`to_open` and `from_open` of an int went through the generic walkers**,
  27% of the instructions; a box and an unbox are inline now. Deref, bind and
  new variables are inline too, each with the runtime as its slow path.
- **Part 1 left trail marks** at `build`'s `I > N`, an if-then-else with no
  open variable in its condition, about 40% of the instructions that remained.
  Part 2 takes marks only around goals that may bind an older variable, and
  inline: 130 instructions an element are left, against 1057 at step 4(c).
  At 0.07 s the user time is near what one run can resolve; the elapsed time
  is mostly the chunk's page faults.
- Part 3's deref is loop-free, without the stack-limit check that the loop's
  back edge had: 110 instructions an element.
- E5's C model took 11 ns an element for the same shape with every binding
  trailed, on another machine and for 10^6 elements; step 7 compares the two
  properly.

**Against E5's C model** (Language extensions, "Open terms as built"). Measured 2026-11-22 on commit
71e9b0c1d70e, -O2, pinned to one core of the machine above, five runs each,
median seconds (`benchmarks/open-holes/compare-c.sh`). E5's size: a list of
1,000,000 ints built and summed 200 times, 2 × 10^8 elements. E5's program
was not kept, so its rows were rebuilt from its description
(`experiments/open-holes`), compiled by the build's clang at `-O2
-march=native`. The model's arena is reset each round; the compiled programs
run on a heap that the collector copies as it fills. "No collection" gives
the run one heap chunk of 4 GB, whose page faults are system time.

| Program | Elapsed | User | No collection, user | ns per element, user |
| --- | --- | --- | --- | --- |
| Model, ground, back to front | 0.293 | | | 1.5 |
| Model, ground, front to back by destination passing | 0.315 | | | 1.6 |
| Model, through holes | 0.739 | | | 3.7 |
| Model, through holes, trailed | 0.847 | | | 4.2 |
| Merkurius, ground, front to back (`ground-holes.m`) | 2.78 | 2.71 | 0.44 | 13.6, 2.2 without collection |
| Merkurius, through holes, trailed (`open-holes.m`) | 1.98 | 1.77 | 1.16 | 8.9, 5.8 without collection |
| The same, ground, after cheaper copying (The collector) | 0.79 | 0.76 | | 3.8 |
| The same, through holes, after cheaper copying | 1.37 | 1.34 | | 6.7 |

- **The code is where E5 put it.** Without collections, the open program
  takes 1.37 times the trailed model and the ground program 1.40 times the
  ground model. Building through holes costs 2.6 times the ground build in
  both, against E5's 2.3. The open program's code is 108 instructions an
  element (callgrind), the deref, bind, box and trail inline.
- **The collector is most of the time,** and more for the ground list than
  the open one: 2.27 of the ground program's 2.71 seconds, and 0.61 of the
  open program's 1.77. Each collection copies the list still being built.
  For the ground list, callgrind counts about 510 instructions a copied cell
  (10 rounds: 18 collections, 4.76 million cells). Each cell has a binary
  search of the chunks, a `memcpy` call, a mark, and a push and a pop of
  its fields with a kept environment, and each field is resolved against
  its type again. That is the ground collector's cost, not open types'.
- **After cheaper copying** (The collector, the last two rows), with
  collections the ground program takes 2.4 times the model's front-to-back
  build, and the open one 1.6 times the trailed model. The collector's
  share is 0.32 and 0.18 seconds.

### Unification of open terms

Measured 2026-11-22, -O2, pinned to one core of the machine above, five runs
each, median seconds (`benchmarks/open-unify`). Two lists of 100,000 ints are
built through holes, one with a hole every 100th element, unified, and the
first summed, 100 times. One heap chunk holds the run, as in `open-holes`.
Instructions are callgrind's, for 10 rounds, per element of a round.

| Compiler | Elapsed | User | Instructions an element | Of them, unification |
| --- | --- | --- | --- | --- |
| Step 4(d) part 2, commit da37055728d7 | 1.97 | 1.22 | 1867 | about 1600 |
| Step 4(d) part 3, uncommitted on da37055728d7 | 0.38 | 0.13 | 275 | 82 |

- **The walker spent most of its time remembering.** Against cyclic terms it
  counts cells, and past 16,384 it puts every pair it meets in a table: 58% of
  the instructions here.
- **The type's unify procedure needs no table.** Brent's method finds a cycle
  along last fields with one saved pair, and depth bounds the rest. It
  dereferences and compares an element inline, and the tail is a tail call.
- Building the two lists is now most of the time: 140 instructions an element
  of a round, for two elements.

### Recovering places

`benchmarks/mandel/compare-recover.sh` on the gfx1030 with
`LIBOMPTARGET_AMDGPU_CU_MASK=0-39`, 2026-11-22, at 9d585b5a6cc2, Firefox
closed. 40 frames of 2048 pixels square in tiles of 128 (10,240 tiles), on 4
places, chunks of 4 tiles; the median of 5 rounds, each round's faults from
its seed, with a mean time between failures of 100 ms. Every run gave the
same iterations and checksum as `mandel-places.m` under the pool policy.

| Program | Seconds | Giterations/s | Places lost | Tiles given back |
| --- | --- | --- | --- | --- |
| `mandel-places.m`, pool | 4.025 | 33.24 | | |
| `mandel-recover.m`, no faults | 4.023 | 33.26 | 0 | 0 |
| Places fail (`fail=order`) | 4.019 | 33.30 | 38 | 120 |
| Kernels end (`kernel`) | 4.355 | 30.72 | 144 | 516 |

- **Keeping each place's chunk and monitoring the places costs nothing
  measurable**: 4.023 s against 4.025 s.
- **A lost place costs nothing measurable either.** 34 to 42 places failed in
  a run, and their 96 to 136 tiles, about 1.2% of the work, were stepped
  again. Within a round the three programs were within 0.4% of each other:
  the tiles given back fit in the time that the other places spend on a
  frame's last chunks.
- **An ended kernel costs about 8 ms.** 39 to 45 kernels ended in a run, each
  with its 4 places, and the runs took 4.03 to 4.56 s, against 4.02 s with
  no faults. Each end gives back about 5% of the work in all, and a new
  kernel must be launched and its teams started before its places ask for
  tiles.

### Math on the GPU

`benchmarks/math/compare-math.sh` on the gfx1030 with
`LIBOMPTARGET_AMDGPU_CU_MASK=0-39` (and `HSA_CU_MASK` the same for HIP),
2026-11-28, at a0ffe8e58dca, Firefox closed. Each function's loop over 2^20
elements, 1000 applications an element, double precision; the best of 5
runs, then the best of 3 rounds. Merkurius' device math is LLVM libc's
libm; the others' is ocml (`docs/INPROGRESS.md`, Math on the GPU).

| Function | Merkurius (libc) | C OpenMP (ocml) | HIP (ocml) | Flang (ocml) |
| --- | --- | --- | --- | --- |
| sqrt | 34.9 ms, 1.02x | 34.3 ms, 1.01x | 34.1 ms | 34.1 ms, 1.00x |
| exp | 41.5 ms, 0.90x | 46.5 ms, 1.01x | 46.1 ms | 46.1 ms, 1.00x |
| ln | 49.1 ms, 0.27x | 184.7 ms, 1.00x | 183.8 ms | 184.1 ms, 1.00x |
| sin | 137.0 ms, 1.25x | 110.1 ms, 1.01x | 109.3 ms | 110.0 ms, 1.01x |
| cos | 134.7 ms, 1.26x | 107.6 ms, 1.01x | 106.9 ms | 107.5 ms, 1.01x |
| pow | 153.4 ms, 0.44x | 347.0 ms, 1.00x | 345.6 ms | 68.5 ms, 0.20x |
| tanh | 103.0 ms, 0.30x | 347.0 ms, 1.00x | 345.5 ms | 346.2 ms, 1.00x |

Ratios are against HIP. The sums of Merkurius, C and Flang are the same
bits, each within 1e-14 of HIP's, whose atomics add in another order.

- On this GPU, libc's libm is faster than ocml for `exp`, `ln`, `pow` and
  `tanh`, by up to 3.7 times for `ln`, and 25% slower for `sin` and `cos`.
  The gfx1030 runs double precision at 1/16 of single; a gfx90a, at full
  rate, may rank them otherwise, and is not measured yet.
- Flang's `pow` with the constant exponent 0.75 is five times HIP's, not
  investigated: the call of `__ocml_pow_f64` that MathToROCDL makes may be
  simplified where C's, through the wrapper header, is not.

**Single precision.** `MATH_PRECISION=32 compare-math.sh`, the same loops
in `float32` (`math_float32`, C's `sqrtf` and the like, Fortran's
`real(4)`), on the gfx1030 with the same masks, 2026-11-29, at
eae688b04f56, Firefox closed; the best of 5 runs, then of 3 rounds.

| Function | Merkurius (libc) | C OpenMP (ocml) | HIP (ocml) | Flang (ocml) |
| --- | --- | --- | --- | --- |
| sqrt | 4.10 ms, 1.05x | 2.96 ms, 0.76x | 3.90 ms | 2.91 ms, 0.75x |
| exp | 4.74 ms, 1.28x | 2.47 ms, 0.67x | 3.71 ms | 2.42 ms, 0.65x |
| ln | 29.08 ms, 7.81x | 2.51 ms, 0.67x | 3.73 ms | 2.47 ms, 0.66x |
| sin | 4.94 ms, 1.10x | 5.17 ms, 1.15x | 4.51 ms | 5.11 ms, 1.13x |
| cos | 4.76 ms, 0.99x | 4.87 ms, 1.02x | 4.80 ms | 4.68 ms, 0.98x |
| pow | 17.52 ms, 0.61x | 30.40 ms, 1.06x | 28.73 ms | 5.72 ms, 0.20x |
| tanh | 69.12 ms, 17.92x | 4.02 ms, 1.04x | 3.86 ms | 3.95 ms, 1.02x |

The sums of Merkurius, C and Flang are again the same bits, each within
5e-6 of HIP's.

- libc's `logf` and `tanhf` compute in double: their kernels have 14 and
  64 f64 instructions, every other function's none (the LTO assembly of
  math_loop32.m's image). At the gfx1030's 1/16 rate that makes `ln` 7.8
  and `tanh` 18 times HIP's. Correct rounding is what the double buys.
- The rest are within 30% of HIP; `pow` is faster than ocml's, as in
  double.
- The OpenMP programs' loops of the cheap functions, `sqrt`, `exp` and
  `ln`, run in two thirds of HIP's time, Merkurius' `sqrt` and `exp` not:
  at about 3 ms a loop the kernels' launch and reduction may count, not
  investigated.
- Flang's `pow` is five times HIP's here too.

### Decoding a large language model

2026-11-29, on 4923ae189dc4 with the bound-check fix (Parallel do, "Bounds
that can throw"), `-O2`, the gfx1030 with compute units 0-39, llama.cpp
b80ec40d's ROCm backend on the same units (`HSA_CU_MASK`). The programs and
scripts are in the companion repository merkurius-llms, `decode/`: a decode
step at batch 1 of Llama 3.1 8B, the weights in llama.cpp's Q8_0 format,
1.0625 bytes a weight, the activation quantized to int8 blocks as
llama.cpp's MMVQ kernel quantizes it. Merkurius' values are made up and
checked against the host's; llama.cpp runs the downloaded model.

One 4096 by 14336 product, the down projection, in µs:

| Version | Weights in the 128 MB last cache |
| --- | ---: |
| llama.cpp, `test-backend-ops perf` | 54.9 (average) |
| Merkurius, two target regions | 96.4 (best), 31.5 of it two launches |
| Merkurius, a GPU process's loops | 62.7 (best), 63.0 (median) |

A whole layer, Merkurius' median of 200 runs with two copies of the
weights and cache (464 MB, read from memory), llama.cpp's from llama-bench's
token time of the model less that of its first layer alone, over 31
layers, 128 tokens from the depth, 5 repetitions:

| Context | Merkurius | Its products | Its attention | llama.cpp |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 584 µs | 513 µs | 48 µs | 503 µs |
| 4096 | 669 µs | 515 µs | 138 µs | 561 µs |

- **Launches.** A target region costs 16.5 µs before it does anything;
  ten operations a layer would be 5 ms a token. A GPU process's loops run
  in its kernel, two of them in 7.7 µs.
- **The products** reach 440 to 470 GB/s of the card's 512, LLVM making
  `v_dot4c_i32_i8` of plain shifts. Each weight word is rebuilt with
  about five shifts and permutes before its dot instruction, and the
  addresses are 64-bit: ALU work, below the bandwidth's limit.
- **Attention** was first a loop of 4096 lanes, one a head's dimension,
  each walking every position: 230 µs at 512 and 1812 µs at 4096, bound
  by memory latency. As flash decoding splits it (the scores, each chunk's
  largest, the weights, the chunks' sums, their combination), with the
  keys transposed so that neighbouring positions' lanes read neighbouring
  keys, it is 48 and 138 µs. At 4096 the scores take 47 µs, the chunks'
  sums 47, the weights 18; five loops cost 22 µs at context 0.
- **The memory clock** idles at 96 MHz and takes about 100 ms to reach
  1124 MHz, so short runs measured a clock still rising; the programs run
  untimed for 0.3 s first.
- **The 128 MB last cache** holds `test-backend-ops`' one copy of the
  product's weights, 1.15 TB/s, more than twice the memory's bandwidth.
  Four copies of the product's weights (250 MB) give medians from 134 to
  293 µs from run to run with bests at the cached time, so some runs hit
  the cache: the layer, at 464 MB, is the measurement from memory.
- **The check.** Rounding activations to int8 amplifies the smallest
  differences: the host's own result changes by 0.3% (X1) and 1% (X2)
  when each element of X changes by up to a millionth. The GPU's are
  0.06% and 0.8% from the host's.

### Spawns

2026-11-29, on 4923ae189dc4 and `benchmarks/spawn`, `-O2`, `run.sh`, the
best of 5 rounds, 24 cores with 48 threads, the gfx1030 with compute
units 0-39. At the host, 100,000 processes spawned, each with four ints
and a mailbox captured, which wait; then a message to each and its end.
Erlang (OTP 24) spawns a fun with the same captures, on as many
schedulers as Merkurius has workers.

| Host, µs each | Spawn, 1 worker | Message and end, 1 | Spawn, 48 | Message and end, 48 |
| --- | ---: | ---: | ---: | ---: |
| Closure | 3.57 | 1.13 | 4.62 | 4.45 |
| Kind written out | 3.58 | 1.11 | 4.59 | 4.46 |
| Erlang | 1.37 | 0.84 | 3.72 | 1.96 |

At `gpu(0)`, 1,024 GPU processes of a kind with four ints and a mailbox,
each of which replies and ends, in batches whose replies are collected
before the next.

| Batch | µs a spawn and its reply | The spawn's call | The wait |
| ---: | ---: | ---: | ---: |
| 1 | 52.4 | 3.7 | 48.7 |
| 8 | 18.5 | 3.8 | 14.5 |
| 32 | 8.6 | 5.0 | 3.5 |

- A host spawn is mostly the kernel's time: 0.2 s of user time and 0.45
  s of system time for 100,000 spawns, their messages and ends. Each
  spawn makes one `getrandom` system call, the new mailbox's secret
  (mailbox.cpp, `Random`), and takes 1.4 minor page faults, the first
  touch of a new stack slot and of the heap. Under callgrind a spawn is
  about 2,900 instructions, of which copying the closure is about 830.
- A kind written out costs what a closure does: both are a closure's
  spawn today.
- Erlang's spawn is 2.6 times faster on one scheduler. Its processes'
  first heaps are 233 words with no system call; with 48 schedulers the
  two are within 25%.
- At a GPU the spawn's call at the host is 3.7 to 5 µs. Gathering the
  arguments' words into a list and an array is a few hundred
  instructions of it. Each spawn makes about one `ioctl` and four
  `futex` calls (strace, 64 against 320 spawns), likely the host memory
  for its words through ROCr, not investigated further.
- One GPU spawn at a time waits 49 µs for its reply: the kernel finding
  the slot started, and the reply's way back. Batches hide it.

### Catching in parallel loops

2026-12-07, host only, commit 67cf3783cbb4, `benchmarks/iteration-catch`, at
-O2. Times are the best of 10 runs, in nanoseconds an iteration. *Checked*
loops use float `/`, so each iteration catches through `merk_try_iteration`.
*Unchecked* loops use `unchecked_quotient` and call their body directly.
`pi` has 5·10⁷ iterations; `map` has 10⁷.

| Loop | 48 threads, bound close | 1 thread | Sequential build |
|---|---|---|---|
| `pi`, checked | 0.46–0.48 | 12.2–12.9 | 0.995 |
| `pi`, unchecked | 0.042 | 0.996 | 0.996 |
| `pi`, C | 0.042–0.052 | 0.995 | |
| `map`, checked | 0.47–0.85 | 12.4 | 1.04 |
| `map`, unchecked | 0.127 | 0.666 | 0.667 |
| `map`, C | 0.127–0.129 | 0.665 | |

- A body that cannot throw costs nothing: it matches C.
- The try entry costs about 11.5 ns an iteration. That makes `pi` 12 times
  slower on one thread and 10 times slower on 48. The check alone, in the
  sequential build, costs nothing for `pi`. For `map` it costs 1.55 times,
  because the branch to the throw stops vectorization.
- So the catch has to be paid once per block of iterations, not once per
  iteration.

After blocked catching, the same day, with C++ (`iteration_catch.cpp`):
each iteration in a `try`, and C with a hand-written check that keeps the
lowest failing index.

| Loop | 48 threads, bound close | 1 thread |
|---|---|---|
| `pi`, checked | 0.042–0.052 | 0.996–0.997 |
| `pi`, C++ `try` | 0.052 | 0.995–0.996 |
| `pi`, C check | 0.042 | 0.995 |
| `map`, checked | 0.127–0.131 | 1.036–1.037 |
| `map`, C++ `try` | 0.128–0.133 | 1.049–1.051 |
| `map`, C check | 0.130–0.131 | 1.034–1.035 |

- Checked loops are now as fast as C++ and C with checks. `map` on one
  thread is 1.56 times its unchecked time in all three, because the check
  stops vectorization. At 48 threads memory bandwidth hides that.
- Blocks written by hand, before the change, show what smaller chunks
  cost on one thread: nothing from 4096 iterations up, 1% at 1024, 14% at
  64, 53% at 16. At 48 threads, blocks of 64 or more cost nothing.
  `schedule(dynamic)` with no chunk still pays the entry for each
  iteration (INPROGRESS, Exceptions, step 5).

### The RX 9070 XT, and the base of 2026-12-11

The GPU comparison scripts with their default sizes, 2026-12-11, at
5f83f0a184cd (upstream main of 2026-12-11), `-O2`, Firefox closed:
`mandel/compare-c.sh`, `life/compare-c.sh`, `bandwidth/compare-c.sh`,
`front/compare-c.sh`, `swe/compare-swe.sh`, `swe-muscl/compare-swe-muscl.sh`
(5 rounds) and `math/compare-math.sh` (3 rounds). The gfx1201 (RX 9070 XT, 64
compute units) ran whole. The gfx1030 had compute units 0-39
(`LIBOMPTARGET_AMDGPU_CU_MASK` and `HSA_CU_MASK`), as in the sections above.
Every program gave the same results as its references.

| Program | gfx1201 | gfx1030, units 0-39 |
| --- | ---: | ---: |
| Mandelbrot, GPU process | 41.9 Giterations/s, 14% faster than C | 40.3, 8% faster |
| Mandelbrot, C, a kernel a frame | 36.8 Giterations/s | 37.5 |
| Life, target regions, 8-byte cells | 20.6 Gcells/s, 36% slower than C | 24.4, 5% slower |
| Life, GPU process, 8-byte cells | 30.7 Gcells/s, 5% slower than C | 26.1, 2% faster |
| Life, GPU process, `uint8` cells | 61.4 Gcells/s, 6% slower than C | 42.7, 16% faster |
| Life, C, `int64_t` / `uint8_t` | 32.3 / 65.6 Gcells/s | 25.7 / 36.9 |
| Reacting front | 2.643 ms, 26% slower than C | 2.387 ms, 1% slower |
| Reacting front, C | 2.105 ms | 2.358 ms |
| Shallow water, sparse tiles | 469 µs, HIP 530, C 522 | 424 µs, HIP 459, C 492 |
| Shallow water, second order | 1102 µs, HIP 1231, C 1156 | 1091 µs, HIP 1113, C 1136 |

Memory bandwidth (`bandwidth.m`'s target regions against `bandwidth.c`,
2^25 elements, median MB/s):

| Kernel | gfx1201 | C | gfx1030, units 0-39 | C |
| --- | ---: | ---: | ---: | ---: |
| Copy | 453,122 | 564,749 | 376,471 | 521,311 |
| Mul | 437,789 | 547,804 | 323,465 | 441,940 |
| Add | 479,164 | 578,810 | 340,891 | 55,513 |
| Triad | 487,461 | 590,373 | 339,582 | 51,261 |
| Dot | 508,234 | 591,668 | 428,343 | 525,906 |

The math functions (double, 2^20 elements, 1000 applications each) took
the same time on both GPUs, within 5%. Against ocml they stand as on the
gfx1030 ("Math on the GPU"): `ln` 0.27x, `tanh` 0.29x, `pow` 0.44x, `exp`
0.86x, `sqrt` 1.01x, `sin` and `cos` 1.25x.

- **The new base costs nothing on the gfx1030.** Math is within 1% of
  2026-11-28, second-order shallow water 2% faster than 2026-11-18, the
  front level with C as on its earlier run. Life's numbers rose for both
  Mercury and C since 2026-11-12, C's more, with the barrier after each
  round of a combined loop.
- **On the gfx1201, target regions lost to C:** Life's by 36%, the front's
  by 26%, bandwidth's by 14 to 20%. The same programs were level with C on
  the gfx1030, and GPU processes level or faster on both GPUs. The cause
  was the claim of the region's slot (`ClaimRegionSlot`, device.cpp), which
  the first lane of every wave makes as its team starts, 2048 a launch of
  256 teams of 256 threads. Its atomics were plain `__atomic_*`, at the
  system's scope. On gfx12 each acquire then invalidates the L2
  (`global_inv scope:SCOPE_SYS`) and the release writes it back
  (`global_wb scope:SCOPE_SYS`), while the stencil streams through it; on
  gfx10 they invalidate only L0 and L1. Not the cause: the launch sizes,
  which matched C's; the team barrier of each round, which off made both a
  little slower; the schedule, as C with `dist_schedule(static, 256)`, the
  runtime's grid stride, was as fast as C without it.
- **At the device's scope** (only the GPU's own waves use a slot while its
  region runs), 2026-12-11 with the change, same scripts, 5 rounds:

  | Program | gfx1201, before | After | C | gfx1030, after | C |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | Life, target regions | 20.6 Gcells/s | 31.6 | 32.3 | 24.3 | 25.5 |
  | Reacting front | 8.48 Gcells/s | 10.26 | 10.32 | 7.01 | 7.13 |
  | Bandwidth, Copy | 453,122 MB/s | 607,832 | 563,902 | 386,911 | 519,812 |
  | Bandwidth, Triad | 487,461 MB/s | 597,334 | 586,105 | 343,293 | 57,778 |

  Target regions are level with C on the gfx1201, and bandwidth's above it
  in every kernel but Dot (588,519 against 591,886). The gfx1030 did not
  change. gfx90a writes back and invalidates its whole L2 at the system's
  scope too (`ArriveAndWait`), so its target regions should gain as well;
  not measured. Still at the system's scope, and on device-only paths:
  `merk_device_teams_enter` and `merk_device_teams_wait_all` (target teams
  regions with team mailboxes) and the bump allocator's refill (regions
  that make cells).
- **C's Add and Triad are not slow on the gfx1201,** as they are on the
  gfx1030 ("Memory bandwidth").
- **Math is no faster on the gfx1201,** with 64 units against 40, nor
  Mandelbrot: both are double precision, whose rate is low on both GPUs.

## Target applications

Recorded on 2026-11-05. This is judgement, not a result: the only performance evidence so far is the bandwidth benchmark, whose program is no simpler than its C version (`benchmarks/bandwidth/README.md`). That the code is simpler has still to be shown on a program with real logic in it.

### Where the language could win

The best fit is a program that combines complicated decision logic with large numeric or data-parallel kernels. Such programs are usually C++ plus Python, or a rule engine and GPU code joined together; here they could be one typed program, whose source runs sequentially, on the host's threads or on a GPU.

| Application | Mercury side | GPU or parallel side | Typical today |
| --- | --- | --- | --- |
| Combinatorial optimization: scheduling, routing, branch and bound | search, backtracking, constraints | bounds and candidate scoring | C++, or Python around a solver |
| Chip design tools: synthesis, placement, verification | netlist rewriting, rules | placement and timing calculations | C++ and Tcl or Python |
| Query engines | plan rewriting and search | column scans and joins | C++, Rust, Scala |
| Robot planning | task planning | collision checks and trajectory scoring | C++ and Python |
| Rule-heavy live services: fraud, trading risk, network policy | rules | batch scoring, isolated processes | Java, Erlang or Elixir plus native code |
| Tensor and HPC compilers | graph rewriting | the host compiler's own heavy analyses | C++, Python, Rust |

What gives it the edge:

- **Modes and determinism.** The compiler checks data flow and how many answers a predicate can produce, where rule-heavy C++ tends to hide bugs.
- **Unique arrays.** In-place updates with no garbage, and a declared single owner gives the compiler aliasing facts that C needs `restrict` for.
- **Directives as comments.** The sequential build is a reference for the parallel one, as the OpenMP tests already use it.
- **Lightweight processes** (designed, not built). Erlang-style isolation for numeric code.

### Compared with today's languages

| Language | Merkurius could do better on | That language stays better on |
| --- | --- | --- |
| Python plus C++ | one language, one type system, no boundary between the two | libraries, prototyping, hiring |
| C++ | symbolic code, memory safety, fewer logic bugs | control, ecosystem, tooling |
| Prolog | static checking, speed, GPU use | interactive and metaprogramming work |
| Erlang/Elixir | numeric speed, static types | a proven runtime; hot code loading and distribution |
| Haskell | predictable in-place updates and performance, built-in search | abstraction, libraries |
| Rust | backtracking and symbolic code without ownership friction | systems programming, libraries |
| Julia | compile-time guarantees, predictable compiled code | numeric libraries, interactive work |
| Fortran | everything around the kernel | array notation, existing numeric code |

It is unlikely to win for operating systems and drivers, GUIs, quick scripts, or purely numeric programs where the kernel is the whole program. C or Fortran are already simple enough there, and the C comparison in the benchmark's README shows Mercury has no automatic speed advantage.

What could stop it:

- **Missing language pieces.** Typeclasses, existential types, processes and parts of the standard library are not there yet.
- **Unchecked parallel promises.** The OpenMP directives are promises the compiler does not fully check, so "safe" does not yet cover data races in a kernel.
- **GPU limits.** Kernels work on flat arrays and cannot allocate, so symbolic data has to be converted to arrays before it reaches the GPU. If that is awkward, much of the simplicity is lost.
- **Adoption.** Modes and determinism are hard to learn, and there are no numeric libraries yet. A niche where the benefit is obvious is more realistic than general use.

### Compiling AI kernels: the state of the field

The user pointed out that knapsack-like problems matter for compiling AI kernels, distributing code and finding communication patterns, and were far from solved 3 to 4 years ago. A quick search on 2026-11-05 found much progress but no complete solution: each sub-problem has practical methods, mostly applied separately. It read mostly search excerpts rather than full papers, most of the numbers are self-reported, and it found no recent head-to-head survey, so this is a starting point and not a literature review.

| Problem | Where it stands | Still open |
| --- | --- | --- |
| Distributing a model across devices | Propagation systems such as GSPMD and Shardy are the compiler infrastructure. Alpa uses integer programming to choose each operator's partitioning and minimize communication, and PyTorch/XLA's auto-sharding option uses it. | TOAST (2025) combines static analysis with Monte Carlo tree search and claims to beat industrial methods, which suggests search scale is still a live problem. It is a preprint. |
| Memory and scheduling inside a kernel | Constraint solvers are in real use: NXP's eIQ Neutron compiler uses constraint programming, and a 2025 backend generator uses a SAT-based solver for memory allocation. TelaMalloc (2022) did this earlier for production accelerators. | Joint scheduling, memory and rematerialization. One 2026 paper shows recomputation produces a knapsack-cover constraint and is strongly NP-hard even in restricted cases. |
| The solvers themselves | GPUs now help noticeably. NVIDIA's cuOpt runs its search heuristics on the GPU, using the PDLP method for LP relaxations. COPT and HiGHS also use GPU PDLP. | cuOpt still runs branch and bound on the CPU, and its documentation says proving optimality is still under development. |
| Learned approaches | RL has beaten fixed pass orders such as `-O3`, and AlphaEvolve-style heuristic discovery has appeared (Magellan, 2026, seen by title only). | No good comparison against integer programming was found, so whether they have overtaken it is unknown. |

What this means for Merkurius:

- **Plain knapsack is the wrong demonstration.** A single-constraint knapsack is largely easy in practice, with dynamic programming or a good approximation, even though knapsack constraints appear throughout these problems.
- **The hard version is the coupled one.** Choosing partitions, schedule and spills together, with memory limits per device and communication costs between them, looks like the part that remains open. That is a reading of the results above, which do not state it outright.
- **The architecture suits it.** cuOpt's split, with the GPU doing bulk evaluation and the CPU managing the tree, is what Merkurius does naturally: search logic on the host, flat-array kernels on the GPU.
- **It tests the language too.** Partitioning rules and legality constraints are what Mercury expresses well.

### A possible benchmark

A small tensor-partitioning solver, instead of plain knapsack. Not planned yet; which problem it targets should depend on which of them hurts most in practice.

- **Input.** An operator graph, each device's memory limit and the communication costs.
- **Choices.** A partitioning for each operator, and which values to recompute instead of keeping in memory.
- **Search.** Branch and bound in Mercury, scoring batches of candidates on the GPU.
- **Baselines.** An integer programming solver for solution quality, and a C++ version for code size and speed.

A mature solver could beat a small custom one easily. The claim to test is that domain-specific search is simple to write and quick on large graphs, not that it beats solvers in general.

## Phased plan

Seven milestones take the project from today's experiments to processes and parallel loops in one program, and then across machines. Each ends with a working compiler and a gate measured against the Experiments baseline.

&#91;embedded content: phased plan · 6 milestones, each with its gate\]

M3 and M4 both build only on M2, so their order can be swapped if processes matter more than parallel loops. M6, distribution, builds on M4 and can start before M5. M1 begins with the front end and its unparser, whose round-trip tests then guard every later change to them.

## Open questions and risks

Seven decisions remain open. The two that most constrain the runtime are the nondeterminism strategy and the stack model, so they come first. The designs being worked out for them, and the plans for the pieces under way, are in `INPROGRESS.md`; each moves here when it is decided and implemented, with the options it rejected and why. The ones ticked at the end were decided between 2026-10-27 and 2026-11-04.

**Open questions**

- [ ] Nondeterminism: continuation passing with stop flags, or an explicit choice-point stack.
- [x] Process stacks: a fixed size given at spawn, in lazily committed slots, with a limit check on entry to procedures on cycles (Runtime system, "Processes and scheduler").
- [ ] When to adopt language changes made after 22.01.
- [ ] Contact with the Mercury team, as a courtesy and for questions the documents leave open. Their `LICENSE` file offers alternative arrangements if the licences do not suit.
- [ ] Sharing in local message copies: keep shared ground subterms, which needs a visited map, or expand them as Erlang does. Variable identity is always kept.
- [x] Remote delivery guarantees: ordering per pair of processes, as in Erlang, at most once, and nothing from a lost node after its `noconnection` (Remote mailboxes, sendability and failure).
- [ ] Trust between nodes: how nodes authenticate each other and how mailbox keys for `sealed(T)` are published.
- [x] Heap cells: headerless, traced by type, as Melbourne's; a header word and pages of one shape rejected for their measured costs (Runtime system, "Memory management"; experiment E7).
- [x] Compiler implementation language: C++, for direct use of MLIR, the LLVM data structures and TableGen.
- [x] Standard library: reimplemented in full from the library reference manual, for full control.
- [x] Links and monitors: required, and delivered with processes in M4.
- [x] Open-term bindings: WAM-style reference chains (Runtime system, "Support for open terms").
- [x] Parallel annotation syntax: the comment sentinel `%$omp`, attached to the next goal (Front end, "OpenMP directives").
- [x] Prescanner: none. Source files are read unchanged, and the lexer recognizes `%$omp` directives and line number directives, which depend on token context (Front end, "Source manager").
- [x] Lexical rules: 22.01's, with the current manual filling its gaps; where mmc 22.01.9 disagrees with its manual, mmc is followed; of the later changes only the operator renumbering is adopted (Front end, Lexer; Standard library, compatibility and testing).
- [x] Receiving from several mailboxes: selectors, as in Gleam, taking the oldest matching message across mailboxes, as Erlang's receive does; priority by Erlang's two-step receive (Language extensions, "Processes and mailboxes").
- [x] Target regions: only scalars, arrays of scalars and tuples, by value, cross into one; map types follow from modes; array sections, `A(Lo .. Hi)`, are inclusive and keep the array's indices (Language extensions, "Target regions").
- [x] Receive syntax: a `receive` goal whose arms each `select` a message by mailbox and pattern, as sugar over the selector API, behind `-freceive-goal` (Language extensions, "Processes and mailboxes").
- [x] Process declarations: `:- process Kind(Types) receives Types [on gpu]`, expanded into the kind's predicate and `spawn_Kind`, behind `-fprocess-declarations` (Language extensions, "Processes and mailboxes").

**Risks**

| Risk | Why it matters | Mitigation |
| --- | --- | --- |
| Mode analysis | Definite aliasing is out of scope, because open types cover partly bound data. But full unique modes, which the reference manual says mmc has not fully implemented, the open-term rules and mode inference, which `LIMITATIONS.md` calls "a bit imperfect", have no reference implementation to test against | Implement the 22.01 mode rules first, with differential tests against mmc; build separate test suites for uniqueness and open terms, written from the manual and this design; infer modes only where mmc does without `--infer-modes`, for predicates without a `:- pred` declaration, and compare them with mmc's `--infer-modes`, whose passes are consistent; make mode errors name the waiting goal and variable |
| Precise GC on LLVM statepoints | Subtle correctness bugs, more so in a type-directed tracer, which depends on every root's `type_info`; statepoint overhead | GC torture mode; a heap verifier that walks the heap by type after each collection |
| Allocation-heavy code | Naive reverse is already 3.5× C with Boehm (E1) | Nursery bump allocation, last-call-modulo-constructors, escape analysis; measure every milestone |
| Scope | Many large components | Phased plan in which each milestone is usable on its own |
| Small upstream community | Three developers wrote about 99% of mmc's commits in the last five years | Work from the manual and papers; rely on differential testing, not on help |

## Sources

- [Mercury repository](https://github.com/Mercury-Language/mercury) and the [22.01.9 source distribution](https://github.com/Mercury-Language/mercury-srcdist), used only for the documents and metadata listed under Clean-room rules: `LIMITATIONS.md`, the reference manual, the user's guide, `NEWS.md`, `LICENSE` and commit metadata
- [The Mercury Language Reference Manual, release 22.01](https://www.mercurylang.org/information/doc-release/mercury_ref/index.html) ([PDF](https://mercurylang.org/information/doc-release/reference_manual.pdf)): the language specification this compiler implements
- [The Mercury Language Reference Manual, current version: Syntax](https://www.mercurylang.org/information/doc-latest/mercury_reference_manual/Syntax.html): the comment, name and punctuation rules that the 22.01 manual leaves unstated, and the lexical changes since 22.01.
- [The Mercury User's Guide, release 22.01](https://mercurylang.org/information/doc-release/mercury_user_guide/) ([PDF](https://mercurylang.org/information/doc-release/user_guide.pdf)): compiler options, grades, the debugger and the tools
- [Flang driver design](https://github.com/llvm/llvm-project/blob/main/flang/docs/FlangDriver.md): `flang` and `flang -fc1`, built on Clang's driver library
- [Mercury User's Guide: grade modifiers for parallelism](https://mercurylang.org/information/doc-latest/mercury_user_guide/Grade-modifiers-for-parallelism.html)
- [Mercury benchmarks page](https://mercurylang.org/about/benchmarks.html)
- [Bone, Somogyi and Schachte: Controlling loops in parallel Mercury code](https://paul.bone.id.au/pub/pbone-2012-loop-control)
- [Mazur, Ross, Janssens and Bruynooghe: Practical aspects for a working compile time garbage collection system for Mercury](https://arxiv.org/abs/cs/0110037)
- [Becket on Mercury against C (mercury-users, 2001)](https://lists.mercurylang.org/archives/users/2001-April/000898.html)
- [Nicol: HLC back end speedup for N-queens (mercury-reviews, 2021)](https://lists.mercurylang.org/archives/reviews/2021-January/021741.html)
- [Johansson, Sagonas and Wilhelmsson: Heap architectures for concurrent languages using message passing](https://dspace.lib.ntua.gr/xmlui/handle/123456789/34514?show=full)
- [Clebsch et al.: Orca, GC and type system co-design for actor languages](https://2017.splashcon.org/details/splash-2017-OOPSLA/30/Orca-GC-and-Type-System-Co-Design-for-Actor-Languages)
- [Gleam `gleam/erlang/process`: Subject, receive, Selector](https://gleam-erlang.hexdocs.pm/gleam/erlang/process.html)
- [Erlang reference manual: Expressions, "Receive"](https://www.erlang.org/doc/system/expressions.html): which message a `receive` takes, its cost, and priority messages.
- [GNU GPL v2 FAQ: output of GPL programs](https://www.gnu.org/licenses/old-licenses/gpl-2.0-faq)
- [Erlang external term format](https://www.erlang.org/doc/apps/erts/erl_ext_dist.md)
- [Erlang efficiency guide: Processes](https://docs.w3cub.com/erlang~26/doc/efficiency_guide/processes) (loss of sharing)
- [Erlang efficiency guide: Advanced](https://erlang.org/doc/efficiency_guide/advanced) (the atom table is not garbage-collected)
- [Herbrand constraints in HAL](https://research.monash.edu/en/publications/herbrand-constraints-in-hal/) (Monash research portal)
- [Improving PARMA trailing](https://arxiv.org/abs/cs/0505085) (arXiv cs/0505085)
- [Mercury reference manual: Solver types](https://mercurylang.org/information/doc-latest/mercury_reference_manual/Solver-types.html), and its section [Solver types and negated contexts](https://mercurylang.org/information/doc-release/mercury_ref/Solver-types-and-negated-contexts.html)
- Mercury user's guide: [Grade modifiers for trailing](https://mercurylang.org/information/doc-latest/mercury_user_guide/Grade-modifiers-for-trailing.html) and [The importance of consistency](https://www.mercurylang.org/information/doc-latest/mercury_user_guide/The-importance-of-consistency.html)
- [Jeffery: Expressive type systems for logic programming languages](https://mercurylang.org/documentation/papers/dgj-thesis-final.ps.gz) (PhD thesis, University of Melbourne, 2002): Mercury's type system, with type classes and existential types (Type checking)
- [Overton: Precise and expressive mode systems for typed logic programming languages](https://mercurylang.org/documentation/papers/dmo-thesis.ps.gz) (PhD thesis, University of Melbourne, 2003)
- [Overton, Somogyi and Stuckey: Constraint-based mode analysis of Mercury](https://mercurylang.org/documentation/papers/ppdp02_mode.pdf) (PPDP 2002)
- Target applications, excerpts from a search on 2026-11-05:
  [TOAST](https://arxiv.org/abs/2508.15010),
  [PyTorch/XLA SPMD](https://pytorch.org/blog/pytorch-xla-spmd/) and its [auto-sharding RFC](https://github.com/pytorch/xla/issues/6322),
  [a technical review of Alpa](https://www.zhongzhuzhou.org/blog/2026-03-26-2026-03-26-Alpa-technical-review-en/) (secondary),
  [eIQ Neutron](https://arxiv.org/pdf/2509.14388),
  [generating compiler backends from tensor IR](https://arxiv.org/pdf/2510.09932),
  [TelaMalloc](https://dl.acm.org/doi/pdf/10.1145/3567955.3567961),
  [recomputation and knapsack-cover constraints](https://arxiv.org/html/2610.23328v1),
  [NVIDIA cuOpt](https://docs.nvidia.com/cuopt/user-guide/latest/introduction.html) and its [26.02 release notes](https://docs.nvidia.com/cuopt/user-guide/26.02.00/release-notes.html),
  [GAMS on cuOpt](https://gams.com/blog/2025/09/gpu-accelerated-optimization-with-gams-and-nvidia-cuopt/),
  [AutoPhase](https://ar5iv.labs.arxiv.org/html/1901.04615),
  [CORL](https://arxiv.org/pdf/2008.08951),
  [target-independent XLA optimization using RL](https://arxiv.org/pdf/2308.14364),
  [Magellan](https://arxiv.org/pdf/2601.21096).
- Measurements in this document were made with Melbourne Mercury 22.01.9 (`hlc.gc`), gcc 13.3, SWI-Prolog 9.0.4 and CPython 3.13 on a 2-vCPU cloud VM.
