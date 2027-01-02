# In progress

Designs being worked out and the plans for carrying them out. When a
design is decided and implemented, it moves into the design document
(`MercuryMLIRCompilerandRuntimeDesign.md`). There it states what was chosen
and why the alternatives were rejected, with the measurements that decided
it, above all for how values are represented and how the collector works.
This file then keeps only what is still open.

## The order of the next pieces

Decided 2026-11-07: the work heads for messages between processes on GPUs
of different hosts, and the route to it comes before the rest of chunk 1
(design document, Distribution and wire format, GPU processes, "The route
there"). What follows is the order as it stood before; the parts of it on
that route keep their place in it.

Three chunks remain before processes and memory management are done: terms
on a heap, then processes and messaging, then garbage collection. The first
is shared: messaging needs terms (a message is a value of a user type,
`mailbox(M)` is polymorphic, `spawn` takes a closure, and `send` deep-copies
a term), and so does a collector, which traces them with the same layout
information. Messaging comes before collection: done with the invariants
below, it needs no rework when the collector arrives.

1. **Terms and allocation (shared foundation).** Constructors and lists,
   tagged pointers, polymorphism with `type_info`, closures, and all
   allocation through `mrt` operations with a heap-limit check from the
   start, even while the slow path only takes another chunk and never
   frees. The cell layout (Runtime system, "Memory management", options A
   and B) is decided here, so that neither messaging nor the collector has
   to change it later.
2. **Processes and messaging, leaking.** Per-process heaps as bump
   allocation into chunks, the scheduler and mailboxes, `send` copying into
   a fragment as the design has it, and preemption by lowering the heap
   limit, with `mrt.yield_check` in loops that do not allocate. Each process
   has a stack of a fixed size given at spawn, with the limit check on entry
   to procedures on cycles (Runtime system, "Processes and scheduler").
3. **Garbage collection.** Statepoints and stack maps, minor and major
   collection, the remembered set for destructive updates and the holes of
   last call modulo constructor, and received fragments as roots. A
   `!merk.ref` becomes the cell's pointer and the hole's offset, so that
   the cell is a base the statepoints relocate (design document, Lowering,
   "GC metadata and safepoints").

**Invariants that keep chunk 2 from being redone in chunk 3:**

- Every allocation goes through `mrt.alloc` and its limit check, so the
  collector hooks into the slow path.
- A mailbox handle is a value, never a pointer into another heap.
- A message lives in a fragment of its own, which the collector merges,
  rather than pointing across heaps.
- The runtime's C++ code holds no raw heap pointer across anything that
  could become a safepoint.

What the collector adds beyond that is statepoint lowering of calls, a
change to lowering that leaves messaging's design alone. Aliasing and open
terms are apart from all three: they are variable cells and the trail, and
messages can be ground terms at first.

## Chunk 1: terms and allocation

### Where it starts

(As of 2026-11-04, before step 1; steps 1 to 3 are done.) Code generation
handles primitive types, strings, `io.state` and arrays of word-sized
values. It reports as not yet implemented any other type
("values of type ..."), polymorphic procedures and calls with hidden
arguments, disjunctions, and unifications other than assignments and tests
of primitive values. The `merk` dialect has no term type and none of
`merk.construct`, `merk.deconstruct`, `merk.unify_test`, `merk.closure` or
`merk.call_closure`. There is no `mrt` dialect: `merk` lowers straight to
the LLVM dialect. Arrays are allocated by the runtime with `malloc` and
never freed. The library's array predicates are built into code generation
"until the library can be compiled with type_infos".

### Decisions to make

Each is decided before the step that depends on it. The design document
records the choice and the rejected options.

**D1. Cell layout. Decided 2026-11-04: headerless cells (option A),**
traced by type. The design document has the decision, the rejected header
word and pages of one shape, and experiment E7's numbers
(`experiments/layout`). Still to do: implement it in step 3, and measure
nrev again on our compiler in step 7.

**D2. Where the heap pointer and limit live.** Every allocation reads and
bumps them, and the scheduler lowers the limit to preempt.

- A thread-local current-process pointer. A process runs on one worker at a
  time, so the worker's thread-local is its process. It costs a TLS access
  per allocation, which LLVM may keep in a register within a function.
- A hidden context argument on every procedure, as GHC's BaseReg is in
  effect. One register, no TLS, but every call and closure carries it, and
  foreign code that calls back needs it.
- A pinned register: fastest, but it needs a calling convention per
  target, which LLVM supports only partly.

OpenMP favours the first: a team thread's thread-local is null until its
first allocation attaches it to the region's process (Runtime system,
"OpenMP cooperation"), where a hidden argument would have to pass through
outlined functions and a pinned register be set on each team thread.

To be decided with chunk 2's context switch in mind; the allocation fast
path is written so that only where the pair is read changes. Until then
(step 3) the pair is thread-local, `merk_heap` in `runtime/heap.cpp`, which
the first option's cost is, with a thread's heap where the first option
has a process's: only `mrt.alloc`'s lowering and `runtime/heap.h` read it.

**D3. `type_info` and type descriptors. Decided 2026-11-04,** with the tag
in the `type_info`, strong symbols for descriptors, and generated unify and
compare; moved into the design document with step 4.
The layout is ours: the manual's `type_info` and `pseudo_type_info` notions,
the RTTI paper (Dowd et al., 1999) and E4's observations are the references,
and Melbourne's representation is not copied (Clean-room rules).

*A descriptor* is static data, one for each type constructor, not for each
applied type, since a term's layout does not depend on its type arguments:

```c
struct MerkTypeCtor {
  uint8_t kind;           // below
  uint8_t flags;          // PointerFree, OpenSame, VariableArity
  uint16_t arity;         // type parameters
  uint32_t functorCount;
  const char *module, *name;
  MerkUnify unify;        // i1 (type_info, word, word)
  MerkCompare compare;    // i64 (type_info, word, word)
  const MerkFunctor *functors;   // in declaration order, compare's order
  uint16_t byTag[8];      // Cells: a primary tag's functor, or the shared mark
  const uint16_t *constants;     // Cells: a constant's number to its functor
  const uint16_t *shared;        // Cells: a secondary tag to its functor
};

struct MerkFunctor {
  const char *name;
  uint32_t arity;         // fields, without a secondary tag's word
  uint8_t tag;
  int32_t secondary;      // -1 if none
  int64_t constant;       // a constant's word
  const MerkFieldType *fields;
};
```

The kinds are the integers with their width and sign, `Float`, `Char`,
`String`, `Array`, `Dummy`, `Enum`, `NoTag`, `Cells`, `Tuple`, `Closure`
(D7), `TypeInfo` and `TypeclassInfo`, and later `Open` and `Closed`. A new
kind changes no existing descriptor. `PointerFree` means a value holds no
heap pointer if its type arguments hold none, so the tracer can skip it.

*A `type_info`* is one word, a pointer with a tag in its low bits:

| Tag | Points to | Example |
| --- | --- | --- |
| 0 | A descriptor, for a type of arity 0 | `int` |
| 1 | A cell: the descriptor, then its arguments' `type_info`s | `list(int)` |

A tuple's or closure's constructor (`VariableArity`) has the number of
arguments after the descriptor. A `type_info` with no type variables is a
static cell, one for each type in a module; `list(T)` in polymorphic code
is an allocated cell. Two `type_info`s of one type can have different
addresses, so `univ` and the like compare them by structure.

*A field's type* (`MerkFieldType`) is a word of the same form, with two more
tags: 2 for a type parameter of the term's type, its number in the high
bits, and 3 for an existential variable, whose `type_info` is in the cell's
hidden fields (design document, "Type descriptors"). So `[|]`'s fields are
`var 1` and the static cell `[list, var 1]`. A walker cannot allocate, least
of all the collector, so it does not make a `type_info` for each field: it
carries the field's type and a pointer to the frame that gives its
variables' `type_info`s.

*Finding a value's functor:* `Enum`, by the word; `NoTag`, no functor, the
same word at the argument's type; `Cells`, `byTag[word & 7]`, then with the
shared mark the secondary tag in the cell's first word, and with tag 0 and
constants in the type `constants[word >> 3]`. A cell's size is its functor's
arity, plus one for a secondary tag. That is all the collector and the
message copy need of the cell: they read no header.

*Unify and compare* in polymorphic code are `merk_unify(ti, x, y)`: load the
descriptor, whichever the tag, and tail call `unify` with the same
arguments. Lowering generates that entry for each type, which loads the
`type_info`s of the type's arguments and tail calls `unify.T`; `unify.T` for
`list(T)` takes `T`'s `type_info` and calls `merk_unify` on the heads. A
unification at a known type keeps calling the monomorphic `unify.T`
directly, as today, so monomorphic code does not change. `compare` follows
the same pattern. A type with user-defined equality has its predicate there.
The collector, the message copy, `from_open` and printing are walkers in
the runtime, in C++.

*Where descriptors live.* A strong symbol in the module that defines the
type, since a module importing an abstract type cannot make it. The
primitive types', arrays' and tuples' are `linkonce_odr` in each module using
them, not in the runtime as first proposed: their unify entries are `tailcc`
procedures, which C++ cannot define, and generating them keeps one path for
all. Until step 6 compiles `list`, `maybe` and `pair`, the same goes for the
uncompiled library's types, marked temporary. Nothing compares descriptors by
address, so a duplicate would be harmless.

*Words.* Polymorphic code requires that every value be one canonical word:
narrower integers and chars zero-extended, a float its bits, a dummy value 0.
Fields are so already (Type representation). Zero extension needs no
signedness, and a descriptor says how to compare the bits. `merk` gets
conversions between a value and its word at polymorphic calls and fields;
only the narrow types and floats generate code for them.

*Rejected:*

- **A descriptor that doubles as a `type_info`, told by its first word,**
  as the RTTI paper describes: testing needs a load, and mispredicts on a
  type mix, where the tag is known from the pointer. The paper itself
  has a switch to turn this off. Not measured; the choice is confined to
  `merk_unify` and the walkers, so it can be revisited at step 7's gate.
- **A descriptor per applied type,** which would hold each field's concrete
  type: polymorphic code would need to make them at run time, and they would
  be needed for every type used in a program.
- **Unify and compare as walkers only,** without generated procedures: less
  code, but slower on the path E4 measured at 3×, with no way to specialize
  or inline them, and user-defined equality has to call out anyway.
- **A generated trace procedure per type** in place of tables: possibly a
  faster collector, but more code per type, and the copy, printing and
  `from_open` need the tables anyway. It can be added beside them later.

*What open types need from this* (design document, "Open terms as built"):

- **One variable tag for every type.** `deref` and `bind` must not need a
  `type_info`, so tag 7 is the variable tag in every open layout. A type
  needing tag 7 in its ordinary layout moves one more functor under the
  shared tag in its open layout.
- **Whether the two layouts coincide is known only at run time** for
  `list(T)`: `T = tree` shares its layout, and `T = int` does not. `OpenSame`
  says a type's layouts coincide if its arguments' do, so that polymorphic
  `to_open` can decide from the `type_info`. Answering no for a type whose
  layouts do coincide only makes `to_open` copy.
- **An open layout is a fixed function of the ordinary descriptor,** so
  that the runtime can derive it for a type whose module never mentions
  `open`, which polymorphic code can receive. The design document's "each
  type used under `open(_)` gets a descriptor" cannot see such a type, and
  generating one for every type would charge programs that do not use open
  types, against the cost rule. Walkers therefore take a layout, ordinary or
  open, beside the descriptor.

**D4. Polymorphic arguments.** On 64-bit targets every value fits a word,
so a polymorphic argument is a word, a float its bits, with no boxes. mmc
does the same on 64 bits in `hlc.gc`: a `list(float)` built through a
polymorphic predicate takes the same memory as a `list(int)`, 16 bytes an
element, and its generated C's `MR_box_float` allocates nothing there
(measured 2026-11-04). 32-bit targets
would need boxes for `float`, `int64` and `uint64`; they are not
supported.

**D5. Which of Melbourne's optimizations to keep, and when.** From the
design document's table: enums as small integers, constants among
functors as tagged small integers, primary tags, the secondary tag
in the cell's first word, notag types and static ground terms, from the
start. Packed enum fields later, since they change field access, not the
dialect.

**D6. Static ground terms and the collector.** A ground term known at
compile time is a global (done in step 3). The collector must not copy it;
with headerless cells (D1) it knows by the address: a pointer outside the
process's heap chunks is static or a received fragment's.

**D7. Closure layout and calls.** Decided 2026-11-06 and done in step 5:
an entry shared by every closure of a procedure with as many captured
values, a lambda expression as a procedure of its own, and word copies for
tail calls (design document, Lowering, "Closures", with the rejected
alternatives).

### Steps

Each is a commit with its tests, run and output-checked as the existing
`test/CodeGen` tests are, with mmc's output where mmc can compile the
program.

1. **Done:** D1's measurement, in C, and the decision written into the design
   document with the rejected options.
2. **Done:** monomorphic types in `merk`. `!merk.term<"T">`,
   `merk.type_def`, `merk.construct`, `merk.deconstruct`,
   `merk.has_functor`, `merk.switch` on constructors, and unifications of
   terms as calls of a `unify.T` procedure generated for each type, in
   place of `merk.unify_test` (the design document has why). Enums,
   constants mixed with functors, notag types, tuples, and user types and
   `list(T)` at known `T`, lowered straight to LLVM, with cells from
   `merk_alloc`, a `malloc` that never frees. Left for later steps: static
   ground terms (step 3), unifications of terms with `string` or array
   arguments, and the library's `list`, `maybe` and `pair` predicates
   (step 6).
3. **Done:** the `mrt` dialect. `mrt.alloc` with a bump pointer and
   limit check, whose slow path is `merk_alloc_slow` in the runtime, taking
   chunks that are never freed; `mrt.tag`, `mrt.untag`,
   `mrt.primary_tag`, `mrt.field_load`, `mrt.field_store`, and D1's
   headerless cells. Terms lower through `mrt`, and the runtime's arrays
   allocate on the same heap. Static ground terms as globals (D6), one for
   each cell's contents. The heap pointer and limit are thread-local until
   D2. Left for chunk 3: arrays' element loads and stores as `mrt`
   operations, for the write barrier.
4. **Polymorphism.** Done: canonical words for narrow fields, hidden
   `type_info` arguments, polymorphic procedures on terms and arrays, and
   descriptors with their functor tables, generic `unify` and `compare`, and
   `io.write` and `io.print` as the first walker, declared in `io.m` as
   polymorphic `foreign_proc`s, and typeclass_infos, with direct calls of
   known instances (design document, Lowering, "Type classes"), and
   existentially typed predicates and functions, and existentially typed
   constructors, whose cells have their `type_info`s and `typeclass_info`s
   first (design document, Lowering, "Existentially typed constructors").
   A constrained variable whose `type_info` is only inside a constraint's
   argument's type is "not yet implemented". Cloning a polymorphic procedure for a known dictionary
   (Optimizations, "What polymorphism costs") and `pragma inline` are in no
   step yet. Types with polymorphic recursion, whose instances
   have no end, such as `grow(T) ---> stop(T) ; more(T, grow(list(T)))`, are
   "not yet implemented" too.
   Values of an abstract imported type are pointers, unified and compared
   through the descriptor of the module that defines it, which reports as
   "not yet implemented" a type exported abstractly whose layout does not
   pass as a pointer does, such as a notag float, which travels in a float
   register (design document, Lowering, "Type representation").
5. **Done:** closures. `merk.closure`, `merk.closure_word` and
   `merk.call_closure` (D7), lambda expressions, closures of named and
   built-in procedures, higher-order calls in constant stack through word
   copies, `pred/N` and `func/N` type_infos, and `io.write_list` (design
   document, Lowering, "Closures"). Left: closures of methods, tail calls through imported procedures' closures,
   `io.write_list` to a stream; the library's other higher-order
   predicates, such as `int.fold_up`, come with step 6.
6. **The library on terms.** `list`, `maybe` and `pair` compiled, and the
   array predicates compiled with `type_info`s instead of built into code
   generation; `io.command_line_arguments`, which needs lists. In five
   commits: (a) `require`, and `-fstub-unimplemented` for the library's
   build; (b) `pair` and `maybe`; (c) `list`; (d) the array predicates;
   (e) `io.command_line_arguments`. Done: (a), (b), (c), and (e), ahead of
   (d) because TCP between two nodes needs an address from the command
   line (design document, "The route there"). Part of (d) is done
   (2026-11-07), for step 3 of the route's test: `generate`, its folds and
   the foldl family are compiled from `array.m`, through the sound stub,
   whose mode numbers programs call; `CompiledArrayCall` in code
   generation lists them. The rest of (d), the other predicates that are
   not built in and then those that are, waits for
   the code generation that comes before it (below), so that `list` is
   written plainly, with every mode working, rather than around stubs;
   (c) came once clauses for one mode and nondeterminism worked, before
   the collection of all solutions, which needs it.

   *Temporary, until code generation makes every procedure of the library*
   (decided 2026-11-06): the library's build passes `-fstub-unimplemented`,
   with which a procedure whose body code generation cannot make, such as a
   nondet mode of `list.member`, gets a body that calls the runtime's
   `merk_not_implemented`, which reports it and exits with status 1, rather
   than failing the module; one without a signature code generation can
   make is left out, as no call of it can be generated either. Rejected: leaving them all out,
   which a path to one would make a link error rather than a message; and
   removing the nondet and multi modes from the library's interfaces, which
   would make programs that mmc accepts mode errors. With the option, a
   predicate without clauses is not reported either (design document,
   "No clauses"), as the library has predicates that code generation
   builds in: `float`'s and the integer modules' arithmetic, and
   `solutions.unsorted_aggregate`, `unsorted_aggregate2` and `do_while`.
   When the option goes, those need a mark that code generation implements
   them, such as a merkc pragma or a list the check consults; which is
   decided then. Also temporary:
   `require.report_lookup_error`, whose message needs the key's type name
   and a writer to the standard error, says it is not implemented.
7. **The gate.** nrev at E1's sizes on our compiler against E1's C and
   mmc, and the design document's sections on representation, the calling
   convention and the `merk` and `mrt` operations updated.

Not in chunk 1: the collector.

### Before the rest of step 6: code generation's gaps

Decided 2026-11-06: code generation's gaps come before the rest of the
library and the gate, so that the library is not written around them and
the design has longer to be tested; working around them, as stubs or
library code written for what code generation can make, would be undone
later. In this order, each its own commit or commits:

1. **Disjunctions and nondeterminism,** by continuation passing (design
   document, Lowering, "Nondeterministic code"): first disjunctions that
   bind nothing used after them, and those in committed-choice contexts,
   which become chains of if-then-elses; then nondet and multi procedures
   and calls, through success continuations that return `i1` "stop"; then
   commits, where one solution of a nondet goal is wanted, in `cc_multi`
   calls, conditions, negations and the collection of all solutions; then
   nondet lambda expressions, closures, methods and word copies. Done:
   disjunctions with at most one solution or in committed-choice contexts,
   and `cc_nondet` procedures; nondet and multi procedures, their calls,
   disjunctions, switches and if-then-elses with more than one solution,
   commits in committed choice procedures and goals with no outputs,
   conditions with more than one solution (soft cuts), and nondet and
   multi lambda expressions, closures and higher-order calls. Next, in
   lock step with the library they need (decided 2026-11-06): clauses for
   one mode (item 2) and `list` (step 6 (c)), then last call modulo
   constructor, at every optimization level, so that `list` runs on long
   lists as mmc's does (design document, Lowering, "Deterministic and
   semidet code", "Last call modulo constructor"), and the collection of
   all solutions, `merk.aggregate` and the library's `solutions` (design
   document, Lowering, "Nondeterministic code", "Collecting solutions"),
   all done, and then nondet methods and word copies of nondet procedures,
   done too, which ends this item; next is item 2. Closures of methods are
   still reported as not yet implemented.

2. **What mode analysis does not check yet,** which code generation now
   reports: clauses for one mode, trace goals, and `try` and `atomic`
   goals. Done: clauses for one mode, taken before the collection of all
   solutions (decided 2026-11-06), as `list` needs them for modes such as
   `reverse(out, in)`, and `solutions/2` needs `list`; and trace goals,
   but for their `state(M, !S)` parameters, which wait for mutables
   (design document, Mode analysis, Determinism analysis and Lowering,
   "Trace goals"). Next: `try` and `atomic` goals.
3. **Open types,** `open(T)` and `closed(T)`: the `any` inst, variable
   cells and the trail. Built 2026-11-21 and 2026-11-22, ahead of item 2's
   `try` and `atomic` goals, by the user's decision: open types are central
   to the language's design (design document, "Open terms as built"; what
   is left, below).
4. **Exceptions,** `throw` and `catch` with `invoke` and landing pads
   (design document, Lowering, "Exceptions"), which also undo through the
   trail.
5. **Polymorphism's leftovers:** calls with hidden arguments, existential
   types in methods, closures and `foreign_proc`s, closures of methods,
   and unifications of terms with `string` or array arguments.

**The `char` module** is compiled (2026-11-07), and `string-errors.m`
checks the string module's errors for NUL and surrogate code points.

Then steps 6 (d), (e) and 7; (c), `list`, came within item 1, before the
collection of all solutions. `-fstub-unimplemented` goes when the library
needs it no longer.

## Remote handles and TCP

Route step 1, "Between them" (design document, "The route there"): node 1
sends to a mailbox of node 2 over TCP, and node 2 replies to a handle that
came in the message. Decided 2026-11-07: a registry of names, and matching
types first. Erlang's distribution has decades of commercial use, so it is
followed wherever typed mailboxes do not call for something else.

**What Erlang does** (Erlang reference manual, "Distributed Erlang"; ERTS
User's Guide, "Distribution Protocol"):

- A node is named `name@host`. On each host a daemon, EPMD, on port 4369,
  maps node names to the ports where the nodes listen.
- Connections are made implicitly, the first time a node's name is used,
  and are transitive by default: a node connects to the nodes its peers
  know. Hidden nodes connect only explicitly.
- Authentication is a shared cookie, never sent: each side sends a random
  challenge and checks the other's MD5 digest of the cookie and the
  challenge. The manual calls it "not entirely safe", vulnerable to
  takeover, and points to TLS distribution. Traffic is in clear text
  otherwise.
- Registered names are local to a node. `{Name, Node} ! Msg` sends to one
  with no lookup, as a `REG_SEND` control message followed by the payload in
  the external term format. Frames have a 4-byte length after the
  handshake. `global` registers names across the cluster.

**What we take, and what differs:**

- **Lookup instead of sending to a name.** A mailbox is typed, so
  `lookup` checks the message type's fingerprint on node 2 and returns a
  handle, which sends use from then on. A mismatch is an error when the
  mailbox is obtained, not a failed decode later. Erlang needs no check, as
  any term can go anywhere.
- **An address instead of EPMD,** for now: `connect("host:port", ...)`. Node
  names and discovery come with node ids mapped to transports (design
  document, Handles, routing and places).
- **Explicit connections, not transitive.** A handle of a node this one is
  not connected to, which a third node sent, is dropped by `send` for now.
  Erlang's implicit and transitive connections need discovery first.
- **A cookie, and secrets too.** As in Erlang, a connection is accepted only
  if both sides prove they know the cookie, by answering each other's random
  challenge, and the cookie is never sent. The digest is HMAC-SHA-256 rather
  than Erlang's MD5, which its manual calls "not entirely safe". The cookie
  comes from `MERK_COOKIE`, or else `~/.merkurius.cookie`, made at random
  if it is missing, as `~/.erlang.cookie` is. A registered name is public to
  the nodes that pass, as in Erlang; any other mailbox is reached only
  through its handle's secret. TLS is a later addition to the handshake,
  which carries a version for it.
- **Ticks,** as Erlang's: a connection with nothing to send for a quarter of
  the tick time sends a tick frame, and one that hears nothing for the whole
  tick time, 60 seconds by default as Erlang's `net_ticktime`
  (`MERK_TICK_TIME`), is closed as lost. TCP alone may not notice a peer
  that vanished for hours.
- **Simultaneous connections** end with one, as Erlang's do, but decided
  differently. Erlang decides during the handshake, by the names the nodes
  connect by; our ids are learned only in the handshake, and a node that
  lost its connection must be able to make a new one before the other has
  noticed. So the node with the greater id decides, after the handshake:
  the newest connection is current, whoever started it, and it says so
  with an `up` frame, which the other answers with `ack`; each then stops
  writing on the connections decided before it, leaving any not decided
  yet, which the deciding node is about to make current (stopping those
  lost 2 of 1200 rounds of the test under load to nodes that disagreed on
  the current connection), and a message on the current one is
  delivered only once the older ones are read to the end, so the order
  between two nodes holds across the change (`runtime/node.cpp`).
- **Frames** have a 4-byte length and a kind, as Erlang's, and the
  payload's encoding is ours (design document, Wire format).

**The library** (`process`):

```mercury
:- type node.
:- pred this_node(node::out, io::di, io::uo) is det.
:- func node_of(mailbox(M)) = node.
:- pred register(string::in, mailbox(M)::in, maybe_error::out,
    io::di, io::uo) is det.
:- pred unregister(string::in, io::di, io::uo) is det.
:- pred lookup(node::in, string::in, timeout::in,
    maybe_error(mailbox(M))::out, io::di, io::uo) is det.
    % Step 3:
    % Listens on "host:port"; port 0 picks one, which is returned.
:- pred listen(string::in, maybe_error(int)::out, io::di, io::uo) is det.
:- pred connect(string::in, maybe_error(node)::out, io::di, io::uo) is det.
```

`register` is an error, as Erlang's `register/2` is, if the name is taken,
if the mailbox has a name already, or if it is closed or another node's;
closing a mailbox removes its name. `lookup` fails with an error for an
unknown name, a type mismatch, and from step 3 a lost connection or the
timeout. Until step 2's fingerprints, a local lookup compares the
type_infos.

**The handle** becomes `mailbox(NodeHigh, NodeLow, PlaceAndSlot,
Generation, Secret)`, five words: a 128-bit node id chosen at random when
the runtime starts, the place in the top 16 bits of a word whose other 48
are the slot, the generation, and a 64-bit secret chosen at random when the
mailbox is made. A local handle is a value as before (the invariant of
chunk 2). The incarnation number goes until node ids outlive a run.

**The runtime** (`runtime/node.cpp`, POSIX sockets and threads, no C++
standard library):

- **Threads.** `listen` starts a thread that accepts connections. Each
  connection has a reader thread, which decodes frames and queues each
  message in its mailbox, as a local send does. A `send` to a remote handle
  encodes in the sending thread and writes the frame under the connection's
  lock, so a full socket holds the sender back.
- **Handshake.** Magic `MERK`, version 1, the node id and a random
  challenge of 32 bytes from each side; then each sends the HMAC-SHA-256,
  under the cookie, of a label, the other's challenge, its own id and the
  other's, and checks the other's answer to its own challenge, in constant
  time. The ids in the answerer's order keep an answer from serving on
  another connection, as when an attacker relays a node's challenge back
  to it. A mismatch refuses the connection, "the other node has another
  cookie". Each side learns the other's id; a connection to
  oneself is refused, and of two connections between the same nodes one is
  kept, as above.
- **Frames.** `message` (the whole destination handle, node id included,
  then the payload), `lookup` (a request number, the name, the type's
  fingerprint), `found` (the request number, a handle or an error),
  `tick`, and `up` and `ack` for simultaneous connections. A message's header has a fixed size, so the device can write it.
- **Routing** has one entry, a destination handle and an encoded payload,
  which a remote `send` calls after encoding, a connection's reader calls
  for each message, and the device's bridge will call for the device's
  messages: a mailbox of this node's host is decoded into its queue, one of
  another node goes to that node's connection, and one of a place this node
  does not have is dropped, as for a closed mailbox. A local `send` on the
  host still copies without encoding.
- **Delivery.** A message for a closed mailbox, or with the wrong secret,
  is dropped, as a local send to a closed one is. A lost connection fails
  the lookups waiting on it and drops later sends to its node; `down`
  messages come with monitors. A frame that does not decode closes the
  connection.

**The wire format, first version:**

- **Encoding.** A value is walked by its type_info, as the copy is, into
  items of 8 bytes, little-endian: an int, of any size, or a char as its
  value, a float as its bits, a string as its length and then its bytes,
  padded to 8, an array as its length and then its elements, or, for a
  narrow array ((s2) narrow array elements), its elements' bytes, padded
  to 8, and a
  constructor, a tuple's too, as its functor number and then its arguments.
  So no value takes less than an item, which bounds an array's length by
  the bytes left. No addresses, no word size, no tag layout. Done in step 2
  (`runtime/encode.cpp`); `test/CodeGen/encode-checks.m` has golden
  encodings, which a device's encoder must give too. Rejected: varints, as Erlang's small
  integers are, which save space on small numbers but make a GPU branch on
  every element, and keep an array of numbers from being one run of bytes
  (below).
- **Decoding** walks the receiver's type_info for the mailbox, checks every
  functor number, length, integer's range, string and padding against it,
  and builds the cells in a fragment, as a local send does. The encoding
  has one form for each value, so what decodes encodes to the same bytes,
  which the unit tests check on random input. A value may nest 10000 deep,
  but for a constructor's last argument of its own type, as a list's tail,
  which is a loop; step 3's reader threads need the stack for that.
- **Fingerprints.** A type's fingerprint is SHA-256, cut to 128 bits, of a
  description of it in the encoding's items: each type constructor by its
  module (empty for the builtin types), name and arguments, and the first
  time one of constructors is met, its definition, each functor's name,
  arity and argument types, with type parameters by number, through every
  type reachable from it. Types are told apart by name, as a program may
  have more than one descriptor for one. `lookup` sends it, so functor
  numbers mean the same on both sides; it is computed at each lookup,
  which is rare, rather than cached. Type tables and
  translation by functor name, which let definitions differ, come later as
  a connection record, without changing how a value is encoded.
- **Not yet:** existentially typed constructors and closures, which the
  local copy rejects too, open terms and back-references.

**What the GPU's side needs from this** (design document, GPU processes,
Handles, routing and places, Send and receive in a target region). The
device is the first slice's sender, so the formats are made for it now:

- **Encoded once, at the source.** A message from a GPU of node 1 to node 2
  is encoded on the device, by code that generation specializes at the
  message type, and the host's bridge and every later hop forward the bytes
  without decoding them (Opaque payloads at relays). So the encoding is
  what specialized device code can write: items of fixed size, with no
  varints. The runtime's encoder, driven by type_infos, and the compiler's
  specialized one must give the same bytes, which a test compares.
- **Arrays of numbers are one run.** An `array(float)`, or an
  `array(uint8)`, encodes as its length and then its elements as they are
  in memory, on the little-endian
  machines we target, x86-64 and AMD and NVIDIA GPUs, so encoding and
  decoding it is one copy. The benchmarks' messages are such arrays, and
  later a payload in device memory goes to the NIC by RDMA with no copy at
  all, which needs it contiguous.
- **The frame names the place.** The device's bridge, or node 2's host for a
  mailbox on its GPU, routes by the handle's place, so the message frame
  carries the whole handle, and its node id too, so that frames can go
  through relays later without changing.
- **One routing entry,** above, which the bridge calls as a TCP reader does.
  Until the bridge exists, a message for a GPU place of this node is
  dropped, as one for a place it does not have.
- **Secrets and generations of the device's mailboxes.** A device has no
  source of random numbers, so the host gives a region a random key at
  launch, from which the device makes its mailboxes' secrets, by a keyed
  hash of a counter. Generations must not repeat between launches, as
  mailboxes of an ended region must stay dead (Send and receive in a target
  region), so the host keeps each place's next generation. Designed with the
  device's runtime; nothing here rules either out.
- **Handles are flat,** five words, so they map into a region `to` as any
  value, and the device compares their node and place with its own, which
  the host passes at launch.
- **The transport between device and host,** from a survey of LLVM's
  offload library (2026-11-07):
  - libc's GPU RPC, which the plan builds on (design document, GPU
    processes), is started by the device only, and carries 64 bytes per
    lane per round trip. A program can add its own operations to it, with
    `__tgt_register_rpc_callback`, but a handler runs on the host's one
    server thread, which also serves `printf` and `malloc` for every
    device, so it must not block. So RPC carries control only: "a message
    is ready", "make a mailbox", and the like.
  - Messages go through rings in host memory that both sides map, from
    `llvm_omp_target_alloc_host`: fine-grained on AMD GPUs, pinned on
    NVIDIA ones, and coherent with a running kernel under system-scope
    loads and stores with fences. A ring with one writer and one reader
    and separate head and tail needs no atomic operations across PCIe.
  - So a device place's mailbox queues live in that host memory, not in
    the device's: the host's bridge reads and writes them directly, and a
    message from the host to a device mailbox is written there with no
    RPC at all. The device polls them with `__gpu_thread_suspend` between
    looks.
  - gfx1030 has no XNACK, so there is no unified memory: everything both
    sides touch must come from that allocator.
  - Still open, for the GPU step: whether a doorbell that wakes the
    host's thread needs PCIe atomics on a discrete gfx1030, when a
    registered callback takes effect, and the throughput of one lane. The
    host can poll the rings until then.

  None of it changes the formats above: the encoding is items of fixed
  size, which a ring holds as bytes, and the routing entry is the bridge's
  as it is a TCP reader's.

**Tests:**

- Unit tests of the encoding: round trips of the descriptors' kinds, and
  hostile input (truncated, wrong functor numbers, huge lengths) rejected
  without a crash; later a fuzzer on the decoder.
- Runtime tests: two programs over loopback, started by a lit script that
  passes node 2's port to node 1, ping-pong with reply handles, a lookup
  of an unknown name and of a mismatched type, and node 2 closing its
  mailbox.
- `process-checks.m`'s model and round trips, run again with the mailbox
  on another node.

**Steps,** each its own commit:

1. Handles with node, place and secret, still local; `register` and a
   local lookup.
2. The encoding and fingerprints, with unit tests, used by nothing yet;
   SHA-256, which the fingerprints need, checked against FIPS 180-4's
   examples. Done.
3. `listen`, `connect`, `lookup` and remote sends, with ticks and
   simultaneous connections; the loopback tests. Done:
   `test/CodeGen/process-remote.m`, whose driver runs two nodes over
   loopback, and stops one with SIGSTOP to see it lost within the tick
   time, and runs twenty rounds of two nodes connecting to each other at
   once; `lookup`'s errors besides step 1's are "not connected to the
   node", "the connection to the node was lost" and "the node did not
   answer in time".
4. The cookie: HMAC-SHA-256 in the runtime, checked against RFC 4231's
   test vectors, and the challenges in the handshake, with a test
   of a node with the wrong cookie refused. Done: `HmacSha256Test` has
   RFC 4231's seven cases, and `process-remote.m` a node with another
   cookie, the cookie file made with mode 0400 and used, its first line as
   the cookie, and the errors of a file others can read, an empty one, an
   empty `MERK_COOKIE` and no `HOME`, which `listen` and `connect`
   report. The driver gives each node a temporary `HOME`. Not yet: TLS,
   which the version leaves room for.

## The device's side of the first slice

Done, on 2026-11-08: the design and why alternatives were rejected are in the
design document, "The device's communication, as built", and its numbers in
"Measurements". Comments in the code cite these steps and decisions:

- Decision 1, the transport: opcodes of our own. Decision 2, the mailbox on the
  host, later shown through a ring. Decision 3, scalar messages first, then
  arrays. Decision 4, a receive takes the first message. Decision 5, encoding
  on the host.
- Steps: 1 handles into regions; 2 send; 3 receive; 4 the first slice; 5 the
  first benchmark; 6 arrays of scalars, with the arena and the bandwidth
  benchmark; 7 the ring in host-pinned memory, the spin, and GPU to GPU.

Still open:

- **Two real machines,** two GPUs and a real network. So far two processes over
  loopback on one GPU.
- **Several GPUs in a node:** regions on them at once, through `omp.parallel` or
  Merkurius processes with the scheduler, with `device(N)`; each GPU as a place,
  with a place table and a stable identity; a path between GPUs of a node that
  does not go through the host.
- **A send that does not wait for the host,** about 12 µs of a round from the
  GPU with the wait on the ring; needs another way to keep sends in order
  (The send ring, below).
- **Streamlining a node's start-up.** `listen` and `connect` are explicit, with
  a "host:port", and the benchmarks print a port for a script to pass on. As in
  Erlang, a node could have a name, a discovery step like `epmd`, and connect on
  first use. The handle has a node id rather than an address, so this goes
  underneath `send` and `receive`, and `listen` and `connect` stay as the layer
  it is built on.
- **The second copy of a sent array** on the host.
- **From the device straight to a network card,** not designed.
- **`target nowait`** is not supported, decided 2026-12-06 (design document,
  Target regions, "No if and no nowait"): a target region ends before the
  goal after it, and GPU processes give the asynchrony.
- **A GPU runtime of our own,** persistent kernels with a scheduler of GPU
  processes, is to be designed.
- **Unified shared memory** for arrays (design document), and the ring's cost on
  an APU, not measured.

## The send ring

Proposed 2026-11-08; not agreed yet. A one-word send from a device is an RPC
round trip, as it waits for the host to queue the message. That is 7.5 µs at
the floor, and most of the 12 µs that a GPU costs over a CPU in a round between
nodes, with the wait on the receive ring.

**Why a send waits today:** so that a region does not end before its messages
are queued, and so that two sends are not served out of order on two ports.

**Proposed:**

- **A ring for each device, in host-pinned memory,** that the device writes and
  the host drains. One ring keeps a device's sends in order. A slot has the
  handle's five words, the type's key, the message, and a full flag written
  last. The device reserves a slot with an atomic add, as several teams may
  send; a full ring makes the sender wait.
- **A send returns when its slot is written.** That is about half of the 2 µs
  round trip through host memory, where the RPC took 7.5.
- **A drain thread on the host,** started with the first region that sends. It
  calls `merk_mailbox_send`, so the encoding and the TCP write leave the
  plugin's server thread too.
- **The drain thread spins and then sleeps,** as the host's other waits do. A
  device cannot wake a host thread directly, so the ring has an `asleep` word,
  and a sender that finds it set makes one RPC (a new opcode) to wake the
  thread.
- **The end of a region drains.** `merk_region_exit` waits until the region's
  device's ring is empty, so messages are queued when the region has ended, as
  now.
- **An array send drains first.** Arrays stay RPCs, and the callback empties the
  device's ring before it handles one, so a word and an array keep their order.

**What it costs:** a host thread for each device with sends, up to a core while
it spins. **What it gains** is not measured: perhaps 5 to 8 µs of a round for
each GPU, and fewer jobs for the one server thread. A prototype should measure
that before the rest is built.

**To decide:** whether a send may return before the message is queued. A send
to a closed or unreachable mailbox is dropped either way, so a program cannot
see the difference, apart from the order against what the device reads from
host memory by other means.

**Prototype, measured 2026-11-08, and put off.** One device's word sends through
a ring in host-pinned memory, with a drain thread that spins without sleeping.
Five alternating runs, 20000 rounds, µs a round, the median with the RPC and
with the ring: GPU and a thread of its node 21.8 and 18.2; GPU and node 2's
`main` 38.2 and 32.9; GPU and GPU between nodes 49.4 and 39.0. About 5 µs for
each GPU. The user decided to hold it until the scheduler is designed, since
that decides how the host's threads are used, and draining may become one of its
jobs.

**Measured again 2026-11-08, on a5efa6819f86, with the scheduler.** The same prototype,
nine alternating runs, 20000 rounds, median µs a round with the RPC and with
the ring: GPU and a thread of its node 13.29 and 13.48; GPU and a process of its
node 13.22 and 12.61; GPU and node 2's `main` 31.96 and 26.41; GPU and GPU
between nodes 41.39 and 36.37. So nothing within a node, and 5 µs between
nodes, 12 to 17%, with a host core spinning. Not yet decided. That only the
rounds between nodes gain suggests that what helps is the TCP write leaving the
plugin's server thread, not the ring; that is not tested. A cheaper test of it:
the server's callback hands a send to another node to a thread, with no change
on the device.

**That test, 2026-11-09, on b4d7d9366528: the TCP write is not what helps.** The
server's callback queued a word send to another node for one thread, which made
the `merk_mailbox_send` call; the device still waited for the RPC's answer. Nine
alternating runs, 20000 rounds, median µs a round, with today's path, a thread
that spins, and a thread that spins for 50 µs and then sleeps: GPU and node 2's
`main` 31.73, 30.70 and 31.00; GPU and GPU between nodes 40.75, 44.65 and 44.10.
So at most 1 µs against a CPU partner and 3.5 to 4 µs worse between GPUs, and no
reason to move the write. What the ring gains between nodes is therefore not
explained, and the ring stays undecided.

## Before the collector

What has to be done before garbage collection (design document, Memory
management, and Lowering, "GC metadata and safepoints"), and what the scheduler
left open (design document, Processes and scheduler).

**Needed first.** Decided 2026-11-08 to leave these until processes ran:

- Freed so far: when a process ends, its heap's chunks and the fragments of the
  messages it read; a mailbox that closes frees its unread messages, unless a
  device's ring may have shown them; a dropped send frees its copy. Still kept:
  everything a live process has allocated or read, which is the collector's
  job, and a monitor's copied function, an array a device gave, messages a
  device's ring took, and what a thread that runs no process allocates.

**Left open by the scheduler:**

- A compile option that leaves out what only preemption needs, for programs
  that do not spawn.
- A monitor of a GPU process reports that it is not supported yet
  (Failure: monitors across nodes and places, and recovery in place, step
  4); monitors across nodes are done (step 2).
- A send to another node holds its worker while its socket is full.
- Regions on several devices at once need a machine with two GPUs to run.
- About 2 µs of the cost of a receive with a timeout remains, with several
  workers, unexplained (design document, Measurements).

## Heap pointers in an address space of their own

Proposed 2026-11-08; not agreed yet. The collector's next step (design document,
Lowering, "GC metadata and safepoints"). `RewriteStatepointsForGC` finds roots by
type, so a heap pointer has to look different from the other pointers a frame
holds. Nothing runs differently: this change must not alter a program's
behaviour, and it is measured against nrev because it could change what LLVM's
optimizer does.

**Checked 2026-11-08,** with hand-written IR through `opt -O2`, the statepoint
rewrite and `llc`, on `x86_64` with `ni:1` in the data layout. All of these came
through correctly:

- A tag added by a GEP is relocated as a pointer derived from the cell. The
  rewrite rematerialises the GEP after the call.
- `llvm.ptrmask` removes a tag and tests one.
- An integer in a word by `inttoptr` is its own base, so a word may hold one.
  The rewrite's source says this is deliberate.
- A phi of a heap term and a static term, the latter an `addrspacecast` constant.
- `musttail` with `"gc-leaf-function"` stays a tail call.

Found by reading the rewrite: a non-constant `addrspacecast` to a heap pointer
is an assertion ("unsupported addrspacecast"). So nothing may be cast into the
address space at run time. The ways in are a load, a call's result, an
`inttoptr` and a constant.

**What changes:**

- **The types.** A term, an array, a string, a closure, a type_info, a
  typeclass_info and a word that may hold one of those are `ptr addrspace(1)`.
  Continuations, environments, frame slots, descriptors and the runtime's own
  records stay in address space 0. One function in lowering says which, and it
  answers address space 0 on a device: there, address space 1 means something
  else (AMDGPU's global memory), and a device has no collector.
- **Allocation.** The heap's `next` is loaded as a heap pointer, so that the
  bump is a GEP from it. `merk_alloc_slow` returns one.
- **Tags.** Adding a tag is a GEP and removing it a GEP or `llvm.ptrmask`, not a
  round trip through an integer. Reading a tag may stay `ptrtoint`, as the
  integer is not made into a pointer again.
- **Words.** `merk.word` lowers to `ptr addrspace(1)`. An integer goes in by
  `inttoptr` and a float through an `i64`.
- **Static terms.** A reference to one in code is a constant `addrspacecast`.
  Static data holds plain addresses in address space 0, which are only bits
  there.
- **Calls into C.** A foreign call, which may be inlined from the module's
  foreign code, and `strcmp`, which the optimizer knows by name, take address
  space 0, by an `addrspacecast` on the way out. A heap pointer coming back is
  an `inttoptr` of its bits. The runtime's own functions are in other objects,
  so they are declared with heap pointers and need no casts.
- **OpenMP on the host.** A region's and a loop's outlined arguments and maps
  stay in address space 0, cast at the boundary as for C, since Flang's and
  OpenMP's lowering assume it. Collection during a region is a separate
  question (below).
- **The data layout** gets `ni:1` on the host (D1). The back end insists on its
  own layout, so `EmitCode` puts that back after the optimizer.

**Built, pieces 1 to 3, 2026-11-08.** Piece 2 went into piece 1, since nothing
compiled without it. In piece 3:

- A word on the host is a heap pointer; on a device it stays an `i64`.
- A number in a word is an `inttoptr` of its bits, which the rewrite takes as its
  own base.
- An array of numbers still loads and stores its elements as integers, so that
  loops over arrays do not go through pointers. Rejected: elements as words,
  which would have put an `inttoptr` in every array loop.
- A foreign call takes and gives a word as an integer, as C's `MR_Word` is one, so
  that the call matches the definition it is linked with.

**Not in this:** statepoints themselves, `!merk.ref` as a cell and an offset, and
the frame slots.

**Pieces,** each its own commit, with nrev measured after 1 and after 3:

1. The types, allocation and tags, with words still `i64`: a word is
   `ptrtoint` of a term and `inttoptr` back, marked Temporary.
2. Static terms and the C and OpenMP boundaries, which piece 1 needs in part.
3. Words as heap pointers, which removes the Temporary conversions.

About 42 test files name a pointer in their CHECK lines, and those lines change
spelling; piece 1 is mostly that.

**To decide:**

- **D1, decided 2026-11-08: use `ni:1`.** It tells LLVM that it may not turn these pointers
  into integers on its own, as by rewriting a load and a store of a pointer as
  integer ones, which would hide a root from the rewrite. It may also stop some
  folds, which nrev would show. Proposed: use it, since a missed root is a
  memory error that shows up rarely, and a lost fold is a number that can be
  measured.
- **D2, decided 2026-11-08: a process does not collect while it is in a parallel
  or target region,** and its heap grows instead. Regions rarely allocate, what
  they use is nearly always arrays, and other parallelism is done with
  processes, which the collector handles.

**Risks:**

- **Code quality.** Vectorization and some of InstCombine treat non-integral
  pointers more carefully. Polymorphic code is the most exposed, since a float
  or an integer in a word goes through a pointer.
- **The size of piece 3.** Every place that treats a word as an integer has to be
  found, and an `i64` that remains is a root that is missed once the collector
  exists: nothing in this change would show it. The collector's stress mode has
  to cover that, by collecting at every safepoint.

## Statepoints and stack maps

Agreed 2026-11-08. The collector's next step, after heap
pointers got their address space. The design document's "GC metadata and
safepoints" settles roots in frame slots, `musttail`, holes and walking the
stack. This section adds what it leaves open.

**The gap: the type of a root.** Cells have no headers, so the collector traces
a root by its type (Memory management). The design says that type comes from the
stack maps, but a stack map says only where a value is. `RewriteStatepointsForGC`
decides what is live after the optimizer has run, when the merk types are gone.

**Proposed: each safepoint call carries a `deopt` bundle of what is live across
it, with a type before each value, made while the merk types are known.** A
backward liveness pass over the structured merk form, before lowering, annotates
each call and allocation. Lowering emits `[ "deopt"(i64 type, ptr addrspace(1)
value, ...) ]`. After the rewrite, a pass turns each statepoint's bundle into a
table that says, for each entry of `gc-live`, its type, and for a polymorphic
root, which `gc-live` entry or frame slot is its `type_info`. The values
themselves leave the bundle, so nothing extra is kept in the stack map.

Checked 2026-11-08 with hand-written IR through `opt -O2`, the rewrite and `llc`:

- Inlining joins the bundles, the caller's first, which is what the frames that
  the inlined call stands for need.
- The values in a bundle are relocated like any other live value.
- A tagged term can reach `gc-live` as its own base, so the collector takes
  tagged roots.

**Inlining needs every safepoint call to have a bundle, even an empty one.** The
inliner adds the caller's bundle only to calls that already have one (checked in
`InlineFunction.cpp` and with `opt`). A call in tail position that is inlined stops
being a tail call, and the caller's frame is live under it, so:

- A `musttail` call gets an empty bundle, `[ "deopt"() ]`, and so does any other
  safepoint call with nothing live across it.
- Leaf marking happens after the optimizer, on the calls that are still `musttail`,
  and the bundle comes off those. Marking a `musttail` before the optimizer would
  leave an inlined one with no safepoint at all, and the caller's roots lost.
- A bundle holds a `type_info` as a value, not an index, as inlining a polymorphic
  callee turns it into the caller's value or a constant. A constant is not in
  `gc-live`, so the table must be able to name a static `type_info` too.
- After the rewrite, a root in `gc-live` that no bundle names is a compile error,
  not a guess. That catches what this list has missed.

Rejected or worse:

- **An identity intrinsic, `merk.typed(value, type)`, at every definition.** Every
  load and call result would be opaque to the optimizer, on the hot paths. A
  bundle is only on calls, whose values are live anyway.
- **Metadata on loads and calls, recovered from each root's definition.** GVN and
  others drop metadata they do not know, and a moving collector cannot be
  conservative about a root with none.
- **Liveness of our own and hand-made statepoints at lowering.** LLVM's optimizer
  would then see statepoints from the start, which it handles badly.
- **Cell headers,** rejected by experiment E7.

**Which calls are safepoints.** A process's heap is collected only by that process,
so a call is a safepoint only if a collection can happen under it:

- A call of Mercury code, known by `tailcc`, direct or through a pointer.
- `merk_alloc_slow`, which is also where preemption takes effect.

Every other call is marked `"gc-leaf-function"`: foreign code, the runtime's
functions and libomp's. A runtime function that allocates, as `merk_array_new`
does, grows the heap and does not collect. Every `musttail` is a leaf too. Blocking
in a receive is safe, since other processes do not touch this heap. Nothing in C
calls Mercury except a process's entry and OpenMP's outlined regions, so the walk
stops at those.

**In regions (D2):** outlined functions get no `gc` attribute, so they are not
rewritten. A process in a region has collection turned off, and a team thread has
no process to collect.

**Pieces,** each its own commit:

1. Built 2026-11-08: `!merk.ref` as the cell's pointer and the hole's offset, with
   no runtime change. nrev did not change.
2. Built 2026-11-08: the liveness pass (`lib/CodeGen/Liveness.cpp`) and the bundles
   on calls and slow paths, still unused, so that their cost to the optimizer
   shows up alone. A `merk.live` before each safepoint holds the values, so that
   lowering's replacements follow them. It runs after last call modulo
   constructor, which looks for a call next to the cells it fills. `EmitCode`
   takes the bundles off for now. nrev did not change.
3. Built 2026-11-08, nrev did not change: the statepoint rewrite after the optimizer,
   frame pointers, leaf marking and each root's type in the stack map
   (`lib/CodeGen/Statepoints.cpp`). What it took beyond the plan:
   - The rewrite does not take an aggregate holding a heap pointer. Such a result
     crosses as i64, and the structs are split into scalars first.
   - It makes roots of a call's own arguments. One the bundle does not list is
     dead after the call, and gets index -1, which the collector ignores. It is
     not added to the bundle, which inlining would keep alive in the callee.
     What is loaded from static data gets -1 too.
   - A root the optimizer substituted for a listed one (the untagged cell for the
     tagged term, a phi over them) takes its type from the bundles of the whole
     function, through phis and relocations.
   - An integer word must not cross a safepoint as a pointer. `to_word` is opaque
     to the optimizer (`merk.word_of_bits`, an inttoptr again at the end of
     `OptimizeLLVMIR`). Rejected: `freeze`, which the optimizer moves onto the
     pointer and into aggregates; ignoring unlisted roots, which turns a missed
     real pointer into heap corruption instead of a compile error. Comparisons
     and `ptrtoint`s of pointers no bundle names read the bits at the definition.
   - Calls in OpenMP regions have the bundle `(i64 -2)` and are leaves, as an
     outlined region can be inlined into a function with safepoints. The
     collector must not run while a region does (D2), which piece 5 must enforce.
   - Programs link with `-no-pie`: the stack maps hold code addresses in a
     read-only section. `-z notext` keeps PIE, at the cost of a text relocation.
   - The table from a type's index to the type is emitted in piece 5.
   - Tail calls that LLVM found on its own are lost here, so any that matter must
     be `musttail` from lowering first.
4. Built 2026-11-08: environments in the frame as Direct locations. A statepoint's
   deopt state is the number of roots, a type's index for each, and then an index
   of a layout and an address for each environment. One listed is one the frame
   made (`merk.env_new`); one that is an argument is in a caller's frame. A call
   given an environment lists it, as the callee uses it. Slots `merk.env_set` has
   not filled hold null. Output slots are not listed: `merk.succeed` fills them and
   returns, and the caller reads them before any safepoint. Being in a bundle stops
   SROA taking apart an inlined environment; not timed.
5. In the runtime: the table built at startup, the stack walk, recording the last
   Mercury frame on calls into C, and a test mode that lists roots at a
   safepoint and checks each against its type. No collection yet.

   Split into 5a and 5b, agreed 2026-11-08.

   5a, built 2026-11-08: the table, the walk and the test mode, with monomorphic
   types (`runtime/roots.cpp`). `MERK_CHECK_ROOTS` walks the stack at each slow
   path, and checks each root against its type.
   - **D6, finding a module's table, decided 2026-11-08, changed when built.** Each
     module's table is in section `merk_root_types`, found by `__start_` and
     `__stop_`, and points at that object's own `__LLVM_StackMaps`, so link order
     does not matter and no record count is needed. A module with no statepoint has
     no table, or the symbol would be undefined.
   - **D7, the last Mercury frame, decided 2026-11-08: not recorded.** C++ enters
     Mercury only at the bottom of a stack (`CallClosure`, `merk_main`), so a walk
     follows frame pointers from `merk_alloc_slow` and ends at the first return
     address with no record. A foreign export would change this.
   - A statepoint's stack map has a pair for each relocation still used, in the
     order of `getGCRelocates`, so the type indices follow those, not `gc-live`.
   - A frame's stack pointer is computed from its frame pointer and the function's
     stack size, as a tail-calling callee may have popped arguments.
   - A function with a real bundle is Mercury code whatever its convention: main
     is inlined into `merk_main`.
   - A monomorphic term's entry is a static `type_info` built from its name. A
     word and a term with a type variable take `type_info`s (5b).

   5b: a polymorphic root's `type_info`. Built 2026-11-08.
   - MLIRGen emits `merk.root_type` notes, read and erased by `MarkSafepoints`; a
     bundle entry's header has the number of `type_info`s above the type's index,
     and they follow its value.
   - Instruction selection adds a location pair for each heap pointer in the deopt
     state that is not relocated, after the relocations, so the collector can
     update those `type_info`s. The type indices cover those pairs too.
   - A note goes in the region that defines the value. Outlining captures the
     `type_info`s with the value and notes it again in the continuation; a value
     converted to or from a word shares its note.
   - No type comes from code that nothing uses (2027-01-01). `EraseUnusedOps`
     removes every op that nothing uses and that has no effects, by MLIR's greedy
     driver with no patterns: after generation, in lowering before the passes that
     count uses (the free pass, last call modulo constructor), and before
     `MarkSafepoints`.
     - Failure is an effect, on a resource of its own that is not memory
       (`merk::FailureResource`). `merk.fail`, `merk.guard`, a negation and a
       switch with `can_fail` write it, and an op holds its regions' effects. So
       MLIR's `isOpTriviallyDead`, and any standard pass that uses it, keeps a
       test that binds nothing.
     - A note writes `merk::NoteResource`, not memory. `LastCall`'s `Movable`
       moves a call only past ops whose only effects are notes. A test stays
       after the call, as the strict sequential semantics has it; until
       2027-01-01 a switch that could fail, with cases that bound nothing, was
       moved, and a call that threw before it failed instead
       (`Conformance/semantics/run-tests-after-calls.m`). Without this, a dead box of a flat
     union was left at each send, each spawn of a known body made its closure
     twice, and dead coercions were what typed some roots. A type that is
     known only that way is now a note with a type, `merk.root_type %w : ... ()
     as T`:
     - MLIRGen notes it where a value back from its word is the word again.
     - Outlining notes it for a captured word.
     - The Form* ops of messages and mailboxes take the goal's concrete values
       (`AsGoalHad`), not the library's polymorphic ones.
     - Notes are declared to write memory, so that they are not trivially dead;
       `LastCall`'s `Movable` skips them.
   - An environment's layout holds, for a polymorphic field, the positions of the
     `type_info`s among its captures. Accumulator and result slots get theirs from
     outlining (`slot_infos`).
   - `ListLiveRoots`, before the LLVM rewrite: inlining can keep a value live past a
     safepoint whose bundle does not have it. It is listed there, with `type_info`s
     from another bundle of the function. Where branches had different ones, a phi
     or select of them is made.
   - A root the rewrite adds that no bundle lists, of a polymorphic type, is a base
     kept for a pointer into the same cell. Its index is -2: the collector updates
     it and does not trace it, as the pointer into the cell is live there and says
     what the cell holds. The compiler does not check that this pointer is live; it
     follows from how the rewrite picks bases.
   - D5's compile errors, all "not yet implemented": a polymorphic root or
     environment field with no `type_info`s, a root the runtime cannot describe,
     and a live root with no type. The runtime check treats an undescribed root as
     a bad root, so no root is left unresolved.
   - Rejected: letting a missing `type_info` through and counting it at run time.
     It hid real gaps, such as the built-in `aggregate`'s accumulators.
   - These are consistency checks. Whether a description is right is tested by the
     root check, and by the collector running at every allocation.
   - **D5, naming a word's type variable, decided 2026-11-08.** MLIRGen puts the
     type variable on the operations and arguments that make a `!merk.word`, as an
     attribute, and the procedure says which value holds each variable's
     `type_info`. A missing one is a compile error. Rejected: `!merk.word<"T0">`, as
     a callee's `T0` is not its caller's, so every polymorphic call needs a cast.

The collector and the barrier, agreed 2026-11-08, each step its own commit:

1. Built 2026-11-08. A copying collector, one generation per process, with no
   barrier, and `MERK_GC_EVERY_ALLOC` to collect at every allocation at -O0 and
   -O2, or at every N-th with `MERK_GC_EVERY_ALLOC=N`, for programs too long for
   the first.
2. A nursery and an older generation, the remembered set, and the barrier on
   `merk.ref_store` and `array_set`. Open types' `bind` will use the same
   barrier (Open types: what is left).
3. The large object space, built 2026-11-08 ahead of step 2: an allocation with
   a block of its own is marked where it is, traced in place, and freed if
   unreached, so its address does not change. Then timing, with a call-heavy
   benchmark.

- What step 1 fixed about roots, which steps 2 and 3 rely on:
  - A stack map location is at the frame pointer in a frame that pushes call
    arguments, and at the stack pointer otherwise. Any other register is an error.
  - A value the bundle lists that is dead after the call has no relocation, but
    can be the only pointer with a type to a live cell. It gets a pair of its own,
    after the type_infos in the deopt state. The word for the number of pairs
    has the number of those above bit 32.
  - A root that is the untagged cell of a term has the term's tag in bits 56 to 58
    of its type word. A base that nothing lists is update-only, and those are
    updated after every typed root has gone.
  - A field whose type's arguments are all type parameters does not add to the
    chain of environments, or a long list costs its length squared. Polymorphic
    recursion, as `foo(T)` holding `foo(list(T))`, can still lengthen the chain.
  - A monitor's function is always copied into chunks of the monitor's, as it
    outlives the collections of the process that made it.
- **Copying made cheaper, 2026-11-22,** after open types step 7 found the
  collector copying a list cell for about 510 instructions (design document,
  Measurements, "The collector"):
  - A cell whose last field has its own type and whose other fields hold no
    pointers, as a `list(int)`'s, is copied along that field in a loop, with
    no pending work, kept environment or `Resolve` per cell. Other cells
    keep the pending stack, so a deep left-leaning tree still cannot
    overflow the C stack.
  - `FindFrom` tries the chunk it found last first. A cell of one or two
    words is copied inline rather than by `memcpy`.
  - Freed chunks of the heap's usual size are kept as the process's spares,
    up to what the next collection's allocations and to-space take, and
    reused. `main` sets malloc's mmap threshold to 32 MB and trim threshold
    to 64 MB. Without that, glibc mapped each 1 MB chunk on its own or gave
    the top of its heap back after each collection, and the page faults took
    more time than the copying had.
  - About 96 instructions a list cell remain, in one loop with no calls.
    Rejected: a tail loop for any cell, pushing its other fields. A list of
    pointers would then keep a pending entry for every cell of its spine.
  - `CodeGen/gc-loops.m` covers each path; `benchmarks/gc` has programs
    for the three cases the 2026-11-08 timings had, whose programs were
    not kept.
- **Step 2, deferred 2026-11-08.** Generations lose no correctness by waiting,
  and arrays, used destructively, stay put once large objects do. Timing will
  say when they are worth building. Barrier-needing features added before
  then (`bind`, mutables) should keep D11's rule, a type at each store. The plan
  as written: each process has a nursery, one
  contiguous block, and an older generation, the chunk list that step 1 collects.
  A minor collection copies what is reachable in the nursery into the older
  generation, with no aging. A major collection is step 1's. It runs when the
  older generation has doubled since the last major.
  - **D11, the barrier records a type.** Cells have no headers, so a remembered
    slot means nothing without the type of what it holds. The record is the
    slot, a count, the root table entry of the stored value's type, and its
    type_infos, as a safepoint has. Only the slow path uses them. Inline, the
    barrier tests that the value is in the nursery and the slot is not, two
    compares on the bounds in `merk_heap`. A store of a non-pointer type has no
    barrier. A polymorphic store with no type_infos in reach is a compile error,
    as a root is. Rejected: a type_info in each array's header, which changes
    every array's layout, the device's included, and does not help holes.
  - **D12, the same record for runtime array operations.** `fill`, `copy`,
    `resize` and `from_list` can write young pointers into an array that is not
    in the nursery. The compiler adds a range record after the call: the
    elements, their count and their type. Rejected: making the next collection
    major, which costs a major each time for arrays of terms.
  - **D13, a nursery that cannot be collected.** If it fills where no collection
    can run (no safepoint, a pinned process, an OpenMP team, or C++), the
    allocation takes an ordinary chunk and the next collection is major. Such
    a chunk's cells can hold nursery pointers no barrier saw, and the bounds
    do not recognize them as young. The end of an OpenMP team also makes the next
    collection major, as other threads' `merk_heap` is not the process's.
  - **D14, message chunks.** A minor collection leaves them alone, unpinned or
    not. A nursery cell or an older one may point into them, and a major frees
    them. Their size counts towards the next major. Rejected: treating them as
    young, as the barrier's bounds do not see them.
  - **Nursery size.** It starts small and doubles at each minor up to 1 MB, as
    the chunks do, so a process that allocates little costs little.
  - **Known cost, for step 3's timing:** each minor walks the whole stack, so
    deep recursion pays for its depth at each one. A stack watermark is the
    fix if the call-heavy benchmark shows it.

- **D8, copying first, decided 2026-11-08.** A barrier bug and a root bug both show
  as heap corruption, so the roots are proven with no barrier involved. Rejected:
  generations at once, which saves some code that is replaced but makes failures
  much harder to tell apart.
- **D9, allocation from C++, decided 2026-11-08.** It only grows the heap, as C++
  frames hold raw pointers. The next allocation from Mercury code collects.
  Array creation has a safepoint of its own before the runtime call, so that a
  loop that makes only arrays collects. A loop that allocates only in other C++,
  such as string concatenation, still does not collect until Mercury allocates.
  Rejected: registering C++ roots at each site, where one is easily missed.
- **D10, messages still in a mailbox, decided 2026-11-08.** The chunks of a message
  read but not taken are pinned until it is removed. It points only within its own
  fragment, so it needs no tracing. Values taken from it are copied out at the
  first collection after that. Rejected: the mailboxes as roots, which makes the
  collector walk the queues.
- A closure capture that cannot be described is a compile error, as the collector
  and the message copy walk a closure by its captures. There is no "unknown" mark
  any more.

**Decided:**

- **D3, the bundle, decided 2026-11-08.** As above. It is what the pieces rest on.
- **D4, how a bundle names a type, decided 2026-11-08.** Monomorphic types have a
  static descriptor, which a bundle names by an integer index into a module table,
  as a pointer would be a relocation in every stack map entry.

**Open, for piece 5: which `type_info` is a word's.** A `!merk.word` does not say
which type variable it is of, and a polymorphic term names its variable
(`list.list(T0)`) without saying which `type_info` holds it. MLIRGen knows both.
The word's type needs its variable, or each `merk.live` needs the pairing from
MLIRGen. For now a polymorphic root keeps all of the procedure's `type_info`
arguments live, which is the most the collector could need, so that the timing
of piece 2 is not too kind.

**Risks:**

- **Optimizer cost of bundles.** A call with `deopt` cannot be marked read-only or
  removed if unused. Pure Mercury calls that LLVM could delete stay. Piece 2
  measures that.
- **Lost tail calls** in piece 3, which would use stack rather than time.
- **Compile time and code size** of the table, one entry per live root per call.

## Collectives and direct GPU transfers

Proposed 2026-11-08, from a side discussion; not agreed, and nothing is built.
It adds to the design document's GPU processes (What the hardware offers;
Places say what they can do; What choosing among links adds), which already
cover moving a message between GPUs. What they do not cover is collectives.

**Checked in this tree, 2026-11-08.**

- MLIR has the `shard` dialect, with `all_reduce`, `all_gather`,
  `reduce_scatter`, `all_to_all`, `send` and `recv`, and an `mpi` dialect.
- LLVM's AMD offload plugin is built on ROCr, not HIP:
  `hsa_amd_memory_async_copy` and `hsa_amd_agents_allow_access`. Its
  `isDataExchangable` is always true, and `omp_target_memcpy` between devices
  reaches `dataExchangeImpl`.
- Our runtime has no peer mapping yet. It uses `omp_target_memcpy` only between
  host and device. Every queue is on the host.

**From the side discussion, not checked here.** To be confirmed against the
sources before anything depends on them.

- *APIs, lowest first:* ROCr; HIP peer access (`hipDeviceEnablePeerAccess`,
  `hipMemcpyPeer`, IPC handles); RCCL, with NCCL's API, over PCIe or xGMI within
  a node and InfiniBand, RoCE or TCP between nodes; rocSHMEM, put and get from
  inside a kernel, with GPU Direct Async or a host proxy between nodes;
  GPU-aware MPI.
- *Data center:* MI300X to MI355X are 8 GPUs per node, all-to-all over Infinity
  Fabric, about 1,075 GB/s per GPU on MI355X. MI455X moves GPU-to-GPU traffic to
  UALink over Ethernet. On MI250X, kernel loads and stores to a peer beat
  `hipMemcpyPeer`, as the copy engines cannot fill a multi-link connection.
- *Consumer Radeon:* PCIe only, with no bridge on current cards. Peer transfers
  need CPU-attached x16 slots and Resizable BAR, sometimes `iommu=pt`. Two R9700s
  measured about 28 GB/s one way. RCCL's peer path was reported to crash through
  the root complex on dual R9700s, and staging through the host about halves
  bandwidth. rocSHMEM lists Radeon cards as experimental.
- *MSCCL++:* four device-side primitives, put, signal, wait and flush, with the
  algorithms written above them. Reported up to 3.8 times RCCL's speed for small
  AllReduce on MI300X, after about seven weeks' work for one developer.
- *Licences:* MSCCL++ is said to be permissive; check before reusing it. The
  clean-room rule covers only Melbourne Mercury.

**RCCL's tables,** skimmed on GitHub 2026-11-08 (`ROCm/rccl`, whose default
branch is `develop_deprecated`, so development may have moved). `LICENSE.txt` is
BSD-style, with NVIDIA's, AMD's and an MIT-licensed part of Microsoft's;
`src/graph/rome_models.cc` has an MIT-style notice. Reuse keeps the notices.

- `src/graph/tuning.cc` has 8 tuning models: latency by hardware, algorithm and
  protocol (`hwLat`), `bwRatio`, tree and ring correction factors by the log of
  the message's size, and thresholds for protocols and channel counts. They
  calibrate RCCL's cost model for its own kernels and protocols, so the numbers
  do not carry over. The shape of the model does, and is close to the route
  table's lookup by source, destination and size class. The numbers can serve as
  a rough check on where our own crossovers fall.
- `src/graph/rome_models.cc` has known server layouts. They describe hardware
  rather than RCCL's speed, so they may be of use, for the servers AMD listed.
- `ext-tuner/example` has a tuner configuration for gfx950 and a script that works
  from performance data. Ours would likewise be measured on each target machine
  and generated.

**The proposal.** Build on what OpenMP offload and ROCr provide, and add what
RCCL would have provided, with no dependency on RCCL. It stays the benchmark to
beat. Most of RCCL is topology handling, tuning, the network path and robustness,
and most of that is either expressed by processes already or not needed yet.

- **Logical topology is the program's.** Who talks to whom, who holds which tile
  and who takes part are mailboxes and places. A group is a list of mailboxes,
  and a position in it gives what a rank gives, including the order that
  operators that do not commute need. A participant's end is seen by monitors.
- **Physical topology is a query.** Which GPUs share a link is a fact of the
  hardware, which fills in the place table's "which GPUs it can reach, over which
  link". ROCr is believed to report the link's type and bandwidth for a pair of
  agents; not checked.
- **Algorithms are chosen from few cases:** direct exchange over all-to-all
  Infinity Fabric, a ring or tree over PCIe, and within a node first, then between
  nodes. The operator and element type are known at compile time. The size may
  not be, so the choice is partly at run time, by size class, from a table
  measured on each target machine.
- **Processes plan, kernels carry the data.** A process message between GPUs costs
  about 40 µs today, through the host. Collectives over messages are the correct
  first version; the fast one has the processes set up the pattern, and kernels
  do peer stores.
- **What is added below OpenMP is small:** peer-mapped buffers, signal and wait
  with system-scope ordering, and the filled-in place table. OpenMP has no
  collectives across devices, and does not appear to expose mapping one GPU's
  memory for another's kernels. The plugin calls `hsa_amd_agents_allow_access`
  internally, so this needs ROCr called directly or a small plugin extension.
- **Collectives are in the language and in `merk`.** A parallel loop across devices
  can do its cross-GPU reduction in its own kernel, as tiles finish, which no
  library can do. Uniqueness makes in-place safe.
- **The network path is later, and is ours.** Without RCCL there is no fallback to
  it: the design's plan is libfabric, UCX or verbs under the node id, with TCP.

**What the first version of this proposal got wrong, and limits.**

1. *A collective on one participant is not pure.* `all_reduce(sum, A0, A)` with
   `A0::di` and `A::uo` returns something that depends on other GPUs' data, so
   it is not a function of `A0`, and `promise_pure` would be false. Either it
   threads `io`, as `send` and `receive` do, or it is an operation over the whole
   distributed array, inside a loop across devices, whose sequential meaning is
   an ordinary reduction. Only the second can be pure, and it is also the one
   that can be fused.
2. *Lowering to RCCL first was rejected* (the side discussion's first step). RCCL
   is a HIP library addressed by rank, and we have neither: our regions are OpenMP
   offload over ROCr, and programs name mailboxes, not ranks. Buffers from
   `omp_target_alloc` would have to be usable from HIP, which is unchecked.
   Collectives on messages over today's route are slower, but correct, need no
   new dependency, can be tested on this machine, and get faster when the route
   does.
3. *Use ROCr rather than HIP for peer access.* We already sit on ROCr through the
   plugin, and it is the layer that HIP's peer access is built on. Whether being
   one OS process avoids the crash reported on dual R9700s is a guess.
4. *The primitives are the route table's "peer store" hop.* Put, signal, wait and
   flush are what a mailbox ring in a peer's memory needs too (What choosing among
   links adds: where the queue lives, several senders, order, size). So build one
   transport, for messages first, as GPU-to-GPU messaging is the goal, and
   collectives on it (One message transport, with backends, below).
5. *Fusion needs loops across devices,* which do not exist. Regions run on one
   device each, and `device(N)` regions at once are scheduler step 8.
6. *A participant can die.* The design's recovery benchmark kills a GPU process
   during a halo exchange. A collective must end with an error rather than hang,
   which monitors allow and rank-based libraries do not offer.
7. *`shard` is built around sharded tensors,* and has no route to AMD peer
   memory. Worth a look as a level below `merk`, not to be assumed.

**Suggested order, for discussion.**

1. Collectives over messages, as library code, once GPU processes run with the
   scheduler (step 8). The halo exchange is the first user.
2. Peer-mapped rings between GPUs on one node, as the route's peer-store hop.
3. Loops across devices, and collectives as part of them, with fusion.
4. Compare with RCCL on real hardware, with a table measured there. Only then
   decide what to do about the network path.

**What we can test.** This machine has one RX 6950 XT, so no peer transfer can
run here. Steps 2 to 4 need at least two GPUs: two consumer cards for PCIe, or an
Instinct node for Infinity Fabric.

## One message transport, with backends

Proposed 2026-11-10, from a discussion; not agreed, and nothing is built. The
design document's route table has five kinds of hop (GPU processes, Places say
what they can do), and Collectives and direct GPU transfers, above, says to
build one transport for messages and put collectives on it. This makes that
concrete: one interface that every hop implements, a backend for each, and a
table measured on each machine that picks among them. No library is chosen once
for the whole program. RCCL's device API becomes one candidate backend among
several.

**RCCL's GPU-initiated networking** (RCCL 2.30 documentation, "Device API:
GPU-initiated networking", read 2026-11-10; not tried here).

- It is NCCL 2.30.3's device API, and marked experimental. A kernel holds an
  `ncclDevComm` and builds an `ncclGin` on one of its contexts.
- `gin.put(team, peer, dstWindow, dstOffset, srcWindow, srcOffset, bytes,
  ncclGin_SignalInc{n})` writes into the peer's window and increments a signal
  there. `gin.flush(ncclCoopCta())` makes the source reusable, but does not mean
  the peer can see the data: the peer waits on the signal for that.
  `ncclGinBarrierSession` is a barrier with a timeout.
- The host allocates with `ncclMemAlloc`, registers windows with
  `ncclCommWindowRegister(..., NCCL_WIN_COLL_SYMMETRIC)`, and makes the device
  communicator with `ncclDevCommCreate`. All three are collective.
- On AMD the only validated backend is a host proxy (`NCCL_GIN_TYPE=2`): the
  kernel queues the operation and a CPU thread posts it to an InfiniBand or RoCE
  NIC. That is the same shape as our device's RPC to its host, so it brings
  RCCL's network handling but no lower latency than a proxy of our own.
- It needs a NIC and driver that register GPU memory by DMA-BUF. Windows are
  single-segment. `ncclDevComm`'s layout is versioned, so device code is rebuilt
  for each RCCL release.
- It is HIP C++ (`ncclCoopCta`, `cuda::memory_order_acq_rel`). We would call it
  through a shim of `extern "C"` device functions compiled to AMDGPU bitcode and
  linked into the device image, as `device.cpp` is. Its host side needs the HIP
  runtime in the same process as liboffload. Both sit on ROCr; untried.
- Not on that page: how a receiver waits on a signal or counter, whether the
  device side is header-only, and the load-store API within a node ("LSA").

**The interface.** MSCCL++, rocSHMEM and GIN agree on four device-side
primitives: put, signal, wait and flush. A mailbox needs two more, a slot to put
into and a way to give it back. So, between a sender and a mailbox's ring at the
receiver:

- **reserve** a slot, atomically when there can be several senders;
- **put** the message's bytes into it: a store, a DMA copy or an RDMA write;
- **signal** the receiver, ordered after the put;
- **wait**, at the receiver, until a counter reaches a value, or a deadline
  passes, which `receive`'s `after(T)` needs;
- **flush**, at the sender, until the source can be reused;
- **credit** back a slot, from the receiver, as a signal in the other direction,
  so that a sender learns of free slots without reading remote memory. Today's
  rings have their own flow control; this replaces it with one scheme for all.

`send` is reserve, put and signal. `receive` is wait, read and credit.

**Messages of variable size.** A whole array, a string and a packed message
(flat records, above) have a size known only when they are sent. So a ring's
entries are of variable length: reserve takes a number of bytes, not one slot.
A message above a threshold goes by rendezvous instead: its bytes are put into
a buffer at the receiver, and only their place and size go through the ring,
as the design document's size classes have it (What choosing among links adds).
Fixed-size slots are then an optimisation for a message whose size the compiler
knows. The host
keeps the control path, as the design document has it: it opens a route between
a sender's place and a mailbox, registers memory and exchanges keys, closes it,
and tells the mailbox's monitors when a peer has gone.

**Large messages: push, and who frees.** Discussed with the user
2026-11-13; agreed in outline, not built. A rendezvous can push, the
sender's teams storing into a buffer at the receiver, or pull, the
receiver's teams reading from the sender's memory. The question that
decides it is who frees which memory, and when.

- **Push is the default.** The receiver grants buffers ahead of time, from a
  pool for each route handed out by credits, so a large send needs no
  request round trip. The sender frees its own copy once its flush
  completes. The receiver frees the delivered block into its own allocator.
  Each side frees only its own memory, so a GPU process's allocator stays
  private: per-process free lists, one lane, no atomics (Memory that a
  GPU process gives back, f1 to f4).
- **Pull is an option the route table may pick,** for instance a very large
  message to a receiver that would otherwise sit idle. The sender does not
  know when the receiver has copied the bytes, so the receiver's credit for
  a pulled message carries the buffer's address. The sender frees the buffer
  when it next polls its credits, as MPI's rendezvous does. The buffer is
  then held for the whole round trip, which bounding the frames in flight
  limits (A pipeline of processes).
- **Failure.** If a receiver dies before it pulls, the sender frees its
  pending pulls to that receiver on the monitor's `down`. If a sender dies
  while a receiver pulls from it, the danger is worse: all GPU processes
  share one OS process, so the runtime would reclaim the dead process's
  memory at once, and the receiver would read reused memory or fault. The
  runtime keeps a dead process's exported buffers until every pull from them
  has ended or been cancelled. With push, a dead sender leaves at most a
  half-written slot, which the receiver discards; a dead receiver's pool goes
  with it.
- **Rejected: the receiver frees the sender's block on the other GPU.** Peer
  atomics make it possible over xGMI and PCIe. But the allocator's metadata
  would then need cross-GPU atomics, which every local allocation would pay
  for, and a process's memory would no longer be its own, which the bound on
  a GPU process's blocks relies on.
- **Counted shared arrays across GPUs** (shared_array, designed, not built)
  raise the same question: dropping the last reference from another GPU.
  The owner frees: the count's decrement is a remote atomic, and when it
  reaches zero a message tells the owning GPU, which frees into its own
  allocator.
- **Whichever side copies, the worker teams do it,** not one lane (A
  pipeline of processes, Open).

**Backends,** by the route table's hops, with what can run here:

1. *The host's queue,* within a place's host process. Built.
2. *Between a host and its devices,* the RPC and the rings in pinned memory.
   Built.
3. *Peer stores between GPUs of a node,* with ROCr's
   `hsa_amd_agents_allow_access`. Needs two GPUs.
4. *Host-posted RDMA between nodes,* over verbs or libfabric, with the GPU's
   memory registered with the NIC. Needs machines with RDMA NICs.
5. *GPU-posted RDMA,* the GPU ringing the NIC's doorbell itself, as rocSHMEM's
   GDA backend does. Needs a NIC that supports it.
6. *RCCL's GIN,* through the shim above. A proxy today, perhaps GPU-posted
   later. Needs RDMA NICs.
7. *TCP,* the fallback between nodes (Remote handles and TCP). Built for the
   host.

On the device, a mailbox handle's route is fixed when the device first uses it,
and compiled code calls one entry per primitive, which dispatches on it. Where
the specializer knows the place at compile time, the call goes straight to the
backend. On the host, a backend is a table of functions, as the runtime has no
C++ standard library.

**Where this can do more than RCCL.** The user's point: a framework of our own
can be much more flexible.

- *Mailboxes, not ranks.* RCCL's communicators and windows are made
  collectively, by every rank at once, and membership is fixed. Here a route is
  opened on a pair's first send, processes come and go, and no step needs
  everyone.
- *A route per pair, not per communicator.* One program can use peer stores
  within a node, RDMA between nodes and the host's queue for CPU processes, each
  pair on its fastest link.
- *Types known at compile time.* GPU messages are flat, so most sends have a
  size known at compile time. The choice between a store into the ring and a DMA
  copy can then be made by the compiler, and a ring's slots can be exactly the
  message's size. RCCL chooses its protocol at run time from the byte count.
- *Communication fused with computation.* A loop across devices can send a
  tile's part of a reduction as the tile finishes (Collectives and direct GPU
  transfers). A library called between kernels cannot.
- *Failure is a message.* A peer that dies ends the waits on it with an error,
  through monitors. GIN's barrier has only a timeout.
- *CPU and GPU processes alike.* Both send to the same mailboxes. RCCL is for
  GPUs only.
- *No lock-in.* GIN's version coupling and HIP dependency stay inside its
  backend. Where it is fastest, the measured table picks it; where it is not,
  nothing else changes.
- *Balancing and stealing* (Distributing work, below) use the same messages.

**What it costs.** We own the hard parts that RCCL has already done: ordering at
system scope across PCIe and the NIC, flow control, and robustness on many NICs.
Order between one sender and one mailbox holds only if they keep one route,
which the design document already requires (What choosing among links adds).
Each backend is a set of tests on hardware we may not have.

**Suggested order, for discussion.**

1. Define the interface, and move backends 1, 2 and 7 behind it with no change
   in behaviour. Check that messages are no slower, with the benchmarks in
   Measurements.
2. Credits, and reserving slots for several senders, in the rings. Today's rings
   have one producer; peer stores will need several. The host and the device as
   two senders to one ring can test it here.
3. Calls straight to a backend where the place is known at compile time.
4. Peer stores within a node (backend 3), once there are two GPUs.
5. Between nodes: a host proxy over verbs first (backend 4), then GIN's shim and
   GPU-posted RDMA (5, 6), measured side by side against RCCL's collectives.
   Waits for the machines, as the halo exchange does.
6. Collectives on the transport (Collectives and direct GPU transfers, steps 1
   and 2).

**Open questions.**

- GIN: the receiver's wait, whether the device side is header-only, and LSA.
- Whether GIN can register memory that liboffload allocated, or only memory from
  `ncclMemAlloc`. If only the latter, a mailbox's ring would be allocated by
  RCCL when its route is GIN.
- Which NICs rocSHMEM's GPU-posted backend supports outside Instinct systems.
- Whether one OS process running HIP and liboffload side by side has problems on
  ROCr.

## Distributing work: balancing and stealing across GPUs

Proposed 2026-11-10, from a discussion; not agreed, and nothing is built. It
waits for messages between GPU processes (GPU processes without `omp target`,
step 5 and after) and adds to Collectives and direct GPU transfers, which
cover the operations whose shape is known in advance.

**Why.** Collectives move data whose split is fixed before they start. Much of
the work that the goal serves is not split that way. Running large language
models is the main case:
- **Serving** takes requests that arrive at any time, with prompts and outputs
  of very different lengths. Servers batch continuously, adding and removing
  requests at each step, and newer ones run the prompt on some GPUs and the
  generation on others, moving each request's KV cache between them, as the
  scheduler decides at run time.
- **Mixture of experts** routes each token to the experts that its router
  picks, so the all-to-all carries uneven amounts, and the GPU of an expert
  in demand holds the others up. Systems balance it by copying busy experts,
  limiting each expert's tokens, or adding a balancing term to the loss.
- **Training** splits evenly by design, but sequences of different lengths,
  pipeline bubbles and slow GPUs leave some waiting at each step.
- **Within a GPU** the same idea is persistent kernels that take tiles from
  a shared counter, Stream-K matrix multiplication, and split-KV attention.

**What RCCL gives,** from the discussion, not checked against its sources:
collectives and grouped `send`/`recv`, NCCL's API, queued on streams from the
host. Every rank calls the same collectives in the same order, and a `send`
needs a `recv` that knows its size. So it has no work stealing and no
balancing: an idle GPU cannot ask for work or take from another's queue.
That needs writes and atomics on another GPU's memory, started from a
kernel, which NVSHMEM, rocSHMEM and MSCCL++ (put, signal and wait) give.
Serving systems move KV caches with libraries of their own (NIXL, Mooncake's
transfer engine, UCX), and DeepSeek's mixture-of-experts inference uses
all-to-all kernels that the GPU starts (DeepEP). Recent NCCL adds calls
that a kernel makes, and RCCL 2.30 has them too, experimentally (One message
transport, with backends, above).

**What we have.** The host's scheduler already steals between its workers
(design document, How the scheduler was built). Mailboxes are asynchronous,
and a receiver need not know what it is sent, which is the shape that
dynamic work needs, as Erlang's pools of workers use. Mercury's own parallel
conjunctions steal work too (Bone's thesis, a paper we may read).

**Proposed.** Two layers, the second this section's:
1. **Collectives** for what is split in advance: all-reduce and all-gather
   for tensor parallelism, and all-to-all with uneven sizes for experts
   (Collectives and direct GPU transfers).
2. **Work that moves at run time,** built from processes and mailboxes:
   - **Pulling from a pool first.** A dispatcher process holds the work, and
     each worker, on the host or on a GPU, asks it for more when it is
     idle. It needs only messages, so it works as soon as GPU processes
     can message each other and the host.
   - **Stealing between GPUs later.** Each GPU keeps its queue in its own
     memory, and an idle GPU takes from another's with an atomic on that
     queue, over xGMI or PCIe between peers, or an RDMA atomic between
     hosts. A ring on the receiving GPU (The send ring) is close to such a
     queue already, once peers can write to it.
   - **Balancing as a library.** Pools, dispatchers and stealing are library
     code over processes and mailboxes, not the runtime's, so a program can
     choose its policy.
   - **Data shared, not copied, within a GPU:** a pool's workers on one GPU
     read their parts of a shared array in place, counted, and send back
     results; across places without shared memory, the parts are copied and
     sent (design document, "Messages and memory on the device").

**Steps, for discussion.**
1. **A pool on one GPU, as the first measure of GPU messaging.** A host
   dispatcher and GPU worker processes on this machine's one GPU, with work
   items of uneven cost, measured against a static split. It serves
   handling a single GPU well first.
2. **Workers that are GPUs' teams,** taking items from a counter in device
   memory, within one kernel, measured against a static split of the teams.
3. **Pulling between GPUs,** when messages go between GPU processes of
   different GPUs, and then of different hosts.
4. **Stealing between GPUs,** when peers can write to each other's memory.
5. **Mixture of experts and moving KV caches** as the tests of the first
   four, with an all-to-all of uneven sizes.

**Open.**
- Whether a pool's dispatcher may run on a GPU, which needs messages
  between GPU processes, or stays on the host.
- How much of it the language says: a `parallel` library over processes,
  or directives as OpenMP's loops have (Data parallelism, and a
  `parallel` library, in GPU processes without `omp target`).
- What this machine can measure: one GPU, so stealing between GPUs waits
  for the user's other machines, as the halo exchange does.
- On a GPU, the workers are waves and teams of the one kernel of a phase's
  processes (GPU processes that run loops, decided 2026-11-11), which take
  work without the host and can move between the phase's processes.

## Choosing among the ways: experiments for GPU code

Written 2026-11-10 at the user's request: there are several ways of doing
each thing, and which are worth having is not known. This lists them by the
question each answers, and orders the experiments that decide them, cheapest
and most deciding first. Each experiment says what it measures, against
what, and what result chooses what. Results go in the design document's
Measurements, with date and commit; decisions here, with the numbers that
made them, and then to the design document as usual. The bar is code
written by hand in HIP or C, not our own earlier versions.

**This machine** (checked 2026-11-10): one RX 6950 XT (gfx1030, wave32, 16
GB, a 128 MB Infinity Cache), which drives the display; ROCm 7.2's HIP and
ROCr are installed (`hipcc`, `libamdhip64`, `libhsa-runtime64`); BAR 0 is
16 GiB, the whole of the card's memory, so resizable BAR is on and the host
can write into all of the GPU's memory. No peer GPU, no xGMI, no second
node: what needs them waits, as the halo exchange does. Every run is small
first, with a timeout, and the user is told before benchmarks, so that
they can close what else uses the GPU.

### The ways, by question

- **Q1. How a GPU process computes in parallel.**
  - *One thread* of one team: as built. A sliver of one compute unit.
  - *OpenMP within its team:* the process's kernel is a generic-mode
    OpenMP kernel (`__kmpc_target_init`, its `KernelEnvironmentTy`, and the
    launch environment's argument, which `libompaccsupport/device.cpp`
    makes for libomptarget and we would make), with OpenMP's device runtime
    linked into the image. `parallel` and worksharing loops across the
    team's threads.
  - *Our own SPMD kernel* without OpenMP's runtime: every thread runs the
    process, with the sequential parts guarded.
  - *A pool:* one persistent cooperative kernel
    (`OL_KERNEL_LAUNCH_PROP_TYPE_IS_COOPERATIVE`) that fills the GPU.
    Processes run in some of its teams or waves; a parallel loop is posted
    as a work item that the worker teams take in chunks from a counter,
    each chunk run with OpenMP's `parallel for` within the team. Processes
    share the teams. Work functions are outlined and dispatched by a switch
    over the image's known ones, not by pointer.
  - *Regions for the process:* the host launches a target region for each
    parallel loop that the process asks for, by RPC. About 27 µs a region
    as measured.
- **Q2. Where processes run.** A kernel and a queue for each, as built; many
  processes in one persistent kernel (the pool); processes as the teams of
  one region (Processes as teams, below).
- **Q3. How a message reaches a GPU process from the host** (5c). Its ring in
  host-pinned memory with an RPC for what is not one word, as built; the
  host writing into a queue in the GPU's memory through the large BAR; a
  DMA for each message into that queue; slots in host memory that the GPU
  copies from once.
- **Q4. How a message leaves a GPU process for the host.** libc's RPC, as
  built; the GPU writing into a queue in host-pinned memory with
  system-scope atomics, which the host polls.
- **Q5. Between processes on one GPU** (5d). Through the host, as built; a
  queue in device memory, reserved by an atomic on its tail.
- **Q6. How a GPU process waits.** Polling with `s_sleep`, as built, with
  other backoffs; in a pool, a worker that waits gives its team to other
  work.
- **Q7. How work is split** (Distributing work). A static split; chunks
  from an atomic counter within a GPU; a dispatcher process that hands out
  items by message; stealing between GPUs, later.
- **Q8. How data is shared.** Copied by value (`send`, `send_slice`,
  `send_tile`); a shared array, counted, read in place; a unique array
  handed over whole within a GPU.
- **Q9. How a tile is copied.** A rectangular DMA (ROCr's, below
  liboffload); a strided copy kernel; a layout stored tile by tile.
- **Q10. How fast our kernels are** (Specialized kernels for loops). The
  `omp` lowering as built, against C and HIP, at sizes beyond the Infinity
  Cache, which the measurements of 2026-11-04 did not pass.

### The experiments, in order

**E1. Baselines and floors, in HIP and C, with no compiler change** (Q3 to
Q6, Q10). Small programs under `benchmarks/gpu-floors/`, each a number that
our runtime is later held to:
- (a) A word from the host to a kernel and back: through pinned host
  memory (2.0 µs on 2026-11-08), through device memory written over the
  large BAR, and by a DMA for each message (`hipMemcpyAsync` of 8 bytes).
  Then 64 B, 4 KB and 1 MB messages each way.
- (b) Two workgroups of one kernel, and two kernels on two queues, passing
  a word through device memory: the floor for Q5.
- (c) Launching an empty kernel through liboffload and through HIP, and
  through `omp target`: what a kernel or queue per process costs (Q2).
- (d) BabelStream in HIP, and ours and C's with OpenMP, at 2^25 and 2^27
  elements, beyond the cache.
- (e) A persistent cooperative kernel of all the teams that fit: the
  latency from a post in device memory to a worker team taking it, and
  chunks taken per second from one atomic counter by all teams.

Decides: Q3 by the latency and the host's CPU time at each size, the large
BAR if it is within 20% of the best for small messages; Q4 likewise; Q5's
floor; whether a pool's post is ten times cheaper than a launch (Q1, Q2).

**E2. OpenMP within a GPU process's team** (Q1). A process kernel in C,
compiled as a generic-mode OpenMP kernel, launched through liboffload with a
launch environment we make, running `parallel for` over an array: it
works or it does not, and its parallel region's overhead against the same
in a target region, and against one thread. Small, and needed whatever the
pool decides. Decides: whether process kernels become OpenMP kernels.

**E3. The pool against a launch per loop** (Q1, Q2, Q6). A pool in C or HIP,
with two processes posting loops to worker teams, against launching a
kernel for each loop, over loops of 10^3 to 10^8 iterations, with the
registers of the largest work function varied to see occupancy fall.
Decides: the pool, if it beats a launch per loop by five times or more
for loops that take under 100 µs and costs under 5% for long ones;
otherwise a launch per loop, with OpenMP within the team.

**E4. Splitting work** (Q7). Synthetic loads in the pool of E3, or in a
region if E3 rejects the pool: costs that are even, that follow a power law,
and token counts routed as a mixture of experts routes them. A static
split, chunks from a counter at several chunk sizes, and a dispatcher by
message. Measures the time to finish, against a perfect split. Decides:
counters within a GPU and their chunk size; the smallest item that a
dispatcher by message should hand out.

**E5. Sharing against copying** (Q8, Q9). A reduction of a large array by N
workers on one GPU, each sending back a scalar: copying each worker's part,
against reading a shared array in place, whose count costs two atomics a
worker. A tile of a matrix sent by a rectangular DMA, by a strided copy
kernel, and packed by the program, at several shapes. Decides: whether
shared arrays come before `send_tile`, and how tiles are copied.

**E6. Across GPUs and nodes** (Q5 between GPUs, Q7 stealing, Q8 peers,
collectives against RCCL). Waits for the user's machines with several GPUs;
until then nothing here is chosen.

**What comes first in code meanwhile.** 5a (the checks by type) and 5b
(the place table) depend on none of these. 5c waits for E1, and the pool
for E3. E2 comes before OpenMP is put in process kernels. The experiments
are run in this order, and a result may reorder what follows.

## Processes as teams, and messages within a GPU

Proposed 2026-11-09; steps 1 to 5 below are built. The design document
(The device runtime, "Who communicates") has a process for each team in an SPMD
kernel as a later step. This adds messages between such processes that do not go
through the host.

**Why.** Separating a step's communication from its computation with several
target regions, so that several teams can compute, goes back through the host
for each launch. A kernel whose teams are processes stays running. And a halo
exchange between teams needs no second GPU to develop.

**Proposed.**

- A kernel starts N teams. Each is a process, with its own mailbox and arena.
- A handle has node, place and slot; the team is the slot, so `send` chooses the
  route as it does now.
- **A send within a GPU** writes to a ring in device memory, which the receiver
  polls, using device atomics and no call of the host.
- **An array within a GPU moves by its pointer.** A send hands over a unique
  array, and both teams can address it, so nothing is copied.
- One thread of each team communicates. The others wait in the state machine or
  at a barrier until there is parallel work, with `masked` and a barrier for a
  message the whole team reads. Those bind to the team; nothing in OpenMP
  synchronizes between teams, apart from the end of the teams region.

**Decided 2026-11-09: a teams region first.** A program starts the processes with
`%$omp target teams num_teams(N)` before a goal that threads `io`; each team runs
the goal as a process. Rejected for now: spawning by a `:- process` declaration's
kind name, which the design document has for GPU processes, as those declarations
need semantic analysis first; spawn comes later (below).

```mercury
%$omp target teams num_teams(4)
worker(!IO)

worker(!IO) :-
    team_number(Me, !IO),
    number_of_teams(N, !IO),
    team_mailbox((Me + 1) mod N, Next, !IO),
    send(Next, token(Me), !IO),
    team_mailbox(Me, Mine, !IO),
    receive(Mine, any, after(1000), Got, !IO),
    ...
```

- **As Flang lowers `target teams`:** a generic kernel, `omp.teams` in
  `omp.target`, its `num_teams` a `host_eval` value on the host and read from its
  map on the device. A generic kernel runs the goal on each team's initial thread,
  so the first version needs no `masked` or barrier.
- **`num_teams(N)` asks; the program asks back.** As in OpenMP, a program may get
  fewer teams, so it uses `number_of_teams`, not N.
- **Its sequential meaning** is OpenMP's: without `-fopenmp`, the goal runs once,
  as team 0 of 1. A ring of `number_of_teams` teams is then one team sending to
  itself. With `-fopenmp` and no device, libomp runs the teams as host threads.
- **A teams region binds nothing used after it,** as each team would bind it. Its
  results leave in messages or output.
- **Team mailboxes.** `team_mailbox(T, Box, !IO)` gives team T's mailbox for Box's
  message type, in the current teams region: one for each team and type, made when
  first used, in the region's memory, living as long as the region. Only the teams
  of the region send to them at first; a send from elsewhere is reported as not
  yet implemented.

**Steps.**

1. `target teams` with `num_teams` (an integer, or a variable bound before), and
   `team_number` and `number_of_teams`, on the host, sequentially and on a GPU.
   Implemented 2026-11-09 (`CodeGen/omp-target-teams.m`): with OpenMP the two
   become `omp_get_team_num` and `omp_get_num_teams`, on the host and in the
   device's runtime (the library's C since 2026-11-10: design document,
   Library code on the device); a number of teams that is not from 1 to 2^31 - 1 is a
   compile-time error for a literal and a run-time error before the region for
   a variable; `thread_limit` is not yet implemented. A variable used only in
   the clause is not bound, as for `device` (mmc reads a clause as a comment).
2. Team mailboxes for one-word messages: a ring for each team and type, which any
   team appends to with an atomic add and its team takes from, with no call of the
   host. The same code in merkrt for the host's teams and the sequential program.
   Implemented 2026-11-09 (`CodeGen/omp-target-team-mailbox.m`, and its
   `-gpu.test` at -O0 and -O2; also right with 64 teams, by hand):
   - **On a device**, each (team, message type) has a ring of 256 slots in the
     device's arena, made when first used. A slot holds a sequence and a message,
     as in Vyukov's bounded queue. A sender takes a position with an atomic add
     on the tail, and writes the slot if its sequence says it is free.
   - **A send never waits.** If the slot is still full, the sender pushes the
     position and the message onto a lock-free list for that slot, and the
     receiver takes the position from there when it reaches it. So the order of
     positions is kept, and a host mailbox has no bound either. Rejected: *a
     send that waits for a free slot.* The first GPU run showed why: team 0 sent
     300 messages to itself before receiving any, and waited forever. Any
     program in which a team sends more than a ring holds before it receives
     would deadlock, and the bound would be a property of the device, not of
     the program.
   - **Only the owning team receives,** which the device checks: a receive from
     another team's mailbox ends the program with an error. The host does not
     check it.
   - **Regions.** The host gives each region an id. The first team to enter
     makes the region's table of rings in the arena, with a compare and swap, and
     each team keeps the table in LDS. A device handle names the team in its
     slot, with place `kTeamsPlace`, and the region by its id. Using it in
     another region is an error. Calling `team_mailbox` in a target region
     without teams is not yet implemented. Such a region says it has no teams
     at its start, since LDS starts undefined. Only modules that use team
     mailboxes do so, which holds while a region on a device calls only its
     own module's procedures.
   - **On the host and sequentially,** a team mailbox is an ordinary mailbox with
     no owner, from a table for the region that is closed when the region ends.
     Outside a region there is one table, of team 0 of 1, for the whole program.
   - **Errors on the device** reach the host by a new RPC opcode, `rpcFail`. The
     host reports them as it reports the same error on the host, and ends the
     program.
   - **Not yet implemented,** reported when compiled or run
     (`CodeGen/omp-target-team-mailbox-errors.m`): messages that are not one
     word or an array of them, and sends from the host or another node. A
     team handle cannot leave the device, since a device cannot yet send a
     mailbox in a message.
   - **An LLVM bug** showed up here first, at -O2 on the GPU, and its fix is
     a separate commit. OpenMPOpt's heap-to-stack turned the receive's
     out-slot into an alloca but kept the call's `tail` marker. LICM then
     hoisted the slot's load out of the receive loop, so every message read
     as the first. Upstream fixed it in llvm/llvm-project#231611 and #239059,
     which we applied ahead of a rebase.
3. Arrays between teams by their pointer. Implemented 2026-11-09
   (`CodeGen/omp-target-team-arrays.m`, and its `-gpu.test`;
   also right with 64 teams, by hand):
   - **On a device**, a team mailbox of arrays of one-word elements holds the
     arrays' pointers in its ring, as a mailbox of words holds words. Every team
     of the region can address an array, whether made in the arena or mapped
     for the region, and the arena lasts as long as the region. So the region
     owns the arrays, which answers the question of an owner within a region.
     An array that must outlive its region is still open (below).
   - **Sharing keeps the meaning of a copy.** `send` takes its message with mode
     `in`, so the sender's array is shared after the send, and `receive` gives
     a shared array. Neither team can then update it in place: a team that
     wants to change it copies it first, as on the host. So the program means
     the same on the host, where team mailboxes copy, and sequentially.
   - **Not the hand-over of a unique array** that "Proposed" has, which would
     let the receiver update the array in place. That needs a send whose
     message has mode `di`, with a receive that gives a unique array, and
     belongs with the pieces of one array (below).
4. A check at launch that the teams fit on the GPU at once (risk 1), reported as an
   error, since a team that is not running deadlocks the others. Implemented
   2026-11-09 (`CodeGen/omp-target-teams-wait.m`,
   `omp-target-teams-too-many-gpu.test`), as a start barrier, which the user
   chose:
   - **The teams of a region whose code uses team mailboxes wait until all
     have started.** Each team adds itself to a count in the region's table and
     waits, with `s_sleep`, until the count is the number of teams. Teams that
     fit start within microseconds. If no more have started for the stall
     time, ten seconds or `MERK_TEAMS_STALL_MILLISECONDS`, one team reports
     "Merkurius runtime: target teams: only M of the N teams ran at once on the
     device, …" and the program ends. (A second from each team's start at
     first, which a full test run broke: design document.)
   - **Only regions with team mailboxes wait.** Code uses them if it calls
     `team_mailbox`, or refers by a symbol to code of the module that does,
     at any depth. Other teams regions may still run more teams than fit, a few
     at a time: 2000 teams without team mailboxes run. The host's teams are
     threads, which all run, so the host does not wait.
   - **Measured, 2026-11-09, RX 6950 XT.** A generic kernel's teams have 256
     threads, 8 waves. With 124 VGPRs, 157 of 400 teams ran at once. A rough
     estimate from the kernel's registers alone gives about 160, so something
     else, probably the display, held a few slots. A smaller kernel fit 197 of
     2000. The token ring experiment above, with almost no registers, fit 320
     at 8 waves.
   - Rejected: *a table for each GPU,* since how many teams fit depends on the
     kernel's registers and LDS as much as on the GPU. *An occupancy estimate in
     the offload plugin before launch,* from the kernel's metadata and the
     device's compute units: it gives an error before launch, but cannot see
     what else holds the GPU, so 158 to 160 teams would pass it and deadlock.
     It would also be a local change to the plugin. *A probe at startup* has
     the same problem, and depends on the kernel too.
   - **Later:** fewer threads per team, by `thread_limit`, which is not yet
     implemented. One wave per team would let about eight times as many teams
     run at once, when the team has no parallel work.
5. A barrier from messages, measured against the estimates below. Done
   2026-11-10 (`benchmarks/team-barrier`; the numbers are in the design
   document's Measurements, "Barriers between teams"):
   - **Two shapes,** as in the estimates: `central`, where every team reports to
     team 0, which releases each, and `tree`, a binary tree. Each message carries
     its round, so a wrong order is counted. None was wrong.
   - **About 5 to 10 times the estimates** on the GPU: 153 µs for central and
     29 µs for the tree at 64 teams, against 30 and 3. A hop of a real message
     costs about 1.2 µs, against the 240 ns of a word that the estimates
     assumed. Where the rest goes is not measured yet.
   - **The barrier is the program's code,** not the library's, since library
     code is not yet compiled for the device; nor is `list.length`, which the
     benchmark works around (marked Temporary). The barrier moves into the
     library, as `process.team_barrier`, when the library is compiled for the
     device.

**Later:** SPMD kernels with `masked` and a team barrier; team mailboxes reachable
from the host and other nodes; and spawn. Spawning on a GPU may need a first
process there, a persistent kernel that the host starts, perhaps when the node
starts, which then spawns into free team slots. Whether that needs a call of its
own before `spawn` (a `spawn_init`), or the first `spawn` to a GPU starts it, is
open.

**Risks, the first being the largest.**

1. **Forward progress.** A GPU does not promise that every team makes progress.
   A team that spins for a message from a team that is not running deadlocks. It
   must be known how many teams run at once, and whether that is a limit a
   program can stay within. Threads of one wavefront must not spin on each other
   either (design document).
2. **A fixed set of processes.** One kernel gives the processes it starts with.
   Spawning needs persistent kernels and a scheduler of GPU processes, not
   designed. A halo exchange needs only a fixed set.
3. **The compiler** needs `target teams` with Mercury code in each team, `masked`
   and `barrier`, and an arena for each team.
4. **Failure.** A trap ends the whole kernel, so one team cannot fail alone as a
   monitor expects. That weakens recovery within a kernel.

**The experiment (2026-11-09, RX 6950 XT, gfx1030, 80 compute units).** A C++
OpenMP program whose teams pass a token around a ring in device memory, each wait
bounded, one team giving up ending the others. Each team first ran a `parallel`
that used its threads. No GPU resets.

| Threads per team | Teams that worked | Teams that gave up | Hops before stopping |
|---|---|---|---|
| 1, 8, 32 | 2560 | 4096 | 2561 |
| 64 | 1024 | 2048 | 1281 |
| 128 | 512 | 1024 | 641 |
| 256 | 256 | 512 | 318 |
| 320 | 128 | 256 | 238 |

The hops show how many teams were on the GPU at once: 2560, 1280, 640, 320 and 240.
That fits `80 * floor(32 / waves)`, with 32 threads to a wave. The 32 wave slots for
each compute unit are read from these results, not from a specification.

- **The limit is sharp and can be computed,** and a program within it made progress
  in every run. A team beyond it does not start until a team on the GPU ends, so a
  cycle of waits through such a team deadlocks.
- **No OpenMP query gives it.** `omp_get_num_teams()` reported 65536 teams launched,
  when 2560 could run together. The compute units are in the device's information.
- **It is observed, not promised.** One GPU; other users of the GPU, such as the
  display, could lower it; waits must be bounded in the runtime, or a mistake hangs
  the GPU.
- **Latency** (Measurements): a one-way hop takes 200 ns between 2 teams, 240 ns up
  to 64 teams, 520 ns at 1024 and 1125 ns at 2048, so a round trip between two teams
  is about 0.4 µs, against 7.5 µs for one RPC round trip. Idle threads in a team cost
  nothing. This is one word, not a message: a real send adds a queue's bookkeeping.
  The growth with the number of teams, while only one team has work, suggests that
  polling itself loads the memory system; that was not tested.

**Coordinating teams with messages.** OpenMP has nothing that makes one team wait
for another inside a teams region, and code in `teams` outside `distribute` runs
once in every team, so a `receive` there would run in each. With a process for each
team, `send` and `receive` give the coordination:

1. Team 0 receives from the network.
2. It sends the array to the other teams, by its pointer.
3. Each team computes its slice and sends its part to team 0.
4. Waiting for those replies is the barrier.

Rejected for this:

- *`omp_get_team_num() == 0` and a flag that the other teams spin on:* a barrier
  written by hand for each program, and only team 0 would have the array.
- *Three target regions in a row* (receive, compute with `target teams distribute
  parallel do`, send): the end of a region is the barrier, but each step returns to
  the host for a launch of about 30 µs, and a received array would have to outlive
  its region.

The cost of a barrier, in which every team reports and then is released, estimated
from the hops measured above at 240 ns. Hops of a tree overlap, so what counts is
the hops in sequence. Not measured, and a real message costs more than a word.

| Teams | Shape | Hops in sequence | Estimate |
|---|---|---|---|
| 4 | team 0 with each | 6 | 1.5 µs |
| 64 | team 0 with each | 126 | 30 µs |
| 64 | tree | 12 | 3 µs |

What it needs, beyond risk 1:

- **Every team that takes part must be on the GPU.** The kernel must not start more
  teams than fit, and no OpenMP query gives that number. Decided in step 4: the
  teams wait for each other to start, and the program ends if they do not all
  run at once.
- **An owner for the array.** If it is in team 0's arena, team 0 must not reclaim it
  until every team has replied. The replies guarantee that only if the program keeps
  to the protocol, so it needs a rule that the runtime or compiler can check. Memory
  shared by the teams, with a lifetime of its own, may be cleaner. Open.
- **Bounded waits.** A team blocked in `receive` keeps its wave slot and polls; a
  bound in the runtime is what keeps a mistake from hanging the GPU.

Written with `send` and `receive`, a barrier or a gather is ordinary Mercury library
code, so the same predicates could serve the collectives between nodes, at another
cost. The first test, once teams are processes, is such a barrier, measured against
the estimates above.

**Pieces of one array, in place.** A large array is not copied to each team: each
team gets a piece and updates it where it is. All teams of a GPU address the same
device memory, so a piece is a pointer, an offset and a length. Within one region,
`target teams distribute parallel do` already gives each team a range of the same
array; messages are for pieces that teams keep across steps, as a halo exchange's.

- **Split and join.** A unique array is split into disjoint unique slices, each
  consuming its part of the original. A slice is sent to a team, which updates it
  in place and sends it back; joining the slices gives back the whole array, as
  Rust's `split_at_mut`. Uniqueness means no two teams can hold the same element,
  so there is no data race, and mode analysis checks it.
- **A read-only array** is shared by every team at once, with no transfer of
  ownership. Its memory must outlive the readers.
- **Between nodes,** a sent slice copies only itself: the halo exchange's
  decomposition. The same program runs on one GPU or several, at another cost.

Open:

- **Representation:** a slice type, or the array type with an offset, and the
  library's split and join. mmc has no slices, so for running on mmc the library
  can split and join by copying, with the same meaning.
- **Lifetime:** the memory under the slices must live until they are joined. On
  the host, a large array has a block that a collection does not move
  (`runtime/heap.cpp`), so a pointer into it stays valid; the block must still not
  be reclaimed while a slice is out. On a device, a region's cells are freed when
  it ends, so slices that outlive a region need memory with a lifetime of
  its own: the question of an owner for the array, above.
- **Boundaries** on multiples of 256 bytes: a cache line is 128, so that two
  teams do not write to one line, but a stream from elements not on 256 bytes
  is up to a quarter slower on gfx1030 (design document, Measurements, "Dense
  stencils", where an array's elements start). The same holds for where an
  array's own elements start, which its size word puts 8 bytes off.

**A later use: streaming on the GPU.** Teams as the stages of a pipeline, passing
arrays by pointer. It has no cycle of waits, but a stage that is not on the GPU
still stalls the one before it when the ring between them fills.

### What teams as processes are for, beside the specialized kernels

Proposed 2026-11-10, from a discussion; not agreed. The user was unsure how a
process per team relates to the optimized reductions of Specialized kernels for
loops, below. The two rest on opposite assumptions about teams, so they are for
different work.

**Two models of a team.**

- *The paper's: teams are anonymous, short-lived and independent.* No-loop and
  big-jump kernels want many more teams than run at once, and the hardware's
  dispatcher runs them in waves, which hides memory latency and balances the
  load. The cross-team reduction never waits for another team: each team reduces
  within itself, by wave shuffles and then LDS, writes its value to a slot and
  increments a counter, and the team that sees the last count combines the
  slots. Teams may finish in any order, and need never run at the same time.
- *Teams as processes: named, long-lived actors that wait for each other.* All
  of a region's teams must run at once (step 4), which the scheduler of a shared
  GPU does not promise: the teams tests failed so under a full test run, when
  more programs had queues than it holds (design document, the teams' stall
  time). How many fit depends on the kernel: 157 of 400 at 124 VGPRs, above. And
  such a kernel holds its compute units for as long as it runs, away from
  data-parallel kernels.

**Proposed.**

1. **Data-parallel loops and their reductions use the paper's kernels,** never
   messages between teams. `reduction` already lowers to the cross-team
   reduction; no-loop and big-jump are planned. A barrier from messages cost
   29 µs at 64 teams (step 5), and the paper's reduction needs no barrier.
2. **Within a process, the paper still applies.** A parallel loop in a team's
   goal runs on the team's threads, and its reduction is the paper's within a
   team.
3. **Between processes, the same pattern.** A slot and a counter, where the last
   to arrive combines, is put and signal in One message transport, with
   backends, above. A reduction across GPU processes, or across GPUs, puts each
   partial value into a slot at the root and signals; the one that sees the
   count reach N combines. No participant waits for another to be running, so it
   needs neither co-residency nor a barrier. Collectives and direct GPU
   transfers, above, would use it.
4. **Few processes, which coordinate.** One process, or a few, per GPU, holding
   data and exchanging messages. The large loops they are handed run as
   specialized kernels, with more teams than fit and every compute unit. The
   host launches them when a process's message asks; a running GPU process
   queueing a kernel itself, by writing a dispatch packet to a queue, may be
   possible on AMD hardware, but is not explored.
5. **A pool of anonymous workers as the default for work handed out.** Workers
   take tasks from a queue in device memory. No worker waits for a particular
   other, so a pool of which only some are running is slower, not deadlocked,
   and it needs no co-residency. It suits processes that are handed the data
   they work on (the user, 2026-11-10). Work stealing (Distributing work, above)
   is its extension across GPUs.
6. **Named teams as processes, where a pattern needs them:** a halo exchange
   between tiles of one GPU with no relaunch, a pipeline (above), irregular work
   whose teams talk to particular others. They keep the check of step 4 and its
   report.

**Open.**

- Whether a pool replaces team mailboxes for most programs, or sits beside them:
  a library over team mailboxes, or a construct of its own.
- How a process hands a loop to a specialized kernel and learns that it has
  ended, through the host at first, and what that costs per launch, to measure.
- Whether a persistent process should use fewer threads per team
  (`thread_limit`, step 4's "Later"), so that it holds less of the GPU while
  kernels run.

## Library code on the device: later

Built 2026-11-10 and moved to the design document (Library code on the
device), with its measurements (Measurements, "Barriers between teams").
What is left:

**The next piece: closures and type classes on a device.** Most of `list` is
higher-order: `foldl`, `map` and `filter` make or call closures, which a device
rejects. The specializer makes a call with a known closure a direct call, so
with the bodies the device's compile copies in, it makes those predicates run
on a device (The specializer: known closures and dictionaries).

**Strings and formatted output on a device** (the user, 2026-11-10: "will
strings be okay with GPU code if we want to print things?"). Step 5a lets
GPU code make strings, as whole values, and a GPU process prints literals
and integers through LLVM libc's stdio. What is missing, each a step:
1. **The string helpers on the device:** `++`, `int_to_string`,
   `float_to_string` and the others whose `foreign_proc`s call runtime
   functions (`merk_string_append`, `merk_string_from_int`) that the device
   library lacks, which the device's compile reports today ("its foreign
   code calls merk_string_append, which is not on the device"). Each
   allocates its string in the arena, with LLVM libc's `snprintf` where it
   formats.
2. **A call of `format` whose format and argument list are written in it,**
   as nearly all are, compiled to one `printf` of libc's: the list of
   `poly_type`s is never made, which step 5a's check rejects in a GPU
   process, and one call writes the whole line, so that lines from many
   lanes do not interleave within one. Parsing the format at compile time
   also gives mmc's warning for a call whose arguments do not fit its
   format (`io-format.m`, whose mismatch mmc reports when compiling), on the
   host as well. A format that is not known at compile time stays an error
   on a device.

**Streams on the host,** next in the library: `io.m`'s stream types are
abstract and every predicate with a stream argument is only declared:
`stdout_stream`, `stderr_stream`, `stdin_stream`, `open_input`,
`open_output`, `close_input`, `close_output`, the stream forms of the
`write_*` predicates, `format/5`, `write_strings/4`, `print/4` and
`read_line/4`. A call of one is an error at compile time; writing to the
standard error is the case programs need most.

**Open.**

- Whether host compiles use the same bytecode, for inlining and specialization
  across modules. If they do, the interface file's optimization section becomes
  `merk` bytecode too, and the design document changes to say so.
- **A `teams` reduction or a library predicate.** The other pattern between
  teams in the paper on specialized kernels: each team leaves its value, and the
  last to finish combines them, so no team waits. In OpenMP that is `reduction`
  on `teams`, which upstream lowers to the same cross-team call as our
  `reduction` on `distribute` does. It could also be a library predicate, such
  as a `team_sum` that gives `yes(Total)` to the last team and `no` to the
  others. The clause is the feature and needs no new library; the predicate
  fits a region that computes its value late.
- **The program's other modules on a device** (`omp-target-other-module.m`):
  their bytecode could come from the build driver.

## The specializer: known closures and dictionaries

Proposed 2026-11-10; step 1 is built. The `merk` pass that the design
document's Optimizations section names for higher-order and type
specialization and for `pragma inline`. This piece is its first part: calls
given a closure or a dictionary known at the call become direct calls.

**Why now.** On a device, a closure or a dispatch on a type class is an error
(`RejectOnDevice`), so most of `list` cannot run in a region: `foldl`, `map`
and `filter` take closures. The `parallel` library proposed in GPU processes
without `omp target` (option a) is predicates of that kind too. On the host,
a closure call costs about three times the monomorphic loop over an array
(design document, "What polymorphism costs"), and blocks vectorization.

**What the code looks like now.** `scaled(K, L) = foldl(func(X, A) = A + K * X,
L, 0)` gives:

```mlir
%1 = merk.closure @ho.scaled_f2_0$lambda1$closure1(%0) captures [["int/0"]]
%8 = merk.call @list.foldl_f3_0(%3, %4, %1, %6, %7) : (...) -> !merk.word
```

and `list.foldl_f3_0` calls `merk.call_closure %arg2(...)` for each element,
then itself with `%arg2` again. The closure's entry takes the closure first
and reads `K` with `merk.closure_word`. A dictionary is the same:
`merk.typeclass_info @instance(type_infos)` in the caller, and
`merk.typeclass_info_word` and `merk.call_method` in the callee.

**Proposed: specialize on values made by known operations.**

- **Known values.** An argument is known when one of these makes it:
  - `merk.closure @entry(captured)`: known as its entry; the captured words
    are not, and stay values.
  - `merk.typeclass_info @instance(arguments)`: known as its instance, with
    its arguments known or not in the same way.
  - `merk.type_info` of constants, which are static already.
  A known value's pattern is its operation with each unknown word as a hole,
  such as `closure @e(_)` or `typeclass_info @show(int)(type_info "int/0")`.
- **A call with a known argument is cloned.** The clone is the callee with,
  for each known argument, a parameter for each hole in place of the
  argument, and the operation rebuilt from them at its entry. Clones are
  private, named `<callee>$spec<N>`, and kept by callee and patterns, so the
  same call elsewhere gets the same clone.
- **Then the clone folds:**
  - `merk.call_closure` of a `merk.closure @e` becomes `merk.call @e` with the
    closure and the inputs, and `merk.nondet_call_closure` becomes
    `merk.nondet_call`. That call has a known argument, so the entry is
    cloned with the captured words as parameters, and its
    `merk.closure_word`s fold to them.
  - `merk.typeclass_info_word` of a `merk.typeclass_info` becomes its
    argument.
  - `merk.call_method` of a `merk.typeclass_info @i` becomes a call of the
    procedure in the method's slot of `@i`'s table: the dispatch procedure,
    which takes the dictionary. Cloned in turn, it calls the instance's
    method procedure with the dictionary's words.
  - A call in the clone that passes the rebuilt value on, such as
    `foldl`'s call of itself, has the same patterns, so it calls the clone:
    the loop calls its body directly.
  Afterwards the rebuilt `merk.closure` and `merk.typeclass_info` that nothing
  uses are removed. One that something still uses stays, as when it is put
  in a term or passed to a callee without a body. On the host that is
  correct and only slower; on a device it is the error it is now, at that
  use.
- **One mechanism for all three.** A closure's entry and a dispatch
  procedure are cloned by the same rule as `foldl`, because each takes the
  known value as an argument. The direct calls of known instances that MLIR
  generation makes now (design document, Lowering, "Type classes") remain,
  as they need no dictionary at all; the specializer handles the rest.
- **Limits, as mmc has** (`--higher-order-size-limit`,
  `--higher-order-arg-limit`): a pattern no deeper than a few levels, such as
  a closure that captured a known closure; a limit on clones of one callee;
  and polymorphic recursion, whose patterns grow at each call, stops at the
  limit. Then the call stays as it is. On the host nothing is reported yet
  (`pragma inline`'s remarks come later); on a device what is left is the
  error it is now.
- **Where it runs.** On the `merk` module after MLIR generation, after
  `CopyDeviceLibrary`, and before `MarkRegionsForTeamMailboxes`, so that the
  calls these follow are the specialized ones. Only procedures with bodies
  are cloned: the module's own, and on a device the library's copies.
- **When.**
  - **On a device, always,** for what target regions reach, at every
    optimization level. It is what lets a region run `list.foldl`, so a region
    that compiles at `-O2` also compiles at `-O0`, as `pragma inline` has it.
  - **On the host, at `-O2`,** within the module first. Across modules it
    needs the library's bodies in the host's compile. That is the open
    question kept from Library code on the device (step 5).

**Steps.**

1. **Closures within a module.** The pass, known closures, cloning and
   folding of `merk.call_closure`, `merk.nondet_call_closure` and
   `merk.closure_word`, and the limits. Tests: `merk` checks of the clones
   for a module's own fold, an entry with captured values, a recursive
   higher-order predicate, a closure that escapes into a term, and the depth
   limit; each also runs at -O0/-O2 against mmc's output. Host only, at -O2.
   Built 2026-11-10 (`lib/CodeGen/Specializer.cpp`, `SpecializeKnownClosures`):
   - **The closure stays a parameter.** A clone takes the closure as well as
     what it captured, rather than making it again at its start, which
     would allocate on each call of a recursive clone. Once nothing is left
     to clone, a clone's parameters that nothing uses, or that it only
     passes on to itself in the same place, are removed from it and its
     calls, and then the closures and conversions that the specializer left
     unused. Only those: MLIR generation leaves unused conversions as notes
     of a word's type, which the collector reads.
   - **Captured values' types, for the collector.** A captured `type_info`
     or `typeclass_info` is a parameter of that type. A word whose type the
     closure's `captures` describes is followed by a `type_info` parameter,
     which the caller makes from the description and the clone's
     `merk.root_type` names. Made in the clone, a `type_info` that is not
     static would be a safepoint at which the captured value has no type yet.
     A recursive call passes its own `type_info` parameters on.
   - **Two fixes the clones needed.** The safepoints and outlining find the
     type of a word that a continuation's environment holds from the typed
     value it was converted from, as they did for a root. Before, a closure
     held such a word, and the environment held the closure.
   - **Useless clones.** A clone that comes out the same as the procedure it
     was copied from is removed, and its calls call that procedure, as for a
     callee that only puts the closure into another closure (`compose`).
   - **Not cloned:** a procedure without a body, with foreign code, which may
     not be duplicated, or with a target region, whose kernel would be.
   - **Limits:** closures captured by closures are followed three levels
     deep, and a procedure gets at most 16 clones.
   - **Tests:** `specialize-closures.m`, with a fold, a predicate with `io`,
     a closure in a term, `compose`, a nondet closure, a chain of four
     closures, a captured value of a type variable, and two closures
     captured by closures. Every runtime test also builds at -O2, so the
     whole suite runs the specializer.
2. **Dictionaries.** Known `typeclass_info`s, `merk.typeclass_info_word`,
   and `merk.call_method` through a table slot's dispatch procedure.
   Instances with constraints, so a dictionary inside a dictionary. Tests as
   step 1, plus a superclass's method.
3. **On a device.** Running it on a device's module at every level. The
   copier copies an instance's dispatch procedures when the specializer
   reaches its table, as it copies procedures now: the two alternate until
   nothing new is reached. The device's errors then name only what is left.
   Tests: a region with `list.foldl`, `map` and `filter` with lambdas that
   capture values, and a type class method in `list.foldl`'s closure, each
   with a `-gpu.test`; an error test for a closure in a term.
4. **Measured.** The array loop of "What polymorphism costs", closure and type
   class versions at -O2, against the monomorphic one, before and after.
5. **Across modules on the host,** once that question is decided: host
   bytecode of the library, and the specializer loading the body of an
   imported procedure that a call gives a known value.

**Later:** specializing on `type_info`s alone (type specialization), which
turns `merk.unify_word` and `merk.compare_word` of a known type into calls of
its entries, and then lets a device unify and compare polymorphically; and
`pragma inline`'s promise and remarks.

**Rejected alternatives.**

- **Inlining instead of cloning.** A recursive callee such as `foldl` cannot be
  inlined completely; a clone that calls itself is the loop. Inlining small
  clones is left to LLVM, which does it once the calls are direct.
- **LLVM's devirtualization.** By then a closure is a cell in memory and its
  call an indirect call through a load, and the closure would have to be
  proved constant across the recursion. gcc did not do it even for a constant
  closure (design document, "What polymorphism costs").
- **Specializing on the source or the semantic form,** as mmc does on its
  HLDS. The `merk` form has the closures and dictionaries as values and calls,
  and the device's copies of the library exist only in this form.
- **Clones that keep the closure cell and pass it,** with only the call
  inside made direct. A device cannot make the cell, and the captured values
  would stay loads from memory.

## Specialized kernels for loops

Proposed 2026-11-10; nothing is built. From Chakrabarti et al., "Specialized
Kernels for Optimizing GPU Offload in OpenMP" (WACCPD 2023, AMD's ROCm
compiler), which generates three kinds of kernel for `target teams distribute
parallel for` at code generation, rather than leaving a general one for
OpenMPOpt to trim.

| Kernel | What it is | Merkurius now |
| --- | --- | --- |
| Big-jump loop | Each thread starts at its index in the grid and steps by the grid's size, so the threads of a wave read neighbouring elements | Missing: no `dist_schedule`, as in Flang, so each team has one block of iterations |
| No-loop | As many threads as iterations, each runs one, with a bounds check and no back edge | Missing |
| Cross-team reduction | Each team reduces within itself and writes its value to a slot in device memory, then increments a counter; the team that sees the last count combines the slots | Have it: `reduction` lowers to upstream's `__kmpc_gpu_xteam_reduce_nowait` |

**Why.** `benchmarks/bandwidth` measured Copy at 312,000 MB/s and Mul at 271,000
against C's 532,000 and 456,000 (2026-11-04). Its README names clang's chunks of
256 iterations against our one block per team as the larger part of that gap.
Those numbers predate the rebase onto upstream, so they are measured again
first.

**Proposed.**

1. **Big-jump:** give `distribute` a static chunk of the team's thread count when
   no schedule is given, as clang does. Measure with `benchmarks/bandwidth` and
   `compare-c.sh` before and after. Compare with Flang's output for the same
   loop first, which has the same gap; a fix there may be worth taking upstream.
2. **No-loop:** set `spmd_no_loop` under Flang's conditions
   (`canPromoteSPMDToNoLoop`): no `num_teams`, no `reduction`, and the two
   oversubscription promises.

**What Mercury can prove that C must promise.** The paper's conditions are
mostly about what a loop's body might do: no nested parallelism, and no calls
that read or set an ICV. C has flags for them, `-fopenmp-assume-no-thread-state`
and `-fopenmp-assume-no-nested-parallelism`. A Merkurius parallel loop's body is
det and pure (`MLIRGenOpenMP.cpp`), so it cannot call `omp_set_` functions,
which would need `io`. merkc can check both itself. The trip count is known on
the host at launch, so the choice between no-loop and big-jump could be made
there, rather than by the promise that the trip count fits the grid. The paper
does not do this ("We currently don't multi-version kernels").

**Not in it:** the paper's rule against environment variables that set teams or
threads (`-fopenmp-target-ignore-env-vars`). That stays a flag.

## GPU processes without `omp target`: liboffload and libc

Proposed 2026-11-10; steps 1 to 3 are done. Decided by the user the same
day:
- **GPU processes launch without `omp target`.** A process on a GPU is a
  kernel that our runtime launches, not a target region.
- **OpenMP stays the programming model for parallelism:** target regions,
  teams and parallel loops keep their directives and their lowering through
  the `omp` dialect, following Flang.
- **libc over our own code.** Where LLVM's GPU libc does something, the
  runtime uses it rather than code of ours (as for output: design document,
  Output from a region).

**Why.** A GPU process lives as long as its work, sends and receives, and runs
beside the host's processes and the GPU's other kernels. A target region is the
wrong shape for that:
- **Its host thread waits.** `omp target` returns when the region ends, unless
  it is a `nowait` task, which libomp runs on a host thread of its own.
- **Its arguments are OpenMP's.** They are maps of host variables, with a
  kernel environment and launch arguments that libomptarget makes. A process
  is given a mailbox handle and its arguments, by value.
- **The decided form needs a kernel by name.** The design document has a GPU
  process spawned by its kind's name from its `:- process` declaration, as a
  persistent kernel (GPU processes, "The restricted first version").

**What LLVM has.** Read in the tree on 2026-11-10:
- **liboffload** (`offload/liboffload`, the `ol` API) is the
  language-neutral layer for devices. It covers what we need:
  - `olCreateProgram` loads an image.
  - `olGetSymbol` finds a kernel or a global by name.
  - `olLaunchKernel` launches a kernel with arguments by value, on a queue
    if given, without the host waiting.
  - `olMemAlloc`, `olMemAllocHost` and `olMemcpy` handle memory.
  - `olPlatformRegisterRPCCallback` takes a callback for RPC opcodes before
    libc's. It is what `__tgt_register_rpc_callback` calls.
- **libomptarget is built on liboffload.** Upstream finished removing the
  plugin interface from it (#239525), so only liboffload makes the plugins.
  But libomptarget links its own static copy (`LLVMOffloadStatic`) and its
  export list hides the `ol` functions. A program that also loads
  `libLLVMOffload.so` has two copies, each with its own plugin and RPC
  server (found by the probe, step 1).
- **Other languages use it too.** `offload/languages` is a CUDA and HIP
  runtime on liboffload (`LLVMOffloadKernel`), registering images and
  launching kernels by name. `llvm-gpu-loader` is built on it.
- **`gpuintrin.h`** (clang's headers) gives the GPU's ids and sizes, lanes
  and syncs: `__gpu_block_id`, `__gpu_num_blocks`, `__gpu_thread_id`,
  `__gpu_sync_threads`, `__gpu_ballot` and so on. LLVM's GPU libc is
  written on it. It needs no OpenMP.
- **LLVM's GPU libc** gives `stdio` over its RPC, `clock_gettime`, `malloc`
  and the maths library. The device's image links it already.

**Proposed.**
- **Launching:** the runtime calls liboffload itself. It loads the image of
  the program's GPU processes with `olCreateProgram`, finds each kind's
  kernel with `olGetSymbol`, and spawns a process with `olLaunchKernel` on a
  queue of its own. The kernel's arguments are the mailbox handle, the
  process's place and its arguments. The host does not wait. The process ends
  when its kernel returns, which the runtime learns from the queue or from
  a message.
- **Its image is a separate one.** merkc compiles the GPU processes of a
  module as plain kernels for the GPU, without OpenMP. They are linked with
  `libmerkdevice`, libc and libm, and their foreign code as a region's is
  (design document, Library code on the device). The image is embedded in the host's binary, where
  the runtime finds it. OpenMP's regions stay in OpenMP's image. The two are
  separate programs on the device, each with its own globals. So a process
  and a region share only what goes through the host or through device
  memory that a handle names, as between any two processes.
- **RPC:** the runtime registers its opcodes with
  `olPlatformRegisterRPCCallback` itself. Then they work with or without
  libomptarget in the program.
- **The device runtime without OpenMP's API.** `libmerkdevice` uses
  `gpuintrin.h` and libc instead of `omp_get_team_num`,
  `omp_get_num_teams`, `omp_get_wtime` and `omp_get_device_num`, so that it
  works in a process's kernel and in a region's alike. A device's place
  number comes from a global the runtime sets at load, or from the
  kernel's arguments. The `__kmpc_` calls stay in the code that OpenMP's
  lowering makes. Library C under `__AMDGPU__` does the same:
  `process.team_number` becomes `__gpu_block_id_x`, which is OpenMP's team
  number in a region's kernel on an AMD GPU (step 2 checked it).
- **The host's device calls behind one interface** in `runtime/offload.cpp`.
  `omp_target_alloc`, `omp_target_memcpy` and the rest are used for regions
  today. The interface would let the process side use liboffload, and later
  the region side too, where nothing of OpenMP's is needed.

**Data parallelism, and a `parallel` library.** OpenMP stays the model. The
open question is a library form, such as `parallel.fold(F, Range, Acc0, Acc)`
or `parallel.map` over an array, beside loops under directives:
- **(a) Library predicates written with directives:** a `parallel` module in
  Mercury whose bodies are loops under `%$omp target teams distribute parallel
  do` with `reduction`. A call's closure becomes a direct call through the
  specializer, the next piece (The specializer: known closures and
  dictionaries). Then the loop is an ordinary OpenMP loop. It gets the
  cross-team reduction, and big-jump and no-loop when they come (Specialized
  kernels for loops).
- **(b) A builtin that lowers to the `omp` dialect,** as Flang lowers `do
  concurrent`, a construct of the language rather than of OpenMP, onto
  OpenMP's operations (`DoConcurrentConversion`). This needs no specializer,
  but puts each predicate in the compiler.
- **(c) A runtime of our own:** work split over teams and threads with
  `gpuintrin.h`, and a reduction of our own. That would redo what OpenMP's
  device runtime and OpenMPOpt do, and get none of its improvements.

Recommended: (a), with (b) only where a predicate cannot be written as a loop.
Its semantics is the loop's: the operator of a fold must be associative, and
the call is the programmer's promise, as a directive is (design document,
Parallel loop annotations). Not decided: the predicates and their names, and
whether a GPU process may run a parallel loop itself. A process's kernel has no
OpenMP device runtime, so a loop there would be (c), or a target region that
the process asks the host to launch. The first version has neither.

**Steps.**

1. **Probe coexistence.** In a program that runs an OpenMP region, the runtime
   calls `olInit`, loads a small kernel image of its own, launches it on a
   queue while the region runs, and serves an opcode of ours from it through
   `olPlatformRegisterRPCCallback`. It checks:
   - that the devices `olIterateDevices` gives can be matched to OpenMP's
     device numbers;
   - that a persistent kernel and a region's kernel run at once;
   - that one RPC server serves both programs' clients.
   Run small first, with a timeout, as the GPU drives the display.

   Done 2026-11-10, a probe outside the tree: a C++ program with one OpenMP
   region, and a kernel built without OpenMP from `gpuintrin.h` and libc,
   launched through `libLLVMOffload.so`. Each kernel waits for the other's
   flag, in host memory from `olMemAllocHost`, for at most five seconds.
   Found:
   - **The two copies coexist,** with liboffload or libomptarget
     initialized first. Both RPC servers serve our opcode, liboffload's to
     the process and libomptarget's to the region. libc's `printf` works in
     the process. So the runtime registers its callback with both:
     `olPlatformRegisterRPCCallback` for its own copy, and
     `__tgt_register_rpc_callback` for libomptarget's.
   - **Devices match by UID.** `OL_DEVICE_INFO_UID` gives `AMDGPU-0`, and
     OpenMP 6.0's `omp_get_device_from_uid` maps it to device 0.
   - **The process and the region run at once.** `olLaunchKernel` returns
     at once, and each kernel saw the other's flag.
   - **The image must export `__llvm_rpc_client`.** The plugin finds the
     client by its dynamic symbol. Without it, nothing initializes the
     client, and the first send reads address 0. With LTO, the client is
     exported only if an object given to the link defines it. libc's and
     `libompdevice`'s definitions come from archives and are internalized.
     A weak, protected definition in the image's own object, as OpenMP's
     device runtime has, keeps it (merkc's images get one from the module).
     A process's image needs one too.
   - **A region's body must be the same in the host and device compiles.**
     Device-only code under `#ifdef __AMDGPU__` inside the region changed
     its kernel's arguments, and a `declare target` variable that only the
     device declares added an offload entry the host lacks. Both faulted.
     Device-only operations go in functions declared `declare target`, with
     host versions, as `libmerkdevice`'s are.
2. **The device runtime off OpenMP's API:** `gpuintrin.h` and libc in
   `runtime/device` and in the library's C under `__AMDGPU__`. The existing
   tests check that regions behave the same.

   Done 2026-11-10. All tests pass, the GPU's included:
   - **Team number and number of teams:** `__gpu_block_id_x` and
     `__gpu_num_blocks_x`, in `device.cpp` and in `process.team_number` and
     `process.number_of_teams`. In a region's kernel on an AMD GPU they are
     OpenMP's, as the team mailbox tests show.
   - **Time:** libc's `clock_gettime(CLOCK_MONOTONIC)`, in nanoseconds, for
     the receive deadlines and the teams' start. libc takes the clock to be
     100 MHz unless the loader sets `__llvm_libc_clock_freq`, which the
     offload plugin does not. That is right from gfx9 on. Before, deadlines
     would be up to four times too long. `omp_get_wtime` had the plugin's
     frequency.
   - **The device's number:** a global, `merk_device_number`, which starts
     at -1. A region's image keeps that and takes `omp_get_device_num`,
     through a weak reference, so an image without OpenMP's device runtime
     still links. Step 4 sets the global when it loads a process's image.
     That image must define it in its own object, or LTO internalizes it, as
     it did libc's RPC client (step 1).
   - **What stays OpenMP's:** `merk_device_shared_alloc` and `_free` call
     `__kmpc_alloc_shared`. Code generation calls them only in a parallel
     region's code, which a process's kernel does not have, and LTO drops
     them from an image that does not. The `omp_get_num_teams` that a teams
     region's code calls is OpenMP's lowering, as its `__kmpc_` calls are.
3. **The host's device calls behind one interface,** and the RPC callback
   registered through liboffload.

   Done 2026-11-10, but for the registration. `runtime/devices.h` has the
   calls `offload.cpp` makes: memory on a device, host memory a device
   reads, copies each way, and the callback's registration. A device is
   OpenMP's number of it, which the device's runtime sends with its opcodes.
   `devices.cpp` puts them over libomptarget, through weak references, as
   `offload.cpp` did. The behaviour is the same, and all tests pass.

   The registration through liboffload moved to step 4. The probe found
   that the runtime's liboffload is a copy of its own, beside
   libomptarget's (step 1). Registering with it serves only images it
   loaded, and it loads none before step 4.
4. **A GPU process's kernel:** merkc compiles a process kind to a kernel, a
   separate image linked and embedded, and the runtime spawns it on a GPU.
   The runtime calls `olInit` when it loads the first such image. It
   registers its callback with `olPlatformRegisterRPCCallback` then. It
   matches liboffload's devices to OpenMP's numbers by UID, and sets the
   image's `merk_device_number`. `devices.cpp` uses liboffload for the
   devices of processes, so that a program with GPU processes and no
   regions does not need libomptarget. The image defines the RPC client and
   `merk_device_number` in its own object, so that LTO exports them.
   The kernel sends to and receives from the host's processes. `:- process`
   declarations need semantic analysis first; until then, which predicate is
   a GPU process's entry is an open question for review.

   Designed 2026-11-10, in parts, each a commit of its own. The entry is
   the kind's predicate from its `:- process` declaration, as the design
   document has it (Processes and mailboxes), so the declarations come
   first. Nothing parses them yet: `process` and `receives` are not
   operators.

   - **4a. `:- process` declarations, on the host.** Parsed as `:- mutable`
     is, checked, and expanded into the kind's `pred` declaration and
     `spawn_<kind>`, which calls `process.spawn` with a closure that calls
     the kind's predicate. In the first version a kind receives one message
     type; more report "not yet implemented". `spawn_<kind>_on` needs
     remote spawn, which does not exist, so a call of it reports "not yet
     implemented" too. Tests: the declaration's errors, and programs that
     spawn kinds, with the output they print. mmc has no `:- process`, so
     the expected output is written by hand.

     Done 2026-11-10, behind `-fprocess-declarations`, as the design
     document records (Processes and mailboxes, "Process declarations as
     implemented"). `process`, `receives` and `on` are operators only in an
     item that begins with `:- process`, so that importing the module
     `process` still reads. The converter makes the expansion while the
     declaration's terms exist, and `ExpandProcesses` puts it into the
     items, so later passes see ordinary declarations and clauses. A kind
     marked `on gpu` is parsed, and reports "not yet implemented" until 4b
     ("Temporary" in `lib/Semantics/expand-processes.cpp`).
   - **4b. A GPU kind's kernel.** For each kind that runs on a GPU (decision
     D1), merkc makes a kernel `merk_process_<kind>`, which takes the
     mailbox's handle and the kind's arguments by value. In the first
     version the arguments are scalars and mailboxes, and the kernel is one
     team, whose initial thread runs the kind's predicate (design document,
     "What a process is on a GPU"). A driver job compiles the module for the
     GPU without OpenMP. Clang links it with `libmerkdevice`, libc and libm,
     into an image of its own. Code generation defines the RPC client and
     `merk_device_number` in the module, weak and protected, so that LTO
     exports them (steps 1 and 2). The image goes into the host's object as
     a global, which a start-up call registers with the runtime, as message
     types are registered. Not the linker wrapper's offload binary: the
     wrapper links only OpenMP's, CUDA's and HIP's kinds.

     Done 2026-11-10, as the design document records (Driver, Linking and
     offloading, "Images of GPU process kinds"). What differs from the plan:
     - **The start object defines the RPC client and `merk_device_number`,**
       not code generation: `merk-process-start-amdgcn.o`, from
       `runtime/device/process-start.cpp`, given to the link as an object.
       Rejected: code generation defining them, which would copy
       `rpc::Client`'s size and layout into the compiler.
     - **A device mode without OpenMP:** `TargetOptions::IsDevice()` is true
       for OpenMP's device compile and for `-fprocess-kernels`, and the code
       that a device does without (roots, statepoints, the collector,
       descriptors' entries, the specializer) checks it. The kernels are the
       roots that the library's procedures are copied from, and
       `FilterKernelProcs` keeps what they reach, without OpenMP's
       declare-target passes. Errors say "in a GPU process". Rejected:
       compiling the kernels as an OpenMP device module, which would bring
       OpenMP's attributes and its target regions into an image without
       OpenMP's device runtime.
     - **Everything but the kernels is hidden,** so that the image, a shared
       object, exports only them (`HideAllButKernels`).
     - **The Lowerer's own stack slots are in the stack's address space,**
       as region slots were: OpenMP's translation had fixed them for
       regions.
     - **The image's link is at the `-O` given, or else at `-O2`,** as the
       linker wrapper's for OpenMP's device code. AMDGPU's code generation
       fails at `-O0` on a `musttail` call in divergent control flow (design
       document, LLVM bugs to report), which is left as LLVM's bug, not
       worked around. Decided by the user the same day, after a first
       version linked at `-O2` whatever `-O` was: an `-O` that is given is
       respected; `-O2` is the default for code generation for an AMD GPU,
       in the image's link, OpenMP's link (which now passes `-O` on, as
       Clang's and Flang's do) and `-fc1 -S` and `-emit-obj`.
     - **The host registers message types** for a module with GPU kinds,
       as for one with target regions.
     - **Arguments:** a kind that is polymorphic, or takes a value other
       than an integer, a float, a character or a mailbox, is reported as
       not yet implemented in the kernels' compile. So is a message type
       the device's receive does not take yet, as a closure through the
       library's `receive`, as in a region's callee.
     - **The runtime records each image** (`runtime/process-images.cpp`),
       by module and GPU, for step 4c to load.
     Tests: `Driver/process-images.test`, `CodeGen/process-kernels.m` (the
     kernel, the registration, the image's exports, and the program on the
     host at `-O0` and `-O2`), and `CodeGen/process-kernel-errors.m`.
   - **4c. Spawning on a GPU.** `spawn_<kind>_at` (decision D2) spawns the
     kind on a GPU. On the first such spawn, the runtime calls `olInit`,
     registers its RPC callback, and matches liboffload's devices to
     OpenMP's numbers by UID, or numbers them in liboffload's order without
     libomptarget. It loads the image on the device when first needed and
     sets its `merk_device_number`. Each process gets a queue of its own.
     A record on the host stands for the process: it owns the process's
     mailbox, whose place is the GPU. It ends when the kernel does, which a
     host function queued after the kernel (`olLaunchHostFunction`) tells
     it, and its mailbox then closes as any process's does. `devices.cpp`
     uses liboffload for these devices.
   - **4d. Memory of a running process.** The devices' arenas and rings are
     freed when no region runs (The device's side of the first slice). A
     GPU process lives longer than any region. So a running GPU process
     counts as a running region for them, until a process has an arena of
     its own (design document, "Its heap"). There is no collector on the
     device, as for regions, and MERK_DEVICE_ARENA_BYTES limits it.

     4c and 4d done 2026-11-10, together, as the design document records
     (GPU processes, "Spawning on a GPU as implemented"). What
     differs from the plan:
     - **Numbers:** a GPU's number is OpenMP's for it, found by its UID with
       `omp_get_device_from_uid`, so that a region and a process name a
       device alike. A GPU that libomptarget has no number for, or every GPU
       without libomptarget, is numbered after OpenMP's devices, in
       liboffload's order. liboffload has no device numbers, only handles in
       `olIterateDevices`' order, and libomptarget numbers devices in the
       order that compatible images are first registered, so neither order
       alone stays OpenMP's. Messages between processes and regions go
       through the host's mailboxes, so the numbers only choose memory.
     - **No record on the host owns the mailbox.** The runtime makes an
       unowned mailbox (`merk_mailbox_new_unowned`) and closes it from the
       host function queued after the kernel. The handle's place stays the
       host's, 0, until step 5 routes by place ("Temporary" in
       `runtime/gpu-processes.cpp`). The queue is destroyed at the next
       spawn, not on liboffload's thread, which runs the host function.
     - **Arguments are words,** one each, and five for a mailbox, which
       `process.gpu_argument`'s instances give, so that an argument of
       another type is a type class error at compile time (because: "a
       process kind that runs on a GPU takes integers, floats, characters
       and mailboxes so far"), not the kernels' compile's "not yet
       implemented". (Superseded 2026-12-06: `process.gpu_words` of the
       arguments' tuple, built into code generation, takes records too, and
       reports other types as not yet implemented; design document, "The
       library".) AMDGPU's plugin copies the arguments by the kernel's
       metadata, ignoring the sizes passed, so each is an 8-byte word.
       `array.from_reverse_list` got code generation for it
       (`merk.array_from_list reversed`).
     - **4d:** a running GPU process counts as a running region
       (`GpuProcessStarted` and `GpuProcessEnded` in `runtime/offload.cpp`).
       Arenas are freed when the next region ends, not on liboffload's
       thread, and the program ends at once if main ends while one runs.
       Since replaced: each GPU process has an arena of its own, which a
       thread of the runtime's frees when it ends (the leaks after 4e).
     - **Two images on one GPU have arenas of their own:** `ArenaOf` matched
       a device alone, so a process image's allocation could take a region
       image's arena. It matches the device and the arena's address.
     - **The start object defines `omp_get_device_num`,** returning -1:
       libc's code refers to it weakly, and HSA's loader does not load an
       image with that undefined symbol ("HSA_STATUS_ERROR_VARIABLE_UNDEFINED").
     - **liboffload's API is declared in `runtime/liboffload.h`,** weakly, as
       its `.td` files define it. Rejected: including the generated
       `OffloadAPI.h`, which the runtimes' build makes after merkrt's.
       `devices.cpp` uses libomptarget for OpenMP's devices and liboffload
       for the others. A program with GPU kinds links `-lLLVMOffload`.
     - **At `-O0`** the image's link fails on AMDGPU's bug, as in 4b.
     Tests: `CodeGen/process-spawn-at.m` (the host, the software errors),
     `CodeGen/process-spawn-at-gpu.test` (on the GPU, a program ending
     while its GPU process waits, and an image for another GPU),
     `CodeGen/process-spawn-at-O0.m` (XFAIL), `Semantics/desugar/processes.m`,
     `CodeGen/process-kernel-errors.m` and `CodeGen/array-from-list.m`.
   - **4e. Tests on the GPU.** A host process spawns a counter on the GPU,
     sends it `add(N)` and `get(Reply)` messages, and prints its answers.
     Then two GPU processes exchange messages through the host. Run small
     first, with a timeout, as the GPU drives the display.

     Done 2026-11-10, as the design document records (GPU processes,
     "Spawning on a GPU as implemented", Messages). What differs from the
     plan:
     - **Messages of any type.** `get(Reply)` is a term with a mailbox in
       it, which the device did not send or receive: only one-word messages
       and arrays of them. Decided by the user the same day, as recommended:
       such a message is copied by its `type_info`, with the host's copy,
       which the GPU's runtime runs too (`runtime/copy.h`), through host
       memory that both sides address. "If this is an inefficient way of
       doing things we will have to revisit and come up with something more
       optimal, but more functionality now is important." Rejected: a copy
       that code generation specializes for each type, as the design
       document had it, which is much more work, repeats the terms' layout
       and would have covered flat types first; and fixed words for flat
       types only, which every later type would have had to extend.
     - **The device keeps its descriptors' functors,** by which the copy
       walks, though nothing unifies or compares there.
     - **What cannot cross is refused when copied:** a closure, and an
       existentially typed constructor's hidden fields, which name the
       other image's procedures and descriptors. A message type with a
       higher-order argument is reported at compile time.
     - **Target regions get it too,** as they send and receive the same
       way: strings, terms and arrays of non-word elements, which were "not
       yet implemented" in regions. A team mailbox still holds only words
       and arrays ("Temporary" in `lib/CodeGen/MLIRGenOpenMP.cpp`), as
       sharing a term by its pointer between teams is not tested yet.
     - **`descriptor.h` includes `stdint.h`,** not `cstdint`, so that the
       GPU's runtime, which has no C++ library, includes it.
     - **The host's copy for a ring is freed when its mailbox closes,** if
       the device has moved the head past its message. Found in review: a
       first version dropped it at close, which leaked a chunk of pinned
       memory for each GPU process whose last message had cells, as the
       ring is not trimmed after the last receive. A copy that the device
       may still be reading is freed with the ring, when its last user ends.
       `MERK_CHECK_PINNED` reports at the end how many chunks are left;
       without the fix, two hundred such processes left two hundred.
     - **Not on the GPU yet:** the string library's operations that call
       the runtime, such as `++` (`merk_string_append`), which the compile
       reports, so the test's GPU process sends its string back as it got
       it; and making closures, so it sums a list without `foldl`.
     Tests: `CodeGen/process-gpu-messages.m` and `-gpu.test`,
     `CodeGen/omp-target-term-messages.m` and `-gpu.test`, and the region
     error tests, which keep the higher-order case.

     **Leaks found meanwhile, in code before 4e, each to be fixed as a
     commit of its own after it:**
     - Fixed 2026-11-10, together, as messages that went through a
       device's ring: `TrimRing` unlinked the messages that a device had
       taken but never freed them, for every message any device received;
       `merk_mailbox_message` gave the chunks of a message that the host's
       side of `rpcTakeArray` read to a reader, and the plugin's server
       thread, which runs no process, kept them for ever; and `Close` kept
       the messages a ring had shown, as `TakeArray` copied a message after
       the mailbox's lock was released. The host now copies an array for a
       device with the lock held (`merk_mailbox_copy_array_for_ring`, since
       merged into `merk_mailbox_copy_for_ring`), as
       it copies a term, and answers whether the mailbox was open; then
       `TrimRing` and `Close` free the messages. `MERK_CHECK_MESSAGES`
       counts the queued messages that no process read and no mailbox
       freed; without the fix, the two hundred GPU processes of
       `process-gpu-messages-gpu.test` left four hundred.
     - Fixed 2026-11-10: in a program with GPU processes but no target
       regions nothing freed the rings, the arenas or the retired copies,
       since only the end of the last region did, and a GPU process's end
       runs on liboffload's thread, which must not call liboffload. Running
       that cleanup when the last GPU process ends would not have been
       enough: the GPU processes of one image shared its arena, which was
       freed only when nothing ran on any device, so a server whose GPU
       processes overlap would never have freed it. So each GPU process
       now has an arena of its own, as 4d planned: the host allocates its
       words on the device and passes them as the kernel's first argument,
       which the device's runtime reads from the kernel's dispatch packet
       in a process's image (`merk_device_process_image`, defined by the
       start object), so that no state is set up on the device. When the
       kernel ends, the host function on liboffload's thread closes the
       mailbox and takes its ring and the copy there
       (`merk_mailbox_close_ended`), and a thread of the runtime's, the
       reaper, frees them, the arena and its chunks, and the queue, and then
       counts the process as ended; the last of the regions and GPU
       processes to end runs the cleanup when nothing runs. A GPU process
       still counts as a running region, so that a ring of another
       mailbox that it reads stays. `MERK_CHECK_DEVICE_MEMORY` reports how
       many arena chunks and rings are left at the end; without the fix,
       the two hundred GPU processes of `process-gpu-messages-gpu.test`
       left two hundred of each.
     - Fixed 2026-11-10: `merk_mailbox_resolve` dropped the fragment of a
       monitor's message if the mailbox had closed meanwhile. Found with
       it: the message's new chunks were given to the reader without being
       counted as held, so `MERK_CHECK_MESSAGES` went below zero for each
       message a monitor made, five in `process-monitor.m`; and the check
       counted messages still queued in open mailboxes, which the processes
       that the program does not wait for may not have read yet. It now
       leaves those out, looking again if a message changes hands while it
       looks.

   **Decisions,** made by the user on 2026-11-10, each as recommended:
   - **D1. Which kinds get a kernel: those whose declaration says so,**
     such as `:- process counter(int) receives counter_msg on gpu`.
     merkc reports at compile time what a marked kind cannot do on a GPU.
     It is explicit, so its errors are reported where they belong.
     Rejected: every kind the device can compile, with the others skipped,
     and the kinds that some `spawn_<kind>_at` call names. The first
     compiles every kind twice and skips silently, which the rule against
     skipping known-unsupported features rules out. The second cannot see a
     spawn in another module.
   - **D2. How a place is named:** `spawn_<kind>_at(Place, Args, Mailbox,
     !IO)` (since 2026-11-11 `spawn(Place, Kind(Args), Mailbox, !IO)`, see
     "spawning names the kind" below) with `:- type place ---> host ; gpu(int)` in `process`, and
     `process.gpus(Count, !IO)` for how many there are. Spawning at `host`
     is `spawn_<kind>`. A GPU that does not exist, or a kind without a
     kernel, is a software error at the spawn. Rejected:
     `spawn_<kind>_on_gpu(N, ...)`, which names no place, though handles and
     routing are by place (design document, Handles, routing and places).
   - **D3. One message type for each kind in the first version,** and
     scalar and mailbox arguments for a GPU kind. Several message types,
     and other arguments, come later.
5. **Flat messages, and a GPU process's queue on its GPU.** Decided by the
   user on 2026-11-10, in place of "spawning from the GPU's other places,
   and the place table's identities", which said too little to plan: a GPU
   process's mailbox lives at its GPU's place, and its handle says so; and
   messages to and from GPU code are flat, and a GPU process makes no cells
   but arrays (design document, "Messages and memory on the device"). That
   replaces turns, decided earlier the same day, which the design document
   keeps among the rejected. Performance on the GPU comes first: what can
   be decided at compile time is, and the receiving side copies nothing.

   **Why the queue moves.** Today the host's list is the queue, and the GPU
   reads it through a ring in host memory, asking the host for each message
   that is not one word. Every message to a GPU process crosses PCIe on the
   GPU's request, two GPU processes on one GPU talk through the host, and
   the handle's place, the host's, cannot tell a sender that the receiver
   is on a GPU. The goal, messages between GPUs, needs the queue where the
   receiver is, so that a sender, the host or a peer, writes into it. Flat
   messages make that a write of bytes, with no pointer to fix up.

   **Steps:**
   - **5a. The checks by type, at compile time.** Built 2026-11-10 (design
     document, "Messages and memory on the device", As built): a message
     type that is not flat in a GPU kind's or a target region's `send` or
     `receive`, and a goal of a GPU kind's code that makes a value of a type
     that is not flat, are errors that name the type. The GPU tests of 4e
     send flat messages now.
     Moved to flat records' steps 1 and 2, decided while building 5a: the
     end of step 4e's term messages (the ring of terms, `rpcTakeTerm`,
     `rpcSendTerm`, `rpcPinnedChunk` and the device's use of `copy.h`), and
     strings as one-block messages. A flat record of several words is still
     a tree of cells on the host, and on the device until step 1, so its
     bytes are not yet the message; until then the `type_info` copy carries
     every message that is not one word or an array, marked Temporary.
   - **Flat records,** with 5a, since its check says what is flat (design
     document, "Messages and memory on the device"; the user, 2026-11-10:
     arrays may hold structs, as in OpenMP's custom reductions, with an
     internal array of fixed size and scalars, and temporaries that do not
     live across loops or recursions). The check accepts a type of one
     constructor, with no existential type or constraint, not recursive,
     whose fields are flat, and a tuple of flat types. Then, each a step:
     1. **By value in GPU code.** A flat record is an LLVM struct, in SSA
        values, never `merk_device_alloc`ed: construction builds the value,
        deconstruction reads its fields. A record received or passed in as a
        cell on the host's side is read into a value at the start.
     2. **Arrays of flat records, inline,** with C's layout, so that mapping
        an array to a region, or sending it, is one copy, and C or HIP code
        reads the same bytes. On the host too, which is the decision below.
        A message then travels as its bytes, which a wave's lanes copy
        together between the arena and host memory; arrays are copied word
        by word by one lane until then, since a DMA copy into or out of a
        running device's memory can meet stale lines of its L2 cache
        (design document, "The device's communication, as built").
     3. **Fields that are arrays of a fixed size,** with element reads by a
        variable index, as a histogram's bins are.
     4. **Custom reductions:** `reduction(F : V)` where `F` is a function of
        `(R, R) = R` on a flat record `R`, with an initializer, as OpenMP's
        `declare reduction` has, lowered to `omp.declare_reduction`, as
        Flang lowers one of a derived type.

     **Step 1's design, 2026-11-12: records by value everywhere.** Not
     only in GPU code: the user's (a) puts records inline in host arrays
     too, and one layout on both sides spares conversions at every map and
     message.
     - *Which types:* one constructor of two or more fields, no hidden
       ones, not exported abstractly, every field an integer, a float, a
       character, an enumeration that is not exported abstractly, a notag
       of one of those, or such a record. The rule reads only the
       `merk.type_def`s, so every module that sees a type's constructors
       decides alike; one that sees a field type only abstractly has no
       `merk.type_def` for it and decides it is not one, as does the module
       that exports it abstractly.
     - *`!merk.record<"name">`:* the value, an LLVM struct of its fields'
       types, a nested record inline. `!merk.term<"name">` keeps its meaning,
       the cell, which is what the runtime, polymorphic code and other cells
       see: a record is boxed into it by `merk.deconstruct` of the record
       and `merk.construct` of the term, and unboxed the other way, the
       existing operations, so liveness and safepoints need nothing new.
       Not a root.
     - *Where:* MLIRGen is unchanged. After lowering has chosen the layouts,
       before last call modulo constructor and safepoints, a rewrite makes
       every value of such a term a record: procedures' signatures, block
       arguments, results, environments' layouts. It boxes where a cell or
       a word is wanted: `merk.to_word`, a field of a cell, an array's
       element (until step 2), a foreign call's input, a cast to a pointer
       for a target region's map; and unboxes at the reverse. Every
       indirect call passes words already (closures, unify and compare
       entries, methods), so signatures change only for direct calls.
     - *Lowered:* construct to `insertvalue`s, deconstruct to
       `extractvalue`s, a test of the functor to true.
     - *Rejected:* boxing during lowering, as `ToBits` would: it allocates
       after safepoints are placed, so a collection there would miss live
       values. Records in GPU code only: two layouts of one type, and a
       conversion at every boundary between the host's and the device's.
       A record type in MLIRGen: every place there that handles terms
       would need a second case, where the rewrite has a few boundaries.

     **Step 1, built 2026-11-12** (design document, Type representation, and
     Lowering, "Records"). As designed above, with:
     - *Tuples* of flat types are records too, as the check has them.
     - *The choice* walks a type's fields with the set of types on the path
       to it, so a type in two fields, as a particle's two points, is
       checked twice, and only a type in its own fields is recursive.
     - *A record too large for registers* among a procedure's outputs is
       returned in memory, as any outputs are.
     - *Still boxed* until step 2: a record in an array, in a message
       (`send`, `receive` and the copies walk its `type_info`), and in a
       target region's map, an allocation on the host at each region. A map
       by value, the struct's bytes, is open for step 2.
     - *Tests:* `CodeGen/flat-records.m` (signatures, the boundaries where
       a record is boxed, `solutions`, results in memory) and
       `CodeGen/process-records.m` with `process-records-gpu.test` (records
       as GPU processes' messages and state, by value in their code).

     **Step 2's design, 2026-11-12: arrays of records inline.** Two
     parts, each a commit: 2a, arrays; 2b, messages and maps as bytes.
     - *C's layout.* A record's struct has each field at its C size and
       alignment: `int8` to `int32`, `char` and enumerations (4 bytes, as
       an array holds them and as C's `enum` is) at their sizes, `int`,
       `float` and the 64-bit integers at 8. Step 1 gave an enumeration a
       word; that changes, with a `trunc` and a `zext` at construction and
       deconstruction.
     - *The header.* A fifth width code, 4, for inline records, and a second
       header word, the element's bytes (C's `sizeof`, a multiple of its
       alignment); the elements start at word 2. The size stays in the low
       56 bits of word 0, so `merk.array_size` is unchanged, and the whole
       array's words come from the two words alone, which the collector,
       the copies and the maps need. *Rejected:* the element's bytes in
       the header's spare bits, which caps them at 255 or takes bits from
       the size and makes every size read depend on the code; a pointer to
       the descriptor in word 1, which a copy to a device would carry as a
       host address.
     - *The descriptors.* A record's, and an enumeration's and a notag's
       that is a flat field, get a flag, which `LowerTypeCtors` sets by the
       same rule as `ChooseRecords`, so that the runtime agrees with the
       compiler on what is inline, and on a tuple, whose descriptor all
       tuples share, from its arguments. The runtime computes a record's
       layout from its fields' kinds by C's rules, which are LLVM's for a
       literal struct on both targets; no table of offsets.
     - *Monomorphic code* reads and writes an element in place: a load or
       store of the struct at word 2 plus `i` times its bytes. Making,
       filling and resizing pass the element's bytes by pointer to the
       runtime (`merk_array_new_bytes` and the like), which copies them.
       `from_list`, whose elements are cells, passes the type_info.
     - *Polymorphic code* gets the element's type_info, as narrow arrays'
       making operations already do (MLIRGen's `ElementTypeInfo`), on
       `merk.array_get`, `array_set`, `array_fill` and `array_resize` too.
       A get tests the code: a record is boxed by the runtime, by the
       type_info, after a `merk_gc_poll`, since the runtime's allocation
       only grows the heap; any other is `merk.array_load` as now. A set,
       fill, resize or making unboxes a cell into the bytes, which
       allocates nothing. *Rejected:* a get entry in the descriptor, a
       Mercury procedure the compiler makes for each record type: no
       runtime code to box, but a second way to reach an element, and
       the runtime's boxing is needed anyway for `io.write`'s and the
       decoder's sake.
     - *The runtime's walkers.* The collector and the copies move an
       inline array as one block and scan nothing in it. `io.write` and
       the encoder read the fields in place; the decoder copies the bytes
       and checks each character and enumeration, as it does a narrow
       array's.
     - *2b, messages and maps:* a record message, and an array of records,
       travels as its bytes, and a target region's map of a record is its
       struct's bytes, not a cell. Designed when 2a is built.

     **Step 2a, built 2026-11-12** (design document, Type representation,
     and Lowering, "Arrays" and "Records"). As designed above, with:
     - *One rule in one place.* `lib/CodeGen/Records.h` decides which types
       are records from a module's `merk.type_def`s; lowering's choice, the
       descriptors' flag and MLIRGen's target regions all ask it, so they
       cannot disagree.
     - *Target regions* map an array of records by its words, as an array
       of numbers, in both directions, and the device makes such arrays
       too. That was planned for 2b, but needed nothing of 2b's.
     - *The decoder* also checks a record's padding is zeros, so that equal
       records keep equal bytes, and names what is wrong with a record:
       its padding, a character or an enumeration.
     - *Messages* of arrays of records between host processes are copied
       by their `type_info`s, as one block; a GPU kind rejected them as
       messages until 2b.
     - *Not built:* `array.sort`, `binary_search`, `foldr` and the others
       of `array.m` without clauses are not yet implemented for any element
       type, records included.
     - *Tests:* `CodeGen/record-arrays.m` (every array procedure on records,
       monomorphic and polymorphic, a field read alone in a loop, mmc's
       output, the collector at every allocation), `record-imports.m` (a
       record type of another module, and abstract ones, which are not
       records), `omp-target-record-arrays.m` and its GPU run (the mapped
       sizes), `process-record-arrays.m` (host processes), and the record
       arrays in `encode-checks.m` (golden bytes, round trips, hostile
       input).
     - *The oracle:* `generate-layout-programs.py --arrays` makes a quarter
       of its types of one constructor of two to four fields, and puts
       each type's values in arrays, read and set in monomorphic and
       polymorphic code (`CodeGen/oracle/layouts-arrays-1.test`). Of 200
       modules (seed 503), 110 with arrays of records, all print what mmc's
       print at -O0 and -O2, and the same with the collector at every
       allocation; so do the 460 modules of the earlier layout batches.

     **Step 2b, first part, built 2026-11-16** (design document, Messages
     and memory on the device), for the Monte Carlo port's particle
     vaults and batches (merkurius-mc, M2.5 and M3): GPU processes make
     and use arrays of flat records, and send and receive them, alone or as
     a message's last field. The runtime needed nothing: the copies that
     the host and the device share already moved such an array as one
     block. The checker asks lowering's rule, from the type's constructors.
     Found on the way: a procedure that made, filled or resized an array of
     records lost all its tail calls, as the memset that zeroes the
     record's slot for its padding was taken for an escape of the slot
     (`CodeGen/record-array-tail-calls.m`), a commit of its own.
     *Not built yet:* a record message, and a target region's map of a
     record, as their bytes rather than as a cell copied by its
     `type_info`; they wait for a program that needs the speed.

     **Flat unions, step 1's design, 2026-11-16** (the user chose them
     over unboxed returns, 2026-11-16). The Monte Carlo port's
     `qs_mesh.crossing` returns `transit(Cell, Facet)`, `escape_crossing`
     or `reflect_crossing`; its caller, in another module, switches on it.
     Each `transit` was a cell: on the gfx1030, a 64-byte arena block made
     and freed for each segment, 70% of tracking (merkurius-mc E1.1). LLVM
     inlines the arena but cannot remove the pair: the pointer carries a
     tag, and the free does the arena's bookkeeping.
     - *Which types:* two or more constructors, at least one with fields,
       no hidden fields, not exported abstractly, every field flat (as a
       record's), and at most `kMaxUnionFields` (8) fields over all the
       constructors. `RecordRule::IsUnion` decides from the
       `merk.type_def`s, so every module that sees the constructors decides
       alike, as for records. A union is not a flat field, so a record holds
       no union, and no union holds one.
     - *The value:* `!merk.record<"name">`, as a record's, an LLVM struct:
       the constructor's number in the type's order as an `i64`, then every
       constructor's fields in turn, each as a record holds it. A
       constructor's slots are its own, not shared with the others', so no
       field is reinterpreted; LLVM drops the slots nothing reads.
     - *Where:* in MakeRecords, as records. Every value of a union's term
       type becomes a value, boxed into its cell where a word or a cell is
       wanted: the places records are boxed, and an array's element, as
       unions are not inline in arrays. Boxing is a `merk.switch` on the
       value with one case for each constructor, each of which constructs
       the cell; unboxing, a switch on the cell. Liveness, the safepoints,
       FreeAtLastUse and last call modulo constructors skip a record's
       value already, as it holds no pointer.
     - *Lowered:* a construction inserts the number and its fields into a
       zero struct; a deconstruction extracts its slots; a test of a
       functor compares the number; a switch becomes a switch on the
       number, with the constructors' numbers as its cases.
     - *Unchanged:* the runtime, the descriptors (a union's has no
       `kFlat`), messages, maps and arrays, which see the cell.
     - *Later, when a program needs them:* unions inline in arrays and
       records, which want C's layout, slots shared between constructors.
     - *Rejected:* unboxed returns (a procedure whose every return
       constructs gets a worker returning the fields, as GHC's CPR): any
       type, but returned values only, and across modules only where the
       callee's body is copied, on the device, until interface files carry
       bodies. An allocator LLVM can remove: the tag in the pointer's low
       bits and the arena's free keep the pointer escaping, and the host's
       collector would need the same.

     **Flat unions, step 1, built 2026-11-16** (design document, Type
     representation, and Lowering, "Records"). As designed above, with:
     - *The place's figure of merit,* from the port's sources unchanged:
       6.36e6 segments a second with the crossing's cell, 2.02e7 with it a
       value, the same as the port's version with an unboxed crossing
       (design document, Measurements, "Flat unions in a GPU process").
     - *`maybe(int)`* is a union, as are other instances of the library's
       types whose fields come out flat; `map_maybe` of one boxes it at the
       casts to and from the polymorphic type.
     - *Tests:* `CodeGen/flat-unions.m`: returned in memory when too large
       for registers, a switch on the number, no cell in the procedures
       that make and switch on one, and the boundaries where it is boxed (a
       list, an array, `io.write`, a closure, `solutions`, unify, compare,
       `list.sort`, `map_maybe`), against mmc's output, with the collector
       at every allocation.

     **Decided by the user, 2026-11-12:** (a), inline on the host as on
     the GPU; and a fixed size as a library type, `fixed(T, n8)`, whose
     size is an ordinary type the library declares, so that the type
     checker keeps sizes apart and mmc still runs the programs.
     The fixed size is superseded by `tensor(T, [Shape])` (2026-11-29;
     Tensors and tiles), whose elements are scalars.

     **Were open, before step 2:**
     - **How the host holds an array of flat records.** (a) Inline on the
       host as on the GPU, with a lookup boxing the element into a cell, but
       for a lookup whose result is only deconstructed, which reads the
       fields in place, the usual case; polymorphic array code then needs
       the element's size, from its `type_info` or from the specializer.
       (b) Boxed on the host, as now, and packed or unpacked at each map or
       send: a copy and a pass over the array each time, against the bar
       of C, which copies once. (c) A type of its own, such as
       `record_array(T)`, inline everywhere, leaving `array(T)` as it is.
       Recommended: (a), since the array stays the one the program names,
       and the copy is one block, as C's is.
     - **How a fixed size is written,** since Mercury's types have no
       numbers: a pragma on the type naming the field and its size; a
       library type whose size a type-level marker gives, `fixed(T, n16)`;
       or tuples, which have a size but no indexing by a variable. Wanted
       first: an example from the user's OpenMP codes, to choose by.
     - **Records of several constructors** (tagged unions, as messages
       already may be) inside arrays: later, if a program needs them. By
       value in code: flat unions, step 1, above.
     - **Arrays whose length is known only at run time,** in records
       (discussed 2026-11-10). An array of scalars or enumerations is flat
       today only as a whole message; a record or tuple with an array field,
       or an array of arrays, "has no fixed size". Two ways, not exclusive:
       - *Packed messages.* A record with array fields may be a whole
         message, as one block: its fixed part first, each array field as an
         offset from the block's start and a length, and the elements after.
         Offsets from the block, not pointers, so a store, a DMA copy or an
         RDMA write moves the bytes unchanged, and the receiver reads the
         message where it lies, with no unpacking. Such a record is never an
         array's element, as its size varies. It covers metadata with data,
         such as a halo message `{tile, step, cells}`, which C also sends as
         one buffer. Ragged arrays are one with two fields, the elements and
         their offsets, as in CSR. Recommended, with step 2, as both need
         the same layout.
       - *Bounded arrays:* a capacity fixed in the type and a length field,
         such as `bounded(T, n64)` (the spelling as for fixed sizes, below).
         Of a fixed size, so a field, an element or a value in registers, at
         the cost of the space up to the capacity, as GPU codes' neighbour
         lists with a maximum count have it. Step 3 with a length; when a
         program needs it.
       - *Not planned: temporaries of variable length inside records.* The
         user, 2026-11-10: processes are handed the data they work on, so
         they are unlikely to need array temporaries, and the limit is
         acceptable for now. A GPU process can still make an array in its
         arena, as a value of its own.
     - **Narrow fields' layout:** `int8` to `int32` and enumerations at their
       C sizes, so a record of small fields is small; a float is 64 bits, as
       Mercury has no 32-bit float, which GPU codes use widely, to be
       raised separately.
   - **5b. The place table.** Place 0 is the host and each GPU of the node
     has a place of its own, with its kind, its architecture and its
     identity: liboffload's UID where the GPU has a UUID, and otherwise its
     PCI address, from the kernel's topology in sysfs, as liboffload gives
     none (design document, "What the plugins lack"). A GPU process's handle
     carries its GPU's place. Nodes exchange their tables at the handshake.
   - **5c. The queue in the GPU's memory.** The mailbox's memory, on the GPU,
     owned by the mailbox: a sender reserves space in it and writes the
     message's bytes, and the receiver reads it there. A message that a
     selective receive passes over is moved to the host's list for the
     mailbox, so that it does not hold the queue's space.
   - **5d. Routing by place.** `send` to a handle of a GPU place: from the
     host, into the GPU's queue; from a GPU process on the same GPU, straight
     into the queue, with no host on the way; from another GPU, through the
     host until peers write to each other's memory, which this machine's one
     GPU cannot test.
   - **5e. Measurements,** in the design document: a ping-pong between two
     GPU processes on one GPU, through the host before 5d and direct after
     it, and from the host to a GPU process, before and after 5c. Each
     beside the same written directly in HIP or C, a ping-pong through
     pinned memory and a queue in device memory, so that the gap to code
     written by hand is measured, not guessed: that is the bar.

   **After step 5,** each a step of its own:
   - **Arrays freed at their last use** in GPU processes, where uniqueness
     shows it (compile-time garbage collection), so that a GPU process that
     lives long does not grow.
   - **`send_slice` and `send_tile`,** copying a range or a tile straight
     into the receiver's queue: a rectangular DMA, which liboffload does not
     expose, or a strided copy kernel.
   - **Multi-dimensional arrays and views** as strided descriptors, following
     `memref`.
   - **Shared arrays,** counted, in a heap of their own from libc's `malloc`
     on the device, with views; for reductions and pools of workers
     (Distributing work).

   **Open, to decide before the step that needs it,** by the experiments
   of Choosing among the ways, above:
   - **How the host writes into the GPU's memory (5c),** by E1. Copying each message
     with a DMA from pinned memory costs a copy's latency per message.
     Writing through host-visible device memory, a large BAR, which a
     consumer Radeon may not offer. Or the queue's slots in host memory, as
     now, with the GPU copying each message into its memory once. To be
     measured on this machine before choosing.
   - **What a GPU sender on the same GPU reserves with (5d):** an atomic on
     the queue's tail in device memory, and how a full queue spills.
   - **Whether a type with a string field is a message,** such as
     `greet(string)`: not one block, so not in the first version; a header
     and a tail would allow it.

   **Papers,** downloaded 2026-11-10 from mercurylang.org's papers page to
   `~/Downloads/Mercury/` (Execution, Memory, Parallelism), and what each
   serves:
   - *The execution algorithm of Mercury* (Somogyi, Henderson and Conway,
     JLP 1996): the type, mode and determinism information is used for
     speed, not paid for with it. The stance of the whole step.
   - Mazur's thesis, *Compile-time garbage collection for the declarative
     language Mercury* (KU Leuven 2004), and *Practical aspects for a
     working compile time garbage collection system* (ICLP 2001): freeing
     and reusing arrays at their last use, after step 5.
   - *Runtime support for region-based memory management in Mercury* (Phan,
     Somogyi and Janssens, ISMM 2008), Phan's thesis (KU Leuven 2009) and
     *Path-sensitive region analysis* (Phan and Janssens, PPDP 2009): a
     region's arena is a region in their sense; their analysis is the way
     to finer ones, if regions' code ever needs them. The ISMM paper
     measures regions about 25% faster than Boehm's collector on their
     benchmarks.
   - *Run time type information in Mercury* (Dowd et al., PPDP 1999): the
     generic operations that step 4e's walk is, which flat messages leave
     to the host.
   - *Compiling Mercury to high-level C code* (Henderson and Somogyi, CC
     2002), for code that the target's compiler optimizes well, and
     *Accurate garbage collection in an uncooperative environment*
     (Henderson, ISMM 2002), the shadow stack, for the host's collector in
     chunk 3, not the device.
   - Bone's thesis, *Automatic parallelisation for Mercury* (Melbourne
     2012): work stealing and parallelising only where profiling says it
     pays, for Distributing work.

**Rejected alternatives.**
- **The whole program on the GPU,** run by `llvm-gpu-loader` as libc's tests
  are. Half of the runtime lives on the host: the scheduler, TCP between
  nodes, the collector, and mailboxes that hosts and GPUs share. The loader
  serves only libc's opcodes. It stays an option for testing device code.
- **A process as a `nowait` target region.** It is still `omp target`, with
  OpenMP's maps and a libomp task on a host thread for as long as it lives.
- **A process's kernel in OpenMP's image,** launched by liboffload. The two
  would share globals, but libomptarget does not give the program handle that
  it made, and launching a kernel that OpenMP's lowering made would need its
  kernel environment. It could come later, if libomptarget gives the handle.
- **The CUDA and HIP runtime's registration** (`__llvmRegisterFunction`).
  That is the interface clang's generated code uses for those languages, and
  not one for other languages.
- **HSA directly.** It would redo the plugin, and liboffload covers CUDA and
  Level Zero devices too.

## The halo exchange

Proposed 2026-11-09; nothing is built. Implementation waits until several
machines are available, as real numbers need them. It is the design document's
second acceptance criterion (GPU processes): a stencil on a grid split across
GPUs, against an MPI+HIP program doing the same, to show whether communication
overlaps computation.

**First version, without overlap.**

- A 2D grid split in one dimension, each piece owned by one target region, with
  a left and a right neighbour. On one machine, several nodes on one GPU over
  loopback, as the ping-pong has.
- **One mailbox for each direction,** "from left" and "from right", made by the
  region that receives from it. A device's receive takes the first message
  (The device's side of the first slice, decision 4), so mailboxes do what MPI's
  tags do, and the type of a mailbox's messages is checked.
- **Each step:** copy the edge rows into arrays, send them, receive the
  neighbours', compute. A send hands over a unique array, so a buffer cannot be
  reused before the send has finished.
- This gives the baseline that overlap has to beat.

**Second version, with overlap:** start the interior, and fill in the edges when
they arrive.

**Open.**

- **A send from a device waits for the host,** so a region cannot compute during
  it unless the computation is in separate teams or regions. This is the main
  question for overlap, and it may bring back the send ring (The send ring), for
  overlap rather than latency.
- **Array speed,** 0.8 to 1.5 GB/s with a second copy on the host, limits a large
  halo.
- **The recovery benchmark** (a GPU process killed during the exchange) needs
  monitors across nodes, a way to report a dead GPU process, and a receive that
  does not wait forever.
- **The MPI+HIP program** to compare with is not written.
- **Decomposition in two dimensions** and corners are left for later.

## GPU processes that run loops: cooperative kernels

Proposed 2026-11-11 for step 3 of the demo (A demo: a stencil whose active
region moves). Decided by the user the same day: a GPU process runs its own
data-parallel loops, as a kernel of many teams launched cooperatively, rather
than a host process driving the GPU with target regions ("If we need to
implement something to make the sparse tiles work, we should implement
that"); and development is on the gfx1030, which drives the display, with
the process limited to some of its compute units by a CU mask.

**Why.** A GPU process today is one team, whose initial thread runs the
kind's predicate (GPU processes without `omp target`, 4b). A place that owns
many tiles must step them all with the whole GPU, between its messages, as
the design document has it: "Between messages it may run data-parallel
loops." Rejected: *the process launching each loop as a kernel from the
GPU,* by writing the launch packet into a queue, which would repeat the
plugin's arguments and environment for an OpenMP kernel on the device; and
*the process asking the host to launch each loop,* which costs a round trip
and a launch, 15 to 40 µs, every loop.

**What LLVM has,** read on 2026-11-11:
- **liboffload's API has cooperative launch:** the launch property
  `OL_KERNEL_LAUNCH_PROP_TYPE_IS_COOPERATIVE`,
  `olGetKernelMaxCooperativeGroupCount` and
  `OL_DEVICE_INFO_COOPERATIVE_LAUNCH_SUPPORT`, with unit tests
  (`offload/unittests/OffloadAPI/kernel/olLaunchKernelCooperative.cpp`).
  CUDA's and Level Zero's plugins implement it. AMDGPU's refuses it:
  "cooperative kernel launch not supported for AMDGPU".
- **ROCr** has cooperative queues (`HSA_QUEUE_TYPE_COOPERATIVE`, by GWS,
  the global wave sync), but not on gfx1030: its agent reports
  `HSA_AMD_AGENT_INFO_COOPERATIVE_QUEUES` false (probe, 2026-11-11), and 80
  compute units, all of them fully enabled for cooperative dispatch. Queues
  take a CU mask (`hsa_amd_queue_cu_set_mask`, in pairs on processors with
  work group processors, as gfx10's), ANDed with the process's
  `HSA_CU_MASK`.
- **No barrier across teams** in OpenMP's device runtime or ours.

**Design.**

- **(a) Cooperative launch in AMDGPU's plugin,** for upstream, as CUDA's.
  - *The largest count of teams* that are resident at once: the compute
    units the queue may use, times the teams a compute unit holds, from the
    kernel's metadata, its waves a team, VGPRs, SGPRs and LDS, against the
    processor's limits, as LLVM's AMDGPU occupancy computation counts them.
    At most `HSA_AMD_AGENT_INFO_COOPERATIVE_COMPUTE_UNIT_COUNT` compute
    units.
  - *A launch of more teams than that is refused,* as CUDA's is.
  - *Residency:* on a processor with cooperative queues, the launch goes to
    one, which guarantees that the teams run together. Without them, as on
    gfx1030, teams that fit are resident unless other work holds the compute
    units, and then they become resident when it ends; what never ends, such
    as another cooperative kernel on the same units, can deadlock it. That
    is documented, as HIP's is for such processors (to check).
  - *Tests:* liboffload's existing unit tests, which skip without the
    support, and a kernel that crosses a barrier across teams.
- **(b) A CU mask.** For development on a GPU that drives the display, the
  process's GPU work is limited to some of the compute units, so that the
  display always has free ones. First by `HSA_CU_MASK`, which ROCr applies
  to every queue of the program, set by the tests that run cooperative
  kernels and by `utils/gpu/with-gpus.py` when asked. The count of (a)
  takes the queue's mask (`hsa_amd_queue_cu_get_mask`). Later, if places
  share a GPU (Several places on one GPU, open, in the demo), a mask a
  queue, which liboffload's API does not have yet.
- **(c) A barrier across teams,** in the device runtime: each team's thread
  0 arrives after a barrier of its team, on a counter in device memory with
  a sense that flips each time, and waits with `s_sleep`; then the team's
  barrier again. Its cost, measured, against a kernel launch.
- **(d) A process's kernel runs its loops on its other teams, by a schedule
  of ours.** Decided by the user 2026-11-11, replacing the first design,
  "a process's kernel as an SPMD kernel of OpenMP's", which could not be
  built:
  - *The omp dialect has no such kernel.* An SPMD `omp.target` must capture
    an `omp.loop_nest` ("SPMD kernel must capture an 'omp.loop_nest'
    operation"), a tight `target teams distribute parallel do`; sequential
    code with loops between messages is a generic kernel, in which every
    team's main thread runs the sequential code.
  - *One thread of a wave cannot run the process while the others wait.* A
    team's barrier (`s_barrier`) counts waves, so every lane of a wave must
    reach it on the same path; a wave whose lane 0 runs the process and
    whose other lanes wait elsewhere would execute each barrier twice and
    deadlock the team. OpenMP's generic mode keeps the main thread's wave
    out of the work for the same reason.
  Rejected with it: *emulating an SPMD kernel of OpenMP's by hand,* with the
  kernel environment, `__kmpc_target_init` and `__kmpc_parallel_60` around
  the process, so that `__kmpc_distribute_for_static_loop` runs the loops,
  which copies OpenMP's internal ABI into merkc and the runtime, and breaks
  when it changes, as the device environment's size did (2026-11-11); and
  *a kernel kind of its own in the omp dialect and OMPIRBuilder,* upstream,
  the most correct, but a large project before any tile; it could replace
  the schedule later.

  The design:
  - *The kernel* stays a plain kernel, launched by liboffload, now
    cooperatively, with as many teams as are resident at once, of 256
    threads unless the kind says otherwise.
  - *Team 0 is the process's.* Lane 0 of its first wave runs the kind's
    predicate, as the one team's initial thread does now; the other lanes
    of that wave end, and its other waves only take part in the barriers
    across teams. Every other team is a worker. Rejected: *team 0's other
    waves as workers too,* which a barrier after each round of a loop would
    deadlock, as the process's wave does not take part; one team of the
    launch is the cost, about 1% at 256 threads.
  - *A loop:* merkc outlines a loop's body in a process's predicate into a
    procedure of the kernel's module, with the values it uses passed in a
    block of device memory. At the loop, the process writes the loop's
    number, its bounds and the block into the process's control block, a
    barrier across teams starts the workers, and a second one ends the loop.
    Each worker team waits at the barrier, reads the control block, and
    calls the loop's procedure through a `switch` that merkc makes over the
    module's loops, so there are no function pointers. The process ending
    tells the workers to end.
  - *The schedule,* in `libmerkdevice`: the worker teams' threads take
    iterations in rounds, a block of consecutive iterations to each team
    and one to each thread, with a team barrier after each round, as the
    barrier after each round does for OpenMP's loops (Dense stencils).
    Reductions: each thread's partial result, combined in the team, then
    across teams after the barrier that ends the loop, by the process.
  - *The directive:* `%$omp teams distribute parallel do`, without `target teams`,
    as the process's kernel is the teams; a loop under another directive in
    a process's predicate is reported. Its checks are a parallel loop's.
  - *Memory:* the control block and the values' blocks are in the process's
    arena; arrays the process makes are in device memory, which every team
    addresses, so a loop reads and writes them in place.
  - *Sharing a GPU between its processes,* decided by the user 2026-11-11.
    Two processes that each took as many teams as fit would hang: the
    second cannot become resident while the first waits for it, as pinger
    and ponger of `process-gpu-messages.m` would. So each process's queue
    has a CU mask of its own, and the runtime partitions each GPU's compute
    units (of those `LIBOMPTARGET_AMDGPU_CU_MASK` leaves): a kind whose
    module has no process loops runs as one team on a small set of compute
    units that such processes share; a kind with loops takes compute units
    of its own, by default all those free, and a spawn that finds none
    fails with an error that says what holds them, rather than hang. Its
    teams are counted on its queue's mask, so they are resident at once.
    Rejected: *a budget of teams on queues that share the GPU,* whose
    kernels' work groups need not fit together, as the hardware places
    them and kernels differ in registers, so a hang stays possible; and *at
    most one process with loops on a GPU,* which would allow one tile
    process a GPU. Replaced 2026-11-11 by one kernel for a GPU's
    processes (below), as queues of their own run out and kernels that
    share a queue may run one at a time.
  - *Parts,* each a commit of its own: (d1a) queues with a CU mask of their
    own in liboffload (`olCreateQueueWithComputeUnitMask`, as HIP's
    `hipExtStreamCreateWithCUMask`), each on an HSA queue of its own, and
    the cooperative count on a queue's mask
    (`olGetKernelMaxCooperativeGroupCountOnQueue`), an upstream candidate;
    (d1b) the runtime's partition of each GPU's compute units; (d1c) the
    kernel's teams, the control block, the workers' loop and the end,
    without loops, the existing GPU process tests passing; (d2) loops without
    reductions, outlined, with the schedule; (d3) reductions; (d4) the cost of a
    loop and of the barrier across teams, measured, against the same loops in
    target regions.

**(d1a) done 2026-11-11:** queues with compute units of their own.
- `olCreateQueueWithComputeUnitMask` gives a queue a stream on an HSA queue
  under `hsa_amd_queue_cu_set_mask`, which the queues of one mask share, made
  for the first and destroyed with the last. An HSA queue for each first
  oversubscribed the GPU's scheduler when lit ran processes in parallel
  ("Runlist is getting oversubscribed", 107 times in a minute, 2026-11-11), as
  each process has a queue of its own. Kernels on one HSA queue run at once: a
  kernel packet does not set the barrier bit, and a stream pushes a barrier
  packet, which holds up the whole HSA queue, only behind an operation of its
  own, which a process's kernel, the first on its stream, never is; a host
  function is a signal handler, not a packet. But a kernel that uses scratch
  may run alone (One kernel for a GPU's processes, below), which the API's
  text says since. A queue destroyed while busy is
  never reused by another, but released once done, when a queue is next
  created or destroyed, or with its context. A mask must set some of the units
  that `olGetDeviceComputeUnitMask` gives: `LIBOMPTARGET_AMDGPU_CU_MASK`'s, or
  else ROCr's for its queues (none known under `HSA_CU_MASK`, the ROCr 7.2
  bug, which is reported).
- `olGetKernelMaxCooperativeGroupCountOnQueue` counts on the queue's own
  mask by the KFD model of (b); a cooperative launch on the queue is
  refused above it.
- Measured on the gfx1030 with a kernel that records each work group's
  HW_ID1: all 80 units ran on 40 WGPs, units 0-39 on 20 (5 in each SE),
  0-3 on SE 0's and SE 1's first WGPs, 0-1 on SE 0's alone, 2-3 on SE 1's
  alone: the mask reaches the hardware, dealt as (b) models it.
- Found on the way, fixed first as commits of their own: a queue destroyed
  while busy was never reused (`getOutstandingQueue` tested an `Expected`
  for an error, not its value), and a queue destroyed while idle lost its
  `__tgt_async_info`, about 110 bytes each.
- Tests: OffloadAPI unittests `olGetDeviceComputeUnitMask`,
  `olCreateQueueWithComputeUnitMask` (64 busy limited queues destroyed in
  turn, with plain queues between), and
  `AllGroupsResidentOnLimitedQueue`: on half the units the count is below
  the device's, every work group meets at the barrier, and one more is
  refused.

**Decided 2026-11-11: one kernel for a GPU's processes,** replacing (d1b),
(d1c) and the partition of compute units between processes. The user: "I
think we should go with one kernel per gpu", with a kernel for each phase of
a computation, as "having too wide of a variety would perhaps affect
performance because of register pressure". Found while testing (d1b), which
gave each process a kernel of its own on a queue limited to the compute
units that processes share:

- *Queues run out.* KFD maps 8 compute queues of the gfx1030 to its hardware
  (`num_cp_queues` in the KFD topology), for all programs together, and as
  many processes as it has VMIDs. Beyond them it time-slices the queues
  ("Runlist is getting oversubscribed"), by preemption, which failed and
  reset the GPU that drives the display on 2026-11-11 ("qcm fence wait loop
  timeout expired ... unsuccessful queues preemption"). A GPU test
  program uses 3 HSA queues at most (sampled from
  `/sys/class/kfd/kfd/proc/*/queues`); the four GPU tests that lit runs at
  once (`MERK_LIT_GPU_JOBS`) need 12. A queue for each process with loops
  would allow a few of them a GPU here.
- *Kernels that share an HSA queue may run one at a time.* A dispatch that
  needs more scratch than its HSA queue has makes ROCr give the queue more;
  if ROCr does not keep it, the scratch serves one dispatch at a time
  (`AMD_QUEUE_PROPERTIES_USE_SCRATCH_ONCE`, read in ROCr 7.2.0's
  `amd_aql_queue.cpp`, not measured). Measured with two kernels that each
  wait for the other on one HSA queue (a timeout of about 2 s makes ones that
  run in turn report it), at 3181ee73b1fc:

  | The kernels | Ran at once |
  | --- | --- |
  | no scratch, or a fixed frame of 260 bytes | yes |
  | a dynamic stack of 1024 to 1792 bytes a lane | yes |
  | a dynamic stack of 1920 bytes or more, or the plugin's 16 KiB | no, in either order, also beside a kernel without scratch |
  | 16 KiB after a kernel that grew the queue's scratch, or with `HSA_SCRATCH_MEM=16384` | no |
  | 1792 bytes after kernels with scratch on 1 other queue / on 3 | yes / no |

  So whether two processes run at once depends on the scratch of the
  program's other queues: no stack size is safe. `process-gpu-messages-gpu`
  hung that way under (d1b): its kinds use a dynamic stack, and pinger waited
  behind ponger.
- *Where the hardware places kernels is not known.* Kernels that differ in
  registers might fragment a SIMD's register file, so a count of what fits
  need not hold for kernels of several kinds.

The robust shape is one dispatch that never ends on each HSA queue, and so
one kernel for a GPU's processes.

- *The kernel and phases:* `merk_place`, one in each module's process image
  (as each module has one), with a `switch` over the module's kinds and
  loops. A module is a phase: the loops of one computation, such as a
  stencil's, go in one module and share its kernel, and a computation with
  phases that want different code starts each phase's main process from a
  module of its own. The runtime launches a module's kernel cooperatively at
  the first spawn of one of its kinds on a GPU, on a queue limited to the
  compute units that `LIBOMPTARGET_AMDGPU_CU_MASK` leaves, with as many teams
  of 256 threads as are resident at once there
  (`olGetKernelMaxCooperativeGroupCountOnQueue`), and waits for them all to
  start before any spawn uses it.
- *Scratch can hold teams back* (found 2026-11-11, gfx1030, ROCm 7.2.0).
  The cooperative count takes the kernel's registers and local memory, not
  its scratch. A kernel with a dynamic stack gets the plugin's size, 16 KiB
  a lane unless `LIBOMPTARGET_STACK_SIZE` says otherwise, and of a kernel of
  four teams the GPU ran one: the others, held back until a team ended,
  never started, and a process in their slots never ran. With 1 KiB all
  four ran. A call of a function that is not `norecurse` makes the stack
  dynamic, and `llvm.trap` is not `nocallback`, so LLVM infers `norecurse`
  for no function that traps: the device runtime's `Fail`, which every
  kernel calls, ended with a trap that it never reaches, as the host ends
  the program first. It ends the wave instead (`s_endpgm`), and a kernel
  without recursion has a fixed frame (`process-kernels.m` checks it).
  Code that recurses, or a call of a generated procedure that traps and is
  not inlined, still makes the stack dynamic, as `process-gpu-messages`'
  kinds and `process-gpu-arrays`' at -O0 do. So the runtime launches the
  kernel with a stack of its own, 1 KiB a lane, now 1536 bytes (below)
  (`MERK_GPU_PROCESS_STACK_BYTES`), through liboffload's launch property
  `OL_KERNEL_LAUNCH_PROP_TYPE_STACK_SIZE`, which we added to the AMDGPU
  plugin for it. And each team counts itself started
  (`PlaceTable::started`), and the launch waits for them as a target
  region's teams wait for each other (`MERK_TEAMS_STALL_MILLISECONDS`): a
  spawn that launches a kernel whose teams do not all start fails, naming
  the counts (`process-teams-gpu.test`). Since 2026-11-16 it launches the
  kernel again with as many teams as started, and fails only if none start
  (design document, GPU processes).
- *The stack is checked* (2026-11-11). A GPU's stack overflows silently,
  and a kernel's fixed frames take part of it (`process-gpu-messages`'
  took 1056 bytes, more than its 1 KiB). So:
  - *At compile time,* each call in GPU process code of the module that may
    recurse and is not a tail call is warned of, after lowering to the LLVM
    dialect, where tail calls are known (`WarnGpuRecursion`).
  - *At load,* the host's compile has read what the kernel's calls take
    outside any recursion from the image's metadata
    (`.private_segment_fixed_size`, if `.uses_dynamic_stack`), and
    registered it. The runtime refuses an image whose calls take more than
    the stack, naming `MERK_GPU_PROCESS_STACK_BYTES`, as nothing checks code
    that does not recurse, and otherwise sets the image's
    `merk_device_stack_bytes` to the stack.
  - *At run time,* each procedure on a cycle of calls that are not tail
    calls, or that makes an indirect call, checks at its entry, after the
    optimizer (`AddDeviceStackChecks`), that the stack pointer, after its
    frame, plus what its calls may take below it fits in the stack, and
    otherwise ends the program with "stack overflow in a GPU process". What
    the calls may take is the backend's: `llvm.amdgcn.callee.stack.size`,
    which we added to the AMDGPU backend for it, is the function's resource
    usage symbol `.L<f>.private_seg_size` (its frame and its callees' most,
    leaving out calls back into its cycle) less its frame, a literal that
    the asm printer emits once the frame is known. A first version compared
    the stack pointer with one limit, the stack less the kernel's fixed
    frames, which is safe but fires falsely at a check on the kernel's
    deepest path, whose frames above it count twice:
    `process-gpu-messages`' first copy of a message failed so with 1536
    bytes, and would have needed about twice its 896 fixed bytes.
  - *The optimizer's inferences are dropped* where the checks make them
    false: it had found the recursive procedures, and those that call
    them, to touch no memory and need no flat scratch (`amdgpu-no-*`), so
    the kernel did not set flat scratch up, and the report of an overflow,
    which builds its RPC port on the stack through a flat pointer, faulted
    at 768 bytes a lane (0x6000, 768 × 32 lanes). `ForgetInferredAbove`
    drops them from the checked procedures, their callers and their calls;
    the device's link infers the `amdgpu-no-*` again.
  - *The runtime's copy of a message checks too:* it recurses on the
    message's structure (`copy.h`, `CopyTyped`, a Memory's `CheckStack`,
    inlined into the copy, with `llvm.stacksave` and the callee stack size
    as above), and its scalar fields take no call, so that a flat record
    does not recurse. The device's `Fail` sends its text in two parts, which
    the host joins, rather than build it in a 160-byte buffer on the stack,
    which was the copy's deepest path: `process-gpu-messages`' fixed frames
    went from 1056 to 896 bytes, 544 of them `merk_process_dispatch`'s
    (device runtime code that LTO inlined, and saved registers: AMDGPU's
    calling convention has a callee save the VGPRs v40-v47, v56-v63, ...
    that it uses, 4 bytes a lane each; `CopyTyped`'s 176 bytes are all
    saves).
  - *The default stack is 1536 bytes:* a copy level takes 176 bytes, and
    with 1 KiB a message with a mailbox in it had 128 bytes below the fixed
    frames, where it had overflowed silently before the checks.
  - *How large a stack can be:* ROCr allocates scratch for every wave slot
    of the GPU, 80 CUs × 32 slots × 32 lanes on the gfx1030, and keeps it
    bound to a queue, reused, only up to `HSA_SCRATCH_SINGLE_LIMIT`, 140 MiB
    by default: 140 MiB / 81920 lanes is 1792 bytes, the boundary measured
    above. Above it, the scratch serves one dispatch, which holds a kernel's
    teams back. Without async reclaim, all such bound scratch is limited to
    an eighth of the scratch pool too. The hardware allows about 256 KiB a
    lane. Raising `HSA_SCRATCH_SINGLE_LIMIT` from the runtime is not yet
    measured.
  Open: the measurements above say no stack larger than about 1792 bytes is
  safe beside other queues' scratch, and 1536 is not measured beside three;
  `merk_process_dispatch`'s 544 bytes; `nocallback` on `llvm.trap` upstream;
  the same checks in target regions' code, whose stack is the plugin's.
- *Phases take turns on a GPU's compute units.* A kernel ends when its last
  process ends, which frees its units for the next phase's. A spawn of a
  kind of another module while a kernel holds them fails, naming the module
  that holds them, rather than waiting, which could deadlock if the running
  processes wait for the new one. So a program ends a phase, as by its main
  process ending once its workers report, and then spawns the next phase's
  main process. A kernel launched after another on the same HSA queue waits
  for it to end, which is safe as it does end, whatever ROCr does with
  scratch. Two computations at once on one GPU are an exception: kernels on
  disjoint compute units, each on a queue of its own, as few as the
  hardware's queues allow.
- *Waves and teams:* a process without loops takes a wave, whose lane 0 runs
  the kind's predicate, so a team of waves that never cross a team barrier
  holds 8 of them on wave32; a process with loops takes a wave for itself and
  whole teams as workers, which cross team barriers together and a barrier
  across the process's teams (c), at which the process's wave arrives alone.
- *Spawn:* the host's runtime finds free waves and teams, writes the
  process's slot (kind, arguments, arena, mailbox) and releases its
  assignment word, which idle waves poll, sleeping. A spawn that finds too
  few fails, with what holds them, instead of hanging. The end of a process
  is written to its slot, which the host's bridge thread reads, as there is
  no kernel end to follow.
- *Scratch:* the kernel's one dispatch has all of it, at the kernel's private
  size for every resident wave, 512 KiB a wave at the plugin's 16 KiB a lane,
  640 MiB over 40 compute units; a per-launch stack size in liboffload would
  make it the program's choice.
- *Balancing work.* Which worker takes which work, from a pool or by
  stealing, stays library code over processes and mailboxes (Distributing
  work, above), with either shape. But one kernel gives every GPU waves
  that are already running, which can take work from its own queue, a
  dispatcher or a peer's without the host; a spawn that is a write to a
  slot, microseconds, which fits or fails, instead of a launch of 15 to 40
  µs and a guess at residency; and worker teams that move between the
  phase's processes between chunks of a loop, if loops take chunks from a
  counter rather than a static split. Kernels of their own fix each
  process's teams for its life, and a GPU's free compute units belong to no
  kernel that could take work.
- *The cost:* the kernel's registers, and so its occupancy, are those of the
  module's heaviest kind or loop, measured with (d4) against kernels of
  their own, which phases in modules of their own keep to what a phase
  needs; the kernel holds its compute units while its phase has processes,
  idle or not; a phase runs only the code of its module; and a kernel
  launched again for the next spawn after its last process ended costs a
  launch, to measure in (d4), with a short wait before a kernel ends if it
  shows. A fault in a process ends them all, as ROCr ends the program on a
  GPU memory fault anyway.
- *Rejected:* *kernels of their own on a queue the processes share* ((d1b)
  above), by the measurements; *a small stack for process kernels,* whose
  safe size depends on the rest of the program; *an HSA queue for each
  process,* which runs out at 8 here; *raising ROCr's limits*
  (`HSA_SCRATCH_MEM`, `HSA_SCRATCH_SINGLE_LIMIT`), which apply to every
  queue of the program, each then with scratch for all 80 compute units,
  2.7 GB at 16 KiB a lane; *all of a program's kinds in one kernel,* linking
  the modules' process images into one, whose registers would be those of
  the heaviest kind of any phase; and *phases' kernels sharing compute units
  at once,* which brings back what fits and scratch.
- *What (d) above keeps:* the cooperative launch, the barrier across teams
  (c), the outlined loops and their `switch`, the schedule and the
  directive. What changes: a process takes a wave, not team 0, and its
  teams are those the runtime gives it in the kernel, not the whole launch.
- *Parts,* each a commit of its own: (p1) `merk_place` with processes
  without loops, launched at a module's first spawn on a GPU and ended with
  its last process, with spawns that do not fit, or that find another
  module's kernel, failing, the GPU process tests passing; (p2) processes
  with loops: worker teams, the control block and the barrier across a
  process's teams; then (d2), (d3) and (d4) as above. Of (d1b), the
  runtime's lists of each GPU's compute units stay.
- *Open:* how data outlives a phase, as a process's arena is freed when it
  ends: the ending phase sends what the next needs, or it lives in memory
  that the program owns rather than a process; whether the queues of one
  mask still share an HSA queue, which only one queue a GPU would use.

**(p1) done 2026-11-11.** The device's compile makes a start
`merk_process_<kind>`, which loads the kind's arguments and mailbox handle
from the process's words, and `merk_process_dispatch`, which starts a kind
by its number, its place among the module's GPU kinds; the host registers
the kinds' names with the image. `merk_place` (`runtime/device/
process-start.cpp`) is the image's one kernel. `runtime/place.h` is its
table, in host memory: a slot for each wave, with state, kind, arena and
words, and a flag that ends the kernel. Lane 0 of each wave polls its slot
with `s_sleep`, clears the process's arena, runs it and sends
`rpcProcessEnded`. The host (`runtime/gpu-processes.cpp`) launches the
kernel cooperatively on one queue per GPU, with as many teams of 256 threads
as are resident at once, and frees each launch's table after it ends. A
spawn fails, rather than waits, if another module's kernel runs or no slot
is free. What differs from the plan:
- *The kernel's compute units.* On every unit that the mask leaves, the
  kernel holds every team slot, so target regions beside a GPU process
  never became resident: `omp-target-region-rings-gpu` hung. For now the
  kernel takes the first pair of units, as (d1b)'s processes of one team
  did (Temporary in `Ready`). Open below.
- *Tests:* `%gpu-env` in `test/lit.cfg.py` sets
  `LIBOMPTARGET_AMDGPU_CU_MASK`, `0-39` unless the environment gives one,
  for programs that spawn GPU processes. `process-places-gpu.test`: a
  module's processes one after another, a spawn of another module's kind
  while the first module's kernel runs, and spawns until no slot is free,
  which fails. Its last run, which fills every slot, has not been run on
  the gfx1030.
- *A phase that follows another* needed a monitor of a GPU process, done
  below: a process answers before its wave tells the host that it ended,
  so a spawn of the next phase's kind right after the answer could still
  find the kernel running.

**Monitors of GPU processes, done 2026-11-11.** A GPU process has a record
on the host (`NewGpuProcessRecord` in `runtime/process.cpp`), which owns its
mailbox and is never run, so that `monitor` and `demonitor` work on it as
on a host process's. When the device reports the end (`rpcProcessEnded`),
the host frees the slot, ends the kernel if it was the last, closes the
mailbox, fires the record's monitors (normal; a fault in a GPU process ends
the program) and frees the record, in that order: a watcher that spawns the
next module's kind on the down message finds the kernel ending, and the
spawn launches the next kernel after it. A monitor made after the end says
noproc, by the closed mailbox. A host process that receives from a GPU
process's mailbox is now an error, as for any other process's, where it
used to take the mailbox over. Tests: `process-places`, cases `phases` and
`steal`. Rejected: monitors on the mailbox itself, which a close before the
end, or the slot's reuse, would leave pointing at another mailbox.

Found while testing, each fixed in a commit of its own first: the device's
compile copied a library descriptor without those its fields name
(`process.down_info`'s); and the runtime's errors ended the program with
`std::exit`, whose handlers freed host memory that a running kernel read,
so the GPU faulted.

**(p2) done 2026-11-11: loops across a process's teams.**
- *The directive:* `%$omp teams distribute parallel do` on a `do` loop, in a GPU
  kind's code or a predicate of the module that it calls. The driver passes
  `-fprocess-loops` to the kernels' compile when the program is compiled
  with `-fopenmp`, which reads the directives without OpenMP; without
  `-fopenmp` they are comments and the process runs its loops itself. On
  the host, as in a kind spawned there, it is a parallel do. check-gpu-code
  reports any other directive in a GPU kind's code, the loop outside such
  code, and the loop in a target region, as not yet implemented: there it
  would be OpenMP's, under `target teams`. Reductions are not yet
  implemented (`process-loops-errors.m`).
- *The compile:* each loop's body is outlined, numbered, and called from
  `merk_process_loop` by its number with the counter and the loop's words
  (`kProcessLoopWords`, 32), which the process writes into its control
  block (`merk_device_loop_values`) before `merk_device_process_loop`. The
  host's registration says which kinds run loops (`loops`, a `'0'`/`'1'`
  string by kind number).
  - A flat record that a loop takes (one constructor, no hidden fields, at
    least two fields, all integers or floats) goes a word per field
    (2026-11-20, f08750271e46, `LoopRecord`, for every kind of loop): it is
    taken apart before the loop's words and made again for each call of
    the body, so neither side makes a cell. Other records still go as one
    boxed word. Boxed once a tile in a worker team's first wave, an 88-byte
    record cost the SERGHEI port's kernel 3 a GPU malloc a tile, never
    freed until the process ended: 30.6 ms a step, now 1.57 (design
    document, Measurements, SERGHEI's shallow water, ported).
    (`process-loop-records.m`.)
- *The runtime:* a spawn of a kind with loops reserves as its worker teams
  every team of the module's kernel whose slots are all free, other than
  its own, and fails, saying so, if there is none (`ReserveWorkers`). Under
  `set_worker_teams(Place, share(K))` it takes only the first of them up to
  a K'th of the kernel's teams, at least one, so that K such processes run
  loops at once (step 4 of the demo, (m1), 2026-11-12). The
  reserved slots record the process's slot, the team's number among the
  workers and how many; the process's wave makes its control block in its
  arena and sets them working. The waves of a working team take
  iterations in rounds (a team's threads a block of consecutive ones, the
  teams apart by all of their threads), with a barrier across the team
  after each round (d2, 2026-11-11), so that its waves stay together, as
  the device runtime's loops do for stencils, and a
  barrier between the process and its workers (`ProcessArrive`,
  `WorkerArrive`) starts and ends each loop. When the process ends its
  workers set their slots reserved again before it tells the host, which
  then sets them idle. Every lane of a wave now stays in `merk_place`, so
  that a worker team's whole wave works; lane 0 alone runs a process.
- *Tests:* `process-loops.m` (the compile, and runs at the host, parallel
  and sequential) and `process-loops-gpu.test`: loops over arrays of one
  to a million elements, a loop through a predicate, a negative step,
  floats, an empty loop, an echo beside the worker, a second worker that
  finds no team, and the arena's memory freed.
- The kernel took the first pair of compute units then, so a worker had
  few teams; the percentage below replaced it.

**(d3) done 2026-11-11: reductions in loops across a process's teams.**
- *The compile:* a reduction's value before the loop goes into a word of
  the control block's results (`merk_device_loop_results`), and
  `merk_device_process_loop` takes the number of reductions, at most 8
  (`kProcessLoopReductions`); after the loop the results' words are the
  reductions' values. Beside `merk_process_loop`, which now also takes
  the thread's partial results, loading each reduction's value from them
  and storing the body's next value back, the compile makes
  `merk_process_loop_start`, which sets them to the operators'
  identities, and `merk_process_loop_reduce`, which combines two sets by
  the operators; both switch on the loop's number. The identities and
  combiners are those of the target regions' `omp.declare_reduction`
  (`ReductionIdentity`, `ReductionCombine`).
- *The runtime:* each worker thread keeps its partials on its stack. After
  its last round a team combines them: in each wave by exchanging them
  with the lane half a wave, then a quarter ... away (`__gpu_shuffle_idx`),
  then the waves', by the team's first thread, from the team's local memory
  (`wavePartials`), into the team's words after the control block. The
  process, after the barrier that ends the loop, combines the teams' words,
  in team order, into the results. Floating-point sums so depend on the
  number of teams, as a target region's do on its launch.
- *Tests:* `process-loop-reductions.m` (the compile, and runs at the host,
  parallel and sequential) and `process-loop-reductions-gpu.test`: a sum
  from a value other than the identity, a minimum and a maximum in one
  loop, floats, an exclusive or, a count beside an array updated in place,
  a product, a maximum of floats and a loop with no iterations, of one to a
  million iterations.

**(s1) done 2026-11-12: loops across a team's threads, in the bodies of
distribute loops,** for the demo's sparse tiles (A demo, step 3), whose
cells a team steps.
- *The language:* `%$omp teams distribute` before a loop in a GPU process's code
  runs its iterations across the process's worker teams, a team's first
  wave running each iteration's body. A loop under `%$omp parallel do` in
  that body, or in a predicate of the module that it calls, runs across the
  team's threads, with reductions. As OpenMP's `distribute`, the outer loop
  takes no reduction clause; its body updates arrays in place, each
  iteration its own elements. On the host, as in a kind spawned there,
  `distribute` is a parallel do, and a `parallel do` in its body a nested
  one, which OpenMP runs on one thread unless nesting is enabled.
- *The checks* (`check-gpu-code.cpp`): each body is followed in one of four
  contexts: a region's, the process's lane, a distribute loop's body, and a
  loop's body across threads. Errors, each naming its case:
  - a parallel do on the process's lane;
  - a loop under distribute or distribute parallel do in the body of
    another loop;
  - a parallel do in the body of a loop across threads.

  The runtime checks the same, and fails with a message rather than hang,
  for code the checker cannot see.
- *The compile:*
  - A distribute loop goes to `merk_device_process_distribute`. Its rounds
    have no barrier, as only a team's first wave runs them.
  - A team loop's words go into the team's local memory
    (`merk_device_team_values`, `merk_device_team_results`), and
    `merk_device_team_loop` runs it.
  - Team loops' cases are in `merk_team_loop`, apart from
    `merk_process_loop`'s. One function would make the kernel's calls
    recurse, from a distribute body through the runtime back into the
    switch, which makes the kernel's stack dynamic; ROCr's dynamic scratch
    serializes dispatches.
  - The compile finds the bodies that distribute loops reach
    (`CollectTeamBodies`), so that a parallel do elsewhere in the module,
    in the host's code, stays as it is.
- *The runtime* (`Distribute`, `TeamShare`):
  - The first wave of each worker team runs the team's iterations,
    `workers` apart. All 64 lanes run with the same values, in lockstep, so
    an update of an element that the body read is one load and one store.
  - The other waves wait at the team's barrier. At a team loop, the first
    wave writes the loop into the team's local memory and crosses the
    barrier. Every thread takes its rounds, with a barrier after each, as in
    a loop across the process's teams; the reductions are combined across
    the team's waves (`ReduceAcrossTeam`); and the team crosses a barrier,
    after which the first wave reads the results. When its iterations end,
    the first wave says so and crosses once more.
  - The branch between the first wave and the others is on a value that
    the compiler knows is the wave's own (`readfirstlane`), so that no wave
    runs the other's barriers. AMDGPU's backend also keeps the skip of a
    block with no active lanes around barriers and calls
    (`SIInstrInfo::hasUnwantedEffectsWhenEXECEmpty`).
- *Cells made in a distribute loop's body:* the first wave's lanes make one
  between them, which their first lane bumps (`merk_device_alloc`,
  `teamMains`). With one each, a team loop filled only the array of the
  lane whose words won the team's local memory, and a lane reading its own
  saw it unfilled. The test shows it: a team loop's bound is read from an
  array that the body made and another team loop filled.
- *Rejected:*
  - *OpenMP's generic mode,* one thread of a team running the sequential
    code while the others wait in a state machine. On AMD a wave crosses a
    barrier as a whole, so the thread's wave could not join the team loops'
    barriers while the thread ran apart, and the wave would sit them out.
  - *Every wave running the body:* waves do not run in lockstep, so two
    waves' updates of an element that each read race, and both add to it.
- *Tests:* `process-team-loops.m` (the compile, and runs at the host at -O0
  and -O2, parallel and sequential) and `process-team-loops-gpu.test`, from
  one tile to 400, more than the GPU has teams; the errors in
  `process-loops-errors.m`.

**(s2) done 2026-11-12: narrow array elements,** for the demo's tiles of
`uint8` cells (A demo, step 3), which had been a word each.
- *The layout* (`runtime/array.h`): an array's first word is its header,
  the size in the low 56 bits and the elements' width in the top byte.
  Width 0 is a word each, every type's but these, so a word array's header
  is its size, and its layout is as before. Widths 1, 2 and 3 are 1, 2 and
  4 bytes each, for `int8` and `uint8`, `int16` and `uint16`, and `int32`,
  `uint32`, `char` and types of constants only, as C holds them. The
  elements take whole words, the last padded with zeros.
- *Signedness is not recorded.* As a word, a narrow integer is
  zero-extended wherever it is one (`ToBits`), so a narrow element read as
  a word is the word that boxing it gives, and the element's type, which
  every reader that needs its value has, a type_info or a known type, says
  how to extend it.
- *Polymorphic code* has only the pointer, so the width is in the array:
  - A get or set of a type variable's elements branches on the header's
    width, in `merk.array_load` and `merk.array_store`, which lowering adds
    to the module, always inlined.
  - An array made for a type variable's elements, `merk.array_new` and
    `merk.array_from_list`, takes the type_info of what the variable stands
    for (`width of %ti`), and the runtime's `merk_array_width` reads the
    width from its descriptor's kind.
  - Another module's abstract type is treated as a type variable, since
    lowering does not see its layout, but its descriptor may say it is an
    enumeration.
  - The width of a known type follows the descriptors' kinds, the runtime's
    rule, so the two cannot disagree: a notag of an `int8`, an `i8` to
    LLVM, is a word, as its descriptor is a notag's.
- *Everything that copies an array* copies its words, as the header says:
  the collector, which follows no narrow element; messages' copies, local
  and to and from a device, whose rings carry the header; target regions'
  maps, over `merk.array_words`; and the device's copies to the host.
- *On the wire* a narrow array is its length and then its elements' bytes,
  padded to 8, as a string's are, so that it is one run, as arrays of numbers
  are meant to be (The wire format, first version, below). Each character
  must be a code point and each constant one of its type's.
- *Also needed:* arrays of enumerations may now cross into target regions;
  `array.map` and `array.to_list` are compiled.
- *Rejected:*
  - *The width from a type_info at every access* in polymorphic code: every
    get and set would need the type_info, and the runtime's copies, which
    have none for a root array, could not size an array.
  - *A second header word* for the width: two words for every array, and
    the word arrays' layout would change for nothing.
  - *Signedness in the header:* nothing needs it (above).
  - *One byte for enumerations:* a type of more than 256 constants would
    need a second rule; four bytes hold any, and `uint8` is there for cells.
  - *One item per element on the wire,* as the first version had: a `uint8`
    array would take eight times its bytes, and not be one copy.
- *Tests:* `narrow-arrays.m` (every narrow type, written, unified and
  compared, through the library's polymorphic code and the test's own, kept
  by the collector at every allocation, with mmc's output);
  `omp-target-narrow-arrays.m` and its GPU run, which checks the mapped
  sizes; `process-narrow-arrays.m` and its GPU run, arrays of 0 to 70
  elements both ways; `Dialect/Merk/arrays.mlir`; the encodings in
  `encode-checks.m` and `EncodeTest.cpp`.
- *Not a bug, though it looked like one:* `io.write_line(array.sort(A),
  !IO), io.write_line(first(A), !IO)`, which mmc accepts, is rejected. merkc
  reorders as mmc does, `first(A)` before the `sort` that clobbers `A`, but
  `first` takes `A` `in`, which shares it under the sound array stub, so the
  `sort` cannot clobber it (design document, "Arrays are unique by default";
  declaring `first` `array_ui` is the fix). With `-fmmc-uniqueness` it is
  accepted. The error is at the `write_line` that waits for the `sort`'s
  result, the first goal left waiting.

**(d4) measured 2026-11-11: Bandwidth's kernels in a GPU process.**
`benchmarks/bandwidth/bandwidth-process.m` runs the five kernels across a
process's teams; the numbers are in the design document, Measurements,
"Memory bandwidth".
- A loop costs about 2 µs (Dot, with its reduction, 6.5), a target region
  15 to 17 (Dot 36).
- At 2^25 elements the kernels were 6 to 42% slower than target regions,
  because `merk_place` takes 205 VGPRs, the most of anything inlined into
  it, and so has 4 waves a SIMD resident, where a stream wants more. Capped
  at 128 by hand, Copy passed the target regions and the rest came within
  14%.
- The barrier after each round (d2) gains 8 to 17% even here.
- *Open:* how the loops get the waves they need. Ways: a VGPR budget for
  `merk_place` (`amdgpu-num-vgpr` or `amdgpu-waves-per-eu`), which spills
  in the process's code (195 spills at 128); keeping the cold paths
  (messages, copying terms, failure) out of line behind calls, so that only
  what they use counts at their call; or the loops in a kernel of their own,
  which the user's "one kernel per GPU" ruled out. Also open: Dot's 14%
  left, where each iteration loads and stores the partials through private
  memory, and each loop generated twice, for the kind's procedure and its
  `$words` variant.

**(d5) measured 2026-11-18, not kept: a VGPR budget for `merk_place`.**
Since loops under `parallel do` in distribute loops (739cbea065ae), the
kernel's count adds up along a chain of calls: `Work`, the distribute
body (`merk_process_loop`), `TeamShare` and the inner loop
(`merk_team_loop`). AMDGPU always allocates registers across calls (IPRA),
and with registers to spare a caller keeps its values above everything its
callees use, rather than in callee-saved registers, which cost a save.
On the gfx1030, at 58440501d51d:
- `merk_place` took 225 VGPRs in `life-sparse.m` and `life-places.m`, 248
  in `swe-sparse.m` and 226 in UTS's place. In Life, `merk_team_loop` alone
  is 98, `TeamShare` 100, `merk_process_loop` 182 and `Work` 225. In UTS,
  whose loops have no inner loop, `merk_process_loop`'s 182 is the same
  stacking over its calls, not the inlined `pow` and `log`.
- Not the no-callee-saved-registers rule: taking `norecurse` off the three
  callees, which turns it off for them, changed nothing. Turning IPRA off
  (`-mllvm -enable-ipra=false` at the device link) gave 138.
- A budget does it: `"amdgpu-waves-per-eu"="8"` on every function gave 128,
  with the spills in `Work` around its calls, once a loop, and none new in
  the loops; 10 waves gave 96, with spills in `merk_process_loop`, once a
  tile.
- Tried: the AMDGPU attributor turning a kernel's `amdgpu-num-vgpr` into
  the waves per EU it leaves room for, for each GPU, and giving them to the
  callees (a kernel's `amdgpu-num-vgpr` reaches no callee today), with
  `amdgpu_num_vgpr(128)` on `merk_place`. The kernels took 120 to 128 VGPRs
  with 0 to 4 spills, and every suite passed.
- Slower overall: the host launches as many teams as fit
  (`olGetKernelMaxCooperativeGroupCountOnQueue`), so the place had twice
  the teams, and small rounds cost more with more teams (d4's cross-team
  step) and with the spills on the process's path. The scripts, 5 rounds,
  CUs 0-39, without and with the budget:

| Benchmark | No budget | 128 VGPRs |
|---|---:|---:|
| `life-sparse.m` step, bookkeeping | 36 µs, 13 | 44 µs, 22 |
| `life-places.m`, 1 / 2 / 4 places | 199 / 286 / 353 µs | 203 / 296 / 355 µs |
| `swe-sparse.m` step | 472 µs | 466 µs |
| Bandwidth, GPU process | Copy 543 GB/s | 541, the rest the same |
| UTS T1L / T3L / G2, K = 262144, 3 runs | 791 / 280 / 742 M nodes/s | 811 / 205 / 694 |

- So the registers do not limit these programs; the number of teams may,
  in both directions. *Open:* time a few workloads with fewer teams (the
  `most` of `Launch` in `runtime/gpu-processes.cpp`, or
  `MERK_GPU_PROCESS_UNITS`), and if they differ, choose the teams for the
  work rather than by what fits. The attributor change could still go
  upstream on its own; the patch and its test were kept outside the tree.

**(s3) done 2026-11-18: `schedule(dynamic)`.** The barrier after each
round (d2) suits a loop whose iterations take the same time, but in UTS's
loop that pushes each node's children a team waited at every round for its
slowest wave. `schedule(static)` and `schedule(dynamic)`, with a chunk size
that is a positive integer, now have code generation:
- On the host, and in target regions, omp.wsloop takes the schedule, as
  Flang's `ClauseProcessor` gives it; outside target regions the chunk size
  may also be a variable bound before the directive.
- In a GPU process, a loop under `schedule(dynamic)` takes the word after
  its words, which the process sets to 0 before each run, in the control
  block, or in the team's local memory for a loop across a team's threads.
  Each thread claims a chunk from it with an atomic add (`$claims`, in
  `ProcessLoopClaims`) and runs it with a stride of 1 (`$chunk`, the
  rounds without the barrier), until the claims pass the count. The word's
  address is read from the wave's first lane (`TargetInfo::Uniform`) and is
  global (`TargetInfo::AtomicAddressSpace`), so the backend makes a wave's
  claims one atomic add and gives its lanes consecutive iterations, as the
  static rounds do. The runtime is unchanged: `Work` still passes the
  rounds, which a dynamic loop ignores.
- Rejected: taking the barrier out of every loop, which (d2) measured at
  8 to 17% even for a stream and 26% for a stencil; `nowait` for it, which
  in OpenMP means no barrier at the end, which these loops need; a claims
  word of the runtime's own in `ProcessControl`, which would need a flag
  for the loop's kind of schedule in `merk_process_loop` as well.
- Not yet, each reported: guided, auto and runtime; the modifiers; in a GPU
  process, a chunk size that is a variable, and `schedule(static)` with a
  chunk size; in a target region, a chunk size that is a variable.
- Tests: `CodeGen/process-schedule.m` and `-gpu.test`,
  `process-schedule-errors.m`, `omp-schedule.m` and `-gpu.test`, and
  `omp-parallel-do-errors.m`. UTS's push loop with it: design document,
  Measurements, "UTS on one GPU".

**(s4) done 2026-11-18: `teams distribute parallel do` and `teams
distribute`.** Decided by the user: a loop across a GPU process's teams is
written with `teams`, and `distribute` without it is an error, as OpenMP
binds `distribute` to the teams region around it. Each loop is a teams
region of its own, with no code outside the loop, so it means what
`distribute parallel do` meant here: the league is the process's worker
teams, and the process's code between loops runs once, on its lane. The
same spelling now reads the same in a process and in a target region
(`target teams distribute parallel do`).
- `parser::IsProcessTeamsLoop` names the two forms, for check-gpu-code and
  code generation. On the host, as in a kind spawned there, they are
  parallel do loops, with no teams or distribute wrapper.
- check-gpu-code reports `distribute parallel do` and `distribute` outside
  a target region, naming the teams form; in a target region they stay
  code generation's not yet implemented.
- Rejected: *a standalone `teams` region in a process,* whose code every
  team's initial thread would run, once a team: a process's sends,
  receives and output, and its arrays updated in place, would happen once
  a team, or race. It is reported, as any other directive in a process's
  code is. *Keeping `distribute parallel do` as a synonym,* two spellings
  of one loop, and one that OpenMP readers would take for a loop of an
  enclosing teams region.
- Not yet, each reported: `num_teams`, which would run a loop on fewer of
  the process's worker teams (small rounds pay per team: UTS's T3L, design
  document, Measurements, "UTS on one GPU"), and needs the barrier's count
  of teams set for each loop; and `thread_limit`, which could only leave
  threads of a team idle, as the kernel's teams have 256.
- Tests: `CodeGen/process-loops-errors.m` (the bare forms and a `teams`
  region in a process), `process-teams-clauses-errors.m`, and every
  process loop test, the benchmarks and the examples in the new spelling;
  merkurius-uts's `src/uts_expand.m` and merkurius-mc's `src/place.m` too.

**(s5) done 2026-11-18: group-private arrays in a `teams distribute`
body.** The design document's "Group-private arrays" for GPU processes,
the first use of a team's local memory (LDS on AMD GPUs) by a program.
The case: `swe-sparse.hip`'s `step_faces`, each face's flux once, through
shared memory, 20% faster than each cell computing its four (design
document, Measurements, "Shallow water on sparse tiles"). In Mercury that
is an array of faces made in the `teams distribute` body, filled by one
`parallel do`, read by the next, and dead after the iteration.
- *Syntax, decided by the user:* the clause names the array.
  `%$omp teams distribute dyn_groupprivate([Modifiers :] A, ...)`, where
  each `A` is the array that an `array.init` in the loop's body makes.
  The modifiers are OpenMP 6.1's: `fallback(default_mem)`, the default,
  `fallback(abort)`, and `cgroup`, the only access group. As in Flang, the
  clause needs `-fopenmp-version=61`.
- *Meaning:* each iteration's `A` is in the team's local memory and goes
  at the iteration's end. One that does not fit is in the process's
  memory instead, also gone at the iteration's end, or with
  `fallback(abort)` the program ends naming the sizes. On the host, as in
  a kind spawned there, the clause changes nothing.
- *The check:* `A`, and every array that updating it gives, reaches none
  of the body's results, by the summaries of Frees.cpp, which follow a
  call such as `step_tile(..., Faces0, Faces1, !Next)` that threads both
  arrays. What the pass cannot follow is an error too, naming the array.
  A send copies its message, and a loop across the team's threads ends
  within the iteration, so neither is an escape.
- *Code generation:* `array.init` in a loop's body notes its variable's
  name on its `merk.array_new`; the loop marks that operation group
  private, with its fallback, and calls `merk_device_group_begin` first
  in the body; one that the body does not make is an error. Lowering
  calls `merk_device_group_next` before the runtime's `merk_array_new`,
  so that every kind of array (words, records, typed) takes the next
  allocation from the team's block, and defines
  `merk_device_group_private` in the image.
- *The runtime:* a kernel launched once has its local memory fixed at the
  launch. For an image that defines `merk_device_group_private`, the
  launch asks for the most dynamic local memory that keeps the kernel's
  team count, which costs no occupancy, by asking
  `olGetKernelMaxCooperativeGroupCountOnQueue` with sizes, and gives it to
  the device in `PlaceTable::groupBytes`, which each team copies at its
  start rather than read host memory again. A team bumps its block, the
  image's dynamic local memory, from its start each iteration; blocks of
  the fallback are freed at the next iteration's start and after the
  loop. `merk_device_free` already leaves a worker team's arrays alone.
- *Rejected:* *OpenMP's byte size,* `dyn_groupprivate(Bytes)` with a
  library predicate taking an array from the block: the program counts
  bytes, the array's header too, and a size cannot change a kernel that is
  already running. *A library predicate alone,* with no clause: the
  request is hidden in the body, and an error anywhere else. *Always
  reserving the free local memory:* it would keep other kernels, such as
  target regions, from the compute units' local memory for no use. *A
  check by data flow within the body alone:* a call that threads the array
  with another of its type cannot be told apart from one that returns it.
- *Not yet, each reported:* target regions, where Flang lowers the clause
  to `omp.target`'s `dyn_groupprivate` for the OMPIRBuilder; `teams
  distribute parallel do`, whose threads would each make one;
  `fallback(null)`, as an array cannot be absent; an `A` not made by
  `array.init` in the body itself.
- *As built:* the escape check also follows the blocks that a callee
  gives back in place of an owned input, and a group-private array is
  never handed to a callee as owned, so `fill(G0, G)` neither frees `G`
  nor hides it from the check. The device runtime defines
  `merk_device_group_private` as a weak 0, which lowering's 1 overrides,
  protected so that `HideModuleSymbols` keeps it for the host. The driver
  now passes `-fopenmp-version` to the processes' compile too.
  `array.init` in a distribute body is filled by the team's threads, from
  256 words, else by the first wave's lanes, rather than by each lane in
  full.
- *Measured* (design document, Measurements, "Shallow water on sparse
  tiles"): `swe-sparse.m`'s `step_faces` (`SWE_KERNEL=2`) is 4% faster
  than its `step`, HIP's 16%; 438 µs against HIP's 380. Then `Distribute`
  took iterations from a counter rather than dealing them: 412 µs against
  HIP's 376, `step` 428 against 452. Open: the 36 µs left, about half the
  code differences (fill, flat pointers, `Diffs` in local memory, team
  loops' starts) and half Mercury's own (team-loop calls, 248 VGPRs).
  Then `array.unsafe_noinit` (library/array.m), which `Faces` and `Diffs`
  now use: 390 µs against HIP's 374. A fill's cost is neither its stores
  (6 µs) nor the arrays' alignment nor its hand-off to the team: one
  hand-off for both arrays saved 1 µs and was not kept (design document,
  Measurements, "Shallow water on sparse tiles"): of its 22 µs, the
  hand-off and stores are 11, `Fill`'s path 3, and 7 are not explained,
  between a `merk_array_new` that only allocates and `merk_array_alloc`.
  Open: those 7 µs; and an analysis that proves an array written before
  it is read, so that `array.init` skips its fill without the program
  asking.
- Tests: `CodeGen/process-group-private.m`, `-errors.m`, `-gpu.test`, and
  `Benchmarks/swe-sparse*.test` under `SWE_KERNEL=2`.

**GPU experiments, 2026-11-11 night: what limits a GPU process's loops.**
Kept for the multi-GPU machine (8× gfx90a), where the numbers will differ:
wave64, a unified register file of 512 VGPRs and AGPRs a lane, 110 compute
units a die, HBM. The methods below are what to repeat there. The numbers
are in the design document, Measurements, Memory bandwidth.

*Findings on the gfx1030 (RX 6950 XT, 80 compute units, wave32).*
- `merk_place`, the processes' one kernel, had 205 VGPRs: every kind's code,
  the runtime and the loops' bodies were inlined into it, and a kernel's
  count is the most of anything it runs. That left 4 waves a SIMD (1024
  VGPRs a SIMD for wave32), where the target regions' kernels (8 VGPRs, Dot
  43) run 16, and Bandwidth's kernels were 6 to 42% slower than target
  regions.
- Capping it by hand (`"amdgpu-num-vgpr"` on `merk_place`): 128 gave 8
  waves, with 195 spills in the process's code, and recovered most of it;
  96 and 91 measured the same as 128. 8 waves a SIMD are enough for a
  stream here.
- Splitting instead of capping, by `noinline`: with the kinds' code
  (`merk_process_dispatch`) and the loops (`merk_process_loop`) out of line,
  `merk_place` took 128 with no spills; with `Work`, `RunProcess` and
  `CombineTeamPartials` out too, 95 with no spills. Each piece alone: the
  kinds' code 91 (`CopyTyped`'s, the floor), `Work` 85, the team combine 37,
  a loop like Copy's 12.
- A call for each iteration would cost a stream too much, so each loop's
  rounds became a generated procedure (`<body>$rounds`, tail recursion that
  becomes a loop), one call a thread a loop, with the body inlined and the
  barrier after each round (`merk_device_sync_threads`); in the ISA each loop
  is then a tight loop with no calls and no scratch. Every function of a
  GPU-process compile is `convergent`, as clang makes a GPU language's, so
  that the barrier is not duplicated into branches. Result: faster than
  target regions on every kernel, Copy at 95% of the rated bandwidth.
- The barrier after each round (d2) is worth 8 to 17% even for a stream.
- A loop costs about 2 µs, a target region 15 to 17 µs.
- Dot at 1024 elements took 25 µs (6.5 before the split). Skipping the
  team combine gave 4.4 µs, and the cost grew with the number of teams.
  Moving the cross-team step into the last team to finish, its threads
  loading the teams' partials in parallel (`stored`, `lastToStore`), did
  not change it. The combine did 214 scratch accesses: the partials were in
  arrays whose addresses reached the generated `merk_process_loop_reduce`
  and `_start` as integers. As pointers, with all 8 words handled so that
  the indices are constants, 20.
- That gave wrong sums, 3/16 of the right ones at every size and number of
  teams, and a page fault with few teams. Each step across a wave's lanes
  added the thread's first value, not its running sum: 6 lanes of 32. The
  bitcode was right going into the device link's LTO and wrong after
  OpenMPOpt, which runs the Attributor on OpenMP device code (the device
  library is). AAPointerInfo skipped a write in a callee in a loop: it asked
  whether the dominating write before the loop could reach the callee
  without passing the load, which in a loop it cannot, though the call's
  value comes back round to the load. Fixed in 232e9ac212a1 (the load is
  excluded only when it cannot be in a cycle), with a reproducer in
  `llvm/test/Transforms/Attributor/value-simplify-pointer-info-loop-call.ll`.
  Bisecting LTO: `opt -passes='lto<O2>' <img>.0.2.internalize.bc
  -print-changed -filter-print-funcs=<f>`, `-openmp-opt-disable` to rule
  OpenMPOpt out, `-debug-only=attributor`.
- Dot at 1024 is now 12 µs. Cut-short variants (design document,
  Measurements, Memory bandwidth) put most of the rest after the team's
  barrier, but combining the waves' values in parallel did not remove it.
  Open: with the combine returning at once Dot still takes 6.4 µs at 100%
  of the units and 2.6 at 50%, against Copy's 2.2: something in a loop with
  reductions grows with the number of teams. Next step: timestamps inside
  the kernel (`s_memtime`) rather than more variants, whose noise is
  1 to 2 µs.
- At 2^25 elements Dot is 8% below `bandwidth.c`; the combine is under 1%
  of a run there, so that gap is in the loop.
- `with-gpus.py` twice printed its GPU listing instead of running the
  program; a retry worked. Cause not looked at.

*Methods.*
- The process image and its metadata: `merkc ... -save-temps=obj` keeps
  `<name>-<arch>-processes.elf`; `llvm-readelf --notes` gives
  `.vgpr_count`, `.vgpr_spill_count`, `.private_segment_fixed_size`,
  `.uses_dynamic_stack`, `.group_segment_fixed_size`.
- Each function's registers: relink with `clang --target=amdgcn-amd-amdhsa
  -mcpu=<arch> -flto -O2 <processes.o> lib/merk-process-start-amdgcn.o
  lib/libmerkdevice-amdgcn.a -lc -lm -Wl,--save-temps`, then
  `opt -O2 -force-attribute=<f>:noinline ...` on `.0.2.internalize.bc`
  (or the link with `-Wl,-mllvm,-force-attribute=<f>:noinline`), `llc
  -mtriple=amdgpu10.30-amd-amdhsa -mcpu=<arch>`, and read the `.set
  <f>.num_vgpr` lines. `-pass-remarks-analysis=kernel-resource-usage`
  reports kernels only. `-inline-threshold` below 0 asserts. The device
  library's own functions are inlined when it is built; to split them,
  `[[gnu::noinline]]` in `device.cpp`.
- A register cap: `llvm-dis lib/merk-process-start-amdgcn.o`, add
  `"amdgpu-num-vgpr"="<n>"` to `merk_place`'s attribute group, `llvm-as`,
  and replay `merkc -###`'s steps with that object in the device link
  (there is no `-amdgpu-num-vgpr` option).
- A runtime variant: edit `runtime/device/device.cpp`, `ninja merkdevice
  merkurius-device-library`, build the program, restore the file and
  rebuild. A variant that breaks the results is timed with a copy of the
  benchmark whose check does not stop it (`if Valid = Valid`).
- A loop's cost: `BANDWIDTH_ARRAY_SIZE=1024 BANDWIDTH_NUM_TIMES=1000`, µs
  from the bytes over the MB/s; teams halved with `MERK_GPU_PROCESS_UNITS`.
- The ISA: `llvm-objdump -d` of the image, counting `buffer_load`/
  `buffer_store` (scratch on gfx10), `s_swappc_b64` (calls), `s_barrier`.

*Committed 2026-11-12:* the rounds in generated procedures, `convergent`
and `noinline` marking (`Lowering.cpp`, `MarkKernelFunctions`),
`Work`/`RunProcess`/`CombineTeamPartials` out of line, and the last team's
parallel combine; all GPU tests and the non-GPU suite pass. Then, 2026-11-12,
the combine's partials as pointers with constant indices, and the waves'
combined in parallel (Dot 25 to 12 µs). Next: the reduction loops' cost that
grows with the teams (above), then the design document's description of
the loops.

**Open after (p1).**
- *Which units the processes' kernel takes,* as it holds every team slot
  of them. **Decided 2026-11-11:** a percentage of the available compute
  units, those `LIBOMPTARGET_AMDGPU_CU_MASK` leaves, 100% by default (the
  user: "Saying a % of the total available compute units would be the
  easiest for the user"), set by the environment or by the program before
  its first spawn on the GPU, with the rest for target regions and other
  kernels; a target region launched while GPU processes hold all the units
  fails, saying why, rather than hangs. **Done 2026-11-11:**
  - `process.set_gpu_units(gpu(N), Percent, !IO)`, beside spawn rather than
    an argument of it, as the units are the kernel's, which only the spawn
    that launches it could use, and a phase may want its own: it applies to
    the GPU's next kernel, so a program calls it before its first spawn
    there or between kernels, also while the last kernel is ending, as it
    is when a monitor says that kernel's last process ended. While a
    kernel runs processes, for the host, or for a share that is no
    percentage, it is a software error. `MERK_GPU_PROCESS_UNITS` sets the
    default, 100. (The user chose this over an optional argument of spawn,
    2026-11-11.)
  - The kernel takes the lowest pairs of the GPU's usable units, the
    percentage of them rounded up (`compute-units.h`, `KeepShare`). Each
    launch makes a queue with that mask if the GPU's latest queue has
    other units; the reaper destroys an old queue once no kernel on it is
    left. One queue a GPU is in use at a time, apart from a kernel that is
    ending, so KFD's queue slots are not at risk.
  - Before a target region the host calls `merk_check_region_units` with
    the region's device, or -1 for OpenMP's default: on a GPU whose
    running processes' kernel holds every usable unit, the region would
    never start, and it is a software error. A spawn that launches the
    kernel while regions hold units still fails as before, its teams not
    starting.
  - *Idle waves back off:* with the kernel on all of the units, the waves
    that wait for processes, each reading its slot in host memory every
    3.5 µs, slowed a running process tenfold (`process-loops-gpu`'s
    sequential run took over 120 s). The wave's first lane alone reads the
    slot, and an idle wave doubles its sleep up to about 225 µs, resetting
    when its slot changes; the run takes 2.3 s (design document,
    Measurements, Idle waves of GPU processes' kernels).
  - *Scratch:* with a 16 KiB stack, a kernel on one pair of units has a
    team held back, as before, but on 20 or 40 units all its teams started;
    why is not known. `process-teams-gpu.test` keeps the held case at 1%.
  - Tests: `compute-units.test` (the shares), `process-places-gpu.test`
    (phases alternating 100% and 50%, a change while a kernel runs, for
    the host, of 0, a bad `MERK_GPU_PROCESS_UNITS`, and the slot-filling
    case at 1%, one pair), `omp-target-region-rings-gpu.test` (regions
    beside a kernel at 50%, and the error at 100%), and
    `region-arena-beside-process.m`, which calls `set_gpu_units`.
- **Decided 2026-11-11: spawning names the kind,** as
  `spawn(adder(Reply), Mailbox, !IO)` and
  `spawn(gpu(0), adder(Reply), Mailbox, !IO)`, one name for both, the place
  first, as Erlang's `spawn(Node, Fun)` (the user: "spawn for both. It
  looks uniform and no need to remember two forms"). Implemented
  2026-11-11:
  - Desugaring makes a call of `spawn/5`, unqualified or as
    `process.spawn`, whose second argument is a name or a name applied to
    arguments, a call of the kind's `'spawn_at$<kind>'` with the place, the
    kind's arguments and the rest. Name resolution then finds the kind,
    module-qualified or not, and a name that is no kind's of that many
    arguments, or a kind that receives several message types, is an error
    there: "spawn's second argument must be a process kind applied to its
    arguments". The kind, whether it runs on a GPU and its arguments'
    types are known at compile time, as GPU spawn needs.
  - The predicates that a declaration generates are `'spawn$<kind>'` and
    `'spawn_at$<kind>'`, names that an unquoted name cannot spell, so a
    program does not call them and a predicate of the program named
    `spawn_<kind>` no longer clashes. A kind declared twice reports its
    predicate's duplicate alone. Software errors at the spawn name
    `process.spawn`, the predicate that the program wrote.
  - `spawn/4` stays the library's closure spawn, which a kind written out
    already is: `adder(Reply)` is a closure of `adder/4`. The library has
    `spawn/5` for a closure in a variable: at `host` it is `spawn/4`, and at
    a GPU a software error that says to write the kind out. Not a compile
    error, as the place is a value.
  - A module's own `spawn/5` with a name applied to arguments as its second
    argument is taken for the spawn form too. A module that wants such a
    predicate has to name its own module in the call (`m.spawn(...)`).
  - Compared with Erlang (OTP 29, module erlang): the place is Erlang's
    `Node`, a mailbox stands for its pid, and the kind written out is the
    `Module, Function, Args` form, checked at compile time where Erlang
    returns a pid whose process exits with `undef`. A GPU with no room is a
    software error at the spawn, as `spawn_request`'s `system_limit` is an
    error rather than a process that never runs. `spawn_monitor` is
    deferred until a program needs it (`process.monitor` after the spawn
    does the same, as a kind's process cannot end before its first
    receive); links do not exist.
  Rejected: `spawn_at` beside `spawn`, a second name to remember; a closure
  for GPU spawn, which names host code and captures cells of any type, so
  neither the kind nor its arguments' words are known; rewriting after type
  checking, as goals are numbered in a table and the polymorphism pass
  adds a polymorphic kind's type_infos.
- *Spawning from a GPU process:* a wave that writes a free slot of its own
  kernel's table, without the host. A piece of its own, later.

- **(e) Waiting.** While team 0 waits in a receive, the other teams wait at
  the barrier across teams, sleeping, so the process holds its compute
  units and little else. Between messages the process uses no other
  resource, but it holds its units, which is why (b) comes first.
- **(f) Tests on the GPU,** small first and with a timeout, under a CU mask
  that leaves half the compute units free: a process that sums an array it
  receives with a loop across teams and replies; then one that runs many
  loops between messages, against the same loops in target regions.

**Steps,** each a commit of its own: (a) and (b) together, as they are
tested together; (c); (d) in parts; (e) and (f). Then sparse Life (demo,
step 3) on them.

**(a) and (b) done 2026-11-11,** in `offload/liboffload/plugins/amdgpu`. What
differs from the plan:
- **The mask is the plugin's own, `LIBOMPTARGET_AMDGPU_CU_MASK`,** a list
  of compute units and ranges, such as `0-39`, or a mask in hexadecimal, as
  `HSA_CU_MASK` takes for one GPU. The plugin applies it to each queue it
  creates (`hsa_amd_queue_cu_set_mask`). `HSA_CU_MASK` does confine the
  work (a probe of the work group processors that groups ran on, by
  `HW_ID1`), but ROCr up to 7.2 does not record a mask it applies:
  `SetCUMasking` returns after applying it without updating the mask that
  `hsa_amd_queue_cu_get_mask` reports, which is then empty (ROCr's main
  branch records it). The plugin takes the queue's mask when it applied
  none, and refuses a cooperative launch, saying why, when that mask is
  empty. A mask that `HSA_CU_MASK` reduces is an error, as the plugin
  would count compute units the queue lacks.
- **Counted by shader engine.** The hardware deals work groups to the
  shader engines in turn and waits for one that is full, so an engine with
  fewer compute units than the others limits them all. Measured: with
  compute units 0-19, which the kernel driver deals in pairs to the four
  engines in turn (6, 6, 4 and 4 compute units; `mqd_symmetrically_map_cu_mask`
  in amdkfd), 260 groups of two waves were resident at once, against 320
  that the compute units hold; with 0-39 (10 each), all 640. So the count
  is the engines the mask uses, times the fewest compute units any of them
  has, times the groups a compute unit holds. It assumes the compute units
  are spread evenly over the shader arrays and one XCC, and refuses a
  cooperative launch otherwise, saying why.
- **Groups a compute unit holds,** by LLVM's limits, from
  `AMDGPUTargetParser`: waves a SIMD holds, VGPRs (with AGPRs on processors
  with a unified register file), SGPRs before gfx10, with the 16 a wave
  that the trap handler takes (LLVM's `TRAP_NUM_SGPRS`; ROCm always
  installs one), 16 barriers for groups of more than one wave, and LDS.
  Without the trap handler's SGPRs (until 2026-11-14) a gfx90a kernel of 104
  SGPRs was counted 7 groups a compute unit and ran 6, so its cooperative
  launch never had all its teams; gfx1030, whose SGPRs do not limit waves,
  never showed it. A group's waves are taken to share
  the SIMDs of one compute unit, which counts fewer than a work group
  processor holds, never more (one-wave groups: 16 a compute unit counted,
  32 fit).
- **Not done:** cooperative queues (`HSA_QUEUE_TYPE_COOPERATIVE`), which
  gfx1030 lacks; `utils/gpu/with-gpus.py` setting a mask, as the
  environment variable is enough.
- **Tests:** liboffload's unit tests (`olLaunchKernelCooperative.cpp`), with
  `AllGroupsResident`: the most groups that a cooperative launch allows, of
  32 to 1024 threads, meet at a barrier across the grid, each waiting a
  bounded time, so a group that is not resident fails the test instead of
  hanging the GPU. It passes on the whole GPU and with the masks 0-39,
  20-39, 0-19, 0-21, 0-7 and 0x3. The unit tests are built by hand here, as
  the build also wants their SPIR-V device code, which needs a SPIR-V target
  this build does not have. Offload's lit suite is not run on the gfx1030:
  its tests that crash kernels on purpose reset the GPU that drives the
  display (2026-11-11), so it waits for the shared machine.

**(c) done 2026-11-11:** `merk_device_grid_barrier` in
`runtime/device/device.cpp`, which every thread of every team calls. Each
thread fences its writes at device scope, the team synchronizes, its first
thread arrives at the barrier's counts (the last to arrive ends the round,
as `process.team_barrier`'s teams do, which shares the code), the team
synchronizes again, and each thread fences to acquire. The counts are two
words in device memory, zero at the launch, one pair for each launch, so
that several GPU processes of one image do not share them. No time limit,
for (e). Its cost is to measure with (d).
- **Tests:** `test/Runtime/grid-barrier-gpu.test`: a kernel linked as a GPU
  process's image is, launched cooperatively through liboffload with the
  most teams that are resident at once, of 64 to 1024 threads, under
  `LIBOMPTARGET_AMDGPU_CU_MASK=0-39`, at `-O2` and `-O0`. In each of 1000
  rounds every thread writes its slot, crosses the barrier, and checks a
  slot of the next team and of the one before. The same kernel with a
  barrier of each team in its place reported 40,957,700 wrong slots of
  65,536,000, so the test sees a barrier that does not hold. `%merk-lib-dir`
  is the build's lib directory, for linking device code by hand;
  `runtime/liboffload.h` declares cooperative launch and `olSyncQueue`.
- **Removed 2026-11-18,** with its test: no generated code called it. The
  loops that shipped (`bf6f8562948b`) cross the process's own barrier in
  its control block (`ProcessArrive`, `WorkerArrive`), whose count of
  crossing teams is a word there, and the process-loop GPU tests cover it.
  The grid barrier read the kernel's team count from the dispatch at each
  crossing, which reads host memory.

**Open.**
- *Which teams a loop uses:* all the kernel's, or fewer for a small loop.
- *Arrays a process makes* are in its arena, in device memory, which every
  team addresses, so a loop reads them in place.
- *HIP on processors without cooperative queues:* how it keeps cooperative
  launches resident, from its documentation, to follow or to differ from.

## A demo: a stencil whose active region moves

Proposed 2026-11-10, from a discussion; not agreed, and nothing is built. A demo
of what a decomposition fixed in advance, as MPI and RCCL programs have, cannot
do: work that grows, moves and shrinks while the program runs, placed on GPUs as
it appears, onto more GPUs when it needs them, and off them when it no longer
does. It extends The halo exchange, above, whose grid is split once.

**The problem.** A grid of tiles, of which only the active ones are computed.
Each step updates every cell from its neighbours, so a tile needs its
neighbours' edge cells, its halo. Two versions:

- *A reacting front, the demo:* diffusion between cells, a cheap stencil, and in
  each burning cell a stiff system of chemical reactions, hundreds to thousands
  of operations a cell and step with no communication. The front advances, tiles
  ahead of it start, and tiles behind it burn out, go quiet and end. The
  computation is heavy exactly where the front is, as in combustion codes, where
  chemistry takes most of the time (AMReX's Pele codes), while the halos stay
  the diffusion's. The user, 2026-11-10: the demo wants heavy computation, as a
  plain stencil's communication costs as much as its computation.
- *Conway's Game of Life,* with a glider gun, as the first step: the simplest
  stencil, exact in integers, easy to see, and growing without bound, so it runs
  out of one GPU. Its computation is light, so it tests growing and shrinking,
  not speed.

**Where the pattern occurs,** from general knowledge, not checked here: adaptive
mesh refinement, which refines around flames, shocks and collapsing gas (AMReX,
Chombo); tsunami and flood models, which compute only wet cells (GeoClaw);
narrow-band level sets, which compute only near a moving surface, for fluids in
graphics and for segmenting images; sparse voxel grids for smoke and fire in
visual effects (OpenVDB); seismic waves spreading from their source; phase-field
models of solidification, around a growing crystal's surface; and wildfire
models that couple a fire front to the weather (WRF-SFIRE).

**Design.**

- **A process for each place, owning many tiles,** not a process for each tile.
  Each GPU process is a kernel today, and hundreds of kernels oversubscribe the
  GPU's scheduler (design document, the teams' stall time). A place's process
  holds its tiles' arrays, handed to it, and steps them all with one
  data-parallel kernel, a big-jump loop over tiles and cells (Specialized
  kernels for loops; What teams as processes are for). Rejected for now: *a
  process for each tile,* which needs processes far lighter than a kernel on the
  GPU.
- **Halos.** Between tiles of one place, a copy within the GPU. Between places,
  one packed message per neighbouring place and step, `{step, edges}` with each
  tile's coordinates and edge cells (flat records, Arrays whose length is known
  only at run time), so that many tiles' edges cost one message. No global
  barrier: a tile's step `s` needs only its neighbours' edges of step `s`, which
  the message's step number names, so places may be a step apart.
- **Computation against communication.** A plain stencil does a few operations
  for each value it loads: it is bound by memory, and a step's halo messages
  cost as much as its computation. A message between GPU processes costs about
  40 µs today, through the host, so a step must compute for much longer than
  that. The chemistry gives that. **Deep halos** add to it: a halo of width k
  sent every k steps, which is k times fewer messages for some computation
  repeated at the tiles' edges. The halo of a tile grows with its edge and its
  work with its area, so larger tiles help too.
- **A directory process** maps a tile's coordinates to the place that owns it.
  Only the directory creates tiles, so two places that find activity at the edge
  of the same missing tile get the same owner.
- **Growing.** A tile whose edge becomes active next to a tile that does not
  exist asks the directory, which gives the new tile to the place with the most
  room, the asker's own if it has room. When every place is full, the directory
  starts a process on another GPU, of this node or another (`spawn_<kind>_at`).
- **Shrinking.** A tile that has been quiet for some steps, with quiet
  neighbours, is dropped, and its last state goes to the directory. A place left
  with no tiles ends, which frees its GPU. A missing neighbour's halo is quiet.
- **Balancing.** The directory moves tiles from busy places to idle ones: the
  tile's arrays go to the new owner in a message, and its neighbours learn of
  the move from the directory. Work stealing (Distributing work, above) is the
  same move, asked for by the idle place.
- **Output.** Every few steps each place sends a reduced picture of its tiles to
  an output process, which writes frames, and the number of tiles on each place,
  which charts the growing and shrinking.
- **Checking.** The final grid against a dense sequential run on the CPU. Exact
  for Life; for the front, integers or a fixed order of floating-point sums.
- **Failure, later.** Kill a place's process: the directory sees it by a monitor
  and gives its tiles to other places from their last pictures, which are
  checkpoints. That is the halo exchange's recovery benchmark.
- **Comparison.** An MPI+HIP program that splits the grid in advance, either
  computing every tile or only the active ones without moving them: time to
  solution and GPU time used as the pattern grows. AMReX, which regrids at fixed
  intervals, is a stronger comparison, later.

**A stepping stone: a deep Mandelbrot zoom.** The cost of a tile varies by
orders of magnitude near the set's boundary, unpredictably, so stealing beats a
split in advance. No tiles start or end, so it tests balancing alone, and is
simple to write and check.

**Steps.** Decided 2026-11-10 (the user): the work heads for this demo, and
its reference is in C or Fortran.

1. **References,** for Life and then for the front: a program in C or
   Fortran with OpenMP offload, the bar to measure against, and the same
   program in Mercury, dense, on one GPU. The two together say whether
   Mercury's code is slower, which the process-oriented version would have to
   make up for, before any process is involved. Life done 2026-11-11
   (`benchmarks/life`: `life.m`, `life.c` with cells of 8 or 1 bytes). The
   front done 2026-11-11 (`benchmarks/front`: diffusion, a loss of heat, and
   two stiff reactions in 100 linearly implicit substeps where a cell burns;
   checked to the bit against Python). merkc does not fuse multiplies and
   adds on the GPU where clang does, which the comparison will show.
2. **Two places over TCP, to try things out:** two nodes on one machine, over
   loopback, each with the GPU (Remote handles and TCP), the tiles split
   between them and halos as messages. It needs no second GPU. Life done
   2026-11-11 (`benchmarks/life/life_two.m`): each node owns half of the
   rows; after each step a target region sends its edge row and takes the
   other's into its halo. It showed that a target region that allocates
   costs about 45 µs more than one that does not, since its arena's chunk
   is allocated, freed and its slot cleared every time, through
   `omp_target_alloc`, `omp_target_free` and `omp_target_memcpy`. Fixed
   2026-11-11 (design document, "The arena"): the host keeps chunks, and
   the device clears the slot by its generation; such a region costs about
   12 µs more now. A scalar output of a region still costs about 27 µs, a
   copy from the device and a wait, which the exchange's `Ok` pays every
   step: open, for instance outputs written to host memory that the device
   can reach, read after the kernel ends.
3. Sparse tiles on one place: tiles start and end, one GPU process, which
   steps its tiles with loops across its teams (GPU processes that run
   loops: cooperative kernels, above). First, dense, done 2026-11-12:
   `benchmarks/life/life-process.m`, Life's steps as loops across a GPU
   process's teams, 20% faster than `life.c` with cells as wide at 4096²
   and 26% at 1024² (design document, Measurements, Dense stencils).
4. The Mandelbrot zoom with stealing between several places.
5. Several places with a directory, growing, shrinking and moving tiles, on one
   GPU at first (below).
6. Several GPUs, on the shared machine (below), and then several nodes,
   against the MPI+HIP program.
7. Recovery from a killed place.

**Step 3, sparse tiles on one place: design.** Agreed 2026-11-12; nothing
is built yet. The user: "If features are missing we should implement
them." So the program is written as it should be, and every feature it
needs and the compiler lacks is a step to build first (Features to build,
below), never a limit the design accepts.

One GPU process steps the active tiles of a Life world on one GPU. Tiles
start where life reaches them and end where it dies out. There are no
messages and no directory process: those are steps 4 and 5. This step
settles the layout and the step that the later ones send halos and move
tiles for.

*The world.* Bounded at first:
- `LIFE_WORLD` cells square, 8192 by default, dead beyond its edge, as
  `life.m`'s border is.
- Tiles of `LIFE_TILE` cells square, 64 by default, a power of two; 32 and
  128 to be measured.
- It starts from a soup of side `LIFE_SOUP`, 256 by default, at its centre,
  alive by `life.m`'s hash of the cell's index in the world.

A soup burns for a few thousand steps. It sheds gliders that fly off across
empty tiles to the world's edge, and it leaves ash. Tiles start in front of
each glider and end behind it, and the soup's own tiles end as it settles.
Unbounded worlds need a map from coordinates to tiles that grows, a hash
table in arrays; later.

*Cells* are `uint8`, one byte each, as C's are. Dense, C's 1-byte cells were
29% faster than 8-byte ones at 4096² (design document, Measurements, Dense
stencils), and a step moves nothing but cells.

*Layout.* The process makes its arrays once:
- *The pool:* two arrays of `Capacity * T * T` cells, the current step and
  the next, swapped as `life-process.m`'s grids are. Tile `I`'s cells are
  `I * T * T` onwards, by rows. Tile 0 is the *dead tile*: always all
  zero, never stepped.
- *The directory:* one int for each tile position of the world, `(W / T)^2`
  of them, holding the pool index of the tile there, or 0 for the dead
  tile. The world is bounded, so this is a dense array, not a hash table.
- *The tiles' records:* an array of `Capacity` flat records, inline, one
  for each pool tile, as C's array of structs:
  ```
  :- type tile
      --->    tile(
                  x :: int32, y :: int32,      % position, in tiles
                  neighbours :: fixed(int32, n8), % pool indices, 0 if none
                  live :: int32,               % from the last step
                  edges :: uint8,              % live edges and corners
                  quiet :: uint8               % steps without life near
              ).
  ```
  The dead tile stands in for a missing neighbour, so the step never
  branches on one. How a fixed size is written is open (Features to build,
  flat records); `fixed(int32, n8)`, as the user decided 2026-11-12
  (since 2026-11-29 `tensor(int32, [8])`; Tensors and tiles).

  *As built, separate arrays* (the user, 2026-11-12, deferring flat
  records' 2b and 3): one array for each field, `Capacity` long, and the
  neighbours in one `int32` array of `Capacity * 8`, tile `I`'s at
  `I * 8 + D`. A team reads its tile's fields once a step, against the
  4096 cells it steps, so the layout costs nothing measurable; an array of
  records waits for `fixed` fields, which the neighbours need.
- *The active tiles:* their pool indices packed, with their number, and a
  free list of pool indices.

A pool made once is what C does too, and a long-lived process then never
allocates as it goes.

*The step: a team for each tile, its threads over the tile's cells.*
```
%$omp teams distribute
( for(J, 0, Active - 1) do
    Tile = Actives ^ elem(J),
    %$omp parallel do reduction((+) : Live) reduction(\/ : Edges)
    ( for(K, 0, T * T - 1), ... do
        % The cell's eight neighbours, from this tile or, at its edges,
        % from the neighbour tile that the tile's record names.
        ...
    ),
    !Tiles ^ elem(Tile) := (Tiles ^ elem(Tile)
        ^ live := Live) ^ edges := Edges
)
```
- *Halos are read in place.* A cell at a tile's edge reads its neighbour
  tile's cell through the neighbour indices, so there is no copy pass
  between the tiles of one place.
- *Ghost tiles.* When places exchange edges (step 5), a remote neighbour's
  edge cells arrive into a ghost tile of the pool that the neighbour index
  names, and the step does not change.
- *Per-tile results.* The team's reductions give the tile's live cells and
  its edges bitmask, which is all the bookkeeping needs, with no pass over
  the cells of its own.

*Bookkeeping, after each step, on the process's lane:*
- An edge bit set towards a dead-tile neighbour makes that neighbour: taken
  from the free list, zeroed, entered in the directory, and linked to its
  eight neighbours both ways.
- A tile with no live cells, whose neighbours have no live cells on the
  edges facing it, for `Q` steps (4), ends: it is unlinked, goes back on
  the free list, and leaves the actives.
- The cost is linear in the active tiles, on one lane, against a step that
  is linear in their cells: about a thousand tiles' bookkeeping against a
  step of 4 million cells, to be measured. If it shows, the bookkeeping
  runs every `k` steps with tiles made a ring ahead, or in parallel with a
  scan.

*Output:*
- The population and checksum, the sum of the live cells' indices in the
  world, from a loop with two reductions over the active tiles' cells.
- The time of each step, and the number of active tiles after it, for a
  chart of the active region growing and shrinking.

*Checking.* The same world run dense by `life.m` and `life.c`, given the
world's size and the soup (a `LIFE_SOUP` setting for both: the soup at the
centre and the rest dead), must give the same population and checksum.
Exact, as Life is.

*The C reference,* `life-sparse.c`: the same tiles, records and step, in C
with OpenMP, as a C programmer would write it. The host keeps the tile
table and launches one kernel a step: `target teams distribute` over the
active tiles, with `parallel for` over their cells. It does the
bookkeeping after copying back the tiles' counts. It is the bar for the
GPU process, which keeps the bookkeeping on the GPU and starts no kernel a
step. Dense `life.c` over the whole world is the bar that sparseness must
beat, as a decomposition fixed in advance computes every tile.

*Features to build,* each before the program step that uses it:
- *A loop under `distribute` with a loop under `parallel do` in it, in a
  GPU process:* teams take the outer iterations and each team's threads
  the inner one, with reductions in the inner loop. Today a GPU process has
  only the combined `distribute parallel do`. The runtime has most of it:
  the team barrier after each round, `ReduceAcrossTeam` for a team's
  reduction, and the process's loop control. What is new:
  - dealing outer iterations to teams;
  - running the inner loop's rounds over a team's threads;
  - leaving the inner reduction's result with the team for the rest of the
    outer iteration's body.
  Clang and Flang lower the same nest to `omp.distribute` around
  `omp.parallel` and `omp.wsloop`.
- *Narrow array elements.* Every array element is one 8-byte word today
  (`Lowering.cpp`, `LowerArray`). An array of `int8` to `int32`, `uint8` to
  `uint32`, `char` or an enumeration should hold its elements at their C
  sizes, on the host and the GPU alike. Then mapping an array to a region,
  sending it, or handing it to C reads the same bytes as C's array. This
  is the narrow-fields layout of flat records (step 5, above), for arrays'
  elements, and independent of the rest of flat records.
- *Flat records' steps 1 to 3* (step 5, Flat records, above): records as
  values in GPU code, arrays of flat records inline, and fields that are
  arrays of a fixed size. The user decided 2026-11-12: arrays of flat
  records inline on the host too, (a), and `fixed(int32, n8)`, a library
  type with the size as a type.
- Multi-dimensional arrays and views (After step 5, above) would spare the
  pool's index arithmetic. They change how the program is written, not its
  speed, and the step does not wait for them.

*Steps,* each a commit:
- (s1) `distribute` with `parallel do` inside, in GPU processes, with
  reductions in the inner loop. Tests on the GPU as for the combined
  loops, sequential builds too. Done 2026-11-12 (GPU processes that run
  loops, (s1)).
- (s2) Narrow array elements. Tests for each element type, on the host and
  the GPU, sent and mapped. Done 2026-11-12 ((s2) narrow array elements,
  below). Then dense Life in a GPU process with `uint8` cells, measured
  against `life.c`'s `uint8_t`: done 2026-11-12, `life-process8.m`, 37.3
  Gcells/s against C's 31.8 at 4096², 32.8 against 23.6 at 1024² (design
  document, Measurements).
- (s3) Flat records' steps 1 to 3 (decided 2026-11-12: (a), and
  `fixed(T, n8)`). Steps 1 and 2a done 2026-11-12. The user, 2026-11-12:
  defer 2b and start the tiled Life, since the tiles' records can be
  separate arrays (below); 2b and 3 wait for a program that needs them.
  2b's arrays of records in GPU processes built 2026-11-16, for the Monte
  Carlo port; records as messages of their bytes, and 3, still wait.
- (s4) The `LIFE_SOUP` setting in `life.m` and `life.c`, for the dense check
  and the bar. Done 2026-11-12: a soup of side `LIFE_SOUP`, the whole grid
  by default, from `(LIFE_SIZE - LIFE_SOUP) / 2` in rows and columns, each
  cell alive by the hash of its index in the grid; both programs, and an
  independent one in Python, agree (`Benchmarks/life.test`, and the GPU
  runs in `life-gpu.test` and `life-c-gpu.test`).
- (s5) `life-sparse.m`: the world, tiles starting and ending, checked
  against the dense programs. Done 2026-11-12, as designed above, with:
  - *Nine neighbours,* the middle one the tile itself, so that the cell at
    row R and column C, each from -1 to T, is in neighbour
    `((R >> Log) + 1) * 3 + (C >> Log) + 1`, with no branch.
  - *The soup's tiles* start with every edge live, so that the first
    bookkeeping starts the ring around them.
  - *New tiles' cells* are zeroed in the cells the next step reads, a loop
    across the teams, only when tiles started; the step writes all of an
    active tile's cells in the other array.
  - *The pool running out* stops the steps and is reported, rather than
    giving wrong cells.
  - *No compiler feature was missing.* The -O0 build with
    `--offload-arch` hits the known AMDGPU "failed to annotate CFG" bug on
    musttail calls in divergent control flow, so the -O0 test builds
    without it, as `process-records.m` does.
  - *Checked* against `life.c` on 22 worlds at the host (tiles of 4 to 64,
    soups from none to the whole world, a side of 200, gliders that reach
    the edge, up to 3000 steps), sequential and with the loops on the
    host's threads, and on the GPU at 256², 200², 2048² and the default
    8192²: all the same (`Benchmarks/life-sparse.test`,
    `life-sparse-gpu.test`).
  - *First timings, not yet measurements* (s6 measures): at the default
    world, about 45 active tiles, a step took 72 µs on average against
    dense `life.c`'s 2.0 ms with `uint8_t` cells; but 47 µs of it was the
    bookkeeping on the process's one lane, about 1 µs a tile, a chain of
    dependent loads from global memory.
  - *Parallel bookkeeping,* the design's fallback (above, bookkeeping),
    done 2026-11-12: `decide`, a loop under `distribute parallel do` over
    the active tiles, finds each tile's quiet steps and its fate, from the
    step's live cells and edges alone, as bits by its place in the
    actives: the directions where its live edges face no tile inside the
    world, and a bit that ends it; it reduces the count of tiles with a
    fate. Only when that is not zero does the lane end the tiles that end
    (`finish`, moving the last tile's fate with it) and start the tiles
    the fates ask for (`grow`, which skips a direction a tile started
    earlier in the same pass already fills). The default world's step now
    takes 34 µs on average, the bookkeeping 12 µs, most steps no more
    than the one loop.
- (s6) `life-sparse.c`, the C reference. Measurements against it and
  against dense C, with the active tiles over time. Done 2026-11-12:
  `life-sparse.c` keeps the tiles' tables on the host, a kernel a step,
  the results copied back by the active tiles' slots and their neighbours
  forward only when tiles change; it gives the same cells and the same
  active tiles at every step as `life-sparse.m` (`Benchmarks/
  life-sparse.test` at the host, `life-sparse-c-gpu.test`), and
  `compare-sparse.sh` runs the three programs in turn. At the default
  world the GPU process's step is 33 µs, C's sparse one 62 µs and dense
  C's 2.0 ms; 64² tiles beat 32² and 128² (design document, Measurements,
  Dense stencils). Step 3 is done.

*Open.*
- The tile size. 64² cells of one byte are 4 KiB. Smaller tiles follow the
  gliders more closely; larger ones waste less on teams and bookkeeping.
  Measured 2026-11-12 (s6): 64² is the fastest at the default world, 33 µs
  a step against 42 µs for 32² and 59 µs for 128².
- Teams with no tile in a step: with fewer active tiles than teams, the
  rest wait. Fewer teams for a small loop is open above (Which teams a loop
  uses).
- The cost of a loop with reductions grows with the number of teams (GPU
  experiments, above), and a short step pays it every time.

*Rejected.*
- *A flat loop over all active cells:* it gives no per-tile live count or
  edges without atomics or a pass on one lane, and no team shares a tile's
  cache.
- *Halo copies into tiles of side `T + 2`:* a copy pass each step that the
  neighbour indices make unnecessary on one place. Ghost tiles keep the
  step the same when edges come from other places.
- *A process for each tile:* a GPU process is one wave, 64 lanes, against a
  team of 256 threads for a tile of 4096 cells. A tile's work is a team's.
- *Working around missing features:* 8-byte cells, the tile table as
  parallel int arrays. First drafted that way on 2026-11-12, and rewritten
  at the user's direction with the features as steps to build.

**Step 4, the Mandelbrot zoom with stealing between places: design.**
Decided by the user 2026-11-12, from four questions:
- *Places* are GPU processes on this machine's one GPU, each with a share
  of the kernel's teams; the same program runs a place a GPU on the shared
  machine in step 6.
- *Tiles move by stealing:* each place starts a frame with a static share
  of its tiles, and an idle place asks another for half of what it has
  left. Measured against the static split alone and against a dispatcher
  that hands out tiles.
- *Messages go through the host,* as GPU processes' messages do today
  (step 5 of GPU processes without `omp target`): a steal moves a batch of
  tiles that take milliseconds, so 40 µs a message is small beside them.
  The direct queue in the GPU's memory (5c, 5d) stays a step of its own.
- *Doubles,* zooming to a width of about 10^-13, with the escape limit
  rising frame by frame. As built, to 5.5 * 10^-12 in 40 frames: at 2048
  pixels, a pixel's step is then some 25 units in the last place of the
  centre's coordinates, and below about 2 * 10^-13 pixels would collapse
  onto each other.

*Why stealing here.* A pixel's iterations run from 1 to the limit, and near
the set's boundary a tile's cost varies by orders of magnitude, from frame to
frame and unpredictably. A split made in advance leaves the places with the
cheap tiles waiting. No tile starts or ends, so balancing is tested alone.
On one GPU, one kernel over a whole frame is balanced by the hardware's own
scheduling of work groups, and places that split the GPU's teams can only
come close to it: the dense programs are the bar for what stealing loses
to that, and the static split for what it gains. Across GPUs, where no
hardware balances, the gain is the point (step 6).

*The zoom:*
- `MANDEL_SIZE` pixels square a frame (2048), in tiles of `MANDEL_TILE`
  square (128, a power of two that divides the size); `MANDEL_FRAMES`
  frames (40).
- Frame f's width is `3.0 * 0.5^f` (`MANDEL_RATIO`), centred on a point of
  the boundary, (-0.743643887037151, 0.131825904205330), as written.
- Pixel (px, py) of a frame is `c = (X0 + float(px - Size / 2) * Step,
  Y0 + float(py - Size / 2) * Step)`, with `Step = Width / float(Size)`.
- The escape limit of frame f is `256 + 64 * f` (`MANDEL_LIMIT`).
- An iteration, in this order, so that every program computes the same
  doubles: `X2 = X * X`, `Y2 = Y * Y`, escape if `X2 + Y2 > 4.0`, else
  `Y := (2.0 * X) * Y + Cy`, `X := X2 - Y2 + Cx`. C is built with
  `-ffp-contract=off`, as merkc does not fuse.
- The output: each frame's total iterations, as a checksum, and its time;
  the totals' sum; and for the places, each place's tiles and busy time per
  frame, and the steals.

*Checking:* an independent program in Python gives each frame's total for
small sizes, and every program must give the same totals, exactly.

*Programs:*
- `mandel.c`, the C reference: a kernel a frame, `target teams distribute
  parallel for` over the frame's pixels, `schedule(static, 1)` rows.
- `mandel.m`, dense, one GPU process: a loop under `distribute parallel do`
  over a frame's pixels a frame, all the kernel's teams.
- `mandel-places.m`: a host coordinator and `MANDEL_PLACES` place processes
  (4), each with a quarter of the teams. Per frame, the coordinator sends
  each place its static share of the tiles, a contiguous range of the
  frame's tiles by rows, as a split in advance would give it. A place steps
  one tile at a time, a loop across its teams over the tile's pixels with a
  reduction of its iterations, and between tiles takes any steal request
  from its mailbox (a receive that does not wait). With none left, it asks
  a victim, the next place round the ring that it has not asked this
  frame, which answers with the back half of what it has left or with
  none; after asking all, it reports idle. The coordinator ends the frame
  when every place has reported its tiles' totals and is idle.
  `MANDEL_POLICY` chooses `static` (no stealing), `steal`, or `pool`, where
  the coordinator holds the frame's tiles and an idle place asks it for
  `MANDEL_CHUNK` at a time.

*Features to build,* each before the program step that uses it:
- *A share of the teams for each place.* A spawn of a kind that runs loops
  reserves every free team as its workers today, so a second such process
  finds none. `set_worker_teams(Place, Teams, !IO)`, with `:- type
  worker_teams ---> all_free ; share(int)`, beside `set_gpu_units`: with
  `share(K)`, each kind with loops spawned there afterwards reserves at most
  a K'th of the kernel's teams, at least one, and fails as now if none is
  free. `all_free` is the default. A setting, not a spawn's argument, so
  that the compiler's expansion of spawns does not change.
- Messages between GPU processes through the host exist; a receive that
  does not wait (`after(0)`) on a GPU is to check.

*Steps,* each a commit:
- (m1) `set_worker_teams`, with tests at the host and on the GPU: two kinds
  with loops at once, each with half the teams, their loops' results right.
  Done 2026-11-12 (design document, GPU processes, "The library"):
  `process-worker-teams.m` runs 2 and 4 workers with `share(K)` at once,
  each a loop with a reduction, asked together so that their loops overlap;
  on the GPU a third worker under `share(2)` finds no team, and their
  arenas are freed. The share counts the kernel's teams, so the first
  worker takes a K'th and a later one may get a team fewer, as each
  worker's own wave sits in a team that is then not free.
- (m2) `mandel.c`, `mandel.m` and the Python check, measured. Built
  2026-11-12 (`benchmarks/mandel`): all three give the same counts, at the
  host and on the GPU (`Benchmarks/mandel.test`, `mandel-gpu.test`), and
  `compare-c.sh` runs the two programs in turn. Measured: the GPU process
  takes 3.45 s for the 2048² zoom, 38.8 Giterations/s, against C's 3.57 s,
  and 0.90 s against 0.98 s at 1024² (design document, Measurements,
  Uneven work).
- (m3) `mandel-places.m` with the three policies, checked against the
  dense totals, and measured: the time to finish the zoom, each policy
  against the others and the dense programs, and how even the places'
  busy times are.
  Done 2026-11-12 (`benchmarks/mandel`, design document, Measurements,
  Uneven work): every policy, with one to four places, gives the dense
  totals at the host and on the GPU (`Benchmarks/mandel-places.test`,
  `mandel-places-gpu.test`), and `compare-places.sh` measures them against
  the dense programs. The places' states call each other last with
  different arguments, which needed tail calls between types on the GPU
  (757f82d18450). Measured at 2048² in 128² tiles: static 4.28 s, balance
  1.23; steal 3.97 s, 1.04; pool 3.94 s, 1.02; dense `mandel.m` 3.45 s.
  Stealing evens the places and saves 7%, but splitting the GPU costs 9%
  before any balance, as each tile's loop waits for its slowest pixel, so
  the hardware's balancing of the dense programs wins on one GPU. Open: a
  place's teams taking the next tile while the last one ends, or larger
  tiles split for a thief, before stealing across GPUs (step 6).

**Step 5, several places with a directory: design.** Proposed 2026-11-13.
The user, 2026-11-13: the directory is a host process, and the places and
the directory agree on the tiles after every step, which can be made less
frequent later; a GPU process's memory is given back by freeing values at
their last use, (a) below.

Step 3's world, run by several places on one GPU, each a GPU process with
a share of the GPU's teams (`set_worker_teams`, step 4), each owning some
of the tiles. The program is `benchmarks/life/life-places.m`; its
population and checksum after each run must equal `life-sparse.m`'s for
the same world and steps, for any number of places.

*The directory,* a host process, holds the world map: for each tile
position, the place that owns it, or none. It alone changes the map. It
gives a new tile to the place that asked for it if that place has room,
else to the place with the most room; the soup's tiles go round the places
in rows at the start.

*A place* keeps step 3's pool, directory and neighbour links, with two
kinds of pool tile:
- *its own,* which it steps, as `life-sparse.m` does;
- *ghosts:* a copy of each neighbouring tile that another place owns,
  never stepped, whose edge cells arrive each step. A cell at a tile's edge
  reads a ghost through the neighbour links as it reads its own tiles, so
  the step does not change.
It also keeps a copy of the world map, which the directory's answers keep
up to date, so that it knows which place owns each neighbour.

*A step, s to s + 1, for each place:*
1. Step its own tiles, with the ghosts holding step s's edges.
2. Decide each tile's fate, as `decide` does: tiles to end, and missing
   tiles that life reaches.
3. Send the directory `changes(s, Ended, Wanted)`, the positions of its
   tiles that end and of the missing ones it wants, as one block.
4. Send each neighbouring place `halo(s + 1, Cells)`: the border cells, 4T
   of them, of each of its tiles next to that place's tiles. They are in
   the order of the tiles' positions, which both places know from their
   copies of the map, so the message holds cells alone.
5. Wait for the directory's `map(s + 1, Changes)`, the changes to the map
   from every place's step, and apply them: start the new tiles given to
   it, end its ended tiles, add and drop ghosts.
6. Wait for a `halo(s + 1, ...)` from each neighbouring place and copy its
   cells into the ghosts.

Messages are of a fixed part and one block (done 2026-11-13, 078c2cbf13ef:
the user chose it over arrays of flat records, flat records' step 2b). A halo goes
from a GPU process to another through the host's memory today, about 40 µs;
the directory's round trip costs about as much. Both are the price of the
every-step agreement that the user chose to start with.

*Features to build first:*
- *Memory that a GPU process gives back* (below), which the user chose
  2026-11-13 over (b), a receive into an array the process gives: (a) is
  general, where (b) would serve only programs written around buffers.
- *Copies of a ghost's cells into the pool* from a received array: a loop
  across the place's teams, as `zero` is.

**Memory that a GPU process gives back: design.** Agreed in outline
2026-11-13. A GPU process's arena only grows: the host gives it chunks,
and they go when the process ends (`runtime/device/device.cpp`,
`merk_device_alloc`). Every array it makes, every cell, as a message it
builds, and every message it receives stays, even the `message(...)` cell
of each receive. A place that lives for thousands of steps would grow
without bound. GPU processes make only flat values (design document,
Messages and memory on the device), which share nothing but the arrays in
a block message's last field, so the compiler can find where each value
dies, without the general analysis of Mazur's thesis.

*The allocator.*
- *Small blocks,* under 1 MiB, from LLVM libc's allocator on the GPU
  (`libc/src/__support/GPU/allocator.cpp`): slabs of 2 MiB, a block found
  by a random walk over a slab's bitfield with atomics alone, and `free`
  finds the slab by rounding the pointer down to 2 MiB. Following the
  user's preference for libc on the GPU.
- *Large blocks,* of half a slab or more, libc asks the host for over RPC,
  rounded up to 2 MiB, and gives back the same way: two round trips to the
  host a block. So the runtime keeps freed large blocks itself, by size, on
  a list for each GPU, and reuses one before it asks libc, up to a cap on
  the bytes it keeps (the user, 2026-11-13: "makes sense if we keep track
  of the big ones ourselves"). A place that receives a halo of the same
  size every step then allocates it once.
- *Each process's blocks* are on a list of its own, through a header
  before each block, and the list's blocks go when the process ends, as
  its arena does now: what the compiler does not free, such as a pool that
  lives as long as the process, is not lost.
- *A received message is one block,* copied by its type_info into a block
  of the message's whole size, so that freeing it frees its arrays too.
- *Static cells* of ground terms, which lowering makes, and string
  literals, go into a section of their own on the device, which `free`
  recognizes by its `__start_` and `__stop_` symbols and leaves alone, as
  it does a constant's tagged word.
- The runtime's own structures, mailbox handles, rings and team tables,
  stay in the arena.

*The compiler: values freed at their last use,* a pass on the merk
dialect, after MLIRGen, on the procedures of GPU kinds that run on their
process's lane:
- *Owned values:* what the procedure allocates (`merk.construct` of a
  cell that is not static, `merk.array_new`, an array's copy), what it
  receives, its `di` arguments, and a call's result that the callee's
  summary says is fresh. An `ite`'s or a `switch`'s result is owned when
  each branch gives an owned value or a constant.
- *Classes of values that live and die together,* by union-find: a field
  taken from a cell joins the cell's class, as does an array stored into
  a cell, `merk.array_set`'s result its array's, and a call's result the
  arguments that the callee's summary says it may return.
- *A class escapes* if one of its values is returned, passed in a tail
  call, as a place's pool is to its next state, or passed to a callee
  whose summary says it keeps or returns that argument, or to a foreign
  call other than a send, which copies. A class that escapes is not
  freed: the process's end frees it.
- *Summaries,* for each procedure of the module, by a fixpoint: which
  arguments its results may be, and whether its results are fresh.
  Library procedures that GPU code calls are foreign or lowered in place,
  with known summaries.
- *Where:* in each region, after the last op that uses a value of the
  class, nested regions counting as uses; where the last use is a branch,
  in each branch after its own last use, or at its start. The owned values
  of the class that are visible there are freed, each once on each path.
- Loops across a process's teams are left out at first: what their bodies
  make is a team's, and freed when the process ends (to do after f3).

*Steps of (a),* each a commit:
- (f1) The runtime: GPU processes' blocks from libc's allocator and the
  cache of large ones, each process's list, received messages as one
  block, `merk_device_free`. `MERK_CHECK_DEVICE_MEMORY` reports the bytes
  a program's processes left and the most they held at once. Nothing is
  freed before a process ends yet, so every test stays as it is. Done
  2026-11-13: `runtime/device/device.cpp`, `Block`, `NewBlock`,
  `merk_device_free`; the report is `MERK_CHECK_PROCESS_MEMORY`'s, since
  a process's blocks all go as it ends; test `process-blocks.m`. Two tests
  of target regions beside a GPU process changed: the process no longer
  takes a chunk of the arenas.
- (f2) `merk.free` and its lowering on the device: the cell's pointer
  from its tagged word, a constant's word left alone; static cells and
  string literals in their section. Done 2026-11-13: `merk.free` is lowered
  after the terms, while its value keeps its merk type, which says how:
  an array's or a string's pointer, a term's word without its tag, null
  for a constant's word; an enumeration's term and a record by value are
  not freed. Only a GPU process's compile frees; elsewhere the operation
  goes. The section is `merk_static`, which `merk_device_free` finds by
  `__start_merk_static` and `__stop_merk_static`. Tests:
  `test/Dialect/Merk/free.mlir`, and `test/CodeGen/process-free.m`, where
  a foreign_proc frees, until the pass does.
- (f3) The pass, with merk-level tests of where it frees, and a runtime
  test: a GPU process that receives a million messages, each with an
  array, and makes an array for each answer, in bounded memory, at the
  host and on the GPU. Done 2026-11-13: `lib/CodeGen/Frees.cpp`,
  `FreeAtLastUse`, run by lowering in a compile of GPU process kinds,
  before the terms are lowered; `-fdebug-dump-frees` prints the merk
  module with its frees. As built, beside the design above:
  - A procedure frees only blocks of its own, never an argument: its
    caller frees that after the call, when the callee's summary says it
    is not kept. So `di` arguments need no special case. (Replaced
    2026-11-17: a callee frees what it owns by `di`, design document,
    "A procedure frees what it takes by mode `di`".)
  - A block that is stored in one cell and used nowhere else, as a
    received message is in the `message(...)` cell that a receive makes,
    or that is the result of a branch, has no name where its class dies.
    It is freed through what holds it: a test of the functor it was stored
    with, and a `merk.deconstruct` of its field, before the cell is freed.
    Where parts of a branch disagree on what a functor's field holds,
    nothing is freed through it.
  - A term of a type whose one constructor has one field is that field,
    with no cell (Lowering.cpp, Layouts): the pass takes it as the same
    block as its field, as lowering does.
  - A class whose last use is a tail call, as the next state of a process
    is, is not freed there: the call would no longer end the procedure.
    It waits for the process's end. (Narrowed 2026-11-17 to tail calls
    that may come back to the procedure, with frees placed on each path:
    design document, "Frees on each path".)
  - A loop across the process's teams reads its values' words from a
    buffer; such a store counts as a use until the loop's call, which
    returns when the loop has ended. A free in a loop's body, of a
    worker team's block, does nothing.
  - A team mailbox shares an array or a term by its pointer, which freeing
    cannot allow for: a GPU process's wave that sends or receives one
    through a team mailbox now stops the program as not yet implemented
    (`runtime/device/device.cpp`, `TeamBlockFromProcess`).
  - What stays until the process ends: the results of library procedures
    the module does not define, such as strings', blocks made in an
    if-then-else's condition, and blocks that a branch makes and the code
    after it cannot name.
  - The runtime test sends 20000 messages, not a million: each round trip
    goes through the host, about 80 µs, and a million would load the
    display's GPU for over a minute. The bound does not depend on the
    count. `test/CodeGen/process-bounded.m`: an echo that receives
    `data(I, A)`, A of 1000 ints, and answers with a new array, held at
    most 16760 bytes of blocks at once on the gfx1030 (2026-11-13); kept,
    its messages and answers would hold over 300 MB. Merk-level tests:
    `test/CodeGen/frees.mlir`.
- (f4) Measurements, in the design document: a `malloc` and `free` of 4 KiB
  and of 4 MiB on the device, beside a message's time. Done 2026-11-13: `benchmarks/frees`;
  results in the design document, Measurements, "A GPU process's blocks".
  A 4 KiB block costs 4.0 µs against libc's 3.1 µs, a 4 MiB block from the
  cache 2.0 µs against libc's 61 µs, a message's round trip 26 µs.

*Open,* from f4's measurements:
- `array.init` in a GPU process fills from its one lane: 2.6 ms for 4 MiB.
  The process's wave has 32 lanes, or its worker teams could fill it.
- A small block costs 1 µs more than libc's `malloc` and `free`, in
  dependent loads and stores from one lane. Free lists of the process's
  own, by size, would take neither libc's atomics nor the list's.

*Open: tests of what the pass frees* (agreed 2026-11-17, after the
Quicksilver port; to follow once its E1.3 is recorded, before its M4,
which adds message traffic). Every leak and double free that the pass
fixed on 2026-11-17 (design document, "Frees on each path" and "A
procedure frees what it takes by mode `di`") was found by Quicksilver at
scale, none by a test: the tests check shapes chosen in advance, simpler
than a program's, and pass with those bugs; life-places' double free
showed only because its check counts rings. Steps, each a commit, and
each bug they find fixed in a commit of its own first:
- (t1) Runtime checks, in one commit with their tests:
  - A bound: `MERK_PROCESS_MEMORY_LIMIT=<bytes>` stops a process that holds
    more, so a test runs a pattern for many rounds under a tight bound, and
    one block leaked a round goes over it. Deterministic, and FileCheck
    needs no comparison of peaks between runs.
  - Wrong frees: a magic word in `Block`'s header, marked when freed, so
    `merk_device_free` stops at a double free, a block not on the
    process's list, and a free of a message group's member that is not
    its whole group's. At the process's end, the blocks still live beside
    `teamHeld` can be reported.
  - Host runs under valgrind: a GPU process kind run at the host frees as
    on the GPU, and valgrind finds double and invalid frees there
    (installed 2026-11-17).
- (t2) A matrix of patterns, each run many rounds under the bound, at the
  host and on the GPU, at -O0 and -O2, as inlining changes the shapes (the
  leak of a receive kept out of line showed only out of line):
  - receives: inline; in a `no_inline` callee; in a callee that returns
    the message on one path and drops it on others; a message kept in a
    backlog and handled later;
  - sends: moved at the last use; copied, the original used after; arrays
    in messages; batches built in a buffer and flushed;
  - calls: recursive, non-recursive and mutually recursive tail calls;
    chains of `di` handovers; two arrays swapped each round; a resize in a
    loop; results that hold a received message;
  - processes: state machines of several states, as Quicksilver's place,
    and exchanges between places, as life-places' and E1.3's.
- (t3) A small E1.3 as a test in merkurius-mc: 8³ cells, 4 cycles, 2
  places, under the bound, the closest a test comes to a program.
- Rejected: a static checker that every block is freed at most once on
  each path: a second implementation of the pass's reasoning, where the
  runtime's checks find the same bugs for less.

*Steps,* each a commit:
- (p1) Memory that a GPU process gives back, f1 to f4 above. Done
  2026-11-13.
- (p2) `life-places.m` with fixed owners: the directory places new tiles but
  never moves them. Checked against `life-sparse.m` at 1, 2 and 4 places,
  at the host and on the GPU. Done 2026-11-13:
  `benchmarks/life/life-places.m`, `test/Benchmarks/life-places.test` (1 to
  7 places, -O0 and -O2, sequential and on the host's threads, a
  collection at every allocation, a pool that runs out) and
  `life-places-gpu.test` (the default world, no device memory left). As
  built, beside the design above:
  - *The directory decides every tile's fate,* from a summary of each
    place's tiles after the step: position, whether dead, live edges and
    corners. The design had each place decide and send `changes(s, Ended,
    Wanted)`. But a tile ends only if no neighbour's live edge faces it,
    and a neighbour's edges are known to its owner alone until its halo
    comes, which is after the decision. Deciding at the directory needs no
    second exchange.
  - *Halos carry their tiles' positions,* 4 bytes before each tile's 4T - 4
    border cells. The design ordered the cells by the positions that both
    places know from their maps. But a place may get a neighbour's halo
    before the directory's map, and a GPU process takes its messages in the
    order they come, so the receiver could not yet know the order. A halo
    that comes first starts the ghosts it needs.
  - *A ready handshake:* the directory sends each place every place's
    mailbox, `peer(J, Mailbox)`, which the place keeps in an array of
    mailboxes (the design document, Messages and memory on the device), and
    waits for each place's `ready` before the first map, so that no halo
    reaches a place before it knows its peers.
  - *A new tile goes to the first place that asked,* by place number. The
    design gave it to the asker if it had room, else to the place with the
    most room; a place whose pool is full reports it, and the program ends
    with status 1. Placing by room comes with p3's moves.
  - Messages are of a fixed part and one block: `map(Step, Changes)`, each
    change `Position << 8 \/ Owner`; `summary(Place, Step, Trouble,
    Tiles)`; `halo(Place, Step, Cells)`.
  - Found on the way, each fixed in its own commit: a pointer into an array
    that the statepoint rewrite kept across a collection, at -O2 with two
    places (design document, "Roots that only the optimizer makes"); C's
    `exit` while GPU processes ran, which faulted their kernels (design
    document, the program's end while a region runs); and `ui` arguments
    of multi-clause predicates, which became ground (the register).
  - Temporary: the places' calls take 1824 bytes of stack a lane, more than
    a GPU process's 1536, and 2560 without `-fopenmp`, so the GPU test sets
    `MERK_GPU_PROCESS_STACK_BYTES`; with p3's moves, over 2048, so 2304. It goes once their frames fit, which the
    work on scalar code is to address (the user, 2026-11-13). 2048 is above
    the 1792 bytes that the gfx1030 keeps bound to a queue (GPU processes
    that run loops, "How large a stack can be").
  - First numbers, 2026-11-13, gfx1030 on compute units 0-39, the default
    world (45 tiles at most), median of 3 runs of the average step:
    `life-sparse.m` 38 µs, `life-sparse.c` 60 µs, `life-places.m` 236 µs
    with 1 place, 1157 µs with 2 and 1423 µs with 4. One place's cost is
    the directory's round trip. Two places' 900 µs more was not a wait but
    the places' one lane: `array.init` of a byte array read the array's
    header for each byte, and the messages' copies to and from host memory
    waited for each word's load. With both fixed, 448 µs with 2 places and
    680 µs with 4 (design document, Measurements, "Life on several
    places", which has what is left).
- (p3) Moving tiles: the directory moves tiles from a place with more than
  its share to one with fewer, between steps, the tile's cells as a
  message. Checked as p2. Done 2026-11-13. The user chose, 2026-11-13: the
  directory decides the moves, as it already reads every place's summary
  each step, so a move costs no round trip, where an idle place that asks
  to steal would add one, and no place is idle with every-step agreement;
  and a move takes a tile next to the receiver's if the donor has one, so
  that regions stay together and halos small. As built:
  - After each step but the last, while the place with the most tiles has
    more than its share, the total rounded up over the places, and the one
    with the fewest has less, the directory moves a tile from the one to
    the other, up to `LIFE_MOVES` a step (4; 0 for fixed owners). Only
    tiles from before the step move, by position, so the moves are the
    same in every run, whatever order messages come in; a tile moves at
    most once a step.
  - A move is a change of the map like any other, a tile with an owner
    given another. On the map, the old owner sends each new owner
    `moved(From, Step, Cells)`, each tile's position and its T^2 cells,
    before it lets them go; the new owner makes each its own, from its
    ghost if it has one, and copies the cells across its teams. The cells
    may come before the map, as halos may, so the tile becomes its own
    then, and the map's change finds it so.
  - A place's halos wait until its moved tiles have come, as they read
    them; the moves go out on the map, unconditionally, so no place waits
    on another's halos.
  - No move after the last step: the outcome reads the live cells that a
    step counts, which a moved tile has not had counted.
  - Found on the way: merkc made every value used after a negation
    `mostly_unique` inside it, so `A ^ unsafe_elem(I) \= 0` with
    `A::array_ui` was an error (56864ff63891); and mmc misses an array's
    clobber in a negation (the register).
  - Moves on the default world: 15 at 2 places; on a 128-cell world whose
    gliders reach the edge, 509 to 734 in 2000 steps at 2 to 7 places, as
    tiles start and end throughout. Whether moving pays is p4's.
- (p4) Measurements against `life-sparse.m` on one place: what the
  agreement and the halos cost each step, and the active tiles of each
  place over time. Done 2026-11-13 (design document, Measurements, "What
  places agree on, and what it costs"): the agreement costs more than the
  step and grows with the tiles, as the place walks its tiles on its one
  lane several times a step, each tile a chain of loads; moving tiles
  balances them but does not pay yet, and gives places more neighbours.

*Open.*
- A place's walks of its tiles on its one lane (`summary`, `end_own`,
  `drop_ghosts`, `expected`, `select`, `apply_halo`'s), 0.3 to 1.3 µs a
  tile each (p4). `expected` as a `distribute` loop took 459 µs to 45 at
  346 tiles. How to run them on many lanes is to decide: `distribute` loops
  in the program, each a loop across the teams; or a loop that runs across
  the lanes of the process's own wave, with reductions, which process code
  has no directive for (a `parallel do` must be in a `distribute`).
- The directory moves tiles by their counts alone; the halos that a move
  makes cost more than the balance saves (p4).
- Every-step agreement costs a round trip to the host each step. Life moves
  at most one cell a step, so a tile asked for k steps ahead lets places
  agree every k steps (the user's second option, 2026-11-13); later.
- Moving tiles to balance, and stealing (step 4), are the same move; which
  one asks for it, the directory or an idle place, is open until p3.

**What it needs.** It uses GPU processes, `spawn_<kind>_at`, flat messages and
arrays, which exist. It also needs the place table and routing by place (GPU
processes without `omp target`, steps 5b to 5d), flat records and packed
messages, monitors across places, and for steps 6 and 7, several GPUs.

**Running on a shared machine.** Development moves to a machine of about
eight GPUs that others use too, of which 3 or 4 are ours (the user,
2026-11-10). So:

- `utils/gpu/with-gpus.py` runs a command on GPUs that no other process has
  memory on and that are idle, by KFD's files in sysfs, and sets
  `ROCR_VISIBLE_DEVICES` to them, which the ROCm runtime honours below
  OpenMP's offloading and liboffload alike. It holds a lock on each until the
  command ends, so two of one user's runs never share a GPU. Every test,
  benchmark and demo run goes through it.
- lit passes `ROCR_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES` to the tests,
  which it dropped before, and runs at most four `-gpu.test` files at once,
  each on a GPU of its own where there are several, by setting
  `ROCR_VISIBLE_DEVICES` for it, so that the test's GPU is its `gpu(0)`.
  `%gpu-env` and `%hip-env` limit GPU processes to half of a GPU's compute
  units if it drives a display, as gfx1030's 40 of 80, and do not limit
  them otherwise, as on this machine (2026-11-14).
- **Target IDs with features,** such as `gfx90a:xnack-`, are reported by the
  driver for now. The device's bitcode carries no target features, and the
  image's link gives LTO only the processor, so a feature would be dropped.
  Carrying them means setting `target-cpu` and `target-features` on each
  device function, as Clang does. Code for the processor alone is for "any",
  and runs with xnack and sramecc on or off.
- **Its hardware,** from `rocminfo` (2026-11-10): eight gfx90a dies of 104
  compute units, four MI250 packages of two, each die a GPU of its own with
  64 GB of HBM, 8 MB of L2 and lines of 128 bytes; ISA
  `gfx90a:sramecc+:xnack-`, XNACK off. Waves of 64, not 32: 4 SIMDs and at
  most 32 waves a compute unit, 64 KB of LDS a workgroup, so a team of 256
  threads is 4 waves. Coarse-grained, fine-grained and extended fine-grained
  device memory; fine-grained gives the coherence and atomics at system scope
  that rings in a peer's memory need. The host: two EPYC 7713, 128 cores in
  16 NUMA nodes, about 1 TB, so builds and lit runs there give `-j`.
- **Which GPUs:** two whole packages, four dies, give both links, between a
  package's dies and between packages, for the route table's choice. Which
  dies share a package is to confirm with `rocm-smi --showtopo`.
- To expect: memory coherence unlike gfx10's, including the L2 cache that
  array copies work around, and other occupancy.

**Open.**

- *Several places on one GPU,* to develop steps 4 and 5 here: several GPU
  processes, or queues each limited to some of the compute units by ROCr's
  `hsa_amd_queue_cu_set_mask`, as "virtual GPUs". Untried. This GPU drives the
  display, so it starts small.
- *A GPU process's frames, after scalar registers* (noted 2026-11-12). Done
  2026-11-13: a process's code is marked `"amdgpu-single-lane"` and AMDGPU's
  code generation keeps its values in scalar registers (design document,
  calling convention, "A GPU process's code runs on one lane"; Measurements,
  "GPU processes' stacks"), and with constants kept in loops that make
  calls, the device runtime's process-only functions marked, and error texts
  built on the host, `life-places.m`'s places fit in 784 bytes a lane and the
  work-stealing example in 496. Open:
  - gfx90a: ROCr keeps scratch bound to a queue only up to
    `HSA_SCRATCH_SINGLE_LIMIT`, 140 MiB, over every wave slot of the GPU
    (scratch can hold teams back, above), 104 CUs × 32 slots × 64 lanes
    there, about 690 bytes a lane, against 1792 on the gfx1030, so the
    places' 784 may hold teams back, though the example's 496 should not. Raising the limit from the runtime before ROCr
    starts, 1 KiB a lane being 208 MiB of a die's 64 GB, is the other half.
    But tried 2026-11-13 on the gfx1030: the work-stealing example, 992
    bytes fixed and a dynamic stack over the whole GPU, ran with the limit
    at 1 MB, so the variable does not decide whether teams start, and the
    reading is unconfirmed. On the gfx90a, first look for held-back teams
    (`process-teams-gpu.test`, the example); the change to the runtime was
    reverted.
- *The size of a tile:* large enough that a step's kernel and messages are worth
  their cost, and small enough to follow the front closely. To measure.
- *The chemistry:* a real mechanism, such as hydrogen and air's, or a synthetic
  one of chosen size and stiffness, which makes the cost a cell a parameter of
  the demo. Its solver is per cell and implicit, so a cell's cost varies with
  how stiff it is.
- *Other heavy problems,* if the front does not suit: particles that cluster, as
  two colliding galaxies, which need rebalancing; or a service of matrix
  multiplications of mixed sizes, measured against rocBLAS.

## A showcase with more work per tile: shallow water

Proposed and decided by the user 2026-11-13, after step 5's p4 (A demo: a
stencil whose active region moves): Life's tile is about 0.65 µs of a GPU's
time a step, against a place's 200 to 450 µs of agreement a step, so
distributing it cannot pay. The user: "Are there other sparse computations
with more computation that might be a better showcase?" Chosen: the shallow
water equations with wetting and drying, whose wet region moves over a dry
bed as Life's live region does, with 20 to 50 times the work a cell.

**The model.** The 2D shallow water equations (Saint-Venant), in depth `h`
and momenta `hu`, `hv`, over an analytic bed `b`:
- *A first-order Godunov finite-volume scheme,* an HLL Riemann solver at
  each face, with hydrostatic reconstruction (Audusse et al. 2004) so that a
  lake at rest stays at rest and the depth stays non-negative at the
  shoreline; explicit Euler in time; no friction.
- *Cells of side 1 m,* g = 9.81. A cell at most `1e-6` m deep is dry: its
  momenta are zero, and it is not wet. The time step is 0.45 over the
  largest `|u| + |v| + 2 sqrt(g h)` of the wet cells, after each step for
  the next.
- *The bed* is a paraboloid bowl, `b = D0 (r^2 / R^2 - 1)`, `D0` 10 m,
  `R` 0.45 of the world, at the world's centre, computed at each cell's
  centre wherever needed rather than stored.
- *Two cases* (`SWE_CASE`): 0, a column of water 5 m deep with a flat top,
  of radius a sixteenth of the world, a fifth of the world east of the
  centre, which collapses and sloshes across the bowl, the showcase; 1,
  Thacker's oscillating paraboloid (1981), whose exact solution has a
  moving shoreline, with A = 0.4, for correctness: the programs print the
  relative L1 error of the depth against it.

**Tiles,** as Life's (Sparse tiles on one place): the pool, the directory,
nine neighbours a tile, a dry dead tile 0, fates decided after each step. A
wet cell on a tile's edge or corner starts the tile beyond it; a tile with
no wet cell and no wet edge facing it for 4 steps ends, and what water it
held, under `1e-6` m a cell, goes with it. A cell reads its four
neighbours, through the neighbour table. The tiles at the start are those
over the wet region's bounding square, with all their edges wet, so the
tiles around them start too.

**Three programs,** in `benchmarks/swe/`, as Life's sparse ones:
- `swe-sparse.m`, one GPU process, its step a `distribute` over the active
  tiles with a `parallel do` over each tile's cells, which reduces the
  tile's wet cells, wet edges and largest speed;
- `swe-sparse.c`, C with OpenMP offload, a kernel a step and the
  bookkeeping on the host, as `life-sparse.c`;
- `swe-sparse.hip`, the same in HIP, the bar a GPU programmer would set.

**Bit-identical results.** The three, at the host or on a GPU, give the same
bits: every operation in the same order, no contraction into fused
multiply-adds (`-ffp-contract=off` for C and HIP; merkc emits none),
correctly rounded division and square root (LLVM's, on AMDGPU too), and the
time step from a maximum, which no order changes. They print the simulated
time, the wet cells, and a checksum, the sum modulo 2^64 over the active
cells of `(bits(h) + 3 bits(hu) + 5 bits(hv)) (2 g + 1)`, `g` the cell's
index in the world and `bits` a double's plus `0.0`, so that `-0.0` counts
as `0.0`; the volume and the error, sums whose order differs, to 6 and 4
digits. An exclusive or of the bits was the first checksum, but the bowl's
symmetry cancelled pairs of cells in it. Mercury's `float.max(X, Y)` is `X >= Y ? X : Y` and `min` is
`X =< Y ? X : Y`; the C and HIP programs write them so.

**Settings:** `SWE_WORLD` (2048 cells square), `SWE_TILE` (32, a power of
two that divides it), `SWE_STEPS` (1000), `SWE_CASE` (0), `SWE_CAPACITY`
(the tiles of the pool), `SWE_TRACE` (each step's line).

**Done 2026-11-13:** the three programs, `compare-swe.sh`, and tests at the
host and on the GPU (`test/Benchmarks/swe-sparse*.test`). They agree bit
for bit, at the host and on the gfx1030. Building `swe-sparse.m` found that
a GPU process's foreign C was compiled with OpenMP's globalization, whose
`__kmpc_alloc_shared` its image lacks; fixed first, in its own commit
(`DeviceLibrary.cpp`, CUDA mode for process images). An untimed run at the
default size, with Firefox open: Mercury 477 µs a step, C 486, HIP 447, at
most 472 tiles.

**Timed 2026-11-13** (design document, Measurements, "Shallow water on
sparse tiles: the work a tile"): a tile of 64 cells square is 3 to 3.5 µs
a step, 4.6 times Life's, not 20 to 50, as the gfx1030's doubles run at a
sixteenth of single's rate. Mercury is within 5% of HIP. On the default
world one GPU's step (280 µs) is below a place's agreement; on an 8192-cell
world with tiles of 64 it is 1.4 ms with 520 tiles.

**Then:** the places version, as `life-places.m`, on the 8192-cell world
with tiles of 64, after a place's walks of its tiles run on many lanes
(Open, in the demo's section): its agreement grows by 1.3 µs a tile
against 3.5 µs of work.

## Each shared call once a tile, by the compiler

Asked for by the user 2026-11-19, after the SERGHEI-SWE port
(merkurius-serghei-swe, README "Results"). Designed the same day.
**Paused 2026-11-20:** on the gfx90a, kernel 2's gain reverses. Kernel 0
is about 1.6 times faster than kernel 2, and kernel 3 also loses to it
(EXPERIMENTS.md, 1, 2e and 4). Part of that is the runtime's, not the
scheme's: kernel 2's faces fall back to the GPU's malloc in every tile,
and its team loops cost more than HIP's (From the gfx90a runs, below).
Revisit once those are fixed.

**The case.** A stencil written the natural way: each cell, in one
iteration of a parallel loop, calls a pure predicate for each of its
faces. Each face is then solved twice, once for each of its cells. The
port's kernel 0 is written so. Its kernel 2 is the same scheme written by
hand as an expert would:
- the world in tiles of T x T cells, a team each;
- the team solves each of its tile's faces once, into a group-private
  array (s5, "group-private arrays");
- then each cell adds its increments from that array.

It gives the same bits and is 1.64 times faster on the 2048² dam break on
the gfx1030 (fluxes 15.0 to 8.5 ms). The aim is to compile kernel 0's
source into kernel 2's code.

**What the measurements say matters,** and so what the transformation
must get right:
- *Solving each face once.* That is the gain.
- *Enough calls a tile to fill the team.* Tiles of 8 (144 faces for 256
  threads) took 28.5 ms, slower than kernel 0.
- *Not local memory.* The faces of tiles of 32 and 64 (99 and 390 KiB) do
  not fit in it and live in the process's memory, mostly in cache. They
  beat tiles of 16, whose faces fit.

**The showcase,** under the baseline policy (unmodified code first, then
the technique ported back):
- SERGHEI already solves each face once, in separate kernels for x and y
  faces with whole-world arrays between them and the update. Against it,
  the transformation fuses the face kernels with the update through a
  tile's buffer.
- The comparison: kernel 0's source with no change, or one directive,
  against SERGHEI restructured by hand with Kokkos team scratch. Both
  are timed, and both diffs are counted.
- *Why Mercury can do this and a C++ compiler generally cannot:* the
  shared calls must be shown to be the same computation. That needs the
  predicate pure and its inputs unchanged during the loop. In Mercury
  both are guaranteed: purity by the language, and the arrays read in the
  loop are `array_ui`. Only the indices are left to match.

**Step 1: a directive names the shared call.**
- *Syntax, for the user to decide.* Recommended:
  `%$merk share(face) tile(32)` on the loop's `teams distribute parallel
  do`, naming the predicate and, optionally, the tile's side. A new
  `%$merk` sentinel keeps it apart from OpenMP's.
  - Alternatives: an OpenMP-style clause on the loop's own directive
    (`%$omp ... share(face)`), which reads as if OpenMP had it; or a
    module-level `:- pragma share(face/19)`, which is far from the loop it
    changes.
- *Without the directive nothing changes.* With it, a loop the
  transformation cannot apply to is an error that says why, never a
  silent fallback.

**What the loop must look like.**
- A loop over K of a 2D world, row-major (`J = K / N`, `I = K - J * N`,
  as the port writes it), or a nest over J and I.
- Calls of the named predicate whose cell arguments are reads of arrays
  at K plus a constant offset in (J, I): `Cur ^ unsafe_elem(K + 1)`,
  `K - N`, and so on. Other arguments must not depend on K.
- *Pairs.* Two calls are one face if their argument lists are equal
  after shifting one by the offset between them. Kernel 0's east face in
  cell K, `face(K, K+1)`, is its west face in cell K+1, `face(K, K+1)`
  again; the first uses the outputs for the left cell, the second those
  for the right.
- *Guards.* The guard of each call (`I < N - 1` for east, `I > 0` for
  west) must give the same set of faces after the shift, so that every
  face solved is used and none is missing. A wall face, which a guard
  removes, gets the else branch's values.
- *Order.* The cell's use of the outputs keeps its source order, so its
  sums are the same expressions: `DH = (ME0 + MS0) + (PW0 + PN0)` reads
  the same values from the buffer. The results are bit-identical.

**The transformation,** into kernel 2's shape, from constructs that
exist:
- A `teams distribute` over tiles with `dyn_groupprivate` of the faces
  buffer: 6 outputs a face, T(T+1) faces across x and as many across y.
- A `parallel do` over the tile's faces, one face an iteration, writing
  the outputs.
- A second `parallel do` over the tile's cells, which reads them.
- A face on a tile's edge is solved by both its tiles: 2/T of the work
  twice. Rejected: exchanging edge faces between teams, which needs a
  synchronization between teams during the loop.
- *Reductions:* a `min` or `max` splits into one a tile and one over the
  tiles, exactly, as kernel 2's `smallest`. A `+` would change the order
  of its sum, so it is an error unless a later `reassoc` modifier allows
  it.

**Where it runs.**
- *Step 1: on the checked program, before MLIRGen.* It rewrites the loop
  into what kernel 2 is written as, so the rest of the compiler needs no
  change, and the result can be checked against the hand-written
  kernel 2, bit for bit and in time.
- *Later, perhaps:* an MLIR pass on the loop's `omp` and `merk` ops, if
  other front-end forms need it.

**The tile's side,** when `tile` is not given, from a cost model in this
order:
1. a tile's calls at least fill the team: 2T(T+1) ≥ 256 threads;
2. the duplicated edge work, about 2/T, small;
3. the buffer in local memory if a T that satisfies 1 and 2 allows it.

The runtime still places the buffer at launch and falls back to the
process's memory, as now.

**TargetInfo** gains `GroupMemoryBytes()`, a team's addressable local
memory, from LLVM's AMDGPU subtarget: 64 KiB on gfx90a and gfx1030,
160 KiB on gfx950. With the team's threads (kPlaceTeamThreads) and the
wave's size, which it already knows, that is all the cost model needs.

**Tests.**
- Lit tests of the rewrite and of each error: unmatched guards, a K-
  dependent argument, a `+` reduction, an impure callee.
- Runtime tests at -O0 and -O2, at the host and on the GPU, where the
  directive's loop must give the same checksum as the loop without it.
- The port: kernel 0's source with the directive against kernel 2, for
  bits and time.

**Steps.**
1. The directive, the matching, the rewrite and the tests; the port's
   kernel 0 with the directive must match kernel 2.
2. No directive: the compiler finds pure calls shared between iterations
   and applies the transformation where the cost model says it pays,
   reporting what it did and why not (a remark flag).
3. Wider: 3D worlds, several shared calls, faces beyond the nearest
   neighbours, and skipping idle tiles (the port's kernel 3) by the same
   means.

**Rejected:**
- *Local memory as the goal.* The measurements show the computation
  once, and the team's occupancy, matter more.
- *A schedule language as Halide's.* One directive covers the case, and
  Mercury's purity lets the compiler do the rest.
- *Requiring a 2D loop nest.* The benchmarks write one loop over K, so
  that form is accepted.

## Optimizations that Mercury's semantics allow

Asked by the user 2026-11-19: which optimizations does Merkurius make
possible that programs generally don't do by hand? Not those that
compilers do, which LLVM covers. Loop transformations wait.

**What Merkurius knows that a C++, HIP or Kokkos compiler doesn't:**
- every predicate is pure, by the language;
- an array read in a loop cannot change during it (`array_ui`);
- programs never see an array's layout: elements are reached only through
  `elem` and `unsafe_elem`, never by pointer arithmetic;
- a GPU process's parameters are fixed when it is spawned.

Each item below is something an expert sometimes does by hand at a high
cost, and a C++ compiler cannot do because it cannot prove it safe. The
first, each shared call once a tile, has its own section above. The
user's three picks follow in detail, then the others.

**The order proposed:** spawn-time specialization first, as it is cheap,
targets register pressure (Register pressure in GPU processes) and can be
measured statically. Then skipping quiescent tiles, which shares
machinery with each shared call once a tile. Then the layout, after a
hand-made experiment. Nothing is decided; each waits for the user.

### Skipping quiescent tiles, derived by the compiler

**The case.** The SERGHEI-SWE port's kernel 3 skips the tiles away from
water, by hand (merkurius-serghei-swe, README "Skipping dry tiles"):
- a tile runs a step if it or one of its four neighbours held anything
  after the last step or the one before;
- the step before is there so that a tile that has just emptied writes
  zeros into its increments and into the buffer it reads after the swap;
- the update reports each tile's wetness and time step, and one loop over
  the tiles picks the next step's tiles.

It gives the same bits as running every tile. SERGHEI doesn't skip, nor
do most stencil codes: the rule and its proof are the hard part.

**Measured 2026-11-19** on the gfx1030 at half its CUs, against kernel 2:
- planar bowl 1024²: 1.10 times, 53% of tiles run;
- radial bowl 1024²: 1.33 times, 32% of tiles run;
- valley flood 2048²: 1.15 times, 47% of tiles run;
- dam break: no gain, since every tile is wet.

The gain is smaller than the share skipped because the solver already
skips a face with both cells dry (`face`, as SERGHEI's): a dry tile costs
about a fifth of a wet one, only its loads and stores. Codes whose idle
cells cost as much as busy ones gain more: Life-like codes, and the sparse
tiles of A demo: a stencil whose active region moves.

**What the compiler would prove,** from pure code alone:
- *A quiescent value:* the state of a cell that the update leaves
  unchanged with quiescent neighbours. For the port, all-zero cells: `face`
  of two cells with h = 0 returns zeros, and `cell` of a zero cell with
  zero increments returns zeros. The compiler finds this by evaluating the
  pure predicates on the candidate value, with constant folding, or the
  user names the value.
- *The neighbourhood:* the offsets the loop's calls read (as in each
  shared call once a tile), which give the tiles a tile depends on.
- *The buffers:* which arrays a step reads and writes, so it can add the
  step that writes the quiescent value into each as a tile goes idle.
  The port needs it for the increments `D` and the swapped cell buffers.

**What it would generate:** kernel 3's bookkeeping: a flag a tile from
the update, the dilation by the neighbourhood, the extra step, and the
loops' skip tests. A reduction over cells splits per tile and skips idle
ones, exactly for `min` and `max`.

**Syntax, for the user to decide:** a directive on the step's loops
naming the quiescent value, or none, with the compiler finding it. A
loop it cannot prove is an error that says why.

**Effort:** moderate. It shares the matching of offsets and the tiling
with each shared call once a tile, so it comes after that.

### The compiler choosing the array layout

**The idea.** As programs never see an array's layout, the compiler and
runtime may store it differently. For a 2D field: in bricks, each tile's
cells contiguous and row-major within it. For a sparse field: only the
tiles in use, through a table.

**Why it pays:**
- a tile's loads become contiguous and fill cache lines;
- copying a tile into local memory, or sending its edge, becomes one
  block;
- storage follows the active area, which kernel 3 and the sparse tiles
  already track.

Stencil research libraries report large gains from brick layouts, but
whole applications are rarely rewritten for them: every index
computation changes. For Merkurius none of the program's text changes.

**What it touches:**
- the array runtime (`runtime/array.cpp`) and lowering of `elem`,
  `unsafe_elem` and their updates;
- `array.init`, bulk fills and copies (`copy.h`);
- messages, which copy arrays, and the host's view of them;
- foreign code that takes an array, which expects row-major: the layout
  changes back at that boundary, or such arrays keep it.

**How a layout is chosen:** from the loops that use the array (a 2D
index from `K / N`, tiles of the shared-call or skipping transformations),
or by a directive. One layout an array, chosen where it is made.

**First an experiment:** the port's kernel 2 with a hand-bricked layout
for `Cur`, `D` and `Z`, against the row-major one. It says whether the
gain is worth the work before any compiler change.

**Effort:** large: every array operation in lowering and the runtime.

### Spawn-time specialization of GPU processes

**The idea.** A process's parameters are fixed when it is spawned, but
the image is compiled before. Compile versions of a process for some
parameter values, and pick one at the spawn. In the port:
- Manning's n = 0, which the dam break and bowls use, removes the
  friction code from the solver, the most register-hungry part of `roe`;
- N a power of two turns `K / N` and `K mod N` into shifts and masks;
- the case, the kernel and the tile's side remove whole branches.

C++ codes sometimes do this with templates, each combination written out
by hand. A C++ compiler cannot, as the values are known only at run time.

**Why it matters here:** register pressure in GPU processes is open on
the gfx90a (Register pressure in GPU processes): one persistent kernel's
occupancy is that of its heaviest loop. Fewer branches and live values
can mean more waves without spills.

**How:**
- *Which parameters:* those the process's loops test or divide by,
  marked by a directive or found by the compiler; a few values each,
  such as zero, one, or a power of two.
- *The versions:* the existing specializer (The specializer: known
  closures and dictionaries) clones the process with the value
  substituted, and LLVM folds the rest.
- *The pick:* at `spawn`, the runtime tests the arguments and launches the
  matching image, or the general one.
- *The cost:* images grow with each version, and the choice must stay
  small: a version is made only where it removes code or registers.

**First a static test, with no runs:** the port's image with friction
removed by hand, against the current one, through
`utils/gpu/gpu-registers.py` for the gfx90a and gfx1030: VGPRs, spills
and occupancy of each kernel.

**Effort:** small to moderate.

**Measured 2026-11-19,** by hand-specialized copies of the port (compiler
at e8949bc8960e, gfx1030 at half its CUs, 2048² dam break, median of 3,
Firefox closed, `MERK_SOURCE=... scripts/time-port.sh gfx1030 0 2048 3`):

| Copy | Kernel 2, tiles of 64 | Its fluxes | Kernel 0 |
|---|---:|---:|---:|
| A: as it is | 10.17 ms | 8.47 ms | 16.68 ms |
| B: spawn constants substituted | 9.92 ms | 8.53 ms | 16.45 ms |
| C: B, friction removed | 8.52 ms | 7.10 ms | 13.70 ms |

All give the same 252 steps and checksum.
- *Constants alone gain 2.4%,* nearly all in the update: N = 2048 turns
  its 64-bit `K / N`, a long sequence on AMDGPU, into a shift.
- *Removing the friction gains 16% on kernel 2 and 18% on kernel 0.*
  SERGHEI gets this from a compile-time flag (SERGHEI_FRICTION_MODEL).
- *Substituting n = 0 does not remove the friction.* In IEEE arithmetic
  `x * 0.0 / h` is not folded to 0, so LLVM keeps the code. With n = 0
  the friction term is a signed zero: `BB + BF` is `BB` except that
  `-0.0 + 0.0` is `+0.0`. So dropping it needs either a proof that the
  sign of zero cannot matter downstream, or a guard in the source,
  `( if R = 0.0 then BF = 0.0 else ... )`, which specialization then
  removes for free. The guard is the simple route: the program states
  the fast path, the compiler makes it cost nothing.
- *Registers, statically* (`gpu-registers.py`): on the gfx90a the loop
  code needs 246 VGPRs in A, 210 in B and 179 in C. Occupancy does not
  change, as the place kernel is held to its waves' budget either way.
  At 4 waves its spills fall from 29 to 20 to 12.
- *Found:* with the kernel number substituted, the other kernels'
  predicates become unreachable, and merkc rejects their `teams
  distribute` loops as outside any GPU process kind. Unreachable
  predicates should be warned about, not rejected; a specializer would
  hit the same error. Fixed in c6dbcc1a1e14: the check reports such a
  loop only in a predicate that an entry point reaches.

**SERGHEI without friction, 2026-11-19.** Its own configuration,
`-DSERGHEI_FRICTION_MODEL=OFF`, cannot show what removing friction gains
it. All three friction models are compiled out, but `Solvers.h` still
reads their `gamma` and `hbeta`, unset. On the 2048² dam break (gfx1030)
that build ends with a NaN volume after 254 steps, against 252 steps and
1.443898750e6 m³ by default. Its 23.3 ms a step, against 47.3 ms, times
a NaN solution and means nothing. A fair comparison needs that one bug
fixed, as a patch kept beside the unmodified checkout.
(`SERGHEI_VARIANT=nofriction SERGHEI_CMAKE_FLAGS=-DSERGHEI_FRICTION_MODEL=OFF
scripts/build-serghei.sh` builds the broken variant.)

**Our other benchmarks, 2026-11-19 (compiler at c6dbcc1a1e14).** Little
to gain there:
- *swe-sparse, swe-muscl, life-sparse, life-places* are specialized by
  hand already. The tile's side is passed as its log2, so each cell's
  index is a shift or a mask. They divide by spawn parameters only once
  a tile, and test the case and kernel outside the cell loops.
- *mandel and work_stealing* divide by parameters a few times, in no
  hot inner loop.
- *The MC transport and UTS workers* get their problems by message, not
  at the spawn. Values that arrive later cannot be specialized on, and
  each message may differ.
- *Static check of the MC transport:* E1.1's place, with the run-wide
  constants that its tracking reads substituted by hand: 230 groups,
  20 isotopes, 9 reactions, and the energy table's last index.
  `gpu-registers.py --program`, gfx90a and gfx1030:

  | `place` image | gfx1030 | gfx90a |
  |---|---|---|
  | `merk_place` VGPRs, waves | 256, 4: unchanged | 256, 2: unchanged |
  | its spills, reloads | 5, 6: unchanged | 5, 11: unchanged |
  | `place.track` | identical | identical |
  | `merk_process_loop` spills | 38 to 6 | 24: unchanged |
  | code | 1.5 kB smaller | 0.4 kB smaller |

  The constants only feed index arithmetic and a bisection's bound,
  which are cheap already. The pressure is in the collision and segment
  code, which hold the kernel at 256 VGPRs. The run-wide values that
  matter are in the cross-section and mesh tables.
- *What could pay there* is the friction pattern: whole paths a run
  never takes. E1.1, one place with reflecting walls, never leaves its
  domain, never escapes and has no moving source. But mesh and problem
  data decide those, not spawn arguments. Getting them means making
  each option a spawn parameter with a guard in the source. Not tried.

So the case for spawn-time specialization rests on ports of existing
codes written the plain way, such as SERGHEI's `K / N` and its friction,
and on letting Mercury code be written plainly. It does not rest on
speeding up our own benchmarks.

**Validity and safety, for the design:**
- A spawn argument cannot change and the code is pure, so a version
  computes what the general one would for its value. That holds only
  if the runtime picks it on exact equality: floats compared by their
  bits, not IEEE `==`, so a version for 0.0 never runs for -0.0 and a
  NaN matches nothing.
- Constants can make a version worse: unrolling or scheduling can raise
  registers. (At 3 waves on the gfx90a, copy B's `merk_process_loop`
  spills 20 values, A's none, though B does strictly less work.) After code generation the compiler keeps a version only
  if, for each kernel, its occupancy is no lower, and its spills and
  stack no larger, than the general version's. Otherwise that value
  takes the general image.

### The array's size apart, alignment and `noalias` from uniqueness

Asked by the user 2026-11-19 and 2026-11-20: would an array that is two
values, its elements' pointer (allocated aligned) and its size as a
separate scalar, let LLVM optimize loops better? And what does LLVM gain
from knowing more about arrays? Tried by editing merkc's MLIR in the LLVM
dialect by hand, then compiling it with merkc's own `-O2` (`merkc -fc1
-emit-llvm -O2 -x mlir`). Reading MLIR back first needed 4b3a3937cb62.
Built at 4b3a3937cb62. The files are kept in the job's
`tmp/fatptr/`.

**Today:** the size costs nothing in a loop. A `for` loop evaluates its
bound once, so the header is read once before the loop. On the host,
`scale` (bound `array.size(A)`) and `scale_n` (bound passed in) compile
to the same vectorized loop. On the GPU (gfx90a, a GPU process), the
loop's setup function reads the header once and the bound reaches the
teams in an SGPR.

**Host, three hand edits:**

| Edit | Effect on the IR |
|---|---|
| The size as its own value | None. |
| `llvm.assume` that the elements are 256-byte aligned | Vector loads and stores `align 32`/`16` instead of `align 8`. Same instructions; aligned and unaligned loads cost the same on current x86. |
| `noalias` on `axpy`'s two arrays | The runtime overlap check and its scalar fallback are gone; the loop is unrolled to 4 vector loads a round. |

**GPU, `noalias` (gfx1030):**
- `update3.m`, shaped as SWE's update: three fields of `Next` from `Cur`
  and `D`, each field a load, an add and a store. Scope tags added by hand
  to the loads and stores of `merk_process_loop`. LLVM then issues all six
  loads of a round before the first add, against two in flight before,
  and the three stores together. Time per round, 3 × 4M doubles an
  array, 200 rounds: 0.646 and 0.647 ms before, 0.644, 0.644 and
  0.643 ms after. That is noise: the loop moves 302 MB a round, about
  470 GB/s, roughly 90% of the gfx1030's peak. Enough waves are in
  flight to hide latency.
- The SWE port: `llvm.noalias` on the 15 pointer arguments that its loop
  bodies store through, all `array_di` arrays in the source. 74 scope
  tags reach the device IR, but the assembly and the binary are
  byte-for-byte the same as without them, so nothing was timed. The
  port's loops already load everything before they store (`cell` reads a
  cell's `Cur`, `D` and `Z` before the three stores to `Next`), and each
  round ends at a barrier. There is nothing left for `noalias` to
  reorder.

**Every device array aligned (gfx1030, 2026-11-20, at 4b3a3937cb62):**
the device runtime aligns an array's elements to 256 bytes only from
4 KiB (`AllocateArrayBytes`, `runtime/array.cpp`). A variant archive with
the threshold at 0 was built outside the tree, and each benchmark that
makes small device arrays was built against both. Two rounds, taking
turns. Dense Life, front, bandwidth and SWE make only large arrays, which
are aligned already, so they were left out.

| Benchmark | Aligned from 4 KiB (today) | All aligned |
|---|---|---|
| `frees`, `array.init` of 8 / 64 / 256 words (µs a round, medians) | 1.77 / 2.09 / 2.43 | 1.71 / 2.03 / 2.44 |
| MC E1.1, 16³, 10 cycles (segments/s) | 1.851–1.870e7 | 1.865–1.866e7 |
| Sparse Life, 8192², average step | 28 µs | 28–29 µs |
| UTS T1L, K 262144 (M nodes/s, round 1 / round 2) | 1396.6 / 1397.7 | 1404.1 / 1403.2 |
| UTS T3L | 349.8 / 350.2 | 345.1 / 343.5 |
| UTS G2 | 1108.8 / 1110.9 | 1094.0 / 1094.9 |

`frees`, MC and sparse Life are the same within noise. UTS T3L and G2
lose about 1.5% in both rounds, with tight ranges: UTS makes many small
arrays, and each aligned one takes up to 248 bytes more, in memory and
in the cache. Today's threshold stays. The files are in the job's
`tmp/align/`.

The SERGHEI port, run afterwards the same way (1024², kernels 2 and 3,
two rounds), went the other way: about 1.5% faster with every array
aligned, in both rounds (valley kernel 2 1.563 and 1.568 ms a step
against 1.538 and 1.540; dam break kernel 3 2.940 and 2.939 against 2.884
and 2.882). Its arrays are all 4 KiB or more at that size, so none moved.
But the two builds' GPU assembly differs by about 16,000 lines: the
runtime's allocation path without the size test changes the code of the
whole image. So both this and UTS's loss are probably the effect of all
loops sharing one function (EXPERIMENTS.md, 2d), not alignment.

**Conclusions:**
- Splitting the size from the array buys LLVM nothing. Its other gains
  (the size's invariance stated, alignment for all sizes, views) would
  have to justify it. Its costs: arrays inside other data grow from 8 to
  16 bytes, used sizes take SGPRs (the MC `merk_place` kernel is at 106
  of them on the gfx1030), and the runtime still needs a header.
- Alignment knowledge changes only the alignment attribute on the host.
  Large device arrays are already 256-byte aligned in memory, which is
  what coalescing needs. Aligning small ones too gains nothing and costs
  UTS about 1.5%, so alignment for all sizes is no reason to split the
  size out either.
- `noalias` follows from uniqueness without changing the representation.
  An `array_di` parameter cannot be any other array its predicate gets.
  It pays on the host (no overlap check) and on GPU loops that interleave
  loads and stores when latency limits them. It does not speed up
  SERGHEI's port. **Proposed:** Lowering marks `array_di` parameters
  `noalias`. It is cheap and valid; it waits for the user.

### Others mentioned

**Recomputing arrays defined by pure functions instead of loading them.**
An array that `array.init` builds from a pure function of its index, and
that is never changed afterwards, could be recomputed where it is used.
The port's bed `Z` in the valley flood and the bowls is one: on a
memory-bound stencil, a load a cell becomes a few flops. Programs rarely
do it by hand, as the formula is then written twice, and a C++ compiler
cannot prove the array still holds the function's values. The gain is
small and the cost low, but it needs a cost check: some functions are
dearer than a load.

**Halos and overlap derived from the source, for several GPUs.** Purity
makes it legal to compute a tile's boundary cells first, send them, and
then compute its interior while the messages travel. With quiescent
tiles skipped, the halos of idle tiles need not be sent at all. Experts
write the overlap by hand; skipping idle halos is rare. On the route to
messages between GPUs of different hosts, it waits for several machines,
as The halo exchange does.

**Deferred: temporal blocking,** several steps a tile while it is in
cache or local memory, as the user asked loop transformations to wait.
Purity makes it legal trivially, and it pays on stencils with a fixed
step, such as Life or heat. It does not apply to SERGHEI's scheme, whose
step's length is a reduction over the whole world, known only after the
step before.

## Inlining across modules on the host

Asked for by the user 2026-11-21, after the SERGHEI port's solver moved
into a module of its own, `swe_solver.m`, shared by its three versions.
The design is the design document's (Optimizations, "`pragma inline`";
Modules and interface files, "Optimization section"). No step schedules
it yet; this is that piece.

**Why.** A host compile sees only its own module's bodies. In
`serghei-swe.m`, every use of the solver module is now a call: 60 call
sites, among them 30 calls of `tol12`, a constant, and 5 of `face`, which
is marked `pragma inline`, in the flux loops. The bits are the same. GPU
code is not affected: a device compile copies the other modules'
procedures from their bytecode (design document, GPU processes, "The
program's other modules"), and every function of the port's process image
kept its registers and size, on the gfx1030 and the gfx90a. So a program
pays on the host, and only there, for being split into modules, which
goes against "hand-written C is the bar": a C program would put these in
a header as `static inline`.

**What exists.**
- Within a module, `pragma inline` is LLVM's `alwaysinline`, and LLVM
  inlines small procedures on its own at -O2.
- A device compile copies what its code reaches from the other modules'
  `merk` bytecode (`CopyDeviceLibrary`, `-device-module-dir`), before the
  specializer and lowering. The driver writes that bytecode when it is
  given several sources in one run.
- There are no interface files yet. The module loader reads an imported
  module's interface section from its source, so an importer has the
  declarations but not the bodies.

**The plan, in two steps.**
1. **Copy on the host as on the device.** When one run compiles several
   sources, the driver writes each module's bytecode for the host as it
   does for each GPU. Each host compile then copies from the other modules
   the bodies of the procedures it calls that the design says travel:
   - those marked `pragma inline`;
   - polymorphic ones, and ones with higher-order arguments, for the
     specializer;
   - small ones, such as `g = 9.81`.

   A copy is the module's code for the inliner only. The symbol stays the
   defining module's, so a copy is LLVM's `available_externally`, or it is
   internal if that does not work for `tailcc` and `musttail` calls (to
   find out). Copied before `SpecializeKnownClosures`, a body reaches the
   specializer as it does in its own module. This serves every program
   built in one run, which is every benchmark and test.
2. **Bodies in interface files.** Once interface files exist, their
   optimization section carries the same bodies, so that separate `-c`
   compiles and a library without its source get them too. The choice of
   bodies and where they are copied in stay the same; only the bodies'
   source changes from the bytecode to the interface file.

**Rejected:** LTO on the host. It would inline everything everywhere, but
only in LLVM, after the specializer: a closure or dictionary is by then
loads and an indirect call (design document, `pragma inline`, rejected
alternatives). It also makes each link a whole-program compile.

**To decide.**
- What "small" is: a size in the semantic form's goals, or LLVM's own
  choice on a copy whose body is given to it, `pragma inline` aside.
- Whether `-O0` copies anything. The design says `pragma inline` holds at
  every level, so `-O0` copies the marked bodies at least.
- Each source compiled on its own (`-c`) has no bytecode to copy from
  until step 2. It keeps the call there, where a GPU process's device
  compile reports an error, since the device cannot call across images.

**Tests.**
- A CodeGen test of two modules: an importer's host IR keeps no call to
  the other module's `pragma inline` procedure, its constant or its small
  function, and keeps one to a large unmarked procedure. It runs, with
  OUTPUT checks from mmc.
- A polymorphic procedure, and one with a higher-order argument, from
  another module, cloned for the importer's types and closure.
- The design document's comparison: the same program in one module and
  in two, the same host code. The SERGHEI port in host mode is one such
  pair, against `serghei-swe.m` before the split (64eee93 in
  merkurius-serghei-swe).

## Register pressure in GPU processes

Decided by the user 2026-11-18, after `benchmarks/swe-muscl`: Mercury
needs to be 1.5 to 2 times faster on gfx90a, where full-rate doubles leave
the kernels' overheads exposed (on gfx1030 Mercury's `step` is within 1%
of HIP's, and on gfx90a first order was 1.6 times HIP). The user: "I think
we're going to need some comprehensive approach to dealing with register
pressure. The whack-a-mole approach seems to come up short every time."

**What gfx90a builds of `swe-muscl.m` show** (static, 2026-11-18, no runs):
- `merk_place` takes 254 VGPRs and 36 AGPRs, so 1 wave a SIMD. HIP's
  `step` takes 128 VGPRs with 292 bytes of spills: 4 waves.
- Every `parallel do` body is inlined into `merk_team_loop` and every
  distribute body into `merk_process_loop`. A persistent kernel's
  registers are the most any of its paths needs, so the heaviest body sets
  them for all, and cold runtime code shares its allocation.
- Nothing sets a budget: `merk_place` says only a flat work-group size of
  256, one wave a SIMD in wave64, so the backend may use 512 registers a
  lane.
- AGPRs: `"amdgpu-agpr-alloc"="0"` is a minimum, not a limit, so even with
  it on every function the backend parks values in AGPRs, which share
  gfx90a's register file. `"0,0"` forbids them. Separately, the AMDGPU
  attributor does not look through `llvm.amdgcn.call.whole.wave` (no
  `nocallback`), so `merk_place` and everything between it and
  `wave_copy`/`wave_fill` get no AGPR attribute at all; an upstream bug,
  harmless while `"0"` is no limit.
- With AGPRs forbidden and waves per EU set on every function: 2 waves at
  254 VGPRs, 3 at 168, 4 at 128, 5 at 96. Spills and reloads in
  `merk_team_loop` and `merk_process_loop` grow from 148 and 214 to 522
  and 553 at 4 waves. Which side wins is to be timed on gfx90a.
- Suspected, not verified: Mercury's 64-bit `int` doubles every index's
  registers, and team-uniform values that reach bodies through an
  environment LLVM cannot prove uniform live in VGPRs, where HIP's kernel
  arguments sit in SGPRs.

**First numbers from the script** (2026-11-18, static), the most a lane
needs and the waves a SIMD:

| `swe-muscl` `step` | gfx90a VGPR/AGPR | waves | gfx1030 VGPR | waves |
|---|---:|---:|---:|---:|
| Mercury `merk_place` | 254 / 36 | 1 | 253 | 4 |
| HIP `step` | 128 / 0 | 4 | 128 | 8 |
| C (OpenMP) `step` | 210 / 0 | 2 | | |

**Corrected 2026-11-18 (step 3's first look).** Two of these numbers
misled:
- HIP's 128 is a cap, not its need. With no `__launch_bounds__`, HIP
  assumes blocks of 1024 threads, which allows 128 VGPRs, and spills 133
  and reloads 145 times to fit. With `__launch_bounds__(256)`, as
  Mercury's teams, its `step` takes 188 on gfx90a (200 on gfx1030), with
  no spills.
- `gpu-registers.py` counted the callee-saved VGPRs that a function, not
  a kernel, saves on entry as spills. `merk_team_loop`'s "46/90" were all
  saves, once a call. It now counts them apart, as Saved.

What `step`'s body needs, alone in `merk_team_loop` (`llc` with the other
bodies cut out, the scheduler's register pressure):

| `step`, gfx90a | Peak pressure | VGPRs given | In-loop spills at 4 waves |
|---|---:|---:|---:|
| Mercury | 206 | 248 | 418 |
| HIP, `__launch_bounds__(256)` | 195, 182 after rematerializing | 188 | 278 |

- Uncapped, Mercury's body has no spills. 248 rather than 206 is the
  calling convention: the allocator keeps to the registers a callee need
  not save, which are spread up to v255, so the count is the highest
  used, not the most live. At 2 waves, gfx90a's default, it makes no
  difference.
- Mercury's demand is 6 to 13% above HIP's. HIP's arithmetic is the
  same within 10% (fmul 339 against 327, fdiv 73 against 65).
- Under a cap Mercury spills 1.5 times what HIP does. Passing the team
  loop's team-uniform arguments in SGPRs (`inreg` on the definition)
  takes the 418 to 382, but adds 24 spills uncapped. Not kept.
- So the gap to HIP is not the program's demand. It is what a persistent
  kernel costs: a function's calling convention, and one allocation
  for all bodies.

**The plan, in order:**
1. *Measure.* Done 2026-11-18. `utils/gpu/gpu-registers.py`: for a program and one or more
   GPUs, each image's kernels and functions with their VGPRs, AGPRs,
   SGPRs, scratch, spills and occupancy, from the backend's
   kernel-resource-usage remarks, beside a HIP file's for comparison. Then
   lit checks that pin the benchmarks' occupancy, so that a regression
   fails a test, not a run: `test/Benchmarks/swe-muscl-registers.test`,
   by the report's table through `%gpu-registers`, without a GPU.
2. *Budget.* `"amdgpu-waves-per-eu"` on the process image's kernel, which
   the attributor carries to every function it calls, with AGPRs then
   limited by the attribute of step 5; an occupancy target with a default
   a GPU and a flag. Timed on gfx90a against HIP.
   *Done 2026-11-18; timed on gfx90a 2026-11-20.* merkc makes
   `merk_place` (`MLIRGenProcesses.cpp`, `GeneratePlaceKernel`) instead of
   the start object, with the waves of `-fgpu-process-waves=`. The driver
   gives the GPU's default, as Clang's driver gives a GPU's defaults to
   `-cc1` (`tools/merkc/driver.cpp`, `defaultProcessWaves`): 2 on gfx90a,
   none elsewhere.
   - Static on gfx90a for swe-muscl: 2 waves keep 254 VGPRs and drop the
     36 AGPRs, so occupancy doubles. `merk_team_loop` spills 74/74
     against 46/90. 3 and 4 waves give 168 and 128 VGPRs, with spills 2–3
     times as many.
   - Timed on the gfx1030 (design document, Measurements, Shallow water,
     second order): caps of 6 and 8 waves make `step` slower and
     `step_faces` faster at 8.
   - So spills can cost more than occupancy gains, and the default stays
     at the cap that adds none.
   - Timed on gfx90a (EXPERIMENTS.md, 3): 2 waves is best for both of
     swe-muscl's kernels, by 19 to 88%, so the default stays 2.
3. *Less demand.* Team-uniform values where LLVM sees them uniform (SGPRs);
   32-bit index arithmetic where ranges allow; cold runtime paths kept out
   of line from hot loops. *Looked at 2026-11-18* (above): demand is
   within 13% of HIP's, and `inreg` arguments save 9% of spills under a
   cap. Small gains, so step 4 matters more than thought.
4. *Structure,* if 1 to 3 fall short: team workers a kernel of their own
   with their own budget, apart from the process lane's control code.
   *Measured first, 2026-11-18:* `step`'s body alone, all through the same
   `llc` for gfx90a. VGPRs uncapped; spills and reloads in the body at 3
   and 4 waves (callee-saved saves not counted):

   | `step` body | VGPRs | 3 waves | 4 waves |
   |---|---:|---:|---:|
   | `merk_team_loop` now | 248 | 138 | 418 |
   | its arguments in SGPRs (`inreg`) | 248 | | 382 |
   | no callee-saved registers | 212 | 98 | 402 |
   | both | 201 | 98 | 372 |
   | as a kernel | 201 | 96 | 370 |
   | HIP's `step` (64-bit indices) | 203 | 177 | 349 |

   - So Mercury's body needs what HIP's does. Its extra registers are all
     the function's calling convention: callee-saved registers the
     allocator steps around, and team-uniform arguments in VGPRs.
   - HIP's 188 with the full clang compile against 203 through `llc` is
     a difference of tools, not of code.
   - A kernel of its own isn't needed for this. Two attributes on
     `merk_team_loop` (and `merk_process_loop`) give the same: `inreg` on
     its team-uniform parameters, and no callee-saved registers. LLVM has
     `"no_callee_saved_registers"` for X86 only. A prototype for AMDGPU
     (the callee's save list and the call's mask) gave the rows above.
   - 32-bit indices are apart from this: HIP's `step` with them takes 168
     VGPRs, from 188, and 3 waves on gfx90a (2 on 64-bit), no spills.

   *No callee-saved registers, 2026-11-18,* behind
   `-fgpu-process-no-callee-saved`, and `-fgpu-process-callee-saved` to
   keep them; the default on gfx90a since 2026-11-20, given by the driver
   (`defaultProcessNoCalleeSaved`):
   - **AMDGPU honours `"no_callee_saved_registers"`** (`SIRegisterInfo`,
     both instruction selectors). Such a function keeps only its return
     address and the stack's pointers, s30-s34. An ordinary function does
     not tail call one, since it would have to keep its own registers
     after.
   - **The whole chain needs it.** An ordinary caller of such a function
     saves all its own callee-saved registers, about 380 on gfx90a. So the
     AMDGPU attributor gives it, from a kernel that has it, to each local
     function that only functions with it call
     (`propagateNoCalleeSavedRegisters`). merkc puts it on `merk_place`.
   - **IPRA reported a callee's frame pointer as clobbered.** A function
     that only tail calls one with a frame saved its own s33. Without a
     lane of a VGPR to put it in, that crashed in frame lowering. Fixed in
     `SIFrameLowering::getCalleeSaves`: the return address, the stack
     pointer, and the frame and base pointers if the function has them,
     count as kept. The fix had two bugs of its own, both found by GPU
     tests:
     - Super-registers such as s[28:31] counted as kept as well
       (process-bulk faulted).
     - So did s33 and s34 without a frame, where they are ordinary
       registers that `amdgpu_gfx_whole_wave` does not keep (life-sparse
       hung).
   - **Static, swe-muscl on gfx90a:**
     - `merk_team_loop` gains a little: at 3 waves 77/73 spills and
       reloads, from 81/75 and 64 saved registers.
     - `merk_process_loop` loses: 295/562 from 266/424 and 21 saved, and
       `merk_process_swe` likewise. Each of their calls of a heavy runtime
       function, such as a copy or `merk_array_new`, now clobbers nearly
       every register, so they spill around it.
     - The `step`-only measurement above doesn't carry over to the image,
       since `merk_team_loop` holds every loop body and its heaviest
       decides.
   - **Timed on the gfx1030** (design doc, Measurements, "Shallow water,
     second order"): `step_faces` 3% faster uncapped, `step` under 1%,
     nothing at 8 waves. The gfx90a timing is still to do.

   *`inreg`, 2026-11-18:* merkc gives it to the team-uniform parameters of
   `merk_team_loop` and `merk_process_loop`, all but the thread's start and
   its partial results (`Lowering.cpp`, `MarkTeamUniformParameters`). The
   runtime's calls take it from the definition.
   - **An AMDGPU bug on the way:** at -O0 the waterfall loop around a call
     with a divergent `inreg` argument read a copy of it before the copy
     was made (machine verifier: defs don't dominate uses). The copy is now
     hoisted out of the call sequence (`SIInstrInfo.cpp`,
     `hoistScalarOpDefs`). A value that differs between lanes is always
     safe this way: the call runs once for each distinct value.
   - **Static, swe-muscl on gfx90a** (spills/reloads, saved):

     | Function | Waves | Before | `inreg` | Also no callee-saved |
     |---|---:|---:|---:|---:|
     | `merk_team_loop` | 3 | 81/75, 64 | 65/63, 64 | 61/61, 0 |
     | `merk_team_loop` | 4 | 199/227, 48 | 189/253, 48 | 189/255, 2 |
     | `merk_process_loop` | 3 | 266/424, 21 | 265/444, 17 | 299/519, 0 |

     Uncapped, nothing changes with it alone (248 VGPRs); with no
     callee-saved registers `merk_team_loop` takes 210, from 216. No
     variant reaches gfx90a's third wave (168) without a cap.
   - **Timed on the gfx1030:** no change, uncapped or at 8 waves (design
     doc, Measurements, "Shallow water, second order").
   - **Still open in step 4:**
     - Keeping callee-saved registers in the runtime's heavy, cold
       functions, so that the process side doesn't lose.
     - ~~Whether to make no callee-saved registers the default, after the
       gfx90a timing.~~ Done 2026-11-20, on gfx90a only: swe-muscl's kernels
       24 and 29% faster, the SERGHEI port's tiled kernels 3 to 10%, and
       nothing measured slower (EXPERIMENTS.md, 3h and 4). gfx1030 keeps
       them, where they changed nothing.
5. The attributor bug. *Fixed 2026-11-18* (`AMDGPUAttributor.cpp`,
   `test/CodeGen/AMDGPU/amdgpu-attributor-call-whole-wave.ll`), and on the
   critical path after all: under a wave cap a function with
   `"amdgpu-agpr-alloc"="0"` gets no AGPRs (`getMaxNumVectorRegs`), but one
   with no attribute keeps half the budget for them. So the cap of step 2
   needs every function to have it, with no `"0,0"` forced by merkc (an
   `llc` run of the image's IR with a cap of 4 waves and `"0"` on every
   function: 128 VGPRs, no AGPRs, 4 waves). The whole-wave call had also
   cost the chain every `amdgpu-no-*` implicit argument. It now counts as a
   call of its callee for AGPRs and LDS DMA, and as whole-wave mode with no
   implicit arguments otherwise, since a whole-wave callee is passed none.
   An upstream candidate.

## From the gfx90a runs (2026-11-20)

What the runs of `experiments.txt` on r11 leave to do, in the order
proposed. The measurements are in EXPERIMENTS.md, by item. Done from them
already: flat records passed to process loops a word per field (2d,
f08750271e46), inline peer sends released at the device's scope (H2,
46ec1d0c8074), and no callee-saved registers as gfx90a's default, chosen in
the driver (3h and 4, 37fadfa451a3). Nothing below is decided; each waits
for the user.

1. **A team keeps its group-private fallback block** (3b, 3c). A
   group-private array that doesn't fit in the team's share of LDS goes to
   the GPU's malloc and free in every iteration (`GroupAllocate`,
   runtime/device/device.cpp). At 2 waves the share is 31,232 bytes, so
   swe-muscl's `Faces0` (33,800 B) and the SERGHEI port's kernel 2 faces
   (101 KB with tiles of 32) fall back in every tile: 28 µs of a 268 µs
   tile. Keeping the block from one iteration to the next, while it is big
   enough, removes the malloc. Cheap.
2. **Fix 2: a team's first-wave cells from a region reset each iteration**
   (2c, 2d). A cell that a team's first wave makes in a distribute body
   still goes to the GPU's malloc through `NewBlock`, onto one shared list
   by compare-and-swap, and is never freed before the process ends. Fix 1
   took the case that was found (a captured record) off that path, but not
   a cell really made in the body, or a record too large for the loop's
   words. A bump region of the team's own, reset each iteration as
   group-private arrays are, would make them cheap and stop the growth.
3. **Each loop's code apart** (2d, and the alignment experiment above).
   Every loop body of a module is inlined into one `merk_process_loop`, and
   each team loop into one `merk_team_loop`, so a change to one loop moves
   another's speed by up to 10%, and a kernel's registers are its heaviest
   loop's. Keeping each loop's rounds out of the shared switch would make
   measurements trustworthy and let each loop have its own registers. A
   design change, the largest of these.
4. **Giving up occupancy for LDS** (3b). When a module's group-private
   arrays need more than the occupancy-preserving share, the runtime could
   size dynamic LDS for them, as HIP's launch does. At 1 wave swe-muscl's
   `step_faces` keeps its arrays in LDS, but `step` loses 20%, so it is a
   choice per kernel, and 3 makes it one per loop.
5. **swe-muscl's `step_faces` against HIP's** (3c to 3h). After 4745adb and
   2b5a81e it is 0.394 ms a step against HIP's 0.252, 1.56 times. Left: the
   fallback (1), about 2 µs a team loop, and `x_diffs` as a team loop of its
   own where HIP keeps the differences in registers.
6. **Revisit faces-once** (Each shared call once a tile, above) after 1 to
   5.
7. **An index add that LLVM splits into a pointer per plane** (2026-11-21).
   The SERGHEI port's flux loops read a cell's three planes through a
   helper, `cell_at(Cur, Z, NN, K + 1)`, whose reads are
   `Cur ^ unsafe_elem(NN + (K + 1))`. `K + 1` is shared, so the outer add
   has one use, and InstCombine rewrites the GEP of a single-use add into
   two GEPs (`InstructionCombining.cpp`, "Try to replace ADD + GEP with GEP
   + GEP"). LICM then hoists `Cur + 8 NN` and `Cur + 16 NN`, and the same
   for D, out of the loop. Written out, `NN + K + 1` is `(NN + K) + 1`, and
   the neighbours share `NN + K`. Every other instruction is the same, yet
   the flux loop needs 232 VGPRs on the gfx1030 against 151 (130 against
   99 on gfx90a). The port now writes the helper as `cell_at(..., K, D)`,
   reading `NN + K + D`, and its code is the scalar code's to the register.
   Left to find: why loop-invariant base pointers, which are uniform, cost
   so many VGPRs in process code, rather than SGPRs. Until then, a natural
   way of writing an index can cost a GPU process a third of its registers.
   Running LLVM's always-inliner before the pipeline does not help: the
   split is in the caller, after inlining.

Waiting on decisions or runs:
- **ca8b002** (`inreg` for the loops' team-uniform parameters): by the
  list's rule it goes, since 2 waves beat 3 and 4 (EXPERIMENTS.md, 3). The
  user waits for a run of swe-muscl at 2 waves without callee-saved
  registers, with and without it.
- **Still to run on r11:** the MC gate E0.3 (`experiments.txt`, 7; 8
  dies, when r11 is quiet) and the spawn-time specialization copies (8,
  merkurius-serghei-swe `spec/`).
- **SERGHEI's default build stalls on the valley flood** at 2048² on the
  gfx90a: its time step goes to 0 at 470 s (EXPERIMENTS.md, 2). The no-FMA
  build finishes. Possibly worth reporting upstream.

### Upstream candidates

Changes to LLVM that are ours and could go upstream, each with its tests.
None is submitted yet.
- **AMDGPU's `"no_callee_saved_registers"`** (4745adb2328b), with IPRA's
  frame registers (51f98dc49257) and the attributor's propagation of the
  attribute.
- **`inreg` operands out of the waterfall loop** (440bb8c828f1).
- **The attributor's whole-wave calls** (step 5 of Register pressure in GPU
  processes, above).
- **Record phis split into their fields** (2026-11-21,
  `lib/CodeGen/RecordPhis.cpp`, `ScalarizeRecordPhisPass`). LLVM keeps a
  phi or select of a struct of scalars whole. On a GPU the inliner makes
  them wherever a procedure that returns a struct has several ends. Every
  field then stays live, read or not, and no pass sees a field's value
  through it. The SERGHEI port with vec3 records had 31 such phis and 2
  selects. What LLVM has:
  - InstCombine's `foldPHIArgInsertValueInstructionIntoPHI`, which needs
    every incoming value to be a one-use `insertvalue` of the same index.
    So it does nothing for a constant (`zeroinitializer`) or a phi passed
    through, the port's cases.
  - Scalarizer's φs and selects, which are for vectors and structs of
    matching vectors only.
  - AMDGPU CodeGenPrepare's splitting of large vector φs, for the same
    reason as ours.

  The way in is probably to widen InstCombine's fold to constants and
  phis, or to give Scalarizer structs of scalars; the pass is that, done
  whole. LLVM's frontend advice (`docs/Frontend/PerformanceTips.md`) is to
  make no aggregate values at all, which a struct return makes impossible.
  *Before proposing it:* measure it beyond Merkurius, for upstream will ask
  whether other frontends gain:
  - Clang and Flang code at -O2/-O3 for x86 and AMDGPU, with an `opt`
    build of the pass, counting aggregate phis left after the pipeline
    (llvm-test-suite, SPEC if we have it, and HIP codes that return small
    structs, such as complex numbers or `float3` helpers).
  - Rust, Swift and Julia return small structs by value more than C does,
    so they may have more.
  - Expectation: less on CPUs. x86's ABI returns records of more than 16
    bytes in memory, which SROA splits already, and CPUs have fewer
    registers to lose. A GPU returns larger structs in registers.

## A pipeline of processes

Proposed by the user 2026-11-13, after the shallow water showcase: "a
streaming example like a pipeline of processes, with maybe some feedback
... Is this something that might be faster, or are we simply going to run
into the same thing?" A pipeline has no global step: each stage waits only
for its input, and with frames in flight a message's latency is hidden
behind the frames behind it, so what decides it is a stage's work a frame
against a message's cost. The user chose a microbenchmark first.

**Done 2026-11-13:** `benchmarks/pipeline` (`pipeline.m`, `pipeline.hip`,
`sweep.sh`), `test/Benchmarks/pipeline.test` and `pipeline-gpu.test`.
Results in the design document, Measurements, "A pipeline of GPU
processes": on one GPU the pipeline loses to one process by 2 to 26 times,
as a message between GPU processes goes through the host, copied by one
lane at each end, about 200 MB/s; one process loses to HIP by up to 31
times at little work, from `array.init`'s one-lane fills. Building it found
and fixed two bugs, each its own commit: foreign C in GPU processes
compiled with OpenMP's globalization (fe89f6ebbf0f), and words of scalars'
bits taken as collector roots (80a26a741615).

*Open:*
- A send within a GPU into a queue in its memory, and a unique array that
  moves by its pointer (Processes as teams, and messages within a GPU;
  GPU processes without `omp target`, steps 5c and 5d). This is what a
  pipeline on one GPU needs.
- `array.init` in a GPU process fills from its one lane (Open after f4, in
  the demo's section): 2.9 ms for 8 MiB.
- Copying a message's block from one lane, 32 loads in flight: the whole
  wave, or the worker teams, for a large block.
- ~~A GPU process kind takes no records as arguments~~: done 2026-12-06, a
  kind takes records, tuples and enumerations (design document, "The
  library"); `pipeline.m` still passes its four settings as integers, until
  the programs are simplified.
- At the host, feedback with 2 frames in flight made a frame of 1000 words
  2.4 ms against 0.43 without, and 0.27 in one process: a wake-up of a
  waiting receive, to look into.
- With one process and much work, the GPU process is 1.2 times HIP: its
  loop of rounds, to compare instruction by instruction.

## Messages between GPU processes on one GPU

Started 2026-11-13, after the pipeline benchmark (A pipeline of processes),
as the first step of the peer-store backend (One message transport, with
backends, backend 3), with sender and receiver on the same GPU, so that it
can be built and tested here. It is steps 5c and 5d of GPU processes
without `omp target` for this case only: the host's sends, and those of
other GPUs and nodes, still go through the host.

**Decided with the user 2026-11-13:** shared arrays wait. The pipeline needs
a frame handed from one process to the next, not read by many; within a
GPU a message's blocks can move from the sender's list to the receiver's,
as every process of a GPU allocates from that GPU's heap.

**Design.**
- *A queue for each slot of the kernel.* A GPU process has one mailbox,
  made at its spawn, and runs in a slot of its module's kernel (place.h).
  The host allocates a queue for each slot in the device's memory with the
  kernel's table, before the launch, and each wave makes its own queue
  empty before its team counts itself started, so no sender sees one
  unmade, and no host write meets a stale line of the device's cache
  (design document, "The device's communication, as built").
- *An incarnation for each slot.* The host counts the processes it starts
  in each slot and writes the count into the slot before setting it
  running; the process's wave stores it in its queue as it starts. A
  sender that knows the incarnation it wants tells a receiver not started
  yet (an older one in the queue: it waits) from one that has ended (a
  newer one, or the queue closed: the message goes, as to a closed
  mailbox).
- *The route, asked once.* A GPU process's first send to a handle asks the
  host (rpcRoute) whether the handle is the mailbox of a process of the
  same kernel, and if so for its queue and incarnation; it keeps the answer
  in its arena, as it keeps the rings it reads. The mailbox has its queue
  from its spawn, before its handle exists, so a sender never sends to it
  first through the host and then directly, and its messages stay in
  order.
- *The queue* is the team mailboxes' ring (Processes as teams, step 2): a
  position from an atomic add on the tail, a slot's sequence as in
  Vyukov's bounded queue, and a send that never waits, spilling to a list
  for the slot when the slot is full. Spills come from the GPU's heap, so
  the receiver frees them.
- *Senders in flight.* A sender counts itself into the queue, checks the
  incarnation and that the queue is open, sends, and counts itself out.
  The incarnation and openness are one word, `state` (*fixed 2026-11-15*,
  below). A
  process that ends closes its queue, waits until no sender is in flight,
  and frees what the queue still holds, before it tells the host: the
  queue's memory lives as long as the kernel, so a sender never touches
  freed memory.
- *Messages.* A word is the slot's message. An array or a term is copied
  into a group of blocks that no process holds, from the GPU's heap, and
  the slot holds the array, or a block whose first word is the term; the
  receiver puts the group on its list, as its own (Memory that a GPU
  process gives back). The copy is one lane's, for now, in the device's
  memory rather than across PCIe.
- *Two sources.* The receiver looks at its queue at every poll, and at its
  ring from the host, which the host and other places' senders fill, every
  eighth, about every 8 µs as before; when both have a message they take
  turns. Messages from one sender keep their order, as each sender uses one
  route; between senders there is no order to keep.
- *A mailbox closed by another process.* Anyone with the handle may close
  it. A receive from it is then an error, at the host and, since a fix made
  while building this, on the GPU too: the host sets the ring's tail to
  `kRingClosed`, which the device sees at its next look at the ring.

*Steps,* each a commit:
1. The queue, the route and direct sends of words, arrays and terms, with
   tests of two and three processes on one GPU, ordering from one sender,
   both sources at once, a full ring, and a receiver that ends while
   others send. The pipeline benchmark measured again. Done 2026-11-13:
   the pipeline 1.7 to 7 times faster (design document, Measurements, A
   pipeline of GPU processes, With the queue in the GPU's memory) (place.h, `ProcessQueue`; device/device.cpp, "Messages between the
   processes of a kernel"; gpu-processes.cpp, `PlaceRoute`;
   `test/CodeGen/process-direct.m` and its `-gpu.test`). As built, beside
   the design above:
   - *The route has a lock of its own.* The plugin's RPC server answers
     rpcRoute while holding its lock, and a spawn held the processes' lock
     while loading an image, which takes the server's: the first version
     deadlocked so (process-places' "other"). The same deadlock was there
     before, between rpcProcessEnded and a load, and was fixed first, as a
     commit of its own: images now load under a lock of their own.
   - *A receive from a closed mailbox* on the GPU timed out, where the host
     reports an error; fixed first too, as a commit of its own
     (`process-closed-receive.m`).
   - *Counted for tests.* With MERK_CHECK_DEVICE_MEMORY the kernel counts
     its messages' blocks that no process holds, and the spills, in its
     table, and the program's end reports how many are left: a leak left in
     on purpose showed 900.
   - *Receiving* polls the queue about every microsecond (`s_sleep 16`), and
     the host's ring every eighth poll, as before.
2. Moving at the last use: a send that is an array's last use (Frees.cpp)
   moves its blocks instead of copying them. Built 2026-11-13. As built:
   - *A move is plain in the MLIR* (decided with the user): the send's
     `merk.foreign_call` has a `moves` unit attribute, which only a send of
     an array or a term may have (the verifier), and lowering calls the
     send's `_moving` function. A send followed by a `merk.free` could not
     say it: once the block is the receiver's, a free after the send would
     free what the receiver holds, and only the send knows the route.
   - *Where FreeAtLastUse sets it:* at a send that is its class's last use,
     when every array of the class freed there, by its own value or through
     a cell, is one that the message holds by its construction. Those
     arrays' frees go; the cells' stay, as cells are still copied. In any
     other case the send copies, as before (`frees.mlir`, `sendsOther`).
   - *At run time* an array that is a block of its own, on the sender's
     list, leaves the list and joins the message's group (`Movable`,
     `Detach`, `MovingMemory`, the copy's `Move` hook in copy.h); any other
     array is copied, and the compiler never drops such an array's free.
     Through the host, the array is copied and then freed. The receiver
     needs nothing new: it frees the message's group, as it did a copy.
   - *A bug found first,* fixed as its own commit: an array sent as the
     whole message was never freed, as the pass took its pointer's cast for
     an escape (`process-send-array-free.m`).
   - Measured (design document, Measurements, A pipeline of GPU processes,
     With arrays moved at their last use): the pipeline now beats one
     process by up to 2.3 times at small and middling work, and is within
     6% of it at much; against HIP, 1.2 to 1.7 times, but 3 to 13 times at
     little work, where `array.init`'s one-lane fills are left (step 3).
3. Copies by the wave's lanes or the worker teams, for a send that is not
   the last use, and the same for `array.init`. Built 2026-11-13, by the
   worker teams. As built:
   - *A loop of the runtime's own.* A process with worker teams has them
     fill or copy from a size the host chooses for the GPU (gpu-processes.cpp,
     `BulkBytes`; device/device.cpp, `Bulk`), 64 KiB, or 2 KiB on gfx9,
     where a lane fills about 16 ns a word and reads host memory a round
     trip a word, so that from about 200 words the workers' barrier costs
     less (2026-11-14, gfx90a: a fill of 4096 words 71 µs before, 14 µs
     after); `MERK_GPU_BULK_BYTES` replaces it. Its lane
     puts what to do in the control block under a loop number no compiled
     loop has, and crosses the workers' barrier twice, as for a loop. The
     barrier's fences are at system scope, so copies to and from host
     memory go the same way.
   - *What uses it:* `array.init`, `fill` and resize's fills of elements
     that start on a word, the whole words of 1, 2 and 4 byte elements
     (array.cpp, `Fill`, `Repeated`); `array.copy` and resize's copies
     (`CopyBytes`); and every message copy, which goes through copy.h's
     `CopyWords`: a send that copies, to a queue or to the host, and a
     receive from the host. A process without worker teams, a worker
     team's own code and a target region keep the lane's loop.
   - *The wave's lanes* are not used: the process runs on one lane, and
     the others can join it only through a whole-wave call, which AMDGPU
     does not yet allow in a compute kernel (the paused option 2).
   - *Tested* by `process-bulk.m`, every width and a fill that starts
     within a word; breaking the workers' loop on purpose changed every
     large array's sum, so each case goes through them.
   - Measured (design document, Measurements, A pipeline of GPU processes,
     With worker teams filling and copying): one process up to 19 times
     faster, now 1.05 to 1.15 times HIP from 2^16 words at 256 rounds and
     more; the pipeline up to 5.4 times faster, but 1.04 to 1.5 times one process
     from 2^16 words up, not yet explained (each stage fills on a third
     of the teams, which is likely a part).
4. Fewer costs of an array through the host, 2026-11-14 on gfx90a, where
   the array-messages benchmark found a GPU's arrays moving at 100 to 170
   MB/s, against 1.2 to 10 GB/s on gfx1030 (benchmarks/array-messages,
   "On gfx90a"). As built:
   - *Why so slow:* the process's one lane copies the array between the
     device's memory and host memory (copy.h, `CopyWords`, 32 loads in
     flight), and on gfx90a each load from host memory is uncached, about
     1.4 µs. A HIP probe: one lane 180 to 220 MB/s, one wave 400 to 860,
     1024 lanes 6.5 to 9.8 GB/s, the copy engine 5 to 24 GB/s.
   - *Deeper batches, not taken:* 48 or 60 loads in flight raised one lane
     to 250 to 430 MB/s, but the runtime is one bitcode for every AMD GPU,
     so the batch cannot be chosen by the GPU, and at 48 gfx1030's
     mandel-places rose from 108 to 200 VGPRs, fewer of its teams running
     at once. A one-line change in copy.h, `kBatch`.
   - *Pinned chunks kept* (offload.cpp, `NewPinnedChunk`): allocating host
     memory that the device reaches cost about 85 µs from 8 KiB, which the
     offload plugin's memory manager does not keep, so a send of 1024 words
     took 137 µs against 50 at 512. Freed chunks are now kept for their
     device by size, powers of two, up to 64 MiB a device: 52 µs.
   - *A send by the copy engine* (`rpcDmaBytes`, `rpcSendArrayFromDevice`):
     from 8 KiB, the device's lane does a release at system scope, which on
     gfx9 writes back the L2's lines of the device's memory (`buffer_wbl2`),
     and gives the host the array's address; the host copies it out with
     `olMemcpy` and sends it. The host chooses by the lanes of the device's
     waves, which the device gives: 64, gfx9's, from 8 KiB, else never, as
     gfx10's release does not write back its L2 (Arrays of scalars,
     "Rejected"); `MERK_GPU_DMA_BYTES` replaces it. The host copies at most
     512 KiB at a time: from 1 MiB the AMDGPU plugin copies into host memory
     that it did not pin by `hsa_amd_memory_lock`, and that copy waited, for
     a minute in the benchmark, until another process's kernel on the same
     GPU ended. Not found why.
   - *A receive by the copy engine* (`rpcTakeArrayInto`): from the same
     size, the device makes the array in its arena, of the size its ring
     gave, and gives the host its address; the host copies the message
     into it with `olMemcpy`, 512 KiB at a time, and answers, and the
     device makes an acquire at system scope. A gfx90a acquire invalidates
     no L2 lines of the device's own memory (AMDGPUUsage, Memory Model
     GFX90A), so a probe (2026-11-14, HIP) checked first that the copy
     engine's writes reach a running kernel: a kernel held a buffer of VRAM
     in its L2, by reading it or writing it back, the copy engine
     overwrote it, and after an acquire at system scope, or one at device
     scope, which invalidates only the L1, no word of 4 KiB to 8 MiB was
     stale in 200 rounds; without an acquire the L1 served stale words.
     gfx1030 read stale cells after such a copy (design document, Arrays
     of scalars, "Rejected"), and keeps the lane's copy. Tested by
     `omp-target-receive-arrays-reused.m`: forty regions take arrays of 8
     to 512 KiB into arena memory that the regions before them wrote, every
     element checked.
   - *Measured* (benchmarks/array-messages, "On gfx90a"): a send from the
     GPU within a node 2.4 to 3.8 GB/s from 2^16 words, from 130 to 170
     MB/s, and a receive 3.1 to 7.0 GB/s, from about 115; between nodes
     1.4 to 2.4 GB/s each way, about the CPU's; between two GPU regions on
     the one GPU 0.8 to 1.9 GB/s from 2^16 words, from 66 to 88 MB/s.
   - *Open:* below 8 KiB, and on gfx1030 at every size, the lane copies,
     until messages travel as their bytes and a wave's lanes copy them
     (GPU processes without omp target, step 5, "Flat records"). Between
     GPU regions the host's encoding and TCP are now the limit, as between
     a GPU and a CPU.

## Topology: GPUs, NUMA domains and NICs within a node

Proposed 2026-11-09; nothing is built, and it is not agreed. Real numbers wait for
a machine with several GPUs, as the halo exchange does; the model, routing and
placement can be developed before (Developing without the machines).

**Why.** Inside a node, the route between two GPUs, or from a GPU to the network,
decides the bandwidth, and the fast route is often not through the CPU. Today a
GPU's messages go through host memory and a socket, whatever the machine.

**Two machines as examples.**

- **Supermicro AS-4124GQ-TNMI** (user's manual, 1.7 System Architecture, figure
  1-8, 4U):
  - Two CPU sockets, with three xGMI links between them.
  - Four MI250 OAM cards, each two GCDs, each GCD shown as 100 CUs.
  - Between the cards, xGMI links every card to every other: a square and both
    diagonals. Within a card, the two GCDs are linked.
  - Each card has x32 lanes to its own PCIe switch, which has x16 to a CPU (two
    switches on each socket), x32 to two NICs, and NVMe drives.
  - Not shown: which GCD of a card carries the PCIe link, and the xGMI bandwidths.
- **Frontier or Crusher node** (OLCF Crusher quick start guide, node diagram;
  Crusher was retired in 2024, Frontier's node is the same):
  - One 64-core CPU in 4 NUMA domains, each two L3 regions of 8 cores.
  - Four MI250X cards, two GCDs each, 8 GPUs to the program.
  - Each GPU has its own Infinity Fabric link to one L3 region, 36+36 GB/s. The
    numbering is not in order: L3 region 0 is GPU 4, and GPU 0 is in NUMA domain 3.
  - Within a card, 4 links, 200 GB/s. Between cards, links of 50+50 GB/s, unevenly:
    2 between GPUs 4 and 2 and between 6 and 0, 1 for 5–7, 4–6, 2–0, 3–1, 5–1 and
    3–7, and none for other pairs.
  - Four NICs of 25+25 GB/s, one on each card, attached to one GPU (5, 3, 7 and 1)
    over PCIe Gen4 ESM, 50+50 GB/s.

What follows for routes:

- On the Supermicro machine, a GPU and its NICs share a PCIe switch, whose link to
  the CPU is half as wide. Data for the network should go GPU, switch, NIC, not
  through host memory.
- On Frontier, GPU 4 has no NIC; its fast route out is over 200 GB/s to GPU 5,
  which has one. Between GPUs with one link, a large transfer may be faster split
  over a second route through a neighbour.
- Processes that talk to a GPU belong on its NUMA domain or L3 region. Slurm's
  `--gpu-bind=closest` does this for MPI ranks, and the guide warns that rank i is
  not GPU i.

**What RCCL does** (ROCm/rocm-systems, `projects/rccl/src/graph`):

- A graph whose nodes are GPUs, PCIe switches, CPUs (commented "Actually NUMA
  domains"), NICs and the network, with typed links and a bandwidth constant for
  each kind.
- It searches the graph for rings and trees, which become the channels of its
  collectives.
- `rome_models.cc` is 5,335 lines of ring orders written for particular machines,
  matched by a pattern string: detection alone was not enough.
- A collective is a kernel launched from the host, over a communicator fixed in
  advance.

**Where Merkurius could do better.**

1. **No host in the loop.** A launch for each collective costs tens of µs, which
   dominates small and medium messages. GPU processes that keep running send and
   receive themselves (Processes as teams). rocSHMEM and MSCCL++ start transfers
   from the GPU too, so they are the ones to compare with.
2. **The runtime uses the topology.** A GPU is a place with distances, so `send`
   chooses the route, such as through GPU 5's NIC on Frontier, and a spawn puts a
   process near its GPU.
3. **Patterns other than collectives.** A halo exchange and irregular point to
   point traffic, overlapped with computation; collectives written in Mercury,
   fused with the computation around them.

Not claimed: RCCL's bandwidth for large collectives, tuned for these machines.

**Proposed, in order.**

1. **Direct paths.** Peer access between GPUs of a node, and sends from GPU memory
   to the NIC (GPU-direct RDMA), so a message need not go through host memory.
   Between the GPUs of a node, designed in Direct sends between the GPUs of a
   node.
2. **A model.** Places (GPUs, NUMA domains, NICs), links with bandwidth and
   latency, and which NIC belongs to which GPU. On Linux,
   `/sys/class/kfd/kfd/topology/nodes/*/io_links` gives link types and weights.
   A file can describe the machine instead, for what detection gets wrong, which
   is `rome_models.cc`'s lesson.
3. **Routing and placement** from the model.
4. **Measurements** against `rccl-tests` and an MPI+HIP program.

**Developing without the machines.**

- **The model is data.** With the topology read from a file (an environment
  variable naming it), the Supermicro and Frontier nodes are two files, and unit
  tests check routing and placement on them: from GPU 4 on Frontier, the network
  is through GPU 5. This needs no hardware.
- **Places on one GPU.** Several processes on the one GPU, each told by the file
  that it is a different GPU, check that messages take the routes chosen, as
  both-regions already runs two processes on one GPU.
- **Several OpenMP devices on the CPU.** LLVM's host offload plugin is built here
  and presents 4 devices (`NUM_DEVICES` in `offload/liboffload/plugins/host`), so
  `device(N)`, transfers between devices and regions on several devices can run
  on the CPU. Whether merkc can target the host as an offload device is not checked.
- **Links slowed on purpose.** A transport for tests that delays each message by a
  link's latency and bandwidth from the file shows whether routing picks the
  faster path. Only the choice is tested; the speed is made up.
- **APIs with stand-ins.** The runtime calls an interface of its own for
  transports, with real backends (HIP peer access, verbs or libfabric) and one
  over host memory or sockets. libfabric's tcp provider runs without special
  hardware. Soft-RoCE gives verbs over ordinary Ethernet but needs a kernel module,
  which is the user's to decide.
- **Not simulated:** real bandwidths, contention between links, and the cost of
  GPU-direct RDMA. Those wait for the machines.

**Open.**

- Which GPU of a Supermicro card carries the PCIe link, and the xGMI bandwidths.
- Whether to split a large transfer over several routes, and how to set its size.
- How a program sees the topology: not at all, as hints to spawn, or as places it
  can name.
- Whether the model also covers nodes, where the network's topology matters.

## Direct sends between the GPUs of a node

Proposed 2026-11-14. Nothing is built, and it is not agreed. This section
details step 1 of Topology (direct paths) for GPU processes on the GPUs of
one node. Between nodes the same route is planned to end at a proxy for the
NIC instead of at a queue on another GPU. That is later work, and is not
designed here.

**Today.** A GPU process's route (`rpcRoute`, `PlaceRoute` in
gpu-processes.cpp) is direct only to a process of its own kernel. Any other
send goes through the host: an RPC call, a copy into host memory, the host's
queue, then a copy into the receiving GPU's ring. benchmarks/gpu-pairs
measured this on r11 (gfx90a, 8 MI250 GCDs) on 2026-11-14:

- One hop between GPUs costs about 80 µs at 1 word, and 0.7 to 1 GB/s for
  large arrays. That is a host round trip's speed, because it is one.
- One hop within a GPU costs about 65 µs at 1 word, then about 90 MB/s. A
  relay with no worker teams copies the array for the queue with one lane.

**What the hardware gives.** HIP probes on the same machine (2026-11-14,
r11's GPUs in ROCR numbering):

| Pair | Copy engine | Kernel stores into the peer | Kernel loads from the peer |
| --- | --- | --- | --- |
| 2,3, one package | 50 GB/s | 151 GB/s | 145 GB/s |
| 1,3 and 1,2, two packages | 42 GB/s | 38 GB/s | 37.5 GB/s |
| 1,7, two packages | 50 GB/s | 71 GB/s | 75 GB/s |

These were measured at 32 to 128 MiB with all of the GPU's units. A flag
between two running kernels takes 1.2 to 1.35 µs one way.

The coherence rules found:

- A word in the receiver's coarse-grained memory, written by a peer, is never
  seen by a poller there. The writer's L2 keeps the store, because it caches
  peer coarse-grained memory as non-coherent.
- With the flag in fine-grained memory, data the peer wrote into the
  receiver's coarse-grained memory (its heap) was all seen after an acquire,
  at system or device scope. No stale words were found at 512 or 65536
  words, whether the data was coarse- or fine-grained.

So a payload can live in ordinary device memory, but every word that
signals must be fine-grained.

**Already in place.**

- Device `malloc` memory and `DeviceAllocate`'s memory come from the plugin's
  coarse-grained pool. The plugin's `allocate` already lets every GPU agent
  that can reach that pool access it. So a GPU can load and store another
  GPU's heap with no new mapping.
- The plugin has no kind of allocation for fine-grained device memory.
  `TARGET_ALLOC_HOST` and `TARGET_ALLOC_SHARED` are host memory. The pools
  are there (`FineGrainedMemoryPools`).

### The design

**1. A third route kind.** A route is local (a process of this kernel),
host, or *peer*: a process on another GPU of this node that this GPU can
reach. `PlaceRoute` answers with the receiving process's peer queue and
incarnation. The sender keeps the route for its life, as now, so one
sender's messages to one mailbox all take one path, and their order holds. A
mailbox has one type, so its messages are of one kind. That lets a route be
chosen by kind: kinds the peer path does not carry yet keep going through
the host for that mailbox, and order still holds. With `MERK_GPU_PEER=0`, or
where the plugin finds no peer access, a peer route is a host route, as on
gfx1030 with one GPU.

**2. A peer queue for each process, separate from its local queue.** The
local `ProcessQueue` stays as it is, with device-scope atomics, which are
cheap. The peer queue has the same ring and the same senders, closed and
incarnation protocol, but:

- It is allocated in fine-grained memory on the receiver's GPU.
- Its atomics and its sequence words are system scope.

The receiver polls it with a relaxed load of the head slot's sequence. That
avoids a system-scope acquire on every poll, which on gfx90a invalidates all
of L2 (memory note on system-scope atomics). It takes an acquire only when a
message is there. `DirectReceive` then has three sources: the local queue
each poll, the peer queue each poll (one relaxed load), and the host's ring
every eighth poll. As now, sources that both have messages take turns.

**3. The receiver pulls the payload.** A message word stays what it is today
in the local queue: the address of the sender's copy, which `make()` makes.
For a peer route that copy is in a per-GPU *send pool* (point 4). The
sender:

1. makes its copy in the send pool;
2. does a system-scope release, which writes its L2 back so that a peer's
   loads see the copy;
3. puts the address and the kind in the receiver's peer queue.

The receiver, at its receive:

1. allocates in its own heap, then loads the payload from the sender's pool,
   which is what `Deliver` turns into its own block. It loads with its
   worker teams (`Bulk`) when it has them, otherwise with the wave's lanes.
2. puts the address back on the sender GPU's return list, a fine-grained
   lock-free stack. The sender frees returned copies on its next send.

Why pull, not push:

- Device `malloc` cannot allocate on another GPU. With pull, allocation is
  always local.
- The payload needs no landing buffers to size in advance.
- In-flight messages hold the sender's memory, as the local queue does now,
  so flow control comes from the send pool's size.
- Terms (`kRingOfTerms`) can later be copied by their `type_info` straight
  from the sender's block, the copier reading over the link. There is no
  extra format.

Small arrays and words cost one link crossing for the post, about 1.2 µs,
plus the receiver's loads. The return is off the critical path.

**4. A send pool for each GPU, not each kernel.** A message can outlive its
sender's process and kernel: a receiver may take it long after the sender
ends. So the sender's copy cannot live in the sender kernel's heap or arena,
which the host takes back when the kernel ends.

- The host allocates the pool when the GPU first runs processes, keeps it
  for the program's life, and frees it at exit. It is coarse-grained device
  memory on the sender's GPU, which peers can reach.
- A device-side allocator manages it, like the large-block cache.
- The return list is in fine-grained memory beside it.
- A sender whose pool is full frees what has been returned, and waits if
  nothing has. It never falls back to the host, which would break order.
- Peer queues likewise last the program, one table per GPU, indexed by
  kernel slot and process slot and checked by incarnation. A sender never
  writes into memory that a kernel's end has freed.

**5. Memory kinds.** Add a kind of allocation to the plugin for fine-grained
device memory: an `olMemAlloc` type in this fork, or an entry point of the
runtime's own over the plugin's `FineGrainedMemoryPools`. It is needed for
the peer queues and the return lists. Everything else stays coarse-grained.

**6. Copy engine for large arrays, if pulling is too slow.** If a single
wave pulls far below the link (experiment 2), the receiver asks the host to
make the copy instead: one RPC, then `hsa_amd_memory_async_copy` from the
sender's pool to the receiver's new block, about 42 to 50 GB/s. The host
stays the control plane, and the data never passes through host memory.
This is the same split as the copy engine used for array sends to the host,
with a crossover chosen per GPU, likely about 1 MiB. Within a package,
kernel loads (145 GB/s) beat the copy engine (50 GB/s), so the crossover
may differ by pair.

**What it should give.** Estimated from the probes, not measured:

- A word or a small array goes from 80 µs a hop to a few µs.
- A 512 KiB array goes from about 650 µs to about 15 µs across packages,
  or 5 µs within one, if the receiver's loads reach the link's speed.
- Large arrays go from about 1 GB/s to tens of GB/s.

### Experiments first, with HIP probes (benchmarks/gpu-pairs/peer.hip)

1. **Pull coherence with reuse.** A writes a buffer in its own coarse-grained
   memory, releases at system scope, and posts a fine-grained flag. B loads
   the buffer after an acquire. A reuses the same buffer each round, which
   is the case where B's L2 may hold old lines of peer memory. Measure with
   B's acquire at device scope and at system scope.
2. **Pull bandwidth by one wave, one team and N teams,** from peer memory,
   at 4 KiB to 8 MiB. This settles the crossover for point 6.
3. **The cost of a relaxed system-scope poll of local fine-grained memory**
   while the wave does other work, against today's ring poll.
4. **Store bandwidth by the same units**, in case push for small messages
   into a fine-grained inline area beats pull's dependent load.

### Results of the experiments (2026-11-14)

Run on r11 with benchmarks/gpu-pairs/peer.hip, on ROCR GPUs 1,3 (two packages) and 2,3 (one
package), host threads on the other socket. Device times use the 25 MHz
clock.

**1. Pull coherence.** Of the six pairings of A's release and B's acquire,
only a system-scope release by the sender with a system-scope acquire by the
receiver read no stale words: 512 words for 2000 rounds and 65536 for 200, on
both pairs. Every other pairing read stale words in essentially every round.
The sender's L2 keeps its own coarse-grained lines until a system-scope
release writes them back. The receiver's L2 keeps old lines of peer memory
until a system-scope acquire drops them. So point 3 needs both, at system
scope.

**2. How fast few units pull.** GB/s copying from A's memory into B's, each
copy after a system-scope acquire. The first figure is for GPUs 1,3; the
figure in brackets is for 2,3.

| Bytes | 1 lane | 1 wave | 1 team (4 waves) | 8 teams | 32 teams | 104 teams |
| --- | --- | --- | --- | --- | --- | --- |
| 4 KiB | 0.03 | 0.69 (0.77) | 2.2 (2.4) | 2.2 | 1.1 | 0.4 |
| 64 KiB | 0.03 | 0.77 (0.86) | 3.3 (3.5) | 15 (18) | 12 (16) | 5 |
| 1 MiB | 0.03 | 0.80 (0.87) | 3.4 (3.6) | 25 (27) | 33 (77) | 28 (55) |
| 4 MiB | 0.03 | 0.77 (0.87) | 3.5 (3.6) | 26 (29) | 36 (102) | 34 (97) |

The same copies within B's memory: 1 lane 0.04, 1 wave 1.6 to 2.3, 1 team
5.6 to 8.2, 32 teams 141 to 145.

- One lane, which is how a process copies today, moves 30 to 40 MB/s.
  A wave of 64 lanes is 25 to 55 times faster, which is what step 0 buys.
- A wave cannot fill a link: 0.8 GB/s, against 38 to 150. A large pull
  needs worker teams (8 or more) or the copy engine. Point 6 is therefore
  required for processes with no workers, not an optional extra. With an
  RPC of about 30 µs, the copy engine beats one wave above about 24 KiB and
  one team above about 110 KiB.
- The per-wave copy loop moves 8 bytes a lane with nothing unrolled. Wider
  loads and more loads in flight may raise the wave's figures. Not tried.

**3. Polls.** One lane polling, ns per poll: a coarse-grained device word
with a device-scope acquire (today's local queue) 349; a fine-grained device
word, relaxed 316, with a system-scope acquire 364; a host word 1430
relaxed or acquire. A poll at system scope of local fine-grained memory
costs what today's poll of the local queue costs, so point 2's peer queue
can be looked at every poll. A system-scope acquire, although it emits
`buffer_invl2`, cost no more. A kernel rereading 4 MiB of the GPU's memory
fell from 4.4 TB/s to 3.1–3.2 TB/s with any device-memory poller beside it.
It fell to 1.3 TB/s with a poller of host memory. Polling the host's ring
less often matters more than the peer queue.

**4. Push against pull, one wave each side,** one way, µs, with kernel
launches amortized over 20000 rounds:

| Bytes | Push, 1,3 | Pull, 1,3 | Push, 2,3 | Pull, 2,3 |
| --- | --- | --- | --- | --- |
| 8 | 1.74 | 1.95 | 1.66 | 1.84 |
| 512 | 1.72 | 1.96 | 1.71 | 1.85 |
| 4096 | 4.93 | 6.88 | 4.93 | 6.34 |
| 32768 | 29.7 | 47.3 | 29.3 | 45.1 |

Push is 0.2 µs faster for small messages and 30 to 40% faster at 4 to
32 KiB. So the design changes: a message up to a few hundred bytes goes
inline, pushed into the peer queue's slot, which is fine-grained memory on
the receiver. Larger ones are pulled as in point 3, and the largest go by
the copy engine (point 6). How large "inline" is will be set when the peer
queue's slots are laid out. 512 B costs the same as 8 B.

### Direct sends over PCIe (2026-12-11)

**Decided 2026-12-11.** Direct sends need a GPU fabric. `MERK_GPU_PEER=1`
sends directly only between GPUs joined by xGMI, and between nodes that
share one GPU. `MERK_GPU_PCIE_PEER=1` sends directly between GPUs joined only
by PCIe, and says once that this is experimental. Without them, every send
to another GPU goes through the host. The runtime reads the link from the
KFD topology (machine.cpp, `LinkBetween`). Two variables, so that asking for
one never gives the other. The user's reason: a system that is seen as
unstable is worse than a slightly slower one.

Rejected:
- One variable that falls back to the host over PCIe. Whoever sets it
  would not see why their cards go through the host.
- A start-up check of each pair. It catches only what it tests, and a fault
  that shows once in thousands of rounds slips through it.

**What failed.** Everything above was built and measured on r11, whose
GPUs are all joined by xGMI. On 2026-12-11 the user's machine had a gfx1201
(RX 9070 XT, HDP 7.0) and a gfx1030 (RX 6950 XT, HDP 5.0.3). They are on two
root ports of the CPU's I/O die. peer-sends-two-gpus.test with
`MERK_GPU_PEER=1` failed:
- Messages pulled from the gfx1030's send pool reached the gfx1201 stale.
  The test read a term's null field and took a memory fault.
- With the coarse send pool, pulled messages were wrong in both directions.
- Words and arrays of up to 11 elements were always right. They are pushed
  into the slot, in the receiver's memory.

**The cause, without Merkurius.** benchmarks/gpu-pairs/pcie-coherence.hip
has one wave on the owner GPU write a buffer in its own memory, release at
system scope and raise a flag in host memory. A reader waits for the flag
and counts stale words, 1024 words and 2000 rounds:

| Owner's memory | Reader | Writer | Stale rounds |
| --- | --- | --- | --- |
| gfx1030, uncached | gfx1201 kernel, system-scope loads | one kernel | 995 to 1998 |
| gfx1030, uncached | host | one kernel | 0 |
| gfx1030, uncached | gfx1201 kernel | a kernel a round | 0 |
| gfx1030, fine-grained | host | one kernel | 1999, up to 20 rounds behind |
| gfx1030, coarse | host | one kernel | 2000 |
| gfx1201, uncached | gfx1030 kernel | one kernel | 0 |

Two separate faults, both on the gfx1030's side:
1. Its L2 keeps a running kernel's stores, in fine-grained and coarse
   memory, from any other reader. gfx10 has no instruction that writes the
   L2 back, and the release at system scope only waits.
2. Another GPU reads its uncached memory stale, while the host reads it
   fresh. The data is either frozen at round 1 or a round behind, from run
   to run. Only the end of a kernel on the gfx1030 clears it.

   The likely holder is the read cache of its HDP, through which PCIe
   reaches its memory. The amdgpu driver has a read cache invalidate for
   HDP 5.0 only (hdp_v5_0.c). It uses it only when it submits command
   buffers itself, and user space cannot reach it. ROCr's
   `HSA_AMD_AGENT_INFO_HDP_FLUSH` flushes the HDP's write queue only.

xGMI traffic does not go through the HDP, which is why r11 never showed it.

**Left, for when direct sends over PCIe matter:**
1. A send pool that peers can read: fine-grained on gfx10, uncached on
   gfx12, coarse on gfx90a and gfx942 as now. On gfx12, `global_wb` did not
   make the coarse pool visible either.
2. An HDP flush of the receiver after writing a slot, before its sequence.
   AMD says writes can stay in the HDP's write queue on discrete cards. Our
   slots have shown no fault, but nothing orders them.
3. No pulls from a GPU like the gfx1030: such a sender's copies go through
   the host, or a send pool in host memory.
4. `llvm-lit --param pcie_peer=1` runs peer-sends-pcie-peer-two-gpus.test,
   the experiment, on a pair of cards.

### Steps

0. **Copy with the wave's lanes for the local queue.** This fixes `A-A`'s
   90 MB/s. It is independent of the rest and helps the peer path too.
   *Done 2026-11-14:*
   - `merk_device_bulk_copy` and `merk_device_bulk_fill` hand the job to the
     process's worker teams if it has them and the words are many (`Bulk`),
     as before. Otherwise, from 32 words, if the caller is its wave's only
     active lane, the whole wave does it (`device/wave.ll`). That covers a
     process's lane and a target region's lane that copies a message.
   - The functions are whole-wave functions (`amdgpu_gfx_whole_wave`, called
     by `llvm.amdgcn.call.whole.wave`), written in IR because Clang has no
     attribute for them. LLVM needed two changes for HSA (design document,
     Bugs found in LLVM).
   - A call keeps the inactive lanes of the registers the function uses on
     the stack, 140 bytes a lane at most. `merk_place` in `life-places.m`
     stayed at 928 bytes a lane for gfx1030, as the copy is not on its
     deepest path.
   - gpu-pairs on ROCR GPUs 1,3: `A-A` ping went from 391 µs to 174 µs at
     4096 words, from 4.2 ms to 0.85 ms at 65536, and from 86 to 494 MB/s
     at 2^20 words. Stream at 2^20 words went from 87 to 652 MB/s. `A-A` now
     moves arrays about as fast as `A-B`, both bound by the host's path.
1. The experiments above. *Done 2026-11-14* (Results of the experiments).
2. Fine-grained device memory in the plugin (point 5). *Done 2026-11-14:*
   - liboffload's `ol_alloc_type_t` has a new kind,
     `OL_ALLOC_TYPE_DEVICE_FINE_GRAINED`, which the plugins take directly
     since upstream's plugins use liboffload's kinds (2026-11-21; it was
     the plugin interface's `TARGET_ALLOC_DEVICE_FINE` before). The AMDGPU plugin serves it from
     the GPU's own fine-grained pool, and gives access to every GPU that can
     reach that pool, as it does for device memory. Without such a pool the
     allocation fails.
   - Fine-grained device memory is not kept by the plugin's memory manager.
     The host plugin uses `malloc` for it, as for every kind; the CUDA
     plugin refuses it.
   - In the runtime, `DeviceAllocateFine` (devices.h) returns null where
     the GPU has none. `DeviceFree` frees it.
   - test/Runtime/fine-memory-gpu.test runs a kernel's system-scope atomics
     on it, on one GPU. By hand, the same program on ROCR GPUs 2,3 and 1,7
     played 10000 round trips of ping-pong between kernels on the two GPUs
     through fine-grained words, and got stuck with ordinary device memory,
     as the probes found.
3. The host's side: per-GPU send pools, peer-queue tables and return lists;
   `PlaceRoute` answers peer; `MERK_GPU_PEER`. *Done 2026-11-14, behind
   `MERK_GPU_PEER=1`, off by default. As step 4 left them:*
   - *Peer queues* (place.h, `PeerQueue`): one per slot, in the receiving
     GPU's fine-grained memory, 64 entries of the message, the copy to
     give back and `returnTo`, the sending GPU's return ring. A full queue
     makes the sender wait; there is no spill list on another GPU.
   - *A send pool per GPU,* 64 MiB of ordinary device memory
     (`MERK_GPU_SEND_POOL_BYTES`, from 1 MiB). The host clears its header
     and state bytes (`SendPoolClearBytes`), 64 KiB for 64 MiB, for step
     4's allocator. *A return ring per GPU,* in fine-grained memory, with
     an entry for each 1 KiB of the pool, 65536 (1 MiB) for 64 MiB.
   - The new `PlaceTable` fields `peerQueues`, `sendPool`,
     `sendPoolBytes` and `returns` give them to the kernel; they are 0
     without the peer path.
   - *Incarnations are counted across the program,* not per kernel, so
     they grow in a peer queue from kernel to kernel.
   - *`PlaceRoute`* answers a process on another GPU of this node with its
     peer queue and incarnation, in words 2 and 3 of the RPC's reply, which
     the device does not read yet. That needs both GPUs to have their peer
     memory, and each GPU's kernels to reach the other's memory, which
     liboffload's new `olGetDevicePeerAccess` says (the AMDGPU plugin asks
     ROCr whether the peer's agent may access the device's coarse- and
     fine-grained pools). The answer is kept for each pair.
   - Checked on r11, ROCR GPUs 1,3, with a trace not kept: with
     `MERK_GPU_PEER=1`, gpu-pairs' relay on GPU 0 got the peer queue of the
     relay on GPU 1, and all 54 rows were right. A later kernel on GPU 0
     took back the block an ended one had left, and a second was made only
     while two kernels overlapped. The lit suite passes with and without
     `MERK_GPU_PEER=1`; with it, every test with GPU processes makes and
     reuses peer memory, though a test sees one GPU and gets no peer route.

   **What is leaked, on purpose.** None of this memory is freed before the
   program ends (option 1 of the two considered, 2026-11-14). A sender on
   another GPU keeps a peer queue's address for its life and may send after
   the receiver, and its kernel, have ended; the queue must still be there
   to say it is closed, and its incarnation must keep growing so that a
   stale sender drops its message, as a send to an ended process does in
   Erlang and in DirectSend. A receiver may also return a copy to a send
   pool after the sender ended. What a GPU keeps:
   - its send pool (64 MiB by default) and return ring (1 MiB), from its
     first kernel with the peer path;
   - a block of peer queues for each kernel it ever ran at the same time
     as another, each of the most slots such a kernel had. A block is
     2240 bytes a slot, and a kernel has a slot for each wave: 1248 slots
     on a gfx90a GCD, so about 2.7 MiB of fine-grained memory a block.
     An ended kernel's block goes on the GPU's free list, and the GPU's
     next kernel with no more slots takes it again, so the memory is
     bounded by the most kernels that ran at once, not by how many ran.

   The other option, freeing a block once its kernel has ended and no
   living process holds a route to it, which the host could count since
   every route goes through `PlaceRoute`, is left until the memory
   matters.
4. The device's side: the peer route kind, sending into the pool and the
   peer queue, the peer queue in `DirectReceive`, pulling and returning.
   Words and arrays first, then terms by `type_info`. *Done 2026-11-14, for all three
   kinds, behind `MERK_GPU_PEER=1`* (device/device.cpp, from "Direct sends
   between the GPUs of a node"):
   - *Routes.* `RouteOf` reads the peer queue and incarnation from words 2
     and 3 of the RPC's reply. `DirectSend` sends through the local queue,
     the peer queue (`PeerSend`) or says to go through the host. A
     mailbox's route is fixed for the sender's life, so its order holds.
   - *Sending.* A word goes in the peer queue's slot. An array is copied
     into a block of the send pool (`ArrayToPool`), and a term by its
     `type_info` into chained blocks of it (`PoolMemory`), as for a copy
     to the host: the receiver's code is of another image. A send that
     moves its message copies it and frees the original, as through the
     host. The sender counts itself in (`EnterPeerQueue`), waits while the
     slot is full, and its release at system scope writes its copy back
     from its L2 before the slot shows it (`PutPeer`).
   - *The pool's allocator* is a buddy allocator from 1 KiB blocks, with a
     state byte per block and a spin lock at the device's scope, since only
     the pool's GPU allocates and frees. The first sender makes the free
     lists. Each allocation first frees what receivers have returned. A
     sender whose pool has no block waits for returns. A message larger
     than the pool can hold ends the program with an error naming
     `MERK_GPU_SEND_POOL_BYTES`.
   - *Receiving.* `DirectReceive` looks at the peer queue every poll, with
     a relaxed load, and takes turns with the local queue. A message there
     costs an acquire at system scope. An array is copied into a new array
     (the wave's lanes do it, or the worker teams), and a term by its
     `type_info` into the arena, as from the host. The receiver then puts
     the sender's block on the sending GPU's return ring.
   - *The return ring has a slot for every block the pool can hold,* so a
     receiver never waits on it. That matters: a receiver waiting for a
     sender GPU that no longer sends would never be woken. All GPUs' pools
     have the same size, so a receiver sizes the ring by its own.
   - *Closing.* `ClosePeerQueue` takes what is queued, and gives each copy
     back, until no sender is in flight. A sender waiting on a full slot
     thus gets through, and finds the queue closed. A sender that finds the
     process ended frees its copy into its own pool (`DiscardCopy`).
   - *The queue's state is one word,* the incarnation shifted left with 1
     while the process runs. With `closed` and `incarnation` as two words, as
     the local queue had them, a stale sender could slip in between the
     two stores of the next process's `OpenQueue` and reach it. The local
     queue had that window until 2026-11-15 (below, after step 7).

   Checked on r11 (ROCR GPUs 1,3, and 2,3 for words and terms), by hand,
   with programs not kept: every word, array and term arrived right, in
   chains of relays alternating between the GPUs, in ping and stream. With
   `MERK_CHECK_DEVICE_MEMORY=1` no block was left, through these cases, at
   the default pool and at 1 MiB with 8 KiB and 128 KiB arrays: a source
   that ends before its sink takes its arrays; 3000 arrays sent to a sink
   that had ended, more than the pool holds; a sink that ends with arrays
   queued and its source waiting on a full queue; then 3000 arrays through
   a live sink. The lit suite passes with and without `MERK_GPU_PEER=1`.

   **The idle waves' polls emptied the L2.** Measuring a hop showed a
   word send to the queue of a process of the same kernel taking 28 µs, the
   route's lookup in a list of two 10 µs. Every idle wave of a kernel, 1248
   on a gfx90a GCD, polled its slot and the table's `end` with acquires at
   system scope, each of which invalidates the whole L2 on gfx90a (memory
   note on system-scope atomics). They now poll relaxed, and take the
   acquire only once the slot changes (`PollSlotWord`). A look at the
   host's ring does the same. The table and the rings are in host memory,
   which a relaxed load reads fresh. The send fell to about 9 µs. This
   speeds up every GPU process, not just the peer path.

   Measured on ROCR GPUs 1,3, the host threads on the other socket, with
   chains of 8 relays: host, then GPU 0 and GPU 1 alternating (`AB*4`), or
   all on GPU 0 (`AA*4`), then the host. µs per message.

   | Chain, message | Ping, through the host | Ping, direct | Stream, through the host | Stream, direct |
   | --- | --- | --- | --- | --- |
   | `AB*4`, word | 404 | 182 | 66.5 | 51.7 |
   | `AA*4`, word | 182 | 172 | 66.1 | 53.2 |
   | `AB*4`, term of 6 words | 1363 | 858 | 200 | 127 |
   | `AB*4`, array of 1 word | 887 | 442 | 160 | 100 |
   | `AB*4`, array of 4096 words | 959 | 649 | 280 | 121 |
   | `AB*4`, array of 65536 words | 2225 | 3223 | 1545 | 577 |
   | `AB*4`, array of 2^20 words | 34349 | 50092 | 28572 | 15912 |

   A host to relay to host round trip costs about 85 µs, so a hop between
   the GPUs costs about 14 µs for a word, against 45 µs through the host,
   and the same as a hop within a GPU. Before the polls were relaxed, the
   same chains took 576 µs a word ping direct and 1203 through the host.

   What is left:
   - *Large arrays are slower direct in ping,* 50 ms against 34 ms at 2^20
     words: the sender copies the array into its pool with its wave, and
     the receiver pulls it with its wave, about 0.8 GB/s (Results of the
     experiments, 2). Stream is faster direct, as hops overlap. Step 6's
     copy engine, or the receiver's worker teams, is needed before the
     path is on by default, and an array the sender moves could go into
     the pool without a copy. *Step 6 did the copy engine.*
   - *Each array or term costs an acquire at system scope on each side*
     (`TakePeer`, and `TakeReturns` when a copy came back) and a release on
     each. A copy of 1 word costs about 50 µs a hop, against 14 µs for a
     word. Small messages inline in the slot, as experiment 4 suggested,
     would avoid the pull and the return.
   - *A sender waits* while the receiver's queue is full or its pool has
     no block. So two processes that each fill the other's queue, or the
     other's GPU's pool, without receiving can deadlock, as a send through
     the host never does. A term whose copy needs more blocks than the
     pool holds, though each fits, waits forever.
   - *The lock of the pool* serializes every sender of a GPU.
5. Tests: a lit test with two GPUs visible (a `two-gpus` feature in
   lit.cfg.py), with order, closed mailboxes, a sender that ends before its
   messages are taken, and a full pool. Then benchmarks/gpu-pairs again. *Done
   2026-11-14:*
   - *Tests of two GPUs.* A test whose file ends in `-two-gpus.test` takes
     two of the slots that lit gives its GPU tests, of different GPUs, and
     sees both (utils/lit/merkurius_lit.py, GpuShTest). It waits while it
     cannot have both, holding neither, so two such tests never each hold
     one. The `two-gpus` feature says that lit has two GPUs to give.
     test/Utils/two-gpus-two-gpus.test checks that such a test sees two.
   - *What went directly.* With `MERK_CHECK_DEVICE_MEMORY`, the device
     counts the messages it puts in peer queues, and the copies in send
     pools not given back. The count goes up as a copy is made and down as
     it comes back or is dropped. The program's end reports both, summed
     over every kernel, if any message went directly: "N messages went
     directly between GPUs, and M of their copies were not given back".
   - *test/Runtime/peer-sends-two-gpus.test* (Inputs/peer-sends.m), run
     with the peer path at the default pool, at a 1 MiB pool with arrays of
     128 KiB, and through the host. It checks:
     - order for words, terms and arrays from GPU 1 to GPU 0;
     - a sink with a source on each GPU, through its local and peer queues;
     - a source that ends before its sink takes its arrays;
     - 3000 arrays to a sink that had ended;
     - a sink that ends with arrays queued, its source waiting on a full
       queue;
     - then a flood of 3000 arrays.
     It checks that messages went directly, and that every copy came back.
     A message larger than the pool ends the program. Each RUN line sets
     `MERK_GPU_PEER` itself, since lit passes it through for runs of the
     whole suite with it.
   - *gpu-pairs* has two more chains of 8 relays, `AB*4` alternating
     between the GPUs and `AA*4` on one, as `A-B` alone is mostly the
     host's legs. test/Benchmarks/gpu-pairs-two-gpus.test runs it on two
     GPUs with the peer path. benchmarks/gpu-pairs/README.md, Direct sends,
     has the figures. On ROCR GPUs 1,3:
     - an array of 1 word costs about 50 µs a hop between the GPUs
       directly, against 117 through the host;
     - streams between them are 1.5 to 3.2 times faster;
     - large arrays in ping are slower, as in step 4;
     - GPUs 2,3, one package, gave the same figures.
   - A test that failed about 1 run in 20 under lit, whatever
     `MERK_GPU_PEER` was, came up while running the whole suite:
     test/CodeGen/process-mailbox-arrays.m. Its ring of nodes takes
     exactly N messages for their peers, and drops any other. The host
     introduced node 0 first, and node 0 starts the token once it has its
     peers, so a node that the host had not yet finished introducing could
     take the token among its peers and drop it, and the ring stopped. A
     copy that reported the drop showed it, on token 3. The host now
     introduces node 0 last, and 60 runs under lit passed. The test's
     program is also the GPU variant's, process-mailbox-arrays-gpu.test.
6. The copy-engine path for large arrays, if experiment 2 calls for it.
   *Done 2026-11-14* (experiment 2 called for it):
   - *Both copies of a large array go by the copy engine,* from
     `MERK_GPU_PEER_DMA_BYTES` up, 64 KiB by default on GPUs with 64-lane
     waves, and never on others, as for `MERK_GPU_DMA_BYTES`. The sender's
     copy into its pool (`ArrayToPool`), and the receiver's out of the
     peer's pool into its new array (`DeliverPeer`), each ask the host by
     one RPC, `rpcCopyPeer` (`CopyByEngine` in device.cpp). The host copies
     with liboffload's `olMemcpy` between the two devices
     (`CopyBetweenDevices`), which the AMDGPU plugin makes with
     `hsa_amd_memory_async_copy`, and answers when it is done. The data
     never passes through host memory.
   - The device does a release at system scope before it asks, so the copy
     engine reads what its L2 held, and an acquire after, as for
     `rpcTakeArrayInto`: on gfx90a the copy engine's writes to a GPU's
     memory are seen by its running kernel after an acquire.
   - The receiver names the sender's GPU by the return ring in the slot,
     which the host maps back (`PeerGpuOfReturns`), so the slot is
     unchanged.
   - Terms are still copied by the wave, by their `type_info`.
   - *The threshold.* On ROCR GPUs 1,3, `AB*4` ping, µs per array, by the
     wave and by the copy engine: 4096 words (32 KiB) 729 against 878,
     16384 words (128 KiB) 1168 against 933. So 64 KiB. In stream the
     crossover is higher, about 512 KiB, since the host's RPC server makes
     one copy at a time where the waves of the relays overlap.
   - *Measured* on ROCR GPUs 1,3 (benchmarks/gpu-pairs/README.md, Direct
     sends), µs per array, through the host against direct:

     | Chain, mode | 65536 words | 2^20 words |
     | --- | --- | --- |
     | `AB*4`, ping | 2430 → 1247 | 28511 → 7977 |
     | `AB*4`, stream | 1639 → 478 | 29040 → 4749 |
     | `A-B`, ping | 755 → 548 | 11898 → 7901 |

     Step 5 had `AB*4` ping at 2^20 words at 51280 µs direct. The direct
     path is now faster than the host's at every size measured, on both
     pairs. The chains' large arrays are now limited by the host's legs at
     their ends (`A`, about 1.3 GB/s), not by the hops between GPUs.
   - test/Runtime/peer-sends-two-gpus.test runs its arrays by the wave,
     by the copy engine at every size, and with the 1 MiB pool by the copy
     engine.
   - Left: the RPC server makes one copy at a time, for all GPUs; a
     receiver with worker teams might pull faster within a package
     (145 GB/s) than the copy engine (50 GB/s) (*step 7*); an array the
     sender moves is still copied into the pool.
7. Worker teams copy large arrays between GPUs. *Done 2026-11-15:*
   - *The peer path in OpenMP programs.* A process kind gets worker teams
     only if it has OpenMP loops, so only in a program built with
     `-fopenmp`, and such a program takes its GPUs from libomptarget:
     devices.cpp calls libomptarget for each device OpenMP numbers, and
     liboffload for the others (step 3 of GPU processes). Fine-grained
     memory, which libomptarget has no call for, was refused on OpenMP's
     devices, since `DeviceFree` would have given it to `omp_target_free`.
     So no GPU got peer memory, and every send between GPUs went through
     the host (`AB*4` ping of 1 word 922 µs, the host's figure).
     `DeviceAllocateFine` now always allocates through liboffload, which
     the runtime starts in every program with GPUs, and
     `DeviceFreeFine` frees through it. Both plugins run on one HSA
     runtime in the process, so the memory is the same to kernels that
     either launches, and each plugin lets every GPU agent reach what it
     allocates. Coarse-grained memory, the send pool included, stays
     libomptarget's on OpenMP's devices; `CopyBetweenDevices` already used
     liboffload's GPUs, which have OpenMP's numbers.
   - *Workers before the copy engine.* From `MERK_GPU_PEER_DMA_BYTES` up,
     a process whose worker teams would take the copy (`BulkControl`,
     from `bulkBytes`, 2 KiB on gfx9) gives it to them instead of the copy
     engine (`PeerByEngine` in device.cpp), for both the copy into the
     pool and the one out of the peer's. The workers pull straight from
     the other GPU's memory. The system acquire in `TakePeer` drops the
     L2's lines, and the workers' barrier their L1s.
     `MERK_GPU_PEER_WORKERS=0` turns it off (the host answers it with
     `rpcPeerDmaBytes`).
   - *Measured* on ROCR GPUs 4,6 (benchmarks/gpu-pairs/README.md, With
     worker teams), `GPU_PAIRS_WORKERS=8`, µs per array, 2^20 words:
     relays without workers, with workers and the copy engine, and with
     workers first:

     | Chain, mode | no workers | engine | workers |
     | --- | --- | --- | --- |
     | `AB*4`, ping | 9226 | 10660 | 7413 |
     | `AB*4`, stream | 6782 | 6117 | 3266 |
     | `A-B`, ping | 6720 | 6044 | 4163 |

     Workers first is faster from 16384 words in every chain. One run had
     the engine faster at `A-B` ping of 262144 words, 813 against 1321;
     three more of the engine (1336 to 1457) and two of workers (1133 and
     1399) on 2026-11-15 did not repeat it. From 262144 words one run of a
     mode can be 20 to 40% off another, so a single run there decides
     nothing.
   - test/Benchmarks/gpu-pairs-two-gpus.test also builds gpupairs.m with
     `-fopenmp` and runs it with `workers 8`, checking that its messages
     went directly.
   - Left: 8 worker teams a relay was the only share measured; the 2,3
     and 1,3 pairs, busy with others' jobs, were not measured.

8. The link alone. *Measured 2026-11-15* (benchmarks/gpu-link): sources on
   one GPU stream arrays to sinks on another, timed on the sinks' clocks,
   with no host on the way. On ROCR GPUs 4,6 (two packages; HIP's probes
   gave 38–42 GB/s between packages):
   - One direction, 8 MiB arrays: 36 GB/s, by the copy engine or by
     workers, about the link.
   - Both directions: the copy engine stays at 28–37 GB/s in all, however
     many pairs, because the host's RPC server makes one copy at a time
     for all GPUs. With 8 workers per process, `A<>B` gives 69 GB/s.
   - Within a GPU: 3–5 GB/s by a process's wave, 85 GB/s by its workers.
   - *Small messages cost 33–55 µs each*, even an array of 1 word, within
     a GPU as between two, against 1.2 µs of flag latency between GPUs. So
     a pair sends about 30000 messages a second, which the processes' own
     send and receive cost, not the link.
   - Left: why a message costs 33 µs (*see The cost of a message,
     below*); the copy engine for both directions (concurrent copies in the RPC server, or a server per
     GPU), if processes without workers are to get the link both ways.

**The cost of a message.** *2026-11-15.* gpu-link (step 8) found 33–55
µs a message, even of 1 word, within a GPU as between two. Measured with
counters of the GPU's steady clock in DirectSend and DirectReceive (a
scratch build, not kept), a stream of words from one process to another
on ROCR GPUs 4,6:
- *A look at the host's ring on every receive,* about 6 µs: after each
  message from the queue the ring had the next turn, at the first poll of
  the next receive, and a look reads host memory three times (the closed
  check, the tail again, and `spilled`). Polls are now counted across
  receives (`Route::looks`), so the ring gets every eighth poll, not the
  first of each receive. After a message from the ring the next receive
  looks there first, or a process that the host feeds would wait up to
  eight polls a message (gpu-pairs' `A` got 11 µs slower until it did).
  The poll that looks at the ring after the queue still checks the closed
  mailbox; one that looks first lets the look find it.
- *Pointer chases,* each most of a microsecond from one lane: `RouteOf`
  about 3 µs, `RingOf` 1.5. A route now keeps its ring's entry, which
  `Look` takes from its caller, and each wave keeps the route it last took
  to send and to receive in the team's local memory (`lastRoutes`).
- *The spill walk.* A sender far ahead of its receiver spills, and the
  receiver walked the slot's stack, oldest at the bottom, for each message:
  a stream of 20000 words cost 59 µs a message, 21 for 2000. The receiver
  now moves a slot's stack, a whole stack at a time, to a list of its own
  in the order of positions (`ProcessQueue::taken`, `TakeOwnSpill`).

  Words, µs a message at the receiver, before and after:

  | Stream | Before | After |
  | --- | --- | --- |
  | One GPU, 2000 words | 20.9 | 11.4 |
  | One GPU, 20000 words | 59.0 | 11.2 |
  | Two GPUs | 17.3 | 9.4 |

  gpu-link, µs between arrays of 1 word: `A>B` 33 → 26, `A>A` 52 → 20;
  gpu-pairs, `AB*4` ping of 1 word 465 → 374, every row as fast or faster.
- *The array's block at the receiver.* An array of 1 word cost about 16
  µs more than a word between GPUs. The same counters in the send pool's
  path and `DeliverPeer` (msgcost scratch build) put the most of it in the
  receiver's new block for the array: libc's `malloc` on the GPU, 5–7 µs
  from one lane, and its `free` 1.5–2.5 µs when the process lets the array
  go. A GPU process now keeps a cache of the small blocks its own wave has
  freed, in its arena (`SmallAllocate`, now `NewOwnBlock`, and `SmallFree`): a power of two from 64 bytes to 4
  KiB, up to 1 MiB in all, the last freed of its size taken first. Worker
  teams, which make blocks at the same time as their process, still go to
  libc; the process's end gives the cache back. The receiver's block went
  from 6.7 µs to 1.4. `held` and `peak` are now atomic at the device's
  scope only.

  A stream of 2000 arrays on ROCR GPUs 4,6, µs a message at the receiver:

  | Stream | Before | After |
  | --- | --- | --- |
  | Two GPUs, 1 word | 25.0 | 16.8 |
  | Two GPUs, 1024 words | 32.4 | 26.6 |
  | One GPU, 1 word | 19.4 | 16.3 |
  | One GPU, 1024 words | 19.2 | 16.0 |

  gpu-link, µs between arrays, `A>B`: 1 word 26 → 17, 1024 words 41 → 28,
  4096 words 50 → 37; `A>A` of 1 word 20 → 17. gpu-pairs: every row of
  up to 4096 words as fast or faster (`A-A` ping of 1 word 116 → 94,
  `AB*4` ping 376 → 319); the rows of larger arrays, which still take
  their blocks from libc, varied as much between two runs of the old
  runtime as against the new.

  Taking back returned copies only when the pool's free lists have none
  (the sender's look at the return ring is about 4 µs) made no difference
  to the stream, and was not kept.
- *The send pool, the return ring and the peer queue.* Of the 17 µs an
  array of 1 word cost between GPUs, the counters put on the sender about
  4 µs in the return ring's look before every allocation, 3 in joining
  each freed block with its buddy and splitting the next, and 2 in
  entering the peer queue; on the receiver, 3 in returning the copy and
  most of the rest in its blocks. A stream to one sink is held to the
  receiver's pace, so a second scratch program sends to two sinks in
  turn, which leaves the sender the slower side.
  - *Quick lists.* A freed block of the pool's 7 smallest orders, to 64
    KiB, goes on its order's list as it is, and the next of that order is
    the last freed; the lists go back to the buddies only when the free
    lists have nothing large enough (`SendPool::quick`, `FlushQuick`).
    The return ring is read only when the quick list is empty, and its
    head and size need no loads (`SendPool::returnHead`).
  - *Batched returns.* A receiver holds the copies of small arrays, up
    to 8 of one ring and 32 KiB of the pool, and returns them with one add
    on the ring's tail, the slots' loads together and one release
    (`HoldReturn`, `FlushReturns`). It returns what it holds as a poll
    finds nothing, as it sends, as a receive goes through the host and as
    it ends, so it holds none while it waits; a process that computes
    long after a receive holds them that long. One copy goes as before
    (`ReturnCopy`), as a relay, which sends after each receive, holds
    one. Two things made the first batches cost more than they saved: a
    64-bit modulo for each slot, a long sequence on the GPU, and a loop
    over the batch that kept it in scratch memory, which made every load
    wait for the one before; the loops are now unrolled, with one modulo.
  - *The peer queue's state in one word,* with the senders in flight
    (place.h, `PeerQueue`): a sender counts itself in with one relaxed
    add, which also says whether its process runs, where it took a
    sequentially consistent add and a load, each a fence at system
    scope. The closing receiver's clear of the open bit, on the same
    word, reads every count before it.
  - *Blocks.* The small-block cache now holds blocks to 64 KiB, and a
    process's own wave counts the bytes it holds without atomics; its
    worker teams count theirs apart (`Arena::teamHeld`), and the peak it
    reports is its own and theirs together, as their blocks stay until it
    ends.
  - *No atomic subtract into host memory.* The batch first counted its
    copies given back with one add of minus the count to the kernel's
    table, in host memory; the compiler made that an atomic subtract,
    which PCIe has no operation for, and every such count was lost
    (gpu-link-two-gpus.test caught it). The runtime now only adds
    constants there, and the peer queue's count goes down by adding -1,
    in case a peer is reached over PCIe.

  µs a message on ROCR GPUs 4,6, 2000 arrays, mean of three runs:

  | Stream | Before | After |
  | --- | --- | --- |
  | One sink, 1 word (at the receiver) | 17.4 | 16.8 |
  | One sink, 1024 words (at the receiver) | 27.2 | 22.5 |
  | Two sinks, 1 word (at the sender) | 17.4 | 14.3 |
  | Two sinks, 1024 words (at the sender) | 19.6 | 15.9 |

  gpu-link, µs between arrays: `A>B` 1024 words 29.7 → 23.4, 4096 words
  38.1 → 31.0, `A>Bx4` of 1 word 31.0 → 23.2, `A<>Bx4` 31.4 → 23.8.
  gpu-pairs, up to 4096 words: `AB*4` 6 to 19% faster in every row, the
  rest as fast or faster but for `A-B` stream of 16 words, 63.8 → 67.3
  in one run of each; larger arrays vary between runs as before.
- *The receiver.* A stream to one sink waits on the receiver, which
  spent some 16 µs on an array of 1 word between GPUs. Counters in
  `merk_device_receive_array`, `DirectReceive`, `DeliverPeer` and the
  allocator (recv scratch build, not kept) found it never waiting for a
  message: about 2.7 µs making the array's block, 1.4 copying the array
  across the link, 1.7 holding the copy to return, 1 looking at its own
  queue before the peer queue, 1.2 finding its route, and between
  receives 3 freeing the array and the receive's result cell. Each was a
  chain of loads, one after another, of most of a microsecond each.
  - *Small arrays in the slot.* An array of at most 12 words, header
    included (`kPeerInlineWords`), goes in the peer queue's slot itself,
    now 128 bytes, one line of the L2, with `kPeerInline` for its
    message: the receiver copies it from its own memory, and neither GPU's
    send pool, nor a return, takes part. The receiver frees the slot after
    reading it (`TakePeer` takes it, `FreePeerSlot` gives it back); other
    messages free it first, as before. A kernel's peer queues take 8 KiB
    a slot, where they took 2.
  - *Short copies in flight together.* `CopyWords` kept 32 loads in
    flight, but copied the words after the last 32 one at a time, each
    load waiting for the one before: most messages. They now go in
    pieces of 16, 8, 4, 2 and 1, each piece's loads together (copy.h,
    `CopyPiece`). An array of 13 words across the link took 6.6 µs to
    copy. Conditional loads in one unrolled loop were slower; the compiler
    waited at each branch.
  - *The process's own blocks in two round trips.* `NewOwnBlock` (which
    replaces `SmallAllocate` for the process's own wave) loads the cache's
    head, its byte count, `held`, `peak` and the block list's head before
    any store, and the cached block's link after them; `merk_device_free`
    loads the block's words and the arena's together, and a group of one
    block, most messages, takes a path of its own.
  - *The queues' heads in the team's memory.* Only the receiver reads
    its queue's and its peer queue's `head`, so the wave keeps both in
    the team's local memory (`queueHeads`, `peerHeads`), loaded as the
    process starts, and stores the queues' own as they move. A look at
    the local queue loads the slot and the spill lists' heads together,
    so an empty queue is one round trip.
  - *An acquire at system scope only for a copy in the send pool.* On
    gfx90a an acquire at system scope invalidates all of the L2, so every
    load of the receiver's own memory after `TakePeer`, the arena's for
    the array it makes among them, went to memory. A sender's writes
    into the receiver's memory go through the receiver's L2, and are seen
    after an acquire at the device's scope (Results of the experiments,
    1), so only a message with a copy in the sender's pool, which the
    receiver reads across the link, takes one at system scope. Freeing the
    slot is a release at the device's scope: the receiver wrote nothing
    that a sender reads.
  - *A release at the device's scope for an inline message* (2026-11-20,
    46ec1d0c8074; EXPERIMENTS.md, H1 to H3). Profiled on gfx90a, a message
    one way costs about 26 µs, a dozen steps of 0.3 to 3.3 µs at each end,
    mostly dependent loads and remote atomics; Mercury's own allocation and
    free of each array add 4.7 to 7.0 µs at each end. `PutPeer`'s stores
    and system-scope release took 2.8 µs. A message whose words all go
    inline in the slot writes only the receiver's fine-grained memory,
    which the sender's L2 doesn't hold, so a release at the device's scope
    orders it: peer.hip's `slot` mode let no wrong word through in 6M
    messages, where a relaxed control did. The writeback (`buffer_wbl2`)
    costs what the L2 holds dirty: 2.1 µs a message with other teams
    writing, nothing with a clean L2. `PutPeer` and `LeavePeerQueue` now
    release at the device's scope for such messages (`PeerRelease`);
    messages with a copy in the send pool keep the system scope. rounds.m
    and the SERGHEI port's strips didn't change (43.8 → 42.1 µs a round;
    0.869 → 0.870 ms a step), as their L2s are nearly clean or their rows
    go through the pool. Left from H1: credits to skip the slot's sequence
    load, and the cached route's 1.5 µs.

  A stream of 20000 arrays on ROCR GPUs 4,6 (recv scratch program), µs a
  message at the receiver, after each change: 1 element 16.4, 15.1
  (slot), 14.4 (copies), 12.6 (blocks), 11.5 (heads), 10.9 (acquire); 12
  elements, through the pool, 19.5, 17.7 (copies), 15.6, 14.5, 14.1.

  The benchmarks of the previous item, the old runtime and the new
  measured the same afternoon:

  | Stream | Before | After |
  | --- | --- | --- |
  | One sink, 1 word (at the receiver) | 17.0 | 11.3 |
  | One sink, 1024 words (at the receiver) | 22.8 | 19.9 |
  | Two sinks, 1 word (at the sender) | 13.8 | 9.8 |
  | Two sinks, 1024 words (at the sender) | 15.8 | 15.5 |

  gpu-link, µs between arrays of 1 word: `A>B` 17.0 → 11.8, `A>Bx4` 22.9
  → 13.3, `A<>Bx4` 23.4 → 13.6, `A>A` 15.8 → 14.6; `A>A` of 1024 words
  15.1 → 11.2. gpu-pairs: `AB*4` ping of 1 word 298 → 212, `A-B` stream of
  16 words 66.5 → 51.3. Rows of 65536 words and more seemed slower in
  some runs; the two runtimes' gpu-pairs run in turn, three times each,
  were as fast at 16384 to 262144 words, and at 2^20 the new one's runs
  fell in the old one's spread.
- *The reaper's count of an ended kernel.* A full run of the tests
  failed once in three in peer-sends-two-gpus.test: "3559 messages went
  directly between GPUs, and -3000 of their copies were not given
  back". The reaper took the ended kernels off their list under the lock,
  but added their counts to the ended kernels' sums only after it had
  reaped the processes, without it; the program's end, which waits for
  the processes, could count in between, and miss the flood's sending
  kernel and its 3000 copies. With the reaper made to sleep in that
  window, the old runtime lost the counts every time. The reaper now adds
  them as it takes the kernels (`CountEndedPlace`), and
  `PlaceMessageBlocks` reads its sum under the lock as well.
- Left: the receive's result cell, `message(A)`, allocated and freed
  for each message even when the program only takes it apart; the
  route's check, about 1 µs; and on one GPU, a receiver frees the
  sender's blocks into its own cache, which fills, while the sender's
  empties and goes to libc for each block (`A-A` and the one-GPU
  streams gained least).

**The local queue's state in one word.** *Fixed 2026-11-15.* `OpenQueue`
stored `closed` and then `incarnation`, and `EnterQueue` loaded
`incarnation` and then `closed`. A sender to the slot's previous process
that loaded the old incarnation before the second store, and `closed`
after the first, found the queue open at its incarnation and put its
message there, for the next process; it also set the queue's `kind` to
its own messages'. Only the slot's next process after the sender's target
can get such a message: every later one has a newer incarnation, which
the sender rejects.
- *Not rare.* test/CodeGen/process-stale-sends.m starts, each round, a
  target that ends, a sender that keeps sending to it, and then a fresh
  process in the target's slot, to which nobody sends. On gfx90a, with the
  two words, about one round in ten gave the fresh process a word (426 of
  4000 rounds, on ROCR GPUs 5 and 7; 69 of 300 in the test); with a sleep
  between the stores, every round. With the fix, 0 in 4000, with or
  without the sleep.
- *The fix,* as the peer queue's (step 4): `ProcessQueue::state` is the
  incarnation shifted left with 1 while the process runs. `OpenQueue`
  stores it once, `CloseQueue` clears the bit, and a sender wants exactly
  `incarnation << 1 | 1`.
- *A stale sender looks first.* `EnterQueue` loads `state` before it
  counts itself in: if its process has ended, which is final, it leaves
  `senders` alone, which the slot's later processes wait on as they close.
  Measured, this did not change the test's time.

**Open.**

- Whether a process that only receives from peers should look at the host's
  ring less often.
- The send pool's size, and whether it should grow on demand.
- How processes whose GPUs have no link between them (Frontier's GPU pairs
  with none) route: through the host, or relayed through a GPU that has
  links to both. That belongs with the model of Topology, step 2.
- How the user's note on nodes, a NIC on PCIe Gen4 ESM to one GPU, fits:
  the route's end becomes a proxy that posts the NIC's operations, while
  the GPUs keep the same send, queue and pool protocol.

## Failure: monitors across nodes and places, and recovery in place

Proposed 2026-11-22, from a discussion with the user, and agreed the same
day with the recommendations below: the fence refuses a down node, the
reasons are typed, `stop` comes in step 1, and D3 is an experiment in the
Monte Carlo plan. The demos are programs of their own, not options of the
existing benchmarks, so that those keep measuring with no bookkeeping. The
aim is a computation that goes on while processes, GPU kernels,
nodes and connections fail at random, and whose answer is bit for bit the
answer of a run without failures.

**Why.** In MPI a failed rank usually ends the whole job. ULFM, MPI's fault
tolerance proposal, is not in the standard most codes use, so the usual
answer is to checkpoint the whole job and restart it, which costs more as
jobs grow and failures become routine. Monitors allow recovery in place: a
coordinator that sees a place's `down` gives its work to others. Mercury's
determinism makes the recomputed work identical, given random numbers keyed
by the work (a particle, a tile), not by who computes it.

**What exists** (design document, Exceptions, links and monitors):
- Monitors on one node, with typed `down` messages into a mailbox the
  watcher chooses. Monitoring an ended process gives `down` at once.
- Monitors of GPU processes (2026-11-11): each has a record on the host,
  never run, which owns its mailbox, so `monitor` and `demonitor` are host
  operations. A GPU process's end reaches the host through
  `rpcProcessEnded`, which it needs anyway, so monitors cost the device
  nothing.
- Nodes over TCP (Remote handles and TCP): per-pair order, ticks after
  Erlang's (`MERK_TICK_TIME`, 60 s), and a node id chosen at random each
  run, so a restarted node is a new node.
- Receives with a timeout, on the host and on a GPU.
- Links left out, as two monitors give the same; supervisors as library
  code over monitors.

**What is missing:** monitors across nodes, and with a watcher on a GPU,
which report "not supported yet" (Before the collector); the delivery
contract, an open question in the design document (Distribution, "Remote
mailboxes, sendability and failure"); reporting a GPU fault instead of
ending the program; and ending a process from outside.

### The design

**1. The contract, Erlang's.** Messages between a pair of processes arrive
in order. When a connection is lost, messages in flight may be lost, but
every monitor across it fires with the reason `noconnection`. Either a message
arrives or its watcher is told. A target's `down` is sent after its last
messages on the same connection, as a process closes its mailboxes before
it tells its monitors. So after a `down`, nothing more comes from that
process, which makes merging results simple.

**2. `noconnection` does not mean dead: the fence.** A partitioned node may go
on running and reconnect, and its old processes may still send results that
a coordinator has given to others. Two ways out:
- *Refuse the node once it is down* (recommended). After a node's `down`,
  this node refuses connections from that node id. The cut-off node must
  restart, which gives it a new id, a new incarnation. It is Erlang's
  `dist_auto_connect once`, made for this partition problem. One table of
  fenced ids, checked in the handshake, and nothing per message.
- *An epoch per connection,* in the handles' generation numbers, dropping
  messages from an older epoch. It lets a node rejoin without restarting,
  but every message carries and checks the epoch, and a process on the
  rejoined node does not know that its peers count it as dead.
- Either way, the cut-off node sees `noconnection` for its peers too, and a
  program's supervisor may end it. Neither removes the duplicates that
  backup execution makes on purpose (5).

**3. Typed reasons.** `down_reason` is abstract today, with `reason_text`.
Recovery has to tell the cases apart:
```mercury
:- type down_reason
    --->    normal
    ;       noproc              % the target had already ended
    ;       failed(string)      % an uncaught exception or a stack overflow
    ;       killed              % ended from outside, (4)
    ;       kernel_ended        % another process of its GPU kernel failed
    ;       noconnection.       % the connection to its node was lost
```
The names are Erlang's for a monitor's `DOWN` message, but for
`kernel_ended`, which Erlang has no case for, and `failed`, where Erlang
gives any term, as `{badarith, Stack}`; the text becomes the exception once
exceptions can be caught. Erlang's `shutdown` and `{shutdown, Term}`, an
orderly stop that a process may see and tidy up after, come with
supervisors.
`kernel_ended` keeps a supervisor from blaming the wrong process: a trap
ends a whole kernel, so the GPU processes in it end together. A recovery
policy treats the kernel as the unit that fails.

**4. Ending a process from outside: `process.stop(Mailbox, !IO)`.** It ends
the process owning the mailbox with the reason `killed`, as Erlang's
`exit(Pid, kill)` does. That is safe because a process's stack and heap go
as a whole, with nothing shared left half changed.
- *On the host:* a flag the process reads where preemption already checks,
  as lowering the heap limit forces the slow path. It waits until the join
  inside a parallel region, until the return of a foreign call, and until
  the end of a send, which is all or nothing.
- *On a GPU:* a flag in device-visible memory, read at each poll of a
  mailbox. A process in a long loop between polls sees it only if the
  compiler adds a sampled check at the loop's back edge (6). A forced end
  ends the whole kernel, with `kernel_ended` for the others. Whether a
  kernel can be ended without ending the OS process is a probe (7).
- With backup execution (5) stopping is rarely needed for the answer, only
  to get GPU slots back, so it can be slow.

**5. Slow or dead: do not decide.** A slow process and a dead one look the
same from outside (Chandra and Toueg: every failure detector is unreliable).
So correctness does not depend on telling them apart:
- *Results are keyed* by their unit of work (a tile, a batch, a cycle), and
  the coordinator keeps the first and drops the rest. Then a late result
  after a reassignment is harmless.
- *Backup execution,* as MapReduce's backup tasks: when a unit is late, give
  a copy to another place and take whichever answer comes first. Failures
  and stragglers then take one path, and a slow GPU is one more imbalance.
- *The protocol is the heartbeat.* Steal requests, halos and results already
  flow, and the protocol knows when one is late better than a generic
  heartbeat does.

**6. Heartbeats, later and only if needed.** A beat slot per GPU process,
written at a poll if 250 ms have passed by the device's constant clock
(`s_memrealtime`, `__builtin_readsteadycounter`), and read by a host thread.
Estimated at about 1% of a poll; to be measured before it goes in. A beat
says "polled recently", not "healthy", so a long loop between polls needs a
sampled back-edge check, the one place this could cost in tight loops. The
same check reads the stop flag (4). Between nodes, the ticks exist already.

**7. GPU faults.** A trap or memory fault calls the queue's error callback,
`AMDGPUQueueTy::callbackError` in the fork's plugin, which drains the RPC
work the device pushed first, reports, and then `FATAL_MESSAGE` ends the OS
process. ROCr also aborts on a GPU memory fault unless a handler for
`HSA_AMD_GPU_MEMORY_FAULT_EVENT` is registered. To recover:
- the callback reports to the Merkurius runtime, through a hook, instead of
  ending the program; the runtime marks the queue dead and fires
  `kernel_ended` for every GPU process of that kernel, and the next kernel
  gets a new queue;
- *probes first:* whether the device stays usable after one queue's trap,
  and after a memory fault. Not on the gfx1030, which drives the display
  and whose resets log the user out; on the gfx90a system, with the user's
  leave;
- *if the device does not recover,* a real GPU fault ends the node's OS
  process, which other nodes see as `noconnection` and recover from. The
  design works either way, and the demos inject clean ends with a fault's
  reason (8), testing real traps apart.

**8. The fault injector,** outside what the program supervises, seeded, its
schedule written to a file that a later run replays exactly:
- *in the runtime,* enabled by `MERK_FAULTS` (a seed, the mean time between
  failures, the kinds): a thread that, at exponentially distributed times,
  ends a random process of a named kind (`failed("injected")`), ends a GPU
  kernel's processes together (`kernel_ended`, through their stop flags,
  not a real trap), or drops a connection and refuses its frames for a time
  (a partition, which tests the fence);
- *in a harness script,* `kill -9` of a whole node's OS process.

**9. Monitors across nodes,** in `runtime/node.cpp`: `monitor` and
`demonitor` frames to the target's node, which keeps a proxy on the
target's list and sends a `down` frame, with the reason, when it ends. The
watcher's node keeps the function and fires every monitor across a lost
connection with `noconnection`. The function is applied by the receiver as
now. A remote target that has already ended gives `noproc`.

**10. A watcher on a GPU.** A `down` for a mailbox a device receives from
goes through the host's ring to the device, as any host-to-GPU message.
The host applies the function first, since device code cannot run a host
closure. That costs nothing of what made applying it in the ending process
wrong (Monitors as implemented): the host's runtime thread is not the
ending process. The result must be flat, as every message to a GPU is.

### The demos, simplest first

- **D1, Mandelbrot tiles on one node,** a new program beside
  `benchmarks/mandel/mandel-places.m`, whose plain run it is measured
  against. Tiles have no state, and the checksum is deterministic already.
  The host, the coordinator, monitors its places, keeps what each was given
  and has reported, and gives a dead place's tiles back out. First with
  places at the host, then GPU places with injected ends, then a whole
  kernel's end. It tests monitors, the coordinator and the injector alone.
- **D2, several nodes on this machine.** Three or four nodes as OS
  processes over TCP on localhost, with `kill -9` and dropped connections.
  The partition case tests the fence, where duplicates would otherwise
  appear. It needs no other machines; the gfx90a system's 8 GPUs give real
  places later.
- **D3, Monte Carlo transport** (merkurius-mc, a new experiment in its
  plan). Particles cross domains during a cycle, so re-tracking a dead
  place's particles would send some twice. The unit of recovery is the
  cycle: each place's starting census is mirrored on a buddy place, and on a
  failure everyone rolls back to the cycle's start and runs it again, with
  the dead domain reassigned. At most one cycle is lost. The counts are
  integers and identical whoever tracks which particle. The scalar flux is a
  float sum, which depends on the order of the adds; identical only with
  fixed-point tallies or a fixed order of reduction.
- **D4, SERGHEI's shallow water on several GPUs** (planned 2026-11-25;
  merkurius-serghei-swe, docs/INPROGRESS.md, Fault tolerance). Its strips
  carry state from step to step and trade halos, unlike D1's tiles. The
  answer does not depend on the split, so after a loss the survivors share
  the world, as the port's dynamic rebalancing does already. Checkpoints in
  two levels: each GPU to its own host over PCIe, idle while the halos go
  over xGMI, then each host to a buddy host. Global rollback first, then
  only the lost strip replaying from logged halos. It needs asynchronous
  moving sends to the host (step 12).
- **Later, UTS:** a stolen subtree lost with its thief must be recomputed
  from its root, which needs a record of steals not yet answered.

**What to measure,** in the design document's Measurements:
- *the check that matters most:* the answer equals the failure-free run's;
- time to solution against the failure rate, from none up to aggressive;
- recovery latency, from the failure to the work being given out again;
- work recomputed;
- the cost of the bookkeeping with no failures, which should be near zero.

**The baseline: checkpoint and restart,** as MPI codes do it: on a failure
the job stops, restarts and loses everything since its last checkpoint.
Modelled, with Young's interval, √(2 × checkpoint cost × MTBF), and Daly's
correction at high rates, from measured parts: this program's own restart
(start-up, GPU initialisation, loading images) and the time to write and
read its state. The result is a curve: restarting costs more and more as
failures get frequent, while recovery in place should stay nearly flat.
ULFM in Open MPI 5 is the stronger comparison, if a reviewer asks.

**Prior work to check before any claim of novelty:** Erlang/OTP
supervision; ULFM; Charm++'s double in-memory checkpoints on buddy
processors (the buddy census of D3 is theirs); MapReduce backup tasks; Spark
and Ray lineage reconstruction; Legion's resilience work. What may be new:
typed monitors over GPU processes in persistent kernels, and an answer
identical by construction.

### Later: when GPUs message each other directly

Once GPU processes send to each other through rings in peer memory (Direct
sends between the GPUs of a node; One message transport, with backends),
the host is out of the data path, and failure needs more than monitors.
Sketched for a later stage:
- *The host keeps the control path.* It opens and closes routes and owns
  the monitors, so a fault still reaches it first (7), and it tells the
  surviving GPU processes with `down` messages into their device mailboxes
  (10).
- *A route's state word* in device memory, which the host sets to closed
  when either end dies. Every wait on a peer, for a credit, a slot or a
  collective's flag, also reads it, so a survivor never spins forever on a
  dead peer. That is the fence between GPUs. A collective then ends with an
  error instead of hanging, which RCCL's device API, with only a timeout,
  does not give.
- *Memory outlives its writers.* A dead kernel's rings stay mapped until
  every peer route to them is closed, so a late write lands in memory
  nobody reads, not in reused memory. A slot's sequence word is written
  last, so a sender dying mid-write leaves a slot the receiver discards.
  This is the rule already set for pulls (Large messages: push, and who
  frees).
- *Between hosts,* revoking the dead node's memory registrations makes its
  NIC's late RDMA writes fail, a hardware fence in place of the
  connection's.
- *Stealing by atomics on a peer's queue:* a thief that dies takes the
  items it stole. The victim keeps a record of steals not yet answered and
  gives them back out on the thief's `down`, as a coordinator does for a
  dead place.
- *Detection:* peers notice a late halo or result first, and report to the
  host's directory, which decides (5).

### Steps

1. **Typed `down_reason`, and `process.stop` on the host,** with tests.
   Done 2026-11-22 (design document, Exceptions, links and monitors). A
   stack check comes only at a cycle's procedures and in loops, so a stop
   is also checked at the start of a send, a receive and a spawn: a stopped
   process then affects no other. Found on the way, fixed first: a
   monitor's message that is a constant was counted as held for ever.
2. **Monitors across nodes and the fence,** tested with two and three nodes
   on localhost, including a connection lost while messages are in flight.
   Done 2026-11-22 (design document, Exceptions, links and monitors, and
   Remote mailboxes, sendability and failure, which answers the open
   question about delivery). `stop` crosses nodes too. Found on the way:
   step 1's `stop` compared a handle's node with itself, as the handle's
   parameters hide the node's own id, so another node's process was never
   reported as unsupported.
3. **The injector,** in the runtime and a harness, with replay. Done
   2026-11-22 (design document, Exceptions, links and monitors). A
   process's kind is its spawn mailbox's message type, as the runtime keeps
   no name for a process. A partition silences a connection until the
   ticks lose it, so it ends in the fence; one that heals is not possible
   with refusing a lost node's id. `kernel` waits for step 4.
   - *Fixed 2026-11-23,* as `CodeGen/process-faults.m` failed under load
     (`runtime/faults.cpp`). A replay dropped a fault whose process a
     supervisor had not restarted yet at its time ("found no target"): it
     now waits until that process is spawned; one that has ended is still
     no target. And a schedule's last line was sometimes written twice:
     `exit` flushes every stream without its lock, at the time the
     injector flushed its line, so the schedule is unbuffered. The test
     takes `noproc` as a worker's down too, as a fault can hit a
     restarted worker before its supervisor monitors it. 96 runs, 24 at a
     time, pass.
   - *Fixed 2026-11-24,* as `Benchmarks/mandel-recover.test` failed once
     under a full lit run: its lost place ended `noproc`, not `injected`.
     The fault hit place 1 between its spawn and its monitor, as a 5 ms
     pause there showed in every replay of a fault at time 0. The program
     treats the down as a loss either way, so the test now takes both.
     `spawn_monitor` would close the window; it stays deferred while
     taking `noproc` as a down is enough.
4. **D1 at host places, then GPU places:** the stop flag at polls, a
   kernel's processes ended together, `kernel_ended`. Built 2026-11-22,
   and passing at host places and on the gfx1030
   (`CodeGen/process-stop-places-gpu.test`,
   `Benchmarks/mandel-recover-gpu.test`). On the GPU, 40 frames of 512
   pixels square kept mandel.m's checksum with 8 places stopped, and with
   3 kernel ends of 4 places each. All 118 GPU tests pass, one at a time
   (439 s). Step 4's code first hung `process-library-errors-gpu.test`,
   though it never ran: it moved the code of `merk_device_place`, whose
   lanes 1-31 waited for lane 0's `RunProcess`, which a process that
   never ends made noreturn. The fix went into the commit that brought
   the wait, with `CodeGen/process-endless.m`. Done: `compare-recover.sh`
   finds no cost in monitoring places or in losing one, and about 8 ms in
   an ended kernel (design document, Measurements, Recovering places).
   - *A GPU stop ends one process, not its kernel,* unlike (4) above.
     `PlaceSlot` gains a stop word, which the host sets to the process's
     incarnation, so that it never hits the slot's next process. The
     process reads it in its receives: at once in each that finds no
     message (`Wait`'s failed polls, `DirectReceive`'s looks at the host),
     and every 64th time in one that finds its message, so that a receive
     served from its queue in GPU memory does not pay a read of host
     memory each time. If the word is its own, it ends there as at the end
     of its body (`EndProcess`, shared with a normal end): its worker
     teams stop, its blocks and queues go, and `rpcProcessEnded` says it
     was stopped. Then `s_endpgm` ends its wave, as unwinding a GPU stack
     is not possible, and the slot is dead (`kPlaceDead`): no process
     runs there, and its team is no worker team, until the kernel ends.
     The others run on, so no `kernel_ended` is needed for a stop. The
     host fires the record's monitors with the stop's reason. A loop
     between receives runs to its end; the back-edge check (6) waits for
     a need.
   - *A dead slot stays dead while its kernel lives,* and a kernel ends
     only with its last live process, so on a GPU where a recovering
     program always keeps some places alive, every stop takes a slot for
     good, and every team with a dead slot stops being a worker team
     (`ReserveWorkers` takes only whole free teams). Reasoned, not run: on
     the gfx1030's 80 teams with 4 places, a respawned place finds no team
     for its loops after about 150 stops in one kernel, about 16 s of
     `compare-recover.sh`'s faults; before that, each respawned place has
     fewer workers. `kernel` faults give the slots back. The errors of a
     full kernel say how many slots are dead (they said "they are all
     running" before, found 2026-11-22). The fix is that a stop returns the
     wave to its slot loop, which the way out of a process that exceptions
     need gives (Exceptions, below); decided 2026-11-22 to fix it that way
     rather than on its own, as stops are rare. *Fixed 2026-11-23*
     (Exceptions, step 3): a stop jumps back to the slot loop, and the slot
     takes another process; `kPlaceDead` and `kDeadSlot` are gone.
   - *`kernel_ended`,* the injector's `kernel`: every process of a random
     GPU's kernel gets its stop word with that reason, as a trap would end
     them all. The kernel ends when its last process does, and the next
     spawn starts a new one with no dead slots.
   - *Stops of GPU processes from other nodes* reach them as any stop;
     the warning that ignored them is gone. A GPU process registers with
     the injector at its spawn, by its message type, as a host process.
   - *D1,* `benchmarks/mandel/mandel-recover.m`, mandel-places.m's pool
     policy with a coordinator that keeps each place's chunk, monitors the
     places, gives a dead place's chunk back out ahead of the tiles not yet
     given, and starts a new place in its number, up to `MANDEL_RESTARTS`.
     A place's reports carry its incarnation, and an ask its frame, so a
     report from an ended place, or a late ask from a place started in the
     middle of the previous frame, is dropped. At host places, 400 seeds
     with faults every 2 ms on average, and five seeds of 24 frames of 256
     pixels square with 68 to 85 places lost, each gave the plain run's
     checksum; valgrind is clean, and no message is left.
   - *Found on the way:* the first coordinator answered a late ask too,
     which gave one place two chunks and lost the first: the frame never
     ended. `list.det_replace_nth` and `replace_nth` were missing from the
     library; they are mmc's.
   - *Replay* misses some faults of a run with restarts: a fault names a
     process by its number in spawn order, and a restarted place's spawn
     comes at a time that differs between runs, so the process a fault
     names may not exist yet at its time. As documented for step 3.
5. **A watcher on a GPU** (10).
6. **D2,** several nodes, partitions. *Built 2026-11-25:*
   `benchmarks/mandel/mandel-nodes.m` is `mandel-recover.m` with its places
   on worker nodes, OS processes on this machine over TCP. The coordinator
   listens and prints its port; each worker joins it and spawns places when
   asked. A place's `noconnection` means its node is lost, and the place is
   spawned again on a live worker, or at the coordinator when none is left.
   A worker that loses the coordinator, as when it is cut off, stops its
   places and ends. `utils/faults/kill-nodes.py` gained `--spare`, a node
   never killed, and `--port-from`, a node whose printed port the others
   are given.
   - *Results* (`test/Benchmarks/mandel-nodes.test`): with no faults, with
     two and with all three workers killed with `SIGKILL`, and with two
     workers cut off by the coordinator's partitions, the checksum is the
     plain run's, at -O2 and -O0. Every node that is not killed exits with
     0, a cut-off worker too, and no message is left at the coordinator.
     The same holds with every node collecting at each allocation and
     checking its roots.
   - *Found on the way,* each fixed with a test of its own, the last four
     by that GC check and the codegen oracle run with it: a phi of casts
     of heap pointers crashed the rewrite (`LiftCastPhis`); ListLiveRoots
     kept pointers to calls it had replaced; a phi of a field's address in
     two cells was listed as a cell of its own; once left out, nothing kept
     its cells (`SinkMergedOffsets`); and a pointer read from a select of
     static terms had no type. The IR entry, `-fdebug-dump-statepoints` on
     LLVM IR, and `-mllvm` came out of these.
7. **GPU fault probes and the plugin's hook** (7), on the gfx90a system,
   with the user's leave. The host must also close a trapped kernel's peer
   queues: the kernel never closes them, so a sender on another GPU still
   finds the queue open, and spins once its slots are full (`PutPeer`).
   Injected stops close their own.
8. **D3** in merkurius-mc.
9. **Heartbeats and back-edge checks** (6), only if D1 to D3 need them;
   measure their cost first.
10. **The baseline model,** with its measured parts, and the curves.
11. **GPU-to-GPU fault tolerance** (Later, above), once GPUs message each
    other directly.
12. **Asynchronous moving sends of large arrays to the host,** for D4's
    checkpoints (planned 2026-11-25). Today a GPU process's send of a large
    array (`SendArrayThroughHost`) waits until the host has copied all of
    it by the copy engine, 512 KiB at a time (`SendArrayFromDevice`): about
    7–10 ms for 25 MB at the 2.4–3.8 GB/s measured on gfx90a. The copy runs
    on the offload plugin's one RPC server thread, which serves every
    device, so every GPU's RPCs wait behind it.
    - *A send that is the array's last use* (`moves`) hands its block
      over: the device posts the address and goes on; the host copies by
      the copy engine in the background, off the server thread, and gives
      the block back on a return ring, as peer copies do. Nothing else
      refers to a moved array, so nothing changes it while it travels.
    - *The pinned chunk is the message,* not copied once more into the
      mailbox, as `SendTo` does now.
    - *Only large messages:* below a crossover, measured per GPU, the
      bookkeeping of a background copy costs more than the copy, and small
      messages go as now.
    - *Order:* a send takes its place in the receiver's mailbox when it is
      made, and the copy fills it in later, so a smaller message sent after
      it cannot overtake it. The peer queues keep order the same way: the
      slot is taken at the send, and the receiver copies from it.
    - *Memory for messages in flight:* a send takes what it needs before it
      returns: the pinned chunk, the send pool's block, the receiver's
      arena space. No message is dropped for want of it. Hardware copies do
      not lose data under load; a busy copy engine queues the next copy,
      and no hardware queue is made per copy (the GPU resets seen came from
      oversubscribed compute queues). The pinned chunks and copies of at
      most 512 KiB stay, which avoid the plugin's stall on copies of more
      than 1 MiB from memory it did not pin.
    - *The user's points, 2026-11-26:*
      - *A copy error as a fault is configurable.* Sends are not blocking,
        so the language gives a sender no way to know whether one worked,
        and a failed copy is not part of the language now. Today
        `SendArrayFromDevice` calls `Fail`, which ends the program.
      - *Throttling is the program's,* by communicating with the other
        processes, not a policy of the runtime. But the program must know
        the condition: why its messages are not getting through, such as
        no memory for messages in flight, or copies failing.
    - *Decided by the user, 2026-12-06: a send never fails its process.*
      As in Erlang, where a send to a pid never fails and a message to a
      dead process is dropped, a send whose copy fails drops the message,
      and the sending process goes on. Today's `Fail` in
      `SendArrayFromDevice`, which ends the program, goes, on every path,
      not only the asynchronous one. Throttling is the program's, by
      synchronising its processes, as acknowledgements or credits; the
      runtime does none. A send with no memory waits, for at most 100 ms, and
      drops are counted (both below). Reports to a process that subscribes,
      as Erlang's `system_monitor` gives `busy_port` and `busy_dist_port`,
      wait until a program needs them; the proposal below is kept for
      that.
    - *Decided 2026-12-06: a failed copy breaks the route.* A drop alone
      would let a later message from the same sender to the same receiver
      arrive without the earlier one, the surprise of distributed Erlang,
      where "if B arrived, A arrived before it" fails when a connection
      breaks and is made again (Svensson and Fredlund, "Programming
      Distributed Erlang Applications: Pitfalls and Recipes", Erlang
      Workshop 2007). So a failed copy closes the route from that sender to
      that receiver: the message and every later one on it are dropped,
      and both ends' monitors get a `down`, as for a node that is refused
      once it is marked down (Decided 2026-11-22, above). Order then holds
      for whatever arrives, and the sender still never fails: it learns of
      the loss by its monitor, and may open a new route by spawning or
      looking up the receiver again.
    - *Decided 2026-12-06: a send with no memory waits, but not long.* A
      send that finds no memory for a message in flight, the pinned chunk,
      the send pool's block or the receiver's arena space, waits for it, as
      Erlang suspends a sender on a busy distribution port, for at most
      `MERK_SEND_WAIT_MILLISECONDS`, 100 by default. A send that times out
      has failed: the message is dropped and the route breaks, as above.
      The bound is there because a wait can be a deadlock: two processes
      that send each other large arrays, each waiting for space in the
      other's arena, which frees only when the other receives. 100 ms is
      about ten times the longest copy (25 MB at 2.4–3.8 GB/s on gfx90a,
      7–10 ms), so ordinary contention does not reach it, and a deadlock
      shows within a tenth of a second. The r11 probes measure how long
      sends wait under D4's checkpoints, to check the default. A shortage
      longer than the bound closes a route that would have recovered; the
      program sees the `down` and may open it again, and a program that
      synchronises its sends, as throttling is its own, stays far from it.
    - *Drops are counted,* per route, and printed with `MERK_ROUTE_STATS`
      beside the routes: visible when looked for, free otherwise. Erlang
      reports a send to a dead process only to its tracer
      (`send_to_non_existing_process`), and messages lost on a broken
      connection only as the break, a `DOWN` with reason `noconnection` or
      a `nodedown`. A route's `down` here is the counterpart, for the route
      that lost a message rather than a whole node.
    - *Erlang's experience, checked 2026-12-06:* nobody asked for a send
      that fails. The complaints were unbounded mailboxes, met by flow
      control in library code (RabbitMQ's `credit_flow`, PO Box), as here;
      a large message holding back the small ones on the one connection
      between two nodes, fixed by fragmenting distribution messages in
      OTP 22, which this step is the counterpart of; and priority, added
      opt-in by EEP 76 in OTP 28, a priority alias whose flagged messages go
      ahead of the queue. Here priority needs no change to send: a process
      gets it from separate mailboxes, one for urgent messages, which its
      receive takes first (the user, 2026-12-06).
    - *Proposed, to decide with the user:* the runtime reports such
      conditions as typed messages into a mailbox the program chooses, as
      monitors report a `down`. A copy error is then fatal (today's
      behaviour) or reported, as configured. While there is no memory for
      a send, the sender still waits, as a full peer slot makes it wait
      now. That is the last resort that keeps every message, and the report
      lets the program throttle before that happens. Open: the reasons'
      type, whether a condition's end is reported too, and whether a
      reported copy error names the message's target and key.
    - *Tests and measures:* the array untouched while it travels; order
      kept between a large message and a small one after it; the sender's
      time per send against the array's size; other GPUs' RPCs during a
      large send; a send that waits for memory; a copy error, injected,
      reported and fatal.
    - *Hardware that can help* (2026-11-26, from knowledge of AMD's
      hardware and ROCr, not yet probed here; the names are to check):
      - *The copy engines, run asynchronously by the host.* A GPU has
        several, apart from its compute units. `hsa_amd_memory_async_copy`
        starts a copy with an HSA completion signal, and
        `hsa_amd_signal_async_handler` runs a callback on ROCr's thread when
        it ends, off our RPC server thread. Today's `olMemcpy` waits. This
        is most of the step. `hsa_amd_memory_async_copy_on_engine` and
        `hsa_amd_memory_copy_engine_status` choose the engine, so that one
        could be kept for background copies and never queue ahead of
        urgent messages. MI200 GPUs may have separate engines for xGMI and
        for PCIe, so that copies to the host would not compete with copies
        between GPUs.
      - *The GPU writing into host memory itself.* A store to pinned host
        memory is posted: the lane does not wait for it. Many lanes reach
        near the link's speed: 6.5–9.8 GB/s with 1024 lanes, against 5–24
        GB/s for the copy engine (Messages between GPU processes on one GPU,
        item 4, the HIP probe). A process's
        worker teams could write a snapshot straight into a host ring while
        its loops run, and the host only takes a notice. It costs compute
        units, and it works on the gfx1030 too, where the copy engine is
        not used for sends.
      - *Interrupts instead of polling.* A kernel can raise an interrupt
        (`s_sendmsg`) that wakes a host thread waiting on an HSA signal, so
        the host could sleep until a transfer is posted or done. The libc
        RPC server polls.
      - *Coherent memory on the gfx1030.* Its release does not write the
        L2 back, so the copy engine could read stale words. Arrays to be
        sent could be made in fine-grained memory, which the copy engine
        sees without a write-back, at the cost of slower writes while the
        array is built.
      - *Not of use here:* RDMA from the GPU to the network card (the links
        between hosts are TCP only); the CPU reading GPU memory through the
        PCIe window (slow reads); the GPU programming a copy engine itself
        (possible in principle, but ROCr does not support it, and a mistake
        there would risk the device).
    - *Recommended:* the host runs the copy on a copy engine with ROCr's
      asynchronous calls and a completion callback off the RPC server
      thread, if it can on an engine kept for background copies. The GPU
      writing into host memory is the fallback for the gfx1030.
    - *Probes first:*
      - on r11, with the user's leave: how many copy engines a gfx90a has,
        and whether copies to the host slow the halos over xGMI;
      - on r11: how fast worker teams write into host memory, and how much
        that slows the loops;
      - on r11: whether keeping an engine for background copies works;
      - on the gfx1030, with its CU mask: the copy engine reading an array
        made in fine-grained memory, and how much slower building it is.

**Decided 2026-11-22:** refusing a down node, not epochs; typed reasons;
`stop` in step 1; D3 in MC-transport-plan.md, with these steps as its
milestones; separate programs for the demos.

## Exceptions

Started 2026-11-22, at the user's request; agreed the same day, always
on, with no flag, as a program that does not call `try` pays nothing.
Before step 1, `library/exception.m` only declared, and a library error,
such as a division by zero, reported the exception and ended the process,
or the program in `main` (`runtime/exception.cpp`); nothing could catch
one. The design document's plan (Code generation, 5) was LLVM's zero-cost
tables, `invoke` and landing pads; this design takes another way, below.

A second reason to do them now: a stopped GPU process leaves a dead slot
(Failure, step 4), as its wave cannot get back to its slot loop from deep
in the process's body. A stop that leaves a process as an exception would
lets it, and a slot is reused at once.

**What Mercury asks** (library reference, exception): `throw(T)`, which is
`erroneous`; `try`, `try_io`, `try_all` and `finally`, which call a closure
and give `succeeded(R)`, `failed` or `exception(univ)`, and are
`cc_multi`, as which exception comes out depends on the order of
evaluation; `rethrow`; and the errors the library throws, as
`software_error` and `domain_error`, which code may catch too. An uncaught
exception ends its process with `failed(Text)`, already the reason today,
and the program in `main`, as now.

**Proposed: a jump to the innermost `try`, saved by the runtime.**
- *`try` is a runtime call* that saves where to come back to, as
  `setjmp` does, pushes it on the process's list of handlers, and calls the
  closure. Coming back normally, it pops the handler and gives
  `succeeded` or `failed`; coming back by a throw, it gives `exception`.
  The save is in the runtime's C, not in Mercury code, so generated code
  has no call that returns twice, and the statepoint of Mercury's call of
  `try` relocates its roots as at any call: the frames between the handler
  and the throw are dropped whole, and hold nothing the collector needs.
- *`throw` is a runtime call* that takes the innermost handler of the
  current process and jumps to it, as `longjmp` does, with the univ. With
  none, the process ends as an uncaught exception does today.
- *The cost* is a save of the callee-saved registers and a push at each
  `try`, which is rare; nothing at calls, and nothing in code with no
  `try`.
- *No root only in a callee-saved register across a call.* The jump
  restores the callee-saved registers from the save at `try`, so a root
  kept only in one would come back with its old address after a
  collection between the `try` and the throw. Today none is: LLVM's
  statepoints keep every root in a stack slot, which the collector updates,
  by their defaults `max-registers-for-gc-values=0` and
  `fixup-allow-gcptr-in-csr=false`, which merkc does not change. Turning
  either on for speed would break a catch after a collection; a test
  collects between a `try` and its throw. Tables would not have this rule,
  but cost more elsewhere: calls that can throw lose `nounwind`, an
  `invoke` cannot be `musttail`, and a statepoint on an `invoke` keeps
  values alive into its landing pad. A throw is a jump, constant time,
  where tables decode each frame's call frame information.
- *What a jump crosses* must hold nothing that needs undoing: the
  runtime's C++ calls back into Mercury holding no lock and nothing with a
  destructor, and a `foreign_proc` that may call Mercury is C. A throw out
  of a parallel or target region ends the program, as the design document
  says, since libomp's team cannot be left by one thread; the handler list
  is per process, and a region's worker sees none of the process's.
- *On a GPU,* the same in the device runtime, for lane 0, which alone runs
  process code: the save is the stack and frame pointers, the return
  address and the callee-saved registers, in a small piece of assembly,
  since the target has no `setjmp`. `RunProcess` keeps a handler of its
  own below every `try`, so a stop, or an uncaught exception, jumps there
  and returns to the slot loop. That ends dead slots (Failure, step 4),
  and lets a GPU process's errors end only the process, as on the host.
  The piece must not block `norecurse` for `merk_place`, or its stack
  becomes dynamic again (`CodeGen/process-kernels.m`), so it cannot be
  inline asm in `merk_place`'s callees.

**Rejected:**
- *LLVM's zero-cost tables.* AMDGPU has no unwinder, so GPU code would need
  another way anyway; the runtime's C++ would need its exceptions on; a
  throw has to unwind frame by frame through `tailcc` frames whose call
  frame information is unusual (Code generation, 7, the reserve); and a
  `musttail` call cannot be an `invoke`. What it saves, the cost at `try`,
  is small, as a `try` is rare.
- *A flag returned from every call that can throw,* as Swift and Rust's
  `Result` do. It costs a test after each such call, everywhere, and
  performance is king.

**Steps:**
1. On the host: `throw`, `try`, `try_io`, `rethrow`, in the library and the
   runtime; library errors thrown as their exceptions, so that a catch
   sees them. Tests against mmc's output.
   - *Built 2026-11-23.* A try calls one of
     three entries in assembly (`runtime/exception.cpp`, x86-64), as a
     closure the library gets from the runtime: for a det or cc_multi
     goal, a semidet or cc_nondet one, and `try_io`'s. So the call is an
     ordinary closure call, with its safepoint and the tail calling
     convention, and code generation knows nothing of exceptions. The
     entry keeps its frame pointer, saves the callee-saved registers and
     the floating-point control words, puts a `TryFrame` at its stack
     pointer on the process's list (a thread's own on a team thread that
     runs no process), and calls the goal. It gives back the value and
     the exception, a univ, or 0, a word that no univ is, which the
     library tests before it allocates. `throw` (`merk_throw`) takes the
     innermost frame, restores the stack and frame pointers and jumps to
     the entry's resume point, which restores the registers. A frame made
     at another OpenMP level is not the throw's: a throw that would leave
     a parallel region ends the program. (Since 2026-12-07 an iteration of a
     host parallel loop whose body may throw catches it with an entry of
     its own, `merk_try_iteration`, and the first in the loop's order is
     thrown again after the join: design document, Loops, "Exceptions".) The collector's walk goes from
     the goal's frames through the entry's to its caller's, by the
     entry's return address (`roots.cpp`, `IsTryReturn`). An uncaught
     exception is reported as mmc reports it, `Software Error: ` and the
     text for a `software_error`, else the value as `io.write` writes it,
     and the same text is the reason, `failed(Text)`, that a monitor of
     the process sees. `univ` is `some [T] univ_cons(T)`, and a
     conversion back compares type_infos (`merk_compare_type_infos`).
     Tests: `CodeGen/exceptions.m` (mmc's output, every mode, nested
     tries, `rethrow`, with a collection at every allocation),
     `CodeGen/process-exceptions.m` (a try around a receive, on one and on
     four workers; an uncaught exception ends its process alone), and
     `CodeGen/exceptions-region.m` (tries in a parallel loop's body; a
     throw out of the region).
   - *Found on the way:* a callee in the tail calling convention pops 8
     bytes above its return address, which its caller gives back, so an
     entry returns with `ret $8` and calls the goal with 8 unused bytes
     below its `TryFrame`; without them the first `try` jumped into the
     stack. `exception` and `univ` were on code generation's list of
     modules not compiled, so their types had no descriptors and a root
     of type `univ` could not be described. `pragma
     no_determinism_warning`, which the library's `try` needs as it is
     declared `cc_multi` and is `det` here, was read but not applied
     (`Semantics/determinism/goals.m`).
   - *The library's own errors,* done 2026-11-23: code generation's checks
     (`merk.throw_if`), the C of `require`, `math` and `float`, and
     `array`'s index check give their text, as mmc reports it uncaught, to
     the runtime's `merk_library_error`, which reads the `software_error`,
     `domain_error` or `index_out_of_bounds` there and throws it, in a univ
     outside the heap; any other text, or a program that links no try, is
     reported as before. The descriptors come from `exception.m`'s foreign
     code (`merk_library_error_types`), which the runtime names weakly, as
     only a program that calls `try` links `exception.m`; naming `array`'s
     links it. Only calls from Merkurius code throw: the runtime's own C++
     may hold a lock, and keeps `merk_uncaught_exception`. A comparison of
     NaNs through a type variable stays a fatal error, as in mmc
     (`CodeGen/exceptions-library.m`, mmc's output). A GPU's code reports
     them as before, as nothing catches there yet (step 3).
     `det_univ_to_type`'s message lacked the two types' names (step 4).
2. `try_all` and `finally`, done 2026-11-23. A det or semidet goal's
   `try_all` is a `try`. A multi or nondet goal's calls the runtime's
   `merk_try_nondet` as a nondet closure, which keeps its TryFrame while
   the goal gives each solution to the continuation, through
   `merk_try_nondet_solution`, as (0, value, 0); a throw gives (1, 0, the
   univ) to the continuation in a tail call, and no more solutions. The
   continuation is `collect_all`'s, a step of `unsorted_aggregate2`, whose
   accumulators are in the slots of the frame outside the try, so the
   solutions before the exception survive the jump, in the order they
   came, as mmc's do. The entry catches an exception of the continuation
   as the goal's, so only that step, which cannot throw, may be its
   continuation; the entry stays private to `exception.m`. The walk steps
   over its frame by `merk_try_nondet_return`, as over the others.
   `finally` is a `try_io`, the cleanup, then a `rethrow` of the goal's
   exception; one of the cleanup's own goes on in its place, as in mmc
   (`CodeGen/exceptions-all.m`, mmc's output, also with a collection at
   every allocation).
   - *Rejected:* a heap cell that the step updates, in a failure-driven
     loop: the collector's write barrier would have to see it, and the
     design document already rejects it for `solutions`. A nondet try
     whose solutions go on to an arbitrary continuation, as a public
     predicate: the continuation would run under the goal's handler.
3. On a GPU: the save and jump in the device runtime; a GPU process's
   uncaught exception ends it alone; a stop goes back to the slot loop, and
   `kDeadSlot` goes.
   - *Built 2026-11-23.* The kernel's whole wave calls `merk_place_guard`,
     which merkc makes (`Lowering.cpp`, `AddProcessGuard`). On lane 0, with
     a process, it saves the stack, frame and base pointers and the exec
     mask in the arena's `ProcessJump`, then calls `merk_place_run`, which
     saves its return address there and calls the dispatch. A stop
     (`StopIfAsked`) or an uncaught exception (`FailWith`, kind 0, which
     sends `rpcProcessFailed` before the text) calls
     `merk_device_jump_back` where only lane 0 is active
     (`ProcessJumpHere`), which restores them and returns from the run's
     call in the guard. `EndProcess` then ends the process with its
     outcome, normal, stopped or failed (`place.h`), and the slot is idle:
     a monitor sees `failed(Text)` with the report's text, and the program
     goes on. The jump skips the restores of the frames it leaves, so the
     guard's call of the run keeps no register
     (`no_callee_saved_registers`), nor the kernel's call of the guard.
     Nothing of this costs a process anything until it stops or fails.
     Tests: `process-library-errors-gpu.test` (each library error ends
     only its process), `process-closed-receive-gpu.test` and
     `process-direct-gpu.test`'s `closed` (as at the host; nothing left
     allocated), `process-stop-places-gpu.test` (`again`: slots reused
     after stops), `mandel-recover-gpu.test`, `CodeGen/process-kernels.m`
     (the guard's attributes; a static stack), `CodeGen/process-endless.m`
     (the guard keeps its return).
   - *Found on the way:*
     - *The whole wave calls the guard.* A VGPR's inactive lanes survive a
       call, as a function that writes them with the whole wave saves and
       restores them; the jump skips those restores. With lane 0 calling
       alone, the other lanes kept the slot's address in a VGPR across the
       call, and a stopped poller left it wrong: a memory fault at the
       program's end (`process-stop-places-gpu.test`, `poller`, with
       MERK_CHECK_DEVICE_MEMORY). With every lane active at the call, the
       kernel spills and reloads all of their values.
     - *The kernel's stack stays static.* The jump's assembly is in an
       external function marked `leaf`, which clang gives only an external
       function, as `nocallback`; FunctionAttrs now takes inline assembly
       in a `nocallback` function, or under `ompx_no_call_asm`, as calling
       nothing, as the Attributor does. clang drops `omp::assume` without
       -fopenmp.
     - *The run is weak,* so that interprocedural register allocation does
       not give the guard's call the run's measured clobbers, fewer than a
       jump's, and in `llvm.used`, so that LTO keeps it so. Being weak, it
       hides from the AMDGPU attributor what it would infer through it, so
       merkc gives it the kernel's bounds, `amdgpu-agpr-alloc=0`, and
       `no_callee_saved_registers` when the kernel has it, and `norecurse`.
       Without the bounds a process's code had 128 VGPRs on gfx90a, not
       256; without the AGPRs' 0 the kernel spilled to an AGPR above the
       process's 256 VGPRs, a wave less.
     - *Out of line:* `EndProcess`, as in the kernel what it needs lived
       across the guard's call and was reloaded in its RPC loops (559
       spills, 1716 reloads in swe-muscl's kernel); and `FailWith`, which
       also takes `merk_process_swe` from 23 spills and 32 reloads to 4
       and 6 on gfx1030.
     - *AMDGPU kept the lanes of SGPR spills in the highest free VGPR* in a
       function with a call that clobbers every VGPR, and so counted every
       VGPR (`SIMachineFunctionInfo.cpp`, `shiftWwmVGPRsToLowestRange`);
       it now moves them down, with their whole-wave save
       (`CodeGen/AMDGPU/wwm-shift-call-clobbers-all.ll`).
   - *Registers,* HEAD (31b2f85f4709) against now, static
     (`gpu-registers.py`): swe-muscl's kernel on gfx90a 256 VGPRs, 0
     AGPRs, 2 waves both, spills and reloads 10/24 against 12/32; on
     gfx1030 252 VGPRs, 4 waves both, 0/0 against 11/15, around the
     guard's call, once a process. process-kernels.m's kernel 67 VGPRs
     against 55 on gfx1030, 64 against 53 on gfx90a.
4. The univ's text for `failed(Text)` and the report on the standard error,
   as mmc prints an uncaught exception.
   - *Done 2026-11-23.* Step 1 already gave both as mmc's: an uncaught
     exception of 10 more kinds (a univ, a pair, operators, a character, a
     negative number, an array, `{}`, `domain_error`, a text of several
     lines, `det_univ_to_type`'s) gives mmc's output, status and standard
     error, but for the header's "Merkurius". What was left was
     `det_univ_to_type`'s message, which names the univ's type and the
     one asked for, as `type_desc.type_name` writes them: the runtime's
     `merk_type_name` (`runtime/write.cpp`) writes a type_info's type,
     qualified by its module but for builtin types, tuples (`{A, B}`) and
     higher-order types (`pred(A)`, `func(A) = R`, `((func) = R)`); an
     equivalence type is what it stands for, as its type_info is. The
     library names a free variable's type by a function whose argument
     is `unused`, as mmc's `type_of`; the univ's value has its own, `in`,
     since a bound argument in an `unused` position is an implied mode,
     a test. `CodeGen/univ-type-names.m` has mmc's output for 16
     conversions, one uncaught.
   - *Not done:* a GPU process cannot call `throw` ("not compiled for the
     device"), nor `try`, and cannot make a univ; its uncaught exceptions
     are the library's errors, whose text the device gives (step 3).
5. Catching in parallel loops with small chunks. Since 2026-12-07 a host
   parallel loop whose body may throw catches once a block of iterations
   (design document, Loops, "Exceptions"): one block per thread with a
   static schedule and no chunk, and one per chunk otherwise. That costs
   nothing for a static schedule and chunks of about 1024 iterations or
   more (`benchmarks/iteration-catch`). Smaller chunks still pay the try
   entry, about 11.5 ns: 14% for chunks of 64 on one thread, 53% for 16,
   and 12 times for `schedule(dynamic)`, whose chunk is one iteration.
   C++'s table-based exceptions cost nothing there. Two ways, in order:
   - *A cheaper entry.* `merk_try_push` asks libomp for the nesting level
     and the entry saves the FP control state each time. The loop could
     pass the level once, in the environment.
   - *Unwinding by tables,* LLVM's `invoke` and landing pads as C++ does.
     It changes how every exception is thrown, so only if small chunks
     turn out to matter in real codes.

## A conformance suite

Decided 2026-11-23, at the user's request: a test suite of the language
and its interactions, organized as the commercial C and C++ validation
suites and Ada's ACATS are, in a directory of its own, with mmc as the
oracle. Its tests are our own; mmc's test suite is not used.

**Why.** The tests so far came with the features: each was written for
what was being built, in `test/CodeGen` (about 430) and `test/Semantics`
(about 245), organized by the compiler's parts. Nothing says which rules of
the language they cover, or which combinations of features. The bugs that
`utils/codegen-oracle` found (2026-11-04) were all in combinations nobody
had written.

**What the established suites do.** Plum Hall's and Perennial's suites for
C and C++ have a directory for each clause of the standard, and a
self-checking test for each requirement, a "shall" sentence, so that a
failure names the sentence. SuperTest traces each requirement it extracts
from the standard to its tests, and adds tests of combinations and of the
library. ACATS names each test by the section of the reference manual and
by its class: B, must be rejected with errors at the marked lines; C, must
run and check itself; L, must fail to link; and classes for limits and for
behaviour the implementation chooses. All grade results mechanically,
and all keep a map from the definition to the tests, so that what is not
tested shows.

**Proposed.**
- *The definition is the reference manual (22.01)* and the library
  reference; *the oracle is mmc 22.01.9,* for what a program prints, its
  exit status and its standard error, and for which programs are
  rejected and at which line. Wording of errors is not compared
  (Semantic equivalence only), and mmc is needed only to write a test's
  expected output, not to run the suite.
- *A difference from mmc is triaged, never just recorded.* Each is one
  of: a bug of ours, fixed at once as its own commit; an mmc bug or a
  disagreement with the manual, which goes in the design document's
  register ("Where mmc and the manual disagree") and, if mmc is wrong, in
  "mmc bugs to report", as for the front end so far; or behaviour the
  language leaves to the implementation, as the header of an uncaught
  exception's report, overflow, or what a GPU process may make, which goes
  in a list of its own in the design document, "Implementation-defined
  behaviour". The test then says which, and expects our behaviour.
- *The directory,* `test/Conformance`, has a subdirectory for each
  chapter of the manual, and in it one for each section, so that no
  directory holds more than a few dozen tests:
  `syntax/`, `types/`, `modes/`, `unique-modes/`, `determinism/`,
  `equality-comparison/`, `higher-order/`, `modules/`, `type-classes/`,
  `existential-types/`, `type-conversions/`, `exceptions/`,
  `semantics/`, `foreign/`, `impurity/`, `solver-types/`,
  `trace-goals/`, `pragmas/`, `implementation-dependent/`; for example
  `types/field-access/`, `modes/different-clauses/`,
  `determinism/committed-choice/`. Beside them `library/`, with a
  directory for each library module; and `interactions/`, below.
- *Merkurius's own extensions* are a part of the suite as large as a
  chapter, in `extensions/`, whose definition is the design document's
  sections, which their `MANUAL:` lines name instead (`% DESIGN:
  Processes and mailboxes / The receive goal`):
  - `processes/`: spawn, send, receive and its goal, selectors and
    timeouts, closed mailboxes, stop, places, process kinds and
    declarations;
  - `monitors/`: monitor, demonitor, each down reason, the fault
    injector's replay, across nodes;
  - `gpu-processes/`: kinds on a GPU, flat messages, direct sends, team
    loops, cooperative kernels, and what a GPU process may not do, each
    as a `reject-` or `nyi-` test;
  - `do-loops/`: Schimpf-style loops, their translation and their
    reductions;
  - `openmp/`: a directory for each construct, `parallel`, `target`,
    `teams`, `distribute`, `target data`, reductions, schedules, atomic
    updates, and the directives as promises;
  - `open-types/`: open(T) and closed(T), their unifications, messages
    and collection;
  - `flat-records/`, `fixed/`, and `distribution/` (nodes, remote
    mailboxes, the wire format).
  
  mmc has none of them, so their expectations are written by hand and
  reviewed, and an oracle of our own stands in where one exists: a do
  loop or OpenMP directive is a promise, so its program must print the
  same without `-fopenmp` (OpenMP tests run sequentially too); an open
  type's program must print what the same program with closed types
  prints, where one can be written; a process program's output is made
  deterministic by its messages, or the test checks a property of it, as
  a count, rather than an order. GPU tests are `-gpu.test` files, run one
  at a time.
- *A test's class is the start of its name:* `run-` must compile, run
  and print mmc's output with mmc's exit status; `reject-` must be
  rejected, with an error at each line marked in it; `warn-` must give the
  marked warnings and still run; `nyi-` must give our "not yet
  implemented" error, and becomes a `run-` test when the feature lands, so
  that the suite also lists what is missing; `differs-` expects our
  behaviour where it differs from mmc for one of the reasons above, which
  its header names, with mmc's.
- *A known bug is documented, not hidden* (the user, the same day). A
  `run-` or `reject-` test that merkc gets wrong, silently rather than
  with an NYI error, says why on a `% KNOWN-BUG:` line; its expectations
  stay mmc's, and the oracle adds lit's `XFAIL: *`, so that the suite
  passes while the bug is open, reports XPASS, a failure, once it is
  fixed, until the line goes, and `matrix.py --known` lists them all. For
  now every bug found is fixed as it is found, its own commit; the marker
  is for one that must wait.
- *A test's header* names the manual's section it tests, on a line of its
  own, `% MANUAL: Types / Field access functions`, and quotes or
  paraphrases the rule. One test checks one rule, or a few closely
  related, so that a failure names the rule.
- *A run test* runs at `-O0` and `-O2`, and with a collection at every
  allocation (`MERK_GC_EVERY_ALLOC=1`), as CodeGen's runtime tests do; its
  `OUTPUT` lines are mmc's, written by the oracle script below, and are
  checked in. A reject test checks merkc's errors by line, with FileCheck's
  `[[@LINE]]`.
- *The oracle script,* `utils/conformance/oracle.py`, compiles a test with
  mmc, runs it, and writes or checks its expected lines; over the whole
  suite it reports each test whose lines no longer match mmc's, which
  catches a hand-edited expectation. It also says, for each failing test,
  whether merkc and mmc differ in output, status, standard error, or
  acceptance, for the triage.
- *The map,* `utils/conformance/matrix.py`, reads the `MANUAL:` lines and
  prints each section of the manual with its tests by class. A section
  with no `run-` or `reject-` test is a gap; the `nyi-` count is what is
  missing.
- *Code coverage finds the gaps* (the user, the same day). The map shows
  which rules have tests; coverage shows which code
  no test reaches, the other way round, and the two together say where
  tests are missing. A build of its own, `build-cov`, instruments only
  Merkurius's code with clang's source-based coverage
  (`-fprofile-instr-generate -fcoverage-mapping`, a CMake option
  `MERKURIUS_COVERAGE`), so that LLVM and MLIR are not, and the normal
  build is never: merkc's front end, semantics and code generation, and
  the host runtime that test programs link, which writes its profile at
  exit, including `ExitProgram`'s. A script,
  `utils/conformance/coverage.sh`, runs lit over a set of tests with
  `LLVM_PROFILE_FILE`, merges the profiles with `llvm-profdata`, and
  writes `llvm-cov`'s report by file and function, and its HTML for
  reading lines. The first run is of the existing tests, as the baseline
  the suite starts from. Each chapter's tests are written from the manual
  first, as fully as we can; then coverage of the code that implements it
  shows what they miss, and what is still unreached is either tested or
  explained (unreachable, a defensive check, or a feature not done). A
  report can be limited to files with `llvm-cov`'s `-sources`, and a run to
  a directory of tests; instrumenting only some files
  (`-fprofile-list`) would shrink the profiles, but they are a few GB for
  the whole suite, gone once merged.
  Coverage is a guide, not a target: a line run is not a rule checked,
  and the hand-written tests still follow the manual. The device runtime
  is not measured; GPU code has no profile runtime here.
- *Interactions* are where compilers break, and the part worth most. Two
  lists: features (unification of each layout, each determinism,
  higher-order calls, type classes, existential types, unique modes,
  `try`, field access, equivalence types, user-defined equality, open
  types) and contexts (a closure, a typeclass method, a polymorphic
  procedure, a nondet context, a `try` goal, a do loop, a parallel
  region, a host process, a GPU process, a message's type, another module,
  a collection at every allocation). Every pair by hand is too many; a
  generator, `utils/conformance/generate-interactions.py`, writes a test
  for each pair from a template for each feature and each context, and
  pairwise combinations of three for the contexts that nest. The tests it
  writes are checked in, in `interactions/<context>/`, so that a failure
  reproduces and the expectation is reviewed; the generator is rerun when
  a list grows. A GPU context's tests are `-gpu.test` files, which host
  lit leaves out, and which run one at a time as the other GPU tests do.
- *Random programs* are not a part of the suite (decided 2026-11-25).
  The plan was to move `utils/codegen-oracle`'s generators, of layouts,
  arithmetic and type classes, under the suite as `generated/` and to
  grow them towards disjunctions, strings, higher-order code and other
  modes. They found three bugs once, when code generation was new
  (2026-11-04: calls in implied modes, a condition that cannot succeed,
  the reverse modes of `+`, `-` and `xor`), and nothing since, when the
  bugs came from the interaction tests and the runs under collection. A
  generator of Mercury programs that pass the type, mode, determinism and
  uniqueness checks and are rich enough to reach what the targeted tests
  miss would be a large piece of work, for what coverage finds more
  cheaply. The generators and their four seeds,
  `CodeGen/oracle/*.test`, stay where they are, unchanged.
- *Existing tests stay where they are.* They test bugs and the compiler's
  parts, not the manual; they get `MANUAL:` lines where they fit, so that
  the map counts them, but are not moved.

**Rejected:**
- *mmc's own test suite.* The user prefers not to rely on it: its
  expected outputs encode mmc's choices, including its bugs, without
  saying which, and its harness and grades are mmc's. Our tests, with
  mmc as an oracle we question, make each difference a decision.
- *Organizing by the compiler's parts,* as `test/Semantics` and
  `test/CodeGen` are. The parts change; the manual does not, and a
  section with no tests shows only in the manual's order.
- *A file per chapter or section,* as a self-checking program that tests
  many rules. One failure hides the rest, and a crash says nothing about
  which rule. A file per rule costs more files, which the directories
  keep manageable.

**Steps:**
1. The skeleton: the directories, the header and class conventions, the
   oracle script and the map (which reads `DESIGN:` lines too); the
   coverage build and script, and the baseline report of the existing
   tests; then `types/` written in full as the model, from the manual,
   and its coverage after.

   *Built 2026-11-23, the framework:* `oracle.py` (the classes `run-`,
   `reject-`, `nyi-`, `differs-`, and `KNOWN-BUG`), `matrix.py` with
   `manual-sections.txt` (190 nodes of mmc 22.01's manual, from its info
   files), `coverage.sh`, and the `MERKURIUS_COVERAGE` build
   (`build_merk.sh`'s help shows how to configure it). The `run-` and
   `reject-` classes, multi-module tests and `KNOWN-BUG` were checked on
   draft `types/` tests, kept out of this commit. Building the runtime
   with clang found two bugs, fixed first: `open.cpp` lacked
   `<iterator>`, and libstdc++ 12's headers under `_GLIBCXX_ASSERTIONS`
   call a function only libstdc++.so defines, which programs do not link.
   *The baseline, 2026-11-23:* the coverage build passes every host test
   (633), and measures 88.3% of Merkurius's lines, 90.3% of its functions
   and 88.4% of its regions. The first run failed 13; each was fixed:
   - seven Semantics/desugar dumps numbered goals by the host compiler's
     order of evaluating a call's arguments, a bug fixed in desugar.cpp;
   - pipeline, mandel-places and mandel-recover crashed: merk_call_closure
     did not reserve a tailcc entry's argument area, which a tail call's
     stack argument then overwrote, a bug GCC's register choice had hidden;
   - the three Driver `-###` tests' link lines accept the coverage build's
     `-fprofile-instr-generate`, so that they still run under it.
   `llvm-cov`'s warning that some 3700 functions have mismatched data is
   harmless: each is a unit's unused copy of an inline function, whose used
   copy is counted (coverage.sh says why). A run of an instrumented binary
   without `LLVM_PROFILE_FILE` writes into `build-cov/profiles`. Coverage
   is run after a larger piece, such as a chapter, not after each change
   (the user, the same day).
2. The chapters, in the order the compiler meets them: syntax, types,
   modes, determinism, unique modes, higher-order, modules, type classes,
   existential types, equality and comparison, type conversions,
   exceptions, semantics, impurity, foreign language interface, pragmas,
   trace goals, solver types, implementation-dependent; then the library,
   module by module. Each difference triaged as it is found.

   *Types, done (2026-11-23):* every section has tests. Their bugs were
   fixed as found:
   - coerce to a supertype of another module;
   - reserved type names;
   - an abstract type with no definition;
   - a cycle of equivalences reported once for each of its types;
   - combined higher-order types and insts (higher-order/);
   - a module's own declarations of its field access functions;
   - field access det where the constructor is known;
   - a function declaration with a type and no result;
   - `-fno-infer-types`, which only `-fc1` accepted.

   The chapter's coverage was measured with the conformance tests alone
   (61 then), to find its rules without tests. The useful measure is
   the error messages no test reaches. In the code of the types chapter,
   eight were unreached, and each now has a `reject-` test. The others
   belong to later chapters: type classes, existential types, loops,
   state variables, modes. Line coverage says little at this stage: 38%
   of check-types.cpp, most of the rest being type classes and
   inference. The coverage build needs its precompiled headers deleted
   when build-merk's clang changes commit, as they record its version.

   *Modes, done (2026-11-23):* every section has tests. Bugs fixed as
   found:
   - reserved mode names follow mmc, which keeps only `>>` and `is` of
     the manual's list (register, "Reserved mode names");
   - a mode declaration whose `with_inst` inst is a function's is a
     function's mode;
   - a bare inst parameter is constrained to ground, or to its `<=`
     constraint, so it can be inconsistent with another occurrence;
   - the oracle took mmc's capitalised "Warning:" lines for errors.

   Coverage with the conformance tests alone (83 then): check-modes.cpp
   66% of lines. Of its 20 unreached messages, the chapter's ten now
   have `reject-` tests; the rest are foreign_procs, determinism
   declarations, modules, loops and mode inference's limit. Mode errors
   inside clauses are built as text, so this count does not see them.

   *From here on, coverage runs once,* after every chapter has its tests,
   and its gaps are filled in one batch (the user, 2026-11-23): build
   times would otherwise dominate. build-cov has precompiled headers off,
   as build-merk's clang records its commit and made them stale after
   every commit.

   *Unique modes, tests written (2026-11-23):* no bugs found. Deconstructing
   a `ui` or `mui` argument is the limitation the manual describes: mmc
   rejects it, as its fields become ground, and merkc accepts it. Those
   are `differs-` tests of kind `implementation`, for which the oracle now
   records mmc's errors when it rejects the program.

   *Determinism, tests written (2026-11-23):* one bug fixed: two modes
   that differ only in cc-ness were "the same mode declared twice". Each
   call now runs the one its context wants.

   *Higher-order, tests written (2026-11-23):* no compiler bugs. The
   library lacked list.perm, which the manual's solutions example uses.

   *Modules, tests written (2026-11-23):* found and fixed:
   - `initialise` and `finalise` were ignored. They now run (design
     document, "Initialisers and finalisers"), and their errors are
     mmc's. builtin.impure_true and semipure_true were not generated.
   - A clause in the interface and an `end_module` naming another module
     were accepted.
   - Nested submodules were read as part of the parent, and imports after
     one were dropped. They are now "not yet implemented" (below).
   - The oracle saw only the first errors of a long mmc log.
   - Tests of uncaught exceptions use `% MERKC-FLAGS: -fmercury-messages`,
     which makes the runtime print mmc's "Uncaught Mercury exception:"
     header (the user's decision, 2026-11-23: not the default).

   *Type classes, tests written (2026-11-23):* found and fixed:
   - A method's mode without a determinism was accepted when the class
     was in the implementation section.
   - A method defined twice in an instance is now reported at the
     instance, as mmc does, with both definitions as notes.
   - The library lacked string.hash, which the manual's hashable example
     uses. It is mmc's hash of the bytes.
   - The oracle counted mmc's "Previous instance declaration was here"
     notes as errors.
   Not yet implemented: a method made a closure by its name
   (`higher-order/creating-higher-order-terms/nyi-method-name.m`), which
   needs a procedure that captures the typeclass_info. The library has no
   `map`, so the functional dependencies test uses a type of its own.

   *Existential types, tests written (2026-11-23):* found and fixed:
   - A generated comparison of a constructor with two or more constrained
     existential variables crashed in liveness: the later arguments'
     type_infos, taken from their typeclass_infos, were made after
     comparisons that the arguments were live across.
   - An existential variable that only a constraint has, through a
     functional dependency, had no type in polymorphism analysis, so the
     procedure was NYI. The type checker now passes on the types goals give
     their callees' existential variables.
   - Quantifiers in another order than all before some were a syntax
     error. mmc accepts any order (register).
   - A constraint's variable not determined by the constructor's arguments
     is now reported at the type, as mmc does.

   *User-defined equality and comparison, tests written (2026-11-23):*
   the chapter was skipped at first, after Determinism. Code generation
   refused these types, and nothing checked them. Now built:
   - the type checker's checks of the predicates: in the type's module,
     their signatures, pure, and not for a type of one value;
   - determinism analysis's rules: a deconstruction or switch that cannot
     fail is `cc_multi`, one that can is an error, as in mmc;
   - code generation: the unify and compare procedures call the
     predicates, and a missing comparison throws mmc's software_error,
     whose text names the type (`merk.throw_if` with a `type_info`);
   - builtin.semidet_true, semidet_succeed, semidet_fail and
     semidet_false, which were declared but not generated;
   - the open walkers stop at such types (open types, "what is left", 6).
   mmc accepts an equality predicate that an exported type does not
   export, and a `nondet` one (register). The manual's `set_compare_2`
   example is a type ambiguity in mmc (mmc bugs, "The reference manual").

   *Type conversions, tests written (2026-11-24):* no bugs found. The
   type and mode checks of coerce were already mmc's, for every rule the
   manual gives: the parameters that must stay the same (higher-order,
   foreign, abstract, and non-recursive discriminated union occurrences),
   bound insts, ground ones of a subtype, and recursive inst nodes. The
   run tests are `nyi-`, as subtypes have no code generation yet (below).
   A parameter in a solver type waits for the solver types chapter.

   *Exception handling, tests written (2026-11-24):* try goals were not
   checked by mode analysis, so procedures with one were NYI. Now built,
   as mmc expands them (design document, Code generation, "Try goals"):
   desugaring to `magic_exception_result` and a switch on its result,
   checked by every pass as ordinary goals, and code generation of a
   closure called by exception.try or try_io. Found on the way:
   - a goal without an `io` parameter could do I/O; mode analysis now
     shares the io states in it, as mmc's lambda expression captures them;
   - a duplicate `io` parameter was NYI rather than mmc's error;
   - comparing a NaN at a type variable now throws a software_error that
     a try catches (register, "Comparing a NaN").
   mmc lets the goals after a try see what every branch binds, accepts an
   else part for a goal that cannot fail and a unique nonlocal that is
   not an io state (register). It aborts on a try goal in a lambda
   expression, and on one such else part (mmc bugs, "Crashes").
   Left: a try goal on a GPU is reported, as the device library has no
   exception.try; each try makes a closure and calls it, as mmc's does,
   where a goal with no outputs and no captures could be called directly.

   *Semantics, tests written (2026-11-24):* no bugs found. merkc gives
   the strict sequential semantics, and mmc's default, the strict
   commutative one, gave the same answers on every test: minimal
   reordering of conjunctions, function calls strict and left to right,
   disjunctions depth-first, and calls kept that cannot succeed or whose
   outputs nothing uses (design document, The language, "Operational
   semantics"). An infinite loop whose output is unused is
   `CodeGen/strict-infinite-loops.m`, outside the suite, since the oracle
   cannot run a program that never ends.

   *Foreign language interface, C only, tests written (2026-11-24):* the
   user chose fixes and tests, with "not yet implemented" for what is
   missing. Bugs fixed:
   - the driver did not take `-l`, `-fuse-ld=` or archives and shared
     libraries on the command line;
   - include_file paths were not relative to the module's source;
   - a mode with neither clauses nor a foreign_proc, of a predicate whose
     other mode has one, had no code; it is inferred failure, as in mmc;
   - clauses and a foreign_proc of a predicate with several modes did not
     make it impure;
   - may_call_mm_tabled with will_not_call_mercury was accepted;
   - none of the chapter's checks of foreign_type, foreign_enum,
     foreign_export_enum and foreign_export were made, and a multi or
     nondet foreign_proc was accepted (`Semantics/check-foreign.cpp`);
   - foreign_enum, foreign_export_enum, foreign_export and a foreign_type
     on a discriminated union type were ignored, the last crashing at run
     time; each is now "not yet implemented";
   - a foreign_decl that is not local was not seen by importing modules;
   - MR_Bool, MR_YES, MR_NO, MR_Comparison_Result and MR_COMPARE_* were
     missing. The MR_list_* macros are "not yet implemented" at their use.
   mmc accepts a nondet foreign_proc that nothing calls and aborts on a
   call (mmc bugs, "Crashes"); merkc gives the manual's error, outside
   the suite. Register rows record the rest where merkc follows mmc.
   Decided: foreign code does not collect. When MR_list_cons and
   MR_list_empty are built, they allocate from the process's heap without
   a safepoint, as a foreign_proc that will_not_call_merkurius has no
   stack map, and the cell lives until the next collection after the
   foreign_proc returns, when its result roots it. Left: values of foreign
   types, foreign_export (and then foreign_import_module of a module with
   exports), foreign_enum, foreign_export_enum, the list macros, and the
   C# and Java sections, which merkc has no backend for.

   *Impurity, tests written (2026-11-24):* one bug fixed. merkc made
   every goal waiting before an impure goal a mode error, where mmc lets
   a head variable's unification wait past it, so that an impure
   procedure can have outputs; merkc rejected `p([X]) :- impure next(X)`
   and the manual's own `map` over an impure function. mmc rejects the
   manual's `foo` example, whose head's `X1 + X2` is a call (register).
   Everything else agreed with mmc: annotations, declared and inferred
   purity and their warnings, promises, methods, higher-order types,
   lambda expressions and calls, and strict execution of impure goals at
   -O0 and -O2. Left: the rule for a non-local of inst `any` in a negated
   context, which needs solver types' `any` insts (the next chapter).

   *Solver types, tests written (2026-11-24):* solver types stay
   unimplemented, as decided, but merkc ignored a solver type definition
   without saying so. Its type was undefined unless also declared
   abstractly, and none of mmc's checks ran. Now the front end declares the
   type and makes mmc's checks: a definition in the interface, an abstract
   declaration and a definition that disagree on being a solver type, a
   second definition, an abstract solver type with no definition (which
   merkc wrongly accepted), and the equality and comparison predicates.
   The representation functions and the constraint store are reported as
   not yet implemented, and so are solver values in code generation, so the
   chapter has rejects and nyi- tests but no run- tests. The `any` inst and
   negated contexts agreed with mmc throughout. Register: mmc does not
   require an exported solver type's representation type or equality to be
   exported, nor a constraint store.

   *Trace goals, tests written (2026-11-24):* no bugs. merkc agreed with
   mmc on io in det, semidet, nondet and function code, compile-time
   conditions with and without `--trace-flag`, the grade tests and trace
   levels, run-time `env` conditions, calls whose outputs are unused, and
   every error probed: duplicate parameters, bad conditions, bindings of
   outside variables, an io state not given back unique, and a trace goal
   that is not det or cc_multi. A `state` parameter waits for mutables
   (nyi-). The oracle gained a `% FLAGS-FOR-MMC:` line, so that a test's
   trace flags reach mmc too; a name starting `% MMC` would be one of the
   oracle's own lines.

   *Pragmas, tests written (2026-11-24):* merkc parsed `obsolete`,
   `obsolete_proc`, `type_spec` and `source_file` and then ignored them.
   Now `obsolete` and `type_spec` are checked as mmc checks them, calls and
   closures of obsolete predicates and procedures are warned of, and
   `source_file` renames the lines after it in messages. `inline`,
   `no_inline`, `no_determinism_warning` and `consider_used` already
   agreed with mmc. The obsolete warnings and `source_file`'s file names are
   tested in plain lit tests (`Semantics/pragmas/`, `Parser/source-file.m`),
   because the oracle compares outputs and error lines only. Also fixed:
   foreign C code now sees the standard headers that mmc's sees.

   *Implementation-dependent extensions, tests written (2026-11-24):*
   merkc parsed every pragma of the chapter and then ignored it: a `memo`
   function ran without its table and a `loop_check` predicate looped. Now
   the pragmas are checked as mmc checks them, and tabling, fact tables,
   trailing and the `memo`, `trailing` and `parallel_conj` features are
   reported as not yet implemented. Conflicting termination pragmas are
   errors, as in mmc. mmc's installed grade, hlc.gc, has no trailing and no
   minimal model tabling, so the Trailing sections have no conformance
   tests; merkc's behaviour there is in plain lit tests. The oracle gained
   `% FILES:` for a fact table's file. Still to do, when wanted: tabling
   (memo and loop_check first, needing a hash of any value through its
   type_info), fact tables, and trailing, which needs choice points that
   record a trail mark.

   *Coverage run and Syntax, tests written (2026-11-24):* the coverage
   run (`utils/conformance/coverage.sh`) measured 89.4% of lines, 91.1% of
   functions and 82.2% of branches. Besides the GPU runtime, which it does
   not run, the largest gaps were in the parser, since the Syntax chapter
   had no conformance tests. It now has 58, and `Parser/convert/` has
   tests of malformed pragmas, goals and declarations, each error on a line
   where mmc reports one. Bugs found and fixed, each with its test:
   a catch arm's goal numbers depended on the C++ compiler; `uppercase`
   given twice in `foreign_export_enum` and a negative `size_limit` were
   rejected; a DCG `if C then T` without an else, which mmc reads with
   `[]` as the else, was rejected; `with_type(Term, Type)` was undefined;
   closures of `unify` and the comparisons lacked their type_info; and a
   declaration qualified by another module's name was accepted.
   provenance.cpp's misses are Flang's search paths, compiler insertions
   and colours, which merkc does not use.

   *Coverage run 2 and codegen gaps, tests written (2026-11-24):* the
   second run measured 89.7% of lines, 91.6% of functions and 82.8% of
   branches. Most uncovered codegen lines are NotYet reports and
   defensive returns; of the working code a host program can reach, new
   tests cover arrays in polymorphic code (fill, resize and the flat
   record elements), the OpenMP clauses that are not yet lowered and the
   `/\` reduction, open-term equality of closed fields, compare/3 of an
   open type, from_open without a copy, deconstructions of bound open
   terms, and a flat record in a nondeterministic environment. One bug
   was found and fixed, with its tests: a comparison predicate of any
   determinism was accepted, committed to its first solution, and a
   `failure` one crashed. Left uncovered: `GenerateAggregate`, which only
   the library's build runs; the device rings in `mailbox.cpp` and
   `node.cpp`, which the GPU tests run; `frame-info.cpp`'s CFI opcodes and
   pointer encodings that the toolchain does not emit; and
   `Lowerer::ArrayWords`, which nothing calls.

   Still to write, once mutables exist: reject tests for a mutable in the
   interface, with a type variable, with a unique inst, constant with
   attach_to_io_state, and thread_local with constant.

   *Subtypes have no code generation yet* (`nyi-` tests in
   `types/subtypes/`). The user put it after the fixes to existing
   features (2026-11-23). The design worked out:
   - A subtype's values have its base type's representation, so a coerce
     costs nothing. `Represent` of a subtype is that of its base type,
     the chain of supertypes followed and their arguments substituted.
   - A construction or deconstruction uses the base type's constructor
     and cell fields. A value whose term type differs from the field's,
     as `list(citrus)` stored where the base has `list(fruit)`, converts
     through its word: the two have one layout.
   - A coerce is a construction, the value converted to the result's
     term type, or a test, comparing in the result's type.
   - A subtype keeps a descriptor of its own, so `type_of` names it, but
     with its base type's term, functors and unify and compare entries,
     as lowering pairs a descriptor's functors with its term's layout by
     position. Its values unify and compare as the base type's, as the
     manual says.
   - The type checker computes the supertype of every subtype of the
     modules loaded, not only those it needed, so that code generation
     can follow an imported subtype's chain.
3. The extensions, in parallel with step 2 rather than after it, as most
   of the code written since 2026-11 is theirs: processes and monitors,
   do loops and OpenMP, GPU processes, open types, flat records,
   distribution.

   *Do loops, begun (2026-11-25):* `extensions/do-loops/`, by the
   design document's sections. A run- test's oracle is its loop's
   translation written by hand (`% TRANSLATION:`); an error or warning
   that only merkc reports has hand-written expectations
   (`% ORACLE: none`). Writing them found two bugs, each fixed: lists of
   different lengths failed instead of throwing, and a loop over a
   literal list with a body of several solutions was a uniqueness error.
   The messages for a local variable unbound in a loop and a shared
   variable bound in its body, which the design promised and merkc gave
   as plain mode errors naming the translation's predicates, are built
   too.

   *OpenMP, begun (2026-11-25):* `extensions/openmp/parallel-do/`:
   reductions, arrays updated in place, schedules, the loop's forms, and
   `collapse` as a nyi- test. A test whose MERKC-FLAGS have `-fopenmp`
   is run on four threads with libomp and also built without
   `-fopenmp`, and both must print what the translation does under mmc.
   Found: the design's `private` clause, a warning on a variable local
   to the body and an error on a shared one, was a not-yet-implemented
   error in merkc; now built (`warn-private-redundant.m`,
   `reject-private.m`), with the clauses each leaf takes listed in
   `OpenMPClauses.h` and checked against OMP.td by a unit test.
   `extensions/openmp/target/` (2026-11-25): scalars, arrays, cells of
   scalars, a target teams loop and a data region, each run by the
   oracle on the host and sequentially, and by its `-gpu.test` on the
   GPU, which checks the maps; and the errors of regions, nesting and data
   regions. Found and fixed on the way: enums and one-functor types could
   not enter a region, a value that can never be flat was "not yet
   implemented" rather than the design's error, and a semidet region's
   failure was ignored.

   *Open types, begun (2026-11-25):* `extensions/open-types/`. mmc has
   no open terms, so a run- test's oracle is a translation into Prolog
   (`% TRANSLATION: Inputs/*.pl`), which the oracle runs with SWI-Prolog;
   `Inputs/mercury_write.pl` writes terms as `io.write` and `open.write`
   do. Run tests: difference lists, unification, `to_open` and
   `from_open` of each kind of value, `var` and `nonvar`, `closed(T)`
   holes, negated contexts undoing their bindings, and the parallel
   loops the rule allows. Reject tests: purity, modes, determinism, the
   parallel loop rule and the flag. Found and fixed: a collection after
   one hole was bound to another stopped on an update-only root.
   Messages with open terms (`run-open-messages.m`) have a translation
   with SWI-Prolog's threads, whose thread_send_message copies a term
   as `open.send` does.

   *Processes, begun (2026-11-25):* `extensions/processes/`. A run-
   test's oracle is a translation into Erlang (`Inputs/*.erl`, run with
   escript), as the design takes Erlang's order of messages and its
   monitors' reasons; a process's mailboxes are its one Erlang mailbox,
   each message tagged with its mailbox. Run tests: the order of
   messages, selective receives and selectors, spawn, `request`,
   `send_request`, monitors (normal, noproc, killed), the receive goal and
   process declarations; the three receive errors at run time, with
   hand-written expectations. Reject tests: the receive goal's syntax, an
   unhandled message in a det loop, an untested pattern variable, and the
   `unselected-message` warning. A kind with several message types is an
   nyi- test. Found and fixed on the way: each `_` in type qualifications
   was one type variable, and `any` never matched `ground`, even for a
   mailbox taken out of a message with open terms in it. A process that
   fails, and a server that fails in a request, are `run-process-failure.m`.
   *GPU processes, begun (2026-11-25):* `extensions/gpu-processes/`. A
   run- test spawns its kinds at the host when run without an argument,
   which the oracle checks against an Erlang translation, and its
   `-gpu.test` runs the same program with `gpu` and checks the same
   output (`run-gpu-kinds.m`: flat records, arrays of ints and floats, a
   string as a last field, polling, ping-pong between GPU processes).
   Selective receive in a GPU process needs a closure and is reported
   (`nyi-gpu-selective-receive.m`); `reject-gpu-flat.m` has the flatness
   rule. `run-gpu-team-loops.m` runs teams distribute and parallel do
   loops in a GPU process, with reductions, a loop of no iterations, and
   an array of two million elements, checked at the host on four threads
   and without -fopenmp, and on the GPU both ways.

   *Flat records, begun (2026-11-25):* `extensions/flat-records/`. A
   program means what it means in Mercury, so mmc is the oracle.
   `run-record-arrays.m` puts records and arrays of them where a word
   or a cell is wanted: lists, pairs, closures, the library's
   polymorphic array code (foldl, map, sort, binary search, foldr,
   append), unification, comparison, io.write, resizing and copying,
   and narrow fields of every size. On the GPU,
   `gpu-processes/run-gpu-record-arrays.m` sends arrays of padded
   records to GPU processes, alone and as a message's last field, and
   from one GPU process to another, which make, set, fill and resize
   them; its translation is in Erlang, as the other GPU tests' are.
   Found and fixed: two collector bugs, both seen at -O2 with a
   collection at every allocation. A call's argument that LLVM uses
   after it in place of the call's result (a `returned` parameter) was
   not updated (`CodeGen/gc-returned-argument.m`). An array's elements
   pointer, which the statepoint pass listed in a bundle, was paired
   with itself by the rewrite, which takes what a bundle lists to be a
   base (`CodeGen/gc-interior-pointer.m`). The oracle's collection run
   was at -O0, which found them only in the library's code, built at -O2,
   so since 2026-11-25 every run- test also runs at -O2 with a
   collection at every allocation; no other test failed that way.

   *Distribution, begun (2026-11-25):* `extensions/distribution/`. A
   test's `% NODES:` line names its roles, each a node: the program is
   run once for each, over loopback, by `utils/conformance/nodes.py`
   (`%nodes` in lit), which passes each listening node's address to the
   later ones and prints each node's output prefixed with its role, so
   the output does not depend on how the nodes interleave. The oracle is
   a translation into distributed Erlang, which the design follows, run
   by the same driver with an EPMD of its own on a free port, so no
   daemon of the machine's is needed. Run tests: requests with reply
   handles, values of many kinds echoed unchanged, pipelined replies in
   order and a reply to a third mailbox (`run-remote-requests.m`);
   monitors across nodes, normal, killed, noproc, demonitor, and
   noconnection when the server quits, also for a monitor made after
   (`run-remote-monitors.m`); request, its timeout, send_request and
   down(noconnection) (`run-remote-calls.m`). Remote spawn by a kind's
   name is an nyi- test with its translation (`nyi-remote-spawn.m`).
   What only merkc has, as typed lookup's errors, the cookie and the
   fence, stays in `CodeGen/process-remote.m` and
   `process-remote-monitor.m`.
4. The interaction generator, with the features and contexts above.

   `utils/conformance/generate-interactions.py`
   writes `interactions/<context>/run-<feature>.m`, checked in, and the
   oracle writes their expectations from mmc's output. A feature is a
   type and two functions, `make(int) = fdata` and `use(fdata) = string`,
   which exercise it; a context moves values of the type through itself
   and prints what `use` makes of them, and does nothing a feature might
   not allow, as unifying two values. Features: a type of more functors
   than a pointer has tags, an enumeration with a notag and a record of
   numbers, closures stored in a term, type classes through a
   constraint, an existentially typed constructor, an equivalence type,
   user-defined equality, field access and update, nondet and semidet
   code, an array in unique modes, and a try goal. Contexts: closures, a
   type class's methods called by their dictionary, polymorphic
   procedures and containers, a nondet goal, a value thrown and caught,
   and another module. The generator's `--check` says whether the
   checked-in tests are what it writes.

   The extension contexts, a do loop with fromto accumulators, a parallel
   loop on four threads, a host process that makes and uses the values,
   and the values as messages to another process and back, have a
   translation for mmc: the same feature in plain Mercury, which must
   print the same, since a context does not change what the feature
   computes. The 110 tests pass at -O0 and -O2, with and without a
   collection at every allocation, the parallel ones also sequentially.
   They found one bug: a closure of a nondet procedure in a parallel loop
   did not compile (fixed 2026-11-25).

   A GPU process context has the features a GPU process allows, as
   variants of them whose values are flat and whose `use` is an int, a
   digest, as a GPU process makes no strings: layouts of a flat union,
   the record of numbers, an equivalence type, field access, semidet and
   nondet code, and an array in unique modes. The process kind runs at
   the host, which the oracle checks against the plain translation, and
   on the GPU in `run-*-gpu.test`, which checks the same output. Type
   classes wait for method calls in a GPU process; closures, existential
   types, user-defined equality over lists and try goals make values
   that are not flat.

   Open types are a feature of every host context: a list built as a
   difference list and closed, and taken apart by unifying it with an
   open pattern. Its type and functions are ground, so the contexts are
   unchanged, and its translation for mmc is a plain implementation of
   `make` and `use` that computes the same, in the context's plain form
   if it has one; in another module, the plain module is a `% FILES:`
   input, which only mmc builds. The process contexts call
   `process.send` and `process.receive`, as `open` exports a `send` of
   the same types, which makes an unqualified call ambiguous.

   *Done (2026-11-25):* nesting, in `interactions/nested/<outer>-<inner>/`.
   The inner contexts are those whose run is a function (closure, type
   class method, polymorphic, nondet, try, do loop, parallel loop), the
   outer ones those and the two host process contexts; another module is
   how a nesting is written, and a GPU process has only flat values. The
   feature and the inner context, its run renamed `inner_run`, are
   another module; the outer context works on `nested(K, make(K))`,
   whose use is the feature's and `inner_run(K)`, so that it moves the
   feature's values and the inner context runs inside it. Of the
   triples of a feature, an outer and an inner context, the generator
   writes a greedy cover of every pair of the three: 108, as many as
   features times outer contexts, which is the least. All pass, 234 host
   tests in all and 6 on the GPU; the interactions found one bug.
5. One coverage run of all of Merkurius's tests (`coverage.sh`), and a
   batch of tests for what it shows unreached, or an explanation:
   unreachable, a defensive check, or a feature not done. (It replaced
   the random generators; see "Random programs" above.)

   *Coverage run 3 (2026-11-25):* 89.9% of lines, 91.7% of functions and
   82.8% of branches, against run 2's 89.7%, 91.6% and 82.8%; the
   extension chapters and the interactions reached some 640 lines more,
   in the open types' runtime and code generation, the decomposer, the
   lowering and the roots. Of the lines changed since run 2, 32 were
   unreached. One was a bug, fixed with its test: a comparison predicate
   declared without a determinism was not checked, so one inferred multi
   was accepted and committed to its first solution. New tests reach a
   tuple of ground types in an open term passed as in
   (`open-types/run-ground-tuples.mt`), do loops in a lambda's body and
   under negations (`do-loops/meaning/run-nested-goals.m`, the first to
   reach that part of the loops' translation), a uniqueness error that
   inferring the argument shared does not fix
   (`Semantics/uniqueness/inferred-shared-unfixed.m`), and a variable
   named twice in a private clause. The rest are defensive checks and
   NotYet reports, but for a must-match deconstruction in a body that
   common subexpression elimination changed, which no program found
   reaches, as a loop's body is checked as a procedure of its own.
   Flang's code that merkc did not use, which made most of
   `provenance.cpp`'s and `message.cpp`'s unreached lines, was removed
   (2026-11-25): compiler insertions, a search-path open, colours,
   contextual messages and their attachments, unused lookups and
   conversions, `restorer.h`, and `char-block.h`'s blank helpers.

### Nested submodules: later

Separate submodules work (step 1, built 2026-11-25). Nested submodules,
step 2, wait: decided 2026-11-25, as real programs use separate submodules
(mmc's own package hierarchy, the library's thread.mvar) and nested ones
are rare, mostly in small examples; the manual itself recommends separate
submodules, which parallel builds handle better. Until then each nested
submodule is a not-yet-implemented error that says how to write it as a
separate submodule, its file and the parent's `include_module`, and the
file is analysed no further (`DropNestedSubmodules`), so that those are
its only errors.
The manual defines a separate submodule as a nested one moved to its own
file ("Separate submodules"), so both kinds are built on one model: a
module is a submodule item sequence, wherever it is, and a child sees its
ancestors.

**Step 1: a child sees its ancestors.** For separate submodules. Built
2026-11-25.
- *The loader's ancestor view.* `ModuleLoader::LoadAncestors(name)` adds to
  a module's interface the declarations of its implementation section, each
  marked as not exported, and the modules that section imports and uses.
  It is loaded only for the ancestors of the module compiled and of the
  children it imports, since loading every module's implementation imports
  would load much of the library. A module that imports the module
  compiled finds the loader's stand-in for it, `ModuleLoader::Self()`,
  whose symbols are the module's own.
- *Scopes.* The module compiled, `a.b.c`, sees all the symbols of `a.b`
  and `a`, and the interfaces of the modules each imports and uses, but
  not itself through them. An imported child's interface is resolved in a
  scope with its ancestors' too. A module's symbols are one table for its
  importers and its children: importers see only the exported ones
  (`Visible::exportedOnly`), children all of them. When an ancestor is the
  module compiled, its table is the module's own.
- *Code generation.* A module with submodules makes every procedure and
  every type's descriptor public, as its children call and use them from
  their own objects. Only such modules pay for it.
- *Checks* ("Visibility rules"): importing a module without importing all
  its parents; importing a child declared only in its parent's
  implementation section, from a module that is neither the parent nor
  one of its descendants.

**Step 2: nested submodules.** Later, as above.
- *Splitting.* `SplitModules` (Semantics/submodules.cpp) splits a file's
  items into its modules: each one's declaration, interface items,
  implementation items, and where its parent declares and defines it. It
  makes the checks of "Nested submodules": declared twice, defined twice,
  defined without being declared, defined in the parent's interface, an
  implicit empty implementation that must not be empty, and a missing
  `end_module` (mmc accepts one missing at the end of the file: follow
  mmc and record it).
- *Loading.* A module with no file of its own is looked for in its
  parent's file, as a nested submodule, after `a.b.m`, as mmc does.
- *Compiling.* `-fc1` runs the whole pipeline once per module of the file,
  each with its own scopes, as if it were a file of its own, and links
  their LLVM modules into one (`llvm::Linker`), so a file is still one
  object for the driver. The debug dumps dump each module in turn; an
  output that is not LLVM IR, assembly or an object (merk, MLIR, merk
  bytecode for the GPU's device library) of a file with several modules
  is not yet implemented.

## Spawning from a GPU process: later

Noted 2026-11-22, at the user's request, as a design to do later. A GPU
process cannot spawn today, neither a host process nor another GPU
process. `spawn` takes the process as a closure, `helper(Reply)`, and a GPU
kind's code may make only flat values, so the compiler rejects it ("must
make only flat values ... is a higher-order type"). The device runtime has
no spawn either, and the design document leaves spawning from the GPU out
(GPU processes without omp target).

**The sketch.** The host already spawns a GPU kind by its name and its
arguments as flat words (`merk_gpu_process_spawn`). A spawn from a GPU can
take the same shape in the other direction:
- *In the compiler,* a `spawn` in a GPU kind's code whose process is a kind
  applied to its arguments, as `spawn(helper(Reply), H, !IO)`, becomes the
  kind's number and its arguments' words, with no closure made. A kind
  whose arguments are not all flat cannot be spawned from a GPU, an error
  at compile time; so cannot a closure that is not a kind's application.
- *On the device,* an RPC to the host with the kind's number, `spawn`'s
  place (the host, or `gpu(N)`), and the words. Lane 0 waits for the
  answer, as for other RPCs that answer.
- *On the host,* the spawn runs as one from a host process would, by the
  module's registered kinds, and the answer is the new mailbox's handle,
  or a spawn's failure, which the device reports as a host spawn reports
  it.

**To decide when it is taken up:**
- whether a GPU process may spawn a GPU kind, on its own GPU or another.
  The host can do it, but a spawn into the caller's own kernel must not
  wait for a slot that only the caller's end frees;
- what the spawned process's parent is for its record and its monitors;
- the cost of an RPC that waits, against a GPU process's other work.

**Shared with step 5 of the failure design** (A watcher on a GPU): a GPU
process that calls `monitor` needs the same kind of RPC that waits for an
answer, there the monitor's id. Doing both together gives one path for
process operations from a GPU.

## The receive goal: later

The receive goal is done (design document, Processes and mailboxes, "The
`receive` goal"); two extensions remain.

Guards, `select(Box, Pattern), Guard -> Goal`, a pure `semidet` goal run in
the selector's predicate after the pattern matches (design document,
"Guards, a later extension").

With open types (design document, "Open terms"): each pattern variable's role by
its inst at the goal, which is Erlang's rule, instead of by where it
occurs. A ground variable is a test inside the selector, as now. Any
other, new, free or a hole, gets a fresh copy inside the selector, which
comes back through the result, and the arm unifies the variable with it
once the message is chosen; so a hole is filled only by the arm that took
the message, never by a selector that accepted a message which then lost to
an older one. This also lets a pattern bind a variable used after the
goal, which the first rule makes an input, and removes the puzzling error
of a tested variable bound only after the goal. Mode analysis knows the
insts, so it builds the selector then, from a receive goal kept until it.
Under the first rule a hole in a pattern is a mode error, as a lambda that
captures a variable that is not ground is, so nothing compiles now that
the second rule would change.

## Do loops: what is left

- **Errors that name the translation (2027-01-01).** Mode and uniqueness
  errors in a loop name the loop and the clause that holds it. A
  determinism error does not: it names the loop's predicate and its
  inferred modes, as in "because: the call to p__loop_6_15(di, in, in, di)
  can fail", for a `det` loop whose count's `Hi` is bound before it. It
  should say "the loop at line 6 can fail", and why: here, a count with a
  bound `Hi` fails unless the count matches. The modes are the inferred
  ones, `di` for plain ints, because the call passes freshly made
  constants; they are harmless, but no user wrote them. An error naming
  the translation's variables, as `HeadVar__2` for `Hi`, was seen on
  2027-01-01 while the implied-mode fix was being made, but six loops
  tried after it gave none. A test in `extensions/do-loops/` for each
  kind of error keeps them named.

## Open types: what is left

Open types are built (design document, Language extensions, "Open terms as
built"), behind `-fopen-types` and on the host only. These remain, each
reported as not yet implemented where the compiler meets it:

1. **`closed(T)` values that may be unbound** cannot yet be:
   - put in an ordinary term, which would need the term to hold the open
     word (constructions record their entry insts for this);
   - passed where the callee has a type variable, whose code reads
     `closed(U)` through its `type_info` as U's word;
   - passed in a higher-order call or a method call, since a closure's
     entry would need to know which parameters take open words.
2. **Open terms holding an array, a higher-order value or an existentially
   typed constructor,** which the runtime's walkers stop on. Through a type
   variable the runtime stops with a message.
3. **Receiving by `process`.** `process.receive`, `request` and the
   selectors give their message `ground`, so a message type with open terms
   in it is reported; `open.receive` takes the oldest message with no
   selector. A selector with an `ia` mode would lift this, with the receive
   goal's rule by insts (The receive goal: later).
4. **Encoding an open term for another node,** and copying one for a GPU,
   which stop with a message.
5. **`bind`'s barrier,** with generations: the remembered set records old
   cells bound to young values, with array `set`'s barrier (Garbage
   collection, step 2).
6. **User-defined equality.** Such a type's descriptor is marked
   `kUserEquality`, and `GroundEqual` and `OpenUnify` stop at it with "not
   supported yet" (`test/CodeGen/open-user-equality.m`), since they would
   compare structurally, with the wrong equality. To lift it they must call
   the type's own unify entry, a `tailcc` procedure, which C++ cannot call:
   a C-callable wrapper per such type would do.
7. **The runtime's open layout tables** are made on a type's first use on
   each thread (`LayoutOf`, `runtime/open.cpp`). The compiler's own open
   layouts could give the descriptors these tables.
8. **The flag.** A module compiled without `-fopen-types` does not release
   trail marks at its commits, which matters only if it commits to a
   callee that marks. Before the flag goes, every commit on the host must
   release, at two loads of the trail each.
9. **Later, not planned:** an inst for "known unbound", which would make a
   first binding `det`, and tagged small integers inside the open layout
   (design document, "Open terms", option 2).

## Math on the GPU

*Opened 2026-11-28, to measure, then decide with the user. Option 2
decided 2026-11-29; step 1 built 2026-11-29; step 2 waits, decided with
the user 2026-11-29, for compare-math.sh in both precisions on a gfx90a,
whose double runs at full rate.*

**What is so:** Merkurius' device math is LLVM libc's; every baseline's
is ROCm's ocml. `library/math.m`'s functions are C foreign procs calling
`<math.h>` around Mercury's domain checks; Clang compiles them for amdgcn
as calls of `sqrt`, `exp` and so on, and both device links, a GPU
process's image (`-lc -lm` in the driver) and an OpenMP target region's
(the linker wrapper), resolve them from LLVM libc's `libm.a` for amdgcn,
which LTO inlines. Checked 2026-11-28 in the linked bitcode and the LTO
resolution of `benchmarks/math/math_loop.m` and of
`test/CodeGen/process-library-errors.m`. Against that:
- C with OpenMP offload and HIP: Clang's wrapper headers map `<math.h>` on
  the device to `__ocml_*_f64`, from `ocml.bc`.
- Flang: intrinsics become `math` dialect operations, which
  `createConvertMathToROCDL` makes calls of ocml (flang/lib/Optimizer/
  CodeGen/CodeGen.cpp), with `ocml.bc` linked by `-mlink-builtin-bitcode`.
- `sqrt` is the same in all: the hardware's `v_rsq_f64` and a refinement.

LLVM libc's GPU libm has been moving to correctly rounded double
functions, which may cost more than ocml's few-ulp ones for `exp`, `log`,
`sin`, `cos`, `pow` and `tanh`, so a kernel heavy on them (Quicksilver's
`log` and `exp`, mc) may lose to its HIP baseline for its library alone,
and a comparison with a baseline then compares libraries.

**The measurement:** `benchmarks/math/compare-math.sh`, each function's
loop in Merkurius, C with OpenMP, HIP and Flang; times against HIP's, and
how far each sum is from HIP's. Run on the gfx1030 2026-11-28 (the design
document's Measurements, Math on the GPU): libc is faster than ocml for
`exp` (0.90x), `ln` (0.27x), `pow` (0.44x) and `tanh` (0.30x), slower for
`sin` and `cos` (1.25x), the same for `sqrt`; the sums agree to 1e-14. So on
this GPU option 1 would lose more than it gains. In single precision
(2026-11-29) libc's `logf` and `tanhf` compute in double, 7.8 and 18 times
HIP's on the gfx1030; the other five are within 30% of ocml. Still to run on a gfx90a,
whose double precision is at full rate; and Flang's `pow` (0.20x), not
explained yet.

**Options, once measured, if libc is slower:**
1. math.m's device C calls ocml (`__ocml_exp_f64`, or Clang's builtins
   where they reach it) under `#ifdef __AMDGPU__`, keeping the domain
   checks, with `ocml.bc` linked as Flang links it. Smallest; keeps libc
   for stdio, revising "prefer LLVM libc on the GPU" for math only.
2. Code generation makes `math` dialect operations of the math library's
   calls, as Flang's intrinsics, lowered by `ConvertMathToROCDL` on AMD
   GPUs and `ConvertMathToLLVM` or libm calls on the host; a step 4
   operation (Concurrency in merk) in kind. Pays only with MLIR-level
   optimization of math, which nothing does now.
3. Keep libc, for its accuracy, and say so where results are compared.

**Decided with the user 2026-11-29: option 2,** the math and arith
dialects rather than library calls from the start, so that later MLIR
passes can see and optimize math. Built in two steps, so that the first
changes no result and the second is a choice of library alone:
1. *Code generation.* A call of a function of `math`, `math_float32`,
   `math_float16` or `math_bfloat16` that the program names directly
   becomes `math` operations, with the domain check before it as a
   `merk.throw_if` of the same `domain_error("math.ln")` the library
   throws, as `/` checks for zero. `pi` and `e` are constants, `round` is
   `floor(X + 0.5)` and the `unchecked_` forms have no check. A 16-bit
   type's operation is the `f32` one on its argument extended exactly,
   truncated once to the type, as the library's C does; `fma` the `f64`
   one. `solve_quadratic` and `have_fma` stay calls, and a closure of a
   math function calls the library's procedure, which computes the same.
   (Since then a closure is a wrapper holding the operations, and on
   2026-12-17 the math modules' C was removed as dead code; they define
   only `have_fma`.)
   Lowering, before the arith conversion: on the host `MathToLLVM`'s
   intrinsics, which the backend makes the same libm calls the C made;
   on an AMDGPU device, the operations that the backend expands, `sqrt`,
   `floor`, `ceil`, `trunc`, `fma`, as intrinsics, and the rest calls of
   libm's names, `tanhf` and so on, which LLVM libc resolves as now.
   Check: every test's output as before, and benchmarks/math's times.
   *Built 2026-11-29:* MLIRGenBuiltins' MathBuiltin, Lowering's
   LowerMathToCalls and MathToLLVM; CheckDeviceCalls admits the libm
   calls it makes. float and float32 programs of every function print
   the same bits as the previous compiler's at -O0 and -O2, the 16-bit
   ones what mmc's stand-ins print; benchmarks/math's times and sums are
   as before in both precisions. A double's fma rounds to bfloat16
   through float32 rounded to odd, as libgcc has no __truncdfbf2.
   omp-target-foreign.m's library foreign proc is now float.abs.
2. *The device's library.* `MathToROCDL` in place of the libm calls makes
   ocml's, as Flang's, with `ocml.bc` linked; or per function, keeping
   libc where it is faster (float64 `ln`, `pow`, `tanh` on the gfx1030)
   and ocml where libc computes in double (float32 `ln`, `tanh`). To
   decide with the user from the gfx1030 numbers and a gfx90a run.

## Sized floating point types

*Proposed 2026-11-28; steps 1 to 3 built 2026-11-28 and 2026-11-29, with
the templates and random programs over the 16-bit types, and atomic
updates of their array elements (2026-11-29). Left: the float32 math
benchmark's run, done 2026-11-29, and a hex float conversion (to
decide).*
`float64`, `float32`,
`float16` and `bfloat16`, beside `float`, which is the only floating
point type now (`f64`); `float128` and 8-bit floats deferred (below).
Not in the manual and not in mmc: an extension, with its tests under
test/Conformance/extensions/.

**Why:** double precision is the slow case on most GPUs. The gfx1030 runs
it at 1/16 of single, so `benchmarks/math` measures nothing useful there
(Math on the GPU, above); the gfx90a packs two `f32` operations in an
instruction (`v_pk_mul_f32`); and machine learning and mixed-precision
codes keep data in 16 and 8 bits.

**What LLVM and MLIR handle (checked 2026-11-28):**
- LLVM IR's types stop at `half`, `bfloat`, `float`, `double` and `fp128`
  (and `x86_fp80`, `ppc_fp128`). APFloat computes in every format below,
  but IR has no 8-, 6- or 4-bit float type: they are `i8` and intrinsics.
- MLIR's builtin types have them all: `f16`, `bf16`, `tf32`, `f32`, `f64`,
  `f80`, `f128`, and `f8E4M3FN`, `f8E5M2`, their `FNUZ` forms, `f8E4M3`,
  `f8E3M4`, `f8E4M3B11FNUZ`, `f8E5M3FNU`, `f8E8M0FNU`, `f6E2M3FN`,
  `f6E3M2FN` and `f4E2M1FN`. The LLVM type converter makes the 8-, 6- and
  4-bit ones `i8`; `convert-arith-to-amdgpu` makes `arith.extf` and
  `arith.truncf` of them the AMDGPU conversions, and
  `arith-emulate-unsupported-floats` does their arithmetic in `f32`.
- Every LLVM backend legalizes `half` and `bfloat`: native instructions
  where the target has them, else promoted to `f32` with conversions
  around (llc -O2, 2026-11-28). On x86-64: at the baseline, promoted, with
  software conversions; with F16C, hardware conversions of `half`; with
  AVX512-FP16, native `half` (`vaddsh`, `vmulph`); with AVX512-BF16, a
  hardware conversion of `bfloat` (`vcvtneps2bf16`); with AVX10.2, native
  `bfloat` too (`vaddbf16`, `vmulbf16`). On AArch64: with FEAT_FP16
  (`+fullfp16`), native `half`; with FEAT_BF16, `bfcvt`; with SVE B16B16,
  native `bfloat` vectors (`bfmul`). So 16-bit arithmetic is left to the
  backend; only 8-bit types, which LLVM IR lacks, would need lowering in
  MLIR.
- The AMDGPU backend (llc -O2, gfx1030, gfx90a, gfx942, gfx950, gfx1100,
  gfx1201):
  - `f32` native on all; packed in pairs from gfx90a, dual-issued on RDNA3
    and 4.
  - `f16` native and packed in pairs on all.
  - `bf16` has no arithmetic on any: computed in `f32`, converted with
    shifts and masks, by one instruction on gfx950. It pays in the matrix
    units (MFMA, WMMA), which Merkurius does not use.
  - 8-bit conversions only on gfx942 (the FNUZ forms) and gfx950 and
    gfx1201 (the OCP forms, E4M3FN and E5M2); none on gfx1030, gfx90a or
    gfx1100.
  - `fp128` not at all: "no libcall available for fadd with type f128".
    On x86-64 it is soft float, `__addtf3` and the like.
- LLVM libc's GPU libm has the `f32` functions, some of `f16` (`expf16`,
  `logf16`, `sinf16`, `sqrtf16`) and `bf16` (`sinbf16`, `sqrtbf16`), and of
  `f128` only `sqrtf128`. ocml has `f32` and `f16`. glibc has the `*f128`
  functions on the host.
- On gfx90a, `llvm.amdgcn.cvt.scalef32.pk.f32.fp4` gives an instruction
  only gfx950 has, which the assembler rejects, and llc aborts on it for
  gfx1030 and gfx1100: an upstream candidate, not on our path.

**The types,** each a primitive type as the sized integers are
(`primitiveTypes` in resolve-names.cpp), with a library module of its own
name, its arithmetic and comparisons built into code generation as
`float`'s are (MLIRGenBuiltins.cpp), and its own type_ctor_info, unify,
compare and copy (MLIRGenTypeInfo.cpp, insts.cpp):

| Type | MLIR | Arithmetic | GPU | C type in foreign code |
| --- | --- | --- | --- | --- |
| `float64` | `f64` | `float`'s | yes | `MR_Float` |
| `float32` | `f32` | native | yes | `MR_Float32`, `float` |
| `float16` | `f16` | the backend's, as `bfloat16` | yes | `_Float16` |
| `bfloat16` | `bf16` | the backend's: native where the target has it, else promoted to `f32` | yes | `__bf16` |

- `float64` is `:- type float64 == float.` in a module `float64`: the
  same type, so every `float` function applies, for code that wants its
  size in its name.
- `float16` and `bfloat16` are generated as `arith` operations on `f16`
  and `bf16`, which become LLVM's `half` and `bfloat`, and each backend
  uses the target's 16-bit instructions or promotes to `f32` itself; no
  emulation in MLIR. What the target has comes from its CPU or GPU
  features, so the host's features matter: at the x86-64 baseline every
  conversion of `half` is a call. merkc's driver chooses them, as Clang's
  does (target defaults belong in the driver); `-fc1` has `-target-cpu`
  and `-target-feature` already, but the driver has no `-march` or
  `-mcpu` for the host yet, which step 3 adds.
- All fit a word, and are stored in one in polymorphic code, as
  `float` is. Arrays of them are packed in their own widths, as arrays
  of the sized integers already are (`array.init(100, 3i8)` is
  `merk.array_new … : i8 -> <i8>`, checked 2026-11-28).

**Literals:** suffixes on float literals, as on integers: `1.5f16`,
`1.5bf16`, `1.5f32` and `1.5f64` (a `float`), which the lexer now
rejects, so no program changes meaning.

**Conversions:** explicit, as between the sized integers: each module's
`from_float`, `to_float`, `cast_from_int` and the like, and between the
float types `float32.from_float16` and so on, rounding to nearest even.
No implicit promotion, as Mercury has none.

**Math:** the `math` functions for each size in a module of their own,
`math_float32`, `math_float16` and `math_bfloat16`, with
`math`'s names, which overload `math`'s by the argument's type where both
are imported, as `int32`'s `+` does `int`'s. Each is `foreign_proc("C")`
on `sqrtf`, `sqrtf16`, `sqrtbf16` and the like, where the
library has them, else on the `f32` function with conversions around it;
on the device, LLVM libc's or ocml's after `benchmarks/math` has a
`float32` version that measures them (Math on the GPU).

**I/O and strings:** `io.write_float32` and `string.float32_to_string`,
and the like for each, print the fewest digits that read back as the same
value of the type: 6 to 9 for `float32`, as `float`'s 15 to 17
(runtime/write.cpp, `merk_format_float32`), not through the `float`
conversion, which would print 0.1f32 as 0.10000000149011612. `io.write`
adds the literal's suffix, `0.1f32`, as it does for the sized integers'
`3i8`, so that what it writes reads back as the same type; an infinity
or a NaN has none, as it has no literal.

**Steps:**
1. `float64`, the equivalence type, with a test. *Built 2026-11-28:*
   library/float64.m; test/Conformance/extensions/float-types/
   run-float64.m.
2. `float32`: the type, literals, arithmetic, comparisons, conversions,
   type_info, unify, compare and copy, foreign code, I/O, flat messages
   and records, GPU code; `math_float32`; `benchmarks/math` in `float32`,
   which then measures libc against ocml on the gfx1030 too. *Built
   2026-11-28:*
   - Front end: the lexer takes the suffixes (`SkipFloatSuffix`); a
     literal rounds once to its type with APFloat (term-reader.cpp); the
     type checker types it by its suffix. `float16` and `bfloat16`
     literals are a NYI error until step 3, marked temporary.
   - Code generation: `f32`; `float32`'s operators, comparisons and
     conversions built in (MLIRGenBuiltins.cpp, `FloatConversion`); a
     word holds its bits in the low 32 (Lowering.cpp, `ToBits`,
     `FromWord`); arrays packed 4 bytes to an element, loaded and stored
     as `f32` (`ArrayWidth`); static constants keyed by width too, so
     a `float32` and a `float` of the same bits stay apart.
   - Runtime: the descriptor kind `Float32` (descriptor.h), a 4-byte flat
     field (record.h), 32 bits on the wire (encode.cpp), and boxed in the
     open layout, as `float` is, so that unification compares values,
     0.0f32 = -0.0f32, not bits (open.cpp, MLIRGenOpen.cpp).
   - OpenMP: reductions and atomic updates of `float32`
     (MLIRGenOpenMP.cpp, MLIRGenAtomic.cpp); `merk.array_element_ref`
     addresses a packed element, by a width found before lowering
     converts the types.
   - Library: library/float32.m, library/math_float32.m (math's
     functions but `solve_quadratic`, on `sqrtf` and the like),
     `io.write_float32`, `string.float32_to_string`.
   - Tests in test/Conformance/extensions/float-types/: run-float32,
     run-float32-target (host threads, sequential, and the GPU),
     run-float32-processes (a GPU process), reject-float32 and
     reject-float-suffix. Their oracle is a C translation, which
     utils/conformance/oracle.py now builds with cc, since `float32` is
     C's `float`.
   - benchmarks/math/math_loop32.* and `MATH_PRECISION=32` in
     compare-math.sh: measured on the gfx1030 2026-11-29 (the design
     document's Measurements, Math on the GPU): libc's `logf` and `tanhf`
     compute in double and are 7.8 and 18 times HIP's; the rest within
     30%, `pow` faster. A decision for Math on the GPU's options.
   - **Templated tests, begun 2026-11-28.** So that every path a `float`
     takes is tested for `float32` too, and later for the 16-bit types,
     the tests where a float goes through arrays, records, messages,
     roots, open terms, polymorphism, io.write, OpenMP or GPU code become
     templates, `run-x.mt`, written once with placeholders (`@T@`, a
     literal's suffix `@S@`, `@FROM_INT@` and so on;
     utils/conformance/instantiate.py) and run for each type its
     `% FLOAT-TYPES:` line names, float and float32 by default.
     oracle.py writes a block of RUN lines and expected output for each
     type, OUTPUT-FLOAT and OUTPUT-FLOAT32.
     - The oracle stays mmc: a `float32` instance compiles with stand-in
       modules, utils/conformance/emulation/float32.m and
       math_float32.m, whose `float32` wraps a `float` holding a value of
       C's `float`, and each operation computes in C's `float`, as merkc's
       code and library do on the host. A literal `1.5f32` becomes
       `float32.lit("1.5")`, rounded once from its digits, and mmc's
       `float32_value(1.5)` is printed as merkc prints it, `1.5f32`.
     - Chosen over a C translation of each test, decided with the user
       2026-11-28: most tests mix floats with ints, closures and type
       classes, which a translation would rewrite in C, where the
       stand-ins keep the whole program under mmc. A C translation is
       kept where a test needs exactly the library's single-precision
       functions (run-float32.m); the stand-ins' `exp` and the like are
       glibc's, as merkc's are on the host, but LLVM libc's on a GPU may
       differ in the last bit.
     - Where a float32 result depends on the order of additions, as a
       reduction's does, the template sums fewer terms or prints fewer
       digits for the narrower type (run-reductions.mt, `pi_precision`).
     - Pilot: types/floating-point-type/run-precision.mt (was
       run-double.m), flat-records/run-record-arrays.mt,
       openmp/parallel-do/run-reductions.mt with its translation, and
       openmp/target/run-arrays.mt with run-arrays-gpu.test, which checks
       that float32's arrays map fewer bytes.
     - Interactions: generate-interactions.py writes its two float
       features, layouts and flat-values, with the placeholders, so all
       their tests are templates, 40 with the nested ones, and the GPU
       process's -gpu.tests run both types on the GPU. A template's
       other modules (MODULES, FILES, the TRANSLATION) may be templates
       too; they keep their names, as each type's instance is in a
       directory of its own.
     - OpenMP target (run-cells, run-scalars, run-teams-loop) and GPU
       processes (run-gpu-kinds, run-gpu-record-arrays) are templates,
       their -gpu.tests run both types. A float32 maps 4 bytes into a
       region, a packed array 4 per element; a cell of float32s maps
       its words, as a notag of one does, the same as for float.
     - An Erlang TRANSLATION of a template is one too: it names its
       type with `-define(FLOAT_TYPE, @T@).`, and mercury_write.hrl then
       writes its floats as the stand-in does, `float32_value(X)`, and
       `?R(X)` rounds an operation's result to single precision.
     - The host's hand-written tests of that kind are templates too:
       type classes (the manual's point examples), existential types,
       open types, the standard ordering, univ, exceptions, a do loop's
       fromto, process declarations, a type_spec pragma and a type
       qualification. run-ordering compares infinity with 1.0e30, not
       1.0e300, which float32 cannot hold. A Prolog TRANSLATION may be a
       template as an Erlang one is: it asserts `float_type(@T@)` for
       mercury_write.pl. The stand-in's literal is parenthesised,
       `(float32.lit("1.5"))`, so that a minus before it negates it.
     - Left as they are: tests of float syntax or of float itself
       (syntax/tokens/run-floats, float-types/), reject-, nyi-, warn-
       and differs- tests, which are not templates.
     - Distribution (2026-11-28): a template may have NODES, its
       Erlang translation instantiated for each type before nodes.py
       runs it. run-remote-requests is one, the only distribution test
       that sends floats; it sends 0.1 too, which a float32 keeps in
       single precision across the wire.
     - c-data-passing-conventions/run-primitive-types is a template
       too (2026-11-28): a float32 is C's float, MR_Float32, both ways,
       as library/float32.m's foreign_procs already take it. @CT@,
       @C_IN@ and @C_OUT@ give the C type; mmc's instance reads the
       stand-in's word as C's float. Passing 0.1 shows that C gets
       single precision.
     - CodeGen and unit tests, decided with the user 2026-11-28: the 124
       CodeGen tests that use float stay float, as the Conformance
       templates cover their data paths. Instead float32 has its own:
       CodeGen/float32-lowering.m checks the IR of its arithmetic,
       negation, division check, packed arrays and descriptor, and
       float32-fields.m a cell's fields (a bug: a float32 field was 4
       bytes, and a static cell packed two into one word). Unit tests
       check the lexer's suffixes, the open layout and the encoder.
     - The random programs of utils/codegen-oracle take float32 with
       `--float32`: the layout generator's arguments, the class
       generator's bases (float32 and a notag on one) and the run
       generator's functions, whose operations round at each step.
       compare-runs.py gives mmc a float32 program through the
       stand-ins. Without the flag a seed's program is as it was.
       First runs, 2026-11-28: 80 layout programs (40 with arrays),
       30 class and 40 run programs, at -O0 and -O2 and with 64-byte
       heap chunks, all as mmc's.
3. `float16` and `bfloat16`, the same, arrays packed as the sized
   integers' are, arithmetic left to the backend; the driver's `-march`
   and `-mcpu` for the host, passed to `-fc1`'s `-target-cpu` and
   `-target-feature`.
   - *Driver built 2026-11-28,* as Clang's: on x86 `-march=` gives the
     CPU and `-mcpu=` is an error; on other targets `-mcpu=` gives it
     and `-march=`, an architecture with extensions there, is a NYI
     error. `native` is this machine's CPU with each of its features
     (`llvm::sys::getHostCPUFeatures`). Without either, no CPU, the
     triple's baseline as before. Clang names it, `x86-64`, which gives
     the same instructions in a different order (its scheduling model;
     checked 2026-11-28), so merkc keeps naming none. `-fc1` rejects a CPU its target does not know.
     Foreign C gets the CPU (`-march=` on x86) and the features.
     test/Driver/host-cpu.test.
   - *The types built 2026-11-28,* as float32 is, in the same places:
     `f16` and `bf16`, LLVM's `half` and `bfloat`, descriptor kinds
     Float16 (23) and BFloat16 (24), packed 2 bytes to an element in
     arrays and flat records, a cell's field a whole word, boxed in open
     terms, 16 bits in messages. Their arithmetic is left to the
     backend: x86-64 without AVX512-FP16 computes each operation in
     single precision and rounds it back, which gives the same result,
     and the GPUs have `f16` instructions. Conversions:
     - `from_float32` and `to_float32` too; between float16 and
       bfloat16 through float32, which holds both exactly.
     - A float or an int goes to bfloat16 through float32 rounded to
       odd (MLIRGenBuiltins.cpp, RoundToOddFloat32 and IntToOddFloat32).
       The backends round an int twice (int to float32 to bfloat16,
       wrong above 2^24) and call `__truncdfbf2` for a float, which
       libgcc before GCC 13 lacks, so a program would not link. Foreign
       C that converts a double to `__bf16` still calls it;
       math_bfloat16's fma rounds to odd itself.
     - The runtime is compiled by the host's C++ compiler, GCC 12 here,
       whose C++ has neither `_Float16` nor `__bf16`, so it takes them
       as their bits (runtime/float16.h), and the library's C passes
       them so; foreign C, compiled by clang, has both types,
       `MR_Float16` and `MR_BFloat16`.
     - *io.write prints a float16 or a bfloat16 as the float32 that
       holds it* (decided with the user 2026-11-28): the fewest of 6 to
       9 digits that read back as that float32, with the suffix `f16`
       or `bf16`. 0.1bf16 is `0.100097656bf16`, 3.375bf16 `3.375bf16`,
       65504.0f16 `65504.0f16`. Rejected:
       - The shortest text that reads back as the 16-bit value, 3 to 5
         digits for float16 and 2 to 4 for bfloat16, as NumPy prints
         float16. It hides which value it is: bfloat16's 3.375 printed
         as `3.38`, its 2048 as `2.05e+03`, float16's 65504 as
         `6.55e+04`, and 65500 is not a float16.
       - All of the value's digits. Too many: 0.1bf16 is
         0.10009765625, the least normal bfloat16 has 89 digits.
       - Exact, and short, would be a hex float, `0x1.9ap-4`, as C's
         %a. Mercury has no such literal, so io.write's text could not
         be read back; a separate conversion could give it, to decide.
     - OpenMP reductions and atomic updates of them were NYI errors at
       first; both are built now (below).
     - Tests: test/Conformance/extensions/float-types/run-sized-
       floats.mt, a template over float32, float16 and bfloat16 with
       mmc's stand-ins (utils/conformance/emulation/float16.m and the
       others, which round each result once to the type) as its
       oracle; run-float16-processes and run-bfloat16-processes, on the
       host and the GPU, with C translations; CodeGen/float16-lowering.m;
       unittests/Runtime/Float16Test.cpp, every bit pattern and midpoint.
     - *The shared templates run for all four types (2026-11-29)*:
       instantiate.py's DEFAULT_TYPES. A template whose values do not
       fit names its types: run-gpu-record-arrays' heats exceed
       float16's 65504. Where a sum's order would change its 16-bit
       result, the template sizes it by mantissa_digits: run-reductions'
       pi with 4 terms, run-teams-loop's array of 64 halves.
       - The Erlang translations round to 16 bits exactly
         (mercury_write.hrl, round16, as Round16); Erlang's floats have
         no bfloat16 and no infinity. The Prolog writer names any type.
       - For mmc, the C placeholders of a 16-bit type are double and the
         stand-in's emulated_float16_word, which rounds, as GCC 12's C
         has no _Float16 on x86-64.
       - A 16-bit float is not promoted to double in a variadic call, so
         run-primitive-types converts it for printf.
       - OpenMP reductions of float16 and bfloat16 are built: the type
         check took only int, float and float32, and the declared
         reduction's name now tells bf16 from f16 (add_reduction_bf16).
     - Atomic updates and captures of 16-bit elements (2026-11-29): the
       atomic lowering takes the 16-bit types' `+`, `-` and `*`, and
       merk.array_element_ref their packed arrays. The backends expand
       `omp.atomic.update` of an `i16` to a compare-and-swap loop:
       `lock cmpxchgw` on x86-64, `global_atomic_cmpswap` on the 32-bit
       word on the gfx1030. Test: openmp/target/run-atomic-floats.mt, a
       template over every floating point type, with mmc as its oracle
       through the stand-ins, on the host and the GPU.
     - The random programs take float16 and bfloat16 with `--float16`
       (2026-11-29): layout fields, class bases (each and a notag on
       each) and run functions, whose values stay below 1000.
       compare-runs.py gives mmc every sized float a program imports.
       Without the flag a seed's program is as it was. First run: 20
       layout programs, 20 with arrays, 20 class and 20 run programs,
       with --float32 too, at -O0 and -O2 and with 64-byte heap chunks,
       all as mmc's.

**Deferred, decided with the user 2026-11-28: `float128`.** Rare: quad
precision appears in a few scientific codes (ill-conditioned problems,
long accumulations, orbital mechanics) and as Fortran's `real(16)`, which
Flang supports, but GPU codes that need more than double use double-double
arithmetic, pairs of `f64`, instead. It would be host only (the AMDGPU
backend has no `f128` libcalls, so on a device a NYI error), soft float on
x86-64 (`__addtf3` and the like), with glibc's `*f128` math and
`strfromf128` for printing; it does not fit a word, so polymorphic code
would box it in a cell of two words; and its literal would be `1.5f128`.
Nothing in steps 1 to 3 depends on it. It comes back when a program
needs it, or with foreign code that passes `_Float128`.

**Deferred, decided with the user 2026-11-28: 8-bit floats.** They are
used today almost only in machine learning (from memory, not searched):
training in FP8 with NVIDIA's Transformer Engine (E4M3 forward, E5M2 for
gradients, a scale per tensor) and DeepSeek-V3's blocks of 128 with a
scale each; FP8 inference and KV caches in vLLM, TensorRT-LLM and SGLang,
and hipBLASLt on the MI300; OCP's Microscaling formats (MXFP8, MXFP6,
MXFP4, an E8M0 exponent shared by 32 values) and NVFP4 below 8 bits; and
FP8 gradients in all-reduce. Not in production scientific codes: mixed
precision there is FP16 or BF16, and the Ozaki scheme uses INT8. In every
use the values carry a scale, feed matrix units with `f32` accumulation
(MFMA, WMMA, tensor cores), and are converted in bulk, four to a
register; arithmetic on single 8-bit values is not done. So:
- A scalar type with arithmetic through `f32`, as first proposed
  (`float8_e4m3` and `float8_e5m2`, the OCP forms), would serve no
  program as they are written.
- Neither the gfx1030 nor the gfx90a has 8-bit float instructions, so it
  could be neither measured nor tuned here.
- The right design needs what Merkurius lacks: matrix operations, and a
  choice of scaling (per tensor, blocks of 128, MX blocks of 32).
- Nothing in steps 1 to 3 depends on it, and MLIR keeps the `f8` types.
- Storage alone, compressed arrays or messages, can be library code on
  `uint8` arrays with conversions in foreign code, if a program needs it.

It comes back as scaled block arrays and matrix operations, not scalar
types, when Merkurius has matrix operations, a gfx942 or later GPU is at
hand, or a program to show wants it (inference, compressed messages
between GPUs). What lowering would then face: gfx942 converts the FNUZ
forms, gfx950 and gfx1201 the OCP forms, whose negative zero, NaN and
exponent bias differ.

**Rejected:**
- One type `float(Size)`: Mercury has no type-level numbers, and its
  operators would need a typeclass, whose dictionaries cost in code that
  matters for speed. The sized integers are separate types, so these are
  too.
- `float` as `float32` on GPUs: the same program would compute different
  results on the host and a device. mmc's `.spf` grade (single-precision
  float) is the precedent, `float` 32-bit for a whole program; rejected
  too, as it changes every `float`, the library's with them, where
  separate `float32` values are chosen where they are wanted.
- Names without the size, such as `single` or `half`: C's `float` and
  `double` show how such names mislead, and Mercury's `float` is already
  64-bit. Decided with the user 2026-11-28: the size as a number,
  `float32`, `float16`, `bfloat16`, `float64`, as the sized integers.
- Implicit widening in mixed arithmetic: Mercury has none for integers,
  and silent rounding is a source of bugs.

The literal suffixes and the math modules' names were built as proposed
above.

## Booleans: what is left

*Noted 2026-11-28; the library's functions built 2026-11-29; arrays
left.* `bool` is the library's type
`:- type bool ---> no ; yes.` (library/bool.m), as in the manual, not a
primitive type. Mercury's conditions are goals, not values, so a
comparison makes no `bool`: in code generation it is an `i1` and a branch,
and `bool` only holds a truth value as data. What works and what is left,
checked 2026-11-28:

- **Values:** a type of constants only, so a value is a small integer in
  a word, `no` 0 and `yes` 1, with no cell (`!merk.term<"bool.bool">` in
  merk). `yes`, `no`, unification, comparison and `io.write` work.
- **The library's functions, built 2026-11-29:** `not`, `or`, `and`,
  `xor`, `or_list`, `and_list` and `pred_to_bool` in Mercury in
  `bool.m`, compiled into `libmerkstd`; the temporary NYI check and
  `bool` among MLIRGenTypeInfo's uncompiled modules are gone, so its
  descriptor is the library's. CodeGen/bool-library.m tests each, as
  functions, predicates and closures, at -O0 and -O2 with mmc's output;
  omp-target-library.m calls two in a target region, on the GPU too. The
  manual's `enum` instance is left out, as there is no `enum` module.
- **Arrays:** `array(bool)`, like an array of any enum, has elements of 4
  bytes (`ArrayWidthOfKind` in runtime/array.h: `Enum` is
  `kArrayBytes4`), where `array(int8)` has 1. Four bytes is C's size of an
  enum, which flat records share with C (`FieldLayout`). An enum of at
  most 256 constants could take 1 byte in an array, a quarter of the
  memory and bandwidth for flags and masks on a GPU, if its arrays need
  not match a C layout; to measure on a program that uses such arrays
  before changing it.

## Concurrency in merk, and what mrt is for

Discussed with the user 2026-11-27. Step 1 is being built (below); the
rest is proposed, nothing decided. Two questions came up together: whether processes and messages should be
operations of a dialect, and whether `mrt`, which is small, should stay.

### Processes and messages as merk operations

**Now:** `spawn`, `send`, `receive`, `new_mailbox`, `monitor` and `stop`
are predicates of `library/process.m`, implemented by foreign procedures
that call the runtime. A receive goal (`-freceive-goal`) becomes a call of
`receive` with a closure that selects the messages. In `merk` they are
`merk.call`s, `merk.foreign_call`s and closures; neither dialect has an
operation for them. Every pass that cares recognises them by the callee.

**What that means for a static analyzer,** as of deadlocks:
- *In lib/Semantics,* it can be done. `check-receives.cpp` is a small one
  already, warning of a mailbox whose arms leave out a constructor. The
  calls are found by their resolved predicates, the types (`mailbox(M)`)
  and modes are there, and the `io` state's threading orders each
  process's communication, which C and Go do not give. But it must see
  through the closures receive goals become, follow `spawn`'s closure to
  the process's body, and follow mailboxes through data, and it is tied to
  merkc's front end.
- *On merk,* only by matching callees' names and closures: fragile, and of
  no use to a tool outside this compiler.
- *On LLVM IR,* not at all.

**Proposed: operations in merk,** not `mrt`, as they are about meaning,
not layout: `merk.new_mailbox`, `merk.spawn`, `merk.send`, `merk.monitor`,
`merk.stop`, and `merk.receive`, which names each case's matcher
instead of taking a closure (decided at step 1, below). They lower to the same runtime calls as now, so the runtime does
not change. What they would give:
- *Analyses on merk.* The approach known for Go (from memory, to check:
  Lange, Ng, Toninho and Yoshida, ICSE 2018) extracts each process's
  communication from the compiler's SSA, where channel operations are
  instructions, and model-checks it. With these operations merk would be
  that kind of IR, and an analysis could be an MLIR pass.
- *Selective receive on a GPU.* A GPU process cannot receive selectively
  today, as the selector is a closure, which GPU code cannot make; so
  serghei-swe's strips receive with `any` and sort messages by hand
  (merkurius-serghei-swe, docs/INPROGRESS.md). With each case's matcher
  named, lowering calls it directly, and no closure is needed. This is the payoff
  that exists now.
- *Optimizations on messages:* receive arms inlined on the host too, sends
  to one target batched, and a message's flatness and last use at the
  operation itself; last use is a `moves` flag on `merk.foreign_call` now.

**Also, cheaper** (dropped, step 3 below): the runtime could report a certain deadlock, as Go
reports that all goroutines are asleep: every process of a node blocked in
a receive with no message, no deadline and nothing in flight to it. Across
nodes, or with GPU processes, "nothing in flight" is harder to know. The
runtime has no such check now.

**Steps, if taken:**
1. `merk.receive`, made from receive goals, lowered as now on the host,
   and made from its cases on a GPU, giving GPU processes selective
   receive. Tests: the receive goal's tests, and a GPU process that
   selects. Two commits:
   - *(a) Built 2026-11-27:* the operation, in code generation, and the
     host's lowering to the library's receive; nothing changes at run
     time. Tests: test/Dialect/Merk/receive.mlir, invalid.mlir's
     `RECEIVE-*`, and test/CodeGen/receive-goal.m's `MERK` and `LLVM`
     checks.
   - *(b) Built 2026-11-27:* a GPU process's receive goals. Tests:
     test/CodeGen/process-gpu-select.m, with its `-gpu.test`, and
     process-gpu-select-errors.m.
   - *(c) Built 2026-11-27:* the host's receive goals as (b)'s loop, with
     no closures and the runtime keeping a cursor per mailbox. Tests:
     test/CodeGen/receive-goal.m's `LLVM` checks, receive-goal-host.m,
     and the benchmark benchmarks/receive-goal.
   - *(d) Built 2026-11-27:* every `receive/5` is a plain `merk.receive`
     of one case (`plain`, giving `received(R)`), whose matcher is a known
     procedure, with its captured values, or a unit for a closure, the
     one captured value (MLIRGenCalls.cpp, `FormPlainReceive`). Lowering:
     - `any` with its ring kind, from `ReceiveInTarget`, is the device
       runtime's `merk_device_receive*` call in any compile, first, before
       omp-function-filter, which would remove a receive that names a
       host procedure (`ExpandDirectReceives`); the registers of every
       `-gpu.test`, SERGHEI's port and pingpong are unchanged.
     - On the host, every other is the loop of (c), where a closure's
       case calls the closure and `any`'s calls nothing. `any` alone is
       one call, `merk_select_first`, which takes the head or leaves the
       rest (timeout, closed, what a monitor left) to the loop.
     - On a device, any other is reported where it would run, before the
       filter (`RejectDeviceMessages`); in code a device does not run it
       is the library's call again (`ExpandPlainToLibrary`).
     A polymorphic receive's message stays its word, noted for the
     collector by R's type_info, as open.receive's is. Tests:
     test/CodeGen/receive-plain.m, invalid.mlir's `RECEIVE-UNIT-*` and
     `RECEIVE-PLAIN-CASES`, receive.mlir's plain round trip, and
     nyi-gpu-selective-receive.m. Measured with benchmarks/receive-goal's
     receive/5 cases and pingpong (design document, "Plain receives on
     the host"). Found on the way: pingpong's echo thread kept its
     mailboxes' handle cells, on the collector's heap, which a collection
     freed; fixed, with a run in pingpong.test at every allocation.
   - *(e) Built 2026-11-27, decided with the user:* a process about to
     block when no process anywhere is runnable spins first, yielding, up
     to `MERK_SPIN_MICROSECONDS` and the deadline, in every host wait:
     `merk_select_first`, the loop's wait and `merk_mailbox_wait`
     (`SpinBeforeBlock`, `NothingRunnable`). (d)'s faster receive blocked
     before a partner on another worker answered, and each block is a
     futex sleep and wake: pingpong's cpu-process on every worker took 4.4
     µs a round after (d), 3.9 before it, and 1.8 with the spin (design
     document, "Plain receives on the host").

   Decided with the user:
   - *Each case's matcher is a known procedure,* named by symbol, with
     the values its closure captured as operands, rather than the arms as
     regions. Desugaring already makes each mailbox's patterns a semidet
     lambda, `pred(Message::in, Selected::out)`, with the arm's number
     and the pattern's variables in `Selected`; code generation makes it
     a procedure, `<proc>$lambdaN`, which takes the captured values, then
     the message. Regions would mean making the arms twice, as code
     generation still needs the closure for the host's selector, or
     teaching desugaring a new form. An analysis reads the matcher's
     procedure as easily as a region.
   - *A GPU's order is per mailbox:* each mailbox's messages are tried in
     the order they arrived, the skipped ones before new ones, each with
     every case of its mailbox, but there is no order across mailboxes. The host takes the oldest selected
     message across all of them, by global stamps (library/process.m,
     `receive/3`); a GPU has no shared clock that is cheap to read on
     every send, and its mailboxes are separate rings. Documented as the
     GPU's rule, as a program must not rely on the host's.

   How (a) is made: `FormReceive` (lib/CodeGen/MLIRGenCalls.cpp) finds,
   just after the call of `process.receive_goal`, the chain of
   `process.selecting_matching` calls down to `process.new_selector`, and
   each case's `merk.closure`, whose entry's lambda procedure code
   generation records. It replaces the call with a `merk.receive` with
   the mailboxes, their messages' type_infos, the matchers, their captured
   values and the closures' layouts, which the collector needs, and
   erases the selector's calls and closures. A call of another shape
   stays a call. The operation's result has the goal's type,
   `receive_result(receive_arms(...))`, not the library's
   `receive_result(T0)`, so that lowering knows the selectors' type: the
   collector cannot describe a live `selector(T1)`. `ExpandReceives`
   (lib/CodeGen/Lowering.cpp), first in lowering, makes the library's
   receive again: a closure of a `$receive` entry of each matcher, which
   reads the captured values and calls it, a `selecting_matching` case of
   each, and the call of `receive_goal`.

   At first, (a) kept code generation's selector as an operand, with
   `receive_goal` as a `fallback` symbol that lowering called. The user
   asked why it was needed; it was not, only the quickest way to keep the
   host's code, and it made the operation say everything twice, with a
   selector an analysis had to ignore and closures kept alive where
   nothing used them. Rebuilt the same day without it. The host's receive
   then still made closures for the library's receive, until (c).

   `SpecializeKnownClosures` no longer sees the matchers' closures, as
   lowering makes them, but it never specialized these calls: it clones
   only a callee with a body, and `process.selecting_matching` is a
   declaration in a program's module.

   How (b) is made:
   - *The check of GPU code* (lib/Semantics/check-gpu-code.cpp) lets a
     receive goal through: the selector's calls and the result's
     `receive_arms` nesting are not values the process makes. The
     flatness check took `receive_arms(A, receive_arms(B, receive_none))`
     for a recursive type; a type in its own constructors is not
     recursive when it is a part of the enclosing type's arguments, as
     the nesting then ends (`PartOf`).
   - *Code generation* (`FormReceiveOp`), in a device's compile, gives
     each case's ring kind (a word, an array, or a copied term of a type
     whose type_info is known), and the type of what a matcher gives,
     the `X` of `receive_result(X)`, as `merk.ring_kinds` and
     `merk.arms_type`; or, if the device cannot make the receive, why, as
     `merk.not_on_device`, which lowering reports only where the device
     runs it, as the procedure may run on the host alone.
   - *Lowering,* after the device's filters, makes each such receive a
     `merk.ite` around an internal `merk.select`, whose then part makes
     `receive_message` of the matcher's word and whose else part, at the
     timeout or once every mailbox is closed, `receive_nothing`. A case
     whose message is not a word calls a `$select` entry of its matcher,
     which takes the word and makes the message's type before records are
     made, so that a flat record is unboxed as any received message is;
     LLVM inlines it. `Flatten` lowers `merk.select` (`LowerSelect`) to
     LLVM blocks: the runtime's `begin` and a `case` call for each case,
     then a loop of `next`, which returns the case's number or -1 and
     leaves the message in the state's first word, a branch on the case,
     a direct call of its matcher, failing to its `skip`, and `take` on
     success. No
     closure is made and nothing is called through a pointer, which
     would make the kernel assume the most registers.
   - *The runtime* (runtime/device/device.cpp, `merk_device_select_*`,
     all `noinline`) keeps the state in the process's arena (the arena's
     `select` word, made at its first receive goal), with a list per
     mailbox of the messages earlier receives took off the ring or queue
     and did not select. `next` gives each mailbox's saved messages, then
     polls the open mailboxes in turn with the receives' own functions
     and no time to wait, sleeping between rounds, until the deadline.
     A poll that finds a mailbox closed gives no message (`QuietlyClosed`)
     rather than failing; the case is then closed, and once all are,
     the receive gives nothing. As for a plain receive, a closed ring's
     messages cannot be read. Cases of one mailbox are a group, so that
     each message is tried with every case of its mailbox, in the cases'
     order, before the next message is: desugaring already makes a
     mailbox's selects one case, so a group of more than one is two
     variables of one mailbox.
   - *Freeing:* a selected copied message is freed by the select's code
     after its matcher succeeds (`FreeValue`, which knows the term's
     layout: its tag, and constants, which have no cell). That is right
     for a flat record, whose value the matcher takes out of the block;
     a message that holds an array or a cell may be in what the matcher
     gives, which the merk.free pass does not follow, so it is reported
     as not yet implemented (`CheckSelects`). A message skipped stays on
     the list until a later receive selects it; nothing frees one never
     selected before the process ends, when its arena goes.

   Found while building (b): a first version scanned the saved list for
   each case on its own, which with two cases of one mailbox could select
   a later message before an earlier one that the other case matched,
   and saved a new message one case skipped without the other trying it.
   Cases of one mailbox became a group before the first GPU run. The
   host's receive keeps the same order (the test's `loop`).

   Not done in (b), each reported as not yet implemented:
   - More than 8 cases in one receive (device.cpp, `kMostSelectCases`).
   - Receive goals outside a GPU process on a device, as in a target
     region.
   - *(f) Built 2026-12-18:* arrays and terms of cells as selected
     messages, as a ping that carries the pinger's mailbox. The select
     gives the messages to the goal's cases, and the merk.free pass frees
     them with what the matchers made of them (design document, The
     device runtime, "Selected messages in GPU processes"). Found on the
     way, each a leak in the pass: a two-case goal's arms, three cells a
     message; a sent cell that held a mailbox argument, with receive/5
     too; and the cells inside the arms of a goal of three cases. Tests:
     test/CodeGen/process-gpu-select-cells.m with its `-gpu.test`, which
     checks that the processes hold the same blocks after 1000 rounds as
     after 10, and frees.mlir's `kept`. Measured with
     benchmarks/gpu-select: receive goals 10% slower than receive/5,
     about 1.5 µs a receive.
   - *Tried, 2026-12-18, and dropped* (design document, Measurements,
     "Receive goals in GPU processes", with the numbers): arms without
     cells, the matchers' copies giving the arm's number and variables
     (about 650 lines, no gain: the cells are not the cost); the select
     sleeping between sweeps as receive/5 does (slower); a zero wait
     polling once without the clock and the stop's flag (no gain). Don't
     try these again without a measurement that points at them.
   - *Timed, 2026-12-18:* each step's ticks of the device's steady clock
     summed per process over receives 1001 to 101000 of
     benchmarks/gpu-select, three runs each, scratch code since removed;
     microseconds a receive, the mean. The clock's own reads and a lookup
     of the process's sums at each step add about 0.3 µs a step, more to
     the goal, which has more steps: rounds took 34.1 against 26.7.

     | Step | Pong goal | Pong receive/5 | Pinger goal | Pinger receive/5 |
     | --- | ---: | ---: | ---: | ---: |
     | begin | 0.71 | | 0.72 | |
     | case | 0.67 | | 0.67 | |
     | next, waiting included | 20.8 | 18.3 (receive) | 8.5 | 6.1 (receive) |
     | sweeps or polls a receive | 4.3 | 10.8 | 1.9 | 3.3 |
     | stop checks in them | 3.0 | 1.6 | 0.76 | 0.29 |
     | the poll that finds it | 3.9 | | 3.2 | |
     | matcher and its glue | 1.84 | | 0.95 | |
     | take | 0.39 | | 0.32 | |
     | between receives | 8.6 | 8.4 | 21.5 | 20.6 |

     Read: the goal's own steps, begin, case, the matcher and take, cost
     2.6 to 3.6 µs a receive with the probes, about 1.5 without, which is
     the gap: four calls into the runtime for receive/5's one, each
     touching cold state (the arena's select, its cases, SavedListOf's
     lists), with a stop check of host memory every sweep where receive/5
     checks every eighth poll. The cells (above) and the sleep are not it.
     Also seen: the pinger spends about 21 µs between receives in both
     forms, most of the round trip; its `ping(Self, I)` send is the likely
     cost, not timed apart.
   - *Deferred, 2026-12-18:* receive goals work everywhere and their
     speed is good enough for now; the candidates below wait.
   - *Candidates* (not built; each to be measured as above): a select of one
     mailbox, whose messages wait in no saved list, waits in the
     receive's own loop (DirectReceive with the select's milliseconds)
     rather than sweeping; begin and case one call for one mailbox; no
     call to take for a message that was not saved, which next can say;
     Deadline without the clock for a wait forever. Separately, why a
     term send between two processes of one GPU takes about 20 µs.

   Registers (utils/gpu/gpu-registers.py over every `-gpu.test`'s
   program, gfx1030 and gfx90a, 2026-11-27): the 120 programs without
   receive goals have the same registers, spills, scratch and occupancy
   as before. That needed the receives' closed checks to be a template
   flag (`Look<Quiet>`, `ReceiveWord<Quiet>` and the like): a first
   version called a check of the select's state from the shared
   receives, which changed 24 programs, by up to 2 VGPRs and a spill.
   process-gpu-select's kernel is no larger than process-gpu-messages',
   which receives copied terms without selecting: 114 VGPRs, occupancy 8
   and 540 bytes of scratch on gfx1030; 79, 6 and 528 (576) on gfx90a.
   `merk_device_select_next`, which inlines the three receives' polls,
   takes 75 VGPRs on gfx1030 and 62 with 23 spills on gfx90a, against
   `merk_device_receive_term`'s 53 and 50 with 20; it is not on the
   kernel's deepest stack, which is a send's copy. At first `next` gave
   the case and the message through pointers, as a `merk.foreign_call`'s
   outputs go, which made two stack slots in the process's procedure for
   every receive goal: 80 bytes for process-gpu-select's five, on the
   deepest stack, and 620 bytes of scratch. It now returns the case, and
   the loop loads the message from the state's first word.

   How (c) is made: `ExpandReceives` makes every host receive a
   `merk.select` too, with the type_infos as they are and no ring kinds,
   and `LowerSelect` makes the same loop with the host's runtime
   (runtime/mailbox.cpp, `merk_select_*`). What differs from (b):
   - *Order:* the host keeps its own rule, the oldest selected message
     across all mailboxes. `next` gives the candidates in stamp order:
     each mailbox's next untried message is looked at, and the oldest is
     offered to its mailbox's cases in turn. So the first a matcher
     selects is the oldest selected, as the library's receive found by
     letting each case scan and keeping the oldest. The library's check
     against the last stamp stays: a message is queued and stamped under
     its mailbox's lock, so every message stamped up to the last stamp,
     read before looking, is seen, and an oldest found with a later
     stamp makes `next` look again. With one mailbox nothing is compared.
   - *Cursors:* each mailbox's cursor is the last message its cases
     passed, which stays queued, as only the owner removes messages; the
     next is the cursor's `next`, and `take` unlinks the candidate there.
     The library's receive read each message by its position, walking
     the queue from its head each time, so a receive that looked past K
     messages took time in K².
   - *Monitors:* what a monitor left needs its function applied on the
     receiver's side. `next` gives -3 less the case, and the loop calls
     the library's `process.select_resolve` with the case's type_info,
     which applies the function and puts the message in the candidate's
     place, as `message_at` did; `next` then offers it again.
   - *Every mailbox closed* gives -2, and the loop calls the library's
     `process.select_closed`, the library's error, which a try goal can
     catch; a timeout arm does not run then, as before. A GPU process's
     receive gives nothing there, as (b) has it.
   - *The collector:* the matchers' and the library's calls are
     safepoints. `MarkSafepoints` takes `merk.select` for a call whose
     operands, the captured values and type_infos, are live at it, and
     `LowerSelect` gives each call a copy of the select's `merk.live`.
     receive-goal-host.m runs with a collection at every allocation and
     the root check on.
   - *State:* a process's, made at its first receive goal (`Process`'s
     `select`, freed when it ends); a thread that runs no process has its
     own. A matcher cannot receive, so one is enough. Selected messages
     are the collector's, so nothing is freed in the loop.
   - `merk.arms_type` is given in every compile, and a receive whose
     result's type code generation did not know keeps the matcher's word.

   The library's `receive/4` over a selector, which a program can still
   call, keeps its positions and closures.

   Measurements: the design document's "Receive goals on the host".

   Plan for (d), decided with the user 2026-11-27, built as planned but
   for the result: rather than naming the result's two constructors, the
   operation has a `plain` flag, as there are only the two results. One
   operation for every receive. After (c), only the receive goal is a `merk.receive`.
   `receive(Box, Selector, Timeout, Result, !IO)`, the receive that
   SERGHEI's port, mc-transport and UTS call (`any` at 27 sites,
   `counts_only` at one), is still the library's `scan` on the host, and
   on a device a call of `merk_device_receive*` that code generation
   makes (MLIRGenOpenMP.cpp, `ReceiveInTarget`). So every runtime change
   is made twice: the cursors of (c) do not help a selector that rejects,
   whose `scan` still reads each position from the queue's head. And an
   analysis of who receives from which mailbox (4 below) would not see
   most real receives. The split came from building (a) for the receive
   goal first, not from a reason to keep it.
   - *A case's matcher is a procedure or a closure.* Code generation
     makes every `process.receive/5` a `merk.receive` of one case. A
     selector that is a known predicate or lambda, as `any` and
     `counts_only` are, is a procedure, with its captured values, as a
     receive goal's matchers are. A selector that is only a value, from a
     variable or an argument, is the case's closure, an operand. The
     operation says, for each case, which it is.
   - *No library call below the operation,* not even as a fallback: a
     closure case's block in `LowerSelect` calls the closure
     (`merk.call_closure`) where a known case calls its procedure, and
     the runtime's candidates, cursors, take and skip are the same. That
     is not (a)'s first version, which the user rejected: there the
     library's receive was kept for every receive, so the operation said
     everything twice. Here nothing is said twice; a closure is the only
     form a selector value has.
   - *The result.* `receive/5` gives `received(R)` (`message(R)` or
     `timeout`), where the receive goal's operation gives
     `receive_result(X)` (`receive_message` or `receive_nothing`). The
     operation names the result's two constructors, so lowering's
     `merk.ite` makes either type, rather than code generation adding a
     switch from one to the other.
   - *Fast paths in lowering.* One case whose matcher cannot fail, as
     `any`, takes the oldest message: no loop and no matcher call. On a
     device it is the same call of `merk_device_receive*` as now, so the
     registers of every GPU program that receives stay as they are (the
     register check of (b), over every `-gpu.test`, is the bar). On the
     host it takes the head of the queue (a new `merk_select_first`, or
     `next` and `take` with no matcher between). One case that can
     reject, as `counts_only`, is the loop, with the cursor. Whether a
     matcher cannot fail is the procedure's determinism (`any` is
     semidet but always succeeds, so it is named: `process.any_2_0`, as
     `ReceiveInTarget` already finds it).
   - *A device keeps its limits.* A closure case is a call through a
     pointer, which makes a GPU kernel assume the most registers, so in a
     GPU process it is `merk.not_on_device`, reported as not yet
     implemented, as a polymorphic receive goal is. In a target region,
     where only `any` is received now, the rest stays not yet
     implemented, as `ReceiveInTarget` reports it.
   - *What stays the library's:* `receive/3` over a selector that a
     program builds with `new_selector`, `selecting` and
     `selecting_matching`, whose cases are a value: a selector can be
     built in one procedure and received on in another, as
     benchmarks/mandel's mandel-nodes.m does (`serve(Selector, ...)`).
     Besides tests, mandel-nodes.m and mandel-recover.m build selectors,
     each of two fixed `selecting` cases, which a receive goal would say
     with a fixed set of cases. A chain of `selecting` calls that ends in
     the receive's own procedure could become a `merk.receive` as (a)'s
     chain of `selecting_matching` does; a selector passed in stays the
     library's. Later, if a program needs it: a loop over the selector's
     cases, or the runtime's API called from the library.
   - *Library:* `scan` and `select` stay for `receive/3`; `receive/5`
     keeps its declaration, as the call code generation replaces.

   Tests and checks for (d): receive-goal.m and receive-goal-host.m stay
   as they are; a receive with a selector that rejects, with a closure
   selector, and with `any`, at -O0 and -O2 and under
   `MERK_GC_EVERY_ALLOC`; a selector value in a GPU process reported as
   not yet implemented. The register check over every `-gpu.test` must
   show nothing changed; every `-gpu.test`, and mc-transport's and UTS's
   lit tests, host and GPU. Measured with benchmarks/receive-goal and
   benchmarks/pingpong (whose CPU cases use `any`), before and after:
   `any` must not get slower, and a rejecting selector should get the
   loop's cursor.
2. `merk.send`, `merk.spawn`, `merk.new_mailbox`, `merk.monitor` and
   `merk.stop`, from the library's calls, lowered to the same runtime
   calls; the device's special cases of sends move onto `merk.send`.
   Being built, as separate commits; started 2026-11-27:
   - *(a) Built 2026-11-27:* `merk.send`, made from every call of
     `send/4` (MLIRGenCalls.cpp, `FormSend`), with the message in its own
     type, not the call's word. A send a device runs carries its key and
     its ring kind (`SendInTarget`), and is the device runtime's send in
     any compile, first, as a direct receive is (Lowering.cpp,
     `ExpandSends`); the registers of every `-gpu.test` are unchanged. On
     the host, any other is the runtime's `merk_send`, which takes the
     handle's cell as `merk_select_case` does, with no call of the
     library's `send`. On a device, any other says why in
     `merk.not_on_device`, is reported where the device runs it
     (`RejectDeviceMessages`), and is the library's call in code it does
     not run. `send` passed as a closure stays the library's. Tests:
     test/Dialect/Merk/send.mlir, invalid.mlir's `SEND-*`,
     test/CodeGen/send.m, and the omp-target send tests' `MERK` checks.
     Measured: no change to speak of (design document, "Plain receives on
     the host").
   - *(a') Built 2026-11-27, decided with the user:* the key left
     `merk.send`, which names the message's type instead (`as "int"`);
     lowering hashes it by `merk::SendOp::Key`, which the host's
     registration of keys and the team mailbox's key use too, so the IR
     says what is sent, not a number to look up. At run time nothing
     changed: the registers of every `-gpu.test` are the same, and
     omp-target-send-call.m checks the device's key against the host's.
   - *(b) Built 2026-11-27:* `merk.new_mailbox`, `merk.close_mailbox`,
     `merk.stop`, `merk.monitor` and `merk.demonitor`, made from every
     call of their predicates (MLIRGenCalls.cpp, `FormMailboxOperation`),
     with the type_infos the calls take. On the host, `close_mailbox` and
     `stop` are the runtime's `merk_close` and `merk_stop` with the
     handle's cell, as a send is `merk_send`; `new_mailbox`, `monitor` and
     `demonitor` are the library's calls again (Lowering.cpp,
     `ExpandProcessOps`), since a mailbox and a `monitor_ref` are
     abstract outside the library, which alone builds them: a module
     that only uses mailboxes has no layout for them. On a device, which
     has none of them, each says why in `merk.not_on_device`, and is
     reported where it would run; `monitor` is rejected before, by the
     front end, as its `monitor_ref` and function are not flat. Tests:
     test/Dialect/Merk/mailboxes.mlir, test/CodeGen/mailbox-ops.m, and
     Conformance/extensions/gpu-processes/nyi-gpu-mailbox-ops.m; the
     registers of every `-gpu.test` are unchanged.
   - *(c) Decided with the user 2026-11-27, (c1) built:* `merk.spawn`.
     **Now:** nothing below the front end knows a spawn.
     - A closure's spawn, `spawn/3`, `spawn/4` or `spawn_with_stack/4`,
       is the library's: `start` makes the mailbox, and
       `merk_process_spawn` copies the closure into the new process.
     - A kind written out, `spawn(Place, counter(A1), Box, !IO)`, is a
       call of the generated `'spawn_at$counter'(Place, A1, Box)`
       (desugar.cpp, `SpawnedKind`; convert-processes.cpp), which
       switches on the place at run time. At the host it is
       `'spawn$counter'`, a closure's spawn of a lambda that calls
       `m.counter(A1, Self)`. At a GPU, a kind declared on gpu is
       `spawn_kernel`, which gathers the arguments' words by the
       `gpu_argument` type class into a list, then an array, and
       launches by the module's and the kind's names
       (`merk_gpu_process_spawn`); any other kind is a software error.

     **Proposed operation:** the spawned body as a procedure with its
     captured values, as `merk.receive` names a matcher, so that an
     analysis can follow a spawn to the process's code:

     ```mlir
     %box = merk.spawn body @m.counter_4_0$words (%a1 : i64) at %place
         with %ti kind "counter" on_gpu
         : !merk.term<"process.place"> -> !merk.term<"process.mailbox(T0)">
     %box = merk.spawn body unit (%c : !merk.closure) stack %bytes with %ti
         : -> !merk.term<"process.mailbox(T0)">
     ```

     - `body`: a procedure that takes the captured values, then the
       mailbox, and gives the io state as a word, as the `$words` variant
       of a kind's predicate or of a named body does, which a spawned
       process runs; or a unit for a closure not known at compile time,
       the one captured value. A kind's spawn names the kind's predicate's
       variant itself, not the lambda of `'spawn$Kind'`. A spawn at a GPU,
       or at another node later, needs a known body: a `unit` body's
       closure is code of this process, which cannot leave it. This is
       Erlang's `spawn(Module, Function, Args)` against `spawn(Fun)`,
       with typed arguments; the source keeps Mercury's typed partial
       application, `counter(7)`, rather than a list of arguments.
     - Today's calls, for comparison: `process.spawn_4_0(ti, closure)`,
       `spawn_5_0(ti, place, closure)`, `spawn_with_stack_5_0(ti, bytes,
       closure)`, and for a kind `m.'spawn_at$counter'(place, args...)`,
       with no type_info, as the kind fixes the message type; the io
       state is no operand. A named body is a closure of its `$words`
       variant with nothing captured.
     - `at`: the place, a `process.place`, if the call has one; none is
       the host.
     - `stack`: the bytes of `spawn_with_stack`, if given.
     - `with`: the type_info of the mailbox's messages.
     - `kind` and `on_gpu`: a declared kind's name and whether it may run
       on a GPU, which lowering needs for the GPU's path.

     **Formed** in code generation from the call just made, as the other
     operations are (MLIRGenCalls.cpp, `FormProcessOperation`): calls of
     a kind's `'spawn_at$Kind'`, found by its process declaration, and of
     `process.spawn/3`, `/4` and `spawn_with_stack/4`. Desugaring and the
     generated predicates stay, as the front end checks a kind's
     arguments' types, modes and determinism by them. On a device, which
     cannot spawn, it is marked `merk.not_on_device`, as the others.

     **Lowering, in two commits:**
     - *(c1)* The calls they were: `'spawn_at$Kind'` for a kind, and the
       library's spawn for a closure, made from the body and its captured
       values as `ExpandPlainToLibrary` makes a closure. Nothing changes
       at run time; the operation is there for analyses and for (c2).
     - *(c2), only if a benchmark shows the cost:* without the closure or
       the list. At the host, a known body could start without making
       and copying a closure, as a GPU process starts by its kind's
       number (MLIRGenProcesses.cpp, `merk_process_dispatch`), the
       captured values copied as words; at a GPU, the arguments' words
       written straight into the array that the kernel takes, with no
       type class calls and no list. A benchmark of spawns a second, at
       the host and at a GPU, comes first.

       *Measured 2026-11-29 (design document, Measurements, "Spawns"):
       not worth building as it stands.* A host spawn is 3.6 µs, mostly
       the kernel's time: a `getrandom` call for the mailbox's secret
       and 1.4 page faults. Copying the closure is about 830 of 2,900
       instructions, perhaps 0.3 µs. A GPU spawn's call is 3.7 to 5 µs,
       of which the list and array are a few hundred instructions.
       What would pay instead, each to measure first:
       - the mailbox secrets from a generator per worker, seeded by
         `getrandom`, in place of a system call a mailbox;
       - at a GPU, the words' host memory and the arena from a pool,
         if the `ioctl` a spawn is their allocation.

     **Rejected:**
     - *Forming it in desugaring,* in place of `'spawn_at$Kind'`: the
       place's switch would move into lowering, and the front end would
       lose the generated predicates by which it checks a kind's
       arguments.
     - *An operation for kinds only,* leaving closures' spawns as calls:
       most programs and tests spawn closures, and an analysis that
       follows processes needs every spawn.
     - *The body always as a closure value:* an analysis could not see
       which code a process runs, which is what the operation is for.

     **Decided:** (c1) first, then (c2) only after a benchmark. The benchmark
     found (c2)'s savings small (2026-11-29); left unbuilt unless an
     analysis needs the closure gone.

     *(c1) Built 2026-11-27:* `merk.spawn`, formed from every call of
     `spawn/4`, `spawn/5`, `spawn_with_stack/5` and a kind's
     `'spawn_at$Kind'` (MLIRGenCalls.cpp, `FormSpawn`, `FormKindSpawn`);
     lowering makes each the call it was (Lowering.cpp, `ExpandSpawn`),
     by the closure's entry or the kind's `'spawn_at$Kind'`, kept in
     `merk.closure_entry` and `merk.spawn_at`, marked temporary until
     (c2). A closure that a variable still holds is kept. Tests:
     test/Dialect/Merk/spawn.mlir, invalid.mlir's `SPAWN-*`, and
     test/CodeGen/spawn-ops.m; the registers of every `-gpu.test` are
     unchanged.
3. *Dropped 2026-11-27, decided with the user:* the runtime's check of
   a certain deadlock on one node. It could only be sound by reporting
   just a node that nothing can reach: every process blocked in a
   receive with no deadline, nothing runnable, no process in a blocking
   call, no connection or listening socket, no GPU process, no parallel
   region and no thread without a process that uses the runtime. On a
   node of a distributed program it would never fire, and should not: a
   process that waits a long time for a rare message, such as a monitor
   of exceptional cases, is normal there, and even a quiet whole system
   with such a process waiting is no deadlock, so distributed termination
   detection answers no useful question either. What is left, single-node
   programs and tests, did not justify anything fatal in the runtime; a
   compile-time analysis (step 4) is wanted instead.
4. *Proposed 2026-11-27, to decide with the user:* static analyses of
   communication, on merk, now that every send, receive and spawn is an
   operation (steps 1 and 2).

   **The literature,** from memory, the titles and venues to check before
   they are cited in the design document:
   - Christakis and Sagonas, "Detection of Asynchronous Message Passing
     Errors Using Static Analysis" (PADL 2011), for Erlang: from a
     communication graph, receives that can never match what is sent,
     messages that nothing receives, and receives that block forever.
     Most of its work recovers the types that Erlang lacks, and that
     `mailbox(M)` gives us.
   - Lange, Ng, Toninho and Yoshida, "Fencing off Go" (POPL 2017) and "A
     Static Verification Framework for Message Passing in Go Using
     Behavioural Types" (ICSE 2018); Ng and Yoshida's dingo-hunter (CC
     2016): a CCS-like model of each goroutine's channel operations,
     taken from the compiler's SSA, model-checked for deadlock and
     liveness (mCRL2).
   - de'Liguoro and Padovani, "Mailbox Types for Unordered Interactions"
     (ECOOP 2018); Fowler, Attard, Sowul, Gay and Trinder, "Special
     Delivery: Programming with Mailbox Types" (ICFP 2023), the language
     Pat: a mailbox's type says what it must yet receive, and checking it
     gives deadlock freedom, with selective receive and unordered
     mailboxes, which is our model.
   - Background: D'Osualdo, Kochems and Ong's Soter (SAS 2013), Erlang
     abstracted to infinite-state models; Kobayashi's and Padovani's
     deadlock freedom by typing in the pi-calculus; Carbone and Montesi's
     choreographies, deadlock-free by construction.

   **Proposed, in this order,** each a warning with its own `-W` flag,
   in a merk pass after code generation and before optimization, so that
   inlining does not move what it sees and every operation still has its
   source location:

   (a) *Arms that can never select anything.* A receive's arm whose
   pattern's constructor no code can make. Constructors are made only
   where the type's definition is visible: for a type defined in the
   module's implementation, or exported abstractly, every value of it is
   made in this module. So the pass needs no flow analysis: a constructor
   that no `merk.construct` (or constant of an enumeration) in the module
   makes can never be sent, wherever a value goes before it is. A type
   exported with its constructors is skipped, as other modules may make
   its values. Values made by generic means, from a type_info (`io.read`,
   the `construct` module, decoding another node's message, which was
   made by the same program), are counted as making every constructor
   when the module passes the type's type_info to such a procedure.
   Example: `get(Reply)` is matched, but the module only ever makes
   `put(N)` and `stop`.

   (b) *A forgotten reply.* A mailbox handle taken out of a message by an
   arm, such as `Reply` of `get(Reply)`, that on some path through the
   arm's code to the end of the procedure, or to the process's next
   receive, is neither sent to, nor passed to a call, stored in a value
   or sent in a message: then the asker may wait forever. A path that
   passes the handle on counts as answering, so the warning is only for
   a handle provably dropped on a path, as in an if-then-else whose one
   branch replies and whose other does not. This is the commonest
   request/reply bug, and the ops make it a path-sensitive check within
   one procedure, over `merk.ite` and `merk.switch` regions.

   (c) *Constructors sent that nothing selects,* the converse of
   `-Wunselected-message` (check-receives.cpp): a constructor made and
   sent to mailboxes of a type, when every receive of that type in the
   module is selective and none selects it. Weaker than (a): another
   module that has a handle may receive with `any`, so only for a type
   whose mailboxes do not leave the module, which needs to know where
   handles go; after (a) and (b), if they find real bugs.

   **The operations the analyses need,** from the library predicates
   that code generation still makes calls of, or recognises by name;
   each formed from the call just made, as in step 2, and lowered back
   to it until a direct lowering is measured. In this order:

   (d) *The team operations,* `team_barrier`, `team_mailbox`,
   `team_number`, `team_slot` and `number_of_teams`, as merk operations
   (`team_mailbox` is now a special case in MLIRGenBuiltins.cpp). They
   make a check of GPU code possible, the GPU's counterpart of (a)-(c):
   a `team_barrier` reached under a branch on a value that differs
   between lanes or teams (a lane's or team's number, or what was
   computed from one, or a message only some received) hangs, the class
   of the lane-0 `RunProcess` hang of 2026-11-22 (lanes must not wait on
   another lane's branch). A warning, by a divergence analysis on merk
   from the operations that give a lane's or team's number. The most
   valuable of these, as such a hang resets the display's GPU.

   (e) *`send_request`,* a send whose message carries the mailbox for the
   reply, as `merk.send` with the reply's operand marked, so that (b)
   knows which handle is the reply, not guessing from a message's
   fields.

   (f) *Names and nodes:* `register`, `register_slot`, `unregister`,
   `lookup`, `lookup_name`, `lookup_remote`, `connect`, `connect_to`,
   `listen` and `listen_on`. A registered handle escapes to anyone who
   looks its name up, which (c) must know to be sound; a lookup gives a
   handle from nowhere in the module; and `connect` or `listen` marks a
   program distributed, which an analysis that assumes one node must
   know. MLIRGenOpen.cpp's list of process predicates by name (which
   read no message) would then be of operations.

   (g) *Exceptions,* `merk.throw` and `merk.try`, in place of the call of
   `exception.throw` and of the `try_*_entry` that code generation
   chooses for a try goal's determinism (MLIRGenCalls.cpp,
   `TryProcedure`). They allow a bottom-up analysis of which procedures
   can throw, so that a try around a goal that cannot needs no setting
   up, and a process body that cannot needs no path for its end by an
   exception; on the GPU, `merk.throw` lowers to the jump of exceptions
   step 3, in one place. For (b), a path that ends in a throw drops the
   reply handle: whether that is a forgotten reply is to decide with
   (g). Designed with exceptions step 4, which is still open.
   - *`merk.throw` built 2026-12-22.* A call of the predicate
     `exception.throw/1` is `merk.throw %value : T type %info`, with the
     type_info the call would pass (polymorphism analysis's, so an
     existential value's comes from where it was made), then `merk.fail`.
     Lowering's first step makes it the call of `exception.throw_1_0` it
     was, declared if the module lacks it, so the code is the same; a
     device compile's copier follows it to that procedure, which a GPU
     process still cannot call, reported at the throw as before
     (`Dialect/Merk/throw.mlir`, `CodeGen/throw-op.m` with mmc's output,
     `CodeGen/throw-op-device.m`). `rethrow` and the library's own
     `throw_univ` stay calls.
   - *`merk.try` built 2026-12-22.* A det or semidet try goal, with or
     without io (whose states have no bits), is `merk.try`: a goal region
     that yields its outputs, then succeeded, exception (the univ) and,
     with `can_fail`, failed parts, joined like `merk.ite`'s
     (MLIRGenCalls.cpp, `TryRegion`). Outlining (`RewriteTry`) makes the
     goal a procedure of an environment in the caller's frame, which is
     the closure the runtime's entry calls: slot 0 the goal's code, then
     the captures, then the outputs, which the goal writes before it
     succeeds. The op becomes a direct call of `merk_try_det` or
     `merk_try_semidet` and if-then-elses on the words it gives back. So
     a try no longer allocates a closure, an outputs tuple or an
     `exception_result` cell, and calls no library `try`; the exception
     part still builds `exception(Univ)` for the catches to take apart,
     on the throw path only. Rejected: LLVM's zero-cost exceptions
     (nounwind, musttail and statepoints on invoke).
     cc_multi and cc_nondet goals, `try_all` and explicit `exception.try`
     calls stay on the library path (`Dialect/Merk/try.mlir`,
     `CodeGen/try-goals.m`, `CodeGen/open-try-trail.m`). Measured
     2026-12-22 (`benchmarks/try-goals`, on top of 59d1d2f0acfb): a try
     goal around a call that is not inlined went from 12.2-13.8 to
     8.7-9.1 ns on the host, det, semidet, io and throwing alike. Left: folding
     the catches' construct and deconstruct of `exception(Univ)`;
     cc goals as `merk.try` with the goal in `merk.commit`.
   - *Tries that cannot catch removed, 2026-12-22.* Outlining's first
     step (`RemoveTries`) makes a `merk.try` whose goal cannot throw a
     `merk.ite` of the goal, the succeeded part and the failed part. What
     may throw: `merk.throw`, `merk.throw_if`, index checks, calls of
     closures, methods and continuations, generic unifications and
     comparisons (a user-defined equality may throw), receives and
     selects, a `merk.foreign_call` with `may_throw`, and a call of a
     procedure that may, to a fixpoint. A try's goal is caught, so only
     its parts count for the procedure around it. The io loop of
     `benchmarks/try-goals` went from 8.7 to 1.3 ns a try.
     - *Foreign code.* As the reference manual says ("Foreign code
       attributes"), `will_not_call_merkurius` C does not throw, and code
       that may call Merkurius may, unless it is
       `will_not_throw_exception`; an erroneous foreign_proc only throws.
       The library's C throws itself (`merk_library_error`), so
       Merkurius's attribute `may_throw_exception` says so, on `pow` of
       the four float modules, `require.software_error` and
       `time.monotonic_nanoseconds`. A `will_not_call_merkurius`
       foreign_proc whose C names `merk_library_error` or `merk_throw`
       without it is an error, as is `may_throw_exception` with
       `will_not_throw_exception`
       (`Conformance/extensions/foreign-throws`). Rejected: every foreign
       call may throw (string and most library calls would keep their
       tries), and `will_not_throw_exception` as the promise (it is about
       calls back into Mercury, and hundreds of procedures would need it).
     - *Across modules.* `-throw-summary <file>` writes
       `<module>.merkthrow`: for each procedure other modules may call,
       "throws", or the other modules' procedures it reaches. The reader
       (`-throw-summary-dir`) follows those chains to a fixpoint, and a
       procedure with no record may throw, so a writer needs no other
       module's summary and modules are written in any order. The library
       build writes its summaries beside its modules, without reading any
       (`-fno-throw-summaries`: they are being written), and the driver
       gives every host compile the library's; with several sources it
       first writes each one's from `-fc1 -emit-merk`
       (`CodeGen/throw-summaries.test`). Left: separate `-c` compiles of a
       program's own modules read only the library's, until interface
       files carry summaries; the library's own compiles read none; a
       summary job costs a front end run per source in a run with several.

   **Not made operations:** io (`io.state` is already a type of no size,
   and which procedures do I/O shows in their types); strings, whose
   operations are C foreign procs, rare in the code that matters for
   speed; and the rest (math, int, list), ordinary calls that LLVM
   inlines and optimizes. Arrays, all-solutions, typeclass methods,
   closures, type_infos, string comparison, receives and selects are
   operations already, and atomics and parallel loops lower to the omp
   dialect.

   **Later, if the cheap checks prove worth it:** a Go-style model of
   each process kind's communication, from `merk.spawn` bodies and the
   operations, model-checked; it needs to know which mailbox each handle
   is, and the states grow fast. And mailbox types, which would change
   the language: Mercury's modes, with unique and linear insts, could
   carry them.

   **Rejected:** the analyses in lib/Semantics, where
   `-Wunselected-message` is: the clauses are there, but a spawn's body,
   a receive's matchers and a send's mailbox are calls and closures to be
   recognised by name, which step 2 made operations of on merk, where an
   analysis also serves a tool outside this compiler.

   **Tests:** a test for each warning that must fire and for those that
   must not (a type exported with constructors, a handle passed to a
   call, a message read by `io.read`); and the analyses run over every
   example, benchmark, SERGHEI, mc and uts, whose findings are reported
   to the user before any warning is kept, to see whether they find real
   bugs or only noise.

   **To decide:** whether (d), then (a) and (b) with (e), then (f) and
   (c), and (g) with exceptions step 4, as proposed; and whether the
   warnings are on by default or only with a flag, until the runs over
   the existing programs show how noisy they are.

### Messages on the host: what is left (2027-01-01)

Found looking at what `message(T)` costs (2027-01-01), after the dead box at
a send was removed. Not started. In this order, measuring after each:

1. **A benchmark of the host's receive goal.** benchmarks/pingpong's CPU
   cases send `int`s and receive them with `receive(..., any, ...)`, so they
   take neither the receive goal's path nor a flat union's send. A case with
   a receive goal over a flat-union message, between two host processes,
   gives the baseline for 2 and 3. It is added to pingpong's `run.sh`, as
   host timing is done only with the scripts.
2. **Receive fusion on the host.** A host receive goal still builds its
   result as cells: the arm's value, `receive_arm(N)`, in the matcher, and
   `receive_message(...)` after `merk_select_take`. The goal's switch then
   takes them apart. A plain `process.receive` makes its `message(R)` cell
   too. On a GPU, `FuseReceiveSwitch` (Lowering.cpp) makes the switch the
   select's `merk.ite`, with the arms as block arguments, and no cell is
   made. The host gets the same. The counts of uses that the fusion relies
   on are sound since unused ops are swept first (chunk 1, step 5b).
3. **Sending a flat union without a box.** A flat union is a struct by
   value, and a host send still puts it in one cell before `merk_send`
   (`CodeGen/send-flat-union.m` checks for that one allocation). GPU
   processes already send flat messages by value. `merk_send` would copy
   the struct itself. It comes after 2, as the receiving side then no
   longer needs the cell either.

### mrt: make it a stage, or remove it

**Now:** six operations, `mrt.alloc`, `mrt.tag`, `mrt.untag`,
`mrt.primary_tag`, `mrt.field_load` and `mrt.field_store`, made and
lowered in the same walk of `Lowering.cpp`. There is no `-emit-mrt`, and
nothing works on `mrt`. Only `mrt.alloc`'s lowering does much: the bump
pointer, the limit check and the slow path; the others wrap pointer
arithmetic, loads and stores.

**The design document's list is out of date.** It puts `mrt.safepoint`,
`mrt.yield_check`, `mrt.spawn`, `mrt.send`, `mrt.receive`, the open terms'
`mrt.new_var`, `mrt.deref` and `mrt.bind`, and exceptions in `mrt`. None
went there: processes and messages are runtime calls, safepoints are
LLVM's statepoints made by the collector's rewrite, and open terms are
runtime calls. To be corrected whichever way is chosen, with processes and
messages moved to merk as above.

**Not folded into merk:** merk's rule is that its types are Mercury types,
with layouts chosen only when lowering, and `mrt`'s operations take LLVM
pointers and word offsets. In merk they would break that rule, and merk's
passes would have to know which operations have layouts.

**Two ways:**
1. *Remove it.* Lowering emits the LLVM dialect through helpers, with
   allocation one helper, so that the collector still hooks only its slow
   path. Simpler, and nothing is lost now.
2. *Make it a stage* (merk to mrt, passes on mrt, mrt to LLVM) for work
   that needs layouts chosen but an allocation still one operation, before
   it becomes branches and a call:
   - *Merging allocations:* several `mrt.alloc`s in a block become one bump
     and one limit check. LLVM cannot, as each already has its slow path
     and safepoint by then. Expected to help code that builds terms; not
     measured.
   - *Immutable cells:* a cell's fields do not change once it is built, so
     `mrt.field_load` could lower to invariant loads, which LLVM may hoist
     and reuse across calls and stores.
   - *Reusing cells* (compile-time garbage collection, Mazur): a cell known
     to be dead taken for a new one instead of allocating.
   - *A write barrier* for arrays' stores (Chunk 1: terms and allocation,
     step 3, left for chunk 3), needed only if the collector becomes
     generational.

**Recommended: 2, starting with merging allocations,** as the one
optimization that needs an allocation still whole. First measure: count
the allocations in each block of the benchmarks, to see what merging could
save, before building it. If none of these is wanted soon, 1 is cleaner
than keeping a stage that does nothing.

## Tensors and tiles

Opened 2026-11-29, from the decode layer's products (design document,
Measurements, "Decoding a large language model"); revised the same day
from `fixed` vectors and user-level tiles to one type, `tensor`. A
`tensor(T, [Shape])` is a value of statically many scalars, n-dimensional,
which the hardware computes on directly; a `tile` is the compiler's piece
of a tensor operation, the shape of one instruction, held in a wave's
registers in that instruction's layout. Programs write tensors; the
compiler splits their operations into tiles and the tiles into MFMA,
WMMA, `v_dot4` or FMAs.

**What led here.**
- The products' quantized weights are four signed bytes in an `int32`. A
  dot of two words written with shifts gives LLVM's `v_dot4_i32_i8`, but
  each word is rebuilt from its bytes first: 80 of the inner block's 177
  instructions. Plain C with casts does the same.
- An experiment, a library module `int8x4` whose `dot` called the builtin
  in foreign C (`__builtin_amdgcn_sdot4`, under `__has_builtin`), removed
  them: 96 instructions, the layer 1.5% faster (576 to 566 µs at context
  512, 640 to 630 µs at 4096, on the gfx1030). It was discarded the same
  day for the design below, which should give the same.
- The same dot written with clang's vector types, `<4 x i8>` loaded,
  widened, multiplied and summed, gives a clean `v_dot4c_i32_i8` in a
  loop, with no rebuilding (2026-11-29, gfx1030, `-O2`). So the
  instruction falls out of ordinary vector code: only scalar shifts hide
  it, and a tensor type needs no per-target C.
- `int32` words that the program treats as four bytes are not the
  program's meaning: a lane cannot be named, and any `int32` can be
  passed by mistake.

**The type.** `tensor(T, [D1, ..., Dn])`:
- *Statically many scalars:* `tensor(float32, [2, 3, 4, 5])` holds 120
  `float32`s. `T` is a scalar, `int8` to `int64`, `uint8` to `uint64`,
  `float16`, `bfloat16`, `float32`, `float64`, and `bool` for masks, as
  MLIR's vector elements are; dimensions replace nesting, so there are no
  tensors of tensors or of records.
- *A value,* not a reference: no header and no allocation, in registers
  when it fits, stored inline in records, in arrays and in messages as its
  bytes. An update makes a new value, which the compiler keeps in the same
  registers. `array(T)` differs on each of these: its length is a run-time
  value in its header, and it is a reference to a heap object, updated in
  place when unique.
- *The shape is part of the type:* a `[2, 3, 4, 5]` and a `[6, 20]` are
  different types, and an explicit reshape converts between them, free in
  registers (`vector.shape_cast`).
- *Layout* row-major, the last dimension fastest: stored, `V[i, j, k, l]`
  is at ((i·3 + j)·4 + k)·5 + l.
- *Operations:* indexing with one index a dimension, and with fewer, a
  smaller tensor (`V[i]` is a `tensor(float32, [3, 4, 5])`); element-wise
  arithmetic, comparisons and conversions (`widen`); reductions along
  chosen dimensions (`vector.multi_reduction`); transposes and explicit
  broadcasts; and contractions along chosen dimensions
  (`vector.contract`), of which `dot` and matrix products are cases:
  `dot(A, B)` of two `tensor(int8, [4])` is the sum of their widened
  products, an `int32`.
- *Records hold tensors,* and a record of tensors stands for a tensor of
  records, as structure of arrays, the layout GPUs want. A Q8_0 block is
  `q8_0(scale :: float16, values :: tensor(int8, [32]))`, flat, so
  `array(q8_0)` stores the blocks inline, 34 bytes each, GGUF's layout.
- *Arrays of tensors* hold them inline, as arrays of flat records do:
  `array(tensor(int8, [4]))` is the decode layer's weight words, an
  element one dword load.
- *Code generation:* MLIR's `vector` dialect, with `arith`; LLVM finds
  `v_dot4` (gfx90a, gfx1030), and on x86 may find VNNI (`vpdpbssd` with
  AVX-VNNI-INT8).

**Who holds a tensor: the context, not the use.**
- *In ordinary code and in loops of a lane an iteration,* a tensor is
  the lane's: small, in its registers, with elements indexed by a
  variable cheaply. A `tensor(int8, [4])` is one register and a
  `tensor(float32, [4, 4])` sixteen; `[2, 3, 4, 5]` of `float`, 64-bit,
  would be 240, more than a lane may have, and the compiler warns of a
  lane's tensor too large for its registers rather than spilling it
  silently.
- *In a loop of a team an iteration* (a tile loop), every tensor is the
  team's, spread over its lanes, as every tensor of a Triton program and
  every tile of a Tile IR block is. Such an iteration has no code of a
  lane: it is tensor operations, loads and stores. An element is not
  indexed by a variable there (Triton and Tile IR do not allow it), since
  it would be a shuffle across lanes or a trip through local memory.
- *Between the two* a tensor moves explicitly, stored to a view of an
  array and loaded back, which is where its layout changes.
- So what a tensor costs follows from the kind of loop it is in, which
  the source says, never from how it is used. A design whose tensors
  changed holder by their use, a lane's value becoming a wave's and an
  element access a hidden shuffle, was rejected for that.

**How a tensor operation becomes tiles.** A contraction of
`tensor(int8, [128, 64])` by `tensor(int8, [64, 128])` into
`tensor(int32, [128, 128])` in a tile loop:
1. *Split into the instruction's shape* (MLIR's unrolling to a native
   shape): gfx90a's int8 MFMA with a 32×32 result (`v_mfma_i32_32x32x8i8`)
   makes the result 4×4 tiles and K's 64 eight steps of 8.
2. *Distribute the tiles over the team:* with 4 waves, a 64×64 quadrant,
   2×2 accumulator tiles, each, the pieces of A and B each needs loaded or
   shared through local memory.
3. *Lay out each tile over its wave's lanes* as the instruction requires
   (MLIR's vector distribution; IREE's MMA layouts).
4. *Emit* `amdgpu.mfma`, then `rocdl`. On the gfx1030, which has no matrix
   units, the same steps end in `v_dot4` or FMAs over smaller tiles; on
   RDNA3 in WMMA.

A program's shapes then carry over GPUs whose instructions differ. `tile`
is the compiler's, not a type of the language: in the compiler a tile is a
small tensor, an MLIR `vector<32x32xi32>`, with a layout attribute saying
how its elements are spread over the wave's lanes, as IREE's layouts and
the `amdgpu` dialect's MFMA operands are. Offered to experts, as CuTe's
and Mojo's layouts are, it would be a tensor with a layout annotation,
not a new type.

**Tensors and arrays** (2026-11-29). A tensor is like an array of fixed
length stored inline, but it is a value, as an `int` is: copying it is
copying the number, with no uniqueness modes, no counts, and nothing else
holding it, which is what lets it live in registers and in messages. An
array is a reference with an identity, updated in place when unique. So
tensors are for computing and arrays for storing, with views between
them: a `tensor(float32, [1024, 1024])` would be a 4 MB value, copied as
one, and belongs in an array.

**Why the name `tensor`** (2026-11-29). The mathematical word for an
n-dimensional array of numbers, and Triton's for exactly this: statically
shaped values a program instance holds. Its shape in the type says it is
static wherever it is written; data sized at run time are arrays, seen
n-dimensionally through views. That MLIR's `tensor` is another thing
(Merkurius' tensors lower to MLIR's `vector`) only compiler developers
see, as with Triton's. Rejected:
- `fixed`, the 2026-11-12 name (flat records): not a standard name for
  this, and it suggests fixed-point numbers, as in Ada and COBOL.
- `vector`, MLIR's name, from vector registers and vector processors: it
  reads as one value a dimension, odd for n dimensions.
- `matrix` for the team's tiles and small per-lane 2-D values: the 4×4
  matrices people know are a thread's values with elements indexed, and
  `tensor` covers them with no second type.
- `grid`: GPUs' launch grids, and Merkurius' own stencil grids (Life,
  shallow water, the halo exchange), of which a tensor may be a part.
- `block`: Q8_0 blocks and blocks of arrays already.
- A tensor of non-scalars, the storage role `fixed(T, n8)` had for short
  inline sequences of records: no program has needed it; arrays of flat
  records and records with named fields cover what has.

**Compared with NVIDIA's CUDA Tile IR** (`cuda_tile`, an MLIR dialect,
CUDA 13.1 and later; cuTile Python above it;
https://docs.nvidia.com/cuda/tile-ir/sections/introduction.html):
- *The same:* opaque, immutable values of static shapes, whose layout
  over threads the compiler chooses; memory through views of arrays; one
  tile block for each output tile, a tile loop's iteration here.
  Mercury's values suit this better than CUDA C++ does: a tensor has no
  aliases.
- *Taken from it:* the holder a block (a team here), not a warp; shapes
  larger than an instruction, which the compiler splits; an algebra on
  them, not only matrix products; and the compiler's scheduling of loads
  against computation, asynchronous copies and pipelining.
- *Different by design:* a Tile IR kernel has no threads at all, while a
  GPU process mixes loops of a lane an iteration, lanes' tensors,
  messages and tile loops in one kernel. Tile IR is for NVIDIA only; AMD
  has nothing like it, the nearest being Triton's AMD backend and MLIR's
  `vector`-to-`amdgpu` lowering.

**Compared with Modular's Mojo:** lower, at the level of threads, as CUDA
and HIP are: thread and block indices, shared memory, barriers, warp
operations, `SIMD[dtype, width]` for a thread's vectors and
`LayoutTensor`, a layout algebra like CuTe's, for tiles over threads. Its
compile-time parameters let SIMD types, layouts and tiles be library
code: the argument for type-level numbers (Open).

**Across GPUs and nodes.** Tile IR stops at one GPU: a tile lives in one
tile block, and the IR has no other GPUs or nodes, which NVIDIA's
programs reach through libraries between kernels (NCCL, NVSHMEM). A value
with a holder, a shape and an explicit operation that moves it holds at
every level of Merkurius:

| Level | Holder | Value | Movement |
|---|---|---|---|
| lane | a thread | a lane's tensor | registers |
| team | an iteration of a tile loop | a team's tensor, as tiles | `load` and `store` through views of arrays |
| GPU | a GPU process | a block of an array | a message to a process on the node (Direct sends between the GPUs of a node, built) |
| node | a process on another host | the same block | a message over the network (the GPU-to-GPU goal) |

- *Distribution is tiling a level up:* an array partitioned into blocks,
  each held by a process on some GPU of some node, and a tile loop works
  inside the block its process holds.
- *Tensor-parallel decoding* is the program for it: each weight matrix
  split by rows across GPUs, each GPU process holding its shard, the
  activation broadcast to them, each computing its rows, and the partial
  results gathered or summed. In Merkurius these are processes and
  messages, the shards flat arrays, which are messages already; a CUDA
  program puts NCCL calls between its kernels. It is a concrete program
  on the route to messages between GPUs of different hosts (The order of
  the next pieces, decided 2026-11-07).
- *Communication overlapped with computation by tile* is where Merkurius
  could do better than the libraries: sending a tile loop's results as
  soon as they are stored rather than after the kernel, which
  Triton-distributed and NVSHMEM's fused kernels do by hand. A GPU process
  runs in its kernel and sends from there, so an iteration could store
  its output block and send it to a mailbox on another GPU while other
  iterations compute.
- *A team's tensors are never messages:* between GPUs the unit is a
  stored region of an array, so it needs a send of a view without copying
  it out first (Open). A lane's tensor, a value, is a message as its
  bytes.

**Rejected.**
- *A library function on `int32` words,* as the `int8x4` experiment was,
  or an `int32.dot4`: the words are not the program's meaning, the
  per-target C is avoidable, and `int32`'s interface is the reference
  manual's.
- *Bytes taken with a sign-extending `int8` conversion* instead of
  shifts: LLVM canonicalizes both to the same IR, and rebuilds the words.
- *A per-lane vector type and a separate user-level tile type,* `fixed`
  and `tile(T, Rows, Cols)` held by a team (the first version of this
  section, 2026-11-29): two types for one idea at two sizes, where the
  holder follows from the loop anyway.
- *Tiles held by a wave, the shape of one instruction* (the first
  sketch): it ties programs to one GPU's instructions, and gfx90a, gfx1030
  and RDNA3 all differ.
- *Waiting for an LLVM fix* of AMDGPU's dot4 combine, which should use the
  word itself when its bytes are taken in order. It is an upstream
  candidate that would help C as much as Merkurius (a four-line C case
  shows it), but nothing here depends on it.

**Open.**
- *Type-level numbers.* The 2026-11-12 design wrote lengths as markers the
  library declares, `n4`, `n16`, so that mmc still ran the programs.
  Shapes like `[128, 64]` want integer literals in types, and simple
  arithmetic on them for reshapes and contractions' result shapes, which
  is what lets Mojo's SIMD types and layouts be library code. A change to
  Mercury's type system, and programs that use it no longer compile with
  mmc; there are no users yet.
- *What is built in and what is library,* the level of the language: built
  in where the compiler must own a representation or prove something
  about it (tensors, their holders and layouts, views and their
  uniqueness, loop schedules, processes and mailboxes); library where it
  is composition (`dot`, quantization formats, collectives,
  partitioning); and what the GPU's runtime must give (peer-mapped
  memory, counted shared arrays, sends from kernels, asynchronous copies
  later).
- How a tile loop is written: a clause on `do` or a schedule, and what an
  iteration may do besides tensor operations (scalars of the team).
- *Functions over a team's tensors.* The loop decides who holds a tensor,
  so a predicate taking a `tensor(int32, [128, 128])` means a lane's value
  (probably too large) when a lane loop calls it and one spread over the
  team, in some layout, when a tile loop does; across a call both sides
  would have to agree on the layout. Proposed, as Triton does: what a tile
  loop calls is inlined, and specialized for its context as polymorphic
  code is specialized already, as a rule written down, not left implicit.
  What to do with a call that cannot be inlined (recursion, a closure): an
  error naming it, or a layout passed with the tensors.
- *Operations that depend on the context.* Indexing an element by a
  variable is allowed on a lane's tensor and not on a team's, of the same
  type. Proposed: the checker enforces it as it enforces other
  restrictions of a context (what a GPU process may call), with an error
  that says why: the element would be on another lane, reached by a
  shuffle or through local memory, so the program should store the
  tensor to a view and index the array.
- How much of splitting into tiles to take from MLIR's vector lowering
  (`vector.contract` unrolling, vector distribution, `amdgpu.mfma`) and
  how much to write: the instructions' shapes, layouts, the K loop and
  pipelining are what Tile IR's compiler and Triton do.
- Whether a team's tensor may be loaded from an array of lanes' tensors,
  so that both share storage.
- Across GPUs: how a view of an array is sent without a copy, and whether
  a send may start from inside a tile loop's iteration, before the loop
  ends. **Narrowed 2026-12-07:** a view is only the sender's way to name
  the region it sends, without first copying it into a message, and to
  send it from inside a tile loop as soon as it is stored. Two parts of
  the thoughts below are deferred:
  - *Sharing a region in place between processes on one GPU.* A large
    computation is one process that uses the whole GPU with its teams,
    and the messages between processes in a kernel are small (work items,
    sums, a pipeline's stages, UTS's subtrees), so nothing gains from it.
  - *A receiver reading a region in place in a peer GPU's memory.* That
    memory is remote: on the gfx90a system each die has its own HBM, and
    a peer's is reached over xGMI at a fraction of local bandwidth, so the
    receiver copies the region into its own memory once, which is the
    transfer anyway, and gets an ordinary array.
  - *So no slice is ever an `array(T)` value,* and an array keeps its
    layout, a header with its elements after it: no layout that keeps the
    length apart from the elements, so that a view could pass for an
    array, is needed.
  - *What would bring sharing back:* GPUs that share one memory, as an
    MI300X partitioned into several GPUs (CPX, with memory in NPS1), where
    a send between two of them could be a handle and its ownership. None
    is planned.
  - *The plan for moving and sharing arrays* between processes, of
    which views are the third part: Moving and sharing arrays between
    processes, postponed 2026-12-07.
  - OpenMP's array sections in `map` clauses are another thing: they map
    part of an array to a device, for data regions over several devices,
    which wait as that work is processes' (Who owns a mapped array).

  Thoughts so far (2026-11-29), with the deferred parts above:
  - *Planned before:* multi-dimensional arrays and views as strided
    descriptors following MLIR's `memref`, and shared arrays with views
    (GPU processes without `omp target`, the list of what is left). A
    view here is such a descriptor.
  - *What a view holds:* the array and a few integers. A 1-D slice is an
    offset and a length, two words more than a pointer, since the array
    carries its own length. A 2-D block is an offset, its rows and
    columns, and the row stride, the whole array's row length, which is
    all of the whole array's dimensions a view needs: its total size only
    checks, when the view is made, that the view fits, and accesses
    through the view are checked against the view's own shape.
  - *Cheap to use:* on a GPU a view is the same for every lane of a wave,
    so its fields are scalar registers, and an address is a scalar base
    and offset plus each lane's index, as cheap as AMD's addressing gets
    and what 32-bit indices want. A shape from the type, as a tensor's
    gives, leaves only the offset and the stride to run time, as Tile
    IR's tensor and partition views do.
  - *Cheap to send:* a handle to the array and the integers, tens of
    bytes. Within a GPU, or between the GPUs of a node with peer-mapped
    memory, the receiver reads the region in place, with no copy. Across
    nodes the region is copied: one RDMA from the region when it is
    contiguous, with no packing; a strided transfer or a gather when it
    is not.
  - *The cost is in the semantics, not the words.* Arrays are updated in
    place, so a sender that keeps writing a region it sent breaks the
    receiver's value. With uniqueness, a unique array splits into
    disjoint unique views, as Rust's `split_at_mut`; sending a unique
    view gives up its region, which comes back with a reply and joins
    the array again. An array no longer written may be shared by any
    number of read-only views.
  - *Lifetime:* a view keeps its array alive. Shared arrays are to be
    counted (GPU processes without `omp target`, shared arrays: designed,
    not built), so a view sent elsewhere would hold a count, and the array
    go with its last view.
- Who partitions an array across GPUs and nodes: the program, as now, or
  the compiler from a declared distribution, as Legion's partitions,
  Chapel's distributions and JAX's sharding do. A larger question than
  tensors; the program first.
- Collectives between processes, gather, all-reduce and reduce-scatter,
  are written by hand today; fast ones on direct sends would be the next
  library piece for tensor parallelism.

**Steps.**
1. Lanes' tensors: the type with element-wise operations, reductions,
   contractions and `dot`, on the host and in GPU processes. Tests by
   type, run at the host and on the GPU. The decode layer with `dot` on
   `tensor(int8, [4])`, which should match the `int8x4` experiment's
   instructions and time.
2. Tensors inline in records and arrays (flat records' step 3), and the
   decode layer's weights as `array(q8_0)`.
3. Teams' tensors: the tile loop, with the host's semantics first; then
   splitting contractions into gfx90a's MFMA, measured with a batched
   product against rocBLAS or hipBLASLt. This is for prompt processing
   and batched decoding, not batch-1 decode, which is bound by memory.
4. Across GPUs: tensor-parallel decoding of the decode layer over the
   GPUs of a node, its shards held by GPU processes and its partial
   results gathered by messages, measured against llama.cpp's and vLLM's
   tensor parallelism on the same GPUs (the gfx90a system); then sends
   by tile from inside the products' loop; then across nodes, when the
   user has several machines (The halo exchange).

## Moving and sharing arrays between processes

Planned 2026-12-07, postponed. A send copies its message into the
receiver's heap, arrays too (design document, Processes and mailboxes). Three
ways to send an array without copying it, of quite different cost, on the
host as on GPUs.

| | What it is | New in the language | In the runtime |
|---|---|---|---|
| Move | send a unique array (`di`): the sender gives it up | nothing: the mode says it | large arrays in a large-object space whose owner can change; no copy, no count |
| Share | `shared_array(T)`: read-only, any number of readers | one type, made from a unique array | a heap of its own, counted; a holder's collector drops its count when the handle dies |
| Views | a slice of an array, `view(T)`: a handle, an offset and a length (strided descriptors, as `memref`'s) | a view type | read-only views of a shared array are easy; unique views that split and join again, as Rust's `split_at_mut`, are the hard part |

- *What the modes give already:* an array is updated in place only
  through a unique reference, and mode checking forbids it through a
  shared one, so "read-only once shared" holds without a new rule. What is
  missing is the representation: an array lives in its process's heap,
  which its collector moves and frees, and a shared one must live outside
  every process's heap.
- *Why `shared_array(T)` is a type of its own,* not inferred from modes:
  code generation must know where the array lives, and counting every
  sent array was rejected as a cost the program does not see (design
  document, The device runtime, Rejected).
- *Erlang's experience,* with binaries over 64 bytes ("refc binaries"),
  counted outside the process heaps, sent by reference, and sub-binaries
  as views:
  - A process's collector did not count the bytes it held outside its
    heap, so a process that allocated little kept large binaries alive.
    The fix charges them to the process (the virtual binary heap), so that
    holding them brings its collection on. Shared arrays charge their bytes
    to each holder in the same way.
  - A small sub-binary kept a large binary alive, and programs cut it free
    with `binary:copy`. A view of a shared array keeps the whole array
    alive, so the program gets an explicit copy of a view.
- *No change to the layout of arrays:* a moved array and a shared one are
  whole arrays, and a view is a type of its own that never passes for an
  `array(T)`. So an array keeps its header with its elements after it. The
  price: code written for `array(T)` does not take a view without a copy;
  the library would need predicates for views, or a type class over both.
- *Uses:* a move for pipelines, a frame handed from one stage to the next
  (as the decision of 2026-11-13 noted for blocks of a GPU's heap); a
  shared array for read-only data that many workers use, such as a mesh,
  tables, weights, or the cross sections of Monte Carlo transport; views
  for sending a region of an array without staging it (Tensors and tiles,
  Open).

**Why postponed.** Within a process, OpenMP's loops already share an
array between threads and teams with no messages and no copies:
- the iterations of a parallel loop read the same array, and each writes
  its own part of it;
- maps from modes and the uniqueness and determinism checks make that
  safe;
- a large computation is one process that uses a GPU, or the host's
  cores, with its loops.

So the work that would split an array between processes is split between
iterations instead. Processes come in at a coarser grain, between GPUs and
nodes, where a send copies over a link anyway. A program whose processes
on one host or one GPU send large arrays to each other, measured to lose
time copying them, brings this back. Move comes first, since it needs no
new type, then shared arrays with read-only views. Unique views that split
and join again stay deferred.

**Shared arrays wait for a clear use** (2026-12-28, with the user). Not
added before a program needs them:
- *On GPUs they would likely never pay.* A GPU runs one process that
  parallelizes with OpenMP's loops, whose teams share its arrays already,
  with the checks of maps, uniqueness and determinism. Between GPUs the
  receiver copies a region into its own memory anyway, as a peer's HBM is
  reached over xGMI at a fraction of local bandwidth (Tensors and tiles,
  narrowed 2026-12-07), so a handle saves nothing. Only GPUs that share
  one memory would change this (an MI300X in CPX partitions with NPS1
  memory), and none is planned.
- *The host has a narrow case:* many processes reading one large
  immutable array, such as a table, a mesh or weights, each of which now
  pays a copy in time and memory. Erlang needs refc binaries because it
  has no other sharing. Here one process with OpenMP's regions shares
  within itself, so the case is only work that must be many processes,
  as a server's workers, not a computation that one process's loops could
  do.
- *The cost is more than a type:* a heap of its own, atomic counts on
  each send and drop, the holders' collectors charging the bytes (Erlang's
  virtual binary heap, above), the array library's predicates for the
  type or a type class over both, and failure. A process or a node that
  fails must give up its counts, which supervisors and the remote
  decrement of counted shared arrays across GPUs (One message transport,
  with backends, "Large messages: push, and who frees") must get right; fault tolerance is a promise of the
  language, so this is the part with the most risk.
- *Move first:* a sent unique array, with no copy, needs no new type,
  since `di` already says that the sender gives it up. It covers
  pipelines, a frame handed from one stage to the next, and within a GPU
  it is moving blocks from one list to another. Only many readers at once
  need sharing.
- *What would bring them in:* a measured program whose time or memory is
  dominated by copying one large read-only array to many processes on
  the host, and which move does not fix.

## A distribution library

Opened 2026-11-29, after the decode experiments (paused). Distribution as
library code, not partitioning by the compiler: the library holds data
spread over processes on places, GPUs of a node or other nodes, and gives
programs whole-array operations, written once with processes, mailboxes
and messages. The compiler's part is making that library code as fast as
hand-written code, by optimizations at the level of the merk dialect,
not deciding the distribution.

**What the library would give.**
- *A distributed array,* `dist_array(T)` (a name to choose), whose shards
  are held by processes on places, each shard an array or a tensor
  (Tensors and tiles), and a distributed tensor the same way.
- *Operations over the whole:* `map` and `reduce`; matrix products split
  by rows or columns; `gather`, `scatter`, `all_reduce` and
  `reduce_scatter`; halo exchanges for stencils (The halo exchange).
- *Distributions as type classes:* block, cyclic, block-cyclic, or a
  program's own, an instance saying which place holds which index and how
  an operation's pieces meet. Chapel's user-defined distributions are
  this, with support in its compiler; in Mercury they are ordinary
  library code.
- Tensor-parallel decoding (Tensors and tiles, step 4) would be a few
  calls to it: the weights a `dist_array` split by rows, the activation
  broadcast, the products local, the results gathered.

**Why Mercury suits it.** An operation's result depends only on its
inputs, so the library may reorder, batch and overlap its messages
without a program seeing it; a unique array split into regions may be
sent without copying, its regions given up until they come back (views,
Tensors and tiles, Open); and processes keep a failed shard's process
apart from the others (Failure).

**What the language and runtime must give the library.**
- Processes on places, typed mailboxes, and direct sends between the
  GPUs of a node: built (Direct sends between the GPUs of a node).
- Shared arrays, counted: designed (design document, GPU processes without
  `omp target`), not built; they wait (decided 2026-11-13).
- Views, to send a region of an array without staging it: planned, as
  the sender's naming of the region only; the receiver gets an ordinary
  array, and processes on one GPU share no regions (Tensors and tiles,
  Open, narrowed 2026-12-07).
- Messages between GPUs of different hosts: the goal decided 2026-11-07,
  waiting for several machines (The halo exchange).
- Collectives: the library's first piece, on direct sends, since the rest
  builds on gather and all-reduce.

**Where optimization at the merk level comes in.** Library code that is
as fast as a program written by hand:
- inlining the library's operations into the loops that use them, and
  specializing them for the distribution's instance, as type classes are
  specialized already (The specializer);
- fusing a library `map` with the computation around it;
- turning "compute a block, then send it" into sends from inside the
  loop as each block is stored (Tensors and tiles, Across GPUs and nodes);
- removing copies where a value is only passed on.

This is how JAX's collectives are library functions that XLA optimizes;
here the library is in the language the compiler sees.

**OpenMP's proposals for distributing across devices.** Nothing came of
them in the specifications, as far as found (2026-11-29):
- *`target spread`,* a construct that splits a loop's offload over a list
  of devices in chunks, with a `devices` clause naming them and a
  `spread_schedule` clause for the split (an SC21 poster, with a
  clang/LLVM implementation; and a paper on a set of directives for
  multi-device programming, distributing data and work among devices).
  Research proposals, not in the specification.
- *HOMP,* Hybrid OpenMP: interfaces that distribute a parallel loop's
  computation and data over several CPUs and devices, compatible with
  the standard; research.
- *A `map` clause that depends on the device's number,* with overlapping
  sections for ghost cells (arXiv 2309.01906, generalizing hierarchical
  parallelism with a `level(devices)` construct); research.
- *OpenMP 6.0* (November 2024) has none of these: no construct over
  several devices, no list of devices, no clause distributing data (GNU
  libgomp's checklist of 6.0's features). Nearest are memory
  partitioners, a `partitioner` allocator trait and the
  `omp_init_mempartitioner` routines, which split one allocation over a
  memory space's resources but leave the computation on one device; and
  `OMP_AVAILABLE_DEVICES`, which lists devices for the environment.
- So an OpenMP program distributes across devices by hand, a `target`
  with a `device` clause for each chunk, as Intel's guide for its
  multi-stack GPUs shows. A Merkurius program would call the library.

**Others to compare with when designing it:** Chapel's distributions
(library-level, with compiler support); Legion's partitions and regions;
JAX's sharding, `shard_map` and collectives, optimized by XLA; Charm++'s
chare arrays (distributed objects that migrate); Global Arrays, UPC++ and
HPX's distributed containers; Kokkos' remote spaces over NVSHMEM.

**Open.**
- The distributed array's interface: what a shard is (an array, a tensor,
  a view), and how a program reaches an element that another place holds
  (not at all, through a message, or through a one-sided read where the
  hardware has one).
- How a distribution's type class is written, and how much of it the
  specializer must resolve at compile time for the library to be as fast
  as code written by hand.
- Who owns a shard's process: the library, started by it, or the
  program's own processes, joined into a distributed array.
- What happens to a distributed array when a place fails: the shard lost,
  restored from a checkpoint, or recomputed (Failure; the fault-tolerant
  SERGHEI plan's checkpoints).
- Whether collectives are processes of their own (a tree of them), or
  steps each shard's process takes.

**Steps.**
1. Collectives on direct sends between a node's GPUs: gather, broadcast,
   all-reduce, reduce-scatter, measured against RCCL on the same GPUs
   (the gfx90a system).
2. `dist_array` with a block distribution, `map`, `reduce` and halo
   exchanges, its stencil measured against the halo exchange written by
   hand.
3. Matrix products split by rows and by columns; tensor-parallel decoding
   as its test, when the decode experiments resume.
4. The merk-level optimizations above, each measured on what the library
   emits.

## Who owns a mapped array: data regions and several devices

Open design, 2026-12-04. A data region's promise ("the host does not use a
mapped array's elements in the goal", design document, Target regions, "Data
regions") can be broken without any error, and the result is wrong only on a
GPU. Several devices add three more ways to lose writes. All four have one
cause: with target regions, data moves between a device and the host, and so
between devices, only through the host's copy, at moments the program does not
name. GPU processes do not have the problem: each process owns its arrays, and
data moves only by messages, which are copies made where the program sends
them. The strips program is the multi-GPU pattern that is safe by
construction. That contrast is worth a paragraph in the papers.

**Decided 2026-12-04: case 1 first, cases 2 to 4 deferred.** Work across
several GPUs should use processes, where the cases cannot arise, so the
checks for several devices wait until a program needs OpenMP across devices.
Case 1 happens on one GPU with plain OpenMP, the ground of the loops, so it is
checked now. Until then, cases 2 to 4 stay promises, and the design document
says that several devices are processes' work.

**Review, 2026-12-06.** The line drawn: what is called checked has no silent
holes, and the rest is a stated promise. Found and closed:

- Two holes in case 1's check, each a stale host read on the GPU with no
  error: an array returned through an `in` argument (`id(A, B) :- B = A`),
  and a call that clobbers two arrays, where only the last one's versions
  reached the outputs. Summaries now say which inputs each output may be;
  the outputs of a callee whose code is not seen may be any array given.
- `no_host_access` also promises that device work the C starts on the
  arrays has finished when it returns, as a vendor library's stream is not
  ordered with libomptarget's copy back.
- Offload is mandatory by default (design document, Target regions). A
  region falling back to the host would be case 1 by another route, but
  libomptarget chooses the fallback for the whole program, not per region,
  as a build for another GPU on the gfx1030 showed: the data region and its
  regions all ran on the host, with the right result. So the default closes
  a silent slowdown, not a wrong answer.
- `if` and `nowait` on target constructs, and a device clause that names the
  host, are not supported, decided by the user the same day: a target
  construct's code and data go together (design document, Target regions,
  "No if and no nowait"). They were the remaining ways for one region to run
  on the host, or for the host to run beside a region.

### The four cases

**1. The host uses a mapped array in the goal.** Reproduced on the gfx1030
(2026-12-04; step 1 makes it a test):

```mercury
steps(N, !A) :-
    %$omp target data map(tofrom: A)
    (
        add_one(N, !A),            % on the GPU: every element + 1
        array.set(0, 100, !A),     % on the host: the host's copy only
        add_one(N, !A)             % on the GPU: its copy still has 1 at 0
    ).
```

From `[0, 0, 0, 0]`, the sequential build prints `[101, 2, 2, 2]`, and the GPU
build prints `[2, 2, 2, 2]`: the copy back at the region's end overwrites the
host's write. A host read is stale the same way: `array.lookup(!.A, 1, X)`
after the first `add_one` gives 0. Three things make it worth a static check:

- The mode checker accepts it. Inside the goal `!A` is an ordinary unique
  array, so `array.set` is legal, and moving the write into a predicate of
  another module changes nothing.
- The run-time check does not fire. `array.set` updates in place, so the state
  variable leaves as the array that came in; the check catches only a replaced
  array, as `array.copy` or `resize` give.
- Tests without a device cannot find it, since there the elements are the
  host's.

It is the bug OpenMP leaves to the C programmer, who must write `target update`
around the host's write.

**2. A target region on another device.** OpenMP keeps what is present on each
device apart. A data region keeps the array on its device; a target region with
another `device(D)` finds it absent there, and maps it again from the host's
copy:

```mercury
    %$omp target data map(tofrom: A)     % the default device, say 0
    (
        add_one(N, !A),                  % on device 0
        %$omp target device(1) teams distribute parallel do index(I) upper(N - 1)
        ( for(I, 0, N - 1), fromto(!.A, A1, A2, !:A) do ... )
    )
```

Device 1 starts from the host's copy, which lacks `add_one`'s result, and
copies its result to the host when it ends; the end of the data region then
copies device 0's copy over that. On one GPU, or on the host, the program is
correct.

**3. Written sections that overlap.** In the design document's pattern, a
parallel loop over devices maps a section of B `tofrom` on each, and each
region copies its section back as it ends. If two written sections overlap, as
a halo mapped `tofrom` by mistake, the last copy back wins, and which one that
is varies between runs. Today this is the parallel loop's promise ("sections
that are written must be disjoint").

**4. Reading halos that another device writes.** Sections mapped `to` may
overlap, as halos do, while nothing writes them in the same step: read A,
write B, swap. If one array is read through `to` sections and written through
`tofrom` sections in one parallel loop over devices, one region's start copies
its halo from the host while another's end copies its rows back, so the halo is
old, new, or half of each. This too is a broken promise ("or one reads what
another writes").

### The rule

**A data region gives its device the array for the goal's extent.** Inside the
goal the array may be used only by target regions on that device. Each case is
then checked where it can be checked cheaply:

- **Case 1 is checked statically.** Host array accesses must carry no check,
  as performance comes first, so the host's use has to be excluded at compile
  time.
- **Case 2 is checked when a region starts.** The owner is a device number,
  usually known only at run time: a data region without a `device` clause uses
  OpenMP's default device, which the program may set. Comparing two constant
  devices at compile time is an optimization.
- **Cases 3 and 4 are checked per parallel loop.** The promise is about
  iterations, not about timing, so the check does not depend on which regions
  happen to run at once.

### Case 1: what the host part of a procedure touches

An analysis gives each procedure, for each array argument, whether its host
part reads or writes the elements. The host reads them in more ways than
calls:

- an array operation, or a call that does one;
- a closure call whose callee is not known, given the array;
- the array escaping: put in a term, or captured by a closure, so that a later
  deconstruction can reach it;
- `send` and `spawn`, whose deep copy reads every element, so a stale array is
  sent;
- a polymorphic call where the array is a value of a type variable, whose
  generic `unify`, `compare`, printing or copying read the elements, and a
  unification of two bound arrays;
- a `foreign_proc` call given the array, a trace goal that names it, and
  `throw` of it.

The analysis follows the array's versions, not only the variable the map
names: each state variable's version, a plain assignment, and the outputs of a
call that took the mapped array as `di`, which are taken to be still mapped. A target region's
goal is not the host part, so `add_one` touches nothing on the host, and
`steps`'s goal touches `A` through `array.set`. It runs after mode and
determinism checking, over the module's call graph, as the GPU-code check does
(`lib/Semantics/check-gpu-code.cpp`), bottom up over strongly connected
components. In a data region's goal, a host use of a mapped array is an error
that names the array and the chain of calls, as "`A` is mapped to the device
by the target data region at line 17, but `array.set` writes its elements on
the host (in `steps`, line 20)". The fix it suggests: do the write in a target
region, or end the data region, write, and start another.

- **Builtins.** Every `merk` array operation that reads or writes elements is
  a use: `lookup`, `set`, `elem`, the `unsafe_` ones, `fill`, `copy`, `foldl`
  and the rest. `size` and `bounds` read only the header, which the host keeps,
  so they are not.
- **Other modules and foreign code.** Two kinds of code are not seen: a
  `foreign_proc`'s C, never, and another module's procedures, until summaries
  cross modules. **Decided 2026-12-05:** a `foreign_proc` promises with the
  attribute `no_host_access` in its attribute list, as `promise_pure`
  promises purity of code the compiler cannot see (built, step 2); other
  modules' procedures are to be inferred, not declared (step 6), once it is
  sure that the inference covers what programs need. `no_host_access` says
  what it promises (`device_only` would read as "callable only on the
  device"). Rejected: a comment directive beside the declaration, with a
  sentinel of its own, as a promise that is part of the language should not
  be a comment; a `:- pragma`, which mmc rejects as unknown; and an attribute
  list in the declaration, `:- pred [no_host_access] p(...)`, which needs new
  syntax in `:- pred` and `:- func` and, for a procedure of the module,
  restates what inference finds and can go stale. mmc rejects an attribute it
  does not know, as it does Merkurius's process declarations.
- **Higher-order calls.** A mapped array passed to a closure call is an error,
  as the callee is not known. After specialization a known closure is an
  ordinary call.
- **Sound insts only.** The check follows variables, so it relies on merkc's
  sound array insts, where an array has one name. Under `-fmmc-uniqueness`,
  `B = A` followed by `array.set` on `B` passes the mode checker, and the
  alias hides the use. With that flag the check is not a guarantee, and says
  so.

### Case 2: a table of owned arrays

The runtime keeps a small table of the arrays that data regions own: the
array's pointer, the owning device, and the region's source position. A data
region adds its arrays when it starts and removes them when it ends; nested
regions on the same device leave the outer entry. Each target region's map
looks up the arrays it maps, and throws a software error if one is owned by
another device, as "the array A is owned by device 0 for the target data
region at line 12; this target region is on device 1". A data region on another
device throws the same. The cost is one lookup for each mapped array at each
launch, far below a launch's own, and nothing on host accesses. Without a
device or OpenMP the table is kept too, with every device number taken as
given, so that a program that names two devices fails on the host as well, as
the replaced-array check does. Once data regions take sections, an entry is a
section, not a pointer: in the pattern of a parallel loop over devices, one
array is owned by several devices for disjoint parts, and a key of the pointer
alone would report a false conflict. A throw out of a data region must remove its entries, or later
regions would fail for nothing: the runtime's record of the region, which a
throw already releases (design document, "Data regions", Exceptions), is where
the entries go.

### Cases 3 and 4: sections per parallel loop

A `%$omp parallel do` loop opens a scope, which its iterations' target regions
find through a thread-local pointer, so through calls too. Each region records
its sections in the scope as it starts: written for `from` and `tofrom`, read
for `to`. A section that overlaps a written section of the same array recorded
by another iteration throws a software error naming both regions and the
overlap, whether or not they run at the same time. The scope is cleared when
the loop ends. The halo pattern passes, as its read and written sections are of
different arrays. A thread-local pointer does not reach the threads of a
parallel loop nested in an iteration, so the scope is passed to a nested
parallel region's threads explicitly; otherwise their regions would record
into a scope of their own, and overlaps between the outer iterations would
be missed. Bounds that are affine in the loop's index could be checked
at compile time later, which removes the run-time check when they are.

### One GPU, overlapping sections

Cases 3 and 4 are not only about several devices: a host parallel loop whose
iterations launch target regions on one GPU with overlapping sections of one
array overlaps too. libomptarget may turn that into an error of its own, as it
refuses to extend a mapping that is present. It cannot arise yet, since
neither target nor data regions take sections (`map` on `target` is "not yet
implemented"); a test on the gfx1030 goes with sections.

### Rejected

- **A `device_unique` inst** that the data region gives the goal, which target
  regions accept and host array operations, whose modes ask for `array_ui` or
  `array_di`, reject. A helper such as `add_one`, declared `array_di`, must
  accept the goal's array too. If `device_unique` may stand where `unique` is
  expected, `array.set` accepts it as well and nothing is checked; if it may
  not, every procedure called in a data region needs a second mode, or inst
  polymorphism, for code that is otherwise plain Mercury. And with several
  devices the inst would have to name the device, a run-time number, which
  needs dependent types.
- **A mapped flag in the array's header**, which host accesses check and
  answer with a `target update`. It costs a load and a branch on every host
  access, `unsafe_` ones included, and makes the host's code depend on device
  state.
- **A check only against regions running at the same time** for cases 3 and 4.
  Whether two regions overlap in time varies between runs, so it would find
  the race only sometimes.

### What stays a promise

That iterations of one loop, within a target region across its teams, or
across the regions of a parallel loop, write disjoint elements of an array
they share, and none reads what another writes. This is OpenMP's own promise,
the row "Independent iterations" that the backup slide marks as not checked.

### Steps

Step 6 is the one decided, if the inference proves strong enough, and it
waits until a program passes a mapped array to another module (below); 3 to
5 wait (above). Step 0, the region's end on the exception path, step 1, the
host-touch analysis, and step 2, the `no_host_access` attribute of
`foreign_proc`s, are built (design document, Target regions, "Data regions").

3. The table of owned arrays, with its error. It was to be tested on one
   GPU with the initial device as the second device; since a device clause
   may no longer name the host (2026-12-06), it needs two GPUs, as on the
   gfx90a system.
4. The parallel loop's scope for sections. Cases 2 to 4 on two devices need
   the shared gfx90a system, on two dies, pinned.
5. Later: the static check of affine sections.
6. Summaries across modules, in interface files, so that a mapped array may be
   passed to another module's procedure that does not use it (below); for
   OpenMP code with kernels in other modules, not for `dist_array`.

### Step 6: host-access summaries in interface files

**Waits until a program needs it** (corrected 2026-12-07). Today's error is
safe: the check rejects, it never miscompiles, and a kernel can live in the
module that calls it, or the data region can end before the call. The note
of 2026-12-05 had step 6 wait for `dist_array` and the collectives, as "the
programs step 6 is for", which was wrong: as designed (A distribution
library), they hold their shards in processes, which own their arrays and
trade copies by messages, and use no data regions, so the host-access check
never sees a shard. Step 6 is for OpenMP code: a data region that passes a
mapped array to kernels in another module, as a library of kernels written
with target regions, or a solver module called inside a data region. None
does yet (checked 2026-12-07): the four benchmarks with data regions, `life`,
`life_two`, `front` and `bandwidth`, and the decode experiments' `matvec`
are single modules, and the SERGHEI port, Monte Carlo transport and UTS run
on GPU processes.

**Revised, 2026-12-05, after review: summaries that name their callees.**
The design below stores finished summaries, which are transitive (a's
depends on b's, which depends on b's callees), so it forces a compile order.
That clashes with Build mode, where interfaces are written in stages without
an order, so that modules that import each other work and compiles run in
parallel; mmc has the same problem with `.trans_opt` files. Instead:

- Each module records, per array argument, whether its own host code uses
  the elements, and which other modules' procedures, and argument positions,
  it passes the array to. The four cases are decided when the summary is
  written, so the chains hold only first-order calls: a closure call, a
  polymorphic use, and a method call at an unknown instance are uses, and a
  `foreign_proc` keeps its `no_host_access` promise.
- The importer chains them to a fixpoint, reading summaries only. A cycle
  with no direct use is no use. Each module's record carries the digest of
  its own source, and the importer checks every record of a chain against
  it, not only those of its direct imports: otherwise a module edited two
  links away leaves a stale "no use" in place. Within one run of the driver
  the records cannot be of different builds; in interface files they can.
- A record also says which array outputs may be which inputs, as the
  summaries within a module do since 2026-12-06. No module waits for another, as device
  bytecode is already written without copying other modules' procedures.
- Where: now, in the host bytecode that the host-inlining plan's step 1 has
  the driver write when one run compiles several sources, which covers
  tests, benchmarks and programs built in one run; later, in the interface
  file's optimization section, which carries "analysis results". Separate
  `-c` compiles keep today's error until then.
- To confirm before building: the pass that writes the bytecode records the
  cross-module calls instead of reporting them, and `no_host_access`
  survives into the bytecode.

What follows is the first design, kept for its staleness, format and
coverage reasoning, which the revision mostly keeps.

Design, 2026-12-05. **Superseded (above):** summaries cross modules in
interface files, not by analysing imported implementations again in every
compile. This is
the first part of interface files to be built (design document, Modules and
interface files): the module loader keeps reading declarations from source
until the rest of the format exists.

**Why.** A mapped array passed to another module's procedure is an error
today, though the procedure may only launch target regions, as a library of
kernels does (`dist_array` and the collectives, named here at first, are
not: they use processes, not data regions; corrected above, 2026-12-07).
With summaries no declaration is written on the
procedure. Analysing imports' implementations again was rejected: every
compile would type-, mode- and determinism-check every module it imports,
transitively, and a library could not ship without its source.

**What a summary says.** For each procedure that the module exports, by
`pred` or `func`, name, arity and mode number, and for each argument: no use,
reads or writes, with the use at the end of the chain (what, and its file,
line and column), so that an importer's error points into the other module,
as a chain inside a module does now. Every exported procedure is listed, with
no uses if it has none, so that a missing entry means "not known" rather
than "no use". Mode numbers are the declarations' order in the interface,
which importers see; inferred modes are never exported.

**What it is about.** The summary is of the code the module was compiled to.
Without `-fopenmp` a target region's loop runs on the host, so the summary
says its arrays are used, and an importer compiled with `-fopenmp` reports
that use, which is right: that object's loop does run on the host. Under
`-fmmc-uniqueness` aliases are not followed, so the file records the flag,
and an importer with sound insts warns that summaries from that module are
not a guarantee.

**Who writes and reads it.**

- The host compile of a module writes `name.mint` after semantic analysis,
  into `-module-dir` (default: the directory of `-o`'s file, else the current
  one), as Flang writes `.mod` files. A device or process-image compile
  writes nothing: summaries are of the host part.
- It is rewritten only when its contents change, so that a build system
  rebuilds importers only then (design document, Build mode, "Rebuild only
  what changed"); `-MD` lists the interface files read.
- `check-host-access` reads a callee's module's file when it meets a call of
  another module's procedure given a mapped array or a version of one, from
  where the module loader finds sources: the importing module's directory,
  the `-I` directories, the library directory.

**Format.** Text, one record per line, so that lit tests check it with
FileCheck and a diff shows what changed, with a version line so that later
sections, the declarations and the optimization section, can be added or the
format changed:

```
merkurius-interface 1
compiler <version> <target triple>
module omp_kernels
source <digest of omp_kernels.m>
flags openmp
uses list <digest of list.mint>
proc pred add_one 3 0 - -
proc pred poke 2 0 writes(array.set omp_kernels.m:16:13) -
```

LLVM's bitstream was considered: the content is small, and text is what the
tests read; the declarations' section may choose otherwise.

**Staleness.** A summary from an old file would be unsound, and so would one
whose module's own callees changed since: if `b.q` calls `a.p`, and `a.p`
starts writing its array, `b.mint` still says `b.q` does not, though `b.m` is
unchanged. So a file records the digest of its module's source, and the
digest of each interface file whose summaries it used (`uses`). A reader
checks both: the source against the file the module loader read, the `uses`
against the files as they are now. A file that fails is not used, and the
error that results names why, "the interface file of b is out of date, as a
has changed since b was compiled; recompile b". The build system normally
prevents this, as `-MD` makes `b` depend on `a.mint`; the check keeps the
result sound when it does not.

**Order.** An importer needs its imports' files, so the driver, given several
modules, compiles them in import order rather than the order given (design
document, Build mode). Modules that import each other form a cycle, which the
reference manual allows: a reader ignores a file whose `uses` names the
module being compiled, so a call across a cycle has no summary and is a use,
and the error says that summaries do not cross an import cycle. Which module
of a cycle gets the false error depends on the order, which is accepted for
now: cycles are rare, and no answer is unsound.

**The library.** The compiled library modules write their files beside their
sources in the build's library directory, and they are installed with them.
Builtins (`array.size` and the others) keep their entry in the pass; a module
that is not compiled, as `builtin`, has no file, and a call of it given a
mapped array is a use.

**What it covers, and what it does not.**

- Covered: a procedure of another module whose host part is plain code or
  target regions, to any depth of calls and modules, and polymorphic ones,
  as a summary is per argument whatever its type.
- Still a use: a closure call, a method call whose instance is not known, and
  a `foreign_proc` without `no_host_access`, as in one module. Specialising a
  higher-order call with a known closure, or a method call at a known
  instance, makes it an ordinary call (Optimizations, specialization), and
  only then does a summary help; until then a library procedure that applies
  a closure to an array cannot be given a mapped one.
- Not checked: instance methods across modules beyond that.

**Steps.**

6a. The writer: `name.mint` with the summaries, written only when changed,
    `-module-dir`; a test reads it with FileCheck.
6b. The reader in `check-host-access`: the summaries of another module's
    procedures, the digests, and notes that point into the other module's
    source; tests for a kernel in another module (sequential and on the
    gfx1030), a missing file, a stale one, and a cycle.
6c. The driver compiles its inputs in import order; `-MD` lists the files
    read; the library writes and installs its files.

**To decide:** the extension. `.mint`, for Merkurius interface, is proposed:
`.int` is Melbourne's, `.mod` Flang's, and `.mi` reads as LLVM's `.mir`.


## Nodes: launching, workers and remote spawn

Designed 2026-12-05, from a review of what makes programs on several nodes
awkward. Today a script starts node 2, reads `listening PORT` from its
output, passes the port to node 1 and sets the cookie and a temporary HOME
(`test/CodeGen/Inputs/two-nodes.py`, `benchmarks/pingpong/pair.py`). Each
program's `main` picks its role from argv. Node 2's `main` spawns and
registers the processes itself, as no process can be spawned on another
node. So a ping carries the pinger's mailbox (`pingpong`'s `-processes`
runs), and a handle that arrives from a third node is dropped, as there is
no address for its node.

Three gaps, designed separately: how nodes start and find each other, what
runs on each node, and how a process gets onto another node. Starting a node
from a running program comes after them.

### What a node is

A `node` stays what it is: an abstract value holding the 128-bit random node
id that handles carry (`library/process.m`, `node(int, int)`). It is neither
a name nor an address. A program gets one from the launcher's table
(`nodes`, `node_rank`), from `connect`, from `start_node`, from
`node_of(Mailbox)` and from `this_node`. Addresses appear only where a
connection is made: in the launcher's table, in `connect("host:port", ...)`
and in a resolver (below). So a node keeps its identity if its address
changes, a restarted node is a new node, as the fence requires (Failure),
and a handle names the node however it was reached.

### Step 1: the launcher and the node table

HPC's convention, as MPI, NCCL, GASNet and Chapel follow: a launcher starts
N copies of one binary, each reads its rank and the job's size, and they
exchange addresses once, before `main`.

- **`merkrun`**, in `merkurius/utils/`, generalising `pair.py` and
  `two-nodes.py`. It starts N copies, locally or over ssh in batch mode, so
  that a prompt fails rather than hangs. It makes a random cookie per job
  and passes it, the rank, the size and node 0's address in the environment,
  never in argv, which `ps` shows. It prefixes each node's output with its
  rank, and gives each node its share of the GPUs: separate GPUs
  (`ROCR_VISIBLE_DEVICES`) when there are enough, else halves of the CU
  mask in whole WGPs, as `pair.py` does. It kills whatever is left when the
  job ends.
- **Under Slurm or an MPI launcher,** the runtime reads their rank
  variables instead (`SLURM_PROCID`, `SLURM_NTASKS`, `OMPI_COMM_WORLD_*`),
  or PMIx where it exists: no daemons, no ssh between compute nodes, and
  the scheduler has bound GPUs and NUMA domains already.
- **Start-up.** Every node listens, then sends node 0 its node id, its
  address and its place table; node 0 sends everyone the whole table, and
  only then does any `main` start, so that no node sends before its peer
  listens.
- **Connect on first use.** A send to, or a monitor of, a node in the table
  with no connection connects first. A handle passed on by a third node then
  works. Today a monitor of a node not connected gets `noconnection` at
  once; with the table it connects first, and gets `noconnection` only if
  that fails. The fence still refuses a node id that is in the table but was
  lost.
- **A resolver that can be swapped**, as Erlang's since OTP 21: node id to
  address. Its sources are the launcher's table, then the starter acting as
  a registry (step 4). A per-host daemon, as EPMD, only if programs started
  separately ever need to find each other. **Rejected: EPMD now.** It is a
  daemon per host, shared by every user and outliving the job, which lists
  nodes without authentication and needs port 4369 open; it neither starts
  nodes nor tracks membership, and the launcher already knows every node.
- **Network interface.** `MERK_SOCKET_IFNAME`, as NCCL's
  `NCCL_SOCKET_IFNAME`, chooses it on hosts with Ethernet and Slingshot or
  IPoIB.
- **Fault injection** names peers by rank when there is one, so that a
  replay does not depend on connection order.

**Built 2026-12-05** (design document, Remote mailboxes, "Jobs"):

- `runtime/node.cpp`, `merk_node_start`, called from `main` before the
  main process: `join` and `table` frames, protocol version 3. Node 0
  binds `MERK_ROOT`; the others bind their host's port 0, try node 0 every
  100 ms until `MERK_START_SECONDS`, and send their rank and address.
  Node 0 waits for every rank, naming those missing at the deadline, and
  sends the table; two nodes with one rank end the job.
- `SendToPeer` connects to a node of the table first when it has no
  connection, so a send, a lookup, a monitor, a `down` and a stop all do.
  One such connection is made at a time (`dialLock`); a fenced node is not
  connected to.
- Rank variables: `MERK_RANK`/`MERK_SIZE`, else Slurm's, Open MPI's and
  PMI's, used only when `MERK_ROOT` is set, so a program that srun starts
  is not a job unless asked. Under Slurm the batch script sets `MERK_ROOT`
  to the first host of the allocation and a port.
- `library/process.m`: `nodes/3`, by rank, and `node_rank/4`. A program not
  started as a job is a job of one node.
- `utils/merkrun`: `-n`, `--hosts` (ssh in batch mode, the cookie on its
  standard input), `--port`, `--cu-mask` split in whole WGPs per host,
  `--gpus-per-node` (checked against each host's GPUs before any node
  starts, which merkrun counts in the kernel driver's topology, 2026-12-18),
  `--output lines|ranks`, `--timeout`. A failed node ends
  the job after five seconds; merkrun exits with node 0's own failure, else
  the first one's, and not with those it killed. Every node runs `main`
  until step 2.
- The fault injector numbers a peer by its rank.
- Tests: `CodeGen/process-job.m`, a ring of four nodes with no `connect`,
  and a handle from a third node, plus the start-up's errors;
  `Utils/merkrun.test`.

Not built in step 1: the place tables in the start-up, which step 3 needs
for `places(Node)`; PMIx; ssh and Slurm are written but not run, as this
machine has neither a second host nor Slurm. A lesson from the ring test: a
node that ends is lost to the others, and fenced, so a node that another
still needs to reach must not end first. Node 0 tells the others to quit
there, as workers will end with node 0 in step 2.

### Step 2: main and workers

**Decided:** main runs on node 0 only, and the other nodes are workers: they
start with no `main`, serve spawns, and end when node 0 ends, as in Erlang,
Chapel and Ray. Programs lose their argv dispatch, and `dist_array` wants
this model. SPMD, every node running `main` as MPI ranks do, is a launcher
option (`merkrun --spmd`) for ports such as SERGHEI.

- **A worker ends** when node 0 ends or stops it, or when its connection to
  node 0 is lost: it stops its processes, which ends its persistent kernels,
  and exits, as `mandel-nodes`' workers do by hand today.
- **`:- initialise` procedures run on every node,** as spawned processes
  may depend on them; a program that wants them on node 0 only tests
  `node_rank`.
- **A worker has no command-line arguments.**
- **Exit status.** A worker's `io.set_exit_status` goes to node 0 as part of
  the reason it ended; `merkrun` exits with node 0's status, or the first
  failure's.

**Built 2026-12-05** (design document, Remote mailboxes, "Jobs"):

- `runtime/main.cpp`: a worker runs its initialisers, meets the others,
  serves (`merk_node_serve`) until node 0 ends the job, runs its
  finalisers, stops its processes and exits. Its command line is its name
  alone. Node 0 runs `main`, then `merk_node_end_job`: an `end` frame to
  every worker, and a wait, up to the tick time, for each to close its
  connection, so that node 0's exit resets no connection before a worker
  has read the frame.
- A worker that loses node 0 before the `end` says "node 0 was lost; this
  worker ends" and exits with 1.
- **Changed from the design: every node runs its initialisers before the
  nodes meet** (`merk_node_start` reads the variables before any process;
  `merk_node_meet` meets, after the initialisers). Node 0's `main` starts
  only once every node has joined, so what an initialiser registers on a
  worker is there to look up without waiting; before step 3 that is how a
  worker gets work at all. An initialiser sees a job of one node.
- `MERK_SPMD=1`, `merkrun --spmd`: every node runs `main` and ends on its
  own. Without it merkrun takes node 0's end as the job's, and kills workers
  left after five seconds.
- **Not built:** node 0 stopping a worker, which comes with `start_node`'s
  stop (step 4); a worker's exit status reported to node 0, as merkrun sees
  every node's status itself; that is needed for nodes `start_node` starts.
- Tests: `CodeGen/process-job-workers.m`, echoes that initialisers register on
  the workers, node 0's end and its failure; `process-job.m` runs its ring
  with `--spmd`.

### Step 3: remote spawn by kind, node and place as one value

- **One value.** `place` gains a constructor: `host ; gpu(int) ;
  at(node, place)`, where the inner place is the node's host or one of its
  GPUs. `at(this node, P)` is `P`. Handles already carry node and place
  together, and the library then treats a GPU of another node as one of this
  node's. `places(Node)` lists a node's places, from the place tables
  exchanged at start-up.
- **By kind, not closure.** `spawn(at(N, gpu(0)), counter(0), M, !IO)` is the
  kind spawn the compiler already makes of a kind written out with its
  arguments. The request carries the kind's module-qualified name, its
  fingerprint (Remote spawn, in the design document) and the arguments,
  encoded as messages are. The other node checks the fingerprint against its
  own kind, spawns it at the place, and answers with the handle. It works
  whether or not both nodes run the same binary, and a GPU process can only
  be spawned by kind anyway, as a closure is the host's code. A closure
  spawned at another node is a software error until step 5.
- **Blocking, with errors.** A spawn at another node waits for the answer.
  The design's `spawn_error` (`node_down`, `unknown_process`,
  `version_mismatch`) gains `no_image`, for a GPU with no device image for
  its architecture, and `no_slot`. The spawn that returns `maybe_error`
  and the one that throws on error are to be decided with the library's
  API; a remote spawn's failure must not be silent.
- **Monitor in the same request.** An optional monitor is set up with the
  spawn, so that no `down` is lost between the two, as Erlang's
  `spawn_monitor` does.

**Built 2026-12-05** (design document, Remote mailboxes, "Jobs"):

- `place` is `host ; gpu(int) ; at(node, place)`. `spawn(at(N, P), kind(...),
  M, !IO)` is the kind's own spawn, as before: `'spawn_at$Kind'` gains the
  branch for `at`, which spawns at `P` if `N` is this node, else calls
  `process.spawn_at_node`. A closure at another node is a software error;
  `set_gpu_units` and `set_worker_teams` take `at` for this node only.
- **Changed from the design: each kind has a spawn server on each node,**
  not a spawn frame in the runtime. The declaration also makes
  `'serve$Kind'` and `:- initialise 'serve$Kind'/2`, in the module with the
  kind's clauses. In a job of several nodes it spawns a host process,
  registered as `"$spawn:Module.Kind"`, whose messages are
  `spawn_request(Place, Arguments, Reply)`, the arguments a tuple or
  `no_arguments`. A remote spawn is a lookup of that name, then a request.
  So the runtime gained nothing but `merk_node_in_job`, and:
  - the lookup's fingerprint check of `spawn_request(Arguments, Message)` is
    the kind's fingerprint: other argument or message types are an error,
    as is a node without the kind (`unknown_process`, `version_mismatch`);
  - the arguments go as a message does, so a mailbox among them works, and
    a closure is refused by the encoder;
  - the server runs the kind's `'spawn_at$Kind'` inside a `try`, so a spawn
    that fails there (a host kind at a GPU, no image, no free team) comes
    back as its text, and node 0's spawn raises it, naming the node;
  - `at(N1, at(N2, P))` works: N1's server spawns at N2.
  Initialisers run before the meet (step 2), so every server is registered
  before node 0's `main` starts. Outside a job, `serve_kind` does nothing.
- **Errors are software errors,** as for any spawn today; `spawn_error` and
  a `maybe_error` spawn wait for the library's API decision.
- **Not built:** the monitor in the same request; `places(Node)`; a cache of
  the servers' handles, so a spawn costs a lookup and a request, two round
  trips; spawns at a node that `connect` reached outside a job.
- Tests: `CodeGen/process-job-spawn.m`, three nodes: host kinds at nodes 1
  and 2, at this node, through node 1, without arguments, and the errors, two
  of them against `Inputs/process-job-spawn-other.m` on node 1;
  `process-job-spawn-gpu.test`, a GPU kind at nodes 1 and 2's GPUs, and node
  1's GPU process sending to node 2's.

### Step 4: start_node

A running program starts a new node, modelled on Erlang's `peer` module.

- **`start_node(Command, Options, Result, !IO)`** returns a node once the
  handshake is done, or an error after a timeout. `Command` is a template:
  ssh in batch mode for workstations, `srun --overlap -N1 -n1 -w Host`
  inside a Slurm allocation, a local fork for tests.
- **Bootstrap over the new node's stdin:** the starter's address, the
  cookie, a one-time token, the worker role, and the GPUs or CU mask the
  node may use. stdin rides ssh's encrypted channel, where argv is visible
  to everyone on the host and ssh passes almost no environment. The node
  connects back with the token, so nobody parses a port from output.
  stdout and stderr come back separately, prefixed with the node's name.
- **Lifetime.** The node exits when its stdin closes or its connection to
  the starter is lost: stdin closing is the reliable signal, as a TCP
  connection can stay half open. Tested by killing the starter with
  `kill -9` while the node has persistent kernels running.
- **A new node id every time,** so replacing a failed node is calling
  `start_node` again (Failure, recovery in place).
- **The binary.** First it must be at the same path on the other host, and
  a mismatch says "different binary on Host". Later the starter can send its
  own executable over the ssh channel into a temporary file, as Open MPI's
  `--preload-binary` does. The remote host still needs ROCm, libomptarget,
  device images for its GPUs and an executable temporary directory.
- Start-up takes seconds (ssh, ROCm, code objects, persistent kernels):
  enough for set-up and recovery, not for scaling quickly.

**Built 2026-12-05** (design document, Remote mailboxes, "Jobs"):

- `process.start_node(Command, Options, Result, !IO)`, with options
  `name`, `program`, `environment(Name, Value)` and `timeout`, and
  `stop_node(Node, !IO)`. `runtime/start.cpp` runs the command, then `env
  MERK_START=stdin` and the program (`/proc/self/exe` by default), in a
  process group of its own. Its standard input is one end of a socket pair,
  so a write to a node that died sends no SIGPIPE; its output and error
  come back on pipes, each line after `[name]`.
- **Bootstrap** on its standard input: `merk-start 1`, the starter's
  address, the cookie, a 128-bit token in hexadecimal, `env NAME=VALUE`
  lines, `end`. `merk_node_bootstrap` reads it first in `main`, before the
  offload library reads the CU mask, a byte at a time, and drops the job's
  variables a local starter would pass on.
- **The node is a worker** whose root is its starter: initialisers, then
  it connects back and sends `started` with the token (frame 14, protocol
  version 4), then serves. So its kinds' spawn servers are registered
  before `start_node` returns, and `spawn(at(Node, Place), ...)` works.
- **The starter listens** if it does not yet: on 127.0.0.1 for an empty
  command, else on the address a job's node would use (`MERK_HOST`,
  `MERK_SOCKET_IFNAME`, the host name); a listener on loopback only is
  refused for another machine.
- **Lifetime.** It ends with 0 at `end`: from `stop_node`, or from the
  starter's end, which waits up to 10 seconds for its nodes' exits and
  their output, then kills them. It ends with 1 when its standard input
  ends or the starter's connection is lost. A node that exits before it
  connects back, or does not connect back within the timeout (it is then
  killed), is `start_node`'s error.
- A node's processes seen through a monitor end with `noconnection` when
  the node is stopped, as Erlang's do when a node goes.
- **Not built:** ssh to localhost and to the second machine: batch-mode ssh
  to localhost fails host key verification here, and setting up keys is
  the user's to decide; `sh -c 'exec "$@"'` stands in for the command,
  which takes the same non-local path. `srun`. Sending the binary. A
  "different binary on Host" check: needs the binary identity of step 5.
  Started nodes are not in `nodes/3`; third nodes reach them since step 6.
- Tests: `CodeGen/process-start-node.m`: two local nodes with spawned
  kinds, output prefixes, the environment option, `stop_node`, finalisers;
  the command stand-in; the two errors; `Inputs/start-node-orphan.sh` kills
  the starter with SIGKILL and checks its node ends.
  `process-start-node-gpu.test`: a GPU kind on a started node given CU
  units 0-7, and the SIGKILL case with its persistent kernel running.

### Order

1. `merkrun` and the node table, with connect on first use.
2. Main and workers.
3. Remote spawn by kind, with `at(Node, Place)`.
4. `start_node`, with a local fork, then ssh to localhost, then to the
   second machine, then `srun`.
5. Closures across nodes: a binary identity in the handshake, code
   addresses as procedure numbers, and the captured values by their types.
   Today `runtime/encode.cpp` refuses closures both ways. Then spawn by
   closure at another node, for the host's code.
6. Address lookup through the starter, so that third nodes reach a node
   that `start_node` made.

**Step 6 built 2026-12-05** (design document, Remote mailboxes, "Jobs"):

- A started node listens before it connects back, on the host a job's node
  would use (loopback if its starter's address is), and sends its address
  in `started`. Its starter keeps it in an address book (`Known`), with the
  starter's own address on the started node.
- A send, lookup or monitor to a node with no connection dials it if this
  node knows its address: from the job's table, as before, or the book.
  Otherwise it asks every peer with a current connection, `where` (frame
  15) with the node's id, and each answers `here` (frame 16) with an
  address or none from its own table and book; the first address is dialed
  and kept. It waits for every answer, up to ten seconds. Protocol version
  5.
- So a node's sibling is reached through their starter, and a node that a
  started node started, through that node: the nodes that know an address
  are the ones that started or tabled the node, and a handle reaches a
  third node only through such a chain.
- **Not asked from a connection's reader thread:** a message that a reader
  forwards to a node with no connection is dropped, as before, unless the
  address is known, since the answer could be one that reader is to read.
- **Not built:** asking further than this node's peers (no flooding); a
  name for a node.
- Tests: `CodeGen/process-start-node.m`, `third`: a process on a sends to
  one on its sibling b; a process on a starts a1, and this node sends to a
  process there.

**Moved to merkrun 2026-12-05:** `process-gpu-two-nodes.m` and its GPU
test are a job of two nodes, node 0 spawning the ponger and summer on node
1 by kind; `pingpong processes PLACE PARTNER ROUNDS` is node 0 of such a
job, and `run.sh`, `pingpong.test` and `pingpong-gpu.test` (since
2026-12-31 `pingpong-processes-two-gpus.test`) run it with
`merkrun --output plain` (new: lines unprefixed). The pings still carry the
pinger's mailbox, as the echo is spawned before the pinger it would need.
What stays on `two-nodes.py` and `pair.py` tests `listen`, `connect`,
cookies and faults between hand-started programs, which is their subject.

## Direct sends between the nodes of one machine

Proposed 2026-12-05; steps 1 to 3 built, step 4 on the gfx1030. On the path to GPU-to-GPU
messaging between hosts, the goal decided 2026-11-07, as its first half:
two nodes on one machine, so that the mapping, the route request and the
failure rules can be built and
tested on the gfx1030 before a second machine is there. NUMA, one node per
domain, is a reason for several nodes on a machine later; not the focus
now.

**Today.** A GPU process's send to another node's mailbox goes over the
host route: an RPC to its host, the host's queue, a frame over TCP, the
other host's mailbox, and a copy into the receiving GPU's ring. That holds
even for two nodes sharing one GPU, as `process-gpu-two-nodes-gpu.test`
and `pingpong processes gpu gpu` run them. Within a node, sends between
GPUs are direct (Direct sends between the GPUs of a node, behind
`MERK_GPU_PEER=1`): a peer queue in the receiver's fine-grained memory, a
send pool in the sender's memory that the receiver pulls from, and a
return ring on the sender's GPU. `PlaceRoute` finds the receiver by its
whole handle among this node's processes, so another node's handle gets
the host route.

**The idea.** The handle names the destination, never the path (design
document, Remote mailboxes, "Routing": the route table "is the only thing
that changes when direct paths ... are added"). A node on the same machine
is one more kind of hop. The in-node peer path is reused as it is, with its
three pieces of memory shared between the two OS processes by GPU IPC, as
UCX's `rocm_ipc` and NCCL's P2P transport do between ranks. The handle and
the receiver's device code do not change.

### The design

**1. Same machine, same binary.** A node knows another is on its machine
by comparing machine ids: `/proc/sys/kernel/random/boot_id`, which differs
between machines and boots and is the same in every container of one
host. A GPU's identity is its machine id with its PCI address, since PCI
addresses repeat between machines and the gfx1030 has no UUID. Direct
routes also need the same binary, as a route is chosen by message kind and
kinds are numbers of the binary: nodes compare the executable's GNU build
id, or a hash of it where there is none. merkrun's jobs are one binary;
`start_node`'s `program(...)` may not be. This is the piece of step 5's
binary identity that the GPU path needs, without step 5's closures.

**2. Routes per sender, fixed at its first send, as within a node.** The
in-node rule holds order already: a sender keeps the route it got at its
first send to a mailbox for its life, so one sender's messages to one
mailbox all take one path. So the direct hop is not set up at the
handshake, and no switch from TCP to the direct path ever happens under a
sender. The handshake carries nothing new.

- A GPU process's first send to another node's mailbox asks its host, as
  now (`PlaceRoute`). For a handle of another node, the host sends that
  node a *route* frame: the handle, its own machine id, binary id, the
  sending GPU's identity, and, if that node has not had them yet, IPC
  handles for the sending GPU's send pool and return ring.
- The receiving host checks the handle as its own `PlaceRoute` does, which
  also checks its secret, so a forged handle gets no route; checks machine
  id, binary id, and that its GPU can reach the sender's; attaches the
  sender's pool and return ring, once per sending GPU; and answers *routed*
  with the peer queue's offset in its block, the incarnation, the IPC
  handle of the block if the sender's node has not attached it, and the
  addresses at which it attached the sender's pool and return ring.
- Anything else, including a timeout, answers "host route". The first
  send then goes the host route, and so does every later one of that
  sender to that mailbox.
- The GPU's RPC waits for the answer, a TCP round trip once per sender and
  mailbox. The sending host keeps the answer, keyed by the sending GPU as
  well as the mailbox, so that a second sender on the same GPU does not ask
  again. The key must hold the GPU: the answer's addresses (the queue's
  mapping, the pool difference, the return ring) are those of one sending
  GPU, and a sender on another GPU of the node given them would write
  through the wrong mapping. The gfx1030, with one GPU, cannot catch that;
  a unit test of the cache, and r11, must.

**3. Addresses translated by the sender.** The two processes have
different address spaces. A peer queue slot holds addresses: `message`,
the copy in the sender's send pool that the receiver pulls; `returnTo`,
the sender's return ring; and `copy`, which the receiver gives back. The
route answer gives the sender the receiver's address of its pool (as a
difference) and of its return ring, and the sender writes `message` and
`returnTo` as the receiver sees them. `copy` stays the sender's own
address, as only the sender frees it. Inline messages (`kPeerInline`)
carry no addresses. So the receiver's `DirectReceive` does not change, and
the route answer to the device grows by two words. To check first: that a
flat message's copy holds no absolute addresses of its own, which in one
address space would never have shown.

**4. What is shared, and for how long.** Per GPU: its send pool, its
return ring, and its blocks of peer queues, which are made per kernel
(step 3 of the in-node steps). Within a node all of it lives until the
program ends, on purpose, so that a stale sender finds a closed queue
rather than freed memory. Across nodes the same: a node attaches another's
memory once and never detaches before it ends. The memory is bounded by
the nodes on the machine. Memory to export must be a whole allocation of
its own, not a piece of the plugin's memory manager: liboffload gets an
allocation path that bypasses the manager (step 1), tested with an
allocation below the manager's size threshold, which would otherwise be
carved from a larger block.

**5. Failure.** TCP keeps liveness and the fence, as now; the direct path
must not get around the fence.

- *A slot says its sending node.* One of the peer queue slot's inline
  words (12 to 11) becomes the sender's node, as a small number the
  receiving host gave it in the route answer. The receiving host keeps a
  bitmap of fenced nodes in its GPU's memory; a receive drops a slot from
  a fenced node, as the host drops a lost node's frames. A node that stops
  and resumes cannot deliver after its loss.
- *A hop state word* in the sending GPU's fine-grained memory, one per
  node it routes to directly. Its host closes it when the connection is
  lost. A direct send reads it, and so does its wait for a free slot, so
  a sender never waits for ever on a dead node's full queue; a send on a
  closed hop is dropped, as a send to a lost node is now. This is the
  route state word of Failure, "Later: when GPUs message each other
  directly", for nodes.
- *Stopping before exit.* Every GPU kernel that holds direct routes is
  stopped, its processes ended or the kernel waited for, before its node
  exits, and a node waits for the kernels of nodes that route to it to
  stop before its own memory goes. Otherwise a normal end runs experiment
  2's case on the display's GPU. So until experiment 2 says otherwise,
  `end`, `stop_node` and `EndStartedNodes` first close each direct hop
  (the hop state word), wait until no kernel of the node is in a direct
  send, and only then exit. This must hold before step 2's tests run.
- *A down waits for the direct sends.* A process's `down` is sent once
  its direct sends to other nodes have been returned (the receiver put the
  copy back on the return ring), not when it ends. Otherwise a watcher can
  see the `down` of a server that answered, before the answer: a
  `request` that waits for a reply or a `down` would report a failure for
  a reply that was sent. Within a node the same holds today only because
  `down` goes through the host after the queue's message; over the direct
  path the host must count the process's copies in flight.
- *Memory after its owner dies.* A receiver may be pulling from a send
  pool, or a sender writing into a peer queue, of a node that has just
  died. If the kernel driver keeps imported memory alive while it is
  mapped, a late access lands in memory nobody reads, and never detaching
  is safe. If it does not, it is a GPU page fault in the survivor. That is
  experiment 2 below, and decides whether a node must also stop its
  senders before a peer's death can free memory.

**6. What liboffload needs.** No IPC API exists there. Additions, as for
the CU mask and `olGetDevicePeerAccess`: a device's PCI address as device
info; and exporting a memory allocation as a handle and importing one on a
device (`hsa_amd_ipc_memory_create` and `_attach` in the AMDGPU plugin,
`cuIpcGetMemHandle` or `cuMemExportToShareableHandle` in CUDA's, for the
NVPTX port). The runtime makes no vendor calls itself.

**7. What it needs to be seen.** A counter of routes by kind, printed at
exit when `MERK_ROUTE_STATS=1`, so that a test can check that a direct
route was taken, not only that the answers were right. The in-node path
was checked with a trace not kept; this keeps one.

**Not covered.** GPUs hidden from each other by `ROCR_VISIBLE_DEVICES`,
as merkrun's `--gpus-per-node` gives each node: whether a GPU can attach
memory of a GPU its process does not see (experiment 3, on r11, which has
several). Nodes on different machines: RDMA or a host proxy, later.
Shared memory between the hosts of two nodes, in place of TCP on loopback,
as NCCL's SHM transport: it would cut host-routed latency but is off the
GPU path. One node per NUMA domain and its placement.

### Experiments first (HSA probes, benchmarks/gpu-ipc)

Two processes, as two nodes are, each with a persistent kernel on half of
eight units of the gfx1030 (0-3 and 4-7), the ones merkrun gives:

1. Export fine- and coarse-grained device memory from one, attach it in
   the other; a flag one way, ping-pong through flags, and a payload read
   by the peer's kernel after an acquire, as the in-node probes did. Does
   the export of a piece of the memory manager fail?
2. Kill the exporter with SIGKILL while the importer's kernel stores into
   and loads from the memory. Does the memory stay, or does the importer
   fault? This can fault a kernel on the display's GPU, so it is run only
   after asking, and preferably on r11 first.
3. On r11: export on one GCD, attach in a process to which only another
   GCD is visible.

**Experiment 1, results (2026-12-05, gfx1030, `benchmarks/gpu-ipc/ipc.hip`,
untimed runs of 20 to 100 rounds with the desktop running).** Two forked
processes, each with its own HIP runtime and one wave on its own four
units, share memory through `hipIpcGetMemHandle`, which is ROCr's
`hsa_amd_ipc_memory_create`:

- Fine- and coarse-grained device memory both export and attach.
- A flag ping-pong through each other's fine-grained memory: about 0.34 µs
  a round trip.
- 512 and 65536 words pushed into the other's buffer (coarse or fine), or
  pulled from the writer's own coarse buffer, after a system-scope release
  and acquire: no wrong word in any round, though the reader had cached
  the old contents. About 0.9 µs a round trip at 512 words and 55 µs at
  65536, by one team of 256 lanes.
- Both processes are on one GPU, which shares its L2, so this shows that
  the IPC mapping and the memory kinds work, not the coherence between two
  GPUs; that was measured within a node, and is experiment 3's for nodes.
- Not tried: exporting a piece of an allocation. ROCr's documentation
  says `hsa_amd_ipc_memory_create` refuses anything but a whole
  allocation, which point 4 already assumes.

### Steps

0. The experiments, and a baseline: `pingpong processes gpu gpu` and
   `gpu host` under merkrun, on the gfx1030 and r11, in the design
   document's Measurements. *gfx1030 done 2026-12-05, after step 2, as
   `MERK_GPU_PEER=0` against `=1` (Measurements, Message latency): `gpu
   gpu` 87 to 89 µs a round through the hosts, 65 with the echo's answers
   direct; r11 waits.*
1. liboffload: PCI address, export and import, with a unit or lit test of
   each. The runtime: machine id and binary id.
   *Built 2026-12-05:*
   - liboffload (`Memory.td`, `Device.td`): `olMemAllocShareable`, device
     memory, ordinary or fine-grained, as an allocation of its own that the
     plugin context serves directly and remembers (`allocateShareable`,
     `ShareableAllocations`), whatever its size, so a small one is never a
     piece of the memory manager's block; `olMemFree` frees it.
     `olMemExport` writes `OL_MEM_IPC_HANDLE_SIZE` (64) bytes for the start
     of such an allocation and refuses anything else; `olMemImport` maps a
     handle for one device's kernels, `olMemImportRelease` unmaps it.
     `OL_DEVICE_INFO_PCI_ADDRESS` is "0000:03:00.0". The AMDGPU plugin
     serves them with `hsa_amd_ipc_memory_create`, `_attach` (for the
     device's agent alone) and `_detach`, and `HSA_AMD_AGENT_INFO_DOMAIN`
     and `_BDFID`; the other plugins answer unsupported. A struct member
     cannot be an array in the API's TableGen, so the handle is a pointer
     to that many bytes.
   - Unit tests (`offload/unittests/OffloadAPI/memory/olMemShare.cpp`):
     allocation, a 64-byte allocation that is its own base and size and
     exports, fine-grained export, refusals (memory of `olMemAlloc`, a
     pointer into an allocation, a mapping that is not one), and the PCI
     address's form. Importing needs a second process:
     `test/Runtime/share-memory-gpu.test` forks two, each with its own
     liboffload on four units, which play 1000 round trips of ping-pong
     through each other's 64-byte fine-grained words and copy 1 MiB into
     each other's buffer, and see one PCI address. The offload unit tests
     run only on GPUs, and this build's level_zero device code cannot be
     built (no SPIR-V target), so they were built by hand and run on the
     gfx1030 filtered to the memory tests, which launch no kernels.
   - The runtime: `DeviceAllocateShareable`, `DeviceFreeShareable`,
     `DeviceExport`, `DeviceImport`, `DeviceImportRelease` and
     `DevicePciAddress` (devices.h); `runtime/machine.cpp`'s `MachineId`
     (boot_id), `BinaryId` (the GNU build id, or a hash of the executable
     where there is none) and `GpuIdentity`, `SameGpu`
     (`unittests/Runtime/MachineTest.cpp`). merkc now links with
     `--build-id=sha1`.
   - The peer path's send pool, return ring and peer-queue blocks are made
     shareable. Nothing exports them yet; step 2 will.
2. Route and routed frames, the remote `PlaceRoute`, attaching on demand,
   and the sender's translation, with the route cache keyed by sending GPU
   and mailbox; the route stats; stopping direct-route kernels before a
   node exits, before any of the step's tests run on a GPU; a `down` after
   the process's direct sends have been returned. Tests:
   `process-gpu-two-nodes-gpu.test` with `MERK_GPU_PEER=1` checks a direct
   route; with different binaries, or `MERK_GPU_PEER=0`, the host route.
   *Built 2026-12-05, but for the `down` (below):*
   - Frames (`node.cpp`, version 6): `route` and `routed`, `release` and
     `released`, with `runtime/node-routes.h` between the connections and
     the GPU processes. `PlaceRoute` asks the other node for a handle that
     is not this node's, from a kernel with the peer path, for a send of
     words or arrays; terms went through the hosts until step 4, as their
     copies hold the sender's addresses (point 3), so the device tells
     the host a send's kind (`rpcRoute`'s word 7). The sending host waits up to 5
     seconds on the RPC server; no answer is the host route. The answer is
     kept in a list keyed by sending GPU and mailbox (`NodeRoute`,
     `FindNodeRoute`, `unittests/Runtime/NodeRoutesTest.cpp`, which a
     one-GPU machine cannot show otherwise).
   - The answering node (`AnswerNodeRoute`, on the connection's reader,
     under a lock of its own that never waits for a GPU) checks the handle
     against its running processes, which checks the secret; the machine
     id; the binary id; and that the pools have the same bytes, as a
     return ring's slots are counted from the receiver's own pool. It maps
     the sender's pool and ring once for each sending node and GPU, exports
     the block of peer queues once, and answers the queue's offset in the
     block, the block's handle, its mappings of the pool and ring, and its
     GPU's hop to the sender's node. The sender maps the block once. Both
     nodes then count the other as sharing memory.
   - The device (`Route`, `PutPeer`): a route's `delta`, `returnTo`, `hop`
     and `from`, from `rpcRoute`'s words 4 to 7. A copy's `message` is
     written plus the delta and `returnTo` as the receiver maps the ring;
     `copy` stays the sender's. The peer queue slot has a word for the
     sending node, `from` (inline words 12 to 11), now, not in step 3: the
     receiver needs it for the hop. Copies to another node are not counted
     in `peerCopies`, which is per node. A copy pulled by the copy engine
     is read through the receiving GPU's mapping (`PeerGpuOfReturns`).
   - Stopping before exit is built as the hops of point 5, not by ending
     kernels: ending a node's GPU processes would change what the program
     does, and what has to stop is only the touching of the other node's
     memory. Each GPU has a `HopTable` in its fine-grained memory, a hop
     for each other node it shares memory with, numbered by its host from
     1. A kernel holds the hop (`EnterHop`: an add on `inflight` at system
     scope, a fence, a load of `closed`) while it sends into that node's
     peer queue, reads a copy from its pool, or returns copies to its ring,
     including held batches (`FlushReturns`, the arena's `returnHop`) and
     the closing receiver's drain. A sender waiting for the queue or for a
     slot looks at `closed`, and gives up, its position left unfilled, as
     the node at the other end is exiting. Before a node exits (`main.cpp`,
     after `end_job` and `EndStartedNodes`, or a worker's serving), it
     closes all its hops, waits for `inflight` to be 0 by the copy engine,
     then sends `release` to each sharing node, which closes its hops to
     it and waits the same before it answers `released`; a node lost
     meanwhile has ended its kernels with it. After 30 seconds it reports
     and exits. A failure's exit (`ExitProgram(1)`) does not release:
     step 3.
   - Mappings are never released before the program ends: marked
     temporary until experiment 2.
   - `MERK_ROUTE_STATS=1` prints at exit the routes that senders took (in
     a kernel, between GPUs, between nodes, through the hosts) and how
     many sharing nodes let go of this node's memory.
   - Tests: `process-gpu-two-nodes-gpu.test`, with `MERK_GPU_PEER=1` (one
     route between nodes from node 0, an array; two from node 1, words and
     an array), with node 1 a copy of the binary without its build id
     (`llvm-objcopy`), and with `MERK_GPU_PEER=0`, where all go through
     the hosts. `process-start-node-gpu.test`'s `gpu-leave`: a GPU process
     of the starter sends directly to one of a started node, which is
     stopped; once its monitor fires, the sender sends again, its message
     dropped, and goes on. The copy engine's pull is not reached on the
     gfx1030 (wave32, `PeerDmaBytes`); r11 will.
   - *Not built: the `down` after the direct sends are returned.* Looking
     at it again, the case it was for does not arise: a `request`'s reply
     goes to a mailbox made for it (`send_request`), and a direct route is
     only ever to a process's own mailbox, so a reply always goes through
     the hosts, on the same connection as the `down`, before it. A direct
     message to a process's own mailbox is in the receiver's queue before
     the sender ends, so before its `down` is sent, which is Erlang's
     order. Waiting for the copies to come back would hold up the `down`
     for every watcher until the receiver happens to receive, for ever if
     it never does, and inline messages and words have no copy to wait
     for. What does lose a sent message is a node leaving with copies of
     its messages still queued at a receiver: they are dropped as its hop
     closes, where a frame over TCP would have been delivered. That
     belongs with step 3: a node could drain, waiting a bounded time for
     its pools' copies to come back, before it asks for the release.
3. Failure: the sending node in each slot, the fenced bitmap, the hop
   state. Tests: two-nodes' `in-flight` and `fence` with GPU processes, a
   few runs only on the display's GPU.
   *Built 2026-12-05:*
   - The slot's `from` (step 2) is written and read for every message
     again, as the fence needs it for words and small arrays too.
   - The fenced bitmap is the hops' `closed` words of step 2. When a
     node is lost (`node.cpp`, `Finish`), its host closes its hops to it
     before the node's monitors fire. A receiver then drops every message
     from that node, of any kind: once a watcher has seen noconnection, it
     takes nothing more from the node, as the host drops a lost node's
     frames. A node whose host was only stopped (SIGSTOP) still runs its
     kernels, which go on sending into the receiver's queues; what they
     put there after the loss is dropped as it is taken. Its own host
     closes its hops once it runs again and finds the connection lost.
   - The hop state is step 2's; a lost node closes it too.
   - A leaving node drains: after closing its own hops, it waits up to a
     second for the copies it sent to other nodes to come back
     (`remoteSent` in the HopTable, `remoteReturns` on the return ring,
     which receivers on other nodes add to), before it asks for the
     release. A receiver that takes its messages within that time gets
     them; what is left is dropped as the hops close. This is the case of
     a sent message lost as its node leaves, which step 2 noted.
   - Not covered: a node that exits by a failure (`ExitProgram(1)`) still
     does not release; the others close their hops to it as they find the
     connection lost, which follows its exit at once, as the kernel closes
     its sockets, but not before. Whether that gap is safe is experiment
     2's.
   - Tests: `process-gpu-remote-fence.m` and its GPU test, with
     `Inputs/two-nodes.py`'s `gpu-fence` and `gpu-in-flight`: a receiver
     node's GPU collector counts the numbers that a streamer node's GPU
     process sends it directly; the driver stops the streamer's node with
     SIGSTOP, which leaves its kernel sending, or kills it with SIGKILL;
     the receiver's monitor says noconnection, and the collector's count
     does not grow after it. Three runs on the gfx1030 with the user's
     go-ahead, as `gpu-in-flight` kills a node whose memory the other
     maps, close to experiment 2: all passed, with no fault or reset in
     the kernel's log. With the hops not closed on the loss, `gpu-fence`
     took 354055 more numbers from the stopped node after its
     noconnection, so the test tells.
4. Measure on the gfx1030 (one GPU, two nodes) and r11 (two GCDs, two
   nodes, if experiment 3 allows), against step 0's baseline and the
   in-node peer path.
   *gfx1030 done 2026-12-05; r11 and the in-node comparison wait (it needs
   two GPUs):*
   - A round that is direct both ways needed terms direct. A GPU process
     can neither spawn nor make a mailbox, so the pinger's mailbox reaches
     the echo in a message: a term. **Rejected: a pingpong variant with
     ints both ways,** which no program could write.
   - Terms now go direct (point 3's check): the sender's copy holds its
     cells' addresses as the receiver maps its pool. `copy.h`'s `Memory`
     may have `Seen(address)`, which the copy applies to each address it
     stores, never to where it writes; the device's `PoolMemory` adds the
     route's delta, and `PutPeer` does not add it again to a term's
     message. The receiver copies the term out through those addresses as
     before, while it holds the hop. A pool copy is for another image, so
     it holds no type_info or closure, only cells, strings and arrays.
     `process-gpu-two-nodes.m` sends a term of three cells directly.
   - `pingpong processes gpu gpu`: 28 µs a round, against 88 to 91
     through the hosts and step 2's 65 (design document, Measurements,
     "Message latency").

## CU masks on the gfx90a: every shader engine needs a unit

Found 2026-12-31 (EXPERIMENTS.md, M1 and M2). Steps 2 and 3 built
2026-12-31; step 1 not started. Four tests failed on r11 in both peer
modes because of it, and two of them still fail for a second reason
(below).

**The problem.** A gfx90a die has 8 shader engines. KFD spreads a CU
mask's bits across them in turn (bit *i* is on engine *i* mod 8), and the
dispatcher deals a kernel's work groups out to all 8 engines. A work group
dealt to an engine with no unit in the mask never starts. A processes'
kernel needs all its teams running at once, so on a mask that leaves an
engine empty, `TeamsStarted` sees only some start. `TakeSlot` relaunches
with that many, and the same share fails again each time: on `0-3`, 12 of
20, then 8 of 12, then 4 of 8. A node ends up with a fraction of the teams
the plugin counted, prints a relaunch message for each try, and fails if
the stall limit runs out first.

The masks were chosen on the gfx1030, which has fewer engines, so 4 units
a node left none empty. With masks that cover all 8 engines, `0-7` and
`8-15`, `process-gpu-two-nodes` passes in both peer modes (M1), but that is
not enough for every program (M2).

**Where masks that leave engines empty come from:**

- `merkrun`'s `split_mask` (`utils/merkrun`): it splits `--cu-mask` into
  contiguous runs of whole pairs of units, the gfx1030's work group
  processors. On the gfx90a, `--cu-mask 0-7` for two nodes gives `0-3`
  and `4-7`. Used by `CodeGen/process-gpu-two-nodes-gpu.test` and
  `Benchmarks/pingpong-gpu.test` (`0-7`), `CodeGen/process-job-spawn-gpu.test`
  and `Utils/merkrun.test` (`0-11`, `0-3`), and `make run-gpu-to-gpu`
  (`examples/Makefile`, `CU_MASK ?= 0-7`, for `Examples/gpu-to-gpu-gpu.test`).
- `test/CodeGen/Inputs/two-nodes.py`: `0-3` and `4-7` by hand, for
  `CodeGen/process-gpu-remote-fence-gpu.test`.
- Masks set in a test: `CodeGen/process-start-node-gpu.test` (`0-3`),
  `CodeGen/process-spawn-at-gpu.test` (`0` and `4-7`), and `%one-unit-mask`
  (`utils/lit/gpu_info.py`, `"0"` or `"0-1"`), used by
  `CodeGen/omp-target-teams-too-many-gpu.test`. These pass today; whether
  they rely on a shortfall, or only run target regions, is to check.

**Steps:**

1. **The runtime reports it.** When a GPU's mask leaves a shader engine
   without a unit, the first launch of a processes' kernel fails with an
   error that names the mask and the empty engines, rather than relaunching
   down to a fraction of the teams. The engine count comes from the
   device's topology (KFD's `array_count`, or HSA's shader-engine count
   through the plugin). Not decided: an error or a warning plus a launch
   with the teams the covered engines can hold. The relaunch loop stays for
   other causes of a shortfall.
2. **merkrun splits by engine.** `split_mask` gives each node a block of
   whole rounds of the engines (on the gfx90a, 8 bits: `0-7`, `8-15`), so
   that each node has a unit on every engine, and stops with an error if
   the mask has too few units for that. `utils/lit/gpu_info.py`, which
   already knows a GPU's pairs, gives the engine count, and
   `%one-unit-mask` becomes one round of the engines where a test needs a
   processes' kernel.
3. **The tests and the example.** The four failing tests, `two-nodes.py`
   and `examples/Makefile` take masks that cover every engine on both
   GPUs: `0-15` for two nodes, or a size from `gpu_info.py`. The tests
   that set masks of their own are checked. Then the full suite in both
   peer modes on r11 and on the gfx1030.

**A second problem: two nodes' processes' kernels on one gfx90a do not
run at once (M2).** With every engine covered, `pingpong-gpu`'s
`processes gpu gpu` and `gpu-to-gpu-gpu` still fail every time: node 0's
dispatch waits in its queue until node 1's persistent kernel ends. Found
2026-12-31: it happens when the queue of the processes' kernel is the
third HSA queue its process makes, in both nodes. Those two programs are
built with `-fopenmp`, so libomptarget's AMDGPU plugin makes a queue at
the program's start, before liboffload's eager queue and the processes'
kernel's queue. A preloaded library that makes one idle queue in each
node (`extraq`) fails the same way without libomptarget; two or three
extra queues in each, extra queues in one node only, or up to 10 in a
third process all pass. So it is where a queue lands in the hardware,
not how many there are, and why is not known (KFD's queue ids and the
scheduler's mapping need root to see). `OMP_TARGET_OFFLOAD=DISABLED`
avoids it when no target region runs.

**To revisit: at most one node per GPU.** Decided 2026-12-31 to leave
open for now; two nodes sharing a GPU is probably rare. The user's idea
(2026-12-30): give each node on a host a GPU of its own, and do not let
two nodes share one. What is known:

- merkrun could do it: by default give each node on a host one GPU of its
  own, from the `ROCR_VISIBLE_DEVICES` it was given, and stop with an
  error when a host has too few, with `--cu-mask` split across nodes
  dropped. But nodes can be started outside merkrun, so merkrun alone
  would not enforce it; that would take the runtime, for example a lock
  per GPU held by the node that uses it.
- It must keep working on machines whose GPUs differ: the user's has a
  gfx1030 and a gfx1201, and programs are built with
  `--offload-arch=gfx1030,gfx1201`, so that a node can run on either.
- Open from 2026-12-30: whether it covers only processes' kernels or
  target regions too, and whether across jobs or only within one.
- If sharing stays allowed, the second problem above has to be fixed or
  guarded against, and step 1 (an error for a mask that leaves an engine
  empty) still applies.

**The tests and the demo: a GPU per node where sharing fails.** Done
2026-12-31 for the two that failed (M2), decided with the user to leave
the rest:

- `--gpus-per-node` takes, on this machine, the GPUs that merkrun's own
  `ROCR_VISIBLE_DEVICES` names, in its order (`utils/merkrun`,
  `local_gpu_ids`); it counted from 0 before, so on r11 it would have used
  GPU 0. On another host it still counts from 0. `Utils/merkrun.test`
  checks both.
- `Benchmarks/pingpong-gpu.test`'s two `processes` runs moved to
  `Benchmarks/pingpong-processes-two-gpus.test`, and
  `Examples/gpu-to-gpu-gpu.test` became `Examples/gpu-to-gpu-two-gpus.test`:
  `-two-gpus` tests, which lit gives two GPUs of their own
  (`utils/lit/merkurius_lit.py`, GpuShTest), with `--gpus-per-node 1` and an
  image for every GPU of `%offload-archs`, so that they run on a machine
  with two different GPUs. gpu-to-gpu's direct routes are checked where the
  two GPUs are joined by a fabric (`fabric-gpus`); elsewhere they go through
  the hosts and are checked as with `PEER=0`.
- `make run-gpu-to-gpu` gives each node a GPU of its own by default and
  builds for every architecture `amdgpu-arch` finds; `CU_MASK=` puts both
  nodes on one GPU, as before.
- Kept sharing one GPU, since they pass and are the only tests of the
  direct path between nodes on one GPU, which a machine with GPUs joined
  only by PCIe (the user's gfx1030 and gfx1201) has no other way to test:
  `CodeGen/process-gpu-two-nodes-gpu`, `CodeGen/process-gpu-remote-fence-gpu`
  (through `CodeGen/Inputs/two-nodes.py`) and `CodeGen/process-job-spawn-gpu`
  (3 nodes). None of them is built with `-fopenmp`, so none has
  libomptarget's queue; one that gains it, or a third queue otherwise,
  would hit M2 on a gfx90a.

## Nvidia GPUs: the NVPTX port

Proposed 2026-12-05, for a second machine with an Nvidia GPU. Not decided:
when it fits is the user's call, against the goal of GPU-to-GPU
communication.

**Why.** One typed program whose processes run on AMD and Nvidia GPUs of
different hosts, and message each other, is something MPI with HIP and CUDA
does only as two programs glued by hand. Messages between nodes are encoded
on the host and travel over TCP, so routing needs nothing new: an AMD GPU's
message reaches an Nvidia GPU's mailbox as any message reaches another
node's. It also checks that the design's GPU parts are not AMD's by
accident.

**What exists.** `TargetInfo` and the device library accept NVPTX triples,
and `runtime/copy.h` has `__NVPTX__` paths. Nothing else does: the LLVM
build has X86, AMDGPU and AArch64; the GPU runtimes are built for
`amdgcn-amd-amdhsa` only; `merkc` takes AMD `--offload-arch`es only.

**What is AMD's today:**

- *Device runtime* (`runtime/device/`): five builtins, `s_sleep` (20
  uses), `wavefrontsize`, `read_exec`, `endpgm` and `callee_stack_size`, and
  `wave.ll`, AMDGPU IR for the wave's copies (`mbcnt`, whole-wave
  functions).
- *Code generation*: the process kernel's calling convention and
  attributes (`MLIRGenProcesses.cpp`: `amdgpu_kernel`,
  `amdgpu-flat-work-group-size`, `amdgpu-waves-per-eu`), the attributes that
  `Lowering.cpp` gives and clears (`amdgpu-no-*`, `amdgpu-single-lane`,
  `amdgpu-agpr-alloc`), `llvm.amdgcn.callee.stack.size`, and the static
  stack analysis, which reads the image's AMDGPU metadata note.
- *Host runtime* (`gpu-processes.cpp`): the processes' queue made with
  `olCreateQueueWithComputeUnitMask`, our own addition to liboffload, for AMD
  only; `compute-units.h`; the shrinking relaunch, sized by ROCr's view of
  resident teams; the direct sends' copy engine and system-scope release,
  written for gfx90a.

**The hard part: tail calls.** Merkurius relies on calls in tail position
between procedures being jumps (design document, "tailcc"); AMDGPU makes a
`musttail` call a jump. PTX has no jump between functions, and the NVPTX
backend makes no tail calls, so mutual recursion between procedures, as a
process's receive loop split over several predicates, would grow the
stack until it overflows. Self-recursion is a loop after LLVM's
tail-recursion elimination either way. The ways out:

- (a) Merge a strongly connected component of procedures that call each
  other in tail position into one function with a switch on which entry,
  so their tail calls are branches, as some Scheme and Mercury's own
  high-level C back end do within a module. Costs code size and register
  pressure in big components; calls into the component from outside go
  through a stub per entry.
- (b) A trampoline: tail calls return the next procedure to the caller's
  loop. Simple and general, but every tail call becomes an indirect call
  and a return, which costs too much in inner loops (Performance is king).
- (c) Reject at compile time, for NVPTX, a mutual tail recursion that the
  compiler cannot bound, with an NYI error naming the cycle.

(a) with (c) as the first step is proposed: (c) makes the port honest at
once, and (a) removes most cases where the cycle is within a module. To be
decided before step 3.

**Other differences to design:**

- *Splitting a GPU.* No CU masks. Green contexts (CUDA 12.4 and later) split
  a GPU's SMs among contexts, which is the closest; MPS percentages are
  coarser. Until then a node's processes take the whole GPU, so two nodes
  must not share one; merkrun gives them separate GPUs.
- *Co-residency.* Every team of a GPU's process kernel must run at once.
  CUDA's cooperative launch checks that the grid fits, and the occupancy
  API sizes it, so the shrinking relaunch may not be needed.
- *Forward progress.* Volta and later schedule a warp's threads
  independently, so a lane spinning on another lane's branch, which hung on
  AMD (lanes must not spin), may not hang; the design stays as it is.
- *Host memory from the device.* The rings and slots are in host memory,
  which the device polls and writes. Nvidia GPUs reach pinned host memory
  over PCIe, and system-scope atomics on it need hardware and platform
  support; check on the machine before relying on it.
- *Stack.* `cuFuncGetAttribute(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)` gives a
  kernel's frame without recursion, and `cuCtxSetLimit(CU_LIMIT_STACK_SIZE)`
  sets the stack; the static analysis reads that instead of the metadata
  note.
- *Images.* The PTX that LLVM writes needs ptxas, from the CUDA toolkit, or
  the driver's JIT, which the CUDA plugin uses when it loads PTX. A binary
  for both vendors carries an amdgcn and an nvptx image beside its x86 host
  code.

**Steps:**

1. Build: NVPTX in `LLVM_TARGETS_TO_BUILD`, the GPU runtimes (libc, openmp)
   for `nvptx64-nvidia-cuda`, liboffload's CUDA plugin. `merkc
   --offload-arch=sm_XX`, with the CUDA toolkit found as Clang finds it.
2. Target regions on the Nvidia GPU through libomptarget's CUDA plugin:
   the smallest step that runs Merkurius code there. The omp tests that
   need no GPU processes run with `--offload-arch=sm_XX`.
3. The device runtime behind a small target layer: sleep (`__nanosleep`),
   lane masks and counts (`__activemask`, the warp's lane id), the end of a
   kernel, the stack size; `wave.ll`'s copies for NVPTX. The gfx1030's
   32-lane waves are the model, as Nvidia's warps have 32 lanes. Tail calls
   per (c), then (a).
4. GPU processes: a persistent cooperative kernel on the whole GPU, its
   queue, slots and rings as on AMD; the process tests on the Nvidia GPU.
5. Splitting a GPU with green contexts, and liboffload's API for it beside
   the CU mask.
6. The demonstration: a job of two nodes, one with the gfx1030 and one with
   the Nvidia GPU, whose GPU processes play ping-pong and pass arrays
   (`process-gpu-two-nodes.m`, run by merkrun), and its measurement.

Direct sends between Nvidia GPUs of one node (NVLink, CUDA IPC) are out of
scope until there is such a node.
