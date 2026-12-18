# Standard library

These are declaration-only stubs of standard library modules, so that the
front end can load the interfaces a program imports and resolve their
names before the library is written (design document, "Standard library,
compatibility and testing"). Each file has an interface section; most
have no implementation yet.

`io.m` implements its output predicates, `write_string`, `write_int`,
`write_uint`, the sized integers' writes, `write_char`, `write_float` and
`nl`, with `foreign_proc`s for C, and the narrower integers' writes in
Mercury. `write`, `print` and their `_line` forms are polymorphic
`foreign_proc`s on `runtime/write.cpp`; `write_list` is in Mercury,
calling its closure for each element, as are `format`, which writes what
`string.format` makes, and `write_strings`. Each has its form with a
stream: a stream is a number, 0 to 2 for the standard input, output and
error, and otherwise the `FILE *` that `open_input` or `open_output` gave,
which `close_input` and `close_output` close. The forms without a stream
use the standard input and output, as there is no `set_input_stream` or
`set_output_stream` yet. Code running on a GPU uses the standard streams
only, through LLVM libc's stdio; files are the host's. A
call of a predicate or function that a library module declares but does
not define is an error at compile time, "not yet implemented", at the
call. `command_line_arguments` and `progname` read the
command line that the runtime's `main` keeps, which returns the status
`set_exit_status` sets. `flush_output` flushes a stream, and
`read_line_as_string` reads a line of one, as mmc's does: its bytes, with
its newline, kept even when they are not UTF-8, and a NUL an error, "null
character in input", that drops the line up to it. `read_file_as_string`
reads the rest of a stream, with the same error for a NUL, which gives the
text before it.
`make_io_error` and `error_message` are those of an `io.error`, which is
its message. `get_environment_var` and `set_environment_var` are C's
`getenv` and `setenv`, on the host only, a value copied as it is read;
`set_environment_var/4` throws the `io.error` that `/5` gives, as the
library reference manual says it throws an exception without saying which.
`get_environment_var_map` waits for a `map` module. `require.m` implements its errors with mmc's
messages, but `report_lookup_error`, which is not implemented yet.
`pair.m`, `maybe.m` and `bool.m` implement all of theirs in Mercury, `bool.m` less the `enum` instance, as there is no `enum` module yet. `list.m` implements all of its declarations in Mercury, every
mode, with mmc's behaviour where the manual leaves it open, as found by
running mmc's programs (design document, Code generation, "Library").
`solutions.m` implements all of its declarations: `unsorted_aggregate`,
`unsorted_aggregate2` and `do_while` have no clauses, as code generation
makes their procedures from `merk.aggregate`, and the others are written
in Mercury on them (design document, Lowering, "Collecting solutions").
`string.m` implements all of its declarations, every mode, in Mercury over
`foreign_proc`s on `runtime/string.cpp`, which does the work on bytes. Strings are UTF-8 ending in a NUL and their
indices count bytes, as in mmc's C grades (library manual, `string`); a
byte that is not part of a well-formed sequence reads as U+FFFD, and
`io.write` writes it so. What the manual leaves open, such as the edges of
`between`, `left` and `index`, what `to_int` and `to_float` accept, and the
errors' messages, is mmc's, found by running its programs. `format`
parses its format in Mercury and gives each conversion to C's `snprintf`,
but for `%s` and `%c`, whose widths and precisions count code points, and
infinities and NaNs, written as `io.write_float` writes them. `string/1` is
`runtime/write.cpp`'s writer, writing into a buffer instead of a stream.
`process.m`, a Merkurius extension with no counterpart in Mercury's
library, implements the mailboxes of one process, `new_mailbox`,
`close_mailbox`, `send`, `receive` on one mailbox and `any`, selectors
over several mailboxes, `new_selector`, `selecting`, `selecting_matching`
and `receive` over a selector, which takes the oldest message that a case
accepts by the runtime's stamps of arrival, what the expansion of the
`receive` goal names (`receive_goal`, `receive_arms`, `receive_none` and
`receive_closed`), and a registry of names, `register`, `unregister` and `lookup`, as Erlang's,
and connections to other nodes over TCP, `listen` and `connect`, with
`foreign_proc`s on `runtime/mailbox.cpp` and `runtime/node.cpp` (design
document, Language extensions, "Processes and mailboxes";
`docs/INPROGRESS.md`, "Remote handles and TCP"). A handle names its node
and place and carries a secret, and a send to another node's mailbox
encodes the message and writes it on the connection. Two nodes connect
only if they have the same cookie, `MERK_COOKIE` or else the first line
of `~/.merkurius.cookie`, which is made at random if it is missing, as
Erlang's `~/.erlang.cookie` is.
`char.m` implements all of its declarations, in Mercury over
`foreign_proc`s for the conversions between characters and ints. Where the
manual leaves it open, it is mmc's, found by running its programs: the
errors' messages; `from_int`, which keeps an int's low 32 bits as mmc's
does (design document, "Where mmc and the manual disagree"); the Unicode
13 classes; and `hash`, which is Thomas Wang's 64-bit integer hash of the
code point.
`array.m` implements `generate`, `generate_foldl`, `generate_foldl2`, the
foldl and foldr families, `foldl` to `foldl5` and `foldr` to `foldr5`,
`map`, `to_list`, `sort`, a bottom-up merge sort, `append`, and
`binary_search` and `approx_binary_search`, whose middle is mmc's, so that
among duplicates they find the copy that mmc's do, in Mercury, with mmc's
messages.
Code generation builds in the predicates that make, read and update an
array, and reports the others as not yet implemented where they are
called. `unsafe_noinit`, a Merkurius extension, makes an array whose
elements are not set, of a type without pointers, for code that writes
every element before it reads one. The library compiles the sound stub
(below), not `array.m`, since
calls name a procedure by its mode number, which the stub's added modes
change; so a program checked with `-fmmc-uniqueness` cannot call them.
`float64.m` declares only `float64`, an equivalence type for `float`
(a Merkurius extension; docs/INPROGRESS.md, Sized floating point types),
so it needs no implementation. `float.m` implements its
functions but `hash`, with C's math library. `math.m` defines only
`have_fma`: code generation builds every call of its other functions, and
every closure of them, into math dialect operations after mmc's domain
checks (design document, Code generation, Arithmetic), so a definition
here would be dead code. `solve_quadratic` is not implemented yet.
`math.m` also has `cbrt`, the cube root, a Merkurius extension, as
Mercury has none; every math module has it, and code generation makes it
the math dialect's `math.cbrt`, a call of libm's `cbrt` on the host as on
a GPU, as LLVM has no intrinsic for it. `float32.m` and
`math_float32.m` are the same for `float32`, IEEE single precision, also
an extension, `float32.m` with C's single-precision functions;
`math_float32` has `math`'s names, which overload `math`'s by the
argument's type. `float16.m`, `bfloat16.m`, `math_float16.m` and
`math_bfloat16.m` are the same for `float16` and `bfloat16`, computing in
float and rounding back, which is exact for these. Each float module also has `bits` and
`from_bits`, a Merkurius extension: the float's IEEE bits as the unsigned
integer of its width, and back, unchanged, which code generation makes
bit casts, on the host as on a GPU. The
arithmetic and comparisons of `int`, `uint`, the sized integers, `float`
and the sized floats are built into code generation, so those modules need no
implementation for them. The build compiles the modules that have an implementation into
`libmerkstd.a` (the list is in `CMakeLists.txt`), which the driver links
into every program. `exception.m` implements `throw`, `try`, `try_io`,
`try_all`, `finally` and `rethrow` on the runtime's entries
(`runtime/exception.cpp`;
docs/INPROGRESS.md, Exceptions), and `univ.m` all of its
predicates and functions, as an existentially typed cell; both are for the
host only so far. An error the library throws itself, such as math's
`domain_error`, goes as its text to the runtime's `merk_library_error`,
which throws it as its value; on a GPU, to the device runtime's
`merk_device_uncaught_exception`, which reports it and which the C names
under `__AMDGPU__`. `write_float` writes as mmc
does, with the fewest significant digits, from 15 to 17, that read back
as the same float, and `.0` if that has no fraction or exponent; the
behaviour was found by running mmc's programs, not from its library. So
were the float functions' rounding and edge cases: `round(X)` is
`floor(X + 0.5)`, `max` and `min` are those of `>=` and `=<`, `pow`
multiplies by squaring, a float out of `int`'s range converts to
`min_int`, and math's checks throw `domain_error("math.Name")`.

`time.m` implements `clock`, `clocks_per_sec`, `time`, `times`, `clk_tck`
and `difftime` with C's functions, throwing a `time_error` with a message
of its own when one fails, as the manual gives none; `time_t` is C's,
seconds in an `int`. `localtime`, `gmtime`, `mktime` and `asctime` are
declared only. `monotonic_nanoseconds`, a Merkurius extension, reads C's
`CLOCK_MONOTONIC` in nanoseconds; on a GPU it is LLVM libc's
`clock_gettime`, which reads the GPU's own clock, so only readings in one
place may be compared.

The declarations are those of the Mercury 22.01 library reference manual,
which the clean-room rules allow as the source of the library's
behaviour and interface. The library's source and the files mmc derives
from it were not read. The manual's comments are not copied. A module's
interface must match the manual's for programs written for mmc to compile,
so the declarations are kept as the manual gives them.

What the stubs leave out:

- Declarations that need modules not stubbed yet, such as
  `pretty_printer`, `random`, `enum`, `stream`, and `set`, which
  `solutions_set` needs.
- In `list`, `io` and `string`, all but the commonly used predicates and
  functions.
- The `stm_builtin` module, which mmc provides for atomic goals and which
  the library reference manual does not document.

The build copies the modules to `lib/merkurius` beside `bin/merkc`, where
merkc looks for them; `-library-dir` names another directory.

## Sound stubs

The manual's `array` module works around mmc's missing unique-input
modes: its unique array insts are `ground`, as its own comments say, so
mmc checks no array's uniqueness, and the predicates that read an array
take it `in`. `make-sound-array.py` makes a sound stub from `array.m`, in
`lib/merkurius/sound`, with the insts the manual's comments give
(`uniq_array(I) == unique`), and with each mode that takes arrays `in`
preceded by copies that take them `array_ui`, so that reading a unique
array keeps it unique, and each mode that takes one only `array_ui`, as
`binary_search`'s, followed by a copy that takes it `in`, since reading a
shared array is safe, and mmc's `in` takes it. merkc searches `sound` before the library's own
directory unless `-fmmc-uniqueness` is given. The stub keeps `array.m`'s
implementation, whose own predicates get the copies too. Edit `array.m`,
never the generated stub.
