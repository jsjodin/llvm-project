% A stub of the standard library module io, for name resolution until the
% library is written, with its output predicates, reading lines from the
% standard input, the exit status, the environment and streams implemented. The
% declarations are those of the library reference manual (22.01), less
% those that need modules not stubbed yet; see README.md.

:- module io.
:- interface.
:- import_module char.
:- import_module list.
:- import_module maybe.
:- import_module string.
:- import_module univ.

:- type io.state.
:- type io == io.state.
:- type input_stream.
:- type output_stream.
:- type text_input_stream == input_stream.
:- type text_output_stream == output_stream.
:- type res
    --->    ok
    ;       error(io.error).
:- type res(T)
    --->    ok(T)
    ;       error(io.error).
:- type maybe_partial_res(T)
    --->    ok(T)
    ;       error(T, io.error).
:- inst maybe_partial_res(T) for maybe_partial_res/1
    --->    ok(T)
    ;       error(T, ground).
:- type result
    --->    ok
    ;       eof
    ;       error(io.error).
:- type result(T)
    --->    ok(T)
    ;       eof
    ;       error(io.error).
:- type read_result(T)
    --->    ok(T)
    ;       eof
    ;       error(string, int).
:- type io.error.
:- pred open_input(string::in, io.res(io.text_input_stream)::out,
    io::di, io::uo) is det.
:- pred open_output(string::in, io.res(io.text_output_stream)::out,
    io::di, io::uo) is det.
:- pred close_input(io.text_input_stream::in, io::di, io::uo) is det.
:- pred close_output(io.text_output_stream::in, io::di, io::uo) is det.
:- func stdin_stream = io.text_input_stream.
:- pred stdin_stream(io.text_input_stream::out, io::di, io::uo) is det.
:- func stdout_stream = io.text_output_stream.
:- pred stdout_stream(io.text_output_stream::out, io::di, io::uo) is det.
:- func stderr_stream = io.text_output_stream.
:- pred stderr_stream(io.text_output_stream::out, io::di, io::uo) is det.
:- pred input_stream(io.text_input_stream::out, io::di, io::uo) is det.
:- pred output_stream(io.text_output_stream::out, io::di, io::uo) is det.
:- pred read_char(io.result(char)::out, io::di, io::uo) is det.
:- pred read_char(io.text_input_stream::in, io.result(char)::out,
    io::di, io::uo) is det.
:- pred write_char(char::in, io::di, io::uo) is det.
:- pred write_char(io.text_output_stream::in, char::in, io::di, io::uo)
    is det.
:- pred write_int(int::in, io::di, io::uo) is det.
:- pred write_int(io.text_output_stream::in, int::in, io::di, io::uo) is det.
:- pred write_uint(uint::in, io::di, io::uo) is det.
:- pred write_uint(io.text_output_stream::in, uint::in, io::di, io::uo) is det.
:- pred write_int8(int8::in, io::di, io::uo) is det.
:- pred write_int8(io.text_output_stream::in, int8::in, io::di, io::uo) is det.
:- pred write_int16(int16::in, io::di, io::uo) is det.
:- pred write_int16(io.text_output_stream::in, int16::in, io::di, io::uo) is det.
:- pred write_int32(int32::in, io::di, io::uo) is det.
:- pred write_int32(io.text_output_stream::in, int32::in, io::di, io::uo) is det.
:- pred write_int64(int64::in, io::di, io::uo) is det.
:- pred write_int64(io.text_output_stream::in, int64::in, io::di, io::uo) is det.
:- pred write_uint8(uint8::in, io::di, io::uo) is det.
:- pred write_uint8(io.text_output_stream::in, uint8::in, io::di, io::uo) is det.
:- pred write_uint16(uint16::in, io::di, io::uo) is det.
:- pred write_uint16(io.text_output_stream::in, uint16::in, io::di, io::uo) is det.
:- pred write_uint32(uint32::in, io::di, io::uo) is det.
:- pred write_uint32(io.text_output_stream::in, uint32::in, io::di, io::uo) is det.
:- pred write_uint64(uint64::in, io::di, io::uo) is det.
:- pred write_uint64(io.text_output_stream::in, uint64::in, io::di, io::uo) is det.
:- pred write_float(float::in, io::di, io::uo) is det.
:- pred write_float(io.text_output_stream::in, float::in, io::di, io::uo)
    is det.
    % A Merkurius extension (docs/INPROGRESS.md, Sized floating point
    % types): a float32 as write_float writes a float, with the fewest
    % digits that read back as the same float32.
:- pred write_float32(float32::in, io::di, io::uo) is det.
    % float16's and bfloat16's, likewise.
:- pred write_float16(float16::in, io::di, io::uo) is det.
:- pred write_bfloat16(bfloat16::in, io::di, io::uo) is det.
:- pred write_string(string::in, io::di, io::uo) is det.
:- pred write_string(io.text_output_stream::in, string::in, io::di, io::uo)
    is det.
:- pred nl(io::di, io::uo) is det.
:- pred nl(io.text_output_stream::in, io::di, io::uo) is det.
:- pred read_line(io.result(list(char))::out, io::di, io::uo) is det.
:- pred read_line(io.text_input_stream::in, io.result(list(char))::out,
    io::di, io::uo) is det.
:- pred read_line_as_string(io.result(string)::out, io::di, io::uo) is det.
:- pred read_line_as_string(io.text_input_stream::in, io.result(string)::out,
    io::di, io::uo) is det.
:- pred read(io.read_result(T)::out, io::di, io::uo) is det.
:- pred read(io.text_input_stream::in, io.read_result(T)::out,
    io::di, io::uo) is det.
:- pred print(T::in, io::di, io::uo) is det.
:- pred print(io.text_output_stream::in, T::in, io::di, io::uo) is det.
:- pred print_line(T::in, io::di, io::uo) is det.
:- pred print_line(io.text_output_stream::in, T::in, io::di, io::uo) is det.
:- pred write(T::in, io::di, io::uo) is det.
:- pred write(io.text_output_stream::in, T::in, io::di, io::uo) is det.
:- pred write_line(T::in, io::di, io::uo) is det.
:- pred write_line(io.text_output_stream::in, T::in, io::di, io::uo) is det.
:- pred format(string::in, list(poly_type)::in, io::di, io::uo) is det.
:- pred format(io.text_output_stream::in, string::in, list(poly_type)::in,
    io::di, io::uo) is det.
:- pred write_strings(list(string)::in, io::di, io::uo) is det.
:- pred write_strings(io.text_output_stream::in, list(string)::in,
    io::di, io::uo) is det.
:- pred write_list(list(T), string, pred(T, io, io), io, io).
:- mode write_list(in, in, pred(in, di, uo) is det, di, uo) is det.
:- mode write_list(in, in, pred(in, di, uo) is cc_multi, di, uo)
    is cc_multi.
:- pred write_list(io.text_output_stream, list(T), string,
    pred(T, io, io), io, io).
:- mode write_list(in, in, in, pred(in, di, uo) is det, di, uo) is det.
:- mode write_list(in, in, in, pred(in, di, uo) is cc_multi, di, uo)
    is cc_multi.
:- pred flush_output(io::di, io::uo) is det.
:- pred flush_output(io.text_output_stream::in, io::di, io::uo) is det.
:- pred read_file_as_string(io.maybe_partial_res(string)::out,
    io::di, io::uo) is det.
:- pred read_file_as_string(io.text_input_stream::in,
    io.maybe_partial_res(string)::out, io::di, io::uo) is det.
:- pred progname(string::in, string::out, io::di, io::uo) is det.
:- pred command_line_arguments(list(string)::out, io::di, io::uo) is det.
:- pred set_exit_status(int::in, io::di, io::uo) is det.
:- pred get_environment_var(string::in, maybe(string)::out,
    io::di, io::uo) is det.
:- pred set_environment_var(string::in, string::in, io::di, io::uo) is det.
:- pred set_environment_var(string::in, string::in, io.res::out,
    io::di, io::uo) is det.
:- pred have_set_environment_var is semidet.
:- func make_io_error(string) = io.error.
:- func error_message(io.error) = string.
:- pred error_message(io.error::in, string::out) is det.

:- implementation.

:- import_module exception.
:- import_module int.
:- import_module int16.
:- import_module int32.
:- import_module int64.
:- import_module int8.
:- import_module uint16.
:- import_module uint32.
:- import_module uint8.

% The predicates implemented so far write and read with C's stdio, which
% the runtime flushes when the program exits. A stream is a number: 0, 1
% and 2 are the standard input, output and error, and any other is the
% FILE * of a file that open_input or open_output opened. A form without a
% stream is its form with the standard input or output, as there is no
% set_input_stream or set_output_stream yet. Code running on a GPU has only
% the standard streams, as files are the host's: it cannot call open_input
% or open_output, whose result holds an error's string, which is not flat.

    % An error's message.
:- type io.error
    --->    io_error(string).

    % A stream is its number. It is an equivalence, which a module that
    % imports io sees through after its types are checked, so that code
    % running on a GPU can tell that a stream is flat; io.write writes it as
    % the number. The manual does not say how a stream is written.
:- type input_stream == int.
:- type output_stream == int.

:- pragma foreign_decl("C", local, "
#include <stdio.h>
#include <inttypes.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
extern void merk_write_float32(float);
/* A 16-bit float goes to the runtime as its bits (runtime/float16.h). */
extern void merk_write_float16(uint16_t);
extern void merk_write_bfloat16(uint16_t);
extern MR_Integer merk_argument_count(void);
extern MR_String merk_argument(MR_Integer);
extern MR_Integer merk_read_line_from(FILE *, MR_String *);
extern MR_Integer merk_read_file_from(FILE *, MR_String *, MR_String *);
extern void merk_write_float_to(FILE *, double);
extern void merk_write_to(FILE *, MR_Word, MR_Word, MR_Word);
extern void merk_set_exit_status(MR_Integer);
#ifdef __AMDGPU__
void merk_device_uncaught_exception(const char *exception)
    __attribute__((noreturn));
#endif

/* A stream's FILE (see the types input_stream and output_stream). */
static inline FILE *merk_stream_file(MR_Integer stream)
{
    switch (stream) {
    case 0:
        return stdin;
    case 1:
        return stdout;
    case 2:
        return stderr;
    default:
#ifdef __AMDGPU__
        merk_device_uncaught_exception(
            \"software_error(\\\"io: code running on a GPU cannot use a file \"
            \"stream, which is the host's\\\")\");
#else
        return (FILE *) stream;
#endif
    }
}
extern MR_String merk_string_new(MR_Integer bytes);
").

make_io_error(Message) = io_error(Message).

error_message(Error) = Message :-
    error_message(Error, Message).

error_message(io_error(Message), Message).

:- pragma foreign_proc("C",
    set_exit_status(Status::in, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    merk_set_exit_status(Status);
").

% The environment, with C's getenv and setenv. A variable's value is
% copied, so that a later setenv cannot change a string the program holds.
% set_environment_var/4 throws the io.error that set_environment_var/5
% would give, as the library reference manual says it throws "an
% exception" without saying which.
get_environment_var(Name, Value, !IO) :-
    getenv(Name, Found, Text, !IO),
    Value = ( if Found = yes_value then yes(Text) else no ).

:- type found
    --->    no_value
    ;       yes_value.

:- pred getenv(string::in, found::out, string::out, io::di, io::uo) is det.
:- pragma foreign_proc("C",
    getenv(Name::in, Found::out, Text::out, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure],
"
    const char *value = getenv(Name);
    if (value) {
        size_t bytes = strlen(value);
        Text = merk_string_new((MR_Integer) bytes);
        memcpy(Text, value, bytes);
        Found = 1;
    } else {
        Text = (MR_String) \"\";
        Found = 0;
    }
").

set_environment_var(Name, Value, !IO) :-
    set_environment_var(Name, Value, Result, !IO),
    (
        Result = ok
    ;
        Result = error(Error),
        throw(Error)
    ).

set_environment_var(Name, Value, Result, !IO) :-
    setenv(Name, Value, Error, !IO),
    Result = ( if Error = "" then ok else error(io_error(Error)) ).

:- pred setenv(string::in, string::in, string::out, io::di, io::uo) is det.
:- pragma foreign_proc("C",
    setenv(Name::in, Value::in, Error::out, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure],
"
    if (setenv(Name, Value, 1) == 0) {
        Error = (MR_String) \"\";
    } else {
        const char *message = strerror(errno);
        size_t bytes = strlen(message);
        Error = merk_string_new((MR_Integer) bytes);
        memcpy(Error, message, bytes);
    }
").

% The host can set environment variables; a GPU, whose code has no setenv,
% cannot.
:- pragma foreign_proc("C",
    have_set_environment_var,
    [will_not_call_merkurius, promise_pure, thread_safe],
"
#ifdef __AMDGPU__
    SUCCESS_INDICATOR = 0;
#else
    SUCCESS_INDICATOR = 1;
#endif
").

flush_output(!IO) :- flush_stream(1, !IO).
flush_output(N, !IO) :- flush_stream(N, !IO).

:- pred flush_stream(int::in, io::di, io::uo) is det.
:- pragma foreign_proc("C",
    flush_stream(N::in, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    fflush(merk_stream_file(N));
").

% The standard streams, and the files the host opens and closes.
stdin_stream = 0.
stdin_stream(stdin_stream, !IO).
stdout_stream = 1.
stdout_stream(stdout_stream, !IO).
stderr_stream = 2.
stderr_stream(stderr_stream, !IO).
input_stream(stdin_stream, !IO).
output_stream(stdout_stream, !IO).

% An error's message is the C library's after what could not be done, as
% mmc's is.
open_input(Name, Result, !IO) :-
    open_file(Name, "r", N, Error, !IO),
    ( if N = 0 then
        Result = error(io_error("can't open input file: " ++ Error))
    else
        Result = ok(N)
    ).

open_output(Name, Result, !IO) :-
    open_file(Name, "w", N, Error, !IO),
    ( if N = 0 then
        Result = error(io_error("can't open output file: " ++ Error))
    else
        Result = ok(N)
    ).

close_input(N, !IO) :- close_file(N, !IO).
close_output(N, !IO) :- close_file(N, !IO).

    % The file's FILE *, or 0 and the C library's message.
:- pred open_file(string::in, string::in, int::out, string::out,
    io::di, io::uo) is det.
:- pragma foreign_proc("C",
    open_file(Name::in, Mode::in, N::out, Error::out, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    FILE *file = fopen(Name, Mode);
    if (file) {
        N = (MR_Integer) file;
        Error = (MR_String) \"\";
    } else {
        const char *message = strerror(errno);
        size_t bytes = strlen(message);
        N = 0;
        Error = merk_string_new((MR_Integer) bytes);
        memcpy(Error, message, bytes);
    }
").

:- pred close_file(int::in, io::di, io::uo) is det.
:- pragma foreign_proc("C",
    close_file(N::in, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    fclose(merk_stream_file(N));
").

    % A line's bytes, with its newline, which the last line may lack, as
    % they are even when they are not UTF-8; a NUL is an error, which drops
    % the line up to it, as in mmc.
read_line_as_string(Result, !IO) :-
    read_line_as_string(stdin_stream, Result, !IO).

read_line_as_string(N, Result, !IO) :-
    read_line_code(N, Code, Line, !IO),
    ( if Code = 0 then
        Result = ok(Line)
    else if Code = 1 then
        Result = eof
    else if Code = 2 then
        Result = error(io_error("null character in input"))
    else
        Result = error(io_error(Line))
    ).

    % merk_read_line_from's code: 0 for a line, 1 at the end of the input, 2
    % for a NUL and 3 for an error, whose message is the string.
:- pred read_line_code(int::in, int::out, string::out, io::di, io::uo)
    is det.
:- pragma foreign_proc("C",
    read_line_code(N::in, Code::out, Line::out, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Line = (MR_String) \"\";
    Code = merk_read_line_from(merk_stream_file(N), &Line);
").

    % The rest of the stream; a NUL is an error, as in a line, with the
    % text before it.
read_file_as_string(Result, !IO) :-
    read_file_as_string(stdin_stream, Result, !IO).

read_file_as_string(N, Result, !IO) :-
    read_file_code(N, Code, Text, Message, !IO),
    ( if Code = 0 then
        Result = ok(Text)
    else if Code = 2 then
        Result = error(Text, io_error("null character in input"))
    else
        Result = error(Text, io_error(Message))
    ).

    % merk_read_file_from's code, as merk_read_line_from's.
:- pred read_file_code(int::in, int::out, string::out, string::out,
    io::di, io::uo) is det.
:- pragma foreign_proc("C",
    read_file_code(N::in, Code::out, Text::out, Message::out,
        _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Text = (MR_String) \"\";
    Message = (MR_String) \"\";
    Code = merk_read_file_from(merk_stream_file(N), &Text, &Message);
").

progname(Default, Name, !IO) :-
    argument_count(Count, !IO),
    ( if Count > 0 then
        argument(0, Name, !IO)
    else
        Name = Default
    ).

command_line_arguments(Arguments, !IO) :-
    argument_count(Count, !IO),
    arguments_before(Count, [], Arguments, !IO).

    % The command line's words from the first argument, after the program's
    % name, to the one before Index, in front of Arguments0.
:- pred arguments_before(int::in, list(string)::in, list(string)::out,
    io::di, io::uo) is det.

arguments_before(Index, Arguments0, Arguments, !IO) :-
    ( if Index =< 1 then
        Arguments = Arguments0
    else
        argument(Index - 1, Argument, !IO),
        arguments_before(Index - 1, [Argument | Arguments0], Arguments, !IO)
    ).

    % The number of words on the command line, the program's name first.
:- pred argument_count(int::out, io::di, io::uo) is det.
:- pragma foreign_proc("C",
    argument_count(Count::out, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Count = merk_argument_count();
").

:- pred argument(int::in, string::out, io::di, io::uo) is det.
:- pragma foreign_proc("C",
    argument(Index::in, Argument::out, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Argument = merk_argument(Index);
").

write_string(S, !IO) :- put_string(1, S, !IO).
write_string(N, S, !IO) :- put_string(N, S, !IO).
nl(!IO) :- put_newline(1, !IO).
nl(N, !IO) :- put_newline(N, !IO).
write_int(I, !IO) :- put_int(1, I, !IO).
write_int(N, I, !IO) :- put_int(N, I, !IO).
write_uint(U, !IO) :- put_uint(1, U, !IO).
write_uint(N, U, !IO) :- put_uint(N, U, !IO).
write_uint64(U, !IO) :- put_uint64(1, U, !IO).
write_uint64(N, U, !IO) :- put_uint64(N, U, !IO).
write_char(C, !IO) :- put_char(1, C, !IO).
write_char(N, C, !IO) :- put_char(N, C, !IO).
write_float(F, !IO) :- put_float(1, F, !IO).
write_float(N, F, !IO) :- put_float(N, F, !IO).

:- pred put_string(int::in, string::in, io::di, io::uo) is det.
:- pragma foreign_proc("C",
    put_string(N::in, S::in, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    fputs(S, merk_stream_file(N));
").

:- pred put_newline(int::in, io::di, io::uo) is det.
:- pragma foreign_proc("C",
    put_newline(N::in, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    putc('\\n', merk_stream_file(N));
").

:- pred put_int(int::in, int::in, io::di, io::uo) is det.
:- pragma foreign_proc("C",
    put_int(N::in, I::in, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    fprintf(merk_stream_file(N), \"%\" PRIdPTR, I);
").

:- pred put_uint(int::in, uint::in, io::di, io::uo) is det.
:- pragma foreign_proc("C",
    put_uint(N::in, U::in, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    fprintf(merk_stream_file(N), \"%\" PRIuPTR, U);
").

:- pred put_uint64(int::in, uint64::in, io::di, io::uo) is det.
:- pragma foreign_proc("C",
    put_uint64(N::in, U::in, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    fprintf(merk_stream_file(N), \"%\" PRIu64, U);
").

% format writes what string.format makes of its arguments, which reports an
% error in them as it does.
format(Format, Arguments, !IO) :-
    write_string(string.format(Format, Arguments), !IO).
format(Stream, Format, Arguments, !IO) :-
    write_string(Stream, string.format(Format, Arguments), !IO).

write_strings(Ss, !IO) :-
    write_strings(stdout_stream, Ss, !IO).

write_strings(_, [], !IO).
write_strings(Stream, [S | Ss], !IO) :-
    write_string(Stream, S, !IO),
    write_strings(Stream, Ss, !IO).

% The narrower integers are written as ints, and int64 as an int, which has
% its width on the targets so far.
write_int8(N, !IO) :- write_int(int8.to_int(N), !IO).
write_int16(N, !IO) :- write_int(int16.to_int(N), !IO).
write_int32(N, !IO) :- write_int(int32.to_int(N), !IO).
write_int64(N, !IO) :- write_int(int64.cast_to_int(N), !IO).
write_uint8(N, !IO) :- write_int(uint8.to_int(N), !IO).
write_uint16(N, !IO) :- write_int(uint16.to_int(N), !IO).
write_uint32(N, !IO) :- write_uint(uint32.cast_to_uint(N), !IO).
write_int8(S, N, !IO) :- write_int(S, int8.to_int(N), !IO).
write_int16(S, N, !IO) :- write_int(S, int16.to_int(N), !IO).
write_int32(S, N, !IO) :- write_int(S, int32.to_int(N), !IO).
write_int64(S, N, !IO) :- write_int(S, int64.cast_to_int(N), !IO).
write_uint8(S, N, !IO) :- write_int(S, uint8.to_int(N), !IO).
write_uint16(S, N, !IO) :- write_int(S, uint16.to_int(N), !IO).
write_uint32(S, N, !IO) :- write_uint(S, uint32.cast_to_uint(N), !IO).

% A character is written in UTF-8.
:- pred put_char(int::in, char::in, io::di, io::uo) is det.
:- pragma foreign_proc("C",
    put_char(N::in, C::in, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    FILE *file = merk_stream_file(N);
    uint32_t c = (uint32_t) C;
    if (c < 0x80) {
        putc((int) c, file);
    } else if (c < 0x800) {
        putc(0xC0 | (c >> 6), file);
        putc(0x80 | (c & 0x3F), file);
    } else if (c < 0x10000) {
        putc(0xE0 | (c >> 12), file);
        putc(0x80 | ((c >> 6) & 0x3F), file);
        putc(0x80 | (c & 0x3F), file);
    } else {
        putc(0xF0 | (c >> 18), file);
        putc(0x80 | ((c >> 12) & 0x3F), file);
        putc(0x80 | ((c >> 6) & 0x3F), file);
        putc(0x80 | (c & 0x3F), file);
    }
").

% As mmc writes a float: with the fewest significant digits, from 15 to 17,
% that read back as the same float, and with .0 if that has no fraction or
% exponent.
:- pred put_float(int::in, float::in, io::di, io::uo) is det.
:- pragma foreign_proc("C",
    put_float(N::in, F::in, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    merk_write_float_to(merk_stream_file(N), F);
").

:- pragma foreign_proc("C",
    write_float32(F::in, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    merk_write_float32(F);
").

:- pragma foreign_proc("C",
    write_float16(F::in, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    uint16_t bits;
    memcpy(&bits, &F, sizeof bits);
    merk_write_float16(bits);
").

:- pragma foreign_proc("C",
    write_bfloat16(F::in, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    uint16_t bits;
    memcpy(&bits, &F, sizeof bits);
    merk_write_bfloat16(bits);
").

% A value by its type_info, in runtime/write.cpp. The flags' bits are 1 for
% print, which writes a whole string or character raw, and 2 for a newline.
write(X, !IO) :- put_value(1, X, 0, !IO).
write(N, X, !IO) :- put_value(N, X, 0, !IO).
print(X, !IO) :- put_value(1, X, 1, !IO).
print(N, X, !IO) :- put_value(N, X, 1, !IO).
write_line(X, !IO) :- put_value(1, X, 2, !IO).
write_line(N, X, !IO) :- put_value(N, X, 2, !IO).
print_line(X, !IO) :- put_value(1, X, 3, !IO).
print_line(N, X, !IO) :- put_value(N, X, 3, !IO).

:- pred put_value(int::in, T::in, int::in, io::di, io::uo) is det.
:- pragma foreign_proc("C",
    put_value(N::in, X::in, Flags::in, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    merk_write_to(merk_stream_file(N), TypeInfo_for_T, X, Flags);
").

% Each element by the writer, with the separator between them; the last
% element's is the last call.
write_list([], _, _, !IO).
write_list([E | Es], Separator, Writer, !IO) :-
    (
        Es = [],
        Writer(E, !IO)
    ;
        Es = [_ | _],
        Writer(E, !IO),
        write_string(Separator, !IO),
        write_list(Es, Separator, Writer, !IO)
    ).

write_list(_, [], _, _, !IO).
write_list(Stream, [E | Es], Separator, Writer, !IO) :-
    (
        Es = [],
        Writer(E, !IO)
    ;
        Es = [_ | _],
        Writer(E, !IO),
        write_string(Stream, Separator, !IO),
        write_list(Stream, Es, Separator, Writer, !IO)
    ).
