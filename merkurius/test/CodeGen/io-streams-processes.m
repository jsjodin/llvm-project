% io's standard streams from a process kind that runs on a GPU: it writes
% to the standard output and the standard error, given as functions and
% as a predicate's output. With host the kind runs at the host;
% io-streams-processes-gpu.test runs it on the GPU, where the streams are
% LLVM libc's. Files are the host's: GPU code cannot open one, as
% open_output's result holds an error's string, which is not flat. The
% kind tells main when it is done, so that its output comes before main's.
% mmc cannot be the oracle, as it has no process module.
%
% RUN: rm -rf %t.d && mkdir %t.d
% RUN: merkc -O0 -fprocess-declarations %s -o %t0
% RUN: %t0 host 2>%t.d/err0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: FileCheck %s --check-prefix=ERROR --match-full-lines --strict-whitespace < %t.d/err0
% RUN: merkc -O2 -fprocess-declarations %s -o %t2
% RUN: %t2 host 2>%t.d/err2 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: FileCheck %s --check-prefix=ERROR --match-full-lines --strict-whitespace < %t.d/err2
%
% OUTPUT:to the standard output 7
% OUTPUT-NEXT:done
% OUTPUT-NOT:{{.}}
% ERROR:to the standard error x
% ERROR-NOT:{{.}}

:- module io_streams_processes.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module list, process.

:- process writer(int) receives mailbox(int) on gpu.

writer(N, Self, !IO) :-
    io.write_string(io.stdout_stream, "to the standard output ", !IO),
    io.write_int(io.stdout_stream, N, !IO),
    io.nl(io.stdout_stream, !IO),
    io.stderr_stream(Error, !IO),
    io.write_string(Error, "to the standard error ", !IO),
    io.write_char(Error, 'x', !IO),
    io.nl(Error, !IO),
    receive(Self, any, after(20000), R, !IO),
    ( if R = message(Done) then
        send(Done, 0, !IO)
    else
        true
    ).

main(!IO) :-
    io.command_line_arguments(Arguments, !IO),
    ( if
        Arguments = [Where],
        ( Where = "host", Place = host ; Where = "gpu", Place = gpu(0) )
    then
        new_mailbox(Done, !IO),
        spawn(Place, writer(7), Writer, !IO),
        send(Writer, Done, !IO),
        receive(Done, any, after(20000), _, !IO),
        io.write_string("done\n", !IO)
    else
        io.write_string("usage: host|gpu\n", !IO)
    ).
