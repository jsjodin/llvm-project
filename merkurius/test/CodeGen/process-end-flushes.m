% The program ends with main, while a process on another worker writes: what
% the process has written is all in the output. The writer writes each
% number to the standard error, which has no buffer, and then to the
% standard output; at the end the last line of each is the same number.
% Before the workers stopped at the program's end, exit's flush, which
% takes no stream's lock, raced the writer's next line, and the standard
% output lost its last buffer.
%
% RUN: merkc -fprocess-declarations %s -o %t
% RUN: env MERK_WORKERS=2 %t > %t.out 2> %t.err
% RUN: tail -n 1 %t.out > %t.out.last
% RUN: tail -n 1 %t.err > %t.err.last
% RUN: diff %t.out.last %t.err.last
% RUN: merkc -O2 -fprocess-declarations %s -o %t2
% RUN: env MERK_WORKERS=2 %t2 > %t2.out 2> %t2.err
% RUN: tail -n 1 %t2.out > %t2.out.last
% RUN: tail -n 1 %t2.err > %t2.err.last
% RUN: diff %t2.out.last %t2.err.last

:- module process_end_flushes.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module int, process, string.

:- process writer receives int.

writer(_, !IO) :-
    write_from(0, !IO).

:- pred write_from(int::in, io::di, io::uo) is det.
write_from(N, !IO) :-
    Line = string.int_to_string(N) ++ "\n",
    io.write_string(io.stderr_stream, Line, !IO),
    io.write_string(Line, !IO),
    write_from(N + 1, !IO).

main(!IO) :-
    new_mailbox(Self : mailbox(int), !IO),
    spawn(host, writer, _, !IO),
    receive(Self, any, after(10), _, !IO).
