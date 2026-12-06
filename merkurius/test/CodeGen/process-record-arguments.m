% A process kind that runs on a GPU takes records, tuples, enumerations and
% notags as arguments, as well as integers, floats, characters and
% mailboxes: process.gpu_words gives the kernel a word for each integer,
% float, character or enumeration in them, and a mailbox's five, in turn,
% and the kind's start makes the values again (MLIRGenProcesses.cpp,
% KindWords). The kind answers with all it was given in one record. With
% host it runs at the host; process-record-arguments-gpu.test runs it on the
% GPU. mmc has no process module: the output is mmc's io.write of the same
% record made without processes.
%
% RUN: merkc -O0 -fprocess-declarations %s -o %t0
% RUN: %t0 host | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fprocess-declarations %s -o %t2
% RUN: %t2 host | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
%
% OUTPUT:answer(settings(1000, 2.5, 'x'), box(point(-1.0, 2.0), point(3.5, -4.25)), green, {7, 'q'}, 0.75, metres(12), 42)
% OUTPUT-NOT:{{.}}

:- module process_record_arguments.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module char, float, float32, list, process, string.

:- type settings
    --->    settings(words :: int, scale :: float, tag :: char).
:- type point
    --->    point(float, float).
:- type box
    --->    box(point, point).
:- type colour
    --->    red
    ;       green
    ;       blue.
:- type metres
    --->    metres(int).
:- type answer
    --->    answer(settings, box, colour, {int, char}, float, metres, int).

:- process echo(settings, box, colour, {int, char}, float32, metres,
    mailbox(answer), int) receives int on gpu.

echo(S, B, C, P, X, M, Back, N, _Self, !IO) :-
    send(Back, answer(S, B, C, P, float32.to_float(X), M, N), !IO).

main(!IO) :-
    io.command_line_arguments(Arguments, !IO),
    ( if
        Arguments = [Where],
        ( Where = "host", Place = host ; Where = "gpu", Place = gpu(0) )
    then
        new_mailbox(Back, !IO),
        spawn(Place,
            echo(settings(1000, 2.5, 'x'),
                box(point(-1.0, 2.0), point(3.5, -4.25)), green, {7, 'q'},
                float32.from_float(0.75), metres(12), Back, 42),
            _, !IO),
        receive(Back, any, after(20000), R, !IO),
        ( if R = message(Answer) then
            io.write(Answer, !IO),
            io.nl(!IO)
        else
            io.write_string("no answer\n", !IO)
        )
    else
        io.write_string("usage: host|gpu\n", !IO)
    ).
