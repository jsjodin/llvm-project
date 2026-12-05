% A process that is stopped or fails ends from any depth without unwinding, so
% the target data regions it is in do not reach their ends: the runtime
% releases their mappings as the process ends (runtime/process.cpp, Finish),
% by the records that code generation gives it (omp-target-data-throw.m).
% Each round's worker enters a region and, in it, is stopped by main, stops
% itself, or throws an exception that nothing catches. Before the release, a
% stopped worker's region never exited (omp-target-data-stop-gpu.test).
%
% RUN: merkc -O2 -fprocess-declarations -fopenmp -fdo-loops %libomp-flags %s -o %t
% RUN: %libomp-env %t 2> %t.err | FileCheck %s --check-prefix=OUTPUT --match-full-lines
% RUN: FileCheck %s --check-prefix=FAILED --match-full-lines < %t.err
% RUN: merkc -O0 -fprocess-declarations -fopenmp -fdo-loops %libomp-flags %s -o %t.O0
% RUN: %libomp-env %t.O0 2> %t.O0.err | FileCheck %s --check-prefix=OUTPUT --match-full-lines

:- module omp_target_data_stop.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module array, exception, int, list, process, string.

:- type note
    --->    ready
    ;       down(down_info).

:- pred add_one(int::in, array(int)::array_di, array(int)::array_uo) is det.
add_one(N, !A) :-
    %$omp target teams distribute parallel do
    ( for(I, 0, N - 1) do
        !A ^ unsafe_elem(I) := (!.A ^ unsafe_elem(I)) + 1
    ).

% How the worker leaves its region: 0, main stops it while it waits for a
% message; 1, it stops itself; 2, it throws.
:- process worker(mailbox(note), int) receives int.
worker(Main, How, Self, !IO) :-
    A0 = array.init(64, 0),
    some [!A] (
        !:A = A0,
        %$omp target data map(tofrom: A)
        (
            add_one(64, !A),
            send(Main, ready, !IO),
            ( if How = 0 then
                receive(Self, any, infinity, _, !IO)
            else if How = 1 then
                stop(Self, !IO)
            else
                throw(How)
            )
        ),
        array.lookup(!.A, 0, X),
        io.format("the worker left its region: %d\n", [i(X)], !IO)
    ).

:- pred round(int::in, mailbox(note)::in, io::di, io::uo) is det.
round(How, Main, !IO) :-
    spawn(host, worker(Main, How), W, !IO),
    monitor(W, Main, (func(D) = down(D)), _, !IO),
    receive(Main, any, infinity, R1, !IO),
    ( if R1 = message(ready) then true else io.write_string("no ready\n", !IO) ),
    ( if How = 0 then stop(W, !IO) else true ),
    receive(Main, any, infinity, R2, !IO),
    ( if R2 = message(down(_)) then
        io.format("%d: down\n", [i(How)], !IO)
    else
        io.write_string("no down\n", !IO)
    ).

% FAILED: Uncaught Merkurius exception:
% FAILED-NEXT: 2
% OUTPUT: 0: down
% OUTPUT-NEXT: 1: down
% OUTPUT-NEXT: 2: down
% OUTPUT-NOT: left
main(!IO) :-
    new_mailbox(Main, !IO),
    round(0, Main, !IO),
    round(1, Main, !IO),
    round(2, Main, !IO).
