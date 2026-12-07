% An exception in a parallel loop of a spawned process ends only its
% process, as without -fopenmp (design document, "Exceptions, links and
% monitors"): the iteration catches it, and it is thrown again after the
% join (omp-parallel-do-exceptions.m), in the process, outside the region,
% where it is uncaught. A monitor sees the process go down, and the program
% goes on and exits with status 0. Before, a throw could not leave the region,
% and it ended the program.
%
% REQUIRES: libomp
% RUN: merkc -O2 -fopenmp -fdo-loops %libomp-flags %s -o %t
% RUN: %libomp-env OMP_NUM_THREADS=4 %t 2> %t.err | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: FileCheck %s --check-prefix=REPORT --match-full-lines --strict-whitespace < %t.err
% RUN: merkc -O2 -fdo-loops %s -o %t.sequential
% RUN: %t.sequential 2> %t.sequential.err | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: FileCheck %s --check-prefix=REPORT --match-full-lines --strict-whitespace < %t.sequential.err

:- module process_failure_region.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module int, maybe, process.

:- func sum(int, int) = int.
sum(N, D) = S :-
    some [!S] (
        !:S = 0,
        %$omp parallel do reduction((+) : S)
        ( for(I, 1, N) do !:S = !.S + I // D ),
        S = !.S
    ).

:- pred divider(mailbox(int)::in, mailbox(int)::in, io::di, io::uo) is det.
divider(Reply, Box, !IO) :-
    receive(Box, any, infinity, Got, !IO),
    (
        Got = message(D),
        send(Reply, sum(1000, D), !IO)
    ;
        Got = timeout
    ).

main(!IO) :-
    new_mailbox(Reply, !IO),
    new_mailbox(Downs, !IO),
    spawn(divider(Reply), Divider, !IO),
    monitor(Divider, Downs, (func(D) = D), _, !IO),
    send(Divider, 0, !IO),
    receive(Downs, any, infinity, Got, !IO),
    (
        Got = message(Down),
        io.write_string(reason_text(reason(Down)), !IO),
        io.nl(!IO)
    ;
        Got = timeout,
        io.write_string("no down\n", !IO)
    ),
    io.write_string("main goes on\n", !IO).

% OUTPUT:domain_error("int.\'//\': division by zero")
% OUTPUT-NEXT:main goes on
% OUTPUT-NOT:{{.}}

% REPORT:Uncaught Merkurius exception:
% REPORT-NEXT:domain_error("int.\'//\': division by zero")
