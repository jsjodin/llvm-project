% monotonic_nanoseconds, a Merkurius extension, in a process kind that runs
% on a GPU: it reads its GPU's clock, LLVM libc's clock_gettime there,
% around a loop, and answers whether the readings never went back and the
% loop took some time. With host the kind runs at the host;
% time-clocks-processes-gpu.test runs it on the GPU. mmc cannot be the
% oracle, as it has no process module.
%
% RUN: merkc -O0 -fprocess-declarations %s -o %t0
% RUN: %t0 host | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fprocess-declarations %s -o %t2
% RUN: %t2 host | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
%
% OUTPUT:monotonic: 1
% OUTPUT-NOT:{{.}}

:- module time_clocks_processes.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module int, list, process, time.

:- process timer(int) receives mailbox(int) on gpu.

timer(Rounds, Self, !IO) :-
    receive(Self, any, after(20000), R, !IO),
    ( if R = message(Back) then
        time.monotonic_nanoseconds(N0, !IO),
        readings(1000, N0, InOrder, !IO),
        spin(Rounds, 0, S),
        time.monotonic_nanoseconds(N1, !IO),
        Answer = ( if InOrder = 1, N1 > N0, S \= 1 then 1 else 0 ),
        send(Back, Answer, !IO)
    else
        true
    ).

:- pred readings(int::in, int::in, int::out, io::di, io::uo) is det.

readings(N, Last, InOrder, !IO) :-
    ( if N = 0 then
        InOrder = 1
    else
        time.monotonic_nanoseconds(Now, !IO),
        ( if Now >= Last then
            readings(N - 1, Now, InOrder, !IO)
        else
            InOrder = 0
        )
    ).

:- pred spin(int::in, int::in, int::out) is det.

spin(N, S0, S) :-
    ( if N = 0 then
        S = S0
    else
        spin(N - 1, (S0 * 31 + N) /\ 0xffff, S)
    ).

main(!IO) :-
    io.command_line_arguments(Arguments, !IO),
    ( if
        Arguments = [Where],
        ( Where = "host", Place = host ; Where = "gpu", Place = gpu(0) )
    then
        spawn(Place, timer(100000), Timer, !IO),
        new_mailbox(Back, !IO),
        send(Timer, Back, !IO),
        receive(Back, any, after(20000), R, !IO),
        Answer = ( if R = message(A) then A else -1 ),
        io.write_string("monotonic: ", !IO),
        io.write_int(Answer, !IO),
        io.nl(!IO)
    else
        io.write_string("usage: host|gpu\n", !IO)
    ).
