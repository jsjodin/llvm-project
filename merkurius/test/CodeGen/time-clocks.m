% The time module: the processor and calendar times, their scales, and
% monotonic_nanoseconds, a Merkurius extension. The output is what holds on
% every run, as mmc's but the extension's line, which mmc lacks: readings
% that never go back, and a loop that takes some time.
%
% RUN: merkc -O0 %s -o %t0
% RUN: %t0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -O2 %s -o %t2
% RUN: %t2 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
%
% OUTPUT:clocks_per_sec: 1000000
% OUTPUT-NEXT:clk_tck: 100
% OUTPUT-NEXT:clock: yes
% OUTPUT-NEXT:time: yes
% OUTPUT-NEXT:difftime: 0.0
% OUTPUT-NEXT:times: yes
% OUTPUT-NEXT:monotonic: yes
% OUTPUT-NOT:{{.}}

:- module time_test.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module float, int, string, time.

main(!IO) :-
    io.write_string("clocks_per_sec: " ++
        string.int_to_string(clocks_per_sec) ++ "\n", !IO),
    io.write_string("clk_tck: " ++ string.int_to_string(clk_tck) ++ "\n",
        !IO),
    time.clock(C0, !IO),
    spin(10000000, 0, S),
    time.clock(C1, !IO),
    Clock = ( if C0 >= 0, C1 >= C0, S \= 1 then "yes" else "no" ),
    io.write_string("clock: " ++ Clock ++ "\n", !IO),
    time.time(T0, !IO),
    time.time(T1, !IO),
    Diff = difftime(T1, T0),
    Time = ( if Diff >= 0.0, Diff < 60.0 then "yes" else "no" ),
    io.write_string("time: " ++ Time ++ "\n", !IO),
    io.write_string("difftime: " ++
        string.float_to_string(difftime(T0, T0)) ++ "\n", !IO),
    time.times(tms(User, System, _, _), Elapsed, !IO),
    Times = ( if User >= 0, System >= 0, Elapsed >= 0 then "yes" else "no" ),
    io.write_string("times: " ++ Times ++ "\n", !IO),
    monotonic(!IO).

    % Readings that never go back, around a loop whose result is used, so
    % that it is not left out.
:- pred monotonic(io::di, io::uo) is det.

monotonic(!IO) :-
    time.monotonic_nanoseconds(N0, !IO),
    readings(1000, N0, InOrder, !IO),
    spin(10000000, 0, S),
    time.monotonic_nanoseconds(N1, !IO),
    Monotonic = ( if InOrder = 1, N1 > N0, S \= 1 then "yes" else "no" ),
    io.write_string("monotonic: " ++ Monotonic ++ "\n", !IO).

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
