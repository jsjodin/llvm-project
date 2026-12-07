% What catching in each iteration of a host parallel loop costs (design
% document, Loops, "Exceptions"). Two loops, each twice: with float '/',
% which may throw, so each iteration catches through merk_try_iteration,
% and with float.unchecked_quotient, which cannot, so the body is called
% directly. iteration_catch.c is the same loops in C with OpenMP.
%
%   iteration_catch N R
%
% Each loop runs R times over N iterations; the best time of the R is
% printed, in nanoseconds an iteration, with a checksum.

:- module iteration_catch.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module array, float, int, list, string, time.

    % pi by the midpoint rule, a reduction: compute bound.
:- func pi_checked(int) = float.
pi_checked(N) = Step * Sum :-
    Step = 1.0 / float(N),
    %$omp parallel do reduction(+)
    ( for(I, 0, N - 1), fromto(0.0, S0, S1, Sum) do
        X = (float(I) + 0.5) * Step,
        S1 = S0 + 4.0 / (1.0 + X * X)
    ).

:- func pi_unchecked(int) = float.
pi_unchecked(N) = Step * Sum :-
    Step = 1.0 / float(N),
    %$omp parallel do reduction(+)
    ( for(I, 0, N - 1), fromto(0.0, S0, S1, Sum) do
        X = (float(I) + 0.5) * Step,
        S1 = S0 + float.unchecked_quotient(4.0, 1.0 + X * X)
    ).

    % A[I] := X[I] / (Y[I] + 1.0): memory bound, vectorizable.
:- pred map_checked(array(float)::in, array(float)::in,
    array(float)::array_di, array(float)::array_uo) is det.
map_checked(X, Y, !A) :-
    N = array.size(!.A),
    %$omp parallel do
    ( for(I, 0, N - 1) do
        !A ^ unsafe_elem(I) :=
            X ^ unsafe_elem(I) / (Y ^ unsafe_elem(I) + 1.0)
    ).

:- pred map_unchecked(array(float)::in, array(float)::in,
    array(float)::array_di, array(float)::array_uo) is det.
map_unchecked(X, Y, !A) :-
    N = array.size(!.A),
    %$omp parallel do
    ( for(I, 0, N - 1) do
        !A ^ unsafe_elem(I) := float.unchecked_quotient(
            X ^ unsafe_elem(I), Y ^ unsafe_elem(I) + 1.0)
    ).

:- pred now(int::out, io::di, io::uo) is det.
now(T, !IO) :- time.monotonic_nanoseconds(T, !IO).

:- pred report(string::in, int::in, int::in, float::in, io::di, io::uo)
    is det.
report(Name, N, Best, Check, !IO) :-
    io.format("%-14s %8.3f ns/iteration  checksum %.12g\n",
        [s(Name), f(float(Best) / float(N)), f(Check)], !IO).

:- pred time_pi(string::in, (func(int) = float)::in, int::in, int::in,
    io::di, io::uo) is det.
time_pi(Name, F, N, R, !IO) :-
    time_pi_loop(F, N, R, max_int, Best, 0.0, Check, !IO),
    report(Name, N, Best, Check, !IO).

:- pred time_pi_loop((func(int) = float)::in, int::in, int::in,
    int::in, int::out, float::in, float::out, io::di, io::uo) is det.
time_pi_loop(F, N, R, !Best, !Check, !IO) :-
    ( if R =< 0 then
        true
    else
        now(T0, !IO),
        P = F(N),
        now(T1, !IO),
        !:Best = int.min(!.Best, T1 - T0),
        !:Check = P,
        time_pi_loop(F, N, R - 1, !Best, !Check, !IO)
    ).

:- pred time_map(string::in,
    pred(array(float), array(float), array(float), array(float))::in(
        pred(in, in, array_di, array_uo) is det),
    array(float)::in, array(float)::in, int::in, io::di, io::uo) is det.
time_map(Name, P, X, Y, R, !IO) :-
    array.init(array.size(X), 0.0, A0),
    time_map_loop(P, X, Y, R, max_int, Best, A0, A, !IO),
    Check = array.foldl((func(E, S) = E + S), A, 0.0),
    report(Name, array.size(X), Best, Check, !IO).

:- pred time_map_loop(
    pred(array(float), array(float), array(float), array(float))::in(
        pred(in, in, array_di, array_uo) is det),
    array(float)::in, array(float)::in, int::in, int::in, int::out,
    array(float)::array_di, array(float)::array_uo, io::di, io::uo) is det.
time_map_loop(P, X, Y, R, !Best, !A, !IO) :-
    ( if R =< 0 then
        true
    else
        now(T0, !IO),
        P(X, Y, !A),
        now(T1, !IO),
        !:Best = int.min(!.Best, T1 - T0),
        time_map_loop(P, X, Y, R - 1, !Best, !A, !IO)
    ).

main(!IO) :-
    io.command_line_arguments(Args, !IO),
    ( if Args = [NS, RS], string.to_int(NS, N0), string.to_int(RS, R0) then
        N = N0, R = R0
    else
        N = 50000000, R = 10
    ),
    time_pi("pi checked", pi_checked, N, R, !IO),
    time_pi("pi unchecked", pi_unchecked, N, R, !IO),
    M = N / 5,
    X = array.generate(M, (func(I) = float(I mod 1000))),
    Y = array.generate(M, (func(I) = float(I mod 7))),
    time_map("map checked", map_checked, X, Y, R, !IO),
    time_map("map unchecked", map_unchecked, X, Y, R, !IO).
