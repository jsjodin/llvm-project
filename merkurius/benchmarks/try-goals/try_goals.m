% What a try goal costs: N try goals in a loop, for each kind that code
% generation makes merk.try (det, semidet, io), and for a det goal that
% throws in every 1000th iteration. Each goal calls a procedure that is not
% inlined, so what is measured is the try around it.
%
%   try_goals N R
%
% Each loop runs R times; the best of the R is printed, in nanoseconds a
% try goal, with a checksum.

:- module try_goals.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is cc_multi.
:- implementation.
:- import_module exception, float, int, list, string, time.

:- pred split(int::in, int::out, int::out) is det.
:- pragma no_inline(split/3).
split(X, X // 2, X mod 2).

:- pred positive_half(int::in, int::out) is semidet.
:- pragma no_inline(positive_half/2).
positive_half(X, X // 2) :- X mod 3 \= 0.

:- pred checked(int::in, int::out) is det.
:- pragma no_inline(checked/2).
checked(X, Y) :-
    ( if X mod 1000 = 0 then throw(X) else Y = X + 1 ).

:- pred bump(int::in, int::out, io::di, io::uo) is det.
:- pragma no_inline(bump/4).
bump(X, X + 3, !IO).

:- pred det_loop(int::in, int::in, int::in, int::out) is cc_multi.
det_loop(I, N, !S) :-
    ( if I >= N then
        true
    else
        ( try [] split(I, H, R)
        then !:S = !.S + H + R
        catch_any _ -> !:S = !.S - 1
        ),
        det_loop(I + 1, N, !S)
    ).

:- pred semidet_loop(int::in, int::in, int::in, int::out) is cc_multi.
semidet_loop(I, N, !S) :-
    ( if I >= N then
        true
    else
        ( try [] positive_half(I, H)
        then !:S = !.S + H
        else !:S = !.S + 1
        catch_any _ -> !:S = !.S - 1
        ),
        semidet_loop(I + 1, N, !S)
    ).

:- pred throw_loop(int::in, int::in, int::in, int::out) is cc_multi.
throw_loop(I, N, !S) :-
    ( if I >= N then
        true
    else
        ( try [] checked(I, Y)
        then !:S = !.S + Y
        catch X -> !:S = !.S - X
        ),
        throw_loop(I + 1, N, !S)
    ).

:- pred io_loop(int::in, int::in, int::in, int::out, io::di, io::uo)
    is cc_multi.
io_loop(I, N, !S, !IO) :-
    ( if I >= N then
        true
    else
        ( try [io(!IO)] bump(I, Y, !IO)
        then !:S = !.S + Y
        catch_any _ -> !:S = !.S - 1
        ),
        io_loop(I + 1, N, !S, !IO)
    ).

:- type kind ---> det_kind ; semidet_kind ; throw_kind ; io_kind.

:- pred run(kind::in, int::in, int::out, io::di, io::uo) is cc_multi.
run(det_kind, N, S, !IO) :- det_loop(0, N, 0, S).
run(semidet_kind, N, S, !IO) :- semidet_loop(0, N, 0, S).
run(throw_kind, N, S, !IO) :- throw_loop(0, N, 0, S).
run(io_kind, N, S, !IO) :- io_loop(0, N, 0, S, !IO).

:- pred time_kind(string::in, kind::in, int::in, int::in, io::di, io::uo)
    is cc_multi.
time_kind(Name, Kind, N, R, !IO) :-
    best(Kind, N, R, max_int, Best, 0, Check, !IO),
    io.format("%-8s %6.2f ns/try  check %d\n",
        [s(Name), f(float(Best) / float(N)), i(Check)], !IO).

:- pred best(kind::in, int::in, int::in, int::in, int::out, int::in, int::out,
    io::di, io::uo) is cc_multi.
best(Kind, N, R, !Best, !Check, !IO) :-
    ( if R =< 0 then
        true
    else
        time.monotonic_nanoseconds(T0, !IO),
        run(Kind, N, S, !IO),
        time.monotonic_nanoseconds(T1, !IO),
        !:Best = int.min(!.Best, T1 - T0),
        !:Check = S,
        best(Kind, N, R - 1, !Best, !Check, !IO)
    ).

main(!IO) :-
    io.command_line_arguments(Args, !IO),
    ( if Args = [NS, RS], string.to_int(NS, N0), string.to_int(RS, R0) then
        N = N0, R = R0
    else
        N = 10000000, R = 10
    ),
    time_kind("det", det_kind, N, R, !IO),
    time_kind("semidet", semidet_kind, N, R, !IO),
    time_kind("io", io_kind, N, R, !IO),
    time_kind("throw", throw_kind, N, R, !IO).
