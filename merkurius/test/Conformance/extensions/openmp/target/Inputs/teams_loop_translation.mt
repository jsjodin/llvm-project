% The translation of run-teams-loop.mt's loops, without their directives,
% a template as the test is.
:- module teams_loop_translation.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module array, @TM@, int.

:- pred stats_loop(int::in, int::in, int::in, int::out, int::in, int::out,
    int::in, int::out) is det.
stats_loop(I, N, S0, Sum, L0, Lo, H0, Hi) :-
    ( if I > N then
        Sum = S0, Lo = L0, Hi = H0
    else
        V = (I * 37) mod 101 - 50,
        stats_loop(I + 1, N, S0 + V, Sum, int.min(L0, V), Lo,
            int.max(H0, V), Hi)
    ).

:- pred sum_loop(int::in, int::in, array(@T@)::array_ui, @T@::in,
    @T@::out) is det.
sum_loop(I, Hi, A, S0, Sum) :-
    ( if I > Hi then
        Sum = S0
    else
        sum_loop(I + 1, Hi, A, S0 + A ^ elem(I), Sum)
    ).

:- pred divide_loop(int::in, int::in, @T@::in, array(@T@)::array_di,
    array(@T@)::array_uo) is det.
divide_loop(I, Hi, Sum, !A) :-
    ( if I > Hi then
        true
    else
        !A ^ elem(I) := !.A ^ elem(I) / Sum,
        divide_loop(I + 1, Hi, Sum, !A)
    ).

main(!IO) :-
    stats_loop(1, 100000, 0, Sum, max_int, Lo, min_int, Hi),
    io.write({Sum, Lo, Hi}, !IO), io.nl(!IO),
    N = ( if @T@.mantissa_digits > 11 then 4096 else 64 ),
    array.init(N, 0.5@S@, A0),
    sum_loop(0, N - 1, A0, 0.0@S@, S),
    divide_loop(0, N - 1, S, A0, A),
    io.write_@T@(A ^ elem(0) * @FROM_INT@(N), !IO), io.nl(!IO),
    io.write_@T@(A ^ elem(N - 1) * @FROM_INT@(N), !IO), io.nl(!IO).
