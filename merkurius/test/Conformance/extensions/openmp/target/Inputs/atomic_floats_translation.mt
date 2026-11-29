% The translation of run-atomic-floats.mt's loops, without their
% directives, a template as the test is: each atomic update is the update,
% and each capture the value read before or after it.
:- module atomic_floats_translation.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module array, @TM@, int, list.

:- pred bins(int::in, int::in, array(@T@)::array_di, array(@T@)::array_uo)
    is det.
bins(I, N, !B) :-
    ( if I >= N then
        true
    else
        K = I mod 3,
        !B ^ elem(K) := 1.0@S@ + !.B ^ elem(K),
        ( if I < 12 then
            !B ^ elem(3) := !.B ^ elem(3) * 2.0@S@
        else
            true
        ),
        ( if I mod 3 = 0 then
            !B ^ elem(4) := !.B ^ elem(4) - 1.0@S@
        else
            true
        ),
        bins(I + 1, N, !B)
    ).

:- pred places(int::in, int::in, array(@T@)::array_di,
    array(@T@)::array_uo, array(int)::array_di, array(int)::array_uo,
    array(int)::array_di, array(int)::array_uo) is det.
places(I, N, !C, !Odds, !Evens) :-
    ( if I >= N then
        true
    else
        ( if I mod 2 = 1 then
            Old = !.C ^ elem(0),
            !C ^ elem(0) := Old + 1.0@S@,
            !Odds ^ elem(@T@.truncate_to_int(Old)) := I
        else
            !C ^ elem(1) := !.C ^ elem(1) + 1.0@S@,
            New = !.C ^ elem(1),
            !Evens ^ elem(@T@.truncate_to_int(New) - 1) := I
        ),
        places(I + 1, N, !C, !Odds, !Evens)
    ).

main(!IO) :-
    bins(0, 600, array.init(5, 0.0@S@) ^ elem(3) := 1.0@S@, B),
    io.write(B, !IO), io.nl(!IO),
    N = 200,
    places(0, N, array.init(2, 0.0@S@), C, array.init(N / 2, -1), Odds,
        array.init(N / 2, -1), Evens),
    io.write(C, !IO), io.nl(!IO),
    io.write_int(list.foldl(int.plus, array.to_list(Odds), 0), !IO),
    io.nl(!IO),
    io.write_int(list.foldl(int.plus, array.to_list(Evens), 0), !IO),
    io.nl(!IO).
