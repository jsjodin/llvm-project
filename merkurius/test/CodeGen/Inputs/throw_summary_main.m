:- module throw_summary_main.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is cc_multi.
:- implementation.
:- import_module exception, list, string, throw_summary_lib.

:- pred safe(int::in, int::out) is cc_multi.
:- pragma no_inline(safe/2).
safe(X, Y) :-
    ( try [] double(X, Y0)
    then Y = Y0
    catch_any _ -> Y = -1
    ).

:- pred counted(list(int)::in, int::out) is cc_multi.
:- pragma no_inline(counted/2).
counted(L, N) :-
    ( try [] count(L, N0)
    then N = N0
    catch_any _ -> N = -1
    ).

:- pred guarded(int::in, string::out) is cc_multi.
:- pragma no_inline(guarded/2).
guarded(X, S) :-
    ( try [] checked(X, Y)
    then S = string.int_to_string(Y)
    catch E -> S = E
    ).

main(!IO) :-
    safe(2, A), counted([1, 2, 3], B), guarded(5, C), guarded(-5, D),
    io.format("%d %d %s %s\n", [i(A), i(B), s(C), s(D)], !IO).
