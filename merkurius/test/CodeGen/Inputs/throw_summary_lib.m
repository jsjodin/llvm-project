% The module that throw-summaries.test's main imports: one procedure that
% cannot throw, one that can, and one that can only by a call of another
% module's procedure, the library's.
:- module throw_summary_lib.
:- interface.
:- import_module list.
:- pred double(int::in, int::out) is det.
:- pred checked(int::in, int::out) is det.
:- pred count(list(int)::in, int::out) is det.
:- implementation.
:- import_module exception, int.
double(X, X + X).
checked(X, Y) :-
    ( if X < 0 then throw("negative") else Y = X ).
count(L, list.length(L)).
