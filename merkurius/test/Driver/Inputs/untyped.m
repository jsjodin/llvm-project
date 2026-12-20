% A predicate without a type declaration, which mmc reports.
:- module untyped.
:- interface.
:- pred p(int::out) is det.
:- implementation.
p(X) :- q(X).
q(1).
