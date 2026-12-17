% A clause of an undeclared predicate whose name is a near miss of one that
% is declared and has no clauses, of the same kind and arity, is most likely
% a misspelling: a warning says so at the clause, where it is seen even when
% the undeclared one's inferred type gives type errors at its calls, before
% the declared one's "has no clauses". Names further apart, of another arity,
% or of a declared one with clauses, give no warning.
%
% RUN: not merkc -fc1 -fdebug-dump-determinism %s 2>&1 >/dev/null \
% RUN:   | FileCheck %s --implicit-check-not=warning: --implicit-check-not=error:

:- module misspelled.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module int.

:- pred incr(int::in, int::out) is det.
% CHECK: [[@LINE-1]]:9: error: pred misspelled.incr/2 has no clauses
incrr(X, Y) :- Y = X + 1.
% CHECK: [[@LINE-1]]:1: warning: predicate incrr/2 has clauses but no declaration, and predicate incr/2 is declared but has no clauses; is one of the names misspelled?

    % Another arity: no warning.
incr(X) :- X > 0.

    % Far from every declared name: inferred, as usual.
helper(X, Y) :- Y = X * 2.

main(!IO) :-
    incrr(1, A),
    helper(A, B),
    ( if incr(B) then io.write_int(B, !IO) else true ),
    io.nl(!IO).
