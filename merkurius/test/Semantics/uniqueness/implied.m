% A function's result in an implied mode: X = f(...) with X bound already
% is a call that outputs to a fresh variable, then a test of X against it.
% The test needs no uniqueness, so an X that is mostly_unique, because a
% later disjunct needs it on backtracking, is not an error. mmc accepts
% this module (with a warning that the determinisms could be tighter).
% Before the fix, each of these was "mode error in the result of the call
% to func int.-/2: Hi has inst mostly_unique, but free is expected", and
% with a literal in place of J the clause was accepted.
%
% RUN: merkc -fc1 -fdebug-dump-determinism %s 2>&1 >/dev/null | FileCheck %s --allow-empty --implicit-check-not=error:

:- module implied.
:- interface.
:- pred di_arg(int::in, int::in, int::di) is nondet.
:- pred di_recursive(int::in, int::di) is nondet.
:- pred inferred(int::out) is nondet.
:- implementation.
:- import_module int.

di_arg(I, J, Hi) :-
    ( Hi = I - J
    ; true
    ).

di_recursive(I, Hi) :-
    ( One = 1, Hi = int.'-'(I, One)
    ; di_recursive(I + 1, Hi)
    ).

    % The loop predicate of a count whose Hi is bound before the loop: its
    % modes are inferred unique from the constants the call is given.
inferred(S) :- A = 0, B = 9, C = 0, loop(A, B, C, S).

loop(I, Hi, S0, S) :-
    ( One = 1, Hi = int.'-'(I, One), S = S0
    ; S1 = S0 + I, loop(I + 1, Hi, S1, S)
    ).
