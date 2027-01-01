% A loop that nothing ends is an error at its iterators. Without a for, a
% loop is ( Ends ; Steps, Body, Next, Recurse ), and when Ends cannot fail
% the loop can stop after any iteration: a count never ends a loop, nor
% does a foreach whose list is free or a fromto whose Last is free, which
% Ends binds. The error names the clause and the loops around it, and the
% loop predicate stays erroneous, as a procedure with a mode error does,
% so its callers' determinisms are neither errors nor warnings, through
% inferred predicates too. A count or a fromto whose Hi or Last is bound
% before the loop is a test in Ends, so the loop is multi, not an error;
% so is a foreach over a list bound before it, which Ends switches on.
%
% RUN: not merkc -fc1 -fdo-loops -emit-merk %s -o /dev/null 2>&1 \
% RUN:   | FileCheck --implicit-check-not=error: --implicit-check-not=warning: %s

:- module unending.
:- interface.
:- import_module list.
:- pred count_free(int::out) is det.
:- pred fromto_free(int::out) is det.
:- pred nested(list(int)::in, int::out) is det.
:- pred caller(int::out) is det.
:- pred in_lambda(int::out) is det.
:- pred count_bound(int::out) is multi.
:- pred last_bound(int::in, int::out) is multi.
:- pred with_list(list(int)::in, int::out) is det.
:- implementation.
:- import_module int.

count_free(S) :-
    ( count(I, 0, _), fromto(0, S0, S1, S) do S1 = S0 + I ).
% CHECK: unending.m:[[@LINE-1]]:7: error: in the clause for count_free(out): in the loop at line [[@LINE-1]]: nothing ends the loop, so it could stop after any number of iterations: a count never ends a loop, nor does a foreach whose list is free or a fromto whose Last is free; give it a for, a foreach over a list bound before it, or a fromto whose Last is bound
% CHECK-NEXT: ( count(I, 0, _), fromto(0, S0, S1, S) do S1 = S0 + I ).
% CHECK-NEXT: {{^}}        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^{{$}}

fromto_free(S) :-
    ( fromto(0, S0, S1, S) do S1 = S0 + 1 ).
% CHECK: unending.m:[[@LINE-1]]:7: error: in the clause for fromto_free(out): in the loop at line [[@LINE-1]]: nothing ends the loop

    % The inner loop names the outer one.
nested(Xs, S) :-
    ( foreach(X, Xs), fromto(0, S0, S1, S) do
        ( count(_, 1, _), fromto(X, T0, T1, T) do T1 = T0 + 1 ),
% CHECK: unending.m:[[@LINE-1]]:11: error: in the clause for nested(in, out): in the loop at line [[@LINE-2]]: in the loop at line [[@LINE-1]]: nothing ends the loop
        S1 = S0 + T
    ).

    % Through a predicate whose determinism is inferred.
caller(S) :- inferred(S).
inferred(S) :- ( count(I, 0, _), fromto(0, S0, S1, S) do S1 = S0 + I ).
% CHECK: unending.m:[[@LINE-1]]:18: error: in the clause for inferred(uo): in the loop at line [[@LINE-1]]: nothing ends the loop

in_lambda(S) :-
    P = (pred(R::out) is det :-
        ( count(_, 1, _), fromto(0, R0, R1, R) do R1 = R0 + 1 )),
% CHECK: unending.m:[[@LINE-1]]:11: error: in the clause for in_lambda(out): in the loop at line [[@LINE-1]]: nothing ends the loop
    P(S).

count_bound(S) :-
    ( count(I, 0, 9), fromto(0, S0, S1, S) do S1 = S0 + I ).

last_bound(N, S) :-
    ( fromto(0, I0, I1, N), fromto(0, S0, S1, S) do
        I1 = I0 + 1,
        S1 = S0 + I0
    ).

with_list(Xs, N) :-
    ( foreach(_, Xs), count(_, 1, N) do true ).
