% A determinism error that a loop causes names the loop by its line, and
% what in it fails or succeeds too often, never the loop's predicates, their
% inferred modes or the translation's variables (design document, "Loops",
% Errors). A count whose Hi, or a fromto whose Last, is bound before the
% loop is its iterator's test at the loop's end. An error at a goal in a
% loop names the loop and the clause, as mode errors there do.
%
% RUN: not merkc -fc1 -fdo-loops -emit-merk %s -o /dev/null 2>&1 \
% RUN:   | FileCheck --implicit-check-not=error: --implicit-check-not=because: %s

:- module determinism_errors.
:- interface.
:- import_module list.
:- pred bound_count(int::in, int::out) is det.
:- pred bound_last(int::in, int::out) is det.
:- pred body_test(list(int)::in, int::in, int::out) is det.
:- pred body_choice(int::in, int::out) is det.
:- pred nested(int::in, int::out) is det.
:- pred committed(int::out) is multi.
:- implementation.
:- import_module int.

:- pred pick(int::out) is cc_multi.
pick(1).
pick(2).

% CHECK: determinism-errors.m:14:9: error: the determinism declaration of bound_count(in, out) is not satisfied: it is declared det, but inferred semidet
% CHECK: determinism-errors.m:[[@LINE+3]]:7: because: the loop at line [[@LINE+3]] can fail
% CHECK: determinism-errors.m:[[@LINE+2]]:7: because: in the loop at line [[@LINE+2]]: count(I, 1, Hi) can fail: Hi is bound before the loop, so the loop fails unless the count ends at Hi
bound_count(Hi, R) :-
    ( count(I, 1, Hi), for(J, 1, 3), fromto(0, S0, S1, R) do
        S1 = S0 + I * J
    ).

% CHECK: determinism-errors.m:15:9: error: the determinism declaration of bound_last(in, out) is not satisfied: it is declared det, but inferred semidet
% CHECK: determinism-errors.m:[[@LINE+4]]:7: because: the loop at line [[@LINE+4]] can fail
% CHECK: determinism-errors.m:[[@LINE+3]]:21: because: in the loop at line [[@LINE+3]]: fromto(0, S0, S1, R) can fail: R is bound before the loop, so the loop fails unless its last value is R
bound_last(N, R) :-
    R = 6,
    ( for(I, 1, N), fromto(0, S0, S1, R) do
        S1 = S0 + I
    ).

% Not "in the case [|]/2 of the switch on HeadVar__1": that switch is the
% loop's own, between its end and its next iteration.
% CHECK: determinism-errors.m:16:9: error: the determinism declaration of body_test(in, in, out) is not satisfied: it is declared det, but inferred semidet
% CHECK: determinism-errors.m:[[@LINE+3]]:7: because: the loop at line [[@LINE+3]] can fail
% CHECK: determinism-errors.m:[[@LINE+3]]:9: because: in the loop at line [[@LINE+2]]: the call to >(in, in) can fail
body_test(Xs, Lo, R) :-
    ( foreach(X, Xs), fromto(0, S0, S1, R) do
        X > Lo,
        S1 = S0 + X
    ).

% CHECK: determinism-errors.m:17:9: error: the determinism declaration of body_choice(in, out) is not satisfied: it is declared det, but inferred multi
% CHECK: determinism-errors.m:[[@LINE+3]]:7: because: the loop at line [[@LINE+3]] can succeed more than once
% CHECK: determinism-errors.m:[[@LINE+3]]:11: because: in the loop at line [[@LINE+2]]: the disjunction has more than one disjunct with solutions
body_choice(N, R) :-
    ( for(I, 1, N), fromto(0, S0, S1, R) do
        ( S1 = S0 + I
        ; S1 = S0 - I
        )
    ).

% CHECK: determinism-errors.m:18:9: error: the determinism declaration of nested(in, out) is not satisfied: it is declared det, but inferred semidet
% CHECK: determinism-errors.m:[[@LINE+5]]:7: because: the loop at line [[@LINE+5]] can fail
% CHECK: determinism-errors.m:[[@LINE+5]]:11: because: in the loop at line [[@LINE+4]]: the loop at line [[@LINE+5]] can fail
% CHECK: determinism-errors.m:[[@LINE+5]]:13: because: in the loop at line [[@LINE+3]]: in the loop at line [[@LINE+4]]: the call to <(in, in) can fail
% The inner loop's Last, S1, is free, so only its body's test can fail.
nested(N, R) :-
    ( for(I, 1, N), fromto(0, S0, S1, R) do
        ( for(J, 1, I), fromto(S0, T0, T1, S1) do
            J < 3,
            T1 = T0 + J
        )
    ).

% CHECK: determinism-errors.m:[[@LINE+3]]:9: error: in the clause for committed(out): in the loop at line [[@LINE+2]]: the call to pick(out) with determinism cc_multi is in a context that requires all solutions
committed(R) :-
    ( for(I, 1, 3), fromto(0, S0, S1, R) do
        pick(X),
        S1 = S0 + X + I
    ).
