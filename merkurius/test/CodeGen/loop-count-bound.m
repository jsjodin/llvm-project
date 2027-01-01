% A loop whose only iterator that could end it is a count with its Hi bound
% before the loop: count never ends a loop, so the loop is the disjunction
% of its end, where Hi is tested against the count, and its next
% iteration, and is nondet. The test is a call of int.- in an implied mode
% on a Hi that is mostly_unique, which uniqueness checking took for an
% error (Semantics/uniqueness/implied.m).
%
% mmc has no loops: the output is that of mmc 22.01 on the translation
% written by hand, a predicate of (I, Hi, S0, S) that is
% ( Hi = I - 1, S = S0 ; loop(I + 1, Hi, S0 + I, S) ).
%
% RUN: merkc -O0 %s -o %t0
% RUN: %t0 | FileCheck %s --match-full-lines --strict-whitespace
% RUN: merkc -O2 %s -o %t2
% RUN: %t2 | FileCheck %s --match-full-lines --strict-whitespace
%
% CHECK:45
% CHECK-NOT:{{.}}

:- module loop_count_bound.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is cc_multi.
:- implementation.
:- import_module int.

    % The sum of the counts 0 to 9, the first solution.
:- pred sum_to_nine(int::out) is nondet.
sum_to_nine(S) :-
    ( count(I, 0, 9), fromto(0, S0, S1, S) do
        S1 = S0 + I
    ).

main(!IO) :-
    ( if sum_to_nine(S) then
        io.write_int(S, !IO)
    else
        io.write_string("none", !IO)
    ),
    io.nl(!IO).
