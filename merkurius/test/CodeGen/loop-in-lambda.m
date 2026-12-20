% A loop in a lambda that a function clause returns, a clause whose only
% ':-' is the lambda's: the extensions' operators are read in every clause.
% mmc has no loops, so the output is written by hand.
%
% RUN: merkc -O0 %s -o %t0
% RUN: %t0 | FileCheck %s --match-full-lines --strict-whitespace
% RUN: merkc -O2 %s -o %t2
% RUN: %t2 | FileCheck %s --match-full-lines --strict-whitespace
%
% CHECK:10
% CHECK-NOT:{{.}}

:- module loop_in_lambda.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module int.

:- func summer(int) = (pred(int)).
:- mode summer(in) = out(pred(out) is det).
summer(N) = (pred(X::out) is det :-
    ( for(I, 1, N), fromto(0, A0, A1, X) do A1 = A0 + I )).

main(!IO) :-
    P = summer(4),
    P(S),
    io.write_int(S, !IO),
    io.nl(!IO).
