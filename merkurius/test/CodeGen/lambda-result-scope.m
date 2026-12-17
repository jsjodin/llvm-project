% Only a lambda expression's arguments are its own; a variable in its
% result follows the usual rules of implicit quantification (reference
% manual, "Lambda expressions"). So a result that is bound outside the
% lambda expression is that variable, and the body tests it: the lambda
% expression in semi is semidet, and one declared det is an error. The
% output is mmc's for the same program.
%
% RUN: merkc -O0 %s -o %t0 && %t0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -O2 %s -o %t2 && %t2 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: sed -e 's/is semidet :- K/:- K/' %s > %t.m
% RUN: not merkc -fc1 -fdebug-dump-determinism %t.m 2>&1 >/dev/null | FileCheck %s --check-prefix=DET

:- module lambda_result_scope.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module int, list.

    % K is the clause's: H(X) succeeds only where X - 1 is 5.
:- pred semi(int::in) is semidet.
semi(X) :-
    K = 5,
    H = (func(C) = K is semidet :- K = C - 1),
% DET: lambda-result-scope.m.tmp.m:[[@LINE-1]]:10: error: the lambda expression is declared det, but its determinism is inferred to be semidet
    H(X) = _.

main(!IO) :-
    % Results local to their lambda expressions.
    F = (func(A) = B :- B = A + 1),
    G = (func(A) = A * 2),
    io.write_line(list.map(F, [1, 2, 3]) ++ list.map(G, [4]), !IO),
    ( if semi(6) then io.write_string("6 yes\n", !IO)
    else io.write_string("6 no\n", !IO) ),
    ( if semi(9) then io.write_string("9 yes\n", !IO)
    else io.write_string("9 no\n", !IO) ).
% OUTPUT:[2, 3, 4, 8]
% OUTPUT-NEXT:6 yes
% OUTPUT-NEXT:9 no
