% MANUAL: Semantics
% The strict sequential semantics runs a conjunction left to right, after
% its minimal reordering, also where a call's result goes into a cell that
% the procedure returns, whose call last call modulo constructor could make
% the last one. A test after such a call runs after it: each procedure
% below calls itself, then tests its list's head, and the element 99 throws
% in check before any test of it. Over [1, 1, 5, 99], the test of 5 fails,
% but only after the calls that follow it have thrown.
%
% The tests are in each form code generation gives them: a switch that can
% fail, a guard, a negation, an if-then-else whose else part fails, and a
% switch on an enumeration. The output is mmc 22.01's with
% --strict-sequential.
%
% RUN: merkc -O0 %s -o %t0
% RUN: %t0 2>&1 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -O2 %s -o %t2
% RUN: %t2 2>&1 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% OUTPUT:switch [1, 1, 2]: [10, 10, 20]
% OUTPUT-NEXT:switch [1, 1, 5, 99]: "check 99"
% OUTPUT-NEXT:guard [1, 1, 2]: [10, 10, 20]
% OUTPUT-NEXT:guard [1, 1, 0, 99]: "check 99"
% OUTPUT-NEXT:negation [1, 1, 2]: [10, 10, 20]
% OUTPUT-NEXT:negation [1, 1, 0, 99]: "check 99"
% OUTPUT-NEXT:if-then-else [1, 1, 2]: [10, 10, 20]
% OUTPUT-NEXT:if-then-else [1, 1, 0, 99]: "check 99"
% OUTPUT-NEXT:enumeration [red, red, green]: [10, 10, 20]
% OUTPUT-NEXT:enumeration [red, red, blue, last]: "check last"
% OUTPUT-NEXT:fails [1, 1, 5]: failed
% OUTPUT-NOT:{{.}}

:- module run_tests_after_calls.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is cc_multi.
:- implementation.
:- import_module exception, int, list, string, univ.

:- type colour
    --->    red
    ;       green
    ;       blue
    ;       last.

% Throws for 99, but is det: no pass may treat a call of it as erroneous.
:- func check(int) = int.
check(X) = ( if X = 99 then throw("check 99") else X * 10 ).

:- func colour_check(colour) = int.
colour_check(C) = ( if C = last then throw("check last") else number(C) ).

:- func number(colour) = int.
number(red) = 10.
number(green) = 20.
number(blue) = 30.
number(last) = 40.

:- pred by_switch(list(int)::in, list(int)::out) is semidet.
by_switch([], []).
by_switch([H | T], [H2 | T2]) :-
    H2 = check(H),
    by_switch(T, T2),
    ( H = 1
    ; H = 2
    ).

:- pred by_guard(list(int)::in, list(int)::out) is semidet.
by_guard([], []).
by_guard([H | T], [H2 | T2]) :-
    H2 = check(H),
    by_guard(T, T2),
    H > 0.

:- pred by_negation(list(int)::in, list(int)::out) is semidet.
by_negation([], []).
by_negation([H | T], [H2 | T2]) :-
    H2 = check(H),
    by_negation(T, T2),
    not H = 0.

:- pred by_ite(list(int)::in, list(int)::out) is semidet.
by_ite([], []).
by_ite([H | T], [H2 | T2]) :-
    H2 = check(H),
    by_ite(T, T2),
    ( if H > 0 then true else fail ).

:- pred by_enum(list(colour)::in, list(int)::out) is semidet.
by_enum([], []).
by_enum([H | T], [H2 | T2]) :-
    H2 = colour_check(H),
    by_enum(T, T2),
    ( H = red
    ; H = green
    ).

:- pred show(string::in, exception_result(list(int))::in, io::di, io::uo)
    is det.
show(Name, succeeded(R), !IO) :-
    io.write_string(Name ++ ": ", !IO), io.write(R, !IO), io.nl(!IO).
show(Name, failed, !IO) :-
    io.write_string(Name ++ ": failed\n", !IO).
show(Name, exception(E), !IO) :-
    io.write_string(Name ++ ": ", !IO), io.write(univ_value(E), !IO),
    io.nl(!IO).

main(!IO) :-
    Pass = [1, 1, 2],
    Zero = [1, 1, 0, 99],
    try((pred(R::out) is semidet :- by_switch(Pass, R)), S1),
    show("switch [1, 1, 2]", S1, !IO),
    try((pred(R::out) is semidet :- by_switch([1, 1, 5, 99], R)), S2),
    show("switch [1, 1, 5, 99]", S2, !IO),
    try((pred(R::out) is semidet :- by_guard(Pass, R)), G1),
    show("guard [1, 1, 2]", G1, !IO),
    try((pred(R::out) is semidet :- by_guard(Zero, R)), G2),
    show("guard [1, 1, 0, 99]", G2, !IO),
    try((pred(R::out) is semidet :- by_negation(Pass, R)), N1),
    show("negation [1, 1, 2]", N1, !IO),
    try((pred(R::out) is semidet :- by_negation(Zero, R)), N2),
    show("negation [1, 1, 0, 99]", N2, !IO),
    try((pred(R::out) is semidet :- by_ite(Pass, R)), I1),
    show("if-then-else [1, 1, 2]", I1, !IO),
    try((pred(R::out) is semidet :- by_ite(Zero, R)), I2),
    show("if-then-else [1, 1, 0, 99]", I2, !IO),
    try((pred(R::out) is semidet :- by_enum([red, red, green], R)), E1),
    show("enumeration [red, red, green]", E1, !IO),
    try((pred(R::out) is semidet :- by_enum([red, red, blue, last], R)), E2),
    show("enumeration [red, red, blue, last]", E2, !IO),
    try((pred(R::out) is semidet :- by_switch([1, 1, 5], R)), F),
    show("fails [1, 1, 5]", F, !IO).
