% The extensions' operators do and receive are operators only in a clause
% body, and there do only between operands and receive only before '['
% (design document, "Loops" and "Processes and mailboxes"), so a Mercury
% program that has them as names reads as Mercury reads it, with the
% extensions on, as by default, or off: as constructors, in a type and in
% clause heads, as arguments and operands in a body, and as the name of a
% module, imported and in qualified names. OUTPUT is mmc's.
%
% RUN: merkc -O0 -I %S/Inputs %s %S/Inputs/receive.m -o %t0
% RUN: %t0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -O2 -I %S/Inputs %s %S/Inputs/receive.m -o %t2
% RUN: %t2 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fmmc-compatible -I %S/Inputs %s %S/Inputs/receive.m -o %t3
% RUN: %t3 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
%
% OUTPUT:1 3 6
% OUTPUT-NEXT:do
% OUTPUT-NOT:{{.}}

:- module extension_names.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module int, list, receive, string.

:- type step ---> do(int) ; receive(int).

:- func value(step) = int.
value(do(N)) = N.
value(receive(N)) = N * 3.

main(!IO) :-
    X = do,
    Y = receive.receive,
    Steps = [do(1), receive(1)],
    Sum = list.foldl(func(S, A) = A + value(S), Steps, 0) + receive.code(X)
        + code(Y) - 2,
    io.format("%d %d %d\n", [i(code(X)), i(code(Y)), i(Sum)], !IO),
    io.write(X, !IO),
    io.nl(!IO).
