% An argument of a declaration written Type : Mode, for Type :: Mode. As a
% type it is ':'(Type, Mode), so a declaration whose arguments are all
% written so has no modes. With no type ':'/2 visible, each colon is
% reported once, at the colon, as the slip it likely is, rather than as the
% undefined types ':'/2 and Mode and a predicate without a mode declaration,
% as mmc reports it. The type left of the colon is still resolved. With a
% type ':'/2 defined (Inputs/colon_type.m), the same form is that type, and
% no error.
%
% RUN: not merkc -fc1 -emit-merk %s -o /dev/null 2>&1 \
% RUN:   | FileCheck %s --implicit-check-not=error:
% RUN: merkc -fc1 -emit-merk %S/Inputs/colon_type.m -o /dev/null 2>&1 \
% RUN:   | FileCheck %s --check-prefix=DEFINED --allow-empty
% DEFINED-NOT: {{.}}

:- module colon_for_modes.
:- interface.
:- import_module int.
:- pred double(int:in, int:out) is det.
% CHECK: colon-for-modes.m:[[@LINE-1]]:19: error: undefined type ':'/2: an argument's type and its mode are separated by '::', not ':'
% CHECK: colon-for-modes.m:[[@LINE-2]]:27: error: undefined type ':'/2: an argument's type and its mode are separated by '::', not ':'
:- func triple(int:in) = (int:out) is det.
% CHECK: colon-for-modes.m:[[@LINE-1]]:19: error: undefined type ':'/2: an argument's type and its mode are separated by '::', not ':'
% CHECK: colon-for-modes.m:[[@LINE-2]]:30: error: undefined type ':'/2: an argument's type and its mode are separated by '::', not ':'
:- pred misspelt(itn:in) is det.
% CHECK: colon-for-modes.m:[[@LINE-1]]:18: error: undefined type itn/0
% CHECK: colon-for-modes.m:[[@LINE-2]]:21: error: undefined type ':'/2: an argument's type and its mode are separated by '::', not ':'
:- implementation.
double(X, 2 * X).
triple(X) = 3 * X.
misspelt(_).
