% Errors of open types (design document, "Open terms as built"): closed(T) may
% not hold an open type, at any depth; a clause that fails both with and without
% the open twins reports the second pass's errors when they come later in
% the clause, as the twins removed the first pass's first error, or when it has
% none, as an undefined predicate failed it, which is reported already; a
% term that may be open or not names its types once, with a type
% qualification that chooses one; and the library module open needs
% -fopen-types.
%
% RUN: not merkc -fc1 -fopen-types -fdebug-dump-types %s 2>&1 | FileCheck --implicit-check-not=error: --implicit-check-not=because: %s
% RUN: not merkc -fc1 -fdebug-dump-types %s 2>&1 | FileCheck --check-prefix=FLAG %s

:- module open_errors.
:- interface.
:- import_module open, list.
% FLAG: [[@LINE-1]]:18: error: the module open, of open types, needs -fopen-types
:- type bad ---> bad(closed(open(int))).
% CHECK: [[@LINE-1]]:22: error: closed(T) holds a ground value, so its argument may not have an open type in it
:- type bad2 ---> bad2(closed(list(open(int)))).
% CHECK: [[@LINE-1]]:24: error: closed(T) holds a ground value, so its argument may not have an open type in it
:- pred r(open(list(int))::oa, int::out) is det.
:- pred u(open(list(int))::oa) is det.
:- pred v(open(int)::oa, open(int)::oa) is det.
:- implementation.
r(X, Y) :- X = [Y], Y = "a".
% CHECK: [[@LINE-1]]:25: error: type error in unification of variable Y and `"a"': variable Y has type int, but `"a"' has type string
u(X) :- X = [1 | _], nowhere(X).
% CHECK: [[@LINE-1]]:22: error: undefined predicate nowhere/1

    % [X, Y] is an open list of ints or of open ints; each of its cells is a
    % unification, and the term is named once.
:- pred show(open(T)::ia) is det.
show(_).
v(X, Y) :- show([X, Y]).
% CHECK: [[@LINE-1]]:1: error: ambiguous overloading causes type ambiguity
% CHECK: [[@LINE-2]]:17: because: [X, Y] may have type open.open(list.list(int)) or open.open(list.list(open.open(int))); a type qualification chooses one, such as [X, Y] : open.open(list.list(int))
