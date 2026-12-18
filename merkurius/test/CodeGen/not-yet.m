% Code generation reports the first construct of each procedure that it
% does not handle yet, and fails.
%
% RUN: not merkc -fc1 -emit-merk %s 2>&1 | FileCheck %s --implicit-check-not=error:

:- module not_yet.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module array, int, list.

main(!IO).

:- typeclass size(T) where [ func size(T) = int ].
:- instance size(int) where [ size(X) = X ].
:- func sizes(list(int)) = list(func(int) = int).
sizes(L) = [size | map_size(L)].
% CHECK: not-yet.m:[[@LINE-1]]:13: error: not yet implemented: code generation for closures of methods
:- func map_size(list(int)) = list(func(int) = int).
map_size(_) = [].

:- some [T] pred r(T::out) is det.
% CHECK: not-yet.m:[[@LINE-1]]:18: error: not yet implemented: code generation for foreign_procs with existential types
:- pragma foreign_proc("C", r(X::out), [will_not_call_merkurius, promise_pure], "X = 0;").

:- func w(int) = int.
w(X) = pow(X, 3).
% CHECK: not-yet.m:[[@LINE-1]]:8: error: not yet implemented: code generation for calls of int.pow/2

% Of array, fetch_items is not compiled yet.
:- func total(array(int)) = int.
total(A) = list.foldl((func(X, S) = X + S), array.fetch_items(A, 0, 1), 0).
% CHECK: not-yet.m:[[@LINE-1]]:45: error: not yet implemented: code generation for calls of array.fetch_items/3

% Partially instantiated data: fill's argument has a free head, which fill
% binds, so the call passes a cell that the caller has not made.
:- pred partial(list(int)::out) is det.
partial(L) :-
    L = [_ | _],
    fill(L),
% CHECK: not-yet.m:[[@LINE-1]]:5: error: not yet implemented: code generation for calls of partially instantiated arguments
    L = [_].
:- pred fill(list(int)::(unique([free | free]) >> unique([unique(1) | free])))
    is det.
fill([1 | _]).
% CHECK: not-yet.m:[[@LINE-1]]:6: error: not yet implemented: code generation for this unification
