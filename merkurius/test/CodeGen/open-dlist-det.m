% Difference lists written out in det code: building a new open term cannot
% fail. Mode analysis makes the hole the variable that no goal constructs,
% so each cell is a construction, not a get_structure, which can fail:
% - through the assignment that a type annotation adds (l1);
% - for a term that is not used again, whose cells would be holes (unused);
% - inside a scope, where a hole aliased to the enclosing conjunction's
%   variable would make that one a hole (scoped);
% - for a pattern on the left, `L1 - L2 = [1 | D] - D`, two constructions of
%   one pair, of which one takes the other apart, so that D is the hole, not
%   L1 or L2 (pattern);
% - for a new output assigned in a then part, whose condition takes a ground
%   element out of an open list: the condition takes it before the output is
%   made a hole, so the assignment stays one (dequeue).
% mmc has no open terms, so the outputs are checked by hand.
%
% RUN: merkc -fopen-types %s -o %t && %t | FileCheck %s --check-prefix=OUTPUT --match-full-lines
% RUN: merkc -fopen-types -O0 %s -o %t.O0 && %t.O0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines
% RUN: env MERK_GC_EVERY_ALLOC=1 %t | FileCheck %s --check-prefix=OUTPUT --match-full-lines

:- module open_dlist_det.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module list, open, pair, require.

:- type dlist(T) == open(pair(list(T), list(T))).

main(!IO) :-
    annotated(!IO),
    unused(!IO),
    scoped(!IO),
    pattern(!IO),
    queue(!IO).

:- pred annotated(io::di, io::uo) is det.
annotated(!IO) :-
    L1 : dlist(int) = [1, 2, 3, 4 | D1] - D1,
    promise_pure ( impure open.write(L1, !IO) ),
    io.nl(!IO).
% OUTPUT: [1, 2, 3, 4 | _0] - _0

    % L1 is not used again.
:- pred unused(io::di, io::uo) is det.
unused(!IO) :-
    _L1 : dlist(int) = [1, 2 | D1] - D1,
    L2 : dlist(int) = [5, 6 | D2] - D2,
    promise_pure ( impure open.write(L2, !IO) ),
    io.nl(!IO).
% OUTPUT-NEXT: [5, 6 | _0] - _0

:- pred scoped(io::di, io::uo) is det.
scoped(!IO) :-
    L = [7, 8 | D] - D,
    promise_pure ( impure open.write(L : dlist(int), !IO) ),
    io.nl(!IO).
% OUTPUT-NEXT: [7, 8 | _0] - _0

    % Appending: L2, the first list's hole, is bound to the second list.
:- pred pattern(io::di, io::uo) is det.
pattern(!IO) :-
    L1 - L2 = ([1, 2 | D1] - D1) : dlist(int),
    M1 - _ = ([3, 4 | D2] - D2) : dlist(int),
    promise_pure (
        ( if L2 = M1 then true else io.write_string("bound\n", !IO) ),
        impure open.write(L1, !IO)
    ),
    io.nl(!IO).
% OUTPUT-NEXT: [1, 2, 3, 4 | _0]

:- type queue(T) == pair(open(list(T)), open(list(T))).

:- pred enqueue(T::ia, queue(T)::ia, queue(T)::oa) is det.
enqueue(X, Front - Hole, Front - NewHole) :-
    promise_pure (
        ( if Hole = [X | NewHole] then true
        else unexpected($pred, "hole bound") )
    ).

:- pred dequeue(T::out, queue(T)::ia, queue(T)::oa) is det.
dequeue(X, Front - Hole, Rest - Hole) :-
    promise_pure (
        ( if Front = [X1 | Rest0] then
            X = X1,
            Rest = Rest0
        else
            unexpected($pred, "empty")
        )
    ).

:- pred queue(io::di, io::uo) is det.
queue(!IO) :-
    Q0 = (D - D) : queue(int),
    enqueue(5, Q0, Q1),
    enqueue(6, Q1, Q2),
    dequeue(X, Q2, Q3),
    dequeue(Y, Q3, _),
    io.write_line({X, Y}, !IO).
% OUTPUT-NEXT: {5, 6}
