% Difference lists written out in det code: building a new open term cannot
% fail. Mode analysis makes the hole the variable that no goal constructs,
% so each cell is a construction, not a get_structure, which can fail:
% - through the assignment that a type annotation adds (l1);
% - for a term that is not used again, whose cells would be holes (unused);
% - inside a scope, where a hole aliased to the enclosing conjunction's
%   variable would make that one a hole (scoped);
% - for a pattern on the left, `L1 - L2 = [1 | D] - D`, two constructions of
%   one pair, of which one takes the other apart, so that D is the hole, not
%   L1 or L2 (pattern).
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
:- import_module list, open, pair.

:- type dlist(T) == open(pair(list(T), list(T))).

main(!IO) :-
    annotated(!IO),
    unused(!IO),
    scoped(!IO),
    pattern(!IO).

:- pred annotated(io::di, io::uo) is det.
annotated(!IO) :-
    L1 : dlist(int) = [1, 2, 3, 4 | D1] - D1,
    promise_pure ( impure open.write(L1, !IO) ),
    io.nl(!IO).
% OUTPUT: [1, 2, 3, 4 | _1] - _1

    % L1 is not used again.
:- pred unused(io::di, io::uo) is det.
unused(!IO) :-
    _L1 : dlist(int) = [1, 2 | D1] - D1,
    L2 : dlist(int) = [5, 6 | D2] - D2,
    promise_pure ( impure open.write(L2, !IO) ),
    io.nl(!IO).
% OUTPUT-NEXT: [5, 6 | _1] - _1

:- pred scoped(io::di, io::uo) is det.
scoped(!IO) :-
    L = [7, 8 | D] - D,
    promise_pure ( impure open.write(L : dlist(int), !IO) ),
    io.nl(!IO).
% OUTPUT-NEXT: [7, 8 | _1] - _1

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
% OUTPUT-NEXT: [1, 2, 3, 4 | _1]
