% A value back from a polymorphic call's word, passed to another such call,
% is passed as that word, not boxed again; the word's type, a flat record's
% here, is then in a note (merk.root_type ... as), not in the from_word
% that nothing uses, which code generation erases (Liveness.cpp,
% EraseDeadCoercions). The collector must still find the word's type at
% every safepoint.
%
% mmc 22.01 prints the same for this module.
%
% RUN: merkc -O0 %s -o %t0 && %t0 | FileCheck %s --match-full-lines --strict-whitespace
% RUN: merkc -O2 %s -o %t2 && %t2 | FileCheck %s --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 MERK_CHECK_ROOTS=1 %t0 | FileCheck %s --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 MERK_CHECK_ROOTS=1 %t2 | FileCheck %s --match-full-lines --strict-whitespace
%
% CHECK:point(5, 6)
% CHECK-NOT:{{.}}

:- module word_type_notes.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module int, list.
:- type point ---> point(int, int).
:- func twice(func(T) = T, T) = T.
twice(F, X) = F(F(X)).
:- func shift(point) = point.
shift(point(X, Y)) = point(X + 1, Y + [1, 2] ^ det_head).
main(!IO) :-
    P = twice(shift, point(1, 2)),
    Q = twice(shift, P),
    io.write(Q, !IO), io.nl(!IO).
