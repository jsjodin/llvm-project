% An if-then-else's condition passes its then part only the values the then
% part uses. Those it binds for itself have notes saying their type_infos
% (MLIRGen.cpp, AnnotateRoots), which are no use: here each condition's
% open words stay in it. Whether a value had its note was once kept in a set
% of values, from which an erased then part argument's address could be
% found again for a new value: then which values a condition passed varied
% from compile to compile, and a root could go without its note, which the
% collector's marking reported. Runs with a collection at every allocation.
% mmc has no open types, so the output is checked by hand.
%
% RUN: merkc -fc1 -fopen-types -emit-merk %s | FileCheck %s --check-prefix=MERK
% RUN: merkc -fopen-types -O0 %s -o %t0
% RUN: env MERK_GC_EVERY_ALLOC=1 %t0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -fopen-types -O2 %s -o %t2
% RUN: env MERK_GC_EVERY_ALLOC=1 %t2 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
%
% MERK-LABEL: @open_condition_notes.main_2_0(
% MERK:         merk.call @open_condition_notes.equal_2_0
% MERK-NEXT:    merk.yield{{$}}
% MERK-NEXT:  } then {
% MERK-NEXT:    merk.construct #merk.functor<"yes", 0>
% MERK:         merk.call @open_condition_notes.equal_2_0
% MERK-NEXT:    merk.yield{{$}}
% MERK-NEXT:  } then {
% MERK-NEXT:    merk.construct #merk.functor<"yes", 0>
% MERK:         merk.call @open_condition_notes.equal_2_0
% MERK-NEXT:    merk.yield{{$}}
% MERK-NEXT:  } then {
% MERK-NEXT:    merk.construct #merk.functor<"yes", 0>
%
% OUTPUT:2.5 = 2.5: yes
% OUTPUT-NEXT:"a" = "a": yes
% OUTPUT-NEXT:[1] = [2]: no
% OUTPUT-NOT:{{.}}

:- module open_condition_notes.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module bool, list, open, string.

main(!IO) :-
    say("2.5 = 2.5", (if equal(to_open(2.5), to_open(2.5)) then yes else no),
        !IO),
    say("\"a\" = \"a\"",
        (if equal(to_open("a"), to_open("a")) then yes else no), !IO),
    say("[1] = [2]",
        (if equal(to_open([1]), to_open([2])) then yes else no), !IO).

:- pred equal(open(T)::ia, open(T)::ia) is semidet.

equal(X, Y) :- X = Y.

:- pred say(string::in, bool::in, io::di, io::uo) is det.

say(What, Answer, !IO) :-
    io.format("%s: %s\n", [s(What), s(if Answer = yes then "yes" else "no")],
        !IO).
