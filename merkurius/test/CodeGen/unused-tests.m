% A switch with can_fail whose cases bind nothing has no results and pure
% cases, but it is a test: it writes the failure resource (MerkDialect.h),
% so the sweep of unused ops (Liveness.cpp, EraseUnusedOps) keeps it, or
% f_or_h(g) would succeed.
%
% mmc 22.01 prints the same for this module.
%
% RUN: merkc -O0 %s -o %t0 && %t0 | FileCheck %s --match-full-lines --strict-whitespace
% RUN: merkc -O2 %s -o %t2 && %t2 | FileCheck %s --match-full-lines --strict-whitespace
% RUN: merkc -fc1 -emit-merk %s -o - | FileCheck %s --check-prefix=MERK
%
% CHECK:f_or_h(f(1)): yes
% CHECK-NEXT:f_or_h(g): no
% CHECK-NEXT:f_or_h(h(2)): yes
% CHECK-NOT:{{.}}
%
% MERK-LABEL: merk.proc {{.*}}@unused_tests.f_or_h_1_0(
% MERK-NEXT: merk.switch %arg0 : !merk.term<"unused_tests.t"> cases {{.*}}<"f", 1>{{.*}}<"h", 1>{{.*}} can_fail {

:- module unused_tests.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.

:- implementation.
:- import_module bool.

:- type t
    --->    f(int)
    ;       g
    ;       h(int).

    % A switch on X with cases for f and h only, which binds nothing.
:- pred f_or_h(t::in) is semidet.
f_or_h(X) :-
    ( X = f(_)
    ; X = h(_)
    ).

:- pred show(string::in, bool::in, io::di, io::uo) is det.
show(Name, B, !IO) :-
    io.write_string(Name, !IO),
    io.write_string(": ", !IO),
    io.write_string((B = yes -> "yes" ; "no"), !IO),
    io.nl(!IO).

main(!IO) :-
    show("f_or_h(f(1))", (if f_or_h(f(1)) then yes else no), !IO),
    show("f_or_h(g)", (if f_or_h(g) then yes else no), !IO),
    show("f_or_h(h(2))", (if f_or_h(h(2)) then yes else no), !IO).
