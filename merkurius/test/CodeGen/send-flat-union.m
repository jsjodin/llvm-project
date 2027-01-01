% A send of a flat union, a value with no cell, boxes it once, for the
% runtime's send: the library call's coercion of the message to a word,
% which the merk.send replaces, is erased, not lowered to a second cell
% that nothing reads (Liveness.cpp, EraseDeadCoercions).
%
% mmc has no process module, so the output is written by hand.
%
% RUN: merkc -O0 %s -o %t0 && %t0 | FileCheck %s --match-full-lines --strict-whitespace
% RUN: merkc -O2 %s -o %t2 && %t2 | FileCheck %s --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 MERK_CHECK_ROOTS=1 %t0 | FileCheck %s --match-full-lines --strict-whitespace
% RUN: merkc -fc1 -emit-merk -triple x86_64-unknown-linux-gnu %s -o - | FileCheck %s --check-prefix=MERK
% RUN: merkc -fc1 -O0 -emit-llvm -triple x86_64-unknown-linux-gnu %s -o - | FileCheck %s --check-prefix=LLVM
%
% CHECK:5
% CHECK-NOT:{{.}}
%
% MERK-LABEL: merk.proc @send_flat_union.main_2_0()
% MERK: [[MSG:%[0-9]+]] = merk.construct #merk.functor<"add", 1>
% MERK-NOT: merk.to_word [[MSG]] :
% MERK: merk.send [[MSG]] to
%
% LLVM-LABEL: define {{.*}} @send_flat_union.main_2_0(
% LLVM: call {{.*}} @merk_alloc_slow(
% LLVM-NOT: @merk_alloc_slow(
% LLVM: call void @merk_send(

:- module send_flat_union.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module int, process.

:- type msg ---> add(int) ; stop.

:- pred sum(mailbox(msg)::in, int::in, int::out, io::di, io::uo) is det.
sum(Box, S0, S, !IO) :-
    receive [io(!IO)] (
        select(Box, add(N)) -> sum(Box, S0 + N, S, !IO)
    ;   select(Box, stop) -> S = S0
    ).

main(!IO) :-
    process.new_mailbox(Box, !IO),
    process.send(Box, add(2), !IO),
    process.send(Box, add(3), !IO),
    process.send(Box, stop, !IO),
    sum(Box, 0, S, !IO),
    io.write_int(S, !IO),
    io.nl(!IO).
