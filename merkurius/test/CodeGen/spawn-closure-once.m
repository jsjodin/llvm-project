% A spawn of a known body makes the body's closure once, for
% process.spawn: the closure that the goal made, which a variable held, is
% left unused by the merk.spawn, and erased (Liveness.cpp, EraseUnusedOps),
% not made as a second cell that nothing reads.
%
% mmc has no process module, so the output is written by hand.
%
% RUN: merkc -O0 %s -o %t0 && %t0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -O2 %s -o %t2 && %t2 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 MERK_CHECK_ROOTS=1 %t0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -fc1 -emit-llvm -O0 %s -o - | FileCheck %s --check-prefix=LLVM
%
% OUTPUT:42
% OUTPUT-NOT:{{.}}
%
% LLVM-LABEL: define {{.*}}@spawn_closure_once.main_2_0(
% LLVM: store ptr @"spawn_closure_once.echo_4_0{{.*}}closure{{[0-9]+}}"
% LLVM-NOT: store ptr @"spawn_closure_once.echo_4_0
% LLVM: call {{.*}}@process.spawn_4_0(

:- module spawn_closure_once.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.

:- implementation.
:- import_module int, process.

:- pred echo(mailbox(int)::in, mailbox(int)::in, io::di, io::uo) is det.
echo(Reply, Box, !IO) :-
    receive(Box, any, infinity, Got, !IO),
    (
        Got = message(N),
        send(Reply, N + 1, !IO)
    ;
        Got = timeout
    ).

main(!IO) :-
    new_mailbox(Reply, !IO),
    spawn(echo(Reply), Echo, !IO),
    send(Echo, 41, !IO),
    receive(Reply, any, infinity, Got, !IO),
    (
        Got = message(N),
        io.write_int(N, !IO),
        io.nl(!IO)
    ;
        Got = timeout
    ).
