% A GPU process's notags, types of one constructor with one argument,
% which are their argument (Lowering.cpp, Layouts). Lowering makes the
% merk.type_defs layouts before the free pass runs, which takes the notags
% from lowering (Frees.cpp, FreeAtLastUse). A notag of an int, total(N),
% has no block to free. A notag of an array, box(A), is the array's block,
% which its send moves to the receiver, so the sender does not free it.
% The kind runs at the host here, and on the GPU in
% process-notag-free-gpu.test.
%
% mmc has no process module to run it with, so the output is written by
% hand.
%
% REQUIRES: amdgpu-registered-target, libomp
% RUN: merkc -fprocess-declarations --offload-arch=%offload-archs %libomp-flags %s -o %t
% RUN: %libomp-env %t host | FileCheck %s --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fprocess-declarations --offload-arch=%offload-archs %libomp-flags %s -o %t2
% RUN: %libomp-env %t2 host | FileCheck %s --match-full-lines --strict-whitespace
% RUN: merkc -fc1 -emit-llvm -O2 -fprocess-declarations -fprocess-kernels -triple amdgcn-amd-amdhsa -target-cpu gfx1030 %s -o - | FileCheck %s --check-prefix=LLVM

:- module process_notag_free.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module array, int, list, process.

:- type total ---> total(int).
:- type box ---> box(array(int)).

:- process worker(mailbox(total), mailbox(box)) receives int on gpu.

worker(Totals, Boxes, Self, !IO) :-
    receive(Self, any, infinity, R, !IO),
    ( if R = message(N) then
        send(Totals, total(N + 1), !IO),
        A = array.init(N, 7),
        send(Boxes, box(A), !IO)
    else
        true
    ).
% LLVM-LABEL: define internal fastcc void @merk_process_worker(
% LLVM: call void @merk_device_send_term(
% LLVM: call void @merk_device_send_term_moving(
% LLVM-NOT: call void @merk_device_free(
% LLVM: ret void

main(!IO) :-
    io.command_line_arguments(Args, !IO),
    Place = ( if Args = ["host"] then host else gpu(0) ),
    new_mailbox(Totals, !IO),
    new_mailbox(Boxes, !IO),
    spawn(Place, worker(Totals, Boxes), W, !IO),
    send(W, 3, !IO),
    receive(Totals, any, infinity, T, !IO),
    receive(Boxes, any, infinity, B, !IO),
    ( if T = message(total(X)), B = message(box(A)) then
        io.write_line(X, !IO),
        io.write_line(A, !IO)
    else
        io.write_string("no message\n", !IO)
    ).
% CHECK:4
% CHECK-NEXT:array([7, 7, 7])
