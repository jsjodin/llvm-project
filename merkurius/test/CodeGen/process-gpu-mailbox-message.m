% A process kind that runs on a GPU and receives mailboxes: it answers on
% each mailbox it receives, which it frees after, as the root of its
% message's block. A mailbox's cell has no merk.type_def, as process.mailbox
% is abstract outside the library, and its free was reported as one of a
% term with none. The device compile shows the free; run with host the kind
% runs at the host, and process-gpu-mailbox-message-gpu.test runs it on the
% GPU. mmc cannot be the oracle, as it has no process module.
%
% REQUIRES: amdgpu-registered-target
% RUN: merkc -fc1 -O2 -fprocess-declarations -fprocess-kernels -triple amdgpu10.30-amd-amdhsa -emit-llvm %s -o - | FileCheck %s --check-prefix=DEVICE
% RUN: merkc -O0 -fprocess-declarations %s -o %t0
% RUN: %t0 host | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fprocess-declarations %s -o %t2
% RUN: %t2 host | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
%
% DEVICE: call void @merk_device_free(
%
% OUTPUT:answers: 3, 4, 5
% OUTPUT-NOT:{{.}}

:- module process_gpu_mailbox_message.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module int, list, process.

:- process answerer(int) receives mailbox(int) on gpu.

answerer(N, Self, !IO) :-
    receive(Self, any, after(20000), R, !IO),
    ( if R = message(Back) then
        send(Back, N, !IO),
        answerer(N + 1, Self, !IO)
    else
        true
    ).

main(!IO) :-
    io.command_line_arguments(Arguments, !IO),
    ( if
        Arguments = [Where],
        ( Where = "host", Place = host ; Where = "gpu", Place = gpu(0) )
    then
        spawn(Place, answerer(3), Answerer, !IO),
        ask(Answerer, A, !IO),
        ask(Answerer, B, !IO),
        ask(Answerer, C, !IO),
        io.write_string("answers: ", !IO),
        io.write_list([A, B, C], ", ", io.write_int, !IO),
        io.nl(!IO)
    else
        io.write_string("usage: host|gpu\n", !IO)
    ).

    % A new mailbox for each question, so that each answer is freed apart.
:- pred ask(mailbox(mailbox(int))::in, int::out, io::di, io::uo) is det.

ask(Answerer, Answer, !IO) :-
    new_mailbox(Back, !IO),
    send(Answerer, Back, !IO),
    receive(Back, any, after(20000), R, !IO),
    ( if R = message(A) then
        Answer = A
    else
        Answer = -1
    ).
