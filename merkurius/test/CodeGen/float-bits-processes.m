% bits and from_bits, a Merkurius extension, in a process kind that runs
% on a GPU, where they are bit casts too: it answers with its float's bits,
% a float32's, and whether from_bits gives the float back. With host the
% kind runs at the host; float-bits-processes-gpu.test runs it on the GPU.
% mmc cannot be the oracle, as it has no process module.
%
% RUN: merkc -O0 -fprocess-declarations %s -o %t0
% RUN: %t0 host | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fprocess-declarations %s -o %t2
% RUN: %t2 host | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
%
% OUTPUT:float: 3fb999999999999a
% OUTPUT-NEXT:float32: 3dcccccd
% OUTPUT-NEXT:round trip: 1
% OUTPUT-NOT:{{.}}

:- module float_bits_processes.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module float, float32, list, process, string, uint32, uint64.

:- process bitser(float) receives mailbox(uint64) on gpu.

bitser(X, Self, !IO) :-
    receive(Self, any, after(20000), R, !IO),
    ( if R = message(Back) then
        send(Back, float.bits(X), !IO),
        send(Back, uint32.cast_to_uint64(
            float32.bits(float32.from_float(X))), !IO),
        Trip = ( if float.from_bits(float.bits(X)) = X then 1u64 else 0u64 ),
        send(Back, Trip, !IO)
    else
        true
    ).

main(!IO) :-
    io.command_line_arguments(Arguments, !IO),
    ( if
        Arguments = [Where],
        ( Where = "host", Place = host ; Where = "gpu", Place = gpu(0) )
    then
        spawn(Place, bitser(0.1), Bitser, !IO),
        new_mailbox(Back, !IO),
        send(Bitser, Back, !IO),
        answer(Back, F, !IO),
        answer(Back, F32, !IO),
        answer(Back, Trip, !IO),
        io.format("float: %x\nfloat32: %x\nround trip: %u\n",
            [u64(F), u64(F32), u64(Trip)], !IO)
    else
        io.write_string("usage: host|gpu\n", !IO)
    ).

:- pred answer(mailbox(uint64)::in, uint64::out, io::di, io::uo) is det.

answer(Back, Answer, !IO) :-
    receive(Back, any, after(20000), R, !IO),
    Answer = ( if R = message(A) then A else 0xdeadu64 ).
