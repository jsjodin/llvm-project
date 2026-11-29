% DESIGN: Sized floating point types
% bfloat16s in messages to and from GPU processes: a scaler receives a
% bfloat16 alone, an array of bfloat16s, packed 2 bytes to an element, and
% a record with bfloat16 fields, and answers each with bfloat16s it
% computes, the array's into a new one, with bfloat16's operators and
% math_bfloat16's sqrt, which on the GPU are the device's 16-bit
% instructions, or single precision rounded back, and sqrtf rounded back.
% Run with no argument the scaler runs at the host; run-bfloat16-
% processes-gpu.test runs it on the GPU and checks the same output.
% MERKC-FLAGS: -fprocess-declarations
% TRANSLATION: Inputs/bfloat16_processes_translation.c
%
% RUN: merkc -O0 -fprocess-declarations %s -o %t0
% RUN: %t0 2>&1 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t0 2>&1 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fprocess-declarations %s -o %t2
% RUN: %t2 2>&1 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t2 2>&1 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% OUTPUT:message(half(0.050048828bf16))
% OUTPUT-NEXT:message(scaled(0.25bf16, array([0.5bf16, 1.25bf16, -1.5bf16, 0.00049972534bf16])))
% OUTPUT-NEXT:message(length(5.0bf16, 7))
% OUTPUT-NEXT:message(length(1.4140625bf16, 8))
% OUTPUT-NOT:{{.}}
:- module run_bfloat16_processes.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.

:- implementation.
:- import_module array, bfloat16, int, list, math_bfloat16, process.

:- type vec
    --->    vec(x :: bfloat16, y :: bfloat16, tag :: int).

:- type request
    --->    halve(bfloat16)
    ;       scale(bfloat16, array(bfloat16))
    ;       norm(vec)
    ;       stop.

:- type answer
    --->    half(bfloat16)
    ;       scaled(bfloat16, array(bfloat16))     % the sum and the array
    ;       length(bfloat16, int).

:- process scaler(mailbox(answer)) receives request on gpu.

scaler(Reply, Self, !IO) :-
    receive(Self, any, infinity, R, !IO),
    ( if R = message(Request) then
        (
            Request = halve(X),
            send(Reply, half(X / 2.0bf16), !IO),
            scaler(Reply, Self, !IO)
        ;
            Request = scale(K, A),
            scale_from(0, K, A, array.init(array.size(A), 0.0bf16), B,
                0.0bf16, Sum),
            send(Reply, scaled(Sum, B), !IO),
            scaler(Reply, Self, !IO)
        ;
            Request = norm(vec(X, Y, Tag)),
            send(Reply, length(sqrt(X * X + Y * Y), Tag), !IO),
            scaler(Reply, Self, !IO)
        ;
            Request = stop
        )
    else
        true
    ).

    % Sets each element of B from I to K times A's, and sums them.
:- pred scale_from(int::in, bfloat16::in, array(bfloat16)::in,
    array(bfloat16)::array_di, array(bfloat16)::array_uo,
    bfloat16::in, bfloat16::out) is det.

scale_from(I, K, A, !B, !Sum) :-
    ( if I < array.size(A) then
        E = K * array.lookup(A, I),
        array.set(I, E, !B),
        !:Sum = !.Sum + E,
        scale_from(I + 1, K, A, !B, !Sum)
    else
        true
    ).

:- pred report(mailbox(answer)::in, io::di, io::uo) is det.

report(Box, !IO) :-
    receive(Box, any, after(10000), R, !IO),
    io.write(R, !IO),
    io.nl(!IO).

main(!IO) :-
    io.command_line_arguments(Args, !IO),
    Place = ( if Args = ["gpu"] then gpu(0) else host ),
    new_mailbox(Answers, !IO),
    spawn(Place, scaler(Answers), S, !IO),
    send(S, halve(0.1bf16), !IO),
    report(Answers, !IO),
    send(S, scale(0.5bf16,
        array([1.0bf16, 2.5bf16, -3.0bf16, 1.0e-3bf16])), !IO),
    report(Answers, !IO),
    send(S, norm(vec(3.0bf16, 4.0bf16, 7)), !IO),
    report(Answers, !IO),
    send(S, norm(vec(1.0bf16, 1.0bf16, 8)), !IO),
    report(Answers, !IO),
    send(S, stop, !IO).
