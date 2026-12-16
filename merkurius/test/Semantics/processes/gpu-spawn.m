% A spawn in code that runs on a GPU is an error: in a target region, which
% is a GPU spawning, so an error whether or not the program has a GPU, and
% in a process kind's code that runs on a GPU, which cannot spawn yet
% (design document, "Send and receive in a target region"). The spawn is
% reported once, by itself: not the closure or the place it takes.
%
% RUN: not merkc -fc1 -fprocess-declarations -fopenmp -fdebug-dump-determinism %s 2>&1 >/dev/null \
% RUN:   | FileCheck %s --implicit-check-not=error:

:- module gpu_spawn.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module process.

:- process worker(int) receives int.
worker(_, Self, !IO) :- receive(Self, any, after(0), _, !IO).

:- process starter(int) receives int on gpu.
starter(_, _, !IO) :-
    spawn(host, worker(1), _, !IO).
% CHECK: [[@LINE-1]]:5: error: a process kind that runs on a GPU cannot spawn a process yet; spawn it from a process on the host

:- pred helper(mailbox(int)::in, io::di, io::uo) is det.
helper(Self, !IO) :- receive(Self, any, after(0), _, !IO).

    % What a region calls runs on the GPU too.
:- pred spawns(io::di, io::uo) is det.
spawns(!IO) :-
    spawn(helper, _, !IO).
% CHECK: [[@LINE-1]]:5: error: a target region runs on a GPU, which cannot spawn a process; spawn it before the region, or run the region's work as a process kind declared on gpu

main(!IO) :-
    spawn(gpu(0), starter(1), _, !IO),
    %$omp target
    (
        spawn(worker(1), W, !IO),
        send(W, 2, !IO)
    ),
% CHECK: [[@LINE-3]]:9: error: a target region runs on a GPU, which cannot spawn a process; spawn it before the region, or run the region's work as a process kind declared on gpu
    %$omp target
    (
        spawns(!IO)
    ).
