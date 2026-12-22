% A GPU process's image has no OpenMP device runtime, so C that a GPU
% process reaches may not have an OpenMP directive: the error names the
% function and the procedures that reach it. A function that only the host
% calls may have one.
%
% REQUIRES: amdgpu-registered-target
% RUN: not merkc -fc1 -O2 -fprocess-declarations -fprocess-kernels -triple amdgcn-amd-amdhsa -target-cpu gfx1030 -emit-llvm %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error:
% CHECK: error: merk_foreign_foreign__c__process__pragma_Dsum__2__0's C has an OpenMP directive, but a GPU process's image has no OpenMP device runtime to run it

:- module foreign_c_process_pragma.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module int, process.

:- pred sum(int::in, int::out) is det.
:- pragma foreign_proc("C", sum(N::in, S::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    long s = 0;
    #pragma omp parallel for reduction(+: s)
    for (long i = 0; i < N; i++) {
        s += i;
    }
    S = s;
").

:- pred host_sum(int::in, int::out) is det.
:- pragma foreign_proc("C", host_sum(N::in, S::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    long s = 0;
    #pragma omp parallel for reduction(+: s)
    for (long i = 0; i < N; i++) {
        s += i;
    }
    S = s;
").

:- process worker(mailbox(int)) receives int on gpu.
worker(Reply, Self, !IO) :-
    receive(Self, any, infinity, R, !IO),
    ( if R = message(N) then
        sum(N, S),
        send(Reply, S, !IO)
    else
        true
    ).

main(!IO) :-
    new_mailbox(Reply, !IO),
    spawn(gpu(0), worker(Reply), Worker, !IO),
    send(Worker, 10, !IO),
    receive(Reply, any, infinity, R, !IO),
    host_sum(4, H),
    ( if R = message(S) then io.write_int(S + H, !IO) else true ),
    io.nl(!IO).
