% A process kind declared without 'on gpu' runs only on the host: spawned at
% a GPU, its spawn would be a software error at run time, so where the place
% is known to be process.gpu(N) it is an error at compile time. The place is
% known where a goal before the spawn, in the same conjunction or one around
% it, unifies it with gpu(N): written in the spawn, or bound to a variable
% first. A place chosen in a disjunction or an if-then-else, or given as an
% argument, is not known, and stays a run-time check. A kind declared on gpu
% may be spawned anywhere, and any kind at host.
%
% RUN: not merkc -fc1 -fprocess-declarations -I %S/Inputs -fdebug-dump-resolved-names %s 2>&1 >/dev/null \
% RUN:   | FileCheck %s --implicit-check-not=error:

:- module spawn_place.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module bool, host_kinds, process.

:- type msg ---> m.

:- process counter(int) receives msg.
:- process worker(int) receives msg on gpu.

counter(_, _, !IO).
worker(_, _, !IO).

main(!IO) :-
    spawn(gpu(0), counter(1), _, !IO),
% CHECK: spawn-place.m:[[@LINE-1]]:19: error: the process kind spawn_place.counter/1 runs only on the host, but is spawned at a GPU; declare it with 'on gpu', or spawn it at host
    process.spawn(process.gpu(1), counter(2), _, !IO),
% CHECK: spawn-place.m:[[@LINE-1]]:35: error: the process kind spawn_place.counter/1 runs only on the host, but is spawned at a GPU; declare it with 'on gpu', or spawn it at host
    Place = gpu(2),
    spawn(Place, counter(3), _, !IO),
% CHECK: spawn-place.m:[[@LINE-1]]:18: error: the process kind spawn_place.counter/1 runs only on the host, but is spawned at a GPU; declare it with 'on gpu', or spawn it at host
    spawn(gpu(0), ticker(4), _, !IO),
% CHECK: spawn-place.m:[[@LINE-1]]:19: error: the process kind host_kinds.ticker/1 runs only on the host, but is spawned at a GPU; declare it with 'on gpu', or spawn it at host
    % No errors below.
    spawn(host, counter(5), _, !IO),
    spawn(gpu(0), worker(6), _, !IO),
    spawn(Place, worker(7), _, !IO),
    io.progname("", Name, !IO),
    ( if Name = "" then Chosen = gpu(0) else Chosen = host ),
    spawn(Chosen, counter(8), _, !IO),
    Flag = ( if Name = "" then yes else no ),
    ( Flag = yes, Either = gpu(1)
    ; Flag = no, Either = host
    ),
    spawn(Either, ticker(9), _, !IO),
    elsewhere(gpu(3), !IO).

:- pred elsewhere(place::in, io::di, io::uo) is det.
elsewhere(At, !IO) :-
    spawn(At, counter(10), _, !IO).
