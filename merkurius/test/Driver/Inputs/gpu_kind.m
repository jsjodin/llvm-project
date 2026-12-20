% A process kind that runs on a GPU, for the driver's process image jobs.

:- module gpu_kind.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module process.

:- process worker receives int on gpu.
worker(Self, !IO) :-
    receive(Self, any, infinity, _, !IO).

main(!IO) :-
    spawn(gpu(0), worker, _, !IO).
