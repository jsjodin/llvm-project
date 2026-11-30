% A process kind that runs only on the host, declared in a module's
% interface, for spawn-place.m.
:- module host_kinds.
:- interface.
:- import_module io, process.

:- type tick ---> tick.

:- process ticker(int) receives tick.

:- implementation.

ticker(_, _, !IO).
