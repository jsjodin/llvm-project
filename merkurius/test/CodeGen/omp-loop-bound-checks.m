% A parallel do whose bounds can throw, as a division does when its divisor
% is zero. The bounds' goals are in the parallel region, before the loop,
% and the loop must run on every way out of the region for the two to be
% combined: the throw's path goes on after its call, which does not return
% (Lowering.cpp, EndRaise), rather than ending in unreachable. Every thread
% of the team computes the bounds, so every thread throws; the first
% reports it and ends the program (exception.cpp, merk_uncaught_exception).
% The GPU process's loop is compiled only.
% RUN: merkc -fopenmp -fdo-loops -fprocess-declarations %libomp-flags %s -o %t && %libomp-env OMP_NUM_THREADS=4 %t | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fopenmp -fdo-loops -fprocess-declarations %libomp-flags %s -o %t.O2 && %libomp-env OMP_NUM_THREADS=4 %t.O2 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: %libomp-env OMP_NUM_THREADS=4 not %t zero 2>&1 | FileCheck %s --check-prefix=ZERO --match-full-lines --implicit-check-not=Uncaught
% RUN: %libomp-env OMP_NUM_THREADS=4 not %t.O2 zero 2>&1 | FileCheck %s --check-prefix=ZERO --match-full-lines --implicit-check-not=Uncaught
% RUN: %if amdgpu-registered-target %{ merkc -c -O2 -fopenmp -fdo-loops -fprocess-declarations --offload-arch=gfx1030 %s -o %t.gpu.o %}
% REQUIRES: libomp

:- module omp_loop_bound_checks.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module array, int, list, process.

main(!IO) :-
    io.command_line_arguments(Args, !IO),
    Divisor = ( if Args = ["zero"] then 0 else 2 ),
    array.init(64, 0, A0),
    triple(64, Divisor, A0, A),
    io.write_int(A ^ elem(31), !IO),
    io.nl(!IO).
% OUTPUT:93
% ZERO:Uncaught Merkurius exception:
% ZERO-NEXT:domain_error("int.\'//\': division by zero")

:- pred triple(int::in, int::in, array(int)::array_di, array(int)::array_uo)
    is det.
triple(N, Divisor, !A) :-
    %$omp parallel do
    ( for(I, 0, N / Divisor - 1) do
        !A ^ unsafe_elem(I) := 3 * I
    ).

    % Halves of its arrays, the bound a division, sent to Box.
:- process halves(mailbox(array(int)), int) receives int on gpu.

halves(Box, N, _Self, !IO) :-
    array.init(N, 0, A0),
    halve(N, A0, A),
    send(Box, A, !IO).

:- pred halve(int::in, array(int)::array_di, array(int)::array_uo) is det.
halve(N, !A) :-
    %$omp teams distribute parallel do
    ( for(I, 0, N / 2 - 1) do
        !A ^ unsafe_elem(I) := I
    ).
