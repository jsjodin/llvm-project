% A collection during a target data region's goal leaves the mapped arrays
% where they are: the device copies back to the addresses the region mapped,
% and the region checks that a state variable's array leaves as the one that
% came in. The collector keeps each mapped array's chunk in place for the
% region's extent, so the cells beside the array stay too and are traced
% where they are, and reaches the array even if nothing else does (roots.cpp,
% KeepInPlace). Before, a collection moved the array, and the region threw
% that it had been replaced. A large array has a chunk of its own and stayed
% anyway; it is here so that both kinds are. Without a device nothing is
% mapped, so only the GPU run (omp-target-data-collect-gpu.test) would see a
% moved array.
%
% RUN: merkc -fdo-loops %s -o %t.sequential && %t.sequential | FileCheck %s --check-prefix=OUTPUT --match-full-lines
% RUN: merkc -O2 -fopenmp -fdo-loops %libomp-flags %s -o %t && %libomp-env %t | FileCheck %s --check-prefix=OUTPUT --match-full-lines
% RUN: %libomp-env MERK_GC_EVERY_ALLOC=1 %t | FileCheck %s --check-prefix=OUTPUT --match-full-lines
% RUN: merkc -O0 -fopenmp -fdo-loops %libomp-flags %s -o %t.O0 && %libomp-env MERK_GC_EVERY_ALLOC=1 %t.O0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines

:- module omp_target_data_collect.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module array, int, list.

:- pred add_one(int::in, array(int)::array_di, array(int)::array_uo) is det.
add_one(N, !A) :-
    %$omp target teams distribute parallel do
    ( for(I, 0, N - 1) do
        !A ^ unsafe_elem(I) := (!.A ^ unsafe_elem(I)) + 1
    ).

% The goal allocates on the host between two loops on the device.
:- pred steps(int::in, int::out, array(int)::array_di, array(int)::array_uo)
    is det.
steps(N, Len, !A) :-
    %$omp target data map(tofrom: A)
    (
        add_one(N, !A),
        L = list.duplicate(1000, N),
        Len = list.length(L),
        add_one(N, !A)
    ).

:- pred show(int::in, int::in, io::di, io::uo) is det.
show(N, Len, !IO) :-
    % Allocated just before the array, so likely in its chunk, and live
    % across the region.
    Before = list.duplicate(3, N),
    A0 = array.init(N, 0),
    steps(N, Len2, A0, A),
    array.to_list(A, L),
    list.take_upto(4, L, L4),
    list.length(Before, BeforeLen),
    array.lookup(A, N - 1, Last),
    io.write_line({Len, Len2, BeforeLen, L4, Last}, !IO).

% OUTPUT: {1, 1000, 3, [2, 2, 2, 2], 2}
% OUTPUT-NEXT: {2, 1000, 3, [2, 2, 2, 2], 2}
main(!IO) :-
    show(64, 1, !IO),
    show(20000, 2, !IO).
