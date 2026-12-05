% The two corrections of a host write in a target data region's goal, which
% omp-target-data-host-access.m shows rejected: the write in a target region,
% and two data regions around the host's write. Both give the sequential
% build's answer on a GPU too (omp-target-data-host-write-gpu.test), where the
% rejected program lost the write.
%
% RUN: merkc -fdo-loops %s -o %t.sequential && %t.sequential | FileCheck %s --check-prefix=OUTPUT --match-full-lines
% RUN: merkc -O2 -fopenmp -fdo-loops %libomp-flags %s -o %t && %libomp-env %t | FileCheck %s --check-prefix=OUTPUT --match-full-lines
% RUN: merkc -O0 -fopenmp -fdo-loops %libomp-flags %s -o %t.O0 && %libomp-env %t.O0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines

:- module omp_target_data_host_write.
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

% The write on the device, in a target region of one iteration.
:- pred on_device(int::in, array(int)::array_di, array(int)::array_uo) is det.
on_device(N, !A) :-
    %$omp target data map(tofrom: A)
    (
        add_one(N, !A),
        %$omp target teams distribute parallel do
        ( for(I, 0, 0) do
            !A ^ unsafe_elem(I) := (!.A ^ unsafe_elem(I)) + 100
        ),
        add_one(N, !A)
    ).

% The write on the host, between two data regions.
:- pred between(int::in, array(int)::array_di, array(int)::array_uo) is det.
between(N, !A) :-
    %$omp target data map(tofrom: A)
    add_one(N, !A),
    array.lookup(!.A, 0, X),
    array.set(0, X + 100, !A),
    %$omp target data map(tofrom: A)
    add_one(N, !A).

% OUTPUT: [102, 2, 2, 2]
% OUTPUT-NEXT: [102, 2, 2, 2]
main(!IO) :-
    on_device(4, array.init(4, 0), A),
    array.to_list(A, LA),
    io.write_line(LA, !IO),
    between(4, array.init(4, 0), B),
    array.to_list(B, LB),
    io.write_line(LB, !IO).
