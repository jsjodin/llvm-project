% Under -fmmc-uniqueness an array may have an alias, which the check that the
% host does not use a mapped array does not follow (omp-target-data-host-
% access.m), so each data region warns that the check is not a guarantee.
%
% RUN: merkc -fc1 -fopenmp -fdo-loops -fmmc-uniqueness -emit-merk -triple x86_64-unknown-linux-gnu %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --implicit-check-not=warning:
% RUN: merkc -fc1 -fopenmp -fdo-loops -emit-merk -triple x86_64-unknown-linux-gnu %s -o /dev/null 2>&1 | count 0

:- module omp_target_data_host_access_mmc.
:- interface.
:- import_module array.
:- pred sum(int::in, array(int)::in, int::out) is det.
:- implementation.
:- import_module int.

:- pred total(int::in, array(int)::in, int::out) is det.
total(N, A, S) :-
    %$omp target teams distribute parallel do reduction((+) : S)
    ( for(I, 0, N - 1), fromto(0, S0, S1, S) do
        S1 = S0 + A ^ unsafe_elem(I)
    ).

% CHECK: :[[@LINE+2]]:5: warning: with -fmmc-uniqueness an array may have aliases, which the check that the host does not use a mapped array does not follow
sum(N, A, S) :-
    %$omp target data map(to: A)
    total(N, A, S).
