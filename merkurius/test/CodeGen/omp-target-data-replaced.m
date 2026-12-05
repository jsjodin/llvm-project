% The end of a target data region copies the device's elements to the array that
% came in, so a state variable that leaves as another array is an error at run
% time, rather than a wrong answer later (MLIRGenOpenMP.cpp, TargetData). To
% replace the array the host must use it, as array.copy does, which semantic
% analysis rejects first (omp-target-data-host-access.m), so this is the
% compile-time error. Temporary (data regions step 2, docs/INPROGRESS.md):
% the run-time check is reached once a procedure declared not to touch the
% array on the host replaces it, which step 2's test runs.
%
% RUN: not merkc -fc1 -fopenmp -fdo-loops -emit-merk -triple x86_64-unknown-linux-gnu %s 2>&1 | FileCheck %s --implicit-check-not=error:

:- module omp_target_data_replaced.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module array, int.

:- pred replace(array(int)::array_di, array(int)::array_uo) is det.
replace(A, array.copy(A)).

main(!IO) :-
    some [!A] (
        array.init(4, 1, !:A),
        % CHECK: :[[@LINE+3]]:9: error: A is mapped to the device by a target data region, but replace reads its elements on the host; use it in a target region, or end the data region before this goal
        % CHECK: :20:12: because: array.copy reads them here
        %$omp target data map(tofrom: A)
        replace(!A),
        io.write_int(!.A ^ elem(0), !IO),
        io.nl(!IO)
    ).
