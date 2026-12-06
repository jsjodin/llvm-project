% A target construct's code and data go together: its goal runs on a GPU and
% ends before the goal after it (design document, Target regions, "No if and
% no nowait"). So the clauses that would run one region on the host, from
% the host's copies of arrays that a data region keeps on the device, or let
% the host go on while the device still uses them, are not supported:
% `if` and `nowait` on target constructs, and a device clause that names the
% host. They are errors for good, not "not yet implemented". An `if` that
% names another leaf of a combined construct, and an `if` on a host
% construct, choose only between parallel and sequential, and stay "not yet
% implemented". A variable's device number is checked when the region starts
% (omp-target-device-host.m).
%
% RUN: not merkc -fc1 -fopenmp -fdo-loops -emit-merk %s -o /dev/null 2>&1 \
% RUN:   | FileCheck --implicit-check-not=error: %s

:- module omp_target_host_errors.
:- implementation.
:- import_module array, int.

:- pred t1(int::in, array(int)::array_di, array(int)::array_uo) is det.
t1(N, !A) :-
    %$omp target teams distribute parallel do if(N > 2)
% CHECK: omp-target-host-errors.m:[[@LINE-1]]:5: error: the if clause is not supported on the target directive: a target region runs on its device, so that its code and its data go together; choose between two goals with an if-then-else instead
    ( for(I, 0, N - 1), fromto(!.A, A0, A1, !:A) do
        A1 = A0 ^ unsafe_elem(I) := I ).

:- pred t2(int::in, array(int)::array_di, array(int)::array_uo) is det.
t2(N, !A) :-
    %$omp target teams distribute parallel do if(target: N > 2)
% CHECK: omp-target-host-errors.m:[[@LINE-1]]:5: error: the if clause is not supported on the target directive
    ( for(I, 0, N - 1), fromto(!.A, A0, A1, !:A) do
        A1 = A0 ^ unsafe_elem(I) := I ).

% Another leaf's if.
:- pred t3(int::in, array(int)::array_di, array(int)::array_uo) is det.
t3(N, !A) :-
    %$omp target teams distribute parallel do if(parallel: N > 2)
% CHECK: omp-target-host-errors.m:[[@LINE-1]]:5: error: not yet implemented: code generation for the if clause of the parallel directive
    ( for(I, 0, N - 1), fromto(!.A, A0, A1, !:A) do
        A1 = A0 ^ unsafe_elem(I) := I ).

:- pred t4(int::in, array(int)::array_di, array(int)::array_uo) is det.
t4(N, !A) :-
    %$omp target teams distribute parallel do nowait
% CHECK: omp-target-host-errors.m:[[@LINE-1]]:5: error: the nowait clause is not supported on the target directive: a target region ends before the goal after it, so that the host never uses arrays that the device still uses; to run work at the same time, use GPU processes
    ( for(I, 0, N - 1), fromto(!.A, A0, A1, !:A) do
        A1 = A0 ^ unsafe_elem(I) := I ).

:- pred t5(int::in, array(int)::array_di, array(int)::array_uo) is det.
t5(N, !A) :-
    %$omp target data map(tofrom: A) if(N > 2)
% CHECK: omp-target-host-errors.m:[[@LINE-1]]:5: error: the if clause is not supported on the target data directive
    ( t1(N, !A) ).

% The host as a device: OpenMP 5.2's omp_initial_device, its value -1, and
% omp_get_initial_device.
:- pred t6(int::in, array(int)::array_di, array(int)::array_uo) is det.
t6(N, !A) :-
    %$omp target teams distribute parallel do device(omp_initial_device)
% CHECK: omp-target-host-errors.m:[[@LINE-1]]:5: error: the device clause names the host, where a target region does not run: its code and its data go together on a GPU; drop the target directive to run the goal on the host
    ( for(I, 0, N - 1), fromto(!.A, A0, A1, !:A) do
        A1 = A0 ^ unsafe_elem(I) := I ).

:- pred t7(int::in, array(int)::array_di, array(int)::array_uo) is det.
t7(N, !A) :-
    %$omp target teams distribute parallel do device(-1)
% CHECK: omp-target-host-errors.m:[[@LINE-1]]:5: error: the device clause names the host
    ( for(I, 0, N - 1), fromto(!.A, A0, A1, !:A) do
        A1 = A0 ^ unsafe_elem(I) := I ).

:- pred t8(int::in, array(int)::array_di, array(int)::array_uo) is det.
t8(N, !A) :-
    %$omp target data map(tofrom: A) device(omp_get_initial_device)
% CHECK: omp-target-host-errors.m:[[@LINE-1]]:5: error: the device clause names the host
    ( t1(N, !A) ).

% Not an error: an if on a host construct.
:- pred h1(int::in, int::out) is det.
h1(K, U) :-
    %$omp parallel do if(K > 0)
% CHECK: omp-target-host-errors.m:[[@LINE-1]]:5: error: not yet implemented: code generation for the if clause of the parallel directive
    ( for(I, 1, K), fromto(0, U0, U1, U) do U1 = U0 + I ).
