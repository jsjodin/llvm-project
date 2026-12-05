% The end of a target data region copies the device's elements to the array that
% came in, so a state variable that leaves as another array is an error at run
% time, rather than a wrong answer later (MLIRGenOpenMP.cpp, TargetData). On the
% host too, where the mapping does nothing, so that the program does not work
% only without a device. To replace the array the host must use it, which
% semantic analysis rejects (omp-target-data-host-access.m), unless a
% foreign_proc breaks its no_host_access promise, as `swap` does here.
%
% RUN: merkc -fopenmp -fdo-loops %libomp-flags %s -o %t
% RUN: %libomp-env not %t 2>&1 | FileCheck %s
% RUN: merkc -O2 -fopenmp -fdo-loops %libomp-flags %s -o %t.O2
% RUN: %libomp-env not %t.O2 2>&1 | FileCheck %s

:- module omp_target_data_replaced.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module array, int.

:- pred swap(array(int)::array_di, array(int)::in, array(int)::array_uo)
    is det.
:- pragma foreign_proc("C", swap(A0::array_di, B::in, A::array_uo),
    [will_not_call_merkurius, promise_pure, thread_safe, no_host_access],
"
    (void) A0;
    A = B;
").

main(!IO) :-
    some [!A] (
        array.init(4, 1, !:A),
        B = array.init(4, 2),
        % CHECK: Uncaught Merkurius exception:
        % CHECK-NEXT: Software Error: target data: the array A was replaced in the region, not updated in place
        %$omp target data map(tofrom: A)
        swap(!.A, B, !:A),
        io.write_int(!.A ^ elem(0), !IO),
        io.nl(!IO)
    ).
