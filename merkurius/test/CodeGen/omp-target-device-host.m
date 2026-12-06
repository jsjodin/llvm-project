% A device clause's variable that names the host is a software error when
% the region starts (lib/CodeGen/MLIRGenOpenMP.cpp, DeviceNumber;
% runtime/offload.cpp, merk_device_is_host): a target construct's code and
% data go together on a GPU (design document, Target regions, "No if and no
% nowait"). -1 is OpenMP 5.2's omp_initial_device. With an image, the
% initial device's number names the host too; a program without one runs
% every region on the host and takes its numbers as given, so that number,
% 0 there, runs. Written as a literal or a name, the host is a compile-time
% error (omp-target-host-errors.m). The sequential build ignores the clause,
% as mmc does. omp-target-device-host-gpu.test runs it with an image.
%
% RUN: merkc -fdo-loops %s -o %t.sequential && %t.sequential | FileCheck %s --check-prefix=OUTPUT --match-full-lines
% RUN: merkc -O2 -fopenmp -fdo-loops %libomp-flags %s -o %t && %libomp-env %t | FileCheck %s --check-prefix=HOST --match-full-lines
% RUN: merkc -O0 -fopenmp -fdo-loops %libomp-flags %s -o %t.O0 && %libomp-env %t.O0 | FileCheck %s --check-prefix=HOST --match-full-lines
% REQUIRES: libomp

:- module omp_target_device_host.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is cc_multi.
:- implementation.
:- import_module array, exception, int, string.

:- func initial_device = int.
:- pragma foreign_proc("C", initial_device = (D::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    extern int omp_get_initial_device(void) __attribute__((weak));
    D = omp_get_initial_device ? omp_get_initial_device() : 0;
").

:- pred fill(int::in, int::in, array(int)::array_di, array(int)::array_uo) is det.
fill(D, N, !A) :-
    %$omp target teams distribute parallel do device(D)
    ( for(I, 0, N - 1), fromto(!.A, A0, A1, !:A) do
        A1 = A0 ^ unsafe_elem(I) := I + 1 ).

:- pred try_device(int::in, io::di, io::uo) is cc_multi.
try_device(D, !IO) :-
    try [io(!IO)] (
        fill(D, 4, array.init(4, 0), A),
        io.write(A, !IO), io.nl(!IO)
    ) then
        true
    catch_any E ->
        io.write_string("caught: ", !IO), io.write(E, !IO), io.nl(!IO).

main(!IO) :-
    try_device(0, !IO),
    try_device(-1, !IO),
    try_device(initial_device, !IO).

% OUTPUT: array([1, 2, 3, 4])
% OUTPUT-NEXT: array([1, 2, 3, 4])
% OUTPUT-NEXT: array([1, 2, 3, 4])

% HOST: array([1, 2, 3, 4])
% HOST-NEXT: caught: software_error("target: the device number names the host, where a target region does not run")
% HOST-NEXT: array([1, 2, 3, 4])

% GPU: array([1, 2, 3, 4])
% GPU-NEXT: caught: software_error("target: the device number names the host, where a target region does not run")
% GPU-NEXT: caught: software_error("target: the device number names the host, where a target region does not run")
