% Target regions in the module's C: clang compiles them for the program's
% GPUs, and the host's object carries their code and offload entries for
% the linker wrapper (Lowering.cpp, ForeignCodeOptions). The program has
% one libomptarget, so a C region inside a Merkurius target data region
% finds the array it mapped present, and works on the device's copy, which
% the data region copies back: the C is no_host_access. Had the C mapped a
% copy of its own, the data region's copy back would overwrite the new
% elements. Without a GPU the
% regions run on the host, and without -fopenmp the pragmas are ignored,
% with the same elements. foreign-c-target-gpu.test runs it on the GPU.
%
% REQUIRES: libomp
% RUN: merkc -O2 -fopenmp %libomp-flags %s -o %t && %libomp-env %t | FileCheck %s --check-prefixes=CHECK,HOST --match-full-lines --strict-whitespace
% RUN: merkc -O2 %s -o %tseq && %tseq | FileCheck %s --check-prefixes=CHECK,HOST --match-full-lines --strict-whitespace

% HOST:initial 1
% GPU:initial 0
% CHECK-NEXT:elements [11, 12, 13]

:- module foreign_c_target.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module array, int, list, string.

:- pragma foreign_decl("C", "#ifdef _OPENMP\n#include <omp.h>\n#endif").

    % 1 if a target region runs on the host, 0 on a GPU.
:- pred where(int::out) is det.
:- pragma foreign_proc("C", where(D::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    int initial = 1;
#ifdef _OPENMP
    #pragma omp target map(from: initial)
    {
        initial = omp_is_initial_device();
    }
#endif
    D = initial;
").

    % Adds 10 to each element in a target region, which maps the header,
    % then the elements, as a data region maps the array.
:- pred bump(array(int)::array_di, array(int)::array_uo) is det.
:- pragma foreign_proc("C", bump(A0::array_di, A::array_uo),
    [will_not_call_merkurius, promise_pure, thread_safe, no_host_access],
"
    long *p = (long *) A0;
    long n = p[0];
    #pragma omp target teams distribute parallel for map(tofrom: p[0:n + 1])
    for (long i = 0; i < n; i++) {
        p[1 + i] += 10;
    }
    A = A0;
").

:- pred run(array(int)::array_di, array(int)::array_uo) is det.
run(!A) :-
    %$omp target data map(tofrom: A)
    (
        bump(!A)
    ).

main(!IO) :-
    where(D),
    io.format("initial %d\n", [i(D)], !IO),
    run(array.from_list([1, 2, 3]), A),
    array.to_list(A, L),
    io.format("elements %s\n", [s(string.string(L))], !IO).
