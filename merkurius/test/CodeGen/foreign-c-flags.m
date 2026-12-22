% The module's C is compiled with the program's options: its optimization
% level, at which it is inlined into the Merkurius code that calls it;
% OpenMP, so that a parallel for in it runs on the team's threads, and
% without -fopenmp is ignored; and -fopenmp-version=, which _OPENMP shows
% (Lowering.cpp, ForeignCodeOptions). foreign-c-target.m has its target
% regions.
%
% REQUIRES: libomp
% RUN: merkc -fc1 -O2 -S %s -o - | FileCheck %s --check-prefix=INLINED
% RUN: merkc -O0 %s -o %t0 && %t0 | FileCheck %s --check-prefix=O0 --match-full-lines --strict-whitespace
% RUN: merkc -O2 %s -o %t2 && %t2 | FileCheck %s --check-prefix=O2 --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fopenmp %libomp-flags %s -o %tomp && %libomp-env OMP_NUM_THREADS=4 %tomp | FileCheck %s --check-prefix=OMP --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fopenmp -fopenmp-version=51 %libomp-flags %s -o %t51 && %libomp-env OMP_NUM_THREADS=4 %t51 | FileCheck %s --check-prefix=OMP51 --match-full-lines --strict-whitespace

% INLINED-LABEL: main_2_0:
% INLINED-NOT:   merk_foreign_foreign__c__flags_Doptimized
% INLINED:       .size
% O0:threads 1 openmp 0 optimized 0
% O2:threads 1 openmp 0 optimized 1
% OMP:threads 4 openmp 202111 optimized 1
% OMP51:threads 4 openmp 202011 optimized 1

:- module foreign_c_flags.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module list, string.

:- pragma foreign_decl("C", "#ifdef _OPENMP\n#include <omp.h>\n#endif").

    % The number of threads that ran a parallel for's iterations.
:- pred threads(int::out) is det.
:- pragma foreign_proc("C", threads(N::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    int seen[64] = {0};
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < 64; i++) {
#ifdef _OPENMP
        seen[i] = omp_get_thread_num();
#endif
    }
    int n = 1;
    for (int i = 0; i < 64; i++) {
        if (seen[i] + 1 > n) {
            n = seen[i] + 1;
        }
    }
    N = n;
").

:- pred openmp(int::out) is det.
:- pragma foreign_proc("C", openmp(V::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
#ifdef _OPENMP
    V = _OPENMP;
#else
    V = 0;
#endif
").

:- pred optimized(int::out) is det.
:- pragma foreign_proc("C", optimized(V::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
#ifdef __OPTIMIZE__
    V = 1;
#else
    V = 0;
#endif
").

main(!IO) :-
    threads(N), openmp(V), optimized(O),
    io.format("threads %d openmp %d optimized %d\n", [i(N), i(V), i(O)], !IO).
