% Exceptions out of a parallel loop on the host (design document, Loops,
% "Exceptions"). Each block of iterations catches what its body throws
% (runtime/exception.cpp, merk_try_iteration), the loop goes on, and after
% the join the exception of the first iteration in the loop's order that
% threw is thrown again: the one the loop run sequentially throws, so the
% sequential build gives the same output. Several iterations throw, on
% different threads; with a static schedule, a static one with a chunk and a
% dynamic one; counting down, whose first is its highest; with steps of 3
% and -2; with a reduction, over fewer iterations than threads and none; and
% with an exception made on a team thread, a string and a list, which is
% copied into the process's heap before it is thrown again, run with a
% collection at every allocation.
%
% RUN: merkc -fc1 -fopenmp -fdo-loops -emit-merk %s | FileCheck %s --check-prefix=MERK
% RUN: merkc -O2 -fopenmp -fdo-loops %libomp-flags %s -o %t && %libomp-env OMP_NUM_THREADS=4 %t | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: %libomp-env OMP_NUM_THREADS=4 MERK_GC_EVERY_ALLOC=1 %t | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -O0 -fopenmp -fdo-loops %libomp-flags %s -o %t.O0 && %libomp-env OMP_NUM_THREADS=4 %t.O0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fdo-loops %s -o %t.sequential && %t.sequential | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.sequential | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% REQUIRES: libomp

% A body that cannot throw, of unchecked array accesses and arithmetic that
% does not throw, is called directly, as before, and costs nothing.
% MERK-LABEL: merk.proc private @omp_parallel_do_exceptions.doubled_2_0(
% MERK-NOT:     merk_iteration_begin
% MERK:         omp.loop_nest
% MERK-NEXT:      merk.call @omp_parallel_do_exceptions.doubled__body
% MERK-NOT:     merk_iteration_end
% MERK:         merk.succeed
% The loop's record, begun before the region and ended after the join; each
% block through merk_try_iteration, its iterations calling the body directly.
% MERK-LABEL: merk.proc private @omp_parallel_do_exceptions.fill_3_0(
% MERK:         merk.foreign_call @merk_iteration_begin(
% MERK:         omp.parallel
% MERK:           merk.foreign_call @merk_try_iteration(
% MERK:         merk.foreign_call @merk_parallel_exit()
% MERK-NEXT:    merk.foreign_call @merk_iteration_end(
% MERK-LABEL: merk.proc private @omp_parallel_do_exceptions.fill_3_0$block{{[0-9]+}}(
% MERK:           merk.call @omp_parallel_do_exceptions.fill__body
% MERK:           merk.call @omp_parallel_do_exceptions.fill_3_0$block

:- module omp_parallel_do_exceptions.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is cc_multi.
:- implementation.
:- import_module array, exception, int, list, string, univ.

    % Throws I for each I in Throws.
:- pred value(list(int)::in, int::in, int::out) is det.
value(Throws, I, V) :-
    ( if list.member(I, Throws) then throw(I) else V = I * 2 ).

:- pred fill(list(int)::in, array(int)::array_di, array(int)::array_uo)
    is det.
fill(Throws, !A) :-
    N = array.size(!.A),
    %$omp parallel do
    ( for(I, 0, N - 1) do
        value(Throws, I, V),
        !A ^ unsafe_elem(I) := V
    ).

:- pred doubled(array(int)::array_di, array(int)::array_uo) is det.
doubled(!A) :-
    N = array.size(!.A),
    %$omp parallel do
    ( for(I, 0, N - 1) do
        !A ^ unsafe_elem(I) := 2 * !.A ^ unsafe_elem(I) + I
    ).

:- pred fill_dynamic(list(int)::in, array(int)::array_di,
    array(int)::array_uo) is det.
fill_dynamic(Throws, !A) :-
    N = array.size(!.A),
    %$omp parallel do schedule(dynamic, 1)
    ( for(I, 0, N - 1) do
        value(Throws, I, V),
        !A ^ unsafe_elem(I) := V
    ).

:- pred fill_chunk(list(int)::in, array(int)::array_di,
    array(int)::array_uo) is det.
fill_chunk(Throws, !A) :-
    N = array.size(!.A),
    %$omp parallel do schedule(static, 7)
    ( for(I, 0, N - 1) do
        value(Throws, I, V),
        !A ^ unsafe_elem(I) := V
    ).

:- pred fill_step(list(int)::in, array(int)::array_di, array(int)::array_uo)
    is det.
fill_step(Throws, !A) :-
    N = array.size(!.A),
    %$omp parallel do
    ( for(I, 1, N - 1, 3) do
        value(Throws, I, V),
        !A ^ unsafe_elem(I) := V
    ).

:- pred fill_down_step(list(int)::in, array(int)::array_di,
    array(int)::array_uo) is det.
fill_down_step(Throws, !A) :-
    N = array.size(!.A),
    %$omp parallel do schedule(dynamic, 5)
    ( for(I, N - 1, 0, -2) do
        value(Throws, I, V),
        !A ^ unsafe_elem(I) := V
    ).

:- pred fill_down(list(int)::in, array(int)::array_di, array(int)::array_uo)
    is det.
fill_down(Throws, !A) :-
    N = array.size(!.A),
    %$omp parallel do
    ( for(I, N - 1, 0, -1) do
        value(Throws, I, V),
        !A ^ unsafe_elem(I) := V
    ).

:- pred sum(list(int)::in, int::in, int::out) is det.
sum(Throws, N, S) :-
    %$omp parallel do reduction(+)
    ( for(I, 1, N), fromto(0, S0, S1, S) do
        value(Throws, I, V),
        S1 = S0 + V
    ).

    % Throws a string and a list made in the iteration.
:- pred made(int::in, int::out) is det.
made(I, V) :-
    ( if I mod 37 = 5 then
        throw({"iteration " ++ string.int_to_string(I),
            list.map(func(K) = K * I, 1 .. 4)})
    else
        V = I
    ).

:- pred fill_made(array(int)::array_di, array(int)::array_uo) is det.
fill_made(!A) :-
    N = array.size(!.A),
    %$omp parallel do
    ( for(I, 0, N - 1) do
        made(I, V),
        !A ^ unsafe_elem(I) := V
    ).

:- pred total(array(int)::in, int::out) is det.
total(A, T) :- T = array.foldl(int.plus, A, 0).

:- pred run(string::in, pred(array(int), array(int))::in(pred(array_di,
    array_uo) is det), io::di, io::uo) is cc_multi.
run(Name, Fill, !IO) :-
    try(
        ( pred(Total::out) is det :-
            array.init(200, 0, A0),
            Fill(A0, A),
            total(A, Total)
        ), R),
    (
        R = succeeded(T),
        io.format("%s: total %d\n", [s(Name), i(T)], !IO)
    ;
        R = exception(E),
        ( if univ_to_type(E, I) then
            io.format("%s: caught %d\n", [s(Name), i(I)], !IO)
        else if univ_to_type(E, {S, L} : {string, list(int)}) then
            io.format("%s: caught %s %s\n", [s(Name), s(S),
                s(string.join_list(",", list.map(string.int_to_string, L)))],
                !IO)
        else
            io.format("%s: caught something else\n", [s(Name)], !IO)
        )
    ).

main(!IO) :-
    array.init(200, 1, D0),
    doubled(D0, D),
    total(D, DT),
    io.format("doubled: total %d\n", [i(DT)], !IO),
    run("none", fill([]), !IO),
    run("one", fill([77]), !IO),
    run("several", fill([170, 120, 60, 190]), !IO),
    run("dynamic", fill_dynamic([170, 120, 60, 190]), !IO),
    run("down", fill_down([170, 120, 60, 190]), !IO),
    run("chunk", fill_chunk([170, 120, 60, 190]), !IO),
    run("step none", fill_step([]), !IO),
    run("step", fill_step([100, 61, 7, 8]), !IO),
    run("down step none", fill_down_step([]), !IO),
    run("down step", fill_down_step([21, 150, 99]), !IO),
    run("made", fill_made, !IO),
    try(sum([13, 7], 20), R1),
    (
        R1 = succeeded(S),
        io.format("sum: %d\n", [i(S)], !IO)
    ;
        R1 = exception(E1),
        ( if univ_to_type(E1, I1) then
            io.format("sum: caught %d\n", [i(I1)], !IO)
        else
            io.write_string("sum: caught something else\n", !IO)
        )
    ),
    try(sum([], 20), R2),
    ( R2 = succeeded(S2), io.format("sum: %d\n", [i(S2)], !IO)
    ; R2 = exception(_), io.write_string("sum: caught\n", !IO)
    ),
    try(sum([3, 2], 3), R3),
    ( R3 = succeeded(S3), io.format("sum of 3: %d\n", [i(S3)], !IO)
    ; R3 = exception(E3),
        ( if univ_to_type(E3, I3) then
            io.format("sum of 3: caught %d\n", [i(I3)], !IO)
        else
            io.write_string("sum of 3: caught something else\n", !IO)
        )
    ),
    try(sum([1], 0), R4),
    ( R4 = succeeded(S4), io.format("sum of none: %d\n", [i(S4)], !IO)
    ; R4 = exception(_), io.write_string("sum of none: caught\n", !IO)
    ).

% OUTPUT:doubled: total 20300
% OUTPUT-NEXT:none: total 39800
% OUTPUT-NEXT:one: caught 77
% OUTPUT-NEXT:several: caught 60
% OUTPUT-NEXT:dynamic: caught 60
% OUTPUT-NEXT:down: caught 190
% OUTPUT-NEXT:chunk: caught 60
% OUTPUT-NEXT:step none: total 13400
% OUTPUT-NEXT:step: caught 7
% OUTPUT-NEXT:down step none: total 20000
% OUTPUT-NEXT:down step: caught 99
% OUTPUT-NEXT:made: caught iteration 5 5,10,15,20
% OUTPUT-NEXT:sum: caught 7
% OUTPUT-NEXT:sum: 420
% OUTPUT-NEXT:sum of 3: caught 2
% OUTPUT-NEXT:sum of none: 0
% OUTPUT-NOT:{{.}}
