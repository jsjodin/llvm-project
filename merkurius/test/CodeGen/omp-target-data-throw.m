% A throw out of a target data region's goal leaves the region: exceptions jump
% to the innermost try, skipping the region's end, so the runtime releases the
% region's mappings on the way (runtime/exception.cpp, DataRegion). Code
% generation gives the runtime a record of each region, the device and each
% array's pointer and bytes, just before omp.target_data, and takes it back
% just after. Without the release, a leaked mapping would be found present by
% an array that later had the address, which would get no copy to the device
% (omp-target-data-throw-gpu.test).
%
% RUN: merkc -fc1 -fopenmp -fdo-loops -emit-merk -triple x86_64-unknown-linux-gnu %s | FileCheck %s
% RUN: merkc -fdo-loops %s -o %t.sequential && %t.sequential | FileCheck %s --check-prefix=OUTPUT --match-full-lines
% RUN: merkc -O2 -fopenmp -fdo-loops %libomp-flags %s -o %t && %libomp-env %t | FileCheck %s --check-prefix=OUTPUT --match-full-lines

:- module omp_target_data_throw.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is cc_multi.
:- implementation.
:- import_module array, exception, int, list, string.

:- pred add_one(int::in, array(int)::array_di, array(int)::array_uo) is det.
add_one(N, !A) :-
    %$omp target teams distribute parallel do
    ( for(I, 0, N - 1) do
        !A ^ unsafe_elem(I) := (!.A ^ unsafe_elem(I)) + 1
    ).

:- func total(int, array(int)) = int.
:- mode total(in, array_ui) = out is det.
total(N, A) = Sum :-
    %$omp target teams distribute parallel do reduction((+) : Sum)
    ( for(I, 0, N - 1), fromto(0, S0, S1, Sum) do
        S1 = S0 + A ^ unsafe_elem(I)
    ).

% The record: the device, -1 for the default one, the number of arrays, and
% the array's pointer and bytes, its words times 8.
% CHECK-LABEL: merk.proc private @omp_target_data_throw.round_3_0
% CHECK: %[[RECORD:.*]] = llvm.alloca {{.*}} x !llvm.array<6 x i64>
% CHECK: llvm.store {{.*}}, %{{.*}} : i64, !llvm.ptr
% CHECK: merk.array_words
% CHECK: llvm.call @merk_target_data_push(%[[RECORD]]) : (!llvm.ptr) -> ()
% CHECK-NEXT: omp.target_data map_entries(
% CHECK: omp.terminator
% CHECK-NEXT: }
% CHECK-NEXT: llvm.call @merk_target_data_pop(%[[RECORD]]) : (!llvm.ptr) -> ()
:- pred round(int::in, int::in, int::out) is det.
round(N, K, S) :-
    A0 = array.init(N, K),
    some [!A] (
        !:A = A0,
        %$omp target data map(tofrom: A)
        (
            add_one(N, !A),
            ( if K mod 2 = 0 then throw(K) else true )
        ),
        S = total(N, !.A)
    ).

:- pred rounds(int::in, int::in, io::di, io::uo) is cc_multi.
rounds(K, Last, !IO) :-
    ( if K > Last then
        true
    else
        N = 64,
        ( try [] round(N, K, S)
          then io.format("%d: %d\n", [i(K), i(S)], !IO)
          catch E -> io.format("%d: threw %d\n", [i(K), i(E)], !IO)
        ),
        rounds(K + 1, Last, !IO)
    ).

% OUTPUT: 1: 128
% OUTPUT-NEXT: 2: threw 2
% OUTPUT-NEXT: 3: 256
% OUTPUT-NEXT: 4: threw 4
% OUTPUT-NEXT: 5: 384
% OUTPUT-NEXT: 6: threw 6
% OUTPUT-NEXT: 7: 512
% OUTPUT-NEXT: 8: threw 8
main(!IO) :- rounds(1, 8, !IO).
