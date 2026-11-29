% DESIGN: Loops / Atomic updates of array elements
% DESIGN: Sized floating point types
% Atomic updates and captures of array elements in a target teams
% distribute parallel do loop, the elements of each floating point type.
% float and float32 are updated by the atomic instructions; a 16-bit type,
% narrower than any, in a compare-and-swap loop on the word that holds it,
% as the backend expands it. Each element's updates commute and are exact
% in every type, ints below 256 and powers of two, so the threads' order
% cannot show; each capture's value is an index used once.
% MERKC-FLAGS: -fdo-loops -fopenmp
% TRANSLATION: Inputs/atomic_floats_translation.mt
%
% REQUIRES: libomp
% RUN: %instantiate %s float %t.float.d
% RUN: merkc -O0 -fdo-loops -fopenmp %t.float.d/run_atomic_floats_float.m %libomp-flags -o %t.float.0
% RUN: %libomp-env OMP_NUM_THREADS=4 %t.float.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT --match-full-lines --strict-whitespace
% RUN: %libomp-env OMP_NUM_THREADS=4 MERK_GC_EVERY_ALLOC=1 %t.float.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fdo-loops -fopenmp %t.float.d/run_atomic_floats_float.m %libomp-flags -o %t.float.2
% RUN: %libomp-env OMP_NUM_THREADS=4 %t.float.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT --match-full-lines --strict-whitespace
% RUN: %libomp-env OMP_NUM_THREADS=4 MERK_GC_EVERY_ALLOC=1 %t.float.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT --match-full-lines --strict-whitespace
% RUN: merkc -O0 -fdo-loops %t.float.d/run_atomic_floats_float.m -o %t.float.0s
% RUN: %t.float.0s 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fdo-loops %t.float.d/run_atomic_floats_float.m -o %t.float.2s
% RUN: %t.float.2s 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT --match-full-lines --strict-whitespace
% OUTPUT-FLOAT:array([200.0, 200.0, 200.0, 4096.0, -200.0])
% OUTPUT-FLOAT-NEXT:array([100.0, 100.0])
% OUTPUT-FLOAT-NEXT:10000
% OUTPUT-FLOAT-NEXT:9900
% OUTPUT-FLOAT-NOT:{{.}}
% RUN: %instantiate %s float32 %t.float32.d
% RUN: merkc -O0 -fdo-loops -fopenmp %t.float32.d/run_atomic_floats_float32.m %libomp-flags -o %t.float32.0
% RUN: %libomp-env OMP_NUM_THREADS=4 %t.float32.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% RUN: %libomp-env OMP_NUM_THREADS=4 MERK_GC_EVERY_ALLOC=1 %t.float32.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fdo-loops -fopenmp %t.float32.d/run_atomic_floats_float32.m %libomp-flags -o %t.float32.2
% RUN: %libomp-env OMP_NUM_THREADS=4 %t.float32.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% RUN: %libomp-env OMP_NUM_THREADS=4 MERK_GC_EVERY_ALLOC=1 %t.float32.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% RUN: merkc -O0 -fdo-loops %t.float32.d/run_atomic_floats_float32.m -o %t.float32.0s
% RUN: %t.float32.0s 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fdo-loops %t.float32.d/run_atomic_floats_float32.m -o %t.float32.2s
% RUN: %t.float32.2s 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% OUTPUT-FLOAT32:array([200.0f32, 200.0f32, 200.0f32, 4096.0f32, -200.0f32])
% OUTPUT-FLOAT32-NEXT:array([100.0f32, 100.0f32])
% OUTPUT-FLOAT32-NEXT:10000
% OUTPUT-FLOAT32-NEXT:9900
% OUTPUT-FLOAT32-NOT:{{.}}
% RUN: %instantiate %s float16 %t.float16.d
% RUN: merkc -O0 -fdo-loops -fopenmp %t.float16.d/run_atomic_floats_float16.m %libomp-flags -o %t.float16.0
% RUN: %libomp-env OMP_NUM_THREADS=4 %t.float16.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% RUN: %libomp-env OMP_NUM_THREADS=4 MERK_GC_EVERY_ALLOC=1 %t.float16.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fdo-loops -fopenmp %t.float16.d/run_atomic_floats_float16.m %libomp-flags -o %t.float16.2
% RUN: %libomp-env OMP_NUM_THREADS=4 %t.float16.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% RUN: %libomp-env OMP_NUM_THREADS=4 MERK_GC_EVERY_ALLOC=1 %t.float16.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% RUN: merkc -O0 -fdo-loops %t.float16.d/run_atomic_floats_float16.m -o %t.float16.0s
% RUN: %t.float16.0s 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fdo-loops %t.float16.d/run_atomic_floats_float16.m -o %t.float16.2s
% RUN: %t.float16.2s 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% OUTPUT-FLOAT16:array([200.0f16, 200.0f16, 200.0f16, 4096.0f16, -200.0f16])
% OUTPUT-FLOAT16-NEXT:array([100.0f16, 100.0f16])
% OUTPUT-FLOAT16-NEXT:10000
% OUTPUT-FLOAT16-NEXT:9900
% OUTPUT-FLOAT16-NOT:{{.}}
% RUN: %instantiate %s bfloat16 %t.bfloat16.d
% RUN: merkc -O0 -fdo-loops -fopenmp %t.bfloat16.d/run_atomic_floats_bfloat16.m %libomp-flags -o %t.bfloat16.0
% RUN: %libomp-env OMP_NUM_THREADS=4 %t.bfloat16.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% RUN: %libomp-env OMP_NUM_THREADS=4 MERK_GC_EVERY_ALLOC=1 %t.bfloat16.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fdo-loops -fopenmp %t.bfloat16.d/run_atomic_floats_bfloat16.m %libomp-flags -o %t.bfloat16.2
% RUN: %libomp-env OMP_NUM_THREADS=4 %t.bfloat16.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% RUN: %libomp-env OMP_NUM_THREADS=4 MERK_GC_EVERY_ALLOC=1 %t.bfloat16.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% RUN: merkc -O0 -fdo-loops %t.bfloat16.d/run_atomic_floats_bfloat16.m -o %t.bfloat16.0s
% RUN: %t.bfloat16.0s 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fdo-loops %t.bfloat16.d/run_atomic_floats_bfloat16.m -o %t.bfloat16.2s
% RUN: %t.bfloat16.2s 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% OUTPUT-BFLOAT16:array([200.0bf16, 200.0bf16, 200.0bf16, 4096.0bf16, -200.0bf16])
% OUTPUT-BFLOAT16-NEXT:array([100.0bf16, 100.0bf16])
% OUTPUT-BFLOAT16-NEXT:10000
% OUTPUT-BFLOAT16-NEXT:9900
% OUTPUT-BFLOAT16-NOT:{{.}}
:- module run_atomic_floats.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module array, @TM@, int, list.

    % Element K of 0 to 2 counts the Is with I mod 3 = K, element 3 is
    % doubled twelve times and element 4 counts down the Is of element 0.
:- pred bins(int::in, array(@T@)::array_di, array(@T@)::array_uo) is det.
bins(N, !B) :-
    %$omp target teams distribute parallel do
    ( for(I, 0, N - 1) do
        add_one(I mod 3, !B),
        ( if I < 12 then
            %$omp atomic update
            !B ^ elem(3) := !.B ^ elem(3) * 2.0@S@
        else
            true
        ),
        ( if I mod 3 = 0 then
            %$omp atomic
            !B ^ elem(4) := !.B ^ elem(4) - 1.0@S@
        else
            true
        )
    ).

:- pred add_one(int::in, array(@T@)::array_di, array(@T@)::array_uo) is det.
add_one(K, !B) :-
    %$omp atomic update
    !B ^ elem(K) := 1.0@S@ + !.B ^ elem(K).

    % Each odd I is put in Odds at the index a capture of the count's old
    % value gives, and each even I in Evens at the one before its new value.
:- pred places(int::in, array(@T@)::array_di, array(@T@)::array_uo,
    array(int)::array_di, array(int)::array_uo,
    array(int)::array_di, array(int)::array_uo) is det.
places(N, !C, !Odds, !Evens) :-
    %$omp target teams distribute parallel do
    ( for(I, 0, N - 1) do
        ( if I mod 2 = 1 then
            %$omp atomic capture
            ( Old = !.C ^ elem(0), !C ^ elem(0) := Old + 1.0@S@ ),
            !Odds ^ elem(@T@.truncate_to_int(Old)) := I
        else
            %$omp atomic capture
            ( !C ^ elem(1) := !.C ^ elem(1) + 1.0@S@, New = !.C ^ elem(1) ),
            !Evens ^ elem(@T@.truncate_to_int(New) - 1) := I
        )
    ).

main(!IO) :-
    bins(600, array.init(5, 0.0@S@) ^ elem(3) := 1.0@S@, B),
    io.write(B, !IO), io.nl(!IO),
    N = 200,
    places(N, array.init(2, 0.0@S@), C, array.init(N / 2, -1), Odds,
        array.init(N / 2, -1), Evens),
    io.write(C, !IO), io.nl(!IO),
    io.write_int(list.foldl(int.plus, array.to_list(Odds), 0), !IO),
    io.nl(!IO),
    io.write_int(list.foldl(int.plus, array.to_list(Evens), 0), !IO),
    io.nl(!IO).
