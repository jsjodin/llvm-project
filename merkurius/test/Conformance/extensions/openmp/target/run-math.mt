% DESIGN: Target regions
% DESIGN: Sized floating point types
% The math library's functions in target regions, cbrt, a Merkurius
% extension, among them, for each floating point type, on arguments whose results are exact, so that every library, the
% host's and the device's, gives the same: a function of math or of a sized
% float's math module is code generation's math operation after the
% library's domain check, an intrinsic or a call of libm's function
% (docs/INPROGRESS.md, Math on the GPU). The arguments come from outside the
% regions, so that nothing folds them. It is a template, run for each
% floating point type.
% MERKC-FLAGS: -fopenmp
%
% REQUIRES: libomp
% RUN: %instantiate %s float %t.float.d
% RUN: merkc -O0 -fopenmp %t.float.d/run_math_float.m %libomp-flags -o %t.float.0
% RUN: %libomp-env OMP_NUM_THREADS=4 %t.float.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT --match-full-lines --strict-whitespace
% RUN: %libomp-env OMP_NUM_THREADS=4 MERK_GC_EVERY_ALLOC=1 %t.float.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fopenmp %t.float.d/run_math_float.m %libomp-flags -o %t.float.2
% RUN: %libomp-env OMP_NUM_THREADS=4 %t.float.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT --match-full-lines --strict-whitespace
% RUN: %libomp-env OMP_NUM_THREADS=4 MERK_GC_EVERY_ALLOC=1 %t.float.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT --match-full-lines --strict-whitespace
% RUN: merkc -O0 %t.float.d/run_math_float.m -o %t.float.0s
% RUN: %t.float.0s 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT --match-full-lines --strict-whitespace
% RUN: merkc -O2 %t.float.d/run_math_float.m -o %t.float.2s
% RUN: %t.float.2s 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT --match-full-lines --strict-whitespace
% OUTPUT-FLOAT:1.5
% OUTPUT-FLOAT-NEXT:8.0
% OUTPUT-FLOAT-NEXT:1.0
% OUTPUT-FLOAT-NEXT:8.25
% OUTPUT-FLOAT-NEXT:10.5
% OUTPUT-FLOAT-NEXT:3.141592653589793
% OUTPUT-FLOAT-NEXT:2.718281828459045
% OUTPUT-FLOAT-NEXT:2.0
% OUTPUT-FLOAT-NEXT:0.0
% OUTPUT-FLOAT-NEXT:2.0
% OUTPUT-FLOAT-NEXT:3.0
% OUTPUT-FLOAT-NEXT:3.0
% OUTPUT-FLOAT-NEXT:1.0
% OUTPUT-FLOAT-NEXT:0.0
% OUTPUT-FLOAT-NEXT:1.0
% OUTPUT-FLOAT-NEXT:0.0
% OUTPUT-FLOAT-NEXT:0.0
% OUTPUT-FLOAT-NEXT:0.0
% OUTPUT-FLOAT-NEXT:0.0
% OUTPUT-FLOAT-NEXT:0.0
% OUTPUT-FLOAT-NEXT:0.0
% OUTPUT-FLOAT-NEXT:1.0
% OUTPUT-FLOAT-NEXT:0.0
% OUTPUT-FLOAT-NEXT:0.0
% OUTPUT-FLOAT-NEXT:0.0
% OUTPUT-FLOAT-NEXT:3.0
% OUTPUT-FLOAT-NEXT:2.0
% OUTPUT-FLOAT-NEXT:3.0
% OUTPUT-FLOAT-NEXT:2.0
% OUTPUT-FLOAT-NEXT:-2.0
% OUTPUT-FLOAT-NEXT:-3.0
% OUTPUT-FLOAT-NEXT:-2.0
% OUTPUT-FLOAT-NEXT:-2.0
% OUTPUT-FLOAT-NOT:{{.}}
% RUN: %instantiate %s float32 %t.float32.d
% RUN: merkc -O0 -fopenmp %t.float32.d/run_math_float32.m %libomp-flags -o %t.float32.0
% RUN: %libomp-env OMP_NUM_THREADS=4 %t.float32.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% RUN: %libomp-env OMP_NUM_THREADS=4 MERK_GC_EVERY_ALLOC=1 %t.float32.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fopenmp %t.float32.d/run_math_float32.m %libomp-flags -o %t.float32.2
% RUN: %libomp-env OMP_NUM_THREADS=4 %t.float32.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% RUN: %libomp-env OMP_NUM_THREADS=4 MERK_GC_EVERY_ALLOC=1 %t.float32.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% RUN: merkc -O0 %t.float32.d/run_math_float32.m -o %t.float32.0s
% RUN: %t.float32.0s 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% RUN: merkc -O2 %t.float32.d/run_math_float32.m -o %t.float32.2s
% RUN: %t.float32.2s 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% OUTPUT-FLOAT32:1.5
% OUTPUT-FLOAT32-NEXT:8.0
% OUTPUT-FLOAT32-NEXT:1.0
% OUTPUT-FLOAT32-NEXT:8.25
% OUTPUT-FLOAT32-NEXT:10.5
% OUTPUT-FLOAT32-NEXT:3.1415927
% OUTPUT-FLOAT32-NEXT:2.7182817
% OUTPUT-FLOAT32-NEXT:2.0
% OUTPUT-FLOAT32-NEXT:0.0
% OUTPUT-FLOAT32-NEXT:2.0
% OUTPUT-FLOAT32-NEXT:3.0
% OUTPUT-FLOAT32-NEXT:3.0
% OUTPUT-FLOAT32-NEXT:1.0
% OUTPUT-FLOAT32-NEXT:0.0
% OUTPUT-FLOAT32-NEXT:1.0
% OUTPUT-FLOAT32-NEXT:0.0
% OUTPUT-FLOAT32-NEXT:0.0
% OUTPUT-FLOAT32-NEXT:0.0
% OUTPUT-FLOAT32-NEXT:0.0
% OUTPUT-FLOAT32-NEXT:0.0
% OUTPUT-FLOAT32-NEXT:0.0
% OUTPUT-FLOAT32-NEXT:1.0
% OUTPUT-FLOAT32-NEXT:0.0
% OUTPUT-FLOAT32-NEXT:0.0
% OUTPUT-FLOAT32-NEXT:0.0
% OUTPUT-FLOAT32-NEXT:3.0
% OUTPUT-FLOAT32-NEXT:2.0
% OUTPUT-FLOAT32-NEXT:3.0
% OUTPUT-FLOAT32-NEXT:2.0
% OUTPUT-FLOAT32-NEXT:-2.0
% OUTPUT-FLOAT32-NEXT:-3.0
% OUTPUT-FLOAT32-NEXT:-2.0
% OUTPUT-FLOAT32-NEXT:-2.0
% OUTPUT-FLOAT32-NOT:{{.}}
% RUN: %instantiate %s float16 %t.float16.d
% RUN: merkc -O0 -fopenmp %t.float16.d/run_math_float16.m %libomp-flags -o %t.float16.0
% RUN: %libomp-env OMP_NUM_THREADS=4 %t.float16.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% RUN: %libomp-env OMP_NUM_THREADS=4 MERK_GC_EVERY_ALLOC=1 %t.float16.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fopenmp %t.float16.d/run_math_float16.m %libomp-flags -o %t.float16.2
% RUN: %libomp-env OMP_NUM_THREADS=4 %t.float16.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% RUN: %libomp-env OMP_NUM_THREADS=4 MERK_GC_EVERY_ALLOC=1 %t.float16.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% RUN: merkc -O0 %t.float16.d/run_math_float16.m -o %t.float16.0s
% RUN: %t.float16.0s 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% RUN: merkc -O2 %t.float16.d/run_math_float16.m -o %t.float16.2s
% RUN: %t.float16.2s 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% OUTPUT-FLOAT16:1.5
% OUTPUT-FLOAT16-NEXT:8.0
% OUTPUT-FLOAT16-NEXT:1.0
% OUTPUT-FLOAT16-NEXT:8.25
% OUTPUT-FLOAT16-NEXT:10.5
% OUTPUT-FLOAT16-NEXT:3.140625
% OUTPUT-FLOAT16-NEXT:2.71875
% OUTPUT-FLOAT16-NEXT:2.0
% OUTPUT-FLOAT16-NEXT:0.0
% OUTPUT-FLOAT16-NEXT:2.0
% OUTPUT-FLOAT16-NEXT:3.0
% OUTPUT-FLOAT16-NEXT:3.0
% OUTPUT-FLOAT16-NEXT:1.0
% OUTPUT-FLOAT16-NEXT:0.0
% OUTPUT-FLOAT16-NEXT:1.0
% OUTPUT-FLOAT16-NEXT:0.0
% OUTPUT-FLOAT16-NEXT:0.0
% OUTPUT-FLOAT16-NEXT:0.0
% OUTPUT-FLOAT16-NEXT:0.0
% OUTPUT-FLOAT16-NEXT:0.0
% OUTPUT-FLOAT16-NEXT:0.0
% OUTPUT-FLOAT16-NEXT:1.0
% OUTPUT-FLOAT16-NEXT:0.0
% OUTPUT-FLOAT16-NEXT:0.0
% OUTPUT-FLOAT16-NEXT:0.0
% OUTPUT-FLOAT16-NEXT:3.0
% OUTPUT-FLOAT16-NEXT:2.0
% OUTPUT-FLOAT16-NEXT:3.0
% OUTPUT-FLOAT16-NEXT:2.0
% OUTPUT-FLOAT16-NEXT:-2.0
% OUTPUT-FLOAT16-NEXT:-3.0
% OUTPUT-FLOAT16-NEXT:-2.0
% OUTPUT-FLOAT16-NEXT:-2.0
% OUTPUT-FLOAT16-NOT:{{.}}
% RUN: %instantiate %s bfloat16 %t.bfloat16.d
% RUN: merkc -O0 -fopenmp %t.bfloat16.d/run_math_bfloat16.m %libomp-flags -o %t.bfloat16.0
% RUN: %libomp-env OMP_NUM_THREADS=4 %t.bfloat16.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% RUN: %libomp-env OMP_NUM_THREADS=4 MERK_GC_EVERY_ALLOC=1 %t.bfloat16.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fopenmp %t.bfloat16.d/run_math_bfloat16.m %libomp-flags -o %t.bfloat16.2
% RUN: %libomp-env OMP_NUM_THREADS=4 %t.bfloat16.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% RUN: %libomp-env OMP_NUM_THREADS=4 MERK_GC_EVERY_ALLOC=1 %t.bfloat16.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% RUN: merkc -O0 %t.bfloat16.d/run_math_bfloat16.m -o %t.bfloat16.0s
% RUN: %t.bfloat16.0s 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% RUN: merkc -O2 %t.bfloat16.d/run_math_bfloat16.m -o %t.bfloat16.2s
% RUN: %t.bfloat16.2s 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% OUTPUT-BFLOAT16:1.5
% OUTPUT-BFLOAT16-NEXT:8.0
% OUTPUT-BFLOAT16-NEXT:1.0
% OUTPUT-BFLOAT16-NEXT:8.25
% OUTPUT-BFLOAT16-NEXT:10.5
% OUTPUT-BFLOAT16-NEXT:3.140625
% OUTPUT-BFLOAT16-NEXT:2.71875
% OUTPUT-BFLOAT16-NEXT:2.0
% OUTPUT-BFLOAT16-NEXT:0.0
% OUTPUT-BFLOAT16-NEXT:2.0
% OUTPUT-BFLOAT16-NEXT:3.0
% OUTPUT-BFLOAT16-NEXT:3.0
% OUTPUT-BFLOAT16-NEXT:1.0
% OUTPUT-BFLOAT16-NEXT:0.0
% OUTPUT-BFLOAT16-NEXT:1.0
% OUTPUT-BFLOAT16-NEXT:0.0
% OUTPUT-BFLOAT16-NEXT:0.0
% OUTPUT-BFLOAT16-NEXT:0.0
% OUTPUT-BFLOAT16-NEXT:0.0
% OUTPUT-BFLOAT16-NEXT:0.0
% OUTPUT-BFLOAT16-NEXT:0.0
% OUTPUT-BFLOAT16-NEXT:1.0
% OUTPUT-BFLOAT16-NEXT:0.0
% OUTPUT-BFLOAT16-NEXT:0.0
% OUTPUT-BFLOAT16-NEXT:0.0
% OUTPUT-BFLOAT16-NEXT:3.0
% OUTPUT-BFLOAT16-NEXT:2.0
% OUTPUT-BFLOAT16-NEXT:3.0
% OUTPUT-BFLOAT16-NEXT:2.0
% OUTPUT-BFLOAT16-NEXT:-2.0
% OUTPUT-BFLOAT16-NEXT:-3.0
% OUTPUT-BFLOAT16-NEXT:-2.0
% OUTPUT-BFLOAT16-NEXT:-2.0
% OUTPUT-BFLOAT16-NOT:{{.}}
:- module run_math.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module @TM@, @MATHM@.

:- pred powers(@T@::in, @T@::in, @T@::in, @T@::out, @T@::out, @T@::out,
    @T@::out, @T@::out, @T@::out, @T@::out, @T@::out) is det.
powers(X, Two, Three, Sqrt, Pow, Exp, Fma, Unchecked, Pi, E, Cbrt) :-
    %$omp target
    (
        Sqrt = @MATH@.sqrt(X),
        Pow = @MATH@.pow(Two, Three),
        Exp = @MATH@.exp(Two - Two),
        Fma = @MATH@.fma(Two, Three, X),
        Unchecked = @MATH@.unchecked_sqrt(X) + @MATH@.unchecked_pow(Three, Two),
        Pi = @MATH@.pi,
        E = @MATH@.e,
        Cbrt = @MATH@.cbrt(Two * Two * Two)
    ).

:- pred logs(@T@::in, @T@::in, @T@::out, @T@::out, @T@::out, @T@::out,
    @T@::out) is det.
logs(One, Eight, Ln, Log10, Log2, Log, Unchecked) :-
    %$omp target
    (
        Ln = @MATH@.ln(One),
        Log10 = @MATH@.log10(One * 100.0@S@),
        Log2 = @MATH@.log2(Eight),
        Log = @MATH@.log(One + One, Eight),
        Unchecked = @MATH@.unchecked_ln(One) + @MATH@.unchecked_log10(One) +
            @MATH@.unchecked_log2(One) + @MATH@.unchecked_log(Eight, Eight)
    ).

:- pred trig(@T@::in, @T@::in, @T@::out, @T@::out, @T@::out, @T@::out,
    @T@::out, @T@::out, @T@::out, @T@::out, @T@::out, @T@::out, @T@::out,
    @T@::out) is det.
trig(Zero, One, Sin, Cos, Tan, Asin, Acos, Atan, Atan2, Sinh, Cosh, Tanh,
        UncheckedAsin, UncheckedAcos) :-
    %$omp target
    (
        Sin = @MATH@.sin(Zero),
        Cos = @MATH@.cos(Zero),
        Tan = @MATH@.tan(Zero),
        Asin = @MATH@.asin(Zero),
        Acos = @MATH@.acos(One),
        Atan = @MATH@.atan(Zero),
        Atan2 = @MATH@.atan2(Zero, One),
        Sinh = @MATH@.sinh(Zero),
        Cosh = @MATH@.cosh(Zero),
        Tanh = @MATH@.tanh(Zero),
        UncheckedAsin = @MATH@.unchecked_asin(Zero),
        UncheckedAcos = @MATH@.unchecked_acos(One)
    ).

:- pred rounding(@T@::in, @T@::out, @T@::out, @T@::out, @T@::out, @T@::out,
    @T@::out, @T@::out, @T@::out) is det.
rounding(X, C, F, R, T, NC, NF, NR, NT) :-
    %$omp target
    (
        C = @MATH@.ceiling(X),
        F = @MATH@.floor(X),
        R = @MATH@.round(X),
        T = @MATH@.truncate(X),
        NC = @MATH@.ceiling(-X),
        NF = @MATH@.floor(-X),
        NR = @MATH@.round(-X),
        NT = @MATH@.truncate(-X)
    ).

:- pred w(@T@::in, io::di, io::uo) is det.
w(X, !IO) :-
    io.write_@T@(X, !IO),
    io.nl(!IO).

main(!IO) :-
    powers(2.25@S@, 2.0@S@, 3.0@S@, Sqrt, Pow, Exp, Fma, Unchecked, Pi, E,
        Cbrt),
    w(Sqrt, !IO), w(Pow, !IO), w(Exp, !IO), w(Fma, !IO), w(Unchecked, !IO),
    w(Pi, !IO), w(E, !IO), w(Cbrt, !IO),
    logs(1.0@S@, 8.0@S@, Ln, Log10, Log2, Log, UncheckedLog),
    w(Ln, !IO), w(Log10, !IO), w(Log2, !IO), w(Log, !IO),
    w(UncheckedLog, !IO),
    trig(0.0@S@, 1.0@S@, Sin, Cos, Tan, Asin, Acos, Atan, Atan2, Sinh, Cosh,
        Tanh, UncheckedAsin, UncheckedAcos),
    w(Sin, !IO), w(Cos, !IO), w(Tan, !IO), w(Asin, !IO), w(Acos, !IO),
    w(Atan, !IO), w(Atan2, !IO), w(Sinh, !IO), w(Cosh, !IO), w(Tanh, !IO),
    w(UncheckedAsin, !IO), w(UncheckedAcos, !IO),
    rounding(2.5@S@, C, F, R, T, NC, NF, NR, NT),
    w(C, !IO), w(F, !IO), w(R, !IO), w(T, !IO),
    w(NC, !IO), w(NF, !IO), w(NR, !IO), w(NT, !IO).
