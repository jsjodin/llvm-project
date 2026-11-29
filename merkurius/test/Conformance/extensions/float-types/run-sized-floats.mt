% DESIGN: Sized floating point types
% Each sized float, float32, float16 and bfloat16: a literal with its
% suffix rounds once to it; its operators round each result to it;
% from_float and cast_from_int round to the nearest value, ties to even, and
% to_float is exact; beyond its range a value is an infinity, and below it
% a subnormal or zero. Its values compare as floats do: 0.0 = -0.0. io.write
% writes one with its suffix, with the fewest digits that read back as the
% same value, as write_T and T_to_string give it without the suffix; an
% infinity has none. Lists, tuples, records' fields and arrays hold them,
% an array packed to the type's width. Its math module has math's functions
% under math's names. The oracle is mmc with stand-ins that round each
% result once to the type (utils/conformance/emulation).
% FLOAT-TYPES: float32 float16 bfloat16
%
% RUN: %instantiate %s float32 %t.float32.d
% RUN: merkc -O0 %t.float32.d/run_sized_floats_float32.m -o %t.float32.0
% RUN: %t.float32.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.float32.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% RUN: merkc -O2 %t.float32.d/run_sized_floats_float32.m -o %t.float32.2
% RUN: %t.float32.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.float32.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% OUTPUT-FLOAT32:1.6
% OUTPUT-FLOAT32-NEXT:0.10000000149011612
% OUTPUT-FLOAT32-NEXT:0.1
% OUTPUT-FLOAT32-NEXT:0.33333334
% OUTPUT-FLOAT32-NEXT:0.5
% OUTPUT-FLOAT32-NEXT:0.33333334
% OUTPUT-FLOAT32-NEXT:[1.5f32, 0.1f32, -2.5f32, 1000.0f32, 100000.0f32, infinity]
% OUTPUT-FLOAT32-NEXT:[1e-05f32, 1e-07f32, 9.99995e-41f32]
% OUTPUT-FLOAT32-NEXT:[3.0f32, 0.2f32]
% OUTPUT-FLOAT32-NEXT:["half", "tenth", "other"]
% OUTPUT-FLOAT32-NEXT:{0.5, 0.5f32}
% OUTPUT-FLOAT32-NEXT:point(1.0f32, 7, 20.0f32)
% OUTPUT-FLOAT32-NEXT:19.0f32
% OUTPUT-FLOAT32-NEXT:array([0.25f32, 0.25f32, 7.5f32, 0.25f32, 0.25f32])
% OUTPUT-FLOAT32-NEXT:8.5f32
% OUTPUT-FLOAT32-NEXT:array([point(1.0f32, 1, 2.0f32), point(3.0f32, 2, 4.0f32)])
% OUTPUT-FLOAT32-NEXT:gt
% OUTPUT-FLOAT32-NEXT:zeros equal
% OUTPUT-FLOAT32-NEXT:'<'
% OUTPUT-FLOAT32-NEXT:2
% OUTPUT-FLOAT32-NEXT:-2
% OUTPUT-FLOAT32-NEXT:3
% OUTPUT-FLOAT32-NEXT:-3
% OUTPUT-FLOAT32-NEXT:2049.0
% OUTPUT-FLOAT32-NEXT:257.0
% OUTPUT-FLOAT32-NEXT:16777216.0
% OUTPUT-FLOAT32-NEXT:-100000.0
% OUTPUT-FLOAT32-NEXT:[3.4028235e+38f32, 1.1754944e-38f32, 1.1920929e-07f32, infinity]
% OUTPUT-FLOAT32-NEXT:[2, 24, -125, 128]
% OUTPUT-FLOAT32-NEXT:infinity
% OUTPUT-FLOAT32-NEXT:3.375
% OUTPUT-FLOAT32-NEXT:0.75
% OUTPUT-FLOAT32-NEXT:{1.5f32, 0.1f32}
% OUTPUT-FLOAT32-NEXT:overflows
% OUTPUT-FLOAT32-NEXT:1.4142135
% OUTPUT-FLOAT32-NEXT:3.1415927
% OUTPUT-FLOAT32-NEXT:2.7182817
% OUTPUT-FLOAT32-NEXT:3.1415927
% OUTPUT-FLOAT32-NEXT:3.0
% OUTPUT-FLOAT32-NEXT:3.875
% OUTPUT-FLOAT32-NEXT:{1000.0f32, 0.0025f32, 300.0f32}
% OUTPUT-FLOAT32-NOT:{{.}}
% RUN: %instantiate %s float16 %t.float16.d
% RUN: merkc -O0 %t.float16.d/run_sized_floats_float16.m -o %t.float16.0
% RUN: %t.float16.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.float16.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% RUN: merkc -O2 %t.float16.d/run_sized_floats_float16.m -o %t.float16.2
% RUN: %t.float16.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.float16.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% OUTPUT-FLOAT16:1.5996094
% OUTPUT-FLOAT16-NEXT:0.0999755859375
% OUTPUT-FLOAT16-NEXT:0.099975586
% OUTPUT-FLOAT16-NEXT:0.33325195
% OUTPUT-FLOAT16-NEXT:0.5
% OUTPUT-FLOAT16-NEXT:0.33325195
% OUTPUT-FLOAT16-NEXT:[1.5f16, 0.099975586f16, -2.5f16, 1000.0f16, infinity, infinity]
% OUTPUT-FLOAT16-NEXT:[1.001358e-05f16, 1.1920929e-07f16, 0.0f16]
% OUTPUT-FLOAT16-NEXT:[3.0f16, 0.19995117f16]
% OUTPUT-FLOAT16-NEXT:["half", "tenth", "other"]
% OUTPUT-FLOAT16-NEXT:{0.5, 0.5f16}
% OUTPUT-FLOAT16-NEXT:point(1.0f16, 7, 20.0f16)
% OUTPUT-FLOAT16-NEXT:19.0f16
% OUTPUT-FLOAT16-NEXT:array([0.25f16, 0.25f16, 7.5f16, 0.25f16, 0.25f16])
% OUTPUT-FLOAT16-NEXT:8.5f16
% OUTPUT-FLOAT16-NEXT:array([point(1.0f16, 1, 2.0f16), point(3.0f16, 2, 4.0f16)])
% OUTPUT-FLOAT16-NEXT:gt
% OUTPUT-FLOAT16-NEXT:zeros equal
% OUTPUT-FLOAT16-NEXT:'<'
% OUTPUT-FLOAT16-NEXT:2
% OUTPUT-FLOAT16-NEXT:-2
% OUTPUT-FLOAT16-NEXT:3
% OUTPUT-FLOAT16-NEXT:-3
% OUTPUT-FLOAT16-NEXT:2048.0
% OUTPUT-FLOAT16-NEXT:257.0
% OUTPUT-FLOAT16-NEXT:infinity
% OUTPUT-FLOAT16-NEXT:-infinity
% OUTPUT-FLOAT16-NEXT:[65504.0f16, 6.1035156e-05f16, 0.0009765625f16, infinity]
% OUTPUT-FLOAT16-NEXT:[2, 11, -13, 16]
% OUTPUT-FLOAT16-NEXT:infinity
% OUTPUT-FLOAT16-NEXT:3.375
% OUTPUT-FLOAT16-NEXT:0.75
% OUTPUT-FLOAT16-NEXT:{1.5f16, 0.099975586f16}
% OUTPUT-FLOAT16-NEXT:overflows
% OUTPUT-FLOAT16-NEXT:1.4140625
% OUTPUT-FLOAT16-NEXT:3.140625
% OUTPUT-FLOAT16-NEXT:2.71875
% OUTPUT-FLOAT16-NEXT:3.140625
% OUTPUT-FLOAT16-NEXT:3.0
% OUTPUT-FLOAT16-NEXT:3.875
% OUTPUT-FLOAT16-NEXT:{1000.0f16, 0.002500534f16, 300.0f16}
% OUTPUT-FLOAT16-NOT:{{.}}
% RUN: %instantiate %s bfloat16 %t.bfloat16.d
% RUN: merkc -O0 %t.bfloat16.d/run_sized_floats_bfloat16.m -o %t.bfloat16.0
% RUN: %t.bfloat16.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.bfloat16.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% RUN: merkc -O2 %t.bfloat16.d/run_sized_floats_bfloat16.m -o %t.bfloat16.2
% RUN: %t.bfloat16.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.bfloat16.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% OUTPUT-BFLOAT16:1.6015625
% OUTPUT-BFLOAT16-NEXT:0.10009765625
% OUTPUT-BFLOAT16-NEXT:0.100097656
% OUTPUT-BFLOAT16-NEXT:0.33398438
% OUTPUT-BFLOAT16-NEXT:0.5
% OUTPUT-BFLOAT16-NEXT:0.33398438
% OUTPUT-BFLOAT16-NEXT:[1.5bf16, 0.100097656bf16, -2.5bf16, 1000.0bf16, 99840.0bf16, infinity]
% OUTPUT-BFLOAT16-NEXT:[1.001358e-05bf16, 1.0011718e-07bf16, 9.18355e-41bf16]
% OUTPUT-BFLOAT16-NEXT:[3.0bf16, 0.20019531bf16]
% OUTPUT-BFLOAT16-NEXT:["half", "tenth", "other"]
% OUTPUT-BFLOAT16-NEXT:{0.5, 0.5bf16}
% OUTPUT-BFLOAT16-NEXT:point(1.0bf16, 7, 20.0bf16)
% OUTPUT-BFLOAT16-NEXT:19.0bf16
% OUTPUT-BFLOAT16-NEXT:array([0.25bf16, 0.25bf16, 7.5bf16, 0.25bf16, 0.25bf16])
% OUTPUT-BFLOAT16-NEXT:8.5bf16
% OUTPUT-BFLOAT16-NEXT:array([point(1.0bf16, 1, 2.0bf16), point(3.0bf16, 2, 4.0bf16)])
% OUTPUT-BFLOAT16-NEXT:gt
% OUTPUT-BFLOAT16-NEXT:zeros equal
% OUTPUT-BFLOAT16-NEXT:'<'
% OUTPUT-BFLOAT16-NEXT:2
% OUTPUT-BFLOAT16-NEXT:-2
% OUTPUT-BFLOAT16-NEXT:3
% OUTPUT-BFLOAT16-NEXT:-3
% OUTPUT-BFLOAT16-NEXT:2048.0
% OUTPUT-BFLOAT16-NEXT:256.0
% OUTPUT-BFLOAT16-NEXT:16777216.0
% OUTPUT-BFLOAT16-NEXT:-99840.0
% OUTPUT-BFLOAT16-NEXT:[3.3895314e+38bf16, 1.1754944e-38bf16, 0.0078125bf16, infinity]
% OUTPUT-BFLOAT16-NEXT:[2, 8, -125, 128]
% OUTPUT-BFLOAT16-NEXT:infinity
% OUTPUT-BFLOAT16-NEXT:3.375
% OUTPUT-BFLOAT16-NEXT:0.75
% OUTPUT-BFLOAT16-NEXT:{1.5bf16, 0.100097656bf16}
% OUTPUT-BFLOAT16-NEXT:overflows
% OUTPUT-BFLOAT16-NEXT:1.4140625
% OUTPUT-BFLOAT16-NEXT:3.140625
% OUTPUT-BFLOAT16-NEXT:2.71875
% OUTPUT-BFLOAT16-NEXT:3.140625
% OUTPUT-BFLOAT16-NEXT:3.0
% OUTPUT-BFLOAT16-NEXT:3.875
% OUTPUT-BFLOAT16-NEXT:{1000.0bf16, 0.0025024414bf16, 300.0bf16}
% OUTPUT-BFLOAT16-NOT:{{.}}

:- module run_sized_floats.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.

:- implementation.
:- import_module array, @TM@, int, list, @MATHM@, string.

:- type point
    --->    point(x :: @T@, n :: int, y :: @T@).

:- func scale(@T@, @T@) = @T@.
scale(K, X) = K * X.

:- func name(@T@) = string.
name(X) = N :-
    ( if X = 0.5@S@ then
        N = "half"
    else if X = 0.1@S@ then
        N = "tenth"
    else
        N = "other"
    ).

:- func sum(array(@T@)) = @T@.
sum(A) = array.foldl(func(X, S) = X + S, A, 0.0@S@).

:- func third(@T@) = @T@.
third(X) = X / 3.0@S@.

main(!IO) :-
    A = 1.5@S@,
    B = 0.1@S@,
    io.write_@T@(A + B, !IO), io.nl(!IO),
    io.write_float(@TO_FLOAT@(B), !IO), io.nl(!IO),
    io.write_@T@(@FROM_FLOAT@(0.1), !IO), io.nl(!IO),
    io.write_@T@(@FROM_FLOAT@(1.0 / 3.0), !IO), io.nl(!IO),
    io.write_string(string.@T@_to_string(third(A)), !IO), io.nl(!IO),
    io.write_@T@(1.0@S@ / 3.0@S@, !IO), io.nl(!IO),
    io.write([A, B, -2.5@S@, 1000.0@S@, 1.0e5@S@, 1.0e39@S@], !IO), io.nl(!IO),
    io.write([1.0e-5@S@, 1.0e-7@S@, 1.0e-40@S@], !IO), io.nl(!IO),
    io.write(list.map(scale(2.0@S@), [A, B]), !IO), io.nl(!IO),
    io.write(list.map(name, [0.5@S@, 0.1@S@, 2.0@S@]), !IO), io.nl(!IO),
    io.write({0.5, 0.5@S@}, !IO), io.nl(!IO),
    P = point(1.0@S@, 7, 20.0@S@),
    io.write(P, !IO), io.nl(!IO),
    io.write(P ^ y - P ^ x, !IO), io.nl(!IO),
    Arr0 = array.init(5, 0.25@S@),
    array.set(2, 7.5@S@, Arr0, Arr),
    io.write(Arr, !IO), io.nl(!IO),
    io.write(sum(Arr), !IO), io.nl(!IO),
    io.write(array.from_list([point(1.0@S@, 1, 2.0@S@),
        point(3.0@S@, 2, 4.0@S@)]) : array(point), !IO), io.nl(!IO),
    ( if A > B then io.write_string("gt\n", !IO)
    else io.write_string("le\n", !IO) ),
    ( if 0.0@S@ = -0.0@S@ then io.write_string("zeros equal\n", !IO)
    else io.write_string("zeros differ\n", !IO) ),
    compare(R, B, A), io.write(R, !IO), io.nl(!IO),
    io.write_int(@T@.truncate_to_int(2.75@S@), !IO), io.nl(!IO),
    io.write_int(@T@.round_to_int(-2.5@S@), !IO), io.nl(!IO),
    io.write_int(@T@.ceiling_to_int(2.25@S@), !IO), io.nl(!IO),
    io.write_int(@T@.floor_to_int(-2.25@S@), !IO), io.nl(!IO),
    io.write_@T@(@FROM_INT@(2049), !IO), io.nl(!IO),
    io.write_@T@(@FROM_INT@(257), !IO), io.nl(!IO),
    io.write_@T@(@FROM_INT@(16777217), !IO), io.nl(!IO),
    io.write_@T@(@FROM_INT@(-100000), !IO), io.nl(!IO),
    Max : @T@ = @T@.max,
    Min : @T@ = @T@.min,
    io.write([Max, Min, @T@.epsilon, @T@.infinity], !IO), io.nl(!IO),
    io.write([@T@.radix, @T@.mantissa_digits, @T@.min_exponent,
        @T@.max_exponent], !IO), io.nl(!IO),
    io.write_@T@(@FROM_FLOAT@(1.0e300), !IO), io.nl(!IO),
    io.write_@T@(@T@.pow(1.5@S@, 3), !IO), io.nl(!IO),
    io.write_@T@(@T@.abs(-0.75@S@), !IO), io.nl(!IO),
    io.write({@T@.max(A, B), @T@.min(A, B)}, !IO), io.nl(!IO),
    ( if @T@.is_infinite(Max * 2.0@S@) then io.write_string("overflows\n", !IO)
    else io.write_string("finite\n", !IO) ),
    io.write_@T@(sqrt(2.0@S@), !IO), io.nl(!IO),
    io.write_@T@(@MATH@.pi, !IO), io.nl(!IO),
    io.write_@T@(@MATH@.e, !IO), io.nl(!IO),
    io.write_@T@(atan2(1.0@S@, 1.0@S@) * 4.0@S@, !IO), io.nl(!IO),
    io.write_@T@(log(2.0@S@, 8.0@S@), !IO), io.nl(!IO),
    io.write_@T@(fma(1.5@S@, 2.5@S@, 0.125@S@), !IO), io.nl(!IO),
    io.write({1e+3@S@, 2.5e-3@S@, 3.0E2@S@}, !IO), io.nl(!IO).
