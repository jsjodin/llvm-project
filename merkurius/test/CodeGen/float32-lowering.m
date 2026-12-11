% float32's lowering (docs/INPROGRESS.md, Sized floating point types): a
% float32 is MLIR's f32 and LLVM's float, its arithmetic and comparisons
% are f32's, unary minus is 0.0 - X, as float's is, division checks for
% zero, and to_float extends it. An array of float32 is packed, width code
% 3, 4 bytes to an element, which a load and a store of a known element
% type read and write as floats; the value that array.init fills it with
% goes to the runtime as its bits in a word. Elements are not padded: the
% second is 4 bytes after the first. Its descriptor's kind is
% Float32, the last. A field of a cell is CodeGen/float32-fields.m's.
%
% RUN: merkc -fc1 -emit-merk -triple x86_64-unknown-linux-gnu %s | FileCheck %s --check-prefix=MERK
% RUN: merkc -fc1 -emit-llvm -triple x86_64-unknown-linux-gnu %s -o - | FileCheck %s --check-prefix=LLVM
% RUN: merkc -O0 %s -o %t0 && %t0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -O2 %s -o %t2 && %t2 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t2 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace

% MERK-LABEL: merk.proc private @float32_lowering.half_f0_0() -> f32
% MERK-NEXT: merk.constant 5.000000e-01 : f32
% MERK-LABEL: merk.proc private @float32_lowering.axpy_f3_0(%arg0: f32, %arg1: f32, %arg2: f32) -> f32
% MERK-NEXT: %[[P:.*]] = arith.mulf %arg0, %arg1 : f32
% MERK-NEXT: arith.addf %[[P]], %arg2 : f32
% MERK-LABEL: merk.proc private @float32_lowering.negate_f1_0(%arg0: f32) -> f32
% MERK-NEXT: %[[Z:.*]] = arith.constant 0.000000e+00 : f32
% MERK-NEXT: arith.subf %[[Z]], %arg0 : f32
% MERK-LABEL: merk.proc private @float32_lowering.ratio_f2_0(%arg0: f32, %arg1: f32) -> f32
% MERK-NEXT: %[[Z:.*]] = arith.constant 0.000000e+00 : f32
% MERK-NEXT: %[[IS:.*]] = arith.cmpf oeq, %arg1, %[[Z]] : f32
% MERK-NEXT: merk.throw_if %[[IS]], "domain_error(\22float32.\\'/\\': division by zero\22)"
% MERK-NEXT: arith.divf %arg0, %arg1 : f32
% MERK-LABEL: merk.proc private @float32_lowering.less_2_0(%arg0: f32, %arg1: f32)
% MERK-NEXT: arith.cmpf olt, %arg0, %arg1 : f32
% MERK-LABEL: merk.proc private @float32_lowering.widen_f1_0(%arg0: f32) -> f64
% MERK-NEXT: arith.extf %arg0 : f32 to f64
% MERK-LABEL: merk.proc private @float32_lowering.make_f1_0(%arg0: i64) -> !merk.array<f32>
% MERK: merk.array_new %arg0, %{{.*}} : f32 -> <f32>
% MERK-LABEL: merk.proc private @float32_lowering.scale_3_0(
% MERK: merk.array_get %arg1[%arg0] : <f32> -> f32
% MERK: merk.array_set %arg1[%arg0], %{{.*}} : <f32>, f32
% MERK: merk.type_ctor "float32/0" module "" name "float32" kind "float32"

% The descriptor's kind, Float32, is 22.
% LLVM: @"merk.type_ctor.float32/0" = linkonce_odr constant {{.*}} { i8 22,

% LLVM-LABEL: define {{.*}} float @float32_lowering.half_f0_0()
% LLVM-NEXT: ret float 5.000000e-01
% LLVM-LABEL: define {{.*}} float @float32_lowering.axpy_f3_0(float %0, float %1, float %2)
% LLVM-NEXT: %[[P:.*]] = fmul float %0, %1
% LLVM-NEXT: fadd float %[[P]], %2
% LLVM-LABEL: define {{.*}} float @float32_lowering.negate_f1_0(float %0)
% LLVM-NEXT: fsub float 0.000000e+00, %0
% LLVM-LABEL: define {{.*}} float @float32_lowering.ratio_f2_0(float %0, float %1)
% LLVM-NEXT: fcmp oeq float %1, 0.000000e+00
% LLVM: fdiv float %0, %1
% LLVM-LABEL: define {{.*}} double @float32_lowering.widen_f1_0(float %0)
% LLVM-NEXT: fpext float %0 to double

% array.init's value as its bits in a word, and the width code 3.
% LLVM-LABEL: define {{.*}} @float32_lowering.make_f1_0(i64 %0)
% LLVM: %[[BITS:.*]] = bitcast float %{{.*}} to i32
% LLVM-NEXT: %[[WORD:.*]] = zext i32 %[[BITS]] to i64
% LLVM-NEXT: %[[PTR:.*]] = inttoptr i64 %[[WORD]] to ptr addrspace(1)
% LLVM-NEXT: call ptr addrspace(1) @merk_array_new(i64 %0, ptr addrspace(1) %[[PTR]], i64 3)

% An element 4 bytes after the header's word, loaded and stored as a float.
% LLVM-LABEL: define {{.*}} @float32_lowering.scale_3_0(
% LLVM: %[[E:.*]] = getelementptr i8, ptr addrspace(1) %1, i64 8
% LLVM-NEXT: %[[AT:.*]] = getelementptr [4 x i8], ptr addrspace(1) %[[E]], i64 %0
% LLVM-NEXT: %[[X:.*]] = load float, ptr addrspace(1) %[[AT]], align 4
% LLVM-NEXT: %[[Y:.*]] = fmul float %[[X]], 2.000000e+00
% LLVM: store float %[[Y]], ptr addrspace(1) %{{.*}}, align 4
% LLVM-LABEL: define {{.*}} float @float32_lowering.second_f1_0(
% LLVM: %[[E:.*]] = getelementptr i8, ptr addrspace(1) %0, i64 8
% LLVM-NEXT: %[[AT:.*]] = getelementptr i8, ptr addrspace(1) %[[E]], i64 4
% LLVM-NEXT: load float, ptr addrspace(1) %[[AT]], align 4

% OUTPUT:2.5
% OUTPUT-NEXT:-0.5
% OUTPUT-NEXT:0.33333334
% OUTPUT-NEXT:"less"
% OUTPUT-NEXT:0.10000000149011612
% OUTPUT-NEXT:1.0
% OUTPUT-NEXT:array([1.0f32, 1.0f32, 1.0f32])
% OUTPUT-NEXT:[2.5f32, 3.5f32]
% OUTPUT-NOT:{{.}}

:- module float32_lowering.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module array, float, float32, int, list.

:- func half = float32.
:- pragma no_inline(half/0).
half = 0.5f32.

:- func axpy(float32, float32, float32) = float32.
:- pragma no_inline(axpy/3).
axpy(A, X, Y) = A * X + Y.

:- func negate(float32) = float32.
:- pragma no_inline(negate/1).
negate(X) = -X.

:- func ratio(float32, float32) = float32.
:- pragma no_inline(ratio/2).
ratio(X, Y) = X / Y.

:- pred less(float32::in, float32::in) is semidet.
:- pragma no_inline(less/2).
less(X, Y) :- X < Y.

:- func widen(float32) = float.
:- pragma no_inline(widen/1).
widen(X) = float32.to_float(X).

:- func make(int) = array(float32).
:- mode make(in) = array_uo is det.
:- pragma no_inline(make/1).
make(N) = array.init(N, half).

:- func second(array(float32)) = float32.
:- pragma no_inline(second/1).
second(A) = array.lookup(A, 1).

:- pred scale(int::in, array(float32)::array_di, array(float32)::array_uo)
    is det.
:- pragma no_inline(scale/3).
scale(I, !A) :-
    ( if I < array.size(!.A) then
        !A ^ elem(I) := !.A ^ elem(I) * 2.0f32,
        scale(I + 1, !A)
    else
        true
    ).

:- func boxed(float32) = list(float32).
:- pragma no_inline(boxed/1).
boxed(X) = [X, X + 1.0f32].

main(!IO) :-
    io.write_float32(axpy(half, 3.0f32, 1.0f32), !IO), io.nl(!IO),
    io.write_float32(negate(half), !IO), io.nl(!IO),
    io.write_float32(ratio(1.0f32, 3.0f32), !IO), io.nl(!IO),
    io.write_line(( if less(half, 1.0f32) then "less" else "not less" ), !IO),
    io.write_float(widen(0.1f32), !IO), io.nl(!IO),
    scale(0, make(3), A),
    io.write_float32(second(A), !IO), io.nl(!IO),
    io.write_line(A, !IO),
    io.write_line(boxed(2.5f32), !IO).
