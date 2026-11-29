% float16's and bfloat16's lowering (docs/INPROGRESS.md, Sized floating
% point types): MLIR's f16 and bf16, LLVM's half and bfloat, whose
% arithmetic is theirs, left to the backend. from_float rounds a float to
% float16 directly, and to bfloat16 through float32 rounded to odd, which
% rounds once correctly where the backends would round twice or call
% __truncdfbf2, which libgcc before GCC 13 lacks; cast_from_int to
% bfloat16 likewise. Between the two, a value goes through float32, which
% holds both exactly. An array of either is packed 2 bytes to an element,
% loaded as itself. Their descriptors' kinds are Float16, 23, and
% BFloat16, 24.
%
% RUN: merkc -fc1 -emit-merk -triple x86_64-unknown-linux-gnu %s | FileCheck %s --check-prefix=MERK
% RUN: merkc -fc1 -emit-llvm -triple x86_64-unknown-linux-gnu %s -o - | FileCheck %s --check-prefix=LLVM
% RUN: merkc -O0 %s -o %t0 && %t0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -O2 %s -o %t2 && %t2 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t2 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace

% MERK-LABEL: merk.proc private @float16_lowering.axpy_f3_0(%arg0: f16, %arg1: f16, %arg2: f16) -> f16
% MERK-NEXT: %[[P:.*]] = arith.mulf %arg0, %arg1 : f16
% MERK-NEXT: arith.addf %[[P]], %arg2 : f16
% MERK-LABEL: merk.proc private @float16_lowering.baxpy_f3_0(%arg0: bf16, %arg1: bf16, %arg2: bf16) -> bf16
% MERK-NEXT: %[[P:.*]] = arith.mulf %arg0, %arg1 : bf16
% MERK-NEXT: arith.addf %[[P]], %arg2 : bf16
% MERK-LABEL: merk.proc private @float16_lowering.narrow_f1_0(%arg0: f64) -> f16
% MERK-NEXT: arith.truncf %arg0 : f64 to f16

% Rounded to float32 toward zero, with the lowest bit set if inexact.
% MERK-LABEL: merk.proc private @float16_lowering.bnarrow_f1_0(%arg0: f64) -> bf16
% MERK-NEXT: %[[N:.*]] = arith.truncf %arg0 : f64 to f32
% MERK-NEXT: %[[BACK:.*]] = arith.extf %[[N]] : f32 to f64
% MERK-NEXT: %[[INEXACT:.*]] = arith.cmpf one, %[[BACK]], %arg0 : f64
% MERK: %[[BITS:.*]] = arith.bitcast %[[N]] : f32 to i32
% MERK: %[[LOWER:.*]] = arith.subi %[[BITS]], %{{.*}} : i32
% MERK-NEXT: %[[TOWARD:.*]] = arith.select %{{.*}}, %[[LOWER]], %[[BITS]] : i32
% MERK-NEXT: %[[ODD:.*]] = arith.ori %[[TOWARD]], %{{.*}} : i32
% MERK-NEXT: %[[R:.*]] = arith.select %[[INEXACT]], %[[ODD]], %[[BITS]] : i32
% MERK-NEXT: %[[F:.*]] = arith.bitcast %[[R]] : i32 to f32
% MERK-NEXT: arith.truncf %[[F]] : f32 to bf16

% The magnitude shifted to 24 bits, with what is shifted out as its
% lowest bit, then scaled back.
% MERK-LABEL: merk.proc private @float16_lowering.bint_f1_0(%arg0: i64) -> bf16
% MERK: arith.uitofp %{{.*}} : i64 to f32
% MERK: arith.mulf
% MERK: arith.truncf %{{.*}} : f32 to bf16

% MERK-LABEL: merk.proc private @float16_lowering.across_f1_0(%arg0: f16) -> bf16
% MERK-NEXT: %[[W:.*]] = arith.extf %arg0 : f16 to f32
% MERK-NEXT: arith.truncf %[[W]] : f32 to bf16

% LLVM: @"merk.type_ctor.bfloat16/0" = linkonce_odr constant {{.*}} { i8 24,
% LLVM: @"merk.type_ctor.float16/0" = linkonce_odr constant {{.*}} { i8 23,

% LLVM-LABEL: define {{.*}} half @float16_lowering.axpy_f3_0(half %0, half %1, half %2)
% LLVM-NEXT: %[[P:.*]] = fmul half %0, %1
% LLVM-NEXT: fadd half %[[P]], %2
% LLVM-LABEL: define {{.*}} bfloat @float16_lowering.baxpy_f3_0(bfloat %0, bfloat %1, bfloat %2)
% LLVM-NEXT: %[[P:.*]] = fmul bfloat %0, %1
% LLVM-NEXT: fadd bfloat %[[P]], %2
% LLVM-NOT: __truncdfbf2

% An element 2 bytes after the one before it.
% LLVM-LABEL: define {{.*}} half @float16_lowering.second_f1_0(
% LLVM: %[[E:.*]] = getelementptr i64, ptr addrspace(1) %0, i32 1
% LLVM-NEXT: %[[AT:.*]] = getelementptr i16, ptr addrspace(1) %[[E]], i64 1
% LLVM-NEXT: load half, ptr addrspace(1) %[[AT]], align 2
% LLVM-LABEL: define {{.*}} bfloat @float16_lowering.bsecond_f1_0(
% LLVM: %[[E:.*]] = getelementptr i64, ptr addrspace(1) %0, i32 1
% LLVM-NEXT: %[[AT:.*]] = getelementptr i16, ptr addrspace(1) %[[E]], i64 1
% LLVM-NEXT: load bfloat, ptr addrspace(1) %[[AT]], align 2

% OUTPUT:2.5
% OUTPUT-NEXT:2.5
% OUTPUT-NEXT:0.099975586
% OUTPUT-NEXT:0.100097656
% OUTPUT-NEXT:16777216.0
% OUTPUT-NEXT:0.100097656
% OUTPUT-NEXT:array([1.5f16, 2.5f16, 3.5f16])
% OUTPUT-NEXT:2.5
% OUTPUT-NEXT:2.5
% OUTPUT-NOT:{{.}}

:- module float16_lowering.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module array, bfloat16, float, float16, int, list.

:- func axpy(float16, float16, float16) = float16.
:- pragma no_inline(axpy/3).
axpy(A, X, Y) = A * X + Y.

:- func baxpy(bfloat16, bfloat16, bfloat16) = bfloat16.
:- pragma no_inline(baxpy/3).
baxpy(A, X, Y) = A * X + Y.

:- func narrow(float) = float16.
:- pragma no_inline(narrow/1).
narrow(X) = float16.from_float(X).

:- func bnarrow(float) = bfloat16.
:- pragma no_inline(bnarrow/1).
bnarrow(X) = bfloat16.from_float(X).

:- func bint(int) = bfloat16.
:- pragma no_inline(bint/1).
bint(N) = bfloat16.cast_from_int(N).

:- func across(float16) = bfloat16.
:- pragma no_inline(across/1).
across(X) = bfloat16.from_float32(float16.to_float32(X)).

:- func second(array(float16)) = float16.
:- pragma no_inline(second/1).
second(A) = array.lookup(A, 1).

:- func bsecond(array(bfloat16)) = bfloat16.
:- pragma no_inline(bsecond/1).
bsecond(A) = array.lookup(A, 1).

main(!IO) :-
    io.write_float16(axpy(0.5f16, 3.0f16, 1.0f16), !IO), io.nl(!IO),
    io.write_bfloat16(baxpy(0.5bf16, 3.0bf16, 1.0bf16), !IO), io.nl(!IO),
    io.write_float16(narrow(0.1), !IO), io.nl(!IO),
    io.write_bfloat16(bnarrow(0.1), !IO), io.nl(!IO),
    io.write_bfloat16(bint(16777217), !IO), io.nl(!IO),
    io.write_bfloat16(across(0.1f16), !IO), io.nl(!IO),
    io.write_line(array.from_list([1.5f16, 2.5f16, 3.5f16]) : array(float16),
        !IO),
    io.write_float16(second(array.from_list([1.5f16, 2.5f16])), !IO), io.nl(!IO),
    io.write_bfloat16(bsecond(array.from_list([1.5bf16, 2.5bf16])), !IO), io.nl(!IO).
