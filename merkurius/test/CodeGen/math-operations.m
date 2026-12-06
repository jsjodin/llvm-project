% The math library's functions as math operations (docs/INPROGRESS.md,
% Math on the GPU): the library's domain check, a merk.throw_if of what its
% C throws, then the operation; none for an unchecked form. A 16-bit type
% computes in float32, and its fma in float64, rounding once to the type,
% bfloat16 through float32 rounded to odd. Lowered on the host to LLVM's
% intrinsics, and on a device to intrinsics for what the backend expands,
% sqrt, floor, ceil, trunc and fma, and to calls of libm's functions,
% float32's with the suffix f, for the rest. cbrt, a Merkurius extension,
% has no LLVM intrinsic, and is a call of libm's on the host too.
%
% RUN: merkc -fc1 -emit-merk -triple x86_64-unknown-linux-gnu %s | FileCheck %s --check-prefix=MERK
% RUN: merkc -fc1 -emit-llvm -triple x86_64-unknown-linux-gnu %s | FileCheck %s --check-prefix=HOST
% RUN: merkc -fc1 -fopenmp -fopenmp-is-target-device -triple amdgcn-amd-amdhsa -emit-llvm %s | FileCheck %s --check-prefix=DEVICE
% RUN: merkc -fopenmp %s %libomp-flags -o %t
% RUN: %libomp-env %t 2>&1 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc %s -o %t.s
% RUN: %t.s 2>&1 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% REQUIRES: libomp

:- module math_operations.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module bfloat16, float, float16, float32, math, math_bfloat16,
    math_float16, math_float32.

% MERK-LABEL: merk.proc private @math_operations.region
% MERK:         %[[ZERO:.*]] = arith.constant 0.000000e+00 : f64
% MERK-NEXT:    %[[BAD:.*]] = arith.cmpf ole, %arg0, %[[ZERO]] : f64
% MERK-NEXT:    merk.throw_if %[[BAD]], "domain_error(\22math.ln\22)"
% MERK-NEXT:    %{{.*}} = math.log %arg0 : f64
% MERK-NOT:     merk.throw_if
% MERK:         %{{.*}} = math.tanh %{{.*}} : f32
% MERK-NEXT:    %[[H:.*]] = arith.extf %arg2 : f16 to f32
% MERK:         merk.throw_if %{{.*}}, "domain_error(\22math_float16.sqrt\22)"
% MERK-NEXT:    %[[S:.*]] = math.sqrt %[[H]] : f32
% MERK-NEXT:    %{{.*}} = arith.truncf %[[S]] : f32 to f16
% MERK:         %[[FMA:.*]] = math.fma %{{.*}}, %{{.*}}, %{{.*}} : f64
% MERK-NEXT:    %{{.*}} = arith.truncf %[[FMA]] : f64 to f32
% MERK:         %[[ODD:.*]] = arith.bitcast %{{.*}} : i32 to f32
% MERK-NEXT:    %{{.*}} = arith.truncf %[[ODD]] : f32 to bf16
% MERK-NOT:     merk.throw_if
% MERK:         %{{.*}} = math.cbrt %{{.*}} : f64
% MERK:         %{{.*}} = math.cbrt %{{.*}} : f32

% HOST-LABEL: define {{.*}} @math_operations.region
% HOST-DAG:     call double @llvm.log.f64(
% HOST-DAG:     call float @llvm.tanh.f32(
% HOST-DAG:     call float @llvm.sqrt.f32(
% HOST-DAG:     call double @llvm.fma.f64(
% HOST-DAG:     call double @cbrt(
% HOST-DAG:     call float @cbrtf(

% DEVICE-LABEL: define {{.*}}math_operations.region
% DEVICE-DAG:     call double @log(
% DEVICE-DAG:     call float @tanhf(
% DEVICE-DAG:     call float @llvm.sqrt.f32(
% DEVICE-DAG:     call double @llvm.fma.f64(
% DEVICE-DAG:     call double @cbrt(
% DEVICE-DAG:     call float @cbrtf(

:- pred region(float::in, float32::in, float16::in, bfloat16::in,
    float::out, float32::out, float16::out, bfloat16::out, float::out,
    float32::out) is det.
:- pragma no_inline(region/10).
region(X, Y, Z, W, Ln, Tanh, Sqrt, Fma, Cbrt, Cbrt32) :-
    %$omp target
    (
        Ln = math.ln(X),
        Tanh = math_float32.tanh(float32.from_float(X) - Y),
        Sqrt = math_float16.sqrt(Z),
        Fma = math_bfloat16.fma(W, W, W),
        Cbrt = math.cbrt(-8.0 * X),
        Cbrt32 = math_float32.cbrt(64.0f32 * Y)
    ).

% OUTPUT:0.0
% OUTPUT-NEXT:0.0f32
% OUTPUT-NEXT:1.5f16
% OUTPUT-NEXT:12.0bf16
% OUTPUT-NEXT:-2.0
% OUTPUT-NEXT:4.0f32
% OUTPUT-NOT:{{.}}
main(!IO) :-
    region(1.0, 1.0f32, 2.25f16, 3.0bf16, Ln, Tanh, Sqrt, Fma, Cbrt, Cbrt32),
    io.write_line(Ln, !IO),
    io.write_line(Tanh, !IO),
    io.write_line(Sqrt, !IO),
    io.write_line(Fma, !IO),
    io.write_line(Cbrt, !IO),
    io.write_line(Cbrt32, !IO).
