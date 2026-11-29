% DESIGN: Sized floating point types
% float32 and float are different types: a literal without a suffix is a
% float, and one with f32 a float32, so neither is the other's, nor is an
% operand of the other's operator; a conversion is explicit, with
% from_float and to_float. float16 and bfloat16, of the same width, are
% different types too, from each other and from float32.
% ORACLE: none
%
% RUN: not merkc -fc1 -emit-merk %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --implicit-check-not=warning:
:- module reject_float32.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module bfloat16, float, float16, float32.

main(!IO) :-
    W : float = 1.5f32,
% CHECK-DAG: reject-float32.m:[[@LINE-1]]:17: error: type error: `1.5f32' has type float32, but must have type float here
    V : float32 = 2.5,
% CHECK-DAG: reject-float32.m:[[@LINE-1]]:19: error: type error: `2.5' has type float, but must have type float32 here
    U = 1.0f32 + 2.0,
% CHECK-DAG: reject-float32.m:[[@LINE-1]]:18: error: type error: `2.0' has type float, but must have type float32 here
    H : float16 = 2.0bf16,
% CHECK-DAG: reject-float32.m:[[@LINE-1]]:19: error: type error: `2.0bf16' has type bfloat16, but must have type float16 here
    B = 3.0bf16 + 1.0f16,
% CHECK-DAG: reject-float32.m:[[@LINE-1]]:19: error: type error: `1.0f16' has type float16, but must have type bfloat16 here
    S : float32 = 1.0f16,
% CHECK-DAG: reject-float32.m:[[@LINE-1]]:19: error: type error: `1.0f16' has type float16, but must have type float32 here
    io.write_float(W, !IO),
    io.write_float32(V, !IO),
    io.write_float32(U, !IO),
    io.write_float16(H, !IO),
    io.write_bfloat16(B, !IO),
    io.write_float32(S, !IO).
