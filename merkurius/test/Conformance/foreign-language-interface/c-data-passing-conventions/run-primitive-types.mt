% MANUAL: C data passing conventions
% DESIGN: Sized floating point types
% Each primitive type is passed as its C type, at the sizes the manual
% gives, and a string comes back from C. It is a template, run for each
% floating point type, which is passed as its C type, float32 as C's float,
% float16 as _Float16 and bfloat16 as __bf16, both ways: 0.1 shows which
% precision C got, and C gives back a third of its argument. The 16-bit
% types are not promoted to double in a variadic call, so C converts it.
%
% RUN: %instantiate %s float %t.float.d
% RUN: merkc -O0 %t.float.d/run_primitive_types_float.m -o %t.float.0
% RUN: %t.float.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.float.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT --match-full-lines --strict-whitespace
% RUN: merkc -O2 %t.float.d/run_primitive_types_float.m -o %t.float.2
% RUN: %t.float.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.float.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT --match-full-lines --strict-whitespace
% OUTPUT-FLOAT:-5 -8 -16 -32 -64 5 8 16 32 64 0.1000000000 233 str
% OUTPUT-FLOAT-NEXT:0.3333333333333333
% OUTPUT-FLOAT-NOT:{{.}}
% RUN: %instantiate %s float32 %t.float32.d
% RUN: merkc -O0 %t.float32.d/run_primitive_types_float32.m -o %t.float32.0
% RUN: %t.float32.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.float32.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% RUN: merkc -O2 %t.float32.d/run_primitive_types_float32.m -o %t.float32.2
% RUN: %t.float32.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.float32.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% OUTPUT-FLOAT32:-5 -8 -16 -32 -64 5 8 16 32 64 0.1000000015 233 str
% OUTPUT-FLOAT32-NEXT:0.33333334f32
% OUTPUT-FLOAT32-NOT:{{.}}
% RUN: %instantiate %s float16 %t.float16.d
% RUN: merkc -O0 %t.float16.d/run_primitive_types_float16.m -o %t.float16.0
% RUN: %t.float16.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.float16.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% RUN: merkc -O2 %t.float16.d/run_primitive_types_float16.m -o %t.float16.2
% RUN: %t.float16.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.float16.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% OUTPUT-FLOAT16:-5 -8 -16 -32 -64 5 8 16 32 64 0.0999755859 233 str
% OUTPUT-FLOAT16-NEXT:0.33325195f16
% OUTPUT-FLOAT16-NOT:{{.}}
% RUN: %instantiate %s bfloat16 %t.bfloat16.d
% RUN: merkc -O0 %t.bfloat16.d/run_primitive_types_bfloat16.m -o %t.bfloat16.0
% RUN: %t.bfloat16.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.bfloat16.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% RUN: merkc -O2 %t.bfloat16.d/run_primitive_types_bfloat16.m -o %t.bfloat16.2
% RUN: %t.bfloat16.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.bfloat16.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% OUTPUT-BFLOAT16:-5 -8 -16 -32 -64 5 8 16 32 64 0.1000976562 233 str
% OUTPUT-BFLOAT16-NEXT:0.33398438bf16
% OUTPUT-BFLOAT16-NOT:{{.}}

:- module run_primitive_types.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module int8, int16, int32, int64, uint, uint8, uint16, uint32, uint64.
:- import_module char, @TM@, string.
:- pragma foreign_decl("C", local, "#include <string.h>\n#include <stdio.h>").
:- pred prims(int::in, int8::in, int16::in, int32::in, int64::in, uint::in,
    uint8::in, uint16::in, uint32::in, uint64::in, @T@::in, char::in,
    string::in, string::out) is det.
:- pragma foreign_proc("C", prims(I::in, I8::in, I16::in, I32::in, I64::in,
    U::in, U8::in, U16::in, U32::in, U64::in, F::in, C::in, S::in, Out::out),
    [promise_pure, will_not_call_mercury],
"
    MR_Integer i = I; int8_t i8 = I8; int16_t i16 = I16; int32_t i32 = I32;
    int64_t i64 = I64; MR_Unsigned u = U; uint8_t u8 = U8; uint16_t u16 = U16;
    uint32_t u32 = U32; uint64_t u64 = U64; @CT@ f = @C_IN@(F); MR_Char c = C;
    MR_String s = S;
    char buf[256];
    snprintf(buf, sizeof buf, ""%ld %d %d %d %lld %lu %u %u %u %llu %.10f %d %s"",
        (long) i, i8, i16, i32, (long long) i64, (unsigned long) u, u8, u16,
        u32, (unsigned long long) u64, (double) f, (int) c, s);
    Out = strdup(buf);
").

:- func third(@T@) = @T@.
:- pragma foreign_proc("C", third(F::in) = (T::out),
    [promise_pure, will_not_call_mercury],
"
    @CT@ f = @C_IN@(F);
    T = @C_OUT@(f / 3);
").

main(!IO) :-
    prims(-5, -8i8, -16i16, -32i32, -64i64, 5u, 8u8, 16u16, 32u32, 64u64,
        0.1@S@, 'é', "str", S),
    io.write_string(S ++ "\n", !IO),
    io.write_line(third(1.0@S@), !IO).
