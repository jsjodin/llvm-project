% bfloat16 for mmc, which has none: the oracle's stand-in for Merkurius'
% library/bfloat16.m, for the bfloat16 instances of templated conformance tests
% (utils/conformance/instantiate.py). A bfloat16 is a float that holds a
% bfloat16 value, and each operation computes in double precision and
% rounds once to bfloat16, which rounds as merkc's bfloat16 does: the exact result
% rounded, as a double's result of +, -, *, / and sqrt rounds to the same
% bfloat16 as the exact one. A literal 1.5bf16 is lit("1.5") here.
% io.write writes a bfloat16 as bfloat16_value(1.5), which oracle.py rewrites as
% merkc's programs write it. io.write_bfloat16 and string.bfloat16_to_string are
% write_bfloat16 and bfloat16_to_string here.

:- module bfloat16.
:- interface.
:- import_module float32, io.

:- type bfloat16
    --->    bfloat16_value(float).

:- func lit(string) = bfloat16.

:- func (bfloat16::in) + (bfloat16::in) = (bfloat16::out) is det.
:- func (bfloat16::in) - (bfloat16::in) = (bfloat16::out) is det.
:- func (bfloat16::in) * (bfloat16::in) = (bfloat16::out) is det.
:- func (bfloat16::in) / (bfloat16::in) = (bfloat16::out) is det.
:- func unchecked_quotient(bfloat16::in, bfloat16::in) = (bfloat16::out) is det.
:- func + (bfloat16::in) = (bfloat16::out) is det.
:- func - (bfloat16::in) = (bfloat16::out) is det.
:- pred (bfloat16::in) < (bfloat16::in) is semidet.
:- pred (bfloat16::in) =< (bfloat16::in) is semidet.
:- pred (bfloat16::in) >= (bfloat16::in) is semidet.
:- pred (bfloat16::in) > (bfloat16::in) is semidet.
:- func from_float(float) = bfloat16.
:- func to_float(bfloat16) = float.
:- func from_float32(float32.float32) = bfloat16.
:- func to_float32(bfloat16) = float32.float32.
:- func cast_from_int(int) = bfloat16.
:- func ceiling_to_int(bfloat16) = int.
:- func floor_to_int(bfloat16) = int.
:- func round_to_int(bfloat16) = int.
:- func truncate_to_int(bfloat16) = int.
:- func abs(bfloat16) = bfloat16.
:- func max(bfloat16, bfloat16) = bfloat16.
:- func min(bfloat16, bfloat16) = bfloat16.
:- func pow(bfloat16, int) = bfloat16.
:- pred is_infinite(bfloat16::in) is semidet.
:- pred is_inf(bfloat16::in) is semidet.
:- pred is_nan(bfloat16::in) is semidet.
:- pred is_nan_or_infinite(bfloat16::in) is semidet.
:- pred is_nan_or_inf(bfloat16::in) is semidet.
:- pred is_finite(bfloat16::in) is semidet.
:- pred is_zero(bfloat16::in) is semidet.
:- func max = bfloat16.
:- func min = bfloat16.
:- func infinity = bfloat16.
:- func epsilon = bfloat16.
:- func radix = int.
:- func mantissa_digits = int.
:- func min_exponent = int.
:- func max_exponent = int.

:- pred write_bfloat16(bfloat16::in, io::di, io::uo) is det.
:- func bfloat16_to_string(bfloat16) = string.

:- implementation.
:- import_module exception, float, int.

% What a test's foreign C, which computes the type in double, assigns to
% its output of the type: x rounded to the type, as the word of the
% stand-in's float (instantiate.py, FOR_MMC).
:- pragma foreign_decl("C", "MR_Word emulated_bfloat16_word(double x);").

:- pragma foreign_code("C", "
MR_Word emulated_bfloat16_word(double x)
{
    return MR_float_to_word(emulated_round16(x));
}
").

:- pragma foreign_decl("C", local, "
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* A double rounded once to the nearest bfloat16, ties to even, as a double
   (runtime/float16.h's Round16, on the value): 8 exponent bits and 7
   of fraction. */
static double emulated_round16(double x)
{
    const int e = 8, f = 7, bias = (1 << (e - 1)) - 1;
    double a = fabs(x), units, max;
    int exponent, unbiased;
    if (isnan(x) || isinf(x) || a == 0.0) {
        return x;
    }
    frexp(a, &exponent);
    unbiased = exponent - 1 < 1 - bias ? 1 - bias : exponent - 1;
    units = nearbyint(ldexp(a, f - unbiased));
    a = ldexp(units, unbiased - f);
    max = ldexp((double) ((1 << (f + 1)) - 1), bias - f);
    if (a > max) {
        a = INFINITY;
    }
    return x < 0 ? -a : a;
}

/* An int rounded once to bfloat16: shifted right to 24 bits or fewer, with
   the bits shifted out kept as the lowest bit, which a double holds
   exactly, and rounds on correctly. */
static double emulated_int16(MR_Integer n)
{
    uint64_t m = n < 0 ? 0 - (uint64_t) n : (uint64_t) n;
    int shift = 0;
    while ((m >> shift) >= (1u << 24)) {
        ++shift;
    }
    uint64_t kept = (m >> shift) |
        ((m & ((((uint64_t) 1) << shift) - 1)) != 0);
    double a = emulated_round16(ldexp((double) kept, shift));
    return n < 0 ? -a : a;
}

/* As runtime/write.cpp's merk_format_bfloat16: as the float32 that holds
   it, the fewest of 6 to 9 digits that read back as that float32. */
static void emulated_format16(double x, char *b)
{
    if (isnan(x)) {
        strcpy(b, \"nan\");
    } else if (isinf(x)) {
        strcpy(b, x < 0 ? \"-infinity\" : \"infinity\");
    } else {
        int p;
        for (p = 6; p <= 9; ++p) {
            snprintf(b, 64, \"%.*g\", p, x);
            if (strtof(b, NULL) == (float) x) {
                break;
            }
        }
        if (strpbrk(b, \".e\") == NULL) {
            strcat(b, \".0\");
        }
    }
}

static MR_Integer emulated_to_int(float x)
{
    return x >= -0x1p63f && x < 0x1p63f ? (MR_Integer) x : INTPTR_MIN;
}
").

:- func f(bfloat16) = float.
f(bfloat16_value(X)) = X.

% The C parts take and return floats, as mmc passes a bfloat16 as a word.

    % The float rounded to bfloat16, as a float.
:- func round(float) = float.
:- pragma foreign_proc("C",
    round(X::in) = (R::out),
    [will_not_call_mercury, promise_pure, thread_safe],
"
    R = emulated_round16(X);
").

lit(S) = bfloat16_value(lit_value(S)).
:- func lit_value(string) = float.
:- pragma foreign_proc("C",
    lit_value(S::in) = (R::out),
    [will_not_call_mercury, promise_pure, thread_safe],
"
    R = emulated_round16(strtod(S, NULL));
").

X + Y = bfloat16_value(round(f(X) + f(Y))).
X - Y = bfloat16_value(round(f(X) - f(Y))).
X * Y = bfloat16_value(round(f(X) * f(Y))).
X / Y = Q :-
    ( if f(Y) = 0.0 then
        throw(domain_error("bfloat16.'/': division by zero"))
    else
        Q = unchecked_quotient(X, Y)
    ).
unchecked_quotient(X, Y) =
    bfloat16_value(round(float.unchecked_quotient(f(X), f(Y)))).
+ X = X.
% As merkc's: 0.0 - X, so -(0.0) is 0.0.
- X = bfloat16_value(round(0.0 - f(X))).
X < Y :- f(X) < f(Y).
X =< Y :- f(X) =< f(Y).
X >= Y :- f(X) >= f(Y).
X > Y :- f(X) > f(Y).

from_float(X) = bfloat16_value(round(X)).
to_float(X) = f(X).
from_float32(float32.float32_value(X)) = bfloat16_value(round(X)).
to_float32(X) = float32.float32_value(f(X)).
cast_from_int(N) = bfloat16_value(int_value(N)).
:- func int_value(int) = float.
:- pragma foreign_proc("C",
    int_value(N::in) = (R::out),
    [will_not_call_mercury, promise_pure, thread_safe],
"
    R = emulated_int16(N);
").

ceiling_to_int(F) = to_int(0, f(F)).
floor_to_int(F) = to_int(1, f(F)).
round_to_int(F) = to_int(2, f(F)).
truncate_to_int(F) = to_int(3, f(F)).
    % As library/bfloat16.m's conversions: in C's float, and min_int out of
    % int's range.
:- func to_int(int, float) = int.
:- pragma foreign_proc("C",
    to_int(How::in, F::in) = (N::out),
    [will_not_call_mercury, promise_pure, thread_safe],
"
    float x = (float) F;
    switch (How) {
    case 0: x = ceilf(x); break;
    case 1: x = floorf(x); break;
    case 2: x = floorf(x + 0.5f); break;
    default: break;
    }
    N = emulated_to_int(x);
").

abs(X) = bfloat16_value(float.abs(f(X))).
max(X, Y) = ( if X >= Y then X else Y ).
min(X, Y) = ( if X =< Y then X else Y ).

pow(X, N) = P :-
    ( if f(X) = 0.0, N < 0 then
        throw(domain_error("bfloat16.pow: zero base"))
    else
        P0 = squaring(X, int.abs(N), bfloat16_value(1.0)),
        P = ( if N < 0 then unchecked_quotient(bfloat16_value(1.0), P0)
            else P0 )
    ).

:- func squaring(bfloat16, int, bfloat16) = bfloat16.
squaring(X, N, P) =
    ( if N > 0 then
        squaring(X * X, N >> 1, ( if N /\ 1 = 1 then P * X else P ))
    else
        P
    ).

is_infinite(X) :- float.is_infinite(f(X)).
is_inf(X) :- float.is_infinite(f(X)).
is_nan(X) :- float.is_nan(f(X)).
is_nan_or_infinite(X) :- float.is_nan_or_infinite(f(X)).
is_nan_or_inf(X) :- float.is_nan_or_infinite(f(X)).
is_finite(X) :- float.is_finite(f(X)).
is_zero(X) :- f(X) = 0.0.

max = bfloat16_value(constant(0)).
min = bfloat16_value(constant(1)).
infinity = bfloat16_value(float.infinity).
epsilon = bfloat16_value(constant(2)).
:- func constant(int) = float.
:- pragma foreign_proc("C",
    constant(Which::in) = (F::out),
    [will_not_call_mercury, promise_pure, thread_safe],
"
    F = Which == 0 ? 0x1.fep127 : Which == 1 ? 0x1p-126 : 0x1p-7;
").
radix = 2.
mantissa_digits = 8.
min_exponent = -125.
max_exponent = 128.

write_bfloat16(X, !IO) :-
    io.write_string(bfloat16_to_string(X), !IO).

bfloat16_to_string(X) = float_text(f(X)).
:- func float_text(float) = string.

:- pragma foreign_proc("C",
    float_text(F::in) = (S::out),
    [will_not_call_mercury, promise_pure, thread_safe],
"
    char buffer[64];
    emulated_format16(F, buffer);
    MR_make_aligned_string_copy(S, buffer);
").
