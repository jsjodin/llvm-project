% float16 for mmc, which has none: the oracle's stand-in for Merkurius'
% library/float16.m, for the float16 instances of templated conformance tests
% (utils/conformance/instantiate.py). A float16 is a float that holds a
% IEEE half precision value, and each operation computes in double precision and
% rounds once to float16, which rounds as merkc's float16 does: the exact result
% rounded, as a double's result of +, -, *, / and sqrt rounds to the same
% float16 as the exact one. A literal 1.5f16 is lit("1.5") here.
% io.write writes a float16 as float16_value(1.5), which oracle.py rewrites as
% merkc's programs write it. io.write_float16 and string.float16_to_string are
% write_float16 and float16_to_string here.

:- module float16.
:- interface.
:- import_module float32, io.

:- type float16
    --->    float16_value(float).

:- func lit(string) = float16.

:- func (float16::in) + (float16::in) = (float16::out) is det.
:- func (float16::in) - (float16::in) = (float16::out) is det.
:- func (float16::in) * (float16::in) = (float16::out) is det.
:- func (float16::in) / (float16::in) = (float16::out) is det.
:- func unchecked_quotient(float16::in, float16::in) = (float16::out) is det.
:- func + (float16::in) = (float16::out) is det.
:- func - (float16::in) = (float16::out) is det.
:- pred (float16::in) < (float16::in) is semidet.
:- pred (float16::in) =< (float16::in) is semidet.
:- pred (float16::in) >= (float16::in) is semidet.
:- pred (float16::in) > (float16::in) is semidet.
:- func from_float(float) = float16.
:- func to_float(float16) = float.
:- func from_float32(float32.float32) = float16.
:- func to_float32(float16) = float32.float32.
:- func cast_from_int(int) = float16.
:- func ceiling_to_int(float16) = int.
:- func floor_to_int(float16) = int.
:- func round_to_int(float16) = int.
:- func truncate_to_int(float16) = int.
:- func abs(float16) = float16.
:- func max(float16, float16) = float16.
:- func min(float16, float16) = float16.
:- func pow(float16, int) = float16.
:- pred is_infinite(float16::in) is semidet.
:- pred is_inf(float16::in) is semidet.
:- pred is_nan(float16::in) is semidet.
:- pred is_nan_or_infinite(float16::in) is semidet.
:- pred is_nan_or_inf(float16::in) is semidet.
:- pred is_finite(float16::in) is semidet.
:- pred is_zero(float16::in) is semidet.
:- func max = float16.
:- func min = float16.
:- func infinity = float16.
:- func epsilon = float16.
:- func radix = int.
:- func mantissa_digits = int.
:- func min_exponent = int.
:- func max_exponent = int.

:- pred write_float16(float16::in, io::di, io::uo) is det.
:- func float16_to_string(float16) = string.

:- implementation.
:- import_module exception, float, int.

% What a test's foreign C, which computes the type in double, assigns to
% its output of the type: x rounded to the type, as the word of the
% stand-in's float (instantiate.py, FOR_MMC).
:- pragma foreign_decl("C", "MR_Word emulated_float16_word(double x);").

:- pragma foreign_code("C", "
MR_Word emulated_float16_word(double x)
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

/* A double rounded once to the nearest float16, ties to even, as a double
   (runtime/float16.h's Round16, on the value): 5 exponent bits and 10
   of fraction. */
static double emulated_round16(double x)
{
    const int e = 5, f = 10, bias = (1 << (e - 1)) - 1;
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

/* An int rounded once to float16: shifted right to 24 bits or fewer, with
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

/* As runtime/write.cpp's merk_format_float16: as the float32 that holds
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

:- func f(float16) = float.
f(float16_value(X)) = X.

% The C parts take and return floats, as mmc passes a float16 as a word.

    % The float rounded to float16, as a float.
:- func round(float) = float.
:- pragma foreign_proc("C",
    round(X::in) = (R::out),
    [will_not_call_mercury, promise_pure, thread_safe],
"
    R = emulated_round16(X);
").

lit(S) = float16_value(lit_value(S)).
:- func lit_value(string) = float.
:- pragma foreign_proc("C",
    lit_value(S::in) = (R::out),
    [will_not_call_mercury, promise_pure, thread_safe],
"
    R = emulated_round16(strtod(S, NULL));
").

X + Y = float16_value(round(f(X) + f(Y))).
X - Y = float16_value(round(f(X) - f(Y))).
X * Y = float16_value(round(f(X) * f(Y))).
X / Y = Q :-
    ( if f(Y) = 0.0 then
        throw(domain_error("float16.'/': division by zero"))
    else
        Q = unchecked_quotient(X, Y)
    ).
unchecked_quotient(X, Y) =
    float16_value(round(float.unchecked_quotient(f(X), f(Y)))).
+ X = X.
% As merkc's: 0.0 - X, so -(0.0) is 0.0.
- X = float16_value(round(0.0 - f(X))).
X < Y :- f(X) < f(Y).
X =< Y :- f(X) =< f(Y).
X >= Y :- f(X) >= f(Y).
X > Y :- f(X) > f(Y).

from_float(X) = float16_value(round(X)).
to_float(X) = f(X).
from_float32(float32.float32_value(X)) = float16_value(round(X)).
to_float32(X) = float32.float32_value(f(X)).
cast_from_int(N) = float16_value(int_value(N)).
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
    % As library/float16.m's conversions: in C's float, and min_int out of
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

abs(X) = float16_value(float.abs(f(X))).
max(X, Y) = ( if X >= Y then X else Y ).
min(X, Y) = ( if X =< Y then X else Y ).

pow(X, N) = P :-
    ( if f(X) = 0.0, N < 0 then
        throw(domain_error("float16.pow: zero base"))
    else
        P0 = squaring(X, int.abs(N), float16_value(1.0)),
        P = ( if N < 0 then unchecked_quotient(float16_value(1.0), P0)
            else P0 )
    ).

:- func squaring(float16, int, float16) = float16.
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

max = float16_value(constant(0)).
min = float16_value(constant(1)).
infinity = float16_value(float.infinity).
epsilon = float16_value(constant(2)).
:- func constant(int) = float.
:- pragma foreign_proc("C",
    constant(Which::in) = (F::out),
    [will_not_call_mercury, promise_pure, thread_safe],
"
    F = Which == 0 ? 0x1.ffcp15 : Which == 1 ? 0x1p-14 : 0x1p-10;
").
radix = 2.
mantissa_digits = 11.
min_exponent = -13.
max_exponent = 16.

write_float16(X, !IO) :-
    io.write_string(float16_to_string(X), !IO).

float16_to_string(X) = float_text(f(X)).
:- func float_text(float) = string.

:- pragma foreign_proc("C",
    float_text(F::in) = (S::out),
    [will_not_call_mercury, promise_pure, thread_safe],
"
    char buffer[64];
    emulated_format16(F, buffer);
    MR_make_aligned_string_copy(S, buffer);
").
