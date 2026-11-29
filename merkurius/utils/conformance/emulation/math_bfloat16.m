% math_bfloat16 for mmc, which has none: the oracle's stand-in for
% Merkurius' library/math_bfloat16.m, for the bfloat16 instances of templated
% conformance tests (utils/conformance/instantiate.py). Each function is
% C's single-precision one, on the argument as a float, with the result
% rounded once to bfloat16, as the library's are, with the library's domain
% checks, which throw domain_error("math_bfloat16.Name"). fma is C's double
% one, rounded once.


:- module math_bfloat16.
:- interface.
:- import_module bfloat16.

:- func pi = bfloat16.
:- func e = bfloat16.
:- func ceiling(bfloat16) = bfloat16.
:- func floor(bfloat16) = bfloat16.
:- func round(bfloat16) = bfloat16.
:- func truncate(bfloat16) = bfloat16.
:- func sqrt(bfloat16) = bfloat16.
:- func unchecked_sqrt(bfloat16) = bfloat16.
:- func pow(bfloat16, bfloat16) = bfloat16.
:- func unchecked_pow(bfloat16, bfloat16) = bfloat16.
:- func exp(bfloat16) = bfloat16.
:- func ln(bfloat16) = bfloat16.
:- func unchecked_ln(bfloat16) = bfloat16.
:- func log10(bfloat16) = bfloat16.
:- func unchecked_log10(bfloat16) = bfloat16.
:- func log2(bfloat16) = bfloat16.
:- func unchecked_log2(bfloat16) = bfloat16.
:- func log(bfloat16, bfloat16) = bfloat16.
:- func unchecked_log(bfloat16, bfloat16) = bfloat16.
:- func sin(bfloat16) = bfloat16.
:- func cos(bfloat16) = bfloat16.
:- func tan(bfloat16) = bfloat16.
:- func asin(bfloat16) = bfloat16.
:- func unchecked_asin(bfloat16) = bfloat16.
:- func acos(bfloat16) = bfloat16.
:- func unchecked_acos(bfloat16) = bfloat16.
:- func atan(bfloat16) = bfloat16.
:- func atan2(bfloat16, bfloat16) = bfloat16.
:- func sinh(bfloat16) = bfloat16.
:- func cosh(bfloat16) = bfloat16.
:- func tanh(bfloat16) = bfloat16.
:- pred have_fma is semidet.
:- func fma(bfloat16, bfloat16, bfloat16) = bfloat16.


:- implementation.
:- import_module exception, float.

:- pragma foreign_decl("C", local, "
#include <math.h>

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
").

:- func f(bfloat16) = float.
f(bfloat16_value(X)) = X.

    % C's function number Which of X and Y, in C's float. mmc passes a
    % bfloat16 as a word, so the C part takes floats.
:- func single(int, float, float) = float.
:- pragma foreign_proc("C",
    single(Which::in, X0::in, Y0::in) = (R::out),
    [will_not_call_mercury, promise_pure, thread_safe],
"
    float x = (float) X0, y = (float) Y0, r;
    switch (Which) {
    case 0: r = acosf(x); break;
    case 1: r = asinf(x); break;
    case 2: r = atanf(x); break;
    case 3: r = atan2f(x, y); break;
    case 4: r = ceilf(x); break;
    case 5: r = cosf(x); break;
    case 6: r = coshf(x); break;
    case 7: r = expf(x); break;
    case 8: r = floorf(x); break;
    case 9: r = logf(x); break;
    case 10: r = logf(y) / logf(x); break;
    case 11: r = log10f(x); break;
    case 12: r = log2f(x); break;
    case 13: r = powf(x, y); break;
    case 14: r = floorf(x + 0.5f); break;
    case 15: r = sinf(x); break;
    case 16: r = sinhf(x); break;
    case 17: r = sqrtf(x); break;
    case 18: r = tanf(x); break;
    case 19: r = tanhf(x); break;
    case 20: r = truncf(x); break;
    default: r = 0.0f; break;
    }
    R = emulated_round16((double) r);
").

pi = bfloat16_value(pi_value).
e = bfloat16_value(e_value).
:- func pi_value = float.
:- pragma foreign_proc("C", pi_value = (P::out),
    [will_not_call_mercury, promise_pure, thread_safe],
    "P = emulated_round16(3.14159265358979323846);").
:- func e_value = float.
:- pragma foreign_proc("C", e_value = (E::out),
    [will_not_call_mercury, promise_pure, thread_safe],
    "E = emulated_round16(2.7182818284590452354);").

ceiling(X) = bfloat16_value(single(4, f(X), 0.0)).
floor(X) = bfloat16_value(single(8, f(X), 0.0)).
round(X) = bfloat16_value(single(14, f(X), 0.0)).
truncate(X) = bfloat16_value(single(20, f(X), 0.0)).
sqrt(bfloat16_value(X)) = Y :-
    ( if X < 0.0 then
        throw(domain_error("math_bfloat16.sqrt"))
    else
        Y = bfloat16_value(single(17, X, 0.0))
    ).
unchecked_sqrt(X) = bfloat16_value(single(17, f(X), 0.0)).
exp(X) = bfloat16_value(single(7, f(X), 0.0)).
ln(bfloat16_value(X)) = Y :-
    ( if X =< 0.0 then
        throw(domain_error("math_bfloat16.ln"))
    else
        Y = bfloat16_value(single(9, X, 0.0))
    ).
unchecked_ln(X) = bfloat16_value(single(9, f(X), 0.0)).
log10(bfloat16_value(X)) = Y :-
    ( if X =< 0.0 then
        throw(domain_error("math_bfloat16.log10"))
    else
        Y = bfloat16_value(single(11, X, 0.0))
    ).
unchecked_log10(X) = bfloat16_value(single(11, f(X), 0.0)).
log2(bfloat16_value(X)) = Y :-
    ( if X =< 0.0 then
        throw(domain_error("math_bfloat16.log2"))
    else
        Y = bfloat16_value(single(12, X, 0.0))
    ).
unchecked_log2(X) = bfloat16_value(single(12, f(X), 0.0)).
sin(X) = bfloat16_value(single(15, f(X), 0.0)).
cos(X) = bfloat16_value(single(5, f(X), 0.0)).
tan(X) = bfloat16_value(single(18, f(X), 0.0)).
asin(bfloat16_value(X)) = Y :-
    ( if ( X < -1.0 ; X > 1.0 ) then
        throw(domain_error("math_bfloat16.asin"))
    else
        Y = bfloat16_value(single(1, X, 0.0))
    ).
unchecked_asin(X) = bfloat16_value(single(1, f(X), 0.0)).
acos(bfloat16_value(X)) = Y :-
    ( if ( X < -1.0 ; X > 1.0 ) then
        throw(domain_error("math_bfloat16.acos"))
    else
        Y = bfloat16_value(single(0, X, 0.0))
    ).
unchecked_acos(X) = bfloat16_value(single(0, f(X), 0.0)).
atan(X) = bfloat16_value(single(2, f(X), 0.0)).
sinh(X) = bfloat16_value(single(16, f(X), 0.0)).
cosh(X) = bfloat16_value(single(6, f(X), 0.0)).
tanh(X) = bfloat16_value(single(19, f(X), 0.0)).
pow(bfloat16_value(X), bfloat16_value(P)) = R :-
    ( if ( X < 0.0 ; X = 0.0, P =< 0.0 ) then
        throw(domain_error("math_bfloat16.pow"))
    else
        R = bfloat16_value(single(13, X, P))
    ).
unchecked_pow(bfloat16_value(X), bfloat16_value(P)) = bfloat16_value(single(13, X, P)).
log(bfloat16_value(B), bfloat16_value(X)) = R :-
    ( if ( X =< 0.0 ; B =< 0.0 ; B = 1.0 ) then
        throw(domain_error("math_bfloat16.log"))
    else
        R = bfloat16_value(single(10, B, X))
    ).
unchecked_log(bfloat16_value(B), bfloat16_value(X)) = bfloat16_value(single(10, B, X)).
atan2(bfloat16_value(Y), bfloat16_value(X)) = bfloat16_value(single(3, Y, X)).
have_fma :- semidet_true.
fma(bfloat16_value(X), bfloat16_value(Y), bfloat16_value(Z)) =
    bfloat16_value(fma_value(X, Y, Z)).
:- func fma_value(float, float, float) = float.
:- pragma foreign_proc("C",
    fma_value(X::in, Y::in, Z::in) = (F::out),
    [will_not_call_mercury, promise_pure, thread_safe],
"
    F = emulated_round16(fma(X, Y, Z));
").
