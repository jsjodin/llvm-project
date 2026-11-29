% math_float16 for mmc, which has none: the oracle's stand-in for
% Merkurius' library/math_float16.m, for the float16 instances of templated
% conformance tests (utils/conformance/instantiate.py). Each function is
% C's single-precision one, on the argument as a float, with the result
% rounded once to float16, as the library's are, with the library's domain
% checks, which throw domain_error("math_float16.Name"). fma is C's double
% one, rounded once.


:- module math_float16.
:- interface.
:- import_module float16.

:- func pi = float16.
:- func e = float16.
:- func ceiling(float16) = float16.
:- func floor(float16) = float16.
:- func round(float16) = float16.
:- func truncate(float16) = float16.
:- func sqrt(float16) = float16.
:- func unchecked_sqrt(float16) = float16.
:- func pow(float16, float16) = float16.
:- func unchecked_pow(float16, float16) = float16.
:- func exp(float16) = float16.
:- func ln(float16) = float16.
:- func unchecked_ln(float16) = float16.
:- func log10(float16) = float16.
:- func unchecked_log10(float16) = float16.
:- func log2(float16) = float16.
:- func unchecked_log2(float16) = float16.
:- func log(float16, float16) = float16.
:- func unchecked_log(float16, float16) = float16.
:- func sin(float16) = float16.
:- func cos(float16) = float16.
:- func tan(float16) = float16.
:- func asin(float16) = float16.
:- func unchecked_asin(float16) = float16.
:- func acos(float16) = float16.
:- func unchecked_acos(float16) = float16.
:- func atan(float16) = float16.
:- func atan2(float16, float16) = float16.
:- func sinh(float16) = float16.
:- func cosh(float16) = float16.
:- func tanh(float16) = float16.
:- pred have_fma is semidet.
:- func fma(float16, float16, float16) = float16.


:- implementation.
:- import_module exception, float.

:- pragma foreign_decl("C", local, "
#include <math.h>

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
").

:- func f(float16) = float.
f(float16_value(X)) = X.

    % C's function number Which of X and Y, in C's float. mmc passes a
    % float16 as a word, so the C part takes floats.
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

pi = float16_value(pi_value).
e = float16_value(e_value).
:- func pi_value = float.
:- pragma foreign_proc("C", pi_value = (P::out),
    [will_not_call_mercury, promise_pure, thread_safe],
    "P = emulated_round16(3.14159265358979323846);").
:- func e_value = float.
:- pragma foreign_proc("C", e_value = (E::out),
    [will_not_call_mercury, promise_pure, thread_safe],
    "E = emulated_round16(2.7182818284590452354);").

ceiling(X) = float16_value(single(4, f(X), 0.0)).
floor(X) = float16_value(single(8, f(X), 0.0)).
round(X) = float16_value(single(14, f(X), 0.0)).
truncate(X) = float16_value(single(20, f(X), 0.0)).
sqrt(float16_value(X)) = Y :-
    ( if X < 0.0 then
        throw(domain_error("math_float16.sqrt"))
    else
        Y = float16_value(single(17, X, 0.0))
    ).
unchecked_sqrt(X) = float16_value(single(17, f(X), 0.0)).
exp(X) = float16_value(single(7, f(X), 0.0)).
ln(float16_value(X)) = Y :-
    ( if X =< 0.0 then
        throw(domain_error("math_float16.ln"))
    else
        Y = float16_value(single(9, X, 0.0))
    ).
unchecked_ln(X) = float16_value(single(9, f(X), 0.0)).
log10(float16_value(X)) = Y :-
    ( if X =< 0.0 then
        throw(domain_error("math_float16.log10"))
    else
        Y = float16_value(single(11, X, 0.0))
    ).
unchecked_log10(X) = float16_value(single(11, f(X), 0.0)).
log2(float16_value(X)) = Y :-
    ( if X =< 0.0 then
        throw(domain_error("math_float16.log2"))
    else
        Y = float16_value(single(12, X, 0.0))
    ).
unchecked_log2(X) = float16_value(single(12, f(X), 0.0)).
sin(X) = float16_value(single(15, f(X), 0.0)).
cos(X) = float16_value(single(5, f(X), 0.0)).
tan(X) = float16_value(single(18, f(X), 0.0)).
asin(float16_value(X)) = Y :-
    ( if ( X < -1.0 ; X > 1.0 ) then
        throw(domain_error("math_float16.asin"))
    else
        Y = float16_value(single(1, X, 0.0))
    ).
unchecked_asin(X) = float16_value(single(1, f(X), 0.0)).
acos(float16_value(X)) = Y :-
    ( if ( X < -1.0 ; X > 1.0 ) then
        throw(domain_error("math_float16.acos"))
    else
        Y = float16_value(single(0, X, 0.0))
    ).
unchecked_acos(X) = float16_value(single(0, f(X), 0.0)).
atan(X) = float16_value(single(2, f(X), 0.0)).
sinh(X) = float16_value(single(16, f(X), 0.0)).
cosh(X) = float16_value(single(6, f(X), 0.0)).
tanh(X) = float16_value(single(19, f(X), 0.0)).
pow(float16_value(X), float16_value(P)) = R :-
    ( if ( X < 0.0 ; X = 0.0, P =< 0.0 ) then
        throw(domain_error("math_float16.pow"))
    else
        R = float16_value(single(13, X, P))
    ).
unchecked_pow(float16_value(X), float16_value(P)) = float16_value(single(13, X, P)).
log(float16_value(B), float16_value(X)) = R :-
    ( if ( X =< 0.0 ; B =< 0.0 ; B = 1.0 ) then
        throw(domain_error("math_float16.log"))
    else
        R = float16_value(single(10, B, X))
    ).
unchecked_log(float16_value(B), float16_value(X)) = float16_value(single(10, B, X)).
atan2(float16_value(Y), float16_value(X)) = float16_value(single(3, Y, X)).
have_fma :- semidet_true.
fma(float16_value(X), float16_value(Y), float16_value(Z)) =
    float16_value(fma_value(X, Y, Z)).
:- func fma_value(float, float, float) = float.
:- pragma foreign_proc("C",
    fma_value(X::in, Y::in, Z::in) = (F::out),
    [will_not_call_mercury, promise_pure, thread_safe],
"
    F = emulated_round16(fma(X, Y, Z));
").
