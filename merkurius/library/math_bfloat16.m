% math's functions on bfloat16, a Merkurius extension (docs/INPROGRESS.md,
% Sized floating point types), under math's names, so that a program that
% imports both calls the one of its argument's type. They are C's
% single-precision functions, sqrtf and so on, on the argument converted
% exactly to float, with the result rounded to bfloat16: exact for sqrt, which
% bfloat16 holds enough bits for, and for the rest as close as sinf and the
% like are. fma is C's double one, rounded once. They check the same domains
% as math's, throwing domain_error("math_bfloat16.Name"). math's
% solve_quadratic has no bfloat16 form.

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
    % The cube root, defined everywhere: a Merkurius extension.
:- func cbrt(bfloat16) = bfloat16.
:- pred have_fma is semidet.
:- func fma(bfloat16, bfloat16, bfloat16) = bfloat16.

:- implementation.

:- pragma foreign_decl("C", local, "
#include <math.h>
#include <stdio.h>
#include <string.h>

/* An error of the library's, with its text as mmc reports it uncaught,
   which the runtime throws as its value (runtime/exception.cpp). A GPU's
   runtime reports it, under its own name, as nothing catches it there. */
#ifdef __AMDGPU__
void merk_device_uncaught_exception(const char *exception)
    __attribute__((noreturn));
#define merk_library_error merk_device_uncaught_exception
#else
void merk_library_error(const char *exception) __attribute__((noreturn));
#endif

static void merk_domain_error(const char *what)
{
    char buffer[256];
    snprintf(buffer, sizeof buffer, \"domain_error(\\\"%s\\\")\", what);
    merk_library_error(buffer);
}

/* A double rounded to bfloat16, to nearest even: through float rounded to
   odd, which rounds once correctly, where a double's conversion to __bf16
   calls __truncdfbf2, which libgcc before GCC 13 lacks (lib/CodeGen/
   MLIRGenBuiltins.cpp, RoundToOddFloat32, does the same). */
static MR_BFloat16 merk_double_to_bfloat16(double d)
{
    float f = (float) d;
    if ((double) f != d && d == d) {
        uint32_t bits;
        memcpy(&bits, &f, sizeof bits);
        if (fabs((double) f) > fabs(d)) {
            bits -= 1;
        }
        bits |= 1;
        memcpy(&f, &bits, sizeof f);
    }
    return (MR_BFloat16) f;
}
").

:- pragma foreign_proc("C",
    pi = (P::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    P = 3.14159265358979323846;
").

:- pragma foreign_proc("C",
    e = (E::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    E = 2.7182818284590452354;
").

% round(X) is floor(X + 0.5f): a fraction of 0.5f rounds up.
:- pragma foreign_proc("C",
    ceiling(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Y = ceilf(X);
").

:- pragma foreign_proc("C",
    floor(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Y = floorf(X);
").

:- pragma foreign_proc("C",
    round(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Y = floorf(X + 0.5f);
").

:- pragma foreign_proc("C",
    truncate(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Y = truncf(X);
").

:- pragma foreign_proc("C",
    sqrt(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    if (X < 0.0f) {
        merk_domain_error(\"math_bfloat16.sqrt\");
    }
    Y = sqrtf(X);
").

:- pragma foreign_proc("C",
    unchecked_sqrt(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Y = sqrtf(X);
").

:- pragma foreign_proc("C",
    pow(X::in, P::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    if (X < 0.0f || (X == 0.0f && P <= 0.0f)) {
        merk_domain_error(\"math_bfloat16.pow\");
    }
    Y = powf(X, P);
").

:- pragma foreign_proc("C",
    unchecked_pow(X::in, P::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Y = powf(X, P);
").

:- pragma foreign_proc("C",
    ln(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    if (X <= 0.0f) {
        merk_domain_error(\"math_bfloat16.ln\");
    }
    Y = logf(X);
").

:- pragma foreign_proc("C",
    unchecked_ln(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Y = logf(X);
").

:- pragma foreign_proc("C",
    log10(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    if (X <= 0.0f) {
        merk_domain_error(\"math_bfloat16.log10\");
    }
    Y = log10f(X);
").

:- pragma foreign_proc("C",
    unchecked_log10(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Y = log10f(X);
").

:- pragma foreign_proc("C",
    log2(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    if (X <= 0.0f) {
        merk_domain_error(\"math_bfloat16.log2\");
    }
    Y = log2f(X);
").

:- pragma foreign_proc("C",
    unchecked_log2(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Y = log2f(X);
").

:- pragma foreign_proc("C",
    log(B::in, X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    if (X <= 0.0f || B <= 0.0f || B == 1.0f) {
        merk_domain_error(\"math_bfloat16.log\");
    }
    Y = logf(X) / logf(B);
").

:- pragma foreign_proc("C",
    unchecked_log(B::in, X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Y = logf(X) / logf(B);
").

:- pragma foreign_proc("C",
    asin(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    if (X < -1.0f || X > 1.0f) {
        merk_domain_error(\"math_bfloat16.asin\");
    }
    Y = asinf(X);
").

:- pragma foreign_proc("C",
    unchecked_asin(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Y = asinf(X);
").

:- pragma foreign_proc("C",
    acos(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    if (X < -1.0f || X > 1.0f) {
        merk_domain_error(\"math_bfloat16.acos\");
    }
    Y = acosf(X);
").

:- pragma foreign_proc("C",
    unchecked_acos(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Y = acosf(X);
").

:- pragma foreign_proc("C",
    exp(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Y = expf(X);
").

:- pragma foreign_proc("C",
    sin(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Y = sinf(X);
").

:- pragma foreign_proc("C",
    cos(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Y = cosf(X);
").

:- pragma foreign_proc("C",
    tan(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Y = tanf(X);
").

:- pragma foreign_proc("C",
    atan(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Y = atanf(X);
").

:- pragma foreign_proc("C",
    sinh(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Y = sinhf(X);
").

:- pragma foreign_proc("C",
    cosh(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Y = coshf(X);
").

:- pragma foreign_proc("C",
    tanh(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Y = tanhf(X);
").

:- pragma foreign_proc("C",
    cbrt(X::in) = (Y::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Y = cbrtf(X);
").

:- pragma foreign_proc("C",
    atan2(Y::in, X::in) = (A::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    A = atan2f(Y, X);
").

:- pragma foreign_proc("C",
    have_fma,
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    SUCCESS_INDICATOR = MR_TRUE;
").

:- pragma foreign_proc("C",
    fma(X::in, Y::in, Z::in) = (F::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    F = merk_double_to_bfloat16(fma(X, Y, Z));
").
