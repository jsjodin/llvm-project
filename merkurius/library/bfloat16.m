% The library module bfloat16, a Merkurius extension (docs/INPROGRESS.md,
% Sized floating point types): bfloat16, a bfloat16's top half, C's __bf16. Its arithmetic,
% comparisons and conversions to and from float and bfloat16 are built into
% code generation, as float's are, and each target computes them with its
% 16-bit instructions or in single precision, rounding each result; the
% rest are C's, on float, rounded back, which is exact for these
% (bfloat16 holds every bfloat16 value, and a single precision result of +, -, *
% and / rounds to the same bfloat16 as the exact one). Not in the library
% reference manual or in mmc.

:- module bfloat16.
:- interface.

:- func (bfloat16::in) + (bfloat16::in) = (bfloat16::uo) is det.
:- func (bfloat16::in) - (bfloat16::in) = (bfloat16::uo) is det.
:- func (bfloat16::in) * (bfloat16::in) = (bfloat16::uo) is det.
:- func (bfloat16::in) / (bfloat16::in) = (bfloat16::uo) is det.
:- func unchecked_quotient(bfloat16::in, bfloat16::in) = (bfloat16::uo) is det.
:- func + (bfloat16::in) = (bfloat16::uo) is det.
:- func - (bfloat16::in) = (bfloat16::uo) is det.
:- pred (bfloat16::in) < (bfloat16::in) is semidet.
:- pred (bfloat16::in) =< (bfloat16::in) is semidet.
:- pred (bfloat16::in) >= (bfloat16::in) is semidet.
:- pred (bfloat16::in) > (bfloat16::in) is semidet.

    % The float rounded to the nearest bfloat16, ties to even; out of its
    % range, an infinity.
    %
:- func from_float(float) = bfloat16.

    % The bfloat16 as a float, exactly.
    %
:- func to_float(bfloat16) = float.

    % The float32 rounded to the nearest bfloat16, ties to even; out of
    % its range, an infinity.
    %
:- func from_float32(float32) = bfloat16.

    % The bfloat16 as a float32, exactly.
    %
:- func to_float32(bfloat16) = float32.

    % The int rounded to the nearest bfloat16, ties to even.
    %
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

    % bits(X) = Bits and from_bits(Bits) = X:
    %
    % A Merkurius extension. The float's IEEE bits, as an unsigned integer
    % of its width, and the float of those bits: neither changes them, so
    % bits(-0.0) is not bits(0.0), and a NaN keeps its payload. A program
    % that wants -0.0 as 0.0 adds 0.0 first. Both are built into code
    % generation, as bit casts.
    %
:- func bits(bfloat16) = uint16.
:- func from_bits(uint16) = bfloat16.

:- implementation.

:- pragma foreign_decl("C", local, "
#include <math.h>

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
").

% A bfloat16 out of the range of int converts to min_int, as float's do;
% X rounds to floor(X + 0.5), in single precision, which is exact.
:- pragma foreign_proc("C",
    ceiling_to_int(F::in) = (N::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    float x = ceilf(F);
    N = x >= -0x1p63f && x < 0x1p63f ? (MR_Integer) x : INTPTR_MIN;
").

:- pragma foreign_proc("C",
    floor_to_int(F::in) = (N::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    float x = floorf(F);
    N = x >= -0x1p63f && x < 0x1p63f ? (MR_Integer) x : INTPTR_MIN;
").

:- pragma foreign_proc("C",
    round_to_int(F::in) = (N::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    float x = floorf(F + 0.5f);
    N = x >= -0x1p63f && x < 0x1p63f ? (MR_Integer) x : INTPTR_MIN;
").

:- pragma foreign_proc("C",
    truncate_to_int(F::in) = (N::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    float x = F;
    N = x >= -0x1p63f && x < 0x1p63f ? (MR_Integer) x : INTPTR_MIN;
").

% max and min are those of the comparisons, as float's are.
:- pragma foreign_proc("C",
    abs(X::in) = (A::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    A = fabsf(X);
").

:- pragma foreign_proc("C",
    max(X::in, Y::in) = (M::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    M = X >= Y ? X : Y;
").

:- pragma foreign_proc("C",
    min(X::in, Y::in) = (M::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    M = X <= Y ? X : Y;
").

% pow multiplies by squaring, each product rounded to bfloat16, as float.pow
% does in double.
:- pragma foreign_proc("C",
    pow(X::in, N::in) = (P::out),
    [will_not_call_merkurius, may_throw_exception, promise_pure, thread_safe],
"
    if (X == 0.0f && N < 0) {
        merk_library_error(\"domain_error(\\\"bfloat16.pow: zero base\\\")\");
    }
    MR_Integer n = N < 0 ? -N : N;
    MR_BFloat16 x = X, p = 1.0f;
    while (n > 0) {
        if (n & 1) {
            p *= x;
        }
        x *= x;
        n >>= 1;
    }
    P = N < 0 ? 1.0f / p : p;
").

:- pragma foreign_proc("C",
    is_infinite(X::in),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    SUCCESS_INDICATOR = isinf(X);
").

:- pragma foreign_proc("C",
    is_inf(X::in),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    SUCCESS_INDICATOR = isinf(X);
").

:- pragma foreign_proc("C",
    is_nan(X::in),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    SUCCESS_INDICATOR = isnan(X);
").

:- pragma foreign_proc("C",
    is_nan_or_infinite(X::in),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    SUCCESS_INDICATOR = !isfinite(X);
").

:- pragma foreign_proc("C",
    is_nan_or_inf(X::in),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    SUCCESS_INDICATOR = !isfinite(X);
").

:- pragma foreign_proc("C",
    is_finite(X::in),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    SUCCESS_INDICATOR = isfinite(X);
").

:- pragma foreign_proc("C",
    is_zero(X::in),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    SUCCESS_INDICATOR = X == 0.0f;
").

:- pragma foreign_proc("C",
    max = (F::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    F = 0x1.fep127;
").

:- pragma foreign_proc("C",
    min = (F::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    F = 0x1p-126;
").

:- pragma foreign_proc("C",
    infinity = (F::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    F = INFINITY;
").

:- pragma foreign_proc("C",
    epsilon = (F::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    F = 0x1p-7;
").

:- pragma foreign_proc("C",
    radix = (N::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    N = 2;
").

:- pragma foreign_proc("C",
    mantissa_digits = (N::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    N = 8;
").

:- pragma foreign_proc("C",
    min_exponent = (N::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    N = -125;
").

:- pragma foreign_proc("C",
    max_exponent = (N::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    N = 128;
").
