% math's functions on float16, a Merkurius extension (docs/INPROGRESS.md,
% Sized floating point types), under math's names, so that a program that
% imports both calls the one of its argument's type. As math's, they have
% no definitions here: code generation builds them into math dialect
% operations on the argument extended exactly to f32, rounding the result
% once to float16 (fma in f64), checking the same domains as math's,
% throwing domain_error("math_float16.Name"). math's solve_quadratic has no
% float16 form.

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
    % The cube root, defined everywhere: a Merkurius extension.
:- func cbrt(float16) = float16.
:- pred have_fma is semidet.
:- func fma(float16, float16, float16) = float16.

:- implementation.

    % fma is an operation of its own on every target so far.
have_fma :- semidet_succeed.
