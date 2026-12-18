% math's functions on bfloat16, a Merkurius extension (docs/INPROGRESS.md,
% Sized floating point types), under math's names, so that a program that
% imports both calls the one of its argument's type. As math's, they have
% no definitions here: code generation builds them into math dialect
% operations on the argument extended exactly to f32, rounding the result
% once to bfloat16 (fma in f64), checking the same domains as math's,
% throwing domain_error("math_bfloat16.Name"). math's solve_quadratic has
% no bfloat16 form.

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

    % fma is an operation of its own on every target so far.
have_fma :- semidet_succeed.
