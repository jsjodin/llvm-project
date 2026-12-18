% math's functions on float32, a Merkurius extension (docs/INPROGRESS.md,
% Sized floating point types), under math's names, so that a program that
% imports both calls the one of its argument's type. As math's, they have
% no definitions here: code generation builds them into math dialect
% operations on f32, checking the same domains as math's, throwing
% domain_error("math_float32.Name"). math's solve_quadratic has no float32
% form.

:- module math_float32.
:- interface.
:- import_module float32.

:- func pi = float32.
:- func e = float32.
:- func ceiling(float32) = float32.
:- func floor(float32) = float32.
:- func round(float32) = float32.
:- func truncate(float32) = float32.
:- func sqrt(float32) = float32.
:- func unchecked_sqrt(float32) = float32.
:- func pow(float32, float32) = float32.
:- func unchecked_pow(float32, float32) = float32.
:- func exp(float32) = float32.
:- func ln(float32) = float32.
:- func unchecked_ln(float32) = float32.
:- func log10(float32) = float32.
:- func unchecked_log10(float32) = float32.
:- func log2(float32) = float32.
:- func unchecked_log2(float32) = float32.
:- func log(float32, float32) = float32.
:- func unchecked_log(float32, float32) = float32.
:- func sin(float32) = float32.
:- func cos(float32) = float32.
:- func tan(float32) = float32.
:- func asin(float32) = float32.
:- func unchecked_asin(float32) = float32.
:- func acos(float32) = float32.
:- func unchecked_acos(float32) = float32.
:- func atan(float32) = float32.
:- func atan2(float32, float32) = float32.
:- func sinh(float32) = float32.
:- func cosh(float32) = float32.
:- func tanh(float32) = float32.
    % The cube root, defined everywhere: a Merkurius extension.
:- func cbrt(float32) = float32.
:- pred have_fma is semidet.
:- func fma(float32, float32, float32) = float32.

:- implementation.

    % fma is an operation of its own on every target so far.
have_fma :- semidet_succeed.
