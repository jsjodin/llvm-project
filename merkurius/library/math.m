% A stub of the standard library module math. The declarations are those
% of the library reference manual (22.01), and cbrt, a Merkurius extension,
% as Mercury has no cube root; see README.md. Its functions have no
% definitions here: code generation builds each call of them, and each
% closure, into math dialect operations after the domain check mmc's
% programs make, throwing domain_error("math.Name") if it does not hold
% (design document, Code generation, Arithmetic). have_fma is defined
% here; solve_quadratic is not implemented yet.

:- module math.
:- interface.

:- func pi = float.
:- func e = float.
:- func ceiling(float) = float.
:- func floor(float) = float.
:- func round(float) = float.
:- func truncate(float) = float.
:- func sqrt(float) = float.
:- func unchecked_sqrt(float) = float.
:- type quadratic_roots
    --->    no_roots
    ;       one_root(float)
    ;       two_roots(float, float).
:- func solve_quadratic(float, float, float) = quadratic_roots.
:- func pow(float, float) = float.
:- func unchecked_pow(float, float) = float.
:- func exp(float) = float.
:- func ln(float) = float.
:- func unchecked_ln(float) = float.
:- func log10(float) = float.
:- func unchecked_log10(float) = float.
:- func log2(float) = float.
:- func unchecked_log2(float) = float.
:- func log(float, float) = float.
:- func unchecked_log(float, float) = float.
:- func sin(float) = float.
:- func cos(float) = float.
:- func tan(float) = float.
:- func asin(float) = float.
:- func unchecked_asin(float) = float.
:- func acos(float) = float.
:- func unchecked_acos(float) = float.
:- func atan(float) = float.
:- func atan2(float, float) = float.
:- func sinh(float) = float.
:- func cosh(float) = float.
:- func tanh(float) = float.
    % The cube root, defined everywhere: a Merkurius extension.
:- func cbrt(float) = float.
:- pred have_fma is semidet.
:- func fma(float, float, float) = float.

:- implementation.

    % fma is an operation of its own on every target so far.
have_fma :- semidet_succeed.
