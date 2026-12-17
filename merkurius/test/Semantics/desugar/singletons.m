% Singleton variables: a named variable that occurs only once in its scope,
% and an _X that occurs more than once, are warned about at the occurrence,
% or the first, as mmc does without --no-warn-singleton-variables (mmc warns
% at each occurrence of an _X). The scope
% is the variable as implicit quantification makes it, counted in the
% source: a name local to each of parallel goals is a variable in each, and
% some, all and a lambda expression's arguments make new ones. Apart from the
% loop, the module gives mmc's warnings.
%
% RUN: merkc -fc1 -fdo-loops -fdebug-dump-determinism %s 2>&1 >/dev/null \
% RUN:   | FileCheck %s --implicit-check-not=warning: --implicit-check-not=error:
% RUN: merkc -fc1 -fdo-loops -fdebug-dump-determinism -Wno-singleton-variables %s 2>&1 >/dev/null \
% RUN:   | FileCheck %s --check-prefix=OFF --allow-empty
% OFF-NOT: [-Wsingleton-variables]

:- module singletons.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is cc_multi.
:- implementation.
:- import_module exception, int, list.

:- pred head(int::in, int::out) is det.
head(X, 1).
% CHECK: [[@LINE-1]]:6: warning: variable X occurs only once in this scope [-Wsingleton-variables]

:- pred body(int::in, int::out) is det.
body(_, Y) :-
    Z = 3,
% CHECK: [[@LINE-1]]:5: warning: variable Z occurs only once in this scope [-Wsingleton-variables]
    Y = 2.

    % Each _ is a variable of its own; an _X used twice is warned about.
:- pred underscores(int::in, int::out) is det.
underscores(_, Y) :-
    _ = 1,
    _A = 2,
    _B = 3,
% CHECK: [[@LINE-1]]:5: warning: variable _B occurs more than once in this scope [-Wsingleton-variables]
    _B = 3,
    Y = 4.

    % P is local to each disjunct, so the second one's is alone.
:- pred disjuncts(int::out) is multi.
disjuncts(R) :-
    ( R = 1, P = 2, P = 2
    ; R = 2,
      P = 3
% CHECK: [[@LINE-1]]:7: warning: variable P occurs only once in this scope [-Wsingleton-variables]
    ).

    % Q occurs after the disjunction, so it is one variable.
:- pred nonlocal(int::out) is nondet.
nonlocal(R) :-
    ( R = 1, Q = 2
    ; R = 2, Q = 3
    ),
    Q = 2.

:- pred branches(int::in, int::out) is det.
branches(X, Y) :-
    ( if X = 1 then
        Y = W, W = 1
    else
        Y = 0,
        W = 2
% CHECK: [[@LINE-1]]:9: warning: variable W occurs only once in this scope [-Wsingleton-variables]
    ).

    % The list of some is not an occurrence, and its U is apart from the
    % U after it.
:- pred quantified(int::out) is det.
quantified(Y) :-
    some [U] ( U = 1 ),
% CHECK: [[@LINE-1]]:16: warning: variable U occurs only once in this scope [-Wsingleton-variables]
    some [V] ( V = 1, V = 1 ),
% CHECK: [[@LINE-1]]:5: warning: variable V has overlapping scopes
    V = 3,
% CHECK: [[@LINE-1]]:5: warning: variable V occurs only once in this scope [-Wsingleton-variables]
    Y = 2.

    % A lambda expression's arguments are its own; the rest of its body may
    % hold the clause's variables.
:- pred lambdas(int::in, int::out) is det.
lambdas(X, Y) :-
    F = (func(A) = 2),
% CHECK: [[@LINE-1]]:15: warning: variable A occurs only once in this scope [-Wsingleton-variables]
    G = (func(B) = X + B),
    Y = F(1) + G(2).

    % Each of two lambda expressions has its own K.
:- pred two_lambdas(int::out) is det.
two_lambdas(Y) :-
    F = (func(A) = K :- K = A),
    G = (func(B) = K :- K = B),
    Y = F(1) + G(2).

:- pred catches(int::in, int::out, io::di, io::uo) is cc_multi.
catches(X, Y, !IO) :-
    ( try [io(!IO)] (
        io.write_int(X, !IO), M = 1
      )
    then Y = M
    catch software_error(E) -> Y = 0
% CHECK: [[@LINE-1]]:26: warning: variable E occurs only once in this scope [-Wsingleton-variables]
    catch_any F -> Y = 1
% CHECK: [[@LINE-1]]:15: warning: variable F occurs only once in this scope [-Wsingleton-variables]
    ).

:- pred disabled(int::out) is det.
disabled(Y) :-
    disable_warnings [singleton_vars] ( Z = 1 ),
    Y = 2,
    W = 3.
% CHECK: [[@LINE-1]]:5: warning: variable W occurs only once in this scope [-Wsingleton-variables]

    % State variables have warnings of their own.
:- pred state(int::in, int::out) is det.
state(!S) :- true.

:- pred grammar(int::in, list(int)::in, list(int)::out) is semidet.
grammar(X) --> [Y], { Z = 1 }.
% CHECK: [[@LINE-1]]:9: warning: variable X occurs only once in this scope [-Wsingleton-variables]
% CHECK: [[@LINE-2]]:17: warning: variable Y occurs only once in this scope [-Wsingleton-variables]
% CHECK: [[@LINE-3]]:23: warning: variable Z occurs only once in this scope [-Wsingleton-variables]

    % A loop's body is quantified as a lambda expression's is (merkc only).
:- pred loop(list(int)::in) is det.
loop(L) :-
    ( foreach(X, L) do true ).
% CHECK: [[@LINE-1]]:15: warning: variable X occurs only once in this scope [-Wsingleton-variables]

main(!IO) :-
    catches(1, _, !IO).
