% Seeing through an imported abstract type after checking skips the types
% that are not subtypes, which have no supertype: here veg, which a coerce
% from a subtype looks up, crashed it.
%
% RUN: not merkc -I %S/Inputs %s -o %t 2>&1 | FileCheck --implicit-check-not=error: %s
% CHECK: hidden-equivalences-coerce.m:[[@LINE+21]]:9: error: cannot coerce from hidden_equivalences_coerce.citrus to hidden_equivalences_coerce.veg

:- module hidden_equivalences_coerce.
:- interface.
:- pred main(veg::out) is det.
:- type fruit
    --->    apple
    ;       lemon
    ;       orange.
:- type citrus =< fruit
    --->    lemon
    ;       orange.
:- type veg
    --->    carrot
    ;       leek.
:- implementation.
:- import_module hidden_types.

main(Y) :-
    X = lemon : citrus,
    _ = weight(1.0),
    Y = coerce(X).
