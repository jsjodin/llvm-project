% The standard library module bool, with the declarations of the library
% reference manual (22.01), less the enum instance, which needs the enum
% module; all implemented in Merkurius. or_list and and_list stop at the
% first element that decides.

:- module bool.
:- interface.
:- import_module list.

:- type bool
    --->    no
    ;       yes.
:- func not(bool) = bool.
:- pred not(bool::in, bool::out) is det.
:- func or(bool, bool) = bool.
:- pred or(bool::in, bool::in, bool::out) is det.
:- func xor(bool, bool) = bool.
:- func and(bool, bool) = bool.
:- pred and(bool::in, bool::in, bool::out) is det.
:- func or_list(list(bool)) = bool.
:- pred or_list(list(bool)::in, bool::out) is det.
:- func and_list(list(bool)) = bool.
:- pred and_list(list(bool)::in, bool::out) is det.
:- func pred_to_bool((pred)::((pred) is semidet)) = (bool::out) is det.

:- implementation.

not(no) = yes.
not(yes) = no.

not(no, yes).
not(yes, no).

or(yes, _) = yes.
or(no, B) = B.

or(yes, _, yes).
or(no, B, B).

xor(no, B) = B.
xor(yes, B) = not(B).

and(no, _) = no.
and(yes, B) = B.

and(no, _, no).
and(yes, B, B).

or_list(Bs) = R :-
    or_list(Bs, R).

or_list([], no).
or_list([B | Bs], R) :-
    (
        B = yes,
        R = yes
    ;
        B = no,
        or_list(Bs, R)
    ).

and_list(Bs) = R :-
    and_list(Bs, R).

and_list([], yes).
and_list([B | Bs], R) :-
    (
        B = no,
        R = no
    ;
        B = yes,
        and_list(Bs, R)
    ).

pred_to_bool(P) = ( if P then yes else no ).
