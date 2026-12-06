% A type named ':', for colon-for-modes.m: an argument of that type, written
% Type : Type, is no slip, and compiles, as with mmc.
:- module colon_type.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- type (A : B) ---> pair(A, B).
:- pred p((int : string)::in) is det.
p(_).
main(!IO) :- p(pair(1, "a")), io.write_string("ok\n", !IO).
