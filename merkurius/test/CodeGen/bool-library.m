% The library's bool module, compiled into libmerkstd: not, or, and and
% xor on every pair, as functions and as predicates, or_list and and_list on
% lists that the first, a later or no element decides, pred_to_bool with a
% semidet closure, and the functions as closures. The output is mmc's for
% the same program.
%
% RUN: merkc %s -o %t && %t | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -O2 %s -o %t2 && %t2 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace

:- module bool_library.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module bool, int, list.

:- pred w(bool::in, io::di, io::uo) is det.
w(B, !IO) :-
    io.write_char(' ', !IO),
    io.write(B, !IO).

:- func bools = list(bool).
:- pragma no_inline(bools/0).
bools = [no, yes].

:- func negate(bool) = bool.
negate(X) = bool.not(X).

:- pred is_even(int::in) is semidet.
is_even(N) :-
    N mod 2 = 0.

:- pred pairs(list(bool)::in, io::di, io::uo) is det.
pairs([], !IO).
pairs([A | As], !IO) :-
    list.foldl(pair(A), bools, !IO),
    pairs(As, !IO).

:- pred pair(bool::in, bool::in, io::di, io::uo) is det.
pair(A, B, !IO) :-
    io.write({A, B}, !IO),
    io.write_char(':', !IO),
    w(bool.or(A, B), !IO),
    w(bool.and(A, B), !IO),
    w(bool.xor(A, B), !IO),
    bool.or(A, B, Or),
    bool.and(A, B, And),
    w(Or, !IO),
    w(And, !IO),
    io.nl(!IO).

main(!IO) :-
    list.foldl(
        ( pred(B::in, !.IO::di, !:IO::uo) is det :-
            io.write(B, !IO),
            io.write_char(':', !IO),
            w(bool.not(B), !IO),
            bool.not(B, N),
            w(N, !IO),
            io.nl(!IO)
        ), bools, !IO),
    pairs(bools, !IO),
    Lists = [[], [no], [yes], [no, no], [no, yes], [yes, no], [yes, yes],
        [no, no, yes, no]],
    list.foldl(
        ( pred(L::in, !.IO::di, !:IO::uo) is det :-
            io.write(L, !IO),
            io.write_char(':', !IO),
            w(bool.or_list(L), !IO),
            w(bool.and_list(L), !IO),
            bool.or_list(L, Or),
            bool.and_list(L, And),
            w(Or, !IO),
            w(And, !IO),
            io.nl(!IO)
        ), Lists, !IO),
    list.foldl(
        ( pred(N::in, !.IO::di, !:IO::uo) is det :-
            w(bool.pred_to_bool((pred) is semidet :- is_even(N)), !IO)
        ), [1, 2, 3, 4], !IO),
    io.nl(!IO),
    % The functions as closures.
    io.write(list.foldl(func(X, A) = bool.or(X, A), bools, no), !IO), io.nl(!IO),
    io.write(list.foldl(func(X, A) = bool.and(X, A), bools, yes), !IO), io.nl(!IO),
    io.write(list.map(negate, bools), !IO), io.nl(!IO),
    io.write(list.foldl(bool.xor, [yes, yes, yes], no), !IO), io.nl(!IO).

% OUTPUT:no: yes yes
% OUTPUT-NEXT:yes: no no
% OUTPUT-NEXT:{no, no}: no no no no no
% OUTPUT-NEXT:{no, yes}: yes no yes yes no
% OUTPUT-NEXT:{yes, no}: yes no yes yes no
% OUTPUT-NEXT:{yes, yes}: yes yes no yes yes
% OUTPUT-NEXT:[]: no yes no yes
% OUTPUT-NEXT:[no]: no no no no
% OUTPUT-NEXT:[yes]: yes yes yes yes
% OUTPUT-NEXT:[no, no]: no no no no
% OUTPUT-NEXT:[no, yes]: yes no yes no
% OUTPUT-NEXT:[yes, no]: yes no yes no
% OUTPUT-NEXT:[yes, yes]: yes yes yes yes
% OUTPUT-NEXT:[no, no, yes, no]: yes no yes no
% OUTPUT-NEXT: no yes no yes
% OUTPUT-NEXT:yes
% OUTPUT-NEXT:no
% OUTPUT-NEXT:[yes, no]
% OUTPUT-NEXT:yes
% OUTPUT-NOT:{{.}}
