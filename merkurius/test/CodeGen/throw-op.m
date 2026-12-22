% throw/1 is merk.throw, with the type_info the call would pass: of a known
% type, of a type variable, which the caller passes, and of an existential
% type, which comes from where its value was made (univ_value). Each is
% caught as before. OUTPUT is mmc's.
%
% RUN: merkc -fc1 -emit-merk %s -o - | FileCheck %s --check-prefix=MERK
% RUN: merkc -O0 %s -o %t0
% RUN: %t0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -O2 %s -o %t2
% RUN: %t2 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
%
% MERK-LABEL: merk.proc private @throw_op.known_1_0(
% MERK: %[[INT:.*]] = merk.type_info "int/0"
% MERK: merk.throw %{{.*}} : i64 type %[[INT]]
% MERK-NEXT: merk.fail
% MERK-LABEL: merk.proc private @throw_op.any_1_0(
% MERK-SAME: %[[T:[^:]*]]: !merk.type_info
% MERK: merk.throw %{{.*}} : !merk.word type %[[T]]
% MERK-NOT: merk.call @exception.throw_1_0
%
% OUTPUT:caught 7
% OUTPUT-NEXT:caught "text"
% OUTPUT-NEXT:caught 2.5
% OUTPUT-NOT:{{.}}

:- module throw_op.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is cc_multi.
:- implementation.
:- import_module exception, univ.

:- pred known(int::in) is erroneous.
known(N) :- throw(N).

:- pred any(T::in) is erroneous.
any(X) :- throw(X).

:- pred again(univ::in) is erroneous.
again(U) :- throw(univ_value(U)).

:- pred report(exception_result({})::in, io::di, io::uo) is det.
report(R, !IO) :-
    ( if R = exception(U) then
        io.write_string("caught ", !IO),
        io.write(univ_value(U), !IO),
        io.nl(!IO)
    else
        io.write_string("no exception\n", !IO)
    ).

main(!IO) :-
    try(pred({}::out) is det :- known(7), R1),
    report(R1, !IO),
    try(pred({}::out) is det :- any("text"), R2),
    report(R2, !IO),
    try(pred({}::out) is det :- again(univ(2.5)), R3),
    report(R3, !IO).
