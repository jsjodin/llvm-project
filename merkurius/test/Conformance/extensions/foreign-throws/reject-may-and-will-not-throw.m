% DESIGN: Foreign code
% may_throw_exception says that a foreign_proc's C throws itself, so it
% contradicts will_not_throw_exception.
% ORACLE: none
%
% RUN: not merkc -fc1 -emit-merk %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error:
% CHECK: reject-may-and-will-not-throw.m:[[@LINE+7]]:{{[0-9]+}}: error: a foreign_proc may not be both may_throw_exception and will_not_throw_exception
:- module reject_may_and_will_not_throw.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- pred p(int::out) is det.
:- pragma foreign_proc("C", p(X::out),
    [promise_pure, will_not_call_merkurius, may_throw_exception,
        will_not_throw_exception],
    "X = 1;").

main(!IO) :- p(X), io.write_int(X, !IO), io.nl(!IO).
