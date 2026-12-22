% DESIGN: Foreign code
% will_not_call_merkurius C is taken not to throw, as the reference manual
% says ("Foreign code attributes"), so C that names the runtime's throws
% must say may_throw_exception: otherwise a try around its call would be
% removed.
% ORACLE: none
%
% RUN: not merkc -fc1 -emit-merk %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error:
% CHECK: reject-unmarked-throw.m:[[@LINE+8]]:{{[0-9]+}}: error: this foreign_proc's C throws, but it is will_not_call_merkurius, which says it does not; add may_throw_exception
:- module reject_unmarked_throw.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- pragma foreign_decl("C", "void merk_library_error(const char *);").
:- pred p(int::in, int::out) is det.
:- pragma foreign_proc("C", p(X::in, Y::out),
    [promise_pure, will_not_call_merkurius],
"
    if (X < 0) {
        merk_library_error(\"software_error(\\\"negative\\\")\");
    }
    Y = X;
").

main(!IO) :- p(1, X), io.write_int(X, !IO), io.nl(!IO).
