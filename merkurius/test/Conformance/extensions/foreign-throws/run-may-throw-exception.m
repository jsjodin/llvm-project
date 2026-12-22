% DESIGN: Foreign code
% A try around a will_not_call_merkurius foreign_proc's call cannot catch
% anything, so it is an if-then-else; one around a may_throw_exception
% foreign_proc's call stays, and catches what the C throws.
% ORACLE: none
%
% RUN: merkc -fc1 -emit-llvm %s -o - | FileCheck %s --check-prefix=LLVM
% RUN: merkc -O0 %s -o %t0 && %t0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -O2 %s -o %t2 && %t2 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t2 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
%
% LLVM-LABEL: define {{.*}} @run_may_throw_exception.safe_2_0(
% LLVM-NOT:   merk_try
% LLVM:       ret
% LLVM-LABEL: define {{.*}} @run_may_throw_exception.checked_2_0(
% LLVM:       call {{.*}} @merk_try_det(
%
% OUTPUT:safe 2
% OUTPUT-NEXT:checked 4
% OUTPUT-NEXT:caught univ_cons(domain_error("negative"))
:- module run_may_throw_exception.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is cc_multi.
:- implementation.
:- import_module exception, string, univ.

:- pragma foreign_decl("C", "void merk_library_error(const char *);").

:- pred double(int::in, int::out) is det.
:- pragma foreign_proc("C", double(X::in, Y::out),
    [promise_pure, will_not_call_merkurius], "Y = X + X;").

:- pred non_negative(int::in, int::out) is det.
:- pragma foreign_proc("C", non_negative(X::in, Y::out),
    [promise_pure, will_not_call_merkurius, may_throw_exception],
"
    if (X < 0) {
        merk_library_error(\"domain_error(\\\"negative\\\")\");
    }
    Y = X + 1;
").

:- pred safe(int::in, string::out) is cc_multi.
:- pragma no_inline(safe/2).
safe(X, S) :-
    ( try [] double(X, Y)
    then S = "safe " ++ string.int_to_string(Y)
    catch_any _ -> S = "safe caught"
    ).

:- pred checked(int::in, string::out) is cc_multi.
:- pragma no_inline(checked/2).
checked(X, S) :-
    ( try [] non_negative(X, Y)
    then S = "checked " ++ string.int_to_string(Y)
    catch_any E -> S = "caught " ++ string.string(univ(E))
    ).

main(!IO) :-
    safe(1, A), io.write_string(A ++ "\n", !IO),
    checked(3, B), io.write_string(B ++ "\n", !IO),
    checked(-1, C), io.write_string(C ++ "\n", !IO).
