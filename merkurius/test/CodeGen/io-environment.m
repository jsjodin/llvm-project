% io.get_environment_var, io.set_environment_var and
% io.have_set_environment_var, against mmc's output: a variable the RUN line
% sets, one that is not set, one the program sets and reads back, empty and
% then changed, and a name with '=', which setenv refuses: an error from
% set_environment_var/5, and an exception from set_environment_var/4. A
% string read before a change keeps its value.
%
% RUN: merkc -O0 %s -o %t0
% RUN: env -u MERK_UNSET MERK_GIVEN='given value' %t0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -O2 %s -o %t2
% RUN: env -u MERK_UNSET MERK_GIVEN='given value' %t2 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
%
% OUTPUT:given: yes("given value")
% OUTPUT-NEXT:unset: no
% OUTPUT-NEXT:can set: yes
% OUTPUT-NEXT:set: yes("")
% OUTPUT-NEXT:changed: yes("second")
% OUTPUT-NEXT:read before: yes("")
% OUTPUT-NEXT:given changed: yes("new")
% OUTPUT-NEXT:bad name: error
% OUTPUT-NEXT:bad name, without a result: threw
% OUTPUT-NOT:{{.}}

:- module io_environment.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is cc_multi.
:- implementation.
:- import_module exception, maybe, string.

main(!IO) :-
    show("given", "MERK_GIVEN", !IO),
    show("unset", "MERK_UNSET", !IO),
    io.write_string("can set: " ++
        ( if io.have_set_environment_var then "yes" else "no" ) ++ "\n", !IO),
    io.set_environment_var("MERK_SET", "", !IO),
    io.get_environment_var("MERK_SET", Before, !IO),
    io.write_string("set: ", !IO), io.write_line(Before, !IO),
    io.set_environment_var("MERK_SET", "second", !IO),
    show("changed", "MERK_SET", !IO),
    io.write_string("read before: ", !IO), io.write_line(Before, !IO),
    io.set_environment_var("MERK_GIVEN", "new", !IO),
    show("given changed", "MERK_GIVEN", !IO),
    io.set_environment_var("MERK=BAD", "x", Result, !IO),
    io.write_string("bad name: " ++
        ( if Result = ok then "ok" else "error" ) ++ "\n", !IO),
    exception.try_io(set_bad, Outcome, !IO),
    io.write_string("bad name, without a result: " ++
        ( if Outcome = succeeded(_) then "set" else "threw" ) ++ "\n", !IO).

:- pred set_bad(int::out, io::di, io::uo) is det.

set_bad(0, !IO) :-
    io.set_environment_var("MERK=BAD", "x", !IO).

:- pred show(string::in, string::in, io::di, io::uo) is det.

show(Label, Name, !IO) :-
    io.get_environment_var(Name, Value, !IO),
    io.write_string(Label ++ ": ", !IO),
    io.write_line(Value, !IO).
