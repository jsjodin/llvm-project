% MANUAL: Existentially typed data types
% DESIGN: Sized floating point types
% The manual's existentially typed data types: a heterogeneous list, one
% with a showable constraint built by make_list with 'new cons' and shown
% by process_list, the same through list(showable), and the type bar(T)
% with several quantified variables and constraints. It is a template, run
% for each floating point type.
%
% RUN: %instantiate %s float %t.float.d
% RUN: merkc -O0 %t.float.d/run_showable_float.m -o %t.float.0
% RUN: %t.float.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.float.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT --match-full-lines --strict-whitespace
% RUN: merkc -O2 %t.float.d/run_showable_float.m -o %t.float.2
% RUN: %t.float.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.float.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT --match-full-lines --strict-whitespace
% OUTPUT-FLOAT:["42", "1.0", "blah"]
% OUTPUT-FLOAT-NEXT:2
% OUTPUT-FLOAT-NEXT:["1", "x"]
% OUTPUT-FLOAT-NEXT:["f1", "f2 2", "f3", "4 four 4", "int and string"]
% OUTPUT-FLOAT-NOT:{{.}}
% RUN: %instantiate %s float32 %t.float32.d
% RUN: merkc -O0 %t.float32.d/run_showable_float32.m -o %t.float32.0
% RUN: %t.float32.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.float32.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% RUN: merkc -O2 %t.float32.d/run_showable_float32.m -o %t.float32.2
% RUN: %t.float32.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.float32.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT32 --match-full-lines --strict-whitespace
% OUTPUT-FLOAT32:["42", "1.0", "blah"]
% OUTPUT-FLOAT32-NEXT:2
% OUTPUT-FLOAT32-NEXT:["1", "x"]
% OUTPUT-FLOAT32-NEXT:["f1", "f2 2", "f3", "4 four 4", "int and string"]
% OUTPUT-FLOAT32-NOT:{{.}}
% RUN: %instantiate %s float16 %t.float16.d
% RUN: merkc -O0 %t.float16.d/run_showable_float16.m -o %t.float16.0
% RUN: %t.float16.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.float16.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% RUN: merkc -O2 %t.float16.d/run_showable_float16.m -o %t.float16.2
% RUN: %t.float16.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.float16.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-FLOAT16 --match-full-lines --strict-whitespace
% OUTPUT-FLOAT16:["42", "1.0", "blah"]
% OUTPUT-FLOAT16-NEXT:2
% OUTPUT-FLOAT16-NEXT:["1", "x"]
% OUTPUT-FLOAT16-NEXT:["f1", "f2 2", "f3", "4 four 4", "int and string"]
% OUTPUT-FLOAT16-NOT:{{.}}
% RUN: %instantiate %s bfloat16 %t.bfloat16.d
% RUN: merkc -O0 %t.bfloat16.d/run_showable_bfloat16.m -o %t.bfloat16.0
% RUN: %t.bfloat16.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.bfloat16.0 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% RUN: merkc -O2 %t.bfloat16.d/run_showable_bfloat16.m -o %t.bfloat16.2
% RUN: %t.bfloat16.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.bfloat16.2 2>&1 | FileCheck %s --check-prefix=OUTPUT-BFLOAT16 --match-full-lines --strict-whitespace
% OUTPUT-BFLOAT16:["42", "1.0", "blah"]
% OUTPUT-BFLOAT16-NEXT:2
% OUTPUT-BFLOAT16-NEXT:["1", "x"]
% OUTPUT-BFLOAT16-NEXT:["f1", "f2 2", "f3", "4 four 4", "int and string"]
% OUTPUT-BFLOAT16-NOT:{{.}}

:- module run_showable.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module @TM@, list, string.

    % A simple heterogeneous list type.
:- type list_of_any
    --->    nil_any
    ;       some [T] cons_any(T, list_of_any).

    % A heterogeneous list type with a type class constraint.
:- typeclass showable(T) where [ func show(T) = string ].
:- type showable_list
    --->    nil
    ;       some [T] (cons(T, showable_list) => showable(T)).

    % A different way of doing the same kind of thing, this
    % time using the standard type list(T).
:- type showable
    --->    some [T] (s(T) => showable(T)).
:- type list_of_showable == list(showable).

    % Here is an arbitrary example involving multiple type variables
    % and multiple constraints.
:- typeclass foo(T1, T2) where [ func pair_name(T1, T2) = string ].
:- type bar(T)
    --->    f1
    ;       f2(T)
    ;       some [T1] f3(T1)
    ;       some [T1, T2] f4(T1, T2, T) => (showable(T1), showable(T2))
    ;       some [T1, T2] f5(list(T1), T2) => foo(T1, T2).

:- instance showable(int) where [ show(I) = string.int_to_string(I) ].
:- instance showable(@T@) where [ show(F) = string.@T@_to_string(F) ].
:- instance showable(string) where [ show(S) = S ].
:- instance foo(int, string) where [ pair_name(_, _) = "int and string" ].

:- func make_list = showable_list.
make_list = List :-
    Int = 42,
    Float = 1.0@S@,
    String = "blah",
    List =  'new cons'(Int,
        'new cons'(Float,
        'new cons'(String, nil))).

:- func process_list(showable_list) = list(string).
process_list(nil) = [].
process_list(cons(Head, Tail)) = [show(Head) | process_list(Tail)].

:- func count_any(list_of_any) = int.
count_any(nil_any) = 0.
count_any(cons_any(_, Tail)) = 1 + count_any(Tail).

:- func show_all(list_of_showable) = list(string).
show_all(L) = list.map((func(s(X)) = show(X)), L).

:- func describe(bar(int)) = string.
describe(f1) = "f1".
describe(f2(N)) = "f2 " ++ string.int_to_string(N).
describe(f3(_)) = "f3".
describe(f4(A, B, N)) = show(A) ++ " " ++ show(B) ++ " " ++
    string.int_to_string(N).
describe(f5(L, B)) = ( if L = [A | _] then pair_name(A, B) else "empty" ).

:- import_module int.

main(!IO) :-
    io.write_line(process_list(make_list), !IO),
    io.write_line(count_any('new cons_any'(1, 'new cons_any'("two", nil_any))),
        !IO),
    io.write_line(show_all(['new s'(1), 'new s'("x")]), !IO),
    io.write_line(list.map(describe, [f1, f2(2), 'new f3'(3.0@S@),
        'new f4'(4, "four", 4), 'new f5'([5], "five")]), !IO).
