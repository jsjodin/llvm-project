% A float32 in a cell's field is its whole word, its bits zero-extended,
% as a narrow integer's is (design document, "A field narrower than a
% word"): in a static cell, two float32 fields are two words, not one; a
% store of a field writes the word, in a cell made before a last call too;
% and a load truncates it. A last call's result stored into its hole is
% zero-extended the same way (LowerRefStore), which a float32 result
% reaches only through a call whose cell holds it, not tested here. Until 2026-11-28 a static cell packed two
% float32 fields into one word, which moved the fields after them, and a
% store wrote 4 bytes, leaving the word's others as the heap had them.
%
% RUN: merkc -fc1 -emit-llvm -triple x86_64-unknown-linux-gnu %s -o - | FileCheck %s --check-prefix=LLVM
% RUN: merkc -O0 %s -o %t0 && %t0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -O2 %s -o %t2 && %t2 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t2 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace

% 1.5f32 and 2.5f32 as the words 0x3fc00000 and 0x40200000.
% LLVM: @merk.term.{{[0-9]+}} = private unnamed_addr constant { i64, i64, ptr } { i64 1069547520, i64 1075838976, ptr @merk.str.{{[0-9]+}} }

% LLVM-LABEL: define {{.*}} @float32_fields.made_f1_0(float %0)
% LLVM: %[[BITS:.*]] = bitcast float %{{.*}} to i32
% LLVM-NEXT: %[[WORD:.*]] = zext i32 %[[BITS]] to i64
% LLVM-NEXT: store i64 %[[WORD]], ptr addrspace(1) %{{.*}}, align 8
% LLVM-NOT: store float

% LLVM-LABEL: define {{.*}} @float32_fields.halves_f1_0(
% LLVM-NOT: store float
% LLVM: %[[BITS:.*]] = bitcast float %{{.*}} to i32
% LLVM-NEXT: %[[WORD:.*]] = zext i32 %[[BITS]] to i64
% LLVM-NEXT: store i64 %[[WORD]], ptr addrspace(1) %{{.*}}, align 8
% LLVM-NOT: store float
% LLVM: {{^}$}}

% LLVM-LABEL: define {{.*}} @float32_fields.first_f1_0(
% LLVM: %[[WORD:.*]] = load i64, ptr addrspace(1) %{{.*}}, align 8
% LLVM-NEXT: %[[BITS:.*]] = trunc i64 %[[WORD]] to i32
% LLVM-NEXT: %{{.*}} = bitcast i32 %[[BITS]] to float

% OUTPUT:w(1.5f32, 2.5f32, "s")
% OUTPUT-NEXT:{1.5f32, 2.5f32, "s"}
% OUTPUT-NEXT:w(1.5f32, 2.5f32, "m")
% OUTPUT-NEXT:differ
% OUTPUT-NEXT:[0.5f32, 1.0f32, 1.5f32]
% OUTPUT-NEXT:1.5
% OUTPUT-NOT:{{.}}

:- module float32_fields.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module float32, list.

    % Not flat, for its string, so a cell.
:- type w ---> w(float32, float32, string).

:- func konst = w.
:- pragma no_inline(konst/0).
konst = w(1.5f32, 2.5f32, "s").

:- func made(float32) = w.
:- pragma no_inline(made/1).
made(X) = w(X, X + 1.0f32, "m").

:- pred same(T::in, T::in) is semidet.
:- pragma no_inline(same/2).
same(X, X).

    % A last call modulo constructor: the cell, with X * 0.5f32 in its
    % head, is made before the call, whose result goes into its hole.
:- func halves(list(float32)) = list(float32).
:- pragma no_inline(halves/1).
halves([]) = [].
halves([X | Xs]) = [X * 0.5f32 | halves(Xs)].

:- func first(w) = float32.
:- pragma no_inline(first/1).
first(w(X, _, _)) = X.

main(!IO) :-
    io.write_line(konst, !IO),
    konst = w(A, B, S),
    io.write_line({A, B, S}, !IO),
    io.write_line(made(1.5f32), !IO),
    io.write_string(( if same(konst, made(1.5f32)) then "same" else "differ" ),
        !IO),
    io.nl(!IO),
    io.write_line(halves([1.0f32, 2.0f32, 3.0f32]), !IO),
    io.write_float32(first(konst), !IO),
    io.nl(!IO).
