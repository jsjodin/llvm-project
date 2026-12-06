% The host does not use an array that a target data region maps, in the
% region's goal (lib/Semantics/check-host-access.cpp). The device's copy is
% the array's for the goal: a host write is overwritten by the copy back at
% the region's end, and a host read sees the elements from before the region,
% but only on a GPU, so the check is at compile time. A use is an array
% operation of another module but those that read only the header, a call of
% the module's whose host part uses the array, an escape into a term or a
% closure, a closure call, a unification that tests the array, and the same
% of a version of the array: a state variable's, an assignment's, a call's
% output that may be the array, by the callee's summary, or any array output
% of a callee whose code is not seen, and a target region's that was given
% it.
% omp-target-data-host-write.m runs the corrected programs.
%
% RUN: not merkc -fc1 -fopenmp -fdo-loops -emit-merk -triple x86_64-unknown-linux-gnu %s 2>&1 | FileCheck %s --implicit-check-not=error:

:- module omp_target_data_host_access.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module array, exception, int, list.

:- pred add_one(int::in, array(int)::array_di, array(int)::array_uo) is det.
add_one(N, !A) :-
    %$omp target teams distribute parallel do
    ( for(I, 0, N - 1) do
        !A ^ unsafe_elem(I) := (!.A ^ unsafe_elem(I)) + 1
    ).

:- pred total(int::in, array(int)::in, int::out) is det.
total(N, A, S) :-
    %$omp target teams distribute parallel do reduction((+) : S)
    ( for(I, 0, N - 1), fromto(0, S0, S1, S) do
        S1 = S0 + A ^ unsafe_elem(I)
    ).

% The reproduction of docs/INPROGRESS.md.
% CHECK: :[[@LINE+7]]:9: error: A is mapped to the device by a target data region, but array.set writes its elements on the host; use it in a target region, or end the data region before this goal
% CHECK: :[[@LINE+3]]:5: because: the target data region that maps A is here
:- pred steps(int::in, array(int)::array_di, array(int)::array_uo) is det.
steps(N, !A) :-
    %$omp target data map(tofrom: A)
    (
        add_one(N, !A),
        array.set(0, 100, !A),
        add_one(N, !A)
    ).

% CHECK: :[[@LINE+6]]:9: error: A is mapped to the device by a target data region, but array.lookup reads its elements on the host; use it in a target region, or end the data region before this goal
:- pred stale(int::in, int::out, array(int)::array_di, array(int)::array_uo) is det.
stale(N, X, !A) :-
    %$omp target data map(tofrom: A)
    (
        add_one(N, !A),
        array.lookup(!.A, 1, X)
    ).

% Through the module's procedures: the note names the use at the end.
:- pred poke(array(int)::array_di, array(int)::array_uo) is det.
poke(!A) :- array.set(0, 100, !A).

:- pred poke_twice(array(int)::array_di, array(int)::array_uo) is det.
poke_twice(!A) :- poke(!A), poke(!A).

% CHECK: :[[@LINE+8]]:9: error: A is mapped to the device by a target data region, but poke_twice writes its elements on the host; use it in a target region, or end the data region before this goal
% CHECK: :[[@LINE+4]]:5: because: the target data region that maps A is here
% CHECK: omp-target-data-host-access.m:{{[0-9]+}}:13: because: array.set writes them here
:- pred chain(int::in, array(int)::array_di, array(int)::array_uo) is det.
chain(N, !A) :-
    %$omp target data map(tofrom: A)
    (
        add_one(N, !A),
        poke_twice(!A)
    ).

% A recursive procedure's summary.
:- pred clear(int::in, array(int)::array_di, array(int)::array_uo) is det.
clear(I, !A) :-
    ( if I > 0 then
        clear(I - 1, !A)
    else
        array.set(0, 0, !A)
    ).

% CHECK: :[[@LINE+5]]:9: error: A is mapped to the device by a target data region, but clear writes its elements on the host; use it in a target region, or end the data region before this goal
:- pred recursive(int::in, array(int)::array_di, array(int)::array_uo) is det.
recursive(N, !A) :-
    %$omp target data map(tofrom: A)
    (
        clear(N, !A)
    ).

% A plain variable, a version made by an assignment, and one that a target
% region gives.
% CHECK: :[[@LINE+8]]:9: error: A is mapped to the device by a target data region, but array.lookup reads its elements on the host; use it in a target region, or end the data region before this goal
:- pred versions(int::in, int::out, array(int)::array_di, array(int)::out) is det.
versions(N, X, A, C) :-
    %$omp target data map(tofrom: A)
    (
        B = A,
        %$omp target teams distribute parallel do
        ( for(I, 0, N - 1), fromto(B, B0, B1, C) do B1 = B0 ^ unsafe_elem(I) := I ),
        array.lookup(C, 0, X)
    ).

% Escapes and other generic uses, of an array the region copies in only.
% CHECK: :[[@LINE+6]]:13: error: A is mapped to the device by a target data region, but a term made of it reads its elements on the host; use it in a target region, or end the data region before this goal
:- pred escape(int::in, array(int)::in, int::out, list(array(int))::out) is det.
escape(N, A, S, L) :-
    %$omp target data map(to: A)
    (
        total(N, A, S),
        L = [A]
    ).

% CHECK: :[[@LINE+6]]:9: error: A is mapped to the device by a target data region, but a closure call reads its elements on the host; use it in a target region, or end the data region before this goal
:- pred call_closure(int::in, array(int)::in, pred(array(int), int)::in(pred(in, out) is det), int::out) is det.
call_closure(N, A, P, X) :-
    %$omp target data map(to: A)
    (
        total(N, A, _),
        P(A, X)
    ).

% CHECK: :[[@LINE+6]]:14: error: A is mapped to the device by a target data region, but a closure that captures it reads its elements on the host; use it in a target region, or end the data region before this goal
:- pred capture(int::in, array(int)::in, pred(int)::out(pred(out) is det)) is det.
capture(N, A, P) :-
    %$omp target data map(to: A)
    (
        total(N, A, _),
        P = (pred(X::out) is det :- array.lookup(A, 0, X))
    ).

% CHECK: :[[@LINE+6]]:14: error: A is mapped to the device by a target data region, but a unification reads its elements on the host; use it in a target region, or end the data region before this goal
:- pred same(int::in, array(int)::in, array(int)::in) is det.
same(N, A, B) :-
    %$omp target data map(to: A)
    (
        total(N, A, _),
        ( if A = B then true else true )
    ).

% CHECK: :[[@LINE+6]]:9: error: A is mapped to the device by a target data region, but exception.throw reads its elements on the host; use it in a target region, or end the data region before this goal
:- pred thrown(int::in, array(int)::in) is erroneous.
thrown(N, A) :-
    %$omp target data map(to: A)
    (
        total(N, A, _),
        throw(A)
    ).

% A foreign_proc's C code is not seen, so it is taken to use the array.
:- pred stamp(array(int)::in, int::out) is det.
:- pragma foreign_proc("C", stamp(A::in, X::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    (void) A;
    X = 0;
").

% CHECK: :[[@LINE+6]]:9: error: A is mapped to the device by a target data region, but the foreign_proc of stamp reads its elements on the host; use it in a target region, or end the data region before this goal
:- pred foreign(int::in, array(int)::in, int::out) is det.
foreign(N, A, X) :-
    %$omp target data map(to: A)
    (
        total(N, A, _),
        stamp(A, X)
    ).

% A procedure with clauses and a foreign_proc is judged by the foreign_proc,
% which code generation uses, though its clauses do not use the array.
:- pred tag(array(int)::in, int::out) is det.
tag(_, 0).
:- pragma foreign_proc("C", tag(A::in, X::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    (void) A;
    X = 0;
").

% CHECK: :[[@LINE+6]]:9: error: A is mapped to the device by a target data region, but the foreign_proc of tag reads its elements on the host; use it in a target region, or end the data region before this goal
:- pred tagged(int::in, array(int)::in, int::out) is det.
tagged(N, A, X) :-
    %$omp target data map(to: A)
    (
        total(N, A, _),
        tag(A, X)
    ).

% A foreign_proc that promises not to use the elements of its arrays.
:- pred stamp_promised(array(int)::array_ui, int::out) is det.
:- pragma foreign_proc("C", stamp_promised(A::array_ui, X::out),
    [will_not_call_merkurius, promise_pure, thread_safe, no_host_access],
"
    (void) A;
    X = 0;
").

% Not uses: what reads only the header, and the host's write after the
% region ends.
:- pred fine(int::in, int::out, array(int)::array_di, array(int)::array_uo) is det.
fine(N, S, !A) :-
    %$omp target data map(tofrom: A)
    (
        add_one(N, !A),
        array.size(!.A, S),
        array.bounds(!.A, _, _),
        stamp_promised(!.A, _),
        add_one(N, !A)
    ),
    array.set(0, 100, !A).

% An array returned through an `in` argument is a version of it, though it
% is shared: the summary of a procedure says which inputs each output may
% be a version of.
:- pred id(array(int)::in, array(int)::out) is det.
id(A, B) :- B = A.

% CHECK: :[[@LINE+7]]:9: error: A is mapped to the device by a target data region, but array.lookup reads its elements on the host; use it in a target region, or end the data region before this goal
:- pred alias_in(int::in, int::out, array(int)::array_di, array(int)::out) is det.
alias_in(N, X, !A) :-
    %$omp target data map(tofrom: A)
    (
        add_one(N, !A),
        id(!.A, B),
        array.lookup(B, 0, X)
    ).

% A call that clobbers two arrays: each output is a version of its own
% input only, and the mapped one stays mapped.
:- pred two(array(int)::array_di, array(int)::array_uo,
    array(int)::array_di, array(int)::array_uo) is det.
two(!A, !B).

% CHECK: :[[@LINE+8]]:9: error: A is mapped to the device by a target data region, but array.lookup reads its elements on the host; use it in a target region, or end the data region before this goal
:- pred two_clobbered(int::in, int::out, array(int)::array_di, array(int)::array_uo,
    array(int)::array_di, array(int)::array_uo) is det.
two_clobbered(N, X, !A, !B) :-
    %$omp target data map(tofrom: A)
    (
        add_one(N, !A),
        two(!A, !B),
        array.lookup(!.A, 0, X)
    ).

% A foreign_proc's C is not seen, so an array it returns may be any array
% it was given, though it promises not to use their elements.
:- pred pass_promised(array(int)::in, array(int)::out) is det.
:- pragma foreign_proc("C", pass_promised(A::in, B::out),
    [will_not_call_merkurius, promise_pure, thread_safe, no_host_access],
"
    B = A;
").

% CHECK: :[[@LINE+7]]:9: error: A is mapped to the device by a target data region, but array.lookup reads its elements on the host; use it in a target region, or end the data region before this goal
:- pred foreign_alias(int::in, int::out, array(int)::array_di, array(int)::out) is det.
foreign_alias(N, X, !A) :-
    %$omp target data map(tofrom: A)
    (
        add_one(N, !A),
        pass_promised(!.A, B),
        array.lookup(B, 0, X)
    ).

% A loop's body is host code, a parallel one's too.
% CHECK: :[[@LINE+8]]:11: error: A is mapped to the device by a target data region, but host_loop__loop_[[@LINE+8]]_11 reads its elements on the host; use it in a target region, or end the data region before this goal
% CHECK: array.elem reads them here
:- pred host_loop(int::in, int::out, array(int)::array_di, array(int)::array_uo) is det.
host_loop(N, S, !A) :-
    %$omp target data map(tofrom: A)
    (
        add_one(N, !A),
        %$omp parallel do reduction((+) : S)
        ( for(I, 0, N - 1), fromto(0, S0, S1, S) do
            S1 = S0 + !.A ^ elem(I)
        )
    ).

% Not a version: an array the procedure makes, of the size of its input.
:- pred fresh(array(int)::in, array(int)::out) is det.
fresh(A, B) :- B = array.init(array.size(A), 0).

:- pred fresh_use(int::in, int::out, array(int)::array_di, array(int)::out) is det.
fresh_use(N, X, !A) :-
    %$omp target data map(tofrom: A)
    (
        add_one(N, !A),
        fresh(!.A, B),
        array.lookup(B, 0, X)
    ).

main(!IO) :-
    io.write_string("not run\n", !IO).
