% A try goal and the trail (design document, "Open terms as built"). A
% goal that may bind a variable older than it is in a trail mark: what it
% bound is undone when it throws, as ISO Prolog's catch/3 undoes it, and
% when it fails, as an if-then-else's condition's is; it is kept when it
% succeeds. A throw also releases the marks that the goal's own conditions
% left live, which the jump passes by: without that the process would keep
% one live, and trail every later binding, for the rest of its life. The
% count of live marks is printed after each try. A goal that binds no older
% variable takes no mark. Without open types the try is as before (the
% exceptions tests).
%
% RUN: merkc -fc1 -fopen-types -emit-merk %s -o - | FileCheck %s
% RUN: merkc -fopen-types %s -o %t && %t | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -fopen-types -O0 %s -o %t.O0 && %t.O0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: env MERK_GC_EVERY_ALLOC=1 %t.O0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace

% CHECK-LABEL: merk.proc {{.*}}@open_try_trail.run_bind_3_0(
% CHECK: merk_open_trail_mark
% CHECK: merk.call @exception.try
% CHECK-LABEL: merk.proc {{.*}}@open_try_trail.run_ints_3_0(
% CHECK-NOT: merk_open_trail_mark
% CHECK: merk.succeed

:- module open_try_trail.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is cc_multi.
:- implementation.
:- import_module exception, int, list, open, string.

:- func marks = int.
:- pragma foreign_proc("C", marks = (N::out),
    [will_not_call_mercury, promise_pure, thread_safe],
"
    extern uint64_t merk_open_trail_marks(void);
    N = (MR_Integer) merk_open_trail_marks();
").

    % Closes the list as [1, 7], which fails if the try goal's binding of
    % its tail is still there.
:- pred show(open(list(int))::ia, io::di, io::uo) is det.
show(X, !IO) :-
    promise_pure (
        if X = [1, 7], impure from_open(X, G) then io.write(G, !IO)
        else io.write_string("bound by the goal", !IO)
    ),
    io.format(", marks %d\n", [i(marks)], !IO).

    % Binds X's tail, then throws (1), fails (2) or succeeds (3).
:- pred bind(int::in, open(list(int))::ia) is semidet.
bind(N, X) :-
    promise_pure (
        X = [_, 2 | _],
        ( if N = 1 then throw("thrown") else N = 3 )
    ).

:- pred run_bind(int::in, io::di, io::uo) is cc_multi.
run_bind(N, !IO) :-
    promise_pure (
        X = [1 | _],
        ( try [] bind(N, X)
          then io.write_string("succeeded: ", !IO)
          else io.write_string("failed: ", !IO)
          catch S -> io.write_string("caught " ++ S ++ ": ", !IO)
        ),
        show(X, !IO)
    ).

:- pred throw_now(string::in) is det.
throw_now(S) :- throw(S).

    % Throws inside a condition, whose mark is live, after it bound X.
:- pred in_condition(open(list(int))::ia) is erroneous.
in_condition(X) :-
    promise_pure (
        ( if X = [_, _, 3 | _], throw_now("in a condition") then
            throw("then")
        else
            throw("else")
        )
    ).

:- pred run_condition(io::di, io::uo) is cc_multi.
run_condition(!IO) :-
    promise_pure (
        X = [1 | _],
        ( try [] in_condition(X)
          then io.write_string("returned: ", !IO)
          catch S -> io.write_string("caught " ++ S ++ ": ", !IO)
        ),
        show(X, !IO)
    ).

    % A goal on ints binds nothing older: no mark.
:- pred run_ints(int::in, io::di, io::uo) is cc_multi.
run_ints(N, !IO) :-
    ( try [] ( if N > 0 then throw(N) else true )
      then io.write_string("returned", !IO)
      catch M -> io.format("caught %d", [i(M)], !IO)
    ),
    io.format(", marks %d\n", [i(marks)], !IO).

main(!IO) :-
    run_bind(1, !IO),
    run_bind(2, !IO),
    run_bind(3, !IO),
    run_condition(!IO),
    run_ints(5, !IO).

% OUTPUT:caught thrown: [1, 7], marks 0
% OUTPUT-NEXT:failed: [1, 7], marks 0
% OUTPUT-NEXT:succeeded: bound by the goal, marks 0
% OUTPUT-NEXT:caught in a condition: [1, 7], marks 0
% OUTPUT-NEXT:caught 5, marks 0
% OUTPUT-NOT:{{.}}
