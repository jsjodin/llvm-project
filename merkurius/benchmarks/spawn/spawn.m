% What a spawn costs, at the host and at a GPU (docs/INPROGRESS.md,
% Concurrency in merk, step 2 (c2)): the benchmark that decides whether a
% spawn of a known body should start without a closure at the host, and
% without the list and array of its arguments' words at a GPU.
%
%   spawn closure COUNT    COUNT processes spawned from a closure that a
%                          variable holds, each with four ints and a
%                          mailbox captured, which wait for a message
%   spawn kind COUNT       the same as a kind written out, spawn(host,
%                          waiter(...)), today a closure's spawn too
%   spawn gpu COUNT BATCH  COUNT GPU processes of a kind with four ints and
%                          a mailbox, spawned at gpu(0) in batches of BATCH,
%                          each of which replies and ends, a batch's
%                          replies collected before the next; the time
%                          is split into the spawns' calls, at the host,
%                          and the waits for the replies
%
% Each prints the µs a spawn; closure and kind also the µs a message to
% each and its end. The processes wait, so that a spawn's time is the
% spawn's alone.

:- module spawn.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module float, int, list, process, string.

:- pragma foreign_decl("C", local, "#include <time.h>").

:- pred now(int::out, io::di, io::uo) is det.
:- pragma foreign_proc("C", now(T::out, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    T = (MR_Integer) t.tv_sec * 1000000000 + t.tv_nsec;
").

    % Waits for a message, then tells Done the sum of its arguments.
:- process waiter(mailbox(int), int, int, int, int) receives int.

waiter(Done, A, B, C, D, Self, !IO) :-
    receive(Self, any, infinity, R, !IO),
    ( if R = message(N) then
        send(Done, N + A + B + C + D, !IO)
    else
        true
    ).

    % Replies at once with the sum of its arguments, and ends.
:- process replier(mailbox(int), int, int, int, int) receives int on gpu.

replier(Done, A, B, C, D, _, !IO) :-
    send(Done, A + B + C + D, !IO).

:- type how
    --->    closure
    ;       kind.

:- pred spawn_all(how::in, int::in, mailbox(int)::in,
    list(mailbox(int))::in, list(mailbox(int))::out, io::di, io::uo) is det.
spawn_all(How, N, Done, !Boxes, !IO) :-
    ( if N = 0 then
        true
    else
        (
            How = closure,
            P = waiter(Done, N, 1, 2, 3),
            spawn(host, P, Box, !IO)
        ;
            How = kind,
            spawn(host, waiter(Done, N, 1, 2, 3), Box, !IO)
        ),
        !:Boxes = [Box | !.Boxes],
        spawn_all(How, N - 1, Done, !Boxes, !IO)
    ).

:- pred tell_all(list(mailbox(int))::in, io::di, io::uo) is det.
tell_all([], !IO).
tell_all([Box | Boxes], !IO) :-
    send(Box, 1, !IO),
    tell_all(Boxes, !IO).

:- pred collect(int::in, mailbox(int)::in, io::di, io::uo) is det.
collect(N, Done, !IO) :-
    ( if N = 0 then
        true
    else
        receive(Done, any, infinity, _, !IO),
        collect(N - 1, Done, !IO)
    ).

:- pred spawn_gpu(int::in, mailbox(int)::in, io::di, io::uo) is det.
spawn_gpu(N, Done, !IO) :-
    ( if N = 0 then
        true
    else
        spawn(gpu(0), replier(Done, N, 1, 2, 3), _, !IO),
        spawn_gpu(N - 1, Done, !IO)
    ).

    % The batches, adding up the nanoseconds of their spawns' calls and of
    % the waits for their replies.
:- pred batches(int::in, int::in, mailbox(int)::in, int::in, int::out,
    int::in, int::out, io::di, io::uo) is det.
batches(Left, Batch, Done, !Spawning, !Waiting, !IO) :-
    ( if Left =< 0 then
        true
    else
        K = int.min(Left, Batch),
        now(T0, !IO),
        spawn_gpu(K, Done, !IO),
        now(T1, !IO),
        collect(K, Done, !IO),
        now(T2, !IO),
        !:Spawning = !.Spawning + T1 - T0,
        !:Waiting = !.Waiting + T2 - T1,
        batches(Left - K, Batch, Done, !Spawning, !Waiting, !IO)
    ).

:- func us(int, int) = string.
us(Nanoseconds, Count) =
    string.format("%.3f", [f(float(Nanoseconds) / 1000.0 / float(Count))]).

main(!IO) :-
    io.command_line_arguments(Arguments, !IO),
    ( if
        Arguments = [HowText, CountText],
        ( HowText = "closure", How = closure
        ; HowText = "kind", How = kind
        ),
        string.to_int(CountText, Count)
    then
        new_mailbox(Done, !IO),
        now(T0, !IO),
        spawn_all(How, Count, Done, [], Boxes, !IO),
        now(T1, !IO),
        tell_all(Boxes, !IO),
        collect(Count, Done, !IO),
        now(T2, !IO),
        io.write_string(string.format(
            "%s %d: spawn %s us each; message and end %s us each\n",
            [s(HowText), i(Count), s(us(T1 - T0, Count)),
             s(us(T2 - T1, Count))]), !IO)
    else if
        Arguments = ["gpu", CountText, BatchText],
        string.to_int(CountText, Count),
        string.to_int(BatchText, Batch),
        Batch > 0
    then
        new_mailbox(Done, !IO),
        % The first spawn starts the module's kernel, which is not timed.
        batches(1, 1, Done, 0, _, 0, _, !IO),
        now(T0, !IO),
        batches(Count, Batch, Done, 0, Spawning, 0, Waiting, !IO),
        now(T1, !IO),
        io.write_string(string.format(
            "gpu %d in batches of %d: %s us a spawn and its reply; " ++
            "the spawn's call %s us, the wait %s us\n",
            [i(Count), i(Batch), s(us(T1 - T0, Count)),
             s(us(Spawning, Count)), s(us(Waiting, Count))]), !IO)
    else
        io.write_string(
            "usage: spawn closure COUNT | kind COUNT | gpu COUNT BATCH\n", !IO),
        io.set_exit_status(1, !IO)
    ).
