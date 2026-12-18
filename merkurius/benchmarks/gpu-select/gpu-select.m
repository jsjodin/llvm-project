% A round trip between two GPU processes on one GPU, each ping carrying
% the pinger's mailbox, as Erlang's {self(), N} does: through receive goals
% (`goal`), or through receive/5 with `any` and a switch (`receive5`)
% (README.md). The rounds after a warm-up are timed on the host, between
% the pinger's two reports.
%
%   gpu-select goal|receive5 ROUNDS
:- module gpu_select.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module float, int, list, process, string, time.

:- type ping ---> ping(mailbox(int), int) ; finished.
:- type report ---> warmed ; done(int).

:- func warm_up = int.
warm_up = 1000.

:- process pong_goal receives ping on gpu.
pong_goal(Self, !IO) :-
    receive [io(!IO)] (
        select(Self, ping(From, N)) ->
            send(From, N + 1, !IO),
            pong_goal(Self, !IO)
    ;   select(Self, finished) ->
            true
    ).

:- process pong_receive5 receives ping on gpu.
pong_receive5(Self, !IO) :-
    receive(Self, any, infinity, R, !IO),
    ( if R = message(ping(From, N)) then
        send(From, N + 1, !IO),
        pong_receive5(Self, !IO)
    else
        true
    ).

:- process ping_goal(int, mailbox(report), mailbox(ping)) receives int
    on gpu.
ping_goal(Rounds, Host, Pong, Self, !IO) :-
    rounds_goal(0, warm_up, Pong, Self, 0, _, !IO),
    send(Host, warmed, !IO),
    rounds_goal(0, Rounds, Pong, Self, 0, Wrong, !IO),
    send(Pong, finished, !IO),
    send(Host, done(Wrong), !IO).

:- pred rounds_goal(int::in, int::in, mailbox(ping)::in, mailbox(int)::in,
    int::in, int::out, io::di, io::uo) is det.
rounds_goal(I, Rounds, Pong, Self, !Wrong, !IO) :-
    ( if I < Rounds then
        send(Pong, ping(Self, I), !IO),
        receive [io(!IO)] (
            select(Self, Got) ->
                ( if Got = I + 1 then true else !:Wrong = !.Wrong + 1 ),
                rounds_goal(I + 1, Rounds, Pong, Self, !Wrong, !IO)
        )
    else
        true
    ).

:- process ping_receive5(int, mailbox(report), mailbox(ping)) receives int
    on gpu.
ping_receive5(Rounds, Host, Pong, Self, !IO) :-
    rounds_receive5(0, warm_up, Pong, Self, 0, _, !IO),
    send(Host, warmed, !IO),
    rounds_receive5(0, Rounds, Pong, Self, 0, Wrong, !IO),
    send(Pong, finished, !IO),
    send(Host, done(Wrong), !IO).

:- pred rounds_receive5(int::in, int::in, mailbox(ping)::in,
    mailbox(int)::in, int::in, int::out, io::di, io::uo) is det.
rounds_receive5(I, Rounds, Pong, Self, !Wrong, !IO) :-
    ( if I < Rounds then
        send(Pong, ping(Self, I), !IO),
        receive(Self, any, infinity, R, !IO),
        ( if R = message(Got), Got = I + 1 then true
        else !:Wrong = !.Wrong + 1 ),
        rounds_receive5(I + 1, Rounds, Pong, Self, !Wrong, !IO)
    else
        true
    ).

main(!IO) :-
    io.command_line_arguments(Arguments, !IO),
    ( if
        Arguments = [How, RoundsText],
        ( How = "goal" ; How = "receive5" ),
        string.to_int(RoundsText, Rounds)
    then
        new_mailbox(Host, !IO),
        ( if How = "goal" then
            spawn(gpu(0), pong_goal, Pong, !IO),
            spawn(gpu(0), ping_goal(Rounds, Host, Pong), _, !IO)
        else
            spawn(gpu(0), pong_receive5, Pong, !IO),
            spawn(gpu(0), ping_receive5(Rounds, Host, Pong), _, !IO)
        ),
        receive [io(!IO)] ( select(Host, warmed) -> true ),
        time.monotonic_nanoseconds(T0, !IO),
        receive [io(!IO)] (
            select(Host, done(Wrong)) ->
                time.monotonic_nanoseconds(T1, !IO),
                Ns = float(T1 - T0) / float(Rounds),
                io.format("%s: %d rounds, %.0f ns a round, %d wrong\n",
                    [s(How), i(Rounds), f(Ns), i(Wrong)], !IO)
        )
    else
        io.write_string("usage: gpu-select goal|receive5 ROUNDS\n", !IO)
    ).
