% Receive goals that select messages holding cells and arrays: a ping that
% carries the pinger's mailbox, as Erlang's {self(), N} does, alone or with
% a number, and a whole array. On a GPU the select gives each message to
% the goal's cases, and the merk.free pass frees it, and what its case's
% matcher made of it, after the case's last use (Lowering.cpp,
% ExpandReceiveAsSelect; Frees.cpp, VisitSelect). The kinds run at the host
% here, and on the GPU in process-gpu-select-cells-gpu.test, which checks
% that a process holds no more blocks after 1000 rounds than after 10.
%
% mmc has no process module to run it with, so the output is written by
% hand: the pings' answers sum to N * (N + 1) / 2 and the arrays, of four
% copies of 1 to N, to 4 * N * (N + 1) / 2.
%
% REQUIRES: amdgpu-registered-target, libomp
% RUN: merkc -freceive-goal -fprocess-declarations --offload-arch=%offload-archs %libomp-flags %s -o %t
% RUN: %libomp-env %t host 10 | FileCheck %s --match-full-lines --strict-whitespace
% RUN: merkc -O2 -freceive-goal -fprocess-declarations --offload-arch=%offload-archs %libomp-flags %s -o %t2
% RUN: %libomp-env %t2 host 10 | FileCheck %s --match-full-lines --strict-whitespace

% CHECK:hello: 0
% CHECK-NEXT:pings: 55
% CHECK-NEXT:arrays: 220

:- module process_gpu_select_cells.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module array, int, list, process, string.

:- type ping
    --->    hello(mailbox(int))
    ;       ping(mailbox(int), int)
    ;       finished.

    % Answers hello(From) with 0 and ping(From, N) with N + 1, until
    % finished.
:- process pong receives ping on gpu.

pong(Self, !IO) :-
    receive [io(!IO)] (
        select(Self, hello(From)) ->
            send(From, 0, !IO),
            pong(Self, !IO)
    ;   select(Self, ping(From, N)) ->
            send(From, N + 1, !IO),
            pong(Self, !IO)
    ;   select(Self, finished) ->
            true
    ).

    % Says hello, pings the pong Rounds times, and reports the answers.
:- process pinger(int, mailbox(int), mailbox(ping)) receives int on gpu.

pinger(Rounds, Host, Pong, Self, !IO) :-
    send(Pong, hello(Self), !IO),
    receive [io(!IO)] (
        select(Self, Hello) -> send(Host, Hello, !IO)
    ),
    rounds(0, Rounds, Pong, Self, 0, Sum, !IO),
    send(Pong, finished, !IO),
    send(Host, Sum, !IO).

:- pred rounds(int::in, int::in, mailbox(ping)::in, mailbox(int)::in,
    int::in, int::out, io::di, io::uo) is det.

rounds(I, Rounds, Pong, Self, !Sum, !IO) :-
    ( if I < Rounds then
        send(Pong, ping(Self, I), !IO),
        receive [io(!IO)] (
            select(Self, Got) ->
                rounds(I + 1, Rounds, Pong, Self, !.Sum + Got, !:Sum, !IO)
        )
    else
        true
    ).

    % Sums the arrays it is sent until an empty one.
:- process summer(mailbox(int)) receives array(int) on gpu.

summer(Host, Self, !IO) :-
    sum_arrays(Host, Self, 0, !IO).

:- pred sum_arrays(mailbox(int)::in, mailbox(array(int))::in, int::in,
    io::di, io::uo) is det.

sum_arrays(Host, Self, Sum, !IO) :-
    receive [io(!IO)] (
        select(Self, A) ->
            ( if array.size(A) = 0 then
                send(Host, Sum, !IO)
            else
                sum_arrays(Host, Self, Sum + sum(A, 0, 0), !IO)
            )
    ).

:- func sum(array(int), int, int) = int.

sum(A, I, S) =
    ( if I < array.size(A) then sum(A, I + 1, S + A ^ elem(I)) else S ).

:- pred send_arrays(int::in, int::in, mailbox(array(int))::in,
    io::di, io::uo) is det.

send_arrays(I, N, Summer, !IO) :-
    ( if I =< N then
        send(Summer, array.init(4, I), !IO),
        send_arrays(I + 1, N, Summer, !IO)
    else
        send(Summer, array.make_empty_array, !IO)
    ).

main(!IO) :-
    io.command_line_arguments(Args, !IO),
    ( if
        Args = [Where, RoundsText],
        string.to_int(RoundsText, Rounds)
    then
        Place = ( if Where = "host" then host else gpu(0) ),
        new_mailbox(Host, !IO),
        spawn(Place, pong, Pong, !IO),
        spawn(Place, pinger(Rounds, Host, Pong), _, !IO),
        receive [io(!IO)] (
            select(Host, Hello) -> io.format("hello: %d\n", [i(Hello)], !IO)
        ),
        receive [io(!IO)] (
            select(Host, Pings) -> io.format("pings: %d\n", [i(Pings)], !IO)
        ),
        spawn(Place, summer(Host), Summer, !IO),
        send_arrays(1, Rounds, Summer, !IO),
        receive [io(!IO)] (
            select(Host, Arrays) ->
                io.format("arrays: %d\n", [i(Arrays)], !IO)
        )
    else
        io.write_string("usage: process-gpu-select-cells host|gpu ROUNDS\n",
            !IO)
    ).
