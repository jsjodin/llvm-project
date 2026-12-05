% Processes on the GPUs of two nodes, messaging each other over TCP
% (design document, "The route there"): two OS processes, each a node of
% its own. Node 2, the echo node, spawns a ponger and a summer, registers
% them and listens. Node 1, the ping node, connects, looks them up, and
% spawns a pinger and a collector. The pinger plays 100 rounds of ping-pong
% with the ponger, each ping carrying the pinger's own mailbox, then sends
% the summer an array of int, and asks the ponger for an array of float32
% for the collector. Each node's host prints what its processes report.
%
% A send to another node's mailbox, from a GPU process, goes to its host
% and from there over TCP; node 2's host queues it for the GPU process.
% Here the kinds run at the host, and in process-gpu-two-nodes-gpu.test
% at each node's GPU. mmc cannot be the oracle, as it has no process
% module.
%
% RUN: merkc -O0 -fprocess-declarations %s -o %t0 && %python %S/Inputs/two-nodes.py %t0 processes | FileCheck %s --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fprocess-declarations %s -o %t2 && %python %S/Inputs/two-nodes.py %t2 processes | FileCheck %s --match-full-lines --strict-whitespace
%
% CHECK:processes:
% CHECK-NEXT:ping: connected
% CHECK-NEXT:ping: message(pinged(100))
% CHECK-NEXT:ping: message(collected(100, 2525))
% CHECK-NEXT:echo: listening
% CHECK-NEXT:echo: pings(100)
% CHECK-NEXT:echo: summed(100, 5050)
%
% GPU:gpu-processes:
% GPU-NEXT:ping: connected
% GPU-NEXT:ping: message(pinged(100))
% GPU-NEXT:ping: message(collected(100, 2525))
% GPU-NEXT:echo: listening
% GPU-NEXT:echo: pings(100)
% GPU-NEXT:echo: summed(100, 5050)

:- module process_gpu_two_nodes.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module array, bool, float32, int, list, maybe, process, string.

%---------------------------------------------------------------------------%
% Node 2.

:- type ping
    --->    ping(int, mailbox(int))
    ;       collect(mailbox(array(float32)))
    ;       done.

:- type echo_report
    --->    pings(int)
    ;       summed(int, int).

    % Answers each ping(N, Back) with N + 1, and collect(To) with an array
    % of float32 whose element I is (I + 1) / 2, until done, when it
    % reports how many pings it answered.
:- process ponger(mailbox(echo_report)) receives ping on gpu.

ponger(Report, Self, !IO) :-
    ponger_loop(Report, 0, Self, !IO).

:- pred ponger_loop(mailbox(echo_report)::in, int::in, mailbox(ping)::in,
    io::di, io::uo) is det.

ponger_loop(Report, Pings, Self, !IO) :-
    receive(Self, any, after(20000), R, !IO),
    ( if R = message(ping(N, Back)) then
        send(Back, N + 1, !IO),
        ponger_loop(Report, Pings + 1, Self, !IO)
    else if R = message(collect(To)) then
        send(To, halves(0, array.init(100, float32.cast_from_int(0))), !IO),
        ponger_loop(Report, Pings, Self, !IO)
    else
        send(Report, pings(Pings), !IO)
    ).

:- func halves(int, array(float32)) = array(float32).
:- mode halves(in, array_di) = array_uo is det.

halves(I, A) =
    ( if I < array.size(A) then
        halves(I + 1, A ^ elem(I) := float32.cast_from_int(I + 1) /
            float32.cast_from_int(2))
    else
        A
    ).

    % Reports an array's size and sum, once.
:- process summer(mailbox(echo_report)) receives array(int) on gpu.

summer(Report, Self, !IO) :-
    receive(Self, any, after(20000), R, !IO),
    ( if R = message(Numbers) then
        send(Report, summed(array.size(Numbers), sum(Numbers, 0, 0)), !IO)
    else
        true
    ).

    % Without a closure, which a GPU process cannot make.
:- func sum(array(int), int, int) = int.

sum(A, I, S) =
    ( if I < array.size(A) then sum(A, I + 1, S + array.lookup(A, I))
    else S ).

:- pred echo(place::in, io::di, io::uo) is det.

echo(Place, !IO) :-
    new_mailbox(Reports, !IO),
    spawn(Place, ponger(Reports), Ponger, !IO),
    spawn(Place, summer(Reports), Summer, !IO),
    register("ponger", Ponger, _, !IO),
    register("summer", Summer, _, !IO),
    listen("127.0.0.1:0", Listening, !IO),
    (
        Listening = ok(Port),
        io.write_string("listening " ++ int_to_string(Port) ++ "\n", !IO),
        io.flush_output(!IO),
        % The two reports come from two processes, in either order.
        receive(Reports, any, after(30000), R1, !IO),
        receive(Reports, any, after(30000), R2, !IO),
        Lines = list.sort([report_line(R1), report_line(R2)]),
        list.foldl(io.write_string, Lines, !IO)
    ;
        Listening = error(Error),
        io.write_string("listen: " ++ Error ++ "\n", !IO),
        io.set_exit_status(1, !IO)
    ).

:- func report_line(received(echo_report)) = string.

report_line(R) =
    ( if R = message(pings(N)) then "pings(" ++ int_to_string(N) ++ ")\n"
    else if R = message(summed(Size, Sum)) then
        "summed(" ++ int_to_string(Size) ++ ", " ++ int_to_string(Sum) ++ ")\n"
    else "no report\n" ).

%---------------------------------------------------------------------------%
% Node 1.

:- type ping_report
    --->    pinged(int)
    ;       no_answer(int)
    ;       collected(int, int).

    % Pings the ponger with what it last got back, Rounds times, and
    % reports the last answer; then sends the summer the numbers 1 to 100,
    % asks the ponger for an array for the collector, and ends the ponger.
:- process pinger(int, mailbox(ping), mailbox(array(int)),
    mailbox(array(float32)), mailbox(ping_report)) receives int on gpu.

pinger(Rounds, Ponger, Summer, Collector, Report, Self, !IO) :-
    pinger_loop(Rounds, 0, Ponger, Report, Self, Answered, !IO),
    ( if Answered = yes then
        send(Summer, ones(0, array.init(100, 0)), !IO),
        send(Ponger, collect(Collector), !IO)
    else
        true
    ),
    send(Ponger, done, !IO).

:- pred pinger_loop(int::in, int::in, mailbox(ping)::in,
    mailbox(ping_report)::in, mailbox(int)::in, bool::out,
    io::di, io::uo) is det.

pinger_loop(Rounds, N, Ponger, Report, Self, Answered, !IO) :-
    ( if Rounds = 0 then
        send(Report, pinged(N), !IO),
        Answered = yes
    else
        send(Ponger, ping(N, Self), !IO),
        receive(Self, any, after(20000), R, !IO),
        ( if R = message(M) then
            pinger_loop(Rounds - 1, M, Ponger, Report, Self, Answered, !IO)
        else
            send(Report, no_answer(N), !IO),
            Answered = no
        )
    ).

    % The array whose element I is I + 1.
:- func ones(int, array(int)) = array(int).
:- mode ones(in, array_di) = array_uo is det.

ones(I, A) =
    ( if I < array.size(A) then ones(I + 1, A ^ elem(I) := I + 1)
    else A ).

    % Reports an array of float32's size and its sum, truncated, once.
:- process collector(mailbox(ping_report)) receives array(float32) on gpu.

collector(Report, Self, !IO) :-
    receive(Self, any, after(20000), R, !IO),
    ( if R = message(Halves) then
        send(Report, collected(array.size(Halves),
            float32.truncate_to_int(sum32(Halves, 0, float32.cast_from_int(0)))),
            !IO)
    else
        true
    ).

:- func sum32(array(float32), int, float32) = float32.

sum32(A, I, S) =
    ( if I < array.size(A) then sum32(A, I + 1, S + array.lookup(A, I))
    else S ).

:- pred ping_node(place::in, string::in, io::di, io::uo) is det.

ping_node(Place, Port, !IO) :-
    connect("127.0.0.1:" ++ Port, Connected, !IO),
    (
        Connected = ok(Node),
        io.write_string("connected\n", !IO),
        lookup(Node, "ponger", after(10000), FoundPonger, !IO),
        lookup(Node, "summer", after(10000), FoundSummer, !IO),
        ( if
            FoundPonger = ok(Ponger),
            FoundSummer = ok(Summer)
        then
            new_mailbox(Reports, !IO),
            spawn(Place, collector(Reports), Collector, !IO),
            spawn(Place, pinger(100, Ponger, Summer, Collector, Reports), _,
                !IO),
            receive(Reports, any, after(30000), R1, !IO),
            io.write(R1, !IO), io.nl(!IO),
            ( if R1 = message(pinged(_)) then
                receive(Reports, any, after(30000), R2, !IO),
                io.write(R2, !IO), io.nl(!IO)
            else
                true
            )
        else
            io.write_string("lookups failed\n", !IO),
            io.set_exit_status(1, !IO)
        )
    ;
        Connected = error(Error),
        io.write_string("connect: " ++ Error ++ "\n", !IO),
        io.set_exit_status(1, !IO)
    ).

%---------------------------------------------------------------------------%

main(!IO) :-
    io.command_line_arguments(Args, !IO),
    ( if Args = ["echo", Where] then
        echo(place_of(Where), !IO)
    else if Args = ["ping", Where, Port] then
        ping_node(place_of(Where), Port, !IO)
    else
        io.write_string("usage: echo host|gpu, or ping host|gpu PORT\n", !IO),
        io.set_exit_status(1, !IO)
    ).

:- func place_of(string) = place.

place_of(Where) = ( if Where = "gpu" then gpu(0) else host ).
