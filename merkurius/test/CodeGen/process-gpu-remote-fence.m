% A node's GPU process streams numbers directly to a GPU process of another
% node on the same machine (docs/INPROGRESS.md, Direct sends between the
% nodes of one machine, step 3), and the streaming node fails; a driver runs
% the program in its two roles, one process per node, each with half of
% eight compute units (Inputs/two-nodes.py, gpu-fence and gpu-in-flight).
%
% The receiver spawns a collector on its GPU, which counts the numbers it
% gets and whether they come in order, and registers it. The streamer looks
% the collector up, spawns a streamer on its GPU, which sends it 0, 1, 2 and
% so on, and gives the receiver the streamer's mailbox to watch. Once the
% numbers come, the driver stops the streamer's node, either with SIGSTOP,
% which stops its host but not its GPU's kernel, which goes on sending
% directly, or with SIGKILL. The receiver's monitor says noconnection once
% the connection is lost; from then on no number from that node is taken,
% as the receiver's host closed its hop to it before the monitor fired, and
% the numbers that came, came in order.
%
% It needs MERK_GPU_PEER=1, and mmc cannot be the oracle, as it has no
% process module. See process-gpu-remote-fence-gpu.test; here, only that it
% builds for the host.
%
% RUN: merkc -O2 -fprocess-declarations %s -o %t2
% RUN: not %t2 | FileCheck %s --match-full-lines
% CHECK:usage: receiver | streamer PORT

:- module process_gpu_remote_fence.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module int, list, maybe, process, string.

:- type report
    --->    counted(int, int).

    % Counts the numbers it gets, and whether each is the one after the one
    % before; -1 asks for a report, and -2 ends it.
:- process collector(mailbox(report)) receives int on gpu.

collector(Report, Self, !IO) :-
    collect(Report, 0, 1, Self, !IO).

:- pred collect(mailbox(report)::in, int::in, int::in, mailbox(int)::in,
    io::di, io::uo) is det.

collect(Report, Count, InOrder, Self, !IO) :-
    receive(Self, any, infinity, R, !IO),
    ( if R = message(N), N >= 0 then
        collect(Report, Count + 1, ( if N = Count then InOrder else 0 ),
            Self, !IO)
    else if R = message(-1) then
        send(Report, counted(Count, InOrder), !IO),
        collect(Report, Count, InOrder, Self, !IO)
    else
        true
    ).

    % Sends To the numbers from 0, as fast as it can, until its node ends.
:- process streamer(mailbox(int)) receives int on gpu.

streamer(To, _, !IO) :-
    stream(To, 0, !IO).

:- pred stream(mailbox(int)::in, int::in, io::di, io::uo) is det.

stream(To, N, !IO) :-
    send(To, N, !IO),
    ( if N < max_int then stream(To, N + 1, !IO) else true ).

%---------------------------------------------------------------------------%

main(!IO) :-
    io.command_line_arguments(Arguments, !IO),
    ( if Arguments = ["receiver"] then
        receiver(!IO)
    else if Arguments = ["streamer", Port] then
        streamer_node(Port, !IO)
    else
        io.write_string("usage: receiver | streamer PORT\n", !IO),
        io.set_exit_status(1, !IO)
    ).

:- pred receiver(io::di, io::uo) is det.

receiver(!IO) :-
    new_mailbox(Reports, !IO),
    spawn(gpu(0), collector(Reports), Collector, !IO),
    register("collector", Collector, _, !IO),
    new_mailbox(Streamers : mailbox(mailbox(int)), !IO),
    register("streamers", Streamers, _, !IO),
    listen("127.0.0.1:0", Listening, !IO),
    (
        Listening = ok(Port),
        io.write_string("listening " ++ int_to_string(Port) ++ "\n", !IO),
        io.flush_output(!IO),
        receive(Streamers, any, after(20000), Got, !IO),
        ( if Got = message(Streamer) then
            new_mailbox(Downs, !IO),
            monitor(Streamer, Downs, (func(D) = D), _, !IO),
            await_numbers(Collector, Reports, 200, Receiving, !IO),
            io.write_string("receiving: " ++ Receiving ++ "\n", !IO),
            io.flush_output(!IO),
            % The driver stops the streamer's node.
            io.read_line_as_string(_, !IO),
            % Long enough for the loss of a silent node, after a few tick
            % times.
            receive(Downs, any, after(10000), Down, !IO),
            io.write_string("streamer: " ++
                ( if Down = message(Info) then reason_text(reason(Info))
                else "no down" ) ++ "\n", !IO),
            counted(Collector, Reports, Before, InOrder, !IO),
            pause(1000, !IO),
            counted(Collector, Reports, After, _, !IO),
            io.write_string("in order: " ++
                ( if InOrder = 1 then "yes" else "no" ) ++ "\n", !IO),
            io.write_string("after the loss: " ++
                ( if After = Before then "nothing"
                else int_to_string(After - Before) ++ " more" ) ++ "\n",
                !IO)
        else
            io.write_string("no streamer\n", !IO)
        ),
        send(Collector, -2, !IO)
    ;
        Listening = error(Error),
        io.write_string("listen: " ++ Error ++ "\n", !IO)
    ).

    % Asks the collector for its count until it has more than 1000, at most
    % Tries times, 50 ms apart.
:- pred await_numbers(mailbox(int)::in, mailbox(report)::in, int::in,
    string::out, io::di, io::uo) is det.

await_numbers(Collector, Reports, Tries, Receiving, !IO) :-
    counted(Collector, Reports, Count, _, !IO),
    ( if Count > 1000 then
        Receiving = "yes"
    else if Tries =< 0 then
        Receiving = "no, " ++ int_to_string(Count)
    else
        pause(50, !IO),
        await_numbers(Collector, Reports, Tries - 1, Receiving, !IO)
    ).

:- pred counted(mailbox(int)::in, mailbox(report)::in, int::out, int::out,
    io::di, io::uo) is det.

counted(Collector, Reports, Count, InOrder, !IO) :-
    send(Collector, -1, !IO),
    receive(Reports, any, after(10000), R, !IO),
    ( if R = message(counted(C, O)) then
        Count = C,
        InOrder = O
    else
        Count = -1,
        InOrder = 0
    ).

:- pred pause(int::in, io::di, io::uo) is det.

pause(Milliseconds, !IO) :-
    new_mailbox(Never : mailbox(int), !IO),
    receive(Never, any, after(Milliseconds), _, !IO),
    close_mailbox(Never, !IO).

:- pred streamer_node(string::in, io::di, io::uo) is det.

streamer_node(Port, !IO) :-
    connect("127.0.0.1:" ++ Port, Connected, !IO),
    ( if Connected = ok(Receiver) then
        lookup(Receiver, "collector", after(10000), FoundCollector, !IO),
        lookup(Receiver, "streamers", after(10000), FoundStreamers, !IO),
        ( if
            FoundCollector = ok(Collector),
            FoundStreamers = ok(Streamers)
        then
            spawn(gpu(0), streamer(Collector), Streamer, !IO),
            send(Streamers, Streamer, !IO),
            % Until the driver lets it go.
            io.read_line_as_string(_, !IO)
        else
            io.write_string("no lookup\n", !IO)
        )
    else
        io.write_string("no connection\n", !IO)
    ).
