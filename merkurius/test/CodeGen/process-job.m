% A job of several nodes started by utils/merkrun with --spmd, every node
% running main (docs/INPROGRESS.md, Nodes, steps 1 and 2), for which mmc cannot be the oracle, as it has no process
% module. Each node registers a mailbox and looks up those of the nodes
% before and after it by rank, with no connect: the nodes met before main,
% so each connects to another on first use. A token goes round the ring,
% adding each rank, so that nodes 1 and 2, and 2 and 3, which merkrun never
% connected, exchange messages. Node 0 then sends node 3 the mailbox of node
% 1, which node 3 sends to, on a connection it makes for a handle that came
% from a third node. No node ends before node 0 tells it to: one that ended
% would be lost to the others, which then could not connect to it.
%
% Alone, outside a job, the program is a job of one node, itself. A node
% whose rank is not a number, or MERK_ROOT without a rank, stops before main.
%
% RUN: merkc -O0 -fprocess-declarations %s -o %t0
% RUN: merkc -O2 -fprocess-declarations %s -o %t2
% RUN: rm -rf %t.merkrun-home && mkdir %t.merkrun-home
% RUN: %merkrun -n 4 --spmd --output ranks --timeout 120 %t0 ring | FileCheck %s --check-prefix=RING --match-full-lines --strict-whitespace
% RUN: %merkrun -n 4 --spmd --output ranks --timeout 120 %t2 ring | FileCheck %s --check-prefix=RING --match-full-lines --strict-whitespace
% RUN: %t2 alone | FileCheck %s --check-prefix=ALONE --match-full-lines --strict-whitespace
% RUN: env MERK_ROOT=127.0.0.1:1 MERK_RANK=x MERK_SIZE=2 not %t2 alone 2>&1 | FileCheck %s --check-prefix=RANK --match-full-lines
% RUN: env -u SLURM_PROCID -u OMPI_COMM_WORLD_RANK -u PMI_RANK MERK_ROOT=127.0.0.1:1 not %t2 alone 2>&1 | FileCheck %s --check-prefix=NO-RANK --match-full-lines
% RUN: env MERK_COOKIE=c MERK_ROOT=127.0.0.1:1 MERK_RANK=1 MERK_SIZE=2 MERK_START_SECONDS=1 not %t2 alone 2>&1 | FileCheck %s --check-prefix=NO-ROOT --match-full-lines
% RUN: env MERK_COOKIE=c MERK_ROOT=127.0.0.1:0 MERK_RANK=0 MERK_SIZE=3 MERK_START_SECONDS=1 not %t2 alone 2>&1 | FileCheck %s --check-prefix=NO-JOIN --match-full-lines
%
% RING:== rank 0
% RING-NEXT:rank 0 of 4
% RING-NEXT:the next node's rank: yes(1)
% RING-NEXT:ring: 6
% RING-NEXT:finished: [1, 2, 3]
% RING-NEXT:== rank 1
% RING-NEXT:rank 1 of 4
% RING-NEXT:the next node's rank: yes(2)
% RING-NEXT:forwarded
% RING-NEXT:greeted by node 3
% RING-NEXT:== rank 2
% RING-NEXT:rank 2 of 4
% RING-NEXT:the next node's rank: yes(3)
% RING-NEXT:forwarded
% RING-NEXT:== rank 3
% RING-NEXT:rank 3 of 4
% RING-NEXT:the next node's rank: yes(0)
% RING-NEXT:forwarded
% RING-NEXT:greeted node 1
%
% ALONE:rank 0 of 1
% ALONE-NEXT:this node is node 0: yes
%
% RANK:Merkurius runtime: this node's rank is not a number from 0 to 1: x
% NO-RANK:Merkurius runtime: MERK_ROOT is set, but not this node's rank and the job's size: set MERK_RANK and MERK_SIZE, or start the program with merkrun, srun or mpirun
% NO-ROOT:Merkurius runtime: this node cannot join the job: nobody listens at 127.0.0.1:1: Connection refused, for 1 seconds (MERK_START_SECONDS)
% NO-JOIN:Merkurius runtime: the job did not start: ranks 1, 2 did not join within 1 seconds (MERK_START_SECONDS)

:- module process_job.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module int, list, maybe, process, string.

:- type ring_msg
    --->    token(int)
    ;       hand(mailbox(ring_msg))
    ;       greet(int)
    ;       finished(int, mailbox(ring_msg))
    ;       quit.

main(!IO) :-
    io.command_line_arguments(Args, !IO),
    nodes(Nodes, !IO),
    this_node(Me, !IO),
    node_rank(Me, MaybeRank, !IO),
    Size = list.length(Nodes),
    Rank = ( if MaybeRank = yes(R) then R else -1 ),
    io.format("rank %d of %d\n", [i(Rank), i(Size)], !IO),
    ( if Args = ["ring"] then
        ring(Nodes, Rank, Size, !IO)
    else
        ( if Nodes = [Me] then Alone = "yes" else Alone = "no" ),
        io.write_string("this node is node 0: " ++ Alone ++ "\n", !IO)
    ).

:- pred ring(list(node)::in, int::in, int::in, io::di, io::uo) is det.

ring(Nodes, Rank, Size, !IO) :-
    new_mailbox(Box : mailbox(ring_msg), !IO),
    register("ring", Box, _, !IO),
    Next = list.det_index0(Nodes, (Rank + 1) mod Size),
    Previous = list.det_index0(Nodes, (Rank + Size - 1) mod Size),
    lookup_until(Next, 100, NextFound, !IO),
    lookup_until(Previous, 100, PreviousFound, !IO),
    lookup_until(list.det_index0(Nodes, 0), 100, ZeroFound, !IO),
    ( if
        NextFound = ok(NextBox),
        PreviousFound = ok(PreviousBox),
        ZeroFound = ok(ZeroBox)
    then
        node_rank(node_of(NextBox), NextRank, !IO),
        io.write_string("the next node's rank: ", !IO),
        io.write(NextRank, !IO),
        io.nl(!IO),
        ( if Rank = 0 then
            first(Size, Box, NextBox, PreviousBox, !IO)
        else
            other(Rank, Box, NextBox, !IO),
            send(ZeroBox, finished(Rank, Box), !IO),
            receive(Box, any, after(60000), _, !IO)
        )
    else
        io.write_string("lookups failed: " ++ error_of(NextFound) ++ "; " ++
            error_of(PreviousFound) ++ "\n", !IO),
        io.set_exit_status(1, !IO)
    ).

:- func error_of(maybe_error(T)) = string.

error_of(ok(_)) = "found".
error_of(error(Error)) = Error.

    % Node 0 starts the token, then gives node 3, before it, the mailbox of
    % node 1, after it, and waits for every other node to finish, which it
    % then tells to quit.
:- pred first(int::in, mailbox(ring_msg)::in, mailbox(ring_msg)::in,
    mailbox(ring_msg)::in, io::di, io::uo) is det.

first(Size, Box, NextBox, PreviousBox, !IO) :-
    send(NextBox, token(0), !IO),
    % Nodes 1 and 2 finish before the token is back, and nodes 1 and 3 after
    % the hand, so the messages come in no one order.
    collect(Size - 1, Box, no, Token, [], Finished0, !IO),
    ( if Token = yes(Sum) then
        io.format("ring: %d\n", [i(Sum)], !IO),
        send(PreviousBox, hand(NextBox), !IO),
        collect(Size - 1 - list.length(Finished0), Box, no, _, Finished0,
            Finished, !IO)
    else
        io.write_string("no token\n", !IO),
        Finished = Finished0
    ),
    io.write_string("finished: ", !IO),
    Ranks : list(int) = list.sort(list.map(fst, Finished)),
    io.write(Ranks, !IO),
    io.nl(!IO),
    list.foldl(tell_quit, list.map(snd, Finished), !IO).

    % Takes `finished` messages until Count more have come, or until the
    % token comes.
:- pred collect(int::in, mailbox(ring_msg)::in, maybe(int)::in,
    maybe(int)::out, list({int, mailbox(ring_msg)})::in,
    list({int, mailbox(ring_msg)})::out, io::di, io::uo) is det.

collect(Count, Box, Token0, Token, !Finished, !IO) :-
    ( if Count > 0 then
        receive(Box, any, after(30000), R, !IO),
        ( if R = message(finished(N, Its)) then
            !:Finished = [{N, Its} | !.Finished],
            collect(Count - 1, Box, Token0, Token, !Finished, !IO)
        else if R = message(token(Sum)) then
            Token = yes(Sum)
        else
            io.write_string("a node did not finish\n", !IO),
            Token = Token0
        )
    else
        Token = Token0
    ).

:- func fst({int, mailbox(ring_msg)}) = int.
fst({N, _}) = N.

:- func snd({int, mailbox(ring_msg)}) = mailbox(ring_msg).
snd({_, Its}) = Its.

:- pred tell_quit(mailbox(ring_msg)::in, io::di, io::uo) is det.
tell_quit(Its, !IO) :-
    send(Its, quit, !IO).

:- pred other(int::in, mailbox(ring_msg)::in, mailbox(ring_msg)::in,
    io::di, io::uo) is det.

other(Rank, Box, NextBox, !IO) :-
    receive(Box, any, after(30000), Token, !IO),
    ( if Token = message(token(Sum)) then
        send(NextBox, token(Sum + Rank), !IO),
        io.write_string("forwarded\n", !IO)
    else
        io.write_string("no token\n", !IO)
    ),
    ( if Rank = 1 then
        receive(Box, any, after(30000), Greeting, !IO),
        ( if Greeting = message(greet(N)) then
            io.format("greeted by node %d\n", [i(N)], !IO)
        else
            io.write_string("not greeted\n", !IO)
        )
    else if Rank = 3 then
        receive(Box, any, after(30000), Hand, !IO),
        ( if Hand = message(hand(Node1)) then
            send(Node1, greet(Rank), !IO),
            io.write_string("greeted node 1\n", !IO)
        else
            io.write_string("no hand\n", !IO)
        )
    else
        true
    ).

    % A node's "ring", looked up until it is registered: each node
    % registers its own once main starts, which the others may not wait
    % for.
:- pred lookup_until(node::in, int::in, maybe_error(mailbox(ring_msg))::out,
    io::di, io::uo) is det.

lookup_until(Node, Tries, Result, !IO) :-
    lookup(Node, "ring", after(10000), Found, !IO),
    ( if
        Found = error(_),
        Tries > 0
    then
        new_mailbox(Pause : mailbox(int), !IO),
        receive(Pause, any, after(50), _, !IO),
        lookup_until(Node, Tries - 1, Result, !IO)
    else
        Result = Found
    ).
