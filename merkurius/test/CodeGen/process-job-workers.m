% Workers (docs/INPROGRESS.md, Nodes, step 2): in a job that utils/merkrun
% starts without --spmd, only node 0 runs main, and the other nodes are
% workers. Every node runs its initialisers before the nodes meet, so an
% echo process that an initialiser spawns and registers on each worker is
% there when node 0's main starts, and node 0 looks it up without waiting.
% The echoes answer with their node's rank and the arguments it sees, none
% on a worker. When node 0's main ends, the workers end, running their
% finalisers, and exit with 0. When node 0 fails instead, the workers see it
% lost, say so and exit with 1. mmc cannot be the oracle, as it has no
% process module.
%
% RUN: merkc -O0 -fprocess-declarations %s -o %t0
% RUN: merkc -O2 -fprocess-declarations %s -o %t2
% RUN: rm -rf %t.merkrun-home && mkdir %t.merkrun-home
% RUN: %merkrun -n 3 --output ranks --timeout 120 %t0 ask | FileCheck %s --check-prefix=ASK --match-full-lines --strict-whitespace
% RUN: %merkrun -n 3 --output ranks --timeout 120 %t2 ask | FileCheck %s --check-prefix=ASK --match-full-lines --strict-whitespace
% RUN: not %merkrun -n 3 --output ranks --timeout 120 %t2 fail > %t.fail 2>&1
% RUN: FileCheck %s --check-prefix=FAIL --match-full-lines < %t.fail
%
% ASK:== rank 0
% ASK-NEXT:rank 1: echo(1, 0, 11)
% ASK-NEXT:rank 2: echo(2, 0, 21)
% ASK-NEXT:node 0's arguments: ["ask"]
% ASK-NEXT:node 0 ends
% ASK-NEXT:== rank 1
% ASK-NEXT:node 1 ends
% ASK-NEXT:== rank 2
% ASK-NEXT:node 2 ends
%
% FAIL:== rank 0
% FAIL-NEXT:Uncaught Merkurius exception:
% FAIL-NEXT:Software Error: node 0 fails
% FAIL-NEXT:== rank 1
% FAIL-NEXT:Merkurius runtime: node 0 was lost; this worker ends
% FAIL-NEXT:node 1 ends
% FAIL-NEXT:== rank 2
% FAIL-NEXT:Merkurius runtime: node 0 was lost; this worker ends
% FAIL-NEXT:node 2 ends
% FAIL:merkrun: rank 0 exited with 1

:- module process_job_workers.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module int, list, maybe, process, require, string.

:- initialise start_echo/2.
:- finalise say_end/2.

:- type ask
    --->    ask(int, mailbox(answer)).

:- type answer
    --->    echo(int, int, int).

    % Every node spawns an echo and registers it, before the nodes meet.
:- pred start_echo(io::di, io::uo) is det.

start_echo(!IO) :-
    spawn(echo, Echo, !IO),
    register("echo", Echo, _, !IO).

    % Answers ask(N, Back) with this node's rank, how many arguments it
    % sees, and N + 1.
:- pred echo(mailbox(ask)::in, io::di, io::uo) is det.

echo(Self, !IO) :-
    receive(Self, any, infinity, R, !IO),
    ( if R = message(ask(N, Back)) then
        this_node(Me, !IO),
        node_rank(Me, Rank, !IO),
        io.command_line_arguments(Args, !IO),
        send(Back, echo(( if Rank = yes(K) then K else -1 ),
            list.length(Args), N + 1), !IO),
        echo(Self, !IO)
    else
        true
    ).

:- pred say_end(io::di, io::uo) is det.

say_end(!IO) :-
    this_node(Me, !IO),
    node_rank(Me, Rank, !IO),
    io.format("node %d ends\n", [i(( if Rank = yes(K) then K else -1 ))],
        !IO).

main(!IO) :-
    io.command_line_arguments(Args, !IO),
    ( if Args = ["fail"] then
        error("node 0 fails")
    else
        nodes(Nodes, !IO),
        new_mailbox(Answers, !IO),
        list.foldl(ask_node(Answers), list.det_tail(Nodes), !IO),
        io.write_string("node 0's arguments: ", !IO),
        io.write(Args, !IO),
        io.nl(!IO)
    ).

:- pred ask_node(mailbox(answer)::in, node::in, io::di, io::uo) is det.

ask_node(Answers, Node, !IO) :-
    node_rank(Node, MaybeRank, !IO),
    Rank = ( if MaybeRank = yes(K) then K else -1 ),
    lookup(Node, "echo", after(10000), Found, !IO),
    (
        Found = ok(Echo),
        send(Echo, ask(Rank * 10, Answers), !IO),
        receive(Answers, any, after(10000), R, !IO),
        io.format("rank %d: ", [i(Rank)], !IO),
        ( if R = message(Answer) then
            io.write(Answer, !IO)
        else
            io.write_string("no answer", !IO)
        ),
        io.nl(!IO)
    ;
        Found = error(Error),
        io.format("rank %d: %s\n", [i(Rank), s(Error)], !IO)
    ).
