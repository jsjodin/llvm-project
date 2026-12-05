% Remote spawn by kind (docs/INPROGRESS.md, Nodes, step 3): in a job of three
% nodes that utils/merkrun starts, node 0 spawns process kinds at the places
% of the other nodes, at(Node, host), and at its own, at(Self, host), which
% is host. Each process answers with the rank of the node it runs on. A
% spawn at(Node 1, at(Node 2, host)) is node 1's spawn at node 2's host. A
% kind without arguments goes as no_arguments.
%
% The errors are software errors on node 0: a host kind at another node's
% GPU, which that node reports; a closure at another node; a node whose
% kind of that name has other argument types, and one that does not have
% the kind, both from a node running another program,
% Inputs/process-job-spawn-other.m. process-job-spawn-gpu.test spawns a kind
% on the GPUs of the other nodes. mmc cannot be the oracle, as it has no
% process module.
%
% RUN: merkc -O0 -fprocess-declarations %s -o %t0
% RUN: merkc -O2 -fprocess-declarations %s -o %t2
% RUN: merkc -O2 -fprocess-declarations %S/Inputs/process-job-spawn-other.m -o %t.other
% RUN: rm -rf %t.merkrun-home && mkdir %t.merkrun-home
% RUN: %merkrun -n 3 --output ranks --timeout 120 %t0 host | FileCheck %s --check-prefix=HOST --match-full-lines --strict-whitespace
% RUN: %merkrun -n 3 --output ranks --timeout 120 %t2 host | FileCheck %s --check-prefix=HOST --match-full-lines --strict-whitespace
% RUN: not %merkrun -n 2 --output ranks --timeout 120 %t2 host-kind-at-gpu > %t.at-gpu 2>&1
% RUN: FileCheck %s --check-prefix=AT-GPU --match-full-lines < %t.at-gpu
% RUN: not %merkrun -n 2 --output ranks --timeout 120 %t2 closure > %t.closure 2>&1
% RUN: FileCheck %s --check-prefix=CLOSURE --match-full-lines < %t.closure
% RUN: not %merkrun -n 2 --output ranks --timeout 120 sh -c 'if [ $MERK_RANK = 0 ]; then exec %t2 other-types; else exec %t.other; fi' > %t.types 2>&1
% RUN: FileCheck %s --check-prefix=TYPES --match-full-lines < %t.types
% RUN: not %merkrun -n 2 --output ranks --timeout 120 sh -c 'if [ $MERK_RANK = 0 ]; then exec %t2 unknown; else exec %t.other; fi' > %t.unknown 2>&1
% RUN: FileCheck %s --check-prefix=UNKNOWN --match-full-lines < %t.unknown
%
% HOST:== rank 0
% HOST-NEXT:at node 1: added(1, 11)
% HOST-NEXT:at node 2: added(2, 22)
% HOST-NEXT:at this node: added(0, 3)
% HOST-NEXT:at node 2 through node 1: added(2, 44)
% HOST-NEXT:no arguments at node 1: ranked(1)
% HOST-NEXT:== rank 1
% HOST-NEXT:== rank 2
%
% AT-GPU:== rank 0
% AT-GPU-NEXT:Uncaught Merkurius exception:
% AT-GPU-NEXT:Software Error: process.spawn: process_job_spawn.adder at node 1: process.spawn: the process kind adder runs on the host, not at gpu(0): its declaration does not say on gpu
%
% CLOSURE:== rank 0
% CLOSURE-NEXT:Uncaught Merkurius exception:
% CLOSURE-NEXT:Software Error: process.spawn: a closure cannot run at another node, as closures do not cross nodes yet: write the process kind with its arguments in the call, as in spawn(at(Node, host), kind(Arguments), Mailbox, !IO)
%
% TYPES:== rank 0
% TYPES-NEXT:Uncaught Merkurius exception:
% TYPES-NEXT:Software Error: process.spawn: process_job_spawn.adder at node 1: the node's process kind has other argument or message types
%
% GPU:== rank 0
% GPU-NEXT:at node 1's GPU: 11
% GPU-NEXT:at node 2's GPU: 22
% GPU-NEXT:from node 1's GPU to node 2's: 31
% GPU-NEXT:== rank 1
% GPU-NEXT:== rank 2
%
% UNKNOWN:== rank 0
% UNKNOWN-NEXT:Uncaught Merkurius exception:
% UNKNOWN-NEXT:Software Error: process.spawn: process_job_spawn.ranker at node 1: the node does not have the process kind, or was not started as a node of a job or by start_node

:- module process_job_spawn.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module int, list, maybe, process, string.

:- type answer
    --->    added(int, int)
    ;       ranked(int).

    % Answers one number with its node's rank and the number plus Base.
:- process adder(int, mailbox(answer)) receives int.

adder(Base, Report, Self, !IO) :-
    receive(Self, any, after(20000), R, !IO),
    ( if R = message(N) then
        my_rank(Rank, !IO),
        send(Report, added(Rank, Base + N), !IO)
    else
        true
    ).

    % Sends one number plus Base on, from a GPU.
:- process gpu_adder(int, mailbox(int)) receives int on gpu.

gpu_adder(Base, Next, Self, !IO) :-
    receive(Self, any, after(20000), R, !IO),
    ( if R = message(N) then
        send(Next, Base + N, !IO)
    else
        true
    ).

    % Answers a mailbox with its node's rank.
:- process ranker receives mailbox(answer).

ranker(Self, !IO) :-
    receive(Self, any, after(20000), R, !IO),
    ( if R = message(Report) then
        my_rank(Rank, !IO),
        send(Report, ranked(Rank), !IO)
    else
        true
    ).

:- pred my_rank(int::out, io::di, io::uo) is det.

my_rank(Rank, !IO) :-
    this_node(Me, !IO),
    node_rank(Me, MaybeRank, !IO),
    Rank = ( if MaybeRank = yes(K) then K else -1 ).

main(!IO) :-
    io.command_line_arguments(Args, !IO),
    nodes(Nodes, !IO),
    this_node(Self, !IO),
    new_mailbox(Results, !IO),
    ( if Args = ["host"], Nodes = [_, Node1, Node2] then
        add_at("at node 1", at(Node1, host), 10, 1, Results, !IO),
        add_at("at node 2", at(Node2, host), 20, 2, Results, !IO),
        add_at("at this node", at(Self, host), 0, 3, Results, !IO),
        add_at("at node 2 through node 1", at(Node1, at(Node2, host)), 40, 4,
            Results, !IO),
        spawn(at(Node1, host), ranker, Ranker, !IO),
        send(Ranker, Results, !IO),
        report("no arguments at node 1", Results, !IO)
    else if Args = ["gpu"], Nodes = [_, Node1, Node2] then
        new_mailbox(Numbers, !IO),
        spawn(at(Node1, gpu(0)), gpu_adder(10, Numbers), G1, !IO),
        send(G1, 1, !IO),
        report_number("at node 1's GPU", Numbers, !IO),
        spawn(at(Node2, gpu(0)), gpu_adder(20, Numbers), G2, !IO),
        send(G2, 2, !IO),
        report_number("at node 2's GPU", Numbers, !IO),
        % Node 1's GPU process sends to node 2's.
        spawn(at(Node2, gpu(0)), gpu_adder(20, Numbers), Last, !IO),
        spawn(at(Node1, gpu(0)), gpu_adder(10, Last), First, !IO),
        send(First, 1, !IO),
        report_number("from node 1's GPU to node 2's", Numbers, !IO)
    else if Args = ["host-kind-at-gpu"], Nodes = [_, Node1 | _] then
        add_at("at node 1's GPU", at(Node1, gpu(0)), 0, 1, Results, !IO)
    else if Args = ["closure"], Nodes = [_, Node1 | _] then
        spawn(at(Node1, host),
            (pred(_::in, IO0::di, IO::uo) is det :- IO = IO0),
            _ : mailbox(int), !IO)
    else if Args = ["other-types"], Nodes = [_, Node1 | _] then
        add_at("at node 1", at(Node1, host), 0, 1, Results, !IO)
    else if Args = ["unknown"], Nodes = [_, Node1 | _] then
        spawn(at(Node1, host), ranker, _, !IO)
    else
        io.write_string("usage: host, gpu, host-kind-at-gpu, closure, " ++
            "other-types or unknown, as node 0 of a job\n", !IO),
        io.set_exit_status(1, !IO)
    ).

:- pred add_at(string::in, place::in, int::in, int::in,
    mailbox(answer)::in, io::di, io::uo) is det.

add_at(What, Place, Base, N, Results, !IO) :-
    spawn(Place, adder(Base, Results), Adder, !IO),
    send(Adder, N, !IO),
    report(What, Results, !IO).

:- pred report(string::in, mailbox(answer)::in, io::di, io::uo) is det.

report(What, Results, !IO) :-
    receive(Results, any, after(20000), R, !IO),
    io.write_string(What ++ ": ", !IO),
    ( if R = message(Result) then
        io.write(Result, !IO)
    else
        io.write_string("no answer", !IO)
    ),
    io.nl(!IO).

:- pred report_number(string::in, mailbox(int)::in, io::di, io::uo) is det.

report_number(What, Numbers, !IO) :-
    receive(Numbers, any, after(20000), R, !IO),
    io.write_string(What ++ ": ", !IO),
    ( if R = message(N) then
        io.write_int(N, !IO)
    else
        io.write_string("no answer", !IO)
    ),
    io.nl(!IO).
