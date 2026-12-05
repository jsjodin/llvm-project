% process.start_node (docs/INPROGRESS.md, Nodes, step 4): a program starts
% two nodes on this machine, a and b, each a copy of itself that runs its
% initialisers and no main, and spawns a process kind on each with
% at(Node, host). Node a gets a variable from start_node's environment
% option. The kinds print on their nodes, whose lines come to this node's
% output after their names, and answer. A monitor of b's process sees it end
% with noconnection when stop_node stops b, as Erlang's does when a node
% goes; a ends with this node. Both run their finalisers.
%
% Third nodes (Nodes, step 6): a process on a sends to one on b, its
% sibling, whose address a asks its starter for; and a process on a starts
% a1, whose address this node asks a for before it sends there. a1's output
% comes through a's, after both names.
%
% A command that runs the node, as ssh would, sh -c 'exec "$@"', makes the
% starter listen on the address another machine reaches it by, its host
% name, not on loopback.
%
% start_node's errors: a command that exits before the node connects back,
% and one that never runs the node, which is killed after the timeout.
% Inputs/start-node-orphan.sh kills the starter with SIGKILL while its node
% runs, and checks that the node ends as its standard input does. mmc cannot
% be the oracle, as it has no process module.
%
% A node that leaves while a GPU process of this node sends to one of its
% own directly (docs/INPROGRESS.md, Direct sends between the nodes of one
% machine): the sender goes on, and its sends there are dropped, as to a
% lost node, once the node has asked this one to let go of its memory
% before it exited (process-start-node-gpu.test).
%
% RUN: merkc -O0 -fprocess-declarations %s -o %t0
% RUN: merkc -O2 -fprocess-declarations %s -o %t2
% RUN: rm -rf %t.home && mkdir %t.home
% RUN: env HOME=%t.home timeout 120 %t0 start > %t.out0 2>&1
% RUN: grep -v '^\[' %t.out0 | FileCheck %s --check-prefix=MAIN --match-full-lines --strict-whitespace
% RUN: grep '^\[' %t.out0 | env LC_ALL=C sort | FileCheck %s --check-prefix=NODES --match-full-lines --strict-whitespace
% RUN: env HOME=%t.home timeout 120 %t2 start > %t.out2 2>&1
% RUN: grep -v '^\[' %t.out2 | FileCheck %s --check-prefix=MAIN --match-full-lines --strict-whitespace
% RUN: grep '^\[' %t.out2 | env LC_ALL=C sort | FileCheck %s --check-prefix=NODES --match-full-lines --strict-whitespace
% RUN: env HOME=%t.home timeout 120 %t0 third 2>&1 | env LC_ALL=C sort | FileCheck %s --check-prefix=THIRD --match-full-lines --strict-whitespace
% RUN: env HOME=%t.home timeout 120 %t2 third 2>&1 | env LC_ALL=C sort | FileCheck %s --check-prefix=THIRD --match-full-lines --strict-whitespace
% RUN: env HOME=%t.home timeout 120 %t2 command 2>&1 | env LC_ALL=C sort | FileCheck %s --check-prefix=COMMAND --match-full-lines --strict-whitespace
% RUN: env HOME=%t.home timeout 120 %t2 errors 2>&1 | FileCheck %s --check-prefix=ERRORS --match-full-lines --strict-whitespace
% RUN: env HOME=%t.home timeout 120 sh %S/Inputs/start-node-orphan.sh %t2 | FileCheck %s --check-prefix=ORPHAN --match-full-lines --strict-whitespace
%
% MAIN:a: greeted(hello)
% MAIN-NEXT:b: greeted()
% MAIN-NEXT:b stopped: noconnection
% MAIN-NEXT:started nodes are not the job's: no
% MAIN-NEXT:main ends
%
% NODES:[a] finalised
% NODES-NEXT:[a] greeter says "hello"
% NODES-NEXT:[b] finalised
% NODES-NEXT:[b] greeter says ""
%
% THIRD:[a] [a1] finalised
% THIRD-NEXT:[a] finalised
% THIRD-NEXT:[b] finalised
% THIRD-NEXT:from a through b: 41
% THIRD-NEXT:from a1: 701
%
% COMMAND:[c] finalised
% COMMAND-NEXT:[c] greeter says ""
% COMMAND-NEXT:c: greeted()
%
% ERRORS:exits: the node quits exited with 1 before it connected back
% ERRORS-NEXT:never connects: the node sleeper did not connect back within 300 ms; it was killed
%
% ORPHAN:the node ended with its starter
%
% GPU:g at gpu(0): 42
%
% LEAVE:before: 42
% LEAVE-NEXT:sent: 41
% LEAVE-NEXT:q ended: noconnection
% LEAVE-NEXT:after: no answer
% LEAVE-NEXT:sent: 7

:- module process_start_node.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module int, list, maybe, process, string.

:- type greeting
    --->    greeted(string).

:- finalise say_finalised/2.

:- pred say_finalised(io::di, io::uo) is det.

    % A started node has no arguments.
say_finalised(!IO) :-
    io.command_line_arguments(Args, !IO),
    ( if Args = [] then
        io.write_string("finalised\n", !IO)
    else
        true
    ).

    % Prints the node's GREETING and answers with it, then waits for its
    % mailbox to close.
:- process greeter(mailbox(greeting)) receives int.

greeter(Back, Self, !IO) :-
    greeting(Greeting, !IO),
    io.write_string("greeter says \"" ++ Greeting ++ "\"\n", !IO),
    io.flush_output(!IO),
    send(Back, greeted(Greeting), !IO),
    receive(Self, any, infinity, _, !IO).

    % Answers each number with the next, from a GPU, until it gets 0.
:- process gpu_next(mailbox(int)) receives int on gpu.

gpu_next(Back, Self, !IO) :-
    receive(Self, any, infinity, R, !IO),
    ( if R = message(N), N \= 0 then
        send(Back, N + 1, !IO),
        gpu_next(Back, Self, !IO)
    else
        true
    ).

    % Sends each number but 0 on to Next, from a GPU, and tells Sent that it
    % has; ends at 0.
:- process gpu_sender(mailbox(int), mailbox(int)) receives int on gpu.

gpu_sender(Next, Sent, Self, !IO) :-
    receive(Self, any, infinity, R, !IO),
    ( if R = message(N), N \= 0 then
        send(Next, N, !IO),
        send(Sent, N, !IO),
        gpu_sender(Next, Sent, Self, !IO)
    else
        true
    ).

    % Sends each number times ten on to Next.
:- process forwarder(mailbox(int)) receives int.

forwarder(Next, Self, !IO) :-
    receive(Self, any, infinity, R, !IO),
    ( if R = message(N) then
        send(Next, N * 10, !IO),
        forwarder(Next, Self, !IO)
    else
        true
    ).

    % Answers each number with the next.
:- process incrementer(mailbox(int)) receives int.

incrementer(Back, Self, !IO) :-
    receive(Self, any, infinity, R, !IO),
    ( if R = message(N) then
        send(Back, N + 1, !IO),
        incrementer(Back, Self, !IO)
    else
        true
    ).

    % Starts a node of its own, a1, spawns an incrementer there that answers
    % Back, and gives its mailbox to Report.
:- process sub_starter(mailbox(int), mailbox(mailbox(int))) receives int.

sub_starter(Back, Report, Self, !IO) :-
    start_node([], [name("a1")], Started, !IO),
    ( if Started = ok(A1) then
        spawn(at(A1, host), incrementer(Back), Incrementer, !IO),
        send(Report, Incrementer, !IO)
    else
        true
    ),
    receive(Self, any, infinity, _, !IO).

    % Answers with this node's process id.
:- process pid_teller(mailbox(int)) receives int.

pid_teller(Back, Self, !IO) :-
    process_id(Pid, !IO),
    send(Back, Pid, !IO),
    receive(Self, any, infinity, _, !IO).

:- pragma foreign_decl("C", "#include <stdlib.h>\n#include <unistd.h>").

:- pred greeting(string::out, io::di, io::uo) is det.
:- pragma foreign_proc("C",
    greeting(Greeting::out, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    const char *value = getenv(\"GREETING\");
    Greeting = (MR_String) (value ? value : \"\");
").

:- pred process_id(int::out, io::di, io::uo) is det.
:- pragma foreign_proc("C",
    process_id(Pid::out, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Pid = getpid();
").

main(!IO) :-
    io.command_line_arguments(Args, !IO),
    ( if Args = ["start"] then
        start_two(!IO)
    else if Args = ["third"] then
        start_node([], [name("a")], StartedA, !IO),
        start_node([], [name("b")], StartedB, !IO),
        ( if StartedA = ok(A), StartedB = ok(B) then
            new_mailbox(Numbers, !IO),
            spawn(at(B, host), incrementer(Numbers), OnB, !IO),
            spawn(at(A, host), forwarder(OnB), OnA, !IO),
            send(OnA, 4, !IO),
            receive(Numbers, any, after(20000), R1, !IO),
            io.write_string("from a through b: " ++ number_text(R1) ++ "\n",
                !IO),
            new_mailbox(Reports, !IO),
            spawn(at(A, host), sub_starter(Numbers, Reports), _, !IO),
            receive(Reports, any, after(20000), R2, !IO),
            ( if R2 = message(OnA1) then
                send(OnA1, 700, !IO),
                receive(Numbers, any, after(20000), R3, !IO),
                io.write_string("from a1: " ++ number_text(R3) ++ "\n", !IO)
            else
                io.write_string("no mailbox on a1\n", !IO)
            ),
            io.flush_output(!IO)
        else
            io.write_string("a: " ++ error_text(StartedA) ++ ", b: " ++
                error_text(StartedB) ++ "\n", !IO)
        )
    else if Args = ["command"] then
        start_node(["sh", "-c", "exec \"$@\"", "sh"], [name("c")], Started,
            !IO),
        ( if Started = ok(C) then
            new_mailbox(Greetings, !IO),
            spawn(at(C, host), greeter(Greetings), _, !IO),
            receive(Greetings, any, after(20000), R, !IO),
            io.write_string("c: " ++ greeting_text(R) ++ "\n", !IO),
            io.flush_output(!IO)
        else
            io.write_string("c: " ++ error_text(Started) ++ "\n", !IO)
        )
    else if Args = ["errors"] then
        start_node(["false"], [name("quits")], Exits, !IO),
        io.write_string("exits: " ++ error_text(Exits) ++ "\n", !IO),
        start_node(["sh", "-c", "sleep 30"],
            [name("sleeper"), timeout(after(300))], Never, !IO),
        io.write_string("never connects: " ++ error_text(Never) ++ "\n", !IO)
    else if Args = ["gpu", Mask] then
        start_node([], [name("g"),
            environment("LIBOMPTARGET_AMDGPU_CU_MASK", Mask)], Started, !IO),
        ( if Started = ok(G) then
            new_mailbox(Numbers, !IO),
            spawn(at(G, gpu(0)), gpu_next(Numbers), Next, !IO),
            send(Next, 41, !IO),
            receive(Numbers, any, after(20000), R, !IO),
            io.write_string("g at gpu(0): " ++
                ( if R = message(N) then int_to_string(N) else "no answer" ) ++
                "\n", !IO),
            send(Next, 0, !IO)
        else
            io.write_string("g: " ++ error_text(Started) ++ "\n", !IO)
        )
    else if Args = ["gpu-leave", Mask] then
        start_node([], [name("g"),
            environment("LIBOMPTARGET_AMDGPU_CU_MASK", Mask)], Started, !IO),
        ( if Started = ok(G) then
            gpu_leave(G, !IO)
        else
            io.write_string("g: " ++ error_text(Started) ++ "\n", !IO)
        )
    else if Args = ["orphan" | GpuMask] then
        Options = ( if GpuMask = [Mask] then
            [name("orphan"), environment("LIBOMPTARGET_AMDGPU_CU_MASK", Mask)]
        else
            [name("orphan")] ),
        start_node([], Options, Started, !IO),
        ( if Started = ok(Node) then
            % On the GPU, a persistent kernel runs on the node as it is
            % killed.
            ( if GpuMask = [_] then
                new_mailbox(Numbers, !IO),
                spawn(at(Node, gpu(0)), gpu_next(Numbers), Next, !IO),
                send(Next, 1, !IO),
                receive(Numbers, any, after(20000), _, !IO)
            else
                true
            ),
            new_mailbox(Pids, !IO),
            spawn(at(Node, host), pid_teller(Pids), _, !IO),
            receive(Pids, any, after(20000), R, !IO),
            ( if R = message(Pid) then
                io.format("node pid %d\n", [i(Pid)], !IO)
            else
                io.write_string("no pid\n", !IO)
            ),
            io.flush_output(!IO),
            % Waits to be killed.
            new_mailbox(Never, !IO),
            receive(Never : mailbox(int), any, after(60000), _, !IO)
        else
            io.write_string("orphan: " ++ error_text(Started) ++ "\n", !IO)
        )
    else
        io.write_string("usage: start, third, command, errors, gpu MASK or " ++
            "gpu-leave MASK or orphan [MASK]\n", !IO),
        io.set_exit_status(1, !IO)
    ).

    % A GPU process of this node sends to Q, one of G's, which answers
    % Numbers; G is stopped, and once Q's monitor fires, the sender sends to
    % Q again, which no one answers.
:- pred gpu_leave(node::in, io::di, io::uo) is det.

gpu_leave(G, !IO) :-
    new_mailbox(Numbers, !IO),
    spawn(at(G, gpu(0)), gpu_next(Numbers), Q, !IO),
    new_mailbox(Sent, !IO),
    spawn(gpu(0), gpu_sender(Q, Sent), Sender, !IO),
    new_mailbox(Downs, !IO),
    monitor(Q, Downs, (func(D) = D), _, !IO),
    send(Sender, 41, !IO),
    receive(Numbers, any, after(20000), R1, !IO),
    io.write_string("before: " ++ number_text(R1) ++ "\n", !IO),
    receive(Sent, any, after(20000), S1, !IO),
    io.write_string("sent: " ++ number_text(S1) ++ "\n", !IO),
    stop_node(G, !IO),
    receive(Downs, any, after(20000), Down, !IO),
    io.write_string("q ended: " ++
        ( if Down = message(Info) then reason_text(reason(Info))
        else "no down" ) ++ "\n", !IO),
    send(Sender, 7, !IO),
    receive(Numbers, any, after(500), R2, !IO),
    io.write_string("after: " ++ number_text(R2) ++ "\n", !IO),
    receive(Sent, any, after(20000), S2, !IO),
    io.write_string("sent: " ++ number_text(S2) ++ "\n", !IO),
    send(Sender, 0, !IO).

:- func error_text(maybe_error(node)) = string.

error_text(ok(_)) = "started".
error_text(error(Error)) = Error.

:- pred start_two(io::di, io::uo) is det.

start_two(!IO) :-
    start_node([], [name("a"), environment("GREETING", "hello")], StartedA,
        !IO),
    start_node([], [name("b")], StartedB, !IO),
    ( if StartedA = ok(A), StartedB = ok(B) then
        new_mailbox(Greetings, !IO),
        spawn(at(A, host), greeter(Greetings), _, !IO),
        receive(Greetings, any, after(20000), RA, !IO),
        io.write_string("a: " ++ greeting_text(RA) ++ "\n", !IO),
        spawn(at(B, host), greeter(Greetings), GreeterB, !IO),
        receive(Greetings, any, after(20000), RB, !IO),
        io.write_string("b: " ++ greeting_text(RB) ++ "\n", !IO),
        new_mailbox(Downs, !IO),
        monitor(GreeterB, Downs, (func(D) = D), _, !IO),
        stop_node(B, !IO),
        receive(Downs, any, after(20000), Down, !IO),
        io.write_string("b stopped: " ++
            ( if Down = message(Info) then reason_text(reason(Info))
            else "no down" ) ++ "\n", !IO),
        node_rank(A, Rank, !IO),
        io.write_string("started nodes are not the job's: " ++
            ( if Rank = no then "no" else "yes" ) ++ "\n", !IO),
        io.write_string("main ends\n", !IO)
    else
        io.write_string("a: " ++ error_text(StartedA) ++ ", b: " ++
            error_text(StartedB) ++ "\n", !IO)
    ).

:- func number_text(received(int)) = string.

number_text(message(N)) = int_to_string(N).
number_text(timeout) = "no answer".

:- func greeting_text(received(greeting)) = string.

greeting_text(message(greeted(G))) = "greeted(" ++ G ++ ")".
greeting_text(timeout) = "no answer".
