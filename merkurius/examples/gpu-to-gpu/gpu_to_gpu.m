% One GPU sends an array to another GPU, on another node, and gets an answer.
%
% Each round, GPU A sends an array of numbers. GPU B adds them up and sends the
% sum back. GPU A and GPU B are GPU processes: each runs on its node's GPU for
% as long as the demo does, and sends and receives with no host code of the
% program in between. Node A's main only starts them and checks the sums.
%
% It runs as a job of two nodes, which utils/merkrun starts: on one machine
% or, with merkrun's --hosts, on two. Run it with the Makefile in the
% directory above (README.md).

:- module gpu_to_gpu.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.

:- implementation.
:- import_module array, int, list, process, string.

:- type numbers == array(int).

    % What GPU A receives: GPU B's mailbox, first, then each round's sum.
:- type to_a
    --->    start(mailbox(numbers))
    ;       sum(int).

    % What GPU A tells node A's main after each round.
:- type report
    --->    round(int, int)
    ;       timed_out(int).

:- func rounds = int.
rounds = 3.

:- func array_size = int.
array_size = 1000.

    % The wait for any message, in milliseconds.
:- func wait = timeout.
wait = after(10000).

%---------------------------------------------------------------------------%
% Node A's main. Node B runs no code of its own: it spawns GPU B when node A
% asks it to.

main(!IO) :-
    io.command_line_arguments(Arguments, !IO),
    nodes(Nodes, !IO),
    ( if
        Nodes = [_, NodeB],
        ( Arguments = [], Place = gpu(0)
        ; Arguments = ["host"], Place = host
        )
    then
        say("spawning GPU A here and GPU B on node B", !IO),
        new_mailbox(Reports, !IO),
        spawn(Place, gpu_a(Reports), A, !IO),
        spawn(at(NodeB, Place), gpu_b(A), B, !IO),
        send(A, start(B), !IO),
        check_rounds(Reports, 1, !IO)
    else
        fail_with("run it as a job of two nodes: merkrun -n 2 gpu_to_gpu " ++
            "[host]", !IO)
    ).

    % Checks each round's sum as GPU A reports it.
:- pred check_rounds(mailbox(report)::in, int::in, io::di, io::uo) is det.
check_rounds(Reports, Round, !IO) :-
    ( if Round > rounds then
        say("every sum was right", !IO)
    else
        receive(Reports, any, after(30000), Got, !IO),
        ( if Got = message(round(Round, Sum)) then
            ( if Sum = array_size * Round then
                check_rounds(Reports, Round + 1, !IO)
            else
                fail_with(string.format("GPU A got the sum %d, expected %d",
                    [i(Sum), i(array_size * Round)]), !IO)
            )
        else if Got = message(timed_out(_)) then
            fail_with("GPU A waiting for the sum: nothing arrived in time",
                !IO)
        else
            fail_with("GPU A did not report", !IO)
        )
    ).

:- pred say(string::in, io::di, io::uo) is det.
say(Text, !IO) :-
    io.write_string("[node A] " ++ Text ++ "\n", !IO),
    io.flush_output(!IO).

:- pred fail_with(string::in, io::di, io::uo) is det.
fail_with(Text, !IO) :-
    io.write_string("error: " ++ Text ++ "\n", !IO),
    io.set_exit_status(1, !IO).

%---------------------------------------------------------------------------%
% How a message gets from one GPU to the other.
%
% The program only sees mailboxes: new_mailbox, send and receive, from
% library/process.m, the same on a GPU and on a CPU. A handle to a mailbox
% says which node, and which process there, it is for, so `send` needs no
% address and the runtime picks the route at a sender's first send to it.
%
% The host route, between any two nodes:
%
%   GPU A          send: a call to its host through LLVM's GPU RPC, in memory
%                  both can reach.
%   host A         The offload plugin's RPC server thread takes the call,
%                  copies the message from the GPU, and writes it to the
%                  node's TCP socket.
%   TCP            A plain socket between the two nodes.
%   host B         A reader thread decodes the message and copies it into
%                  GPU B's ring, where GPU B's receive finds it.
%
% The direct route, between two nodes on one machine, with MERK_GPU_PEER=1
% (docs/INPROGRESS.md, Direct sends between the nodes of one machine): the
% nodes share GPU memory by GPU IPC. GPU A copies the message into its send
% pool and writes its address into GPU B's queue, and GPU B pulls the copy
% from GPU A's pool, with no host on the way. The first send asks the hosts
% for the route, once for each sender and mailbox.

%---------------------------------------------------------------------------%
% What runs on the GPUs.

    % GPU A: waits for GPU B's mailbox; then, each round, makes an array,
    % sends it to GPU B, and waits for the sum.
:- process gpu_a(mailbox(report)) receives to_a on gpu.

gpu_a(Reports, Self, !IO) :-
    receive(Self, any, wait, Got, !IO),
    ( if Got = message(start(ToB)) then
        rounds_a(Reports, ToB, Self, 1, !IO)
    else
        true
    ).

:- pred rounds_a(mailbox(report)::in, mailbox(numbers)::in,
    mailbox(to_a)::in, int::in, io::di, io::uo) is det.
rounds_a(Reports, ToB, Self, Round, !IO) :-
    ( if Round > rounds then
        true
    else
        array.init(array_size, Round, Numbers),
        say_number("[GPU A] sending numbers, each", Round, !IO),
        send(ToB, Numbers, !IO),
        receive(Self, any, wait, Answer, !IO),
        ( if Answer = message(sum(Sum)) then
            say_number("[GPU A] got the sum", Sum, !IO),
            send(Reports, round(Round, Sum), !IO),
            rounds_a(Reports, ToB, Self, Round + 1, !IO)
        else
            send(Reports, timed_out(Round), !IO)
        )
    ).

    % GPU B: each round, waits for an array, adds it up, and sends the sum to
    % GPU A.
:- process gpu_b(mailbox(to_a)) receives numbers on gpu.

gpu_b(ToA, Self, !IO) :-
    rounds_b(ToA, Self, 1, !IO).

:- pred rounds_b(mailbox(to_a)::in, mailbox(numbers)::in, int::in,
    io::di, io::uo) is det.
rounds_b(ToA, Self, Round, !IO) :-
    ( if Round > rounds then
        true
    else
        receive(Self, any, wait, Got, !IO),
        ( if Got = message(Numbers) then
            say_number("[GPU B] got this many numbers:", array.size(Numbers),
                !IO),
            Sum = sum_of(Numbers),
            say_number("[GPU B] sending back their sum", Sum, !IO),
            send(ToA, sum(Sum), !IO),
            rounds_b(ToA, Self, Round + 1, !IO)
        else
            true
        )
    ).

    % Printed from the GPU, through its host.
:- pred say_number(string::in, int::in, io::di, io::uo) is det.
say_number(Text, Number, !IO) :-
    io.write_string(Text, !IO),
    io.write_string(" ", !IO),
    io.write_int(Number, !IO),
    io.nl(!IO).

    % Adds up an array with all of the GPU process's teams.
:- func sum_of(numbers) = int.
sum_of(Numbers) = Sum :-
    Last = array.size(Numbers) - 1,
    %$omp teams distribute parallel do reduction((+) : Sum)
    ( for(I, 0, Last), fromto(0, S0, S1, Sum) do
        S1 = S0 + Numbers ^ elem(I)
    ).
