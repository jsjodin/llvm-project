% Ping-pong latency between processes, from a GPU's target region and from
% the CPU (README.md). Each round, node 1 sends N and waits for N + 1. Its
% partner is node 2, another process over TCP, or an echo thread in node 1
% itself, which leaves TCP out. The rounds are timed on the host with
% clock_gettime, after warm-up rounds, so that a target region's time
% includes its launch, which an empty region measures.
%
% Usage, one process for each node:
%   pingpong partner                 node 2: listens, prints its port,
%                                    and answers until -1
%   pingpong partner-gpu             node 2, answering from a target region
%   pingpong cpu PORT ROUNDS         node 1's main, against node 2
%   pingpong gpu PORT ROUNDS         node 1's target region, against node 2
%   pingpong cpu-local ROUNDS        node 1's main, against its echo thread
%   pingpong cpu-process ROUNDS      node 1's main, against a process of its own
%   pingpong gpu-process ROUNDS      node 1's main, against a process's target
%                                    region on the GPU
%   pingpong gpu-local ROUNDS        node 1's target region, against its
%                                    echo thread
%   pingpong partner-processes PLACE node 2: a process at PLACE, host or
%                                    gpu, answers until it is told done
%   pingpong processes PLACE PORT ROUNDS
%                                    node 1: a process at PLACE, against
%                                    node 2's process

:- module pingpong.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module int, list, maybe, process, string.

:- func warm_up = int.
warm_up = 100.

main(!IO) :-
    io.command_line_arguments(Arguments, !IO),
    ( if Arguments = ["partner"] then
        partner("cpu", !IO)
    else if Arguments = ["partner-gpu"] then
        partner("gpu", !IO)
    else if
        Arguments = [Where, Port, RoundsString],
        ( Where = "cpu" ; Where = "gpu" ),
        string.to_int(RoundsString, Rounds)
    then
        remote(Where, Port, Rounds, !IO)
    else if
        Arguments = [Where, RoundsString],
        ( Where = "cpu-local" ; Where = "gpu-local" ),
        string.to_int(RoundsString, Rounds)
    then
        local(Where, Rounds, !IO)
    else if
        Arguments = [Where, RoundsString],
        ( Where = "cpu-process" ; Where = "gpu-process" ),
        string.to_int(RoundsString, Rounds)
    then
        with_process(Where, Rounds, !IO)
    else if
        Arguments = ["partner-processes", Where],
        place_of(Where, Place)
    then
        partner_processes(Place, !IO)
    else if
        Arguments = ["processes", Where, Port, RoundsString],
        place_of(Where, Place),
        string.to_int(RoundsString, Rounds)
    then
        processes(Where, Place, Port, Rounds, !IO)
    else
        io.write_string("usage: partner | cpu PORT ROUNDS | gpu PORT ROUNDS" ++
            " | cpu-local ROUNDS | gpu-local ROUNDS" ++
            " | cpu-process ROUNDS | gpu-process ROUNDS" ++
            " | partner-processes host|gpu" ++
            " | processes host|gpu PORT ROUNDS\n", !IO),
        io.set_exit_status(2, !IO)
    ).

%---------------------------------------------------------------------------%
% Node 2.

:- pred partner(string::in, io::di, io::uo) is det.
partner(Where, !IO) :-
    new_mailbox(Partner : mailbox(int), !IO),
    new_mailbox(Hello : mailbox(mailbox(int)), !IO),
    register("partner", Partner, _, !IO),
    register("hello", Hello, _, !IO),
    listen("127.0.0.1:0", Listening, !IO),
    (
        Listening = ok(Port),
        io.write_string("listening " ++ int_to_string(Port) ++ "\n", !IO),
        io.flush_output(!IO),
        receive(Hello, any, infinity, GotNode1, !IO),
        (
            GotNode1 = message(Node1),
            ( if Where = "gpu" then
                answer_on_gpu(Partner, Node1, !IO)
            else
                answer(Partner, Node1, !IO)
            )
        ;
            GotNode1 = timeout
        )
    ;
        Listening = error(Error),
        io.write_string("listen: " ++ Error ++ "\n", !IO),
        io.set_exit_status(1, !IO)
    ).

:- pred answer_on_gpu(mailbox(int)::in, mailbox(int)::in, io::di, io::uo)
    is det.
answer_on_gpu(Partner, Node1, !IO) :-
    %$omp target
    answer(Partner, Node1, !IO).

    % Answers each N with N + 1 until -1, or 20 seconds without a message.
:- pred answer(mailbox(int)::in, mailbox(int)::in, io::di, io::uo) is det.
answer(Partner, Node1, !IO) :-
    receive(Partner, any, after(20000), Got, !IO),
    ( if Got = message(N), N >= 0 then
        send(Node1, N + 1, !IO),
        answer(Partner, Node1, !IO)
    else
        true
    ).

%---------------------------------------------------------------------------%
% Node 1.

:- pred remote(string::in, string::in, int::in, io::di, io::uo) is det.
remote(Where, Port, Rounds, !IO) :-
    connect("127.0.0.1:" ++ Port, Connected, !IO),
    (
        Connected = ok(Node),
        lookup(Node, "partner", after(10000), FoundPartner, !IO),
        lookup(Node, "hello", after(10000), FoundHello, !IO),
        ( if
            FoundPartner = ok(Partner),
            FoundHello = ok(Hello)
        then
            new_mailbox(Mine : mailbox(int), !IO),
            send(Hello, Mine, !IO),
            measure(Where, Partner, Mine, Rounds, !IO),
            send(Partner, -1, !IO)
        else
            io.write_string("lookups failed\n", !IO),
            io.set_exit_status(1, !IO)
        )
    ;
        Connected = error(Error),
        io.write_string("connect: " ++ Error ++ "\n", !IO),
        io.set_exit_status(1, !IO)
    ).

:- pred local(string::in, int::in, io::di, io::uo) is det.
local(Where, Rounds, !IO) :-
    new_mailbox(Echo : mailbox(int), !IO),
    new_mailbox(Mine : mailbox(int), !IO),
    start_echo(Echo, Mine, !IO),
    measure(Where, Echo, Mine, Rounds, !IO),
    send(Echo, -1, !IO),
    join_echo(!IO).

    % main against a process of its own node, whose answers come from the
    % CPU or from a target region on the GPU.
:- pred with_process(string::in, int::in, io::di, io::uo) is det.
with_process(Where, Rounds, !IO) :-
    new_mailbox(Mine : mailbox(int), !IO),
    ( if Where = "gpu-process" then
        spawn(echo_on_gpu(Mine), Echo, !IO)
    else
        spawn(echo_process(Mine), Echo, !IO)
    ),
    measure(Where, Echo, Mine, Rounds, !IO),
    send(Echo, -1, !IO).

:- pred echo_on_gpu(mailbox(int)::in, mailbox(int)::in, io::di, io::uo)
    is det.
echo_on_gpu(Mine, Echo, !IO) :-
    %$omp target
    echo_process(Mine, Echo, !IO).

    % Answers N with N + 1 until it gets a negative number.
:- pred echo_process(mailbox(int)::in, mailbox(int)::in, io::di, io::uo)
    is det.
echo_process(Mine, Echo, !IO) :-
    receive(Echo, any, after(10000), Got, !IO),
    (
        Got = message(N),
        ( if N < 0 then
            true
        else
            send(Mine, N + 1, !IO),
            echo_process(Mine, Echo, !IO)
        )
    ;
        Got = timeout
    ).

    % Warms up, then times the rounds, from main or from a target region.
:- pred measure(string::in, mailbox(int)::in, mailbox(int)::in, int::in,
    io::di, io::uo) is det.
measure(Where, Partner, Mine, Rounds, !IO) :-
    ( if ( Where = "gpu" ; Where = "gpu-local" ) then
        on_gpu(Partner, Mine, 0, warm_up, _, !IO),
        empty_region(!IO),
        now(Empty0, !IO),
        empty_region(!IO),
        now(Empty1, !IO),
        now(T0, !IO),
        on_gpu(Partner, Mine, 2 * warm_up, Rounds, InOrder, !IO),
        now(T1, !IO),
        report(Where, Rounds, InOrder, T1 - T0, !IO),
        report_launch(Empty1 - Empty0, !IO)
    else
        exchange(Partner, Mine, 0, warm_up, 0, _, !IO),
        now(T0, !IO),
        exchange(Partner, Mine, 2 * warm_up, Rounds, 0, InOrder, !IO),
        now(T1, !IO),
        report(Where, Rounds, InOrder, T1 - T0, !IO)
    ).

:- pred on_gpu(mailbox(int)::in, mailbox(int)::in, int::in, int::in,
    int::out, io::di, io::uo) is det.
on_gpu(Partner, Mine, First, Rounds, InOrder, !IO) :-
    %$omp target
    exchange(Partner, Mine, First, Rounds, 0, InOrder, !IO).

:- pred empty_region(io::di, io::uo) is det.
empty_region(!IO) :-
    One = 1,
    %$omp target
    Two = One + 1,
    ( if Two = 2 then true else io.write_string("", !IO) ).

    % Rounds rounds from N: sends N, expects N + 1, then sends N + 2.
:- pred exchange(mailbox(int)::in, mailbox(int)::in, int::in, int::in,
    int::in, int::out, io::di, io::uo) is det.
exchange(Partner, Mine, N, Rounds, !InOrder, !IO) :-
    ( if Rounds =< 0 then
        true
    else
        send(Partner, N, !IO),
        receive(Mine, any, after(10000), Got, !IO),
        (
            Got = message(M),
            ( if M = N + 1 then
                !:InOrder = !.InOrder + 1
            else
                true
            ),
            exchange(Partner, Mine, M + 1, Rounds - 1, !InOrder, !IO)
        ;
            Got = timeout
        )
    ).

%---------------------------------------------------------------------------%
% A process on each node: node 2's echo and node 1's pinger, each at the
% host or on its node's GPU. Only a mailbox's owner receives from it, and
% a process cannot be spawned on another node yet, so each ping carries
% the pinger's mailbox, as Erlang's {self(), N} does; the answers are
% ints. A ping is a flat record, which a GPU process sends as a copy, and
% an answer one word.

:- type ping
    --->    ping(int, mailbox(int))
    ;       done.

:- pred place_of(string::in, place::out) is semidet.
place_of("host", host).
place_of("gpu", gpu(0)).

    % Answers each ping(N, Back) with N + 1 until done, or 20 seconds
    % without a message, then tells Ended.
:- process echo_kind(mailbox(int)) receives ping on gpu.

echo_kind(Ended, Self, !IO) :-
    receive(Self, any, after(20000), Got, !IO),
    ( if Got = message(ping(N, Back)) then
        send(Back, N + 1, !IO),
        echo_kind(Ended, Self, !IO)
    else
        send(Ended, 0, !IO)
    ).

:- type pinger_report
    --->    warmed
    ;       finished(int).

    % warm_up rounds, then tells Report, then Rounds rounds, then tells
    % Report how many came back in order, and ends the echo.
:- process pinger_kind(mailbox(ping), int, mailbox(pinger_report))
    receives int on gpu.

pinger_kind(Echo, Rounds, Report, Self, !IO) :-
    ping_rounds(Echo, Self, 0, warm_up, 0, _, !IO),
    send(Report, warmed, !IO),
    ping_rounds(Echo, Self, 2 * warm_up, Rounds, 0, InOrder, !IO),
    send(Report, finished(InOrder), !IO),
    send(Echo, done, !IO).

    % As exchange, with the pinger's mailbox in each ping.
:- pred ping_rounds(mailbox(ping)::in, mailbox(int)::in, int::in, int::in,
    int::in, int::out, io::di, io::uo) is det.
ping_rounds(Echo, Self, N, Rounds, !InOrder, !IO) :-
    ( if Rounds =< 0 then
        true
    else
        send(Echo, ping(N, Self), !IO),
        receive(Self, any, after(10000), Got, !IO),
        (
            Got = message(M),
            ( if M = N + 1 then
                !:InOrder = !.InOrder + 1
            else
                true
            ),
            ping_rounds(Echo, Self, M + 1, Rounds - 1, !InOrder, !IO)
        ;
            Got = timeout
        )
    ).

    % Node 2: registers the echo, listens, and waits for it to end.
:- pred partner_processes(place::in, io::di, io::uo) is det.
partner_processes(Place, !IO) :-
    new_mailbox(Ended, !IO),
    spawn(Place, echo_kind(Ended), Echo, !IO),
    register("echo", Echo, _, !IO),
    listen("127.0.0.1:0", Listening, !IO),
    (
        Listening = ok(Port),
        io.write_string("listening " ++ int_to_string(Port) ++ "\n", !IO),
        io.flush_output(!IO),
        receive(Ended, any, infinity, _, !IO)
    ;
        Listening = error(Error),
        io.write_string("listen: " ++ Error ++ "\n", !IO),
        io.set_exit_status(1, !IO)
    ).

    % Node 1: the pinger's rounds are timed on the host, from its report
    % after the warm-up to its last, each a one-way trip to the host, so
    % that the time holds Rounds rounds and one such trip.
:- pred processes(string::in, place::in, string::in, int::in,
    io::di, io::uo) is det.
processes(Where, Place, Port, Rounds, !IO) :-
    connect("127.0.0.1:" ++ Port, Connected, !IO),
    (
        Connected = ok(Node),
        lookup(Node, "echo", after(10000), Found, !IO),
        (
            Found = ok(Echo),
            new_mailbox(Reports, !IO),
            spawn(Place, pinger_kind(Echo, Rounds, Reports), _, !IO),
            receive(Reports, any, after(60000), Warmed, !IO),
            now(T0, !IO),
            receive(Reports, any, after(600000), Finished, !IO),
            now(T1, !IO),
            ( if
                Warmed = message(warmed),
                Finished = message(finished(InOrder))
            then
                report(Where ++ "-processes", Rounds, InOrder, T1 - T0, !IO)
            else
                io.write_string("the pinger did not report\n", !IO),
                io.set_exit_status(1, !IO)
            )
        ;
            Found = error(Error),
            io.write_string("lookup: " ++ Error ++ "\n", !IO),
            io.set_exit_status(1, !IO)
        )
    ;
        Connected = error(Error),
        io.write_string("connect: " ++ Error ++ "\n", !IO),
        io.set_exit_status(1, !IO)
    ).

%---------------------------------------------------------------------------%
% What C does for the program: the clock, printing, and the echo thread.

:- pragma foreign_decl("C", local, "
#include <pthread.h>
#include <stdio.h>
#include <time.h>

extern MR_Integer merk_mailbox_wait(MR_Integer, MR_Integer, MR_Integer,
    MR_Integer, MR_Integer, MR_Integer position, MR_Integer deadline);
extern MR_Word merk_mailbox_message(MR_Integer, MR_Integer, MR_Integer,
    MR_Integer, MR_Integer, MR_Integer position);
extern void merk_mailbox_remove(MR_Integer, MR_Integer, MR_Integer,
    MR_Integer, MR_Integer, MR_Integer position);
extern void merk_mailbox_send(MR_Integer, MR_Integer, MR_Integer,
    MR_Integer, MR_Integer, MR_Word type_info, MR_Word message);

/* A mailbox handle is a cell of five words (library/process.m). The thread
   keeps copies of them: the cell is on the collector's heap, where nothing
   the thread holds is a root, so a collection may move or free it. */
typedef struct {
    MR_Word in[5], out[5];
    MR_Word type_info;
} echo_args;

static pthread_t echo_thread;
static echo_args echo;

/* Answers each N with N + 1 until -1, as node 2 does. */
static void *run_echo(void *raw)
{
    echo_args *e = raw;
    const MR_Word *i = e->in, *o = e->out;
    for (;;) {
        if (merk_mailbox_wait(i[0], i[1], i[2], i[3], i[4], 0, -1) <= 0) {
            break;
        }
        MR_Integer n = (MR_Integer)
            merk_mailbox_message(i[0], i[1], i[2], i[3], i[4], 0);
        merk_mailbox_remove(i[0], i[1], i[2], i[3], i[4], 0);
        if (n < 0) {
            break;
        }
        merk_mailbox_send(o[0], o[1], o[2], o[3], o[4], e->type_info,
            (MR_Word) (n + 1));
    }
    return NULL;
}
").

:- pred now(int::out, io::di, io::uo) is det.
:- pragma foreign_proc("C",
    now(Nanoseconds::out, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    Nanoseconds = (MR_Integer) ts.tv_sec * 1000000000 + ts.tv_nsec;
").

:- pred report(string::in, int::in, int::in, int::in, io::di, io::uo) is det.
:- pragma foreign_proc("C",
    report(Where::in, Rounds::in, InOrder::in, Nanoseconds::in,
        _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure],
"
    printf(\"%-10s %8ld rounds, %8ld in order, %10.2f us a round\\n\",
        Where, (long) Rounds, (long) InOrder,
        Rounds > 0 ? Nanoseconds / 1000.0 / Rounds : 0.0);
    fflush(stdout);
").

:- pred report_launch(int::in, io::di, io::uo) is det.
:- pragma foreign_proc("C",
    report_launch(Nanoseconds::in, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure],
"
    printf(\"%-10s %10.2f us\\n\", \"launch\", Nanoseconds / 1000.0);
    fflush(stdout);
").

    % Starts the echo thread, which answers In's messages to Out. T is int;
    % the predicate is polymorphic for T's type_info.
:- pred start_echo(mailbox(T)::in, mailbox(T)::in, io::di, io::uo) is det.
:- pragma foreign_proc("C",
    start_echo(In::in, Out::in, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure],
"
    for (int k = 0; k < 5; k++) {
        echo.in[k] = ((MR_Word *) In)[k];
        echo.out[k] = ((MR_Word *) Out)[k];
    }
    echo.type_info = TypeInfo_for_T;
    pthread_create(&echo_thread, NULL, run_echo, &echo);
").

:- pred join_echo(io::di, io::uo) is det.
:- pragma foreign_proc("C",
    join_echo(_IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure],
"
    pthread_join(echo_thread, NULL);
").
