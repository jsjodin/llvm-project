% process.sleep: a process that sleeps at least the time asked, by its own
% clock, and keeps the message that came meanwhile, which a receive after
% the sleep takes; a sleep of 0, which returns at once; main's sleep on the
% host; and a negative time, a software error. With host the sleeper runs
% at the host; process-sleep-gpu.test runs it on the GPU. mmc cannot be the
% oracle, as it has no process module.
%
% RUN: merkc -O0 -fprocess-declarations %s -o %t0
% RUN: %t0 host | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -O2 -fprocess-declarations %s -o %t2
% RUN: %t2 host | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: not %t2 negative 2>&1 | FileCheck %s --check-prefix=NEGATIVE
%
% OUTPUT:the sleeper slept at least 20 ms: yes
% OUTPUT-NEXT:the message sent meanwhile is still there: yes
% OUTPUT-NEXT:main slept at least 30 ms: yes
% OUTPUT-NOT:{{.}}
%
% NEGATIVE:Software Error: process.sleep: the time to sleep is negative

:- module process_sleep.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module int, list, process, string, time.

:- type report ---> slept(int, int).

    % Sleeps 20 ms, then 0, then receives the message that main sent as it
    % started: the sleeps leave it in the mailbox.
:- process sleeper(mailbox(report)) receives int on gpu.
sleeper(Report, Self, !IO) :-
    monotonic_nanoseconds(Start, !IO),
    sleep(20, !IO),
    monotonic_nanoseconds(End, !IO),
    sleep(0, !IO),
    receive(Self, any, after(20000), R, !IO),
    Kept = ( if R = message(7) then 1 else 0 ),
    send(Report, slept((End - Start) / 1000000, Kept), !IO).

main(!IO) :-
    io.command_line_arguments(Args, !IO),
    ( if Args = ["negative"] then
        sleep(-1, !IO)
    else
        Place = ( if Args = ["gpu"] then gpu(0) else host ),
        new_mailbox(Reports, !IO),
        spawn(Place, sleeper(Reports), Sleeper, !IO),
        send(Sleeper, 7, !IO),
        receive(Reports, any, after(60000), R, !IO),
        ( if R = message(slept(Ms, Kept)) then
            io.format("the sleeper slept at least 20 ms: %s\n",
                [s(if Ms >= 20 then "yes" else "no")], !IO),
            io.format("the message sent meanwhile is still there: %s\n",
                [s(if Kept = 1 then "yes" else "no")], !IO)
        else
            io.write_string("no report from the sleeper\n", !IO)
        ),
        monotonic_nanoseconds(Start, !IO),
        sleep(30, !IO),
        monotonic_nanoseconds(End, !IO),
        io.format("main slept at least 30 ms: %s\n",
            [s(if (End - Start) / 1000000 >= 30 then "yes" else "no")], !IO)
    ).
