#!/usr/bin/env escript
%% The baseline of spawn.m's closure and kind runs, in Erlang: COUNT
%% processes spawned from a fun with four integers and a pid captured,
%% each of which waits for a message, then tells the parent the sum.
%% Prints the µs a spawn and the µs a message to each and its end.
%%
%%   escript spawn.erl COUNT
%%
%% Run with the scheduler threads the Merkurius program has workers:
%% ERL_FLAGS="+S 48" for 48.
-mode(compile).

main([CountText]) ->
    Count = list_to_integer(CountText),
    Done = self(),
    T0 = erlang:monotonic_time(nanosecond),
    Pids = spawn_all(Count, Done, []),
    T1 = erlang:monotonic_time(nanosecond),
    [Pid ! 1 || Pid <- Pids],
    collect(Count),
    T2 = erlang:monotonic_time(nanosecond),
    io:format("erlang ~b: spawn ~.3f us each; message and end ~.3f us each~n",
              [Count, (T1 - T0) / 1000 / Count, (T2 - T1) / 1000 / Count]).

spawn_all(0, _, Pids) ->
    Pids;
spawn_all(N, Done, Pids) ->
    A = N, B = 1, C = 2, D = 3,
    Pid = spawn(fun() ->
                    receive M -> Done ! M + A + B + C + D end
                end),
    spawn_all(N - 1, Done, [Pid | Pids]).

collect(0) ->
    ok;
collect(N) ->
    receive _ -> collect(N - 1) end.
