% life-process.m with cells of one byte, uint8, as life.c's -DCELL=uint8_t has
% them (runtime/array.h), to show what Merkurius's 8-byte cells cost a GPU
% process. Otherwise the same: life.m's Game of Life run by a GPU process
% across its worker teams, each kernel a do loop under %$omp teams distribute
% parallel do (docs/INPROGRESS.md, GPU processes that run loops), rather than a
% target region each: the first program of the demo of a stencil whose active
% region moves that a process runs, dense, before its tiles do. The process
% makes the two grids in its arena, times each step on the device, counts the
% live cells across the teams, and sends the times and the count to the host,
% which prints them as life.m does.
%
% Built with -fprocess-declarations and --offload-arch, and -fopenmp for the
% loops to run across the teams; without -fopenmp the process runs them on
% its own lane. See README.md.
%
% LIFE_SIZE and LIFE_STEPS in the environment set the grid's side and the
% number of steps, 4096 and 100 by default; the device's arenas must hold
% the two grids (MERK_DEVICE_ARENA_BYTES).

:- module life_process8.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module array, float, int, process, uint8.
:- import_module maybe.
:- import_module string.
:- import_module time.
:- import_module list.

    % The live cells and the sum of their indices, from the process.
:- type outcome
    --->    outcome(int, int).

main(!IO) :-
    setting("LIFE_SIZE", 4096, N, !IO),
    setting("LIFE_STEPS", 100, Steps, !IO),
    ( if N < 1 then
        usage(!IO)
    else if Steps < 2 then
        usage(!IO)
    else
        header(N, Steps, !IO),
        new_mailbox(TimesBox, !IO),
        new_mailbox(OutcomeBox, !IO),
        spawn(gpu(0), life(TimesBox, OutcomeBox, N, Steps), _, !IO),
        receive(TimesBox, any, after(600000), R1, !IO),
        receive(OutcomeBox, any, after(600000), R2, !IO),
        ( if
            R1 = message(T),
            R2 = message(outcome(Population, Checksum))
        then
            results(N, Steps, T, Population, Checksum, !IO)
        else
            io.write_string("The GPU process did not answer.\n", !IO),
            io.set_exit_status(1, !IO)
        )
    ).

:- pred usage(io::di, io::uo) is det.
usage(!IO) :-
    io.write_string("LIFE_SIZE must be at least 1 and LIFE_STEPS at least 2.\n",
        !IO),
    io.set_exit_status(1, !IO).

%---------------------------------------------------------------------------%
% The process.

    % Runs Steps steps of a grid of N by N cells and sends the host each
    % step's time, then the live cells and their checksum, each to its
    % mailbox, as an array is a whole message.
:- process life(mailbox(array(float)), mailbox(outcome), int, int)
    receives int on gpu.

life(TimesBox, OutcomeBox, N, Steps, _Self, !IO) :-
    W = N + 2,
    array.init(W * W, 0u8, A0),
    init(N, A0, A),
    array.init(W * W, 0u8, B),
    array.init(Steps, 0.0, T0),
    run(0, Steps, N, A, B, Final, T0, T, !IO),
    count(N, Final, Population, Checksum),
    send(TimesBox, T, !IO),
    send(OutcomeBox, outcome(Population, Checksum), !IO).

    % Whether the cell of index K, counting the grid's cells by rows from 0,
    % starts alive: about 30% do, by a multiplicative hash of K, as in
    % life.m.
    %
:- func alive(int) = uint8.
alive(K) = V :-
    H = (K * 2654435761) /\ 4294967295,
    ( if unchecked_rem(H >> 16, 100) < 30 then V = 1u8 else V = 0u8 ).

:- pred init(int::in, array(uint8)::array_di, array(uint8)::array_uo) is det.
init(N, !A) :-
    W = N + 2,
    %$omp teams distribute parallel do
    ( for(K, 0, N * N - 1) do
        C = (unchecked_quotient(K, N) + 1) * W + unchecked_rem(K, N) + 1,
        !A ^ unsafe_elem(C) := alive(K)
    ).

    % One step: B's cells from A's.
    %
:- pred step(int::in, array(uint8)::array_ui,
    array(uint8)::array_di, array(uint8)::array_uo) is det.
step(N, A, !B) :-
    W = N + 2,
    %$omp teams distribute parallel do
    ( for(K, 0, N * N - 1) do
        C = (unchecked_quotient(K, N) + 1) * W + unchecked_rem(K, N) + 1,
        Count =
            A ^ unsafe_elem(C - W - 1) + A ^ unsafe_elem(C - W) +
            A ^ unsafe_elem(C - W + 1) + A ^ unsafe_elem(C - 1) +
            A ^ unsafe_elem(C + 1) + A ^ unsafe_elem(C + W - 1) +
            A ^ unsafe_elem(C + W) + A ^ unsafe_elem(C + W + 1),
        ( if Count = 3u8 then
            V = 1u8
        else if Count = 2u8 then
            V = A ^ unsafe_elem(C)
        else
            V = 0u8
        ),
        !B ^ unsafe_elem(C) := V
    ).

    % Steps from S to Steps, from Cur into Next, which swap after each,
    % timing each step by the device's clock into T. Final is the grid
    % after the last.
    %
:- pred run(int::in, int::in, int::in,
    array(uint8)::array_di, array(uint8)::array_di, array(uint8)::array_uo,
    array(float)::array_di, array(float)::array_uo, io::di, io::uo) is det.
run(S, Steps, N, Cur, Next0, Final, !T, !IO) :-
    ( if S >= Steps then
        Final = Cur
    else
        now(T0, !IO),
        step(N, Cur, Next0, Next),
        now(T1, !IO),
        !T ^ elem(S) := T1 - T0,
        run(S + 1, Steps, N, Next, Cur, Final, !T, !IO)
    ).

    % The live cells, and the sum of their indices, counting the grid's
    % cells by rows from 0, which says where they are: two reductions,
    % across the teams.
    %
:- pred count(int::in, array(uint8)::array_ui, int::out, int::out) is det.
count(N, A, Population, Checksum) :-
    W = N + 2,
    %$omp teams distribute parallel do reduction((+) : Population, Checksum)
    ( for(K, 0, N * N - 1),
        fromto(0, P0, P1, Population), fromto(0, S0, S1, Checksum) do
        C = (unchecked_quotient(K, N) + 1) * W + unchecked_rem(K, N) + 1,
        V = uint8.to_int(A ^ unsafe_elem(C)),
        P1 = P0 + V,
        S1 = S0 + V * K
    ).

%---------------------------------------------------------------------------%
% The host's output, as life.m's.

    % The time of each step but the first, which includes the process's
    % first loop across its teams, as min, max and average, and cells
    % updated a second from the fastest.
    %
:- pred results(int::in, int::in, array(float)::in, int::in, int::in,
    io::di, io::uo) is det.
results(N, Steps, T, Population, Checksum, !IO) :-
    ( for(S, 1, Steps - 1),
        fromto(T ^ elem(1), Min0, Min1, Min),
        fromto(T ^ elem(1), Max0, Max1, Max),
        fromto(0.0, Sum0, Sum1, Sum) do
        Min1 = float.min(Min0, T ^ elem(S)),
        Max1 = float.max(Max0, T ^ elem(S)),
        Sum1 = Sum0 + T ^ elem(S)
    ),
    Average = Sum / float(Steps - 1),
    Rate = float(N) * float(N) / Min * 1.0e-9,
    write_results(Population, Checksum, Rate, Min, Max, Average, !IO).

%---------------------------------------------------------------------------%
% The clock, the environment and the output.


:- pred now(float::out, io::di, io::uo) is det.
now(T, !IO) :-
    time.monotonic_nanoseconds(Nanoseconds, !IO),
    T = 1.0e-9 * float(Nanoseconds).

% The environment variable's value, if it is set, and otherwise Default.
:- pred setting(string::in, int::in, int::out, io::di, io::uo) is det.
setting(Name, Default, Value, !IO) :-
    io.get_environment_var(Name, MaybeText, !IO),
    ( if MaybeText = yes(Text), string.to_int(Text, Int) then
        Value = Int
    else
        Value = Default
    ).

% Exits with status 1, since io.set_exit_status is not implemented yet.

:- pred header(int::in, int::in, io::di, io::uo) is det.
header(N, Steps, !IO) :-
    io.write_string("Game of Life, Merkurius, GPU process, uint8\n", !IO),
    io.format("Grid: %d x %d cells, 1 byte a cell\n", [i(N), i(N)], !IO),
    io.format("Steps: %d\n", [i(Steps)], !IO).

:- pred write_results(int::in, int::in, float::in, float::in, float::in,
    float::in, io::di, io::uo) is det.
write_results(Population, Checksum, Rate, Min, Max, Average, !IO) :-
    io.format("Population: %d\n", [i(Population)], !IO),
    io.format("Checksum: %d\n", [i(Checksum)], !IO),
    io.format("%-14s%-12s%-12s%-12s\n",
        [s("Gcells/sec"), s("Min (sec)"), s("Max"), s("Average")], !IO),
    io.format("%-14.3f%-12.6f%-12.6f%-12.6f\n",
        [f(Rate), f(Min), f(Max), f(Average)], !IO).
