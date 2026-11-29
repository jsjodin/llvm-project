%% Writes Erlang terms as Merkurius' io.write writes the Mercury terms they
%% stand for, for the Erlang translations of the processes tests: a number
%% as itself, an atom as a constant, a tuple {f, A, B} as f(A, B),
%% {tuple, A, B} as {A, B}, a list as [A, B], a binary as a string in
%% double quotes, a pair {'-', A, B} as A - B, and {suffixed, N, "i32"} as
%% a sized integer, 5i32. A float is written as a float of the type that
%% FLOAT_TYPE names, float unless the translation defines it before it
%% includes this, as a template's translation does, -define(FLOAT_TYPE,
%% @T@): a float32 as the oracle's stand-in writes it, float32_value(X),
%% which oracle.py writes as merkc's programs do, and a float16 or a
%% bfloat16 likewise. ?R(X) rounds X to the type, for each operation of a
%% sized float's translation.

-ifndef(FLOAT_TYPE).
-define(FLOAT_TYPE, float).
-endif.
-define(R(X), round_float(?FLOAT_TYPE, X)).
-compile({nowarn_unused_function, [round_float/2, round16/3, even_round/1]}).

mercury_write_line(T) ->
    mercury_write(T),
    io:format("~n").

mercury_write(T) ->
    io:format("~s", [mercury_string(T)]).

mercury_string(T) when is_integer(T) ->
    integer_to_list(T);
mercury_string(T) when is_float(T) ->
    float_string(?FLOAT_TYPE, T);
mercury_string(T) when is_atom(T) ->
    atom_to_list(T);
mercury_string(<<>>) ->
    "\"\"";
mercury_string(T) when is_binary(T) ->
    io_lib:format("~p", [binary_to_list(T)]);
mercury_string(L) when is_list(L) ->
    ["[", mercury_arguments(L), "]"];
mercury_string({suffixed, N, Suffix}) ->
    [integer_to_list(N), Suffix];
mercury_string({'-', A, B}) ->
    [mercury_string(A), " - ", mercury_string(B)];
mercury_string(T) when is_tuple(T), element(1, T) =:= tuple ->
    ["{", mercury_arguments(tl(tuple_to_list(T))), "}"];
mercury_string(T) when is_tuple(T) ->
    [F | Args] = tuple_to_list(T),
    [atom_to_list(F), "(", mercury_arguments(Args), ")"].

mercury_arguments(Args) ->
    lists:join(", ", [mercury_string(A) || A <- Args]).

float_string(float, T) ->
    io_lib:format("~w", [T]);
float_string(Type, T) ->
    io_lib:format("~w_value(~w)", [Type, T]).

round_float(float, X) ->
    X;
round_float(float32, X) ->
    <<Y:32/float>> = <<X:32/float>>,
    Y;
round_float(float16, X) ->
    round16(5, 10, X);
round_float(bfloat16, X) ->
    round16(8, 7, X).

%% X rounded to the 16-bit format of E exponent and F fraction bits, to
%% the nearest, ties to even, as runtime/float16.h's Round16: scaled by a
%% power of two, which is exact, so that the quantum of X's binade, or of
%% the subnormals below the least normal, is 1. Erlang has no infinity, so
%% a value beyond the greatest is an error.
round16(_, _, X) when X == 0 ->
    X;
round16(E, F, X) ->
    Bias = (1 bsl (E - 1)) - 1,
    A = abs(X),
    <<_:1, Exponent:11, _:52>> = <<A:64/float>>,
    Unbiased = max(Exponent - 1023, 1 - Bias),
    Units = even_round(A * math:pow(2, F - Unbiased)),
    Y = Units * math:pow(2, Unbiased - F),
    true = Y =< ((1 bsl (F + 1)) - 1) * math:pow(2, Bias - F),
    if X < 0 -> -Y; true -> Y end.

even_round(S) ->
    T = trunc(S),
    case S - T of
        Half when Half > 0.5 -> T + 1;
        Half when Half < 0.5 -> T;
        _ -> T + (T band 1)
    end.
