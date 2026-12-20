% A module whose implementation has a loop, an extension of the language.
:- module uses_loops.
:- interface.
:- import_module int.
:- func sum(int) = int.
:- implementation.
sum(N) = S :- ( for(I, 1, N), fromto(0, S0, S1, S) do S1 = S0 + I ).
