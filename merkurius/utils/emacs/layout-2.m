:- module layout_2.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module int, list, process, string.

:- type ping_t
  --->  ping(mailbox(pong_t))
  ;     finished.

:- process pong receives ping_t.

pong(Self, !IO) :-
  receive [io(!IO)] (
    select(Self, finished) ->
      true
  ;
    select(Self, ping(PingMB)) ->
      io.write_string("Received ping\n", !IO),
      send(PingMB, pong, !IO),
      pong(Self, !IO)
  ).

main(!IO) :-
  L = [5, 4, 3, 4, 5],
  ( if palindrome(L) then
    io.write_string("yes\n", !IO)
  else if L = [] then
    io.write_string("empty\n", !IO)
  else
    io.write_string("no\n", !IO),
    io.nl(!IO)
  ),
  ( X = a
  ; X = b
  ),
  ( for(I, 0, 5), fromto(0, S0, S1, Sum) do
    S1 = S0 + I
  ),
  io.format("%d %s\n",
    [i(Sum), s("x")], !IO),
  io.nl(!IO).
