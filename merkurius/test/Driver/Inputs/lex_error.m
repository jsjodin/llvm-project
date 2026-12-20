% A source with a lexer error before a process kind that runs on a GPU.
:- module lex_error.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module process.
x("\q").
:- process worker receives int on gpu.
worker(_, !IO).
main(!IO).
