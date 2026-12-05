% Another program for node 1 of process-job-spawn.m's job, of the same module
% name: its kind adder has another argument type, and it has no ranker.

:- module process_job_spawn.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module process.

:- process adder(string, mailbox(int)) receives int.

adder(_, _, _, !IO).

main(!IO).
