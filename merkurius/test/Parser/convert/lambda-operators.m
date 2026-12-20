% The extensions' operators are read in every clause, a lambda's body
% included, though the clause has no ':-' of its own outside the lambda, as
% a function clause that returns a closure for spawn does. In declarations
% they are not operators (CodeGen/extension-names.m).
%
% RUN: merkc -fc1 -fdebug-dump-parse-tree-no-sema %s 2>&1 \
% RUN:   | FileCheck %s --implicit-check-not=error:

:- module lambda_operators.
:- interface.
:- import_module io, process.
:- func summer(int) = (pred(int)).
:- mode summer(in) = out(pred(out) is det).
:- func listener(mailbox(int)) = (pred(io, io)).
:- mode listener(in) = out(pred(di, uo) is det).
:- pred holds(pred(int)::out(pred(out) is det)) is det.
:- implementation.
:- import_module int.

summer(N) = (pred(X::out) is det :-
    ( for(I, 1, N), fromto(0, A0, A1, X) do A1 = A0 + I )).
% CHECK: FactOrRule
% CHECK: body: LoopGoal

listener(M) = (pred(!.IO::di, !:IO::uo) is det :-
    receive [io(!IO)] ( select(M, _) -> true )).
% CHECK: FactOrRule
% CHECK: body: ReceiveGoal

holds(pred(X::out) is det :- ( for(I, 1, 3), fromto(0, A0, A1, X) do A1 = A0 + I )).
% CHECK: FactOrRule
% CHECK: body: LoopGoal
