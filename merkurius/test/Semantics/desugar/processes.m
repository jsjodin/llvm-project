% Process declarations, with -fprocess-declarations (design document,
% "Processes and mailboxes"): each declares the kind's predicate, with its
% arguments, a mailbox for its messages and the io state, and 'spawn$Kind',
% whose clause spawns a process that calls the kind's predicate, qualified
% by the module, and 'spawn_at$Kind', which spawns at a place: at the host,
% through 'spawn$Kind', and at a GPU, through the kind's kernel if the kind
% runs on a GPU, with its arguments' words, and otherwise with a software
% error (docs/INPROGRESS.md, GPU processes without omp target, step 4c), and
% at another node's place, through process.spawn_at_node, with the arguments
% as a tuple and a closure that spawns at this node. 'serve$Kind', with its
% initialise directive, starts the kind's server for spawns from other
% nodes of a job (Nodes, step 3); a kind without arguments has
% process.no_arguments for the tuple. The spawn predicates are declared
% where the declaration is, here in the interface, 'serve$Kind' in the
% implementation, and their clauses are the module's own. A program spawns a kind as
% spawn(Place, Kind(Arguments), Mailbox, !IO), a call of 'spawn_at$Kind'.
% CodeGen/process-declarations.m runs them.
%
% RUN: merkc -fc1 -fprocess-declarations -fdebug-dump-semantic-form %s 2>&1 \
% RUN:   | FileCheck %s --implicit-check-not=warning: --implicit-check-not=error:
% RUN: merkc -fc1 -fprocess-declarations -fdebug-dump-resolved-names %s 2>&1 \
% RUN:   | FileCheck %s --check-prefix=SYMBOLS --implicit-check-not=error:

:- module processes.
:- interface.
:- import_module io, list, process.

:- type msg ---> m.

:- process counter(int, string) receives msg.
% CHECK:      Predicate 'spawn$counter'(A1, A2, Mailbox, IO0, IO)
% CHECK-NEXT: | Conj #3
% CHECK-NEXT: | | Unify #1 $5 = pred(Self::in, Self0::di, Self1::uo) is det
% CHECK-NEXT: | | | Call #0 processes.counter(A1, A2, Self, Self0, Self1)
% CHECK-NEXT: | | Call #2 process.spawn($5, Mailbox, IO0, IO)
% CHECK:      Predicate 'spawn_at$counter'(Place, A1, A2, Mailbox, IO0, IO)
% CHECK-NEXT: | Disj #17
% CHECK-NEXT: | | Conj #14
% CHECK-NEXT: | | | Unify #0 Place = process.host
% CHECK-NEXT: | | | Call #1 processes.'spawn$counter'(A1, A2, Mailbox, IO0, IO)
% CHECK-NEXT: | | Conj #15
% CHECK-NEXT: | | | Unify #2 Place = process.gpu(GPU)
% CHECK-NEXT: | | | Unify #3 $7 = "process.spawn"
% CHECK-NEXT: | | | Unify #4 $8 = "counter"
% CHECK-NEXT: | | | Call #5 process.spawn_host_kind_at_gpu(GPU, $7, $8, Mailbox, IO0, IO)
% CHECK-NEXT: | | Conj #16
% CHECK-NEXT: | | | Unify #6 Place = process.at(Node, Inner)
% CHECK-NEXT: | | | Unify #7 $11 = "process.spawn"
% CHECK-NEXT: | | | Unify #8 $12 = "processes"
% CHECK-NEXT: | | | Unify #9 $13 = "counter"
% CHECK-NEXT: | | | Unify #10 $14 = {A1, A2}
% CHECK-NEXT: | | | Unify #12 $15 = pred(P::in, M::out, S0::di, S1::uo) is det
% CHECK-NEXT: | | | | Call #11 processes.'spawn_at$counter'(P, A1, A2, M, S0, S1)
% CHECK-NEXT: | | | Call #13 process.spawn_at_node(Node, Inner, $11, $12, $13, $14, $15, Mailbox, IO0, IO)
% CHECK-NEXT: Predicate 'serve$counter'(IO0, IO)
% CHECK-NEXT: | Conj #7
% CHECK-NEXT: | | Unify #0 $2 = "processes"
% CHECK-NEXT: | | Unify #1 $3 = "counter"
% CHECK-NEXT: | | Unify #5 $4 = pred(Place::in, Arguments::in, Mailbox::out, S0::di, S1::uo) is det
% CHECK-NEXT: | | | Conj #4
% CHECK-NEXT: | | | | Unify #2 Arguments = {A1, A2}
% CHECK-NEXT: | | | | Call #3 processes.'spawn_at$counter'(Place, A1, A2, Mailbox, S0, S1)
% CHECK-NEXT: | | Call #6 process.serve_kind($2, $3, $4, IO0, IO)
% SYMBOLS:      [[@LINE-34]]:4 pred processes.counter/5 exported
% SYMBOLS-NEXT: [[@LINE-35]]:4 pred processes.'spawn$counter'/5 exported
% SYMBOLS-NEXT: [[@LINE-36]]:4 pred processes.'spawn_at$counter'/6 exported

:- process logger receives list(T).
% CHECK:      Predicate 'spawn$logger'(Mailbox, IO0, IO)
% CHECK-NEXT: | Conj #3
% CHECK-NEXT: | | Unify #1 $3 = pred(Self::in, Self0::di, Self1::uo) is det
% CHECK-NEXT: | | | Call #0 processes.logger(Self, Self0, Self1)
% CHECK-NEXT: | | Call #2 process.spawn($3, Mailbox, IO0, IO)
% CHECK:      Predicate 'serve$logger'(IO0, IO)
% CHECK:      | | | | Unify #2 Arguments = process.no_arguments
% CHECK-NEXT: | | | | Call #3 processes.'spawn_at$logger'(Place, Mailbox, S0, S1)
% SYMBOLS:      [[@LINE-9]]:4 pred processes.logger/3 exported
% SYMBOLS-NEXT: [[@LINE-10]]:4 pred processes.'spawn$logger'/3 exported

:- process summer(int, float) receives msg on gpu.
% CHECK:      Predicate 'spawn_at$summer'(Place, A1, A2, Mailbox, IO0, IO)
% CHECK-NEXT: | Disj #21
% CHECK-NEXT: | | Conj #18
% CHECK-NEXT: | | | Unify #0 Place = process.host
% CHECK-NEXT: | | | Call #1 processes.'spawn$summer'(A1, A2, Mailbox, IO0, IO)
% CHECK-NEXT: | | Conj #19
% CHECK-NEXT: | | | Unify #2 Place = process.gpu(GPU)
% CHECK-NEXT: | | | Unify #3 $7 = "process.spawn"
% CHECK-NEXT: | | | Unify #4 $8 = "processes"
% CHECK-NEXT: | | | Unify #5 $9 = "summer"
% CHECK-NEXT: | | | Unify #8 $10 = process.gpu_words(A2, $11)
% CHECK-NEXT: | | | Unify #7 $11 = process.gpu_words(A1, $12)
% CHECK-NEXT: | | | Unify #6 $12 = process.no_gpu_words
% CHECK-NEXT: | | | Call #9 process.spawn_kernel(GPU, $7, $8, $9, $10, Mailbox, IO0, IO)
% CHECK-NEXT: | | Conj #20
% CHECK-NEXT: | | | Unify #10 Place = process.at(Node, Inner)

:- implementation.

summer(_, _, _, !IO).
counter(_, _, _, !IO).
logger(_, !IO).
