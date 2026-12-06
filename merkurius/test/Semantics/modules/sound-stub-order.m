% The sound stub of array is loaded whichever module loads array first:
% here int, which imports it, comes first, and array was found in int's
% directory, the library's, before the sound stubs. Its unique insts were
% then the manual's work-around, ground, and the do loop's body, inferred
% to take its array di, was rejected as clobbering an array still live.
%
% RUN: merkc -fc1 -fdo-loops -fdebug-dump-modes %s | FileCheck %s --check-prefix=MODES
% RUN: merkc -fdo-loops %s -o %t
% RUN: %t | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
%
% MODES: pred sound_stub_order.up__body_{{[0-9_]+}}/3 inferred mode 0: up__body_{{[0-9_]+}}(in, di, uo)
% MODES-NEXT:   clause at {{.*}}
% MODES-NEXT:     {{.*}} call func array.'unsafe_elem :='/3 mode 0: A!2 = unsafe_elem :=(I, A!1, I)
% MODES-NEXT:     final: I ground, A!1 clobbered, A!2 array.uniq_array
%
% OUTPUT:array([0, 1, 2, 3])
% OUTPUT-NOT:{{.}}

:- module sound_stub_order.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module int, array.

:- pred up(array(int)::array_di, array(int)::array_uo) is det.
up(!A) :-
    ( for(I, 0, 3) do !A ^ unsafe_elem(I) := I ).

main(!IO) :-
    up(array.init(4, 0), A),
    io.write_line(A, !IO).
