% DESIGN: Target regions / Data regions
% A target data region's goal must be det, since failing would leave the
% region without unmapping its arrays. A state variable that the goal
% updates needs a map type that copies it back, and a map names a variable
% or state variable that the goal uses, once. The goals use the arrays on the
% device only, as the host may not use a mapped array in the goal
% (test/CodeGen/omp-target-data-host-access.m), which is found before these.
% ORACLE: none
%
% RUN: not merkc -fc1 -fopenmp -fdo-loops -emit-merk %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --implicit-check-not=warning:
:- module reject_data.
:- interface.
:- import_module array.
:- pred semi(array(int)::array_ui, int::out) is semidet.
:- pred copied_to(array(int)::array_di, array(int)::array_uo) is det.
:- pred unused(array(int)::array_ui, array(int)::array_ui, int::out) is det.
:- pred twice(array(int)::array_ui, int::out) is det.
:- implementation.
:- import_module int.

:- pred first(array(int)::array_ui, int::out) is det.
first(A, X) :-
    %$omp target teams distribute parallel do reduction((+) : X)
    ( for(I, 0, 0), fromto(0, X0, X1, X) do X1 = X0 + A ^ unsafe_elem(I) ).

:- pred set_first(array(int)::array_di, array(int)::array_uo) is det.
set_first(!A) :-
    %$omp target teams distribute parallel do
    ( for(I, 0, 0) do !A ^ unsafe_elem(I) := 1 ).

semi(A, X) :-
    %$omp target data map(to: A)
    ( first(A, X), X > 0 ).
% CHECK: reject-data.m:[[@LINE-2]]:5: error: the goal of a target data directive must be det, but it is semidet
copied_to(!A) :-
    %$omp target data map(to: A)
    set_first(!A).
% CHECK: reject-data.m:[[@LINE-2]]:5: error: the goal of the target data directive updates A, whose map type does not copy it back; use tofrom or from
% CHECK: reject-data.m:[[@LINE+1]]:11: warning: variable B occurs only once in this scope [-Wsingleton-variables]
unused(A, B, X) :-
    %$omp target data map(to: A) map(to: B)
    first(A, X).
% CHECK: reject-data.m:[[@LINE-2]]:5: error: B is not a variable or state variable that the goal of the target data directive uses
twice(A, X) :-
    %$omp target data map(to: A) map(tofrom: A)
    first(A, X).
% CHECK: reject-data.m:[[@LINE-2]]:5: error: A is mapped twice
