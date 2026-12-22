% A GPU process that throws: merk.throw is followed to the library's throw/1,
% which is not compiled for the device yet, so the device compile reports it
% at the throw, as it did the call (docs/INPROGRESS.md, Exceptions, step 3).
%
% REQUIRES: amdgpu-registered-target
% RUN: not merkc -fc1 -O2 -fprocess-kernels -triple amdgpu10.30-amd-amdhsa -emit-llvm %s -o /dev/null 2>&1 | FileCheck %s
% CHECK: throw-op-device.m:[[# @LINE + 11]]:30: error: cannot call exception.throw_1_0 in a GPU process yet: it is not compiled for the device

:- module throw_op_device.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module exception, int, process.
:- process worker receives int on gpu.
worker(Self, !IO) :-
    receive(Self, any, infinity, R, !IO),
    ( if R = message(7) then throw(7) else true ).
main(!IO) :- spawn(gpu(0), worker, _, !IO).
