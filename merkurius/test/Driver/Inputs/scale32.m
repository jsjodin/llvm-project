:- module scale32.
:- interface.
:- import_module float32.
:- func scale(float32, float32) = float32.
:- implementation.
scale(X, Y) = X * Y.
