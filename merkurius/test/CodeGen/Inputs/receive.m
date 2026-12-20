% A module named receive, for extension-names.m.
:- module receive.
:- interface.
:- type cmd ---> do ; undo ; receive.
:- func code(cmd) = int.
:- implementation.
code(do) = 1.
code(undo) = 2.
code(receive) = 3.
