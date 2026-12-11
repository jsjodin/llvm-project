% A module starts with its ':- module' declaration, and its items are in its
% interface or implementation section (reference manual, "The module
% system"), as mmc requires. The error names the first item out of place;
% a file without the declaration is told the name its own name gives, if
% that is a module name. Items in no section are read as the
% implementation's, so they give no other errors.
%
% RUN: merkc -fc1 -fdebug-dump-resolved-names %s 2>&1 >/dev/null \
% RUN:   | FileCheck %s --check-prefix=OK --allow-empty
% RUN: sed -e '/^:- module /p' -e '/^:- module /,$d' %s > %t.empty.m
% RUN: merkc -fc1 -fdebug-dump-resolved-names %t.empty.m 2>&1 >/dev/null \
% RUN:   | FileCheck %s --check-prefix=OK --allow-empty
% RUN: sed -e '/^:- interface\.$/d' %s > %t.nosection.m
% RUN: not merkc -fc1 -fdebug-dump-resolved-names %t.nosection.m 2>&1 >/dev/null \
% RUN:   | FileCheck %s --check-prefix=NOSECTION --implicit-check-not=error:
% RUN: rm -rf %t.dir && mkdir %t.dir
% RUN: sed -e '/^:- module /d' %s > %t.dir/start.m
% RUN: not merkc -fc1 -fdebug-dump-resolved-names %t.dir/start.m 2>&1 >/dev/null \
% RUN:   | FileCheck %s --check-prefix=NOMODULE --implicit-check-not=error:
% RUN: sed -e '/^:- module /d' %s > %t.dir/no-name.m
% RUN: not merkc -fc1 -fdebug-dump-resolved-names %t.dir/no-name.m 2>&1 >/dev/null \
% RUN:   | FileCheck %s --check-prefix=NONAME --implicit-check-not=error:
% RUN: sed -e '/^:- module /{h;d}' -e '/^:- interface\.$/G' %s > %t.late.m
% RUN: not merkc -fc1 -fdebug-dump-resolved-names %t.late.m 2>&1 >/dev/null \
% RUN:   | FileCheck %s --check-prefix=LATE --implicit-check-not=error:
%
% OK-NOT: error:
% NOSECTION: error: this is in neither section of module module_start; begin the section it belongs to with ':- interface.', for what other modules may use, or ':- implementation.', for the rest
% NOSECTION-NEXT: :- func one = int.
% NOSECTION: because: module module_start is declared here, and its first section must follow
% NOMODULE: start.m:{{[0-9]+}}:{{[0-9]+}}: error: this file has no ':- module' declaration; a module must start with one that names it, such as ':- module start.'
% NONAME: error: this file has no ':- module' declaration; a module must start with one that names it{{$}}
% LATE: error: this comes before the ':- module' declaration; a module must start with it
% LATE-NEXT: :- interface.
% LATE: because: module module_start is declared here

:- module module_start.
:- interface.
:- func one = int.
:- implementation.
one = 1.
