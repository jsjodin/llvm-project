% An imported module is read with the importing compile's language flags. A
% module that uses an extension, imported by a compile with it off, has a
% syntax error, which a note at the import explains. With the extensions on,
% as by default, it reads.
%
% RUN: not merkc -fc1 -fmmc-compatible -fdebug-dump-imports -I %S/Inputs %s 2>&1 | FileCheck %s --check-prefix=MMC
% RUN: not merkc -fc1 -fno-do-loops -fdebug-dump-imports -I %S/Inputs %s 2>&1 | FileCheck %s --check-prefix=NO-LOOPS
% RUN: merkc -fc1 -fdebug-dump-imports -I %S/Inputs %s 2>&1 | FileCheck %s --check-prefix=DEFAULT --implicit-check-not=error:

:- module import_extensions_off.
:- interface.
:- import_module uses_loops.
% MMC: uses_loops.m:7:52: error: expected an operator or ')', but found 'do'
% MMC: import-extensions-off.m:[[@LINE-2]]:18: module uses_loops is imported here, so it is read with -fno-do-loops, -fno-receive-goal, -fno-process-declarations, but it uses a language extension: compile the modules with the same language flags
% NO-LOOPS: import-extensions-off.m:[[@LINE-3]]:18: module uses_loops is imported here, so it is read with -fno-do-loops, but it uses a language extension: compile the modules with the same language flags
% DEFAULT: uses_loops
:- pred p is det.
:- implementation.
p.
