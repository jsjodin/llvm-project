% io's streams, against mmc's output: the standard error, a file written
% with each of the stream forms and read back by lines and whole, the
% current streams, and a file that cannot be opened. The program takes the
% directory for its files.
%
% RUN: rm -rf %t.d && mkdir %t.d
% RUN: merkc -O0 %s -o %t0
% RUN: %t0 %t.d 2>%t.d/err0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: FileCheck %s --check-prefix=ERROR --match-full-lines --strict-whitespace < %t.d/err0
% RUN: merkc -O2 %s -o %t2
% RUN: %t2 %t.d 2>%t.d/err2 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: FileCheck %s --check-prefix=ERROR --match-full-lines --strict-whitespace < %t.d/err2
%
% ERROR:to the standard error: 42
% ERROR-NOT:{{.}}
%
% OUTPUT:to the standard output
% OUTPUT-NEXT:line: "text 7 8 -9 1.5 x é\n"
% OUTPUT-NEXT:line: "\"quoted\" quoted foo(1, \"a\")\n"
% OUTPUT-NEXT:line: "formatted   3.25|a, b, c|1-2-3\n"
% OUTPUT-NEXT:line: "no newline"
% OUTPUT-NEXT:eof
% OUTPUT-NEXT:whole: "text 7 8 -9 1.5 x é\n\"quoted\" quoted foo(1, \"a\")\nformatted   3.25|a, b, c|1-2-3\nno newline"
% OUTPUT-NEXT:current output is stdout: yes
% OUTPUT-NEXT:missing: can't open input file: No such file or directory
% OUTPUT-NEXT:missing: can't open output file: No such file or directory
% OUTPUT-NOT:{{.}}

:- module io_streams.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module int8, list, string, uint, uint64.

:- type thing
    --->    foo(int, string).

main(!IO) :-
    io.command_line_arguments(Arguments, !IO),
    ( if Arguments = [Directory] then
        io.stderr_stream(Error, !IO),
        io.write_string(Error, "to the standard error: ", !IO),
        io.write_int(io.stderr_stream, 42, !IO),
        io.nl(Error, !IO),
        io.write_string(io.stdout_stream, "to the standard output\n", !IO),
        Path = Directory ++ "/file.txt",
        write_file(Path, !IO),
        read_lines(Path, !IO),
        read_whole(Path, !IO),
        io.output_stream(Current, !IO),
        io.write_string("current output is stdout: " ++
            ( if Current = io.stdout_stream then "yes" else "no" ) ++ "\n",
            !IO),
        io.open_input(Directory ++ "/none/missing.txt", Missing, !IO),
        (
            Missing = ok(_),
            io.write_string("missing: opened\n", !IO)
        ;
            Missing = error(E),
            io.write_string("missing: " ++ io.error_message(E) ++ "\n", !IO)
        ),
        io.open_output(Directory ++ "/none/missing.txt", Unmade, !IO),
        (
            Unmade = ok(_),
            io.write_string("missing: opened\n", !IO)
        ;
            Unmade = error(F),
            io.write_string("missing: " ++ io.error_message(F) ++ "\n", !IO)
        )
    else
        io.write_string("usage: io_streams DIRECTORY\n", !IO)
    ).

:- pred write_file(string::in, io::di, io::uo) is det.

write_file(Path, !IO) :-
    io.open_output(Path, Opened, !IO),
    (
        Opened = ok(S),
        io.write_string(S, "text ", !IO),
        io.write_int(S, 7, !IO),
        io.write_char(S, ' ', !IO),
        io.write_uint(S, 8u, !IO),
        io.write_char(S, ' ', !IO),
        io.write_int8(S, -9i8, !IO),
        io.write_char(S, ' ', !IO),
        io.write_float(S, 1.5, !IO),
        io.write_strings(S, [" ", "x", " "], !IO),
        io.write_char(S, 'é', !IO),
        io.nl(S, !IO),
        io.write(S, "quoted", !IO),
        io.write_char(S, ' ', !IO),
        io.print(S, "quoted", !IO),
        io.write_char(S, ' ', !IO),
        io.write_line(S, foo(1, "a"), !IO),
        io.format(S, "formatted %6.2f|", [f(3.25)], !IO),
        io.write_list(S, ["a", "b", "c"], ", ", io.write_string(S), !IO),
        io.write_char(S, '|', !IO),
        io.write_list(S, [1, 2, 3], "-", io.write_int(S), !IO),
        io.nl(S, !IO),
        io.write_string(S, "no newline", !IO),
        io.flush_output(S, !IO),
        io.close_output(S, !IO)
    ;
        Opened = error(E),
        io.write_string("open_output: " ++ io.error_message(E) ++ "\n", !IO)
    ).

:- pred read_lines(string::in, io::di, io::uo) is det.

read_lines(Path, !IO) :-
    io.open_input(Path, Opened, !IO),
    (
        Opened = ok(S),
        read_each(S, !IO),
        io.close_input(S, !IO)
    ;
        Opened = error(E),
        io.write_string("open_input: " ++ io.error_message(E) ++ "\n", !IO)
    ).

:- pred read_each(io.text_input_stream::in, io::di, io::uo) is det.

read_each(S, !IO) :-
    io.read_line_as_string(S, Result, !IO),
    (
        Result = ok(Line),
        io.write_string("line: ", !IO),
        io.write_line(Line, !IO),
        read_each(S, !IO)
    ;
        Result = eof,
        io.write_string("eof\n", !IO)
    ;
        Result = error(E),
        io.write_string("error: " ++ io.error_message(E) ++ "\n", !IO)
    ).

:- pred read_whole(string::in, io::di, io::uo) is det.

read_whole(Path, !IO) :-
    io.open_input(Path, Opened, !IO),
    (
        Opened = ok(S),
        io.read_file_as_string(S, Result, !IO),
        (
            Result = ok(Text),
            io.write_string("whole: ", !IO),
            io.write_line(Text, !IO)
        ;
            Result = error(_, E),
            io.write_string("error: " ++ io.error_message(E) ++ "\n", !IO)
        ),
        io.close_input(S, !IO)
    ;
        Opened = error(E),
        io.write_string("open_input: " ++ io.error_message(E) ++ "\n", !IO)
    ).
