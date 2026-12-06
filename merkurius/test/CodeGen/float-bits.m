% bits and from_bits of each float module, a Merkurius extension: a float's
% IEEE bits, unchanged, and back. The patterns are IEEE 754's, as Python's
% struct gives them; mmc has no such functions. -0.0 is made from its bits
% and by a product, as unary minus is 0.0 - X, which is 0.0.
%
% RUN: merkc -O0 %s -o %t0
% RUN: %t0 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
% RUN: merkc -O2 %s -o %t2
% RUN: %t2 | FileCheck %s --check-prefix=OUTPUT --match-full-lines --strict-whitespace
%
% OUTPUT:float 1.0: 3ff0000000000000
% OUTPUT-NEXT:float -2.5: c004000000000000
% OUTPUT-NEXT:float 0.1: 3fb999999999999a
% OUTPUT-NEXT:float 0.0: 0
% OUTPUT-NEXT:float -0.0: 8000000000000000
% OUTPUT-NEXT:float -0.0 + 0.0: 0
% OUTPUT-NEXT:float infinity: 7ff0000000000000
% OUTPUT-NEXT:float from_bits: 3.141592653589793
% OUTPUT-NEXT:float NaN payload kept: yes
% OUTPUT-NEXT:float32 1.0: 3f800000
% OUTPUT-NEXT:float32 -2.5: c0200000
% OUTPUT-NEXT:float32 0.1: 3dcccccd
% OUTPUT-NEXT:float32 round trip: yes
% OUTPUT-NEXT:float16 1.0: 3c00
% OUTPUT-NEXT:float16 -2.5: c100
% OUTPUT-NEXT:float16 0.1: 2e66
% OUTPUT-NEXT:float16 round trip: yes
% OUTPUT-NEXT:bfloat16 1.0: 3f80
% OUTPUT-NEXT:bfloat16 -2.5: c020
% OUTPUT-NEXT:bfloat16 0.1: 3dcd
% OUTPUT-NEXT:bfloat16 round trip: yes
% OUTPUT-NOT:{{.}}

:- module float_bits.
:- interface.
:- import_module io.
:- pred main(io::di, io::uo) is det.
:- implementation.
:- import_module bfloat16, float, float16, float32, list, string.
:- import_module uint16, uint32, uint64.

main(!IO) :-
    hex64("float 1.0", float.bits(1.0), !IO),
    hex64("float -2.5", float.bits(-2.5), !IO),
    hex64("float 0.1", float.bits(0.1), !IO),
    hex64("float 0.0", float.bits(0.0), !IO),
    NegativeZero = float.from_bits(0x8000000000000000u64),
    hex64("float -0.0", float.bits(1.0 * NegativeZero), !IO),
    hex64("float -0.0 + 0.0", float.bits(NegativeZero + 0.0), !IO),
    hex64("float infinity", float.bits(float.infinity), !IO),
    io.write_string("float from_bits: ", !IO),
    io.write_float(float.from_bits(0x400921fb54442d18u64), !IO),
    io.nl(!IO),
    NaN = float.from_bits(0x7ff8000000000001u64),
    Kept = ( if is_nan(NaN), float.bits(NaN) = 0x7ff8000000000001u64
        then "yes" else "no" ),
    io.write_string("float NaN payload kept: " ++ Kept ++ "\n", !IO),

    hex32("float32 1.0", float32.bits(float32.from_float(1.0)), !IO),
    hex32("float32 -2.5", float32.bits(float32.from_float(-2.5)), !IO),
    hex32("float32 0.1", float32.bits(float32.from_float(0.1)), !IO),
    X32 = float32.from_float(0.1),
    Trip32 = ( if float32.from_bits(float32.bits(X32)) = X32
        then "yes" else "no" ),
    io.write_string("float32 round trip: " ++ Trip32 ++ "\n", !IO),

    hex16("float16 1.0", float16.bits(float16.from_float(1.0)), !IO),
    hex16("float16 -2.5", float16.bits(float16.from_float(-2.5)), !IO),
    hex16("float16 0.1", float16.bits(float16.from_float(0.1)), !IO),
    X16 = float16.from_float(0.1),
    Trip16 = ( if float16.from_bits(float16.bits(X16)) = X16
        then "yes" else "no" ),
    io.write_string("float16 round trip: " ++ Trip16 ++ "\n", !IO),

    hex16("bfloat16 1.0", bfloat16.bits(bfloat16.from_float(1.0)), !IO),
    hex16("bfloat16 -2.5", bfloat16.bits(bfloat16.from_float(-2.5)), !IO),
    hex16("bfloat16 0.1", bfloat16.bits(bfloat16.from_float(0.1)), !IO),
    XB = bfloat16.from_float(0.1),
    TripB = ( if bfloat16.from_bits(bfloat16.bits(XB)) = XB
        then "yes" else "no" ),
    io.write_string("bfloat16 round trip: " ++ TripB ++ "\n", !IO).

:- pred hex64(string::in, uint64::in, io::di, io::uo) is det.
hex64(What, Bits, !IO) :-
    io.format("%s: %x\n", [s(What), u64(Bits)], !IO).

:- pred hex32(string::in, uint32::in, io::di, io::uo) is det.
hex32(What, Bits, !IO) :-
    io.format("%s: %x\n", [s(What), u32(Bits)], !IO).

:- pred hex16(string::in, uint16::in, io::di, io::uo) is det.
hex16(What, Bits, !IO) :-
    io.format("%s: %x\n", [s(What), u16(Bits)], !IO).
