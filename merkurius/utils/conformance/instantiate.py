#!/usr/bin/env python3
"""Instantiates a templated conformance test for one floating point type.

A template, TEST.mt, is a test written once for every floating point type
(docs/INPROGRESS.md, Sized floating point types): its `% FLOAT-TYPES:'
line names the types, every one if it has none, and its text uses these
placeholders, which each type's instance replaces:

  @T@          the type's name: float, float32, float16, bfloat16
  @S@          the literal suffix, after a literal's digits: 1.5@S@ is
               1.5, 1.5f32, 1.5f16 or 1.5bf16
  @TM@         the modules to import for the type: float, or float and
               float32 and so on, so that float's names are there in every
               instance
  @MATH@       the math module of the type: math, math_float32 and so on
  @MATHM@      the math modules to import: math, or math and math_float32
               and so on
  @FROM_INT@   the conversion of an int: float.float, float32.cast_from_int
               and so on
  @TO_FLOAT@   the conversion to float: nothing for float, float32.to_float
               and so on
  @FROM_FLOAT@ the conversion of a float: nothing, float32.from_float and so
               on
  @CT@         the type's C type in foreign code: MR_Float, MR_Float32,
               MR_Float16, MR_BFloat16 (float for mmc's float32, whose
               runtime has no MR_Float32, and double for mmc's 16-bit
               types, which its C compiler may not have)
  @C_IN@       written @C_IN@(F), what reads a foreign_proc's argument F
               of the type as @CT@: nothing, but in mmc's float32
               instance F is the stand-in's float32, a notag of a float,
               which mmc passes as the float's word
  @C_OUT@      written @C_OUT@(x), what a foreign_proc assigns to its
               output of the type from x of type @CT@, likewise; for
               mmc's 16-bit types, x rounded to the type

An Erlang TRANSLATION of a template is one too, with the same
placeholders, and its module keeps its name.

The module, `:- module run_x.', is run_x_float32 in float32's
instance, in a file of that name. A test's other modules may be templates
too, and keep their names (--keep-name): each type's instance is in a
directory of its own. io.write_float32 is io.write_@T@, and
string.float32_to_string is string.@T@_to_string.

For mmc (--mmc), which has no float32, a float32 instance uses the stand-in
modules in emulation/, which compute in C's float: a literal 1.5f32 becomes
(float32.lit("1.5")), outside strings and comments, in parentheses so that
-1.5f32 is still the negation of the literal, and io.write_float32 and
string.float32_to_string become the stand-in's. What mmc's program prints
is normalised with normalise(): the stand-in's float32_value(X) becomes X
as merkc's programs write a float32, 1.5f32.

  instantiate.py [--mmc] [--emulation] [--keep-name] TEMPLATE TYPE DIRECTORY

writes the instance to DIRECTORY, made if need be, as MODULE.m, and prints
its path. With --emulation it also copies the stand-in modules there.
"""

import argparse
import math
import os
import re
import shutil
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EMULATION = os.path.join(HERE, "emulation")

# Each type's replacements.
TYPES = {
    "float": {
        "T": "float", "S": "", "TM": "float", "MATH": "math",
        "MATHM": "math", "FROM_INT": "float.float", "TO_FLOAT": "",
        "FROM_FLOAT": "", "CT": "MR_Float", "C_IN": "",
        "C_OUT": "",
    },
    "float32": {
        "T": "float32", "S": "f32", "TM": "float, float32",
        "MATH": "math_float32", "MATHM": "math, math_float32",
        "FROM_INT": "float32.cast_from_int", "TO_FLOAT": "float32.to_float",
        "FROM_FLOAT": "float32.from_float", "CT": "MR_Float32", "C_IN": "",
        "C_OUT": "",
    },
    "float16": {
        "T": "float16", "S": "f16", "TM": "float, float16",
        "MATH": "math_float16", "MATHM": "math, math_float16",
        "FROM_INT": "float16.cast_from_int", "TO_FLOAT": "float16.to_float",
        "FROM_FLOAT": "float16.from_float", "CT": "MR_Float16", "C_IN": "",
        "C_OUT": "",
    },
    "bfloat16": {
        "T": "bfloat16", "S": "bf16", "TM": "float, bfloat16",
        "MATH": "math_bfloat16", "MATHM": "math, math_bfloat16",
        "FROM_INT": "bfloat16.cast_from_int", "TO_FLOAT": "bfloat16.to_float",
        "FROM_FLOAT": "bfloat16.from_float", "CT": "MR_BFloat16", "C_IN": "",
        "C_OUT": "",
    },
}

# What differs in an instance for mmc, with the stand-ins.
# mmc's runtime has no MR_Float32, so its C type is C's float. Its C
# compiler may have no 16-bit floats, so a 16-bit type's is double, and
# its output is rounded to the type by the stand-in's function.
FOR_MMC = {
    "float32": {"CT": "float", "C_IN": "(float) MR_word_to_float",
                "C_OUT": "MR_float_to_word"},
    "float16": {"CT": "double", "C_IN": "MR_word_to_float",
                "C_OUT": "emulated_float16_word"},
    "bfloat16": {"CT": "double", "C_IN": "MR_word_to_float",
                 "C_OUT": "emulated_bfloat16_word"},
}

# The stand-ins each type's mmc instance needs.
# A 16-bit one's from_float32 and to_float32 need float32's.
EMULATED = {
    "float32": ["float32.m", "math_float32.m"],
    "float16": ["float16.m", "math_float16.m", "float32.m"],
    "bfloat16": ["bfloat16.m", "math_bfloat16.m", "float32.m"],
}

# Each sized float's literal suffix.
SUFFIXES = {"float32": "f32", "float16": "f16", "bfloat16": "bf16"}

DEFAULT_TYPES = ["float", "float32", "float16", "bfloat16"]


def float_types(text):
    """The types a template names on its `% FLOAT-TYPES:' line."""
    m = re.search(r"^% FLOAT-TYPES:(.*)$", text, re.M)
    types = m.group(1).split() if m else DEFAULT_TYPES
    for t in types:
        if t not in TYPES:
            raise ValueError("no floating point type " + t)
    return types


def declared_name(text):
    m = re.search(r"^:- module ([a-z][A-Za-z0-9_]*)\.", text, re.M)
    if not m:
        raise ValueError("no `:- module' declaration")
    return m.group(1)


def module_name(text, type_name):
    return declared_name(text) + "_" + type_name


def code_segments(text):
    """The text as (is_code, segment) pairs: strings, quoted names and
    comments are not code."""
    i, start, n = 0, 0, len(text)
    while i < n:
        c = text[i]
        if c in "\"'":
            if i > start:
                yield True, text[start:i]
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            yield False, text[i:j + 1]
            i = start = j + 1
        elif c == "%":
            if i > start:
                yield True, text[start:i]
            j = text.find("\n", i)
            j = n if j < 0 else j
            yield False, text[i:j]
            i = start = j
        else:
            i += 1
    if start < n:
        yield True, text[start:]


LITERAL = re.compile(
    r"(?<![\w.])(\d+\.\d+(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)(f32|bf16|f16)\b")


def for_mmc(text, type_name):
    """The instance as mmc compiles it, with the stand-in modules."""
    if type_name not in EMULATED:
        return text
    out = []
    for is_code, segment in code_segments(text):
        if is_code:
            segment = LITERAL.sub(
                lambda m: '(%s.lit("%s"))' % (
                    next(t for t, x in SUFFIXES.items() if x == m.group(2)),
                    m.group(1)),
                segment)
            segment = segment.replace("io.write_" + type_name,
                                      type_name + ".write_" + type_name)
            segment = segment.replace("string.%s_to_string" % type_name,
                                      "%s.%s_to_string" % (type_name,
                                                          type_name))
        out.append(segment)
    return "".join(out)


def substitute(text, type_name, mmc=False):
    """The text with the type's replacements for the placeholders; for a
    translation into another language too, as an Erlang one, whose
    `-define(FLOAT_TYPE, @T@).' names the type to mercury_write.hrl."""
    replacements = dict(TYPES[type_name])
    if mmc:
        replacements.update(FOR_MMC.get(type_name, {}))
    for key, value in replacements.items():
        text = text.replace("@" + key + "@", value)
    unknown = re.search(r"@[A-Z_]+@", text)
    if unknown:
        raise ValueError("unknown placeholder " + unknown.group(0))
    return text


def instantiate(text, type_name, mmc=False, rename=True):
    """The template's instance for the type, and its module's name."""
    if not rename:
        module = declared_name(text)
    else:
        module = module_name(text, type_name)
        text = re.sub(r"^(:- (?:end_)?module) [a-z][A-Za-z0-9_]*\.",
                      r"\1 " + module + ".", text, flags=re.M)
    text = substitute(text, type_name, mmc)
    if mmc:
        text = for_mmc(text, type_name)
    return text, module


def format_float32(x):
    """A float32 as merkc's programs write it with io.write: the fewest of
    6 to 9 digits that read back as the same float32, and the suffix, as
    runtime/write.cpp has it."""
    if x != x:
        return "nan"
    if x in (float("inf"), float("-inf")):
        return "infinity" if x > 0 else "-infinity"
    single = struct.unpack("f", struct.pack("f", x))[0]
    for p in range(6, 10):
        s = "%.*g" % (p, single)
        if struct.unpack("f", struct.pack("f", float(s)))[0] == single:
            break
    if "." not in s and "e" not in s:
        s += ".0"
    return s + "f32"


# A 16-bit format: exponent and fraction bits.
FORMATS16 = {"float16": (5, 10), "bfloat16": (8, 7)}


def round16(x, type_name):
    """x rounded to the 16-bit type, ties to even, as runtime/float16.h's
    Round16 rounds it."""
    e, f = FORMATS16[type_name]
    bias = (1 << (e - 1)) - 1
    if x != x or x in (float("inf"), float("-inf")) or x == 0:
        return x
    a = abs(x)
    unbiased = max(math.frexp(a)[1] - 1, 1 - bias)
    a = math.ldexp(round(math.ldexp(a, f - unbiased)), unbiased - f)
    if a > math.ldexp((1 << (f + 1)) - 1, bias - f):
        a = float("inf")
    return -a if x < 0 else a


def format_float16(x, type_name):
    """A 16-bit float as merkc's programs write it with io.write: as the
    float32 that holds it exactly, with its own suffix
    (runtime/write.cpp, merk_format_float16)."""
    s = format_float32(x)
    if s.endswith("f32"):
        s = s[:-3] + SUFFIXES[type_name]
    return s


STAND_IN = re.compile(
    r"(float32|float16|bfloat16)_value\(([-+0-9.eE]+|infinity|-infinity|nan)\)")


def format_stand_in(m):
    x = float(m.group(2).replace("infinity", "inf"))
    if m.group(1) == "float32":
        return format_float32(x)
    return format_float16(x, m.group(1))


def normalise(output, type_name):
    """What mmc's program printed, as merkc's would print it: each stand-in
    value as its type's, as a 16-bit type's instance may print float32s
    too."""
    if type_name not in EMULATED:
        return output
    return STAND_IN.sub(format_stand_in, output)


def write_instance(template, type_name, directory, mmc=False,
                   emulation=False, rename=True):
    with open(template, encoding="utf-8") as f:
        text, module = instantiate(f.read(), type_name, mmc, rename)
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, module + ".m")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    if emulation:
        for name in EMULATED.get(type_name, []):
            shutil.copy(os.path.join(EMULATION, name), directory)
    return path, module


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mmc", action="store_true")
    parser.add_argument("--emulation", action="store_true")
    parser.add_argument("--keep-name", action="store_true")
    parser.add_argument("template")
    parser.add_argument("type", choices=sorted(TYPES))
    parser.add_argument("directory")
    args = parser.parse_args()
    try:
        path, _ = write_instance(args.template, args.type, args.directory,
                                 args.mmc, args.emulation,
                                 not args.keep_name)
    except ValueError as e:
        sys.exit("instantiate.py: %s: %s" % (args.template, e))
    print(path)


if __name__ == "__main__":
    main()
