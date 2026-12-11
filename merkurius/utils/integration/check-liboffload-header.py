#!/usr/bin/env python3
"""Checks runtime/liboffload.h, the runtime's hand-written copy of liboffload's
API, against the OffloadAPI.h that a build generates: every constant's value,
every struct's size, and every function's parameter count and sizes. A
change upstream to any of them shows as no conflict in a rebase.

    check-liboffload-header.py LIBOFFLOAD_H OFFLOADAPI_DIR CLANGXX

Writes a C++ file of static_asserts and compiles it with CLANGXX; exits 0 if
all hold, and prints how many there were."""

import re
import subprocess
import sys
import tempfile

# Constants that OffloadAPI.h has as macros or not at all.
SKIPPED = {"kOlMemIpcHandleSize"}
HANDLES = ("ol_platform_handle_t", "ol_device_handle_t", "ol_context_handle_t",
           "ol_queue_handle_t", "ol_program_handle_t", "ol_symbol_handle_t")


def generate(ours):
    out = ["#include <cstddef>", "#include <cstdint>", '#include "OffloadAPI.h"',
           ""]
    # kOlDeviceInfoNumComputeUnits is OL_DEVICE_INFO_NUM_COMPUTE_UNITS.
    for name, value in re.findall(r"constexpr std::\w+ (kOl\w+)\{(\d+)\};",
                                  ours):
        if name in SKIPPED:
            continue
        upper = re.sub(r"(?<!^)(?=[A-Z])", "_", name[1:]).upper()
        out.append(f'static_assert({upper} == {value}, "{name}");')

    structs = re.findall(r"(struct (ol_\w+) \{.*?\n\};)", ours, re.S)
    out.append("namespace ours {")
    out.extend(text for text, _ in structs)
    out.append("}")
    for _, name in structs:
        out.append(f"static_assert(sizeof(ours::{name}) == sizeof(::{name}), "
                   f'"size of {name}");')

    out.append("""
template <typename F> struct Sizes;
template <typename R, typename... A> struct Sizes<R(A...)> {
  static constexpr std::size_t count = sizeof...(A);
  static constexpr std::size_t total = (sizeof(A) + ... + 0);
};
namespace ours {
using ol_result_t = ::ol_result_t;""")
    out.extend(f"using {name} = ::{name};" for name in HANDLES)
    functions = re.findall(
        r"ol_result_t (ol\w+)\((.*?)\)\s*__attribute__\(\(weak\)\);", ours,
        re.S)
    for name, params in functions:
        out.append(f"using {name}_t = ol_result_t({' '.join(params.split())});")
    out.append("}")
    for name, _ in functions:
        out.append(f"static_assert(Sizes<ours::{name}_t>::count == "
                   f'Sizes<decltype(::{name})>::count, "{name}: parameters");')
        out.append(f"static_assert(Sizes<ours::{name}_t>::total == "
                   f'Sizes<decltype(::{name})>::total, "{name}: sizes");')
    return "\n".join(out) + "\n"


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    header, api_dir, clangxx = sys.argv[1:]
    source = generate(open(header).read())
    with tempfile.NamedTemporaryFile("w", suffix=".cpp") as file:
        file.write(source)
        file.flush()
        result = subprocess.run(
            [clangxx, "-std=c++20", "-fsyntax-only", "-I", api_dir, file.name],
            capture_output=True, text=True)
    checks = source.count("static_assert(")
    if result.returncode != 0:
        print(result.stderr, end="")
        print(f"liboffload.h: does not match OffloadAPI.h ({checks} checks)")
        sys.exit(1)
    print(f"liboffload.h: matches OffloadAPI.h ({checks} checks)")


if __name__ == "__main__":
    main()
