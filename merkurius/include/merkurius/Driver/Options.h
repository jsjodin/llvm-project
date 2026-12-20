//===-- include/merkurius/Driver/Options.h ----------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MERKURIUS_DRIVER_OPTIONS_H_
#define MERKURIUS_DRIVER_OPTIONS_H_

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Option/ArgList.h"
#include "llvm/Option/OptTable.h"
#include "llvm/Option/Option.h"
#include <optional>

namespace merkurius::options {

// Which layer accepts an option. DriverOption is LLVM's DefaultVis.
enum MerkuriusVisibility {
  DriverOption = llvm::opt::DefaultVis,
  FC1Option = (1 << 1),
};

enum ID {
  OPT_INVALID = 0, // This is not an option ID.
#define OPTION(...) LLVM_MAKE_OPT_ID(__VA_ARGS__),
#include "merkurius/Driver/Options.inc"
  LastOption
#undef OPTION
};

const llvm::opt::OptTable &getDriverOptTable();

// Parses `args` with the options that `visibility` accepts. Missing values
// and unknown arguments are reported to standard error, with a suggestion
// when one is close; the result is then std::nullopt.
std::optional<llvm::opt::InputArgList> parseArgs(
    llvm::ArrayRef<const char *> args, MerkuriusVisibility visibility);

// Reports an error to standard error, prefixed with "merkc: error: ".
void reportError(const llvm::Twine &message);

// Whether a language feature is on: of its flag `on`, its flag `off` and
// -fmmc-compatible, the last given decides, -fmmc-compatible giving
// `mmcValue`; with none of them, `defaultValue`.
bool languageFlag(const llvm::opt::InputArgList &args, ID on, ID off,
    bool defaultValue, bool mmcValue);

// The language extensions' flags, on by default and off with
// -fmmc-compatible.
inline bool doLoops(const llvm::opt::InputArgList &args) {
  return languageFlag(args, OPT_fdo_loops, OPT_fno_do_loops, true, false);
}
inline bool receiveGoal(const llvm::opt::InputArgList &args) {
  return languageFlag(
      args, OPT_freceive_goal, OPT_fno_receive_goal, true, false);
}
inline bool processDeclarations(const llvm::opt::InputArgList &args) {
  return languageFlag(args, OPT_fprocess_declarations,
      OPT_fno_process_declarations, true, false);
}

// Clang, which links programs and compiles foreign code: the one beside
// merkc's executable, else the one on the PATH; empty if there is none.
std::string findClang(llvm::StringRef executable);

// The LLVM tool `name`, such as llvm-offload-binary: the one beside merkc's
// executable, else the one on the PATH; empty if there is none.
std::string findTool(llvm::StringRef executable, llvm::StringRef name);

} // namespace merkurius::options

#endif // MERKURIUS_DRIVER_OPTIONS_H_
