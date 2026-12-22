//===-- tools/merkc/driver.cpp - Merkurius compiler driver ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The entry point of merkc. With -fc1 as its first argument it runs the
// frontend; otherwise it is the driver, which works out the jobs for the
// command line and runs each of them as a separate merkc -fc1 process.
//
//===----------------------------------------------------------------------===//

#include "merkurius/Driver/Options.h"
#include "merkurius/Parser/lexer.h"
#include "merkurius/Parser/message.h"
#include "merkurius/Parser/provenance.h"
#include "merkurius/Parser/term-reader.h"
#include "merkurius/Version.inc"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/WithColor.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/TargetParser/AMDGPUTargetParser.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/Triple.h"
#include <algorithm>
#include <string>
#include <vector>

using namespace merkurius::options;
using llvm::opt::InputArgList;

int fc1_main(llvm::ArrayRef<const char *> argv);

namespace {
// One command to run: the program followed by its arguments.
using Job = std::vector<std::string>;
} // namespace

// The triple the host's offload entries are for, as Flang's driver gives it
// with --offload-targets=; each GPU's device triple adds its subarchitecture.
static constexpr llvm::StringLiteral kOffloadTargetAMDGPU{"amdgpu-amd-amdhsa"};

static std::string getExecutablePath(const char *argv0) {
  // Any address in this program will do.
  void *mainAddr{reinterpret_cast<void *>(&getExecutablePath)};
  return llvm::sys::fs::getMainExecutable(argv0, mainAddr);
}

static void printVersion(llvm::raw_ostream &os, llvm::StringRef executable) {
  os << "merkc version " MERKURIUS_VERSION_STRING "\n";
  os << "InstalledDir: " << llvm::sys::path::parent_path(executable) << '\n';
}

static void printJob(llvm::raw_ostream &os, const Job &job) {
  for (const std::string &arg : job) {
    os << ' ';
    llvm::sys::printArg(os, arg, /*Quote=*/true);
  }
  os << '\n';
}

static bool isMerkuriusSource(llvm::StringRef input) {
  return input == "-" || llvm::sys::path::extension(input) == ".m";
}

// An input that the link takes as it is: an object file, or a library, an
// archive or a shared object, as `libm.so.6` with its version after it.
static bool isLinkerInput(llvm::StringRef input) {
  llvm::StringRef name{llvm::sys::path::filename(input)};
  return name.ends_with(".o") || name.ends_with(".a") ||
      name.ends_with(".so") || name.contains(".so.");
}

// The host's CPU and features, for each -fc1 job that compiles the host's
// code, as Clang's driver gives them: -march= on x86 and -mcpu= on other
// targets, each a CPU's name, or native for this machine's CPU with each of
// its features turned on or off. Without either, the backend's baseline for
// the triple, as before. -fc1 rejects a CPU its target does not know. What a
// target's CPU has decides, for one, whether float16 and bfloat16 have
// instructions of their own (docs/INPROGRESS.md, Sized floating point
// types).
static bool getHostCPUOptions(
    const InputArgList &args, std::vector<std::string> &options) {
  llvm::Triple triple{llvm::Triple::normalize(args.hasArg(OPT_target_EQ)
          ? args.getLastArgValue(OPT_target_EQ).str()
          : llvm::sys::getDefaultTargetTriple())};
  const llvm::opt::Arg *march{args.getLastArg(OPT_march_EQ)};
  const llvm::opt::Arg *mcpu{args.getLastArg(OPT_mcpu_EQ)};
  if (triple.isX86() && mcpu) {
    reportError("unsupported option '-mcpu=' for target '" + triple.str() +
        "': give the CPU with -march=, as for Clang");
    return false;
  }
  // Other targets' -march= is an architecture with extensions, such as
  // AArch64's armv8.2-a+fp16, which the driver does not parse yet.
  if (!triple.isX86() && march) {
    reportError("not yet implemented: -march= for target '" + triple.str() +
        "'; give the CPU with -mcpu=");
    return false;
  }
  const llvm::opt::Arg *arg{triple.isX86() ? march : mcpu};
  if (!arg) {
    return true;
  }
  llvm::StringRef cpu{arg->getValue()};
  if (cpu != "native") {
    options.insert(options.end(), {"-target-cpu", cpu.str()});
    return true;
  }
  options.insert(
      options.end(), {"-target-cpu", llvm::sys::getHostCPUName().str()});
  llvm::StringMap<bool> features{llvm::sys::getHostCPUFeatures()};
  std::vector<std::string> names;
  for (const auto &feature : features) {
    names.push_back(feature.getKey().str());
  }
  std::sort(names.begin(), names.end());
  for (const std::string &name : names) {
    options.insert(options.end(),
        {"-target-feature", (features[name] ? "+" : "-") + name});
  }
  return true;
}

// The options the driver passes on to each -fc1 job: for the host, or with
// `deviceTriple` for a device, OpenMP's unless `openMP` is false, as for
// GPU processes' kernels, which are compiled without OpenMP.
static void addFrontendOptions(const InputArgList &args, Job &job,
    llvm::StringRef deviceTriple = "", bool openMP = true) {
  if (openMP && args.hasArg(OPT_fopenmp)) {
    job.push_back("-fopenmp");
  }
  if (const llvm::opt::Arg *arg = args.getLastArg(OPT_fopenmp_version_EQ);
      arg && openMP) {
    job.push_back(arg->getAsString(args));
  }
  // The language's flags in their order, so that -fc1 finds the same last
  // one of each feature (languageFlag).
  for (const llvm::opt::Arg *arg : args.filtered(OPT_fmmc_compatible,
           OPT_fdo_loops, OPT_fno_do_loops, OPT_freceive_goal,
           OPT_fno_receive_goal, OPT_fprocess_declarations,
           OPT_fno_process_declarations, OPT_finfer_types, OPT_fno_infer_types,
           OPT_fmercury_messages, OPT_fno_mercury_messages,
           OPT_fmmc_uniqueness, OPT_fno_mmc_uniqueness)) {
    job.push_back(arg->getAsString(args));
  }
  if (args.hasArg(OPT_fopen_types)) {
    job.push_back("-fopen-types");
  }
  if (args.hasArg(OPT_fstub_unimplemented)) {
    job.push_back("-fstub-unimplemented");
  }
  if (const llvm::opt::Arg *arg = args.getLastArg(
          OPT_Wunselected_message, OPT_Wno_unselected_message)) {
    job.push_back(arg->getAsString(args));
  }
  if (const llvm::opt::Arg *arg = args.getLastArg(
          OPT_Wsingleton_variables, OPT_Wno_singleton_variables)) {
    job.push_back(arg->getAsString(args));
  }
  for (const llvm::opt::Arg *arg : args.filtered(OPT_trace_flag_EQ)) {
    job.push_back(arg->getAsString(args));
  }
  for (const std::string &value : args.getAllArgValues(OPT_mllvm)) {
    job.push_back("-mllvm");
    job.push_back(value);
  }
  for (const std::string &dir : args.getAllArgValues(OPT_I)) {
    job.push_back("-I");
    job.push_back(dir);
  }
  if (!deviceTriple.empty()) {
    job.push_back("-triple");
    job.push_back(deviceTriple.str());
  } else if (const llvm::opt::Arg *arg = args.getLastArg(OPT_target_EQ)) {
    job.push_back("-triple");
    job.push_back(arg->getValue());
  }
  if (const llvm::opt::Arg *arg = args.getLastArg(OPT_O)) {
    job.push_back(arg->getAsString(args));
  }
}

namespace {
// A GPU of --offload-arch=, and the triple its device code is compiled for.
struct OffloadArch {
  std::string arch;
  std::string triple;
  llvm::AMDGPU::GPUKind kind{llvm::AMDGPU::GK_NONE};
};
} // namespace

// The GPUs that --offload-arch= names, or false after reporting an error.
// Each AMD GPU's triple has its subarchitecture, as Clang's and Flang's
// drivers give it: gfx1030's is amdgpu10.30-amd-amdhsa. The GPUs are for
// OpenMP's target regions, with -fopenmp, and for the process kinds that run
// on a GPU, with -fprocess-declarations.
static bool getOffloadArchs(
    const InputArgList &args, std::vector<OffloadArch> &archs) {
  std::vector<std::string> values{args.getAllArgValues(OPT_offload_arch_EQ)};
  if (!values.empty() && !args.hasArg(OPT_fopenmp) &&
      !processDeclarations(args)) {
    const llvm::opt::Arg *last{args.getLastArg(OPT_fprocess_declarations,
        OPT_fno_process_declarations, OPT_fmmc_compatible)};
    reportError(last && last->getOption().matches(OPT_fmmc_compatible)
            ? "--offload-arch needs -fopenmp or process declarations, which "
              "-fmmc-compatible turns off"
            : "--offload-arch needs -fopenmp or -fprocess-declarations");
    return false;
  }
  for (const std::string &value : values) {
    // A target ID, as Clang's: the processor, then features such as
    // gfx90a:xnack-.
    auto [processor, features]{llvm::StringRef{value}.split(':')};
    llvm::AMDGPU::GPUKind kind{llvm::AMDGPU::parseArchAMDGCN(processor)};
    if (kind == llvm::AMDGPU::GK_NONE) {
      reportError("offloading to '" + value +
          "' is not supported yet: only AMD GPUs, such as gfx1030, are");
      return false;
    }
    // Temporary (docs/INPROGRESS.md, A demo: a stencil whose active region
    // moves): features are reported until the device's bitcode carries them
    // as Clang's does, on each function, since the image's link gives LTO
    // only the processor. Code for the processor alone runs with xnack and
    // sramecc either on or off.
    if (!features.empty()) {
      reportError("--offload-arch=" + value +
          ": target features are not supported yet; give the processor "
          "alone, " +
          processor.str() + ", whose code runs with them on or off");
      return false;
    }
    llvm::Triple triple{kOffloadTargetAMDGPU};
    triple.setArch(triple.getArch(), llvm::AMDGPU::getSubArch(kind));
    archs.push_back({value, triple.str(), kind});
  }
  return true;
}

namespace {
// The intermediate files of the jobs. Each is a unique temporary file, which
// the driver removes at the end, or with -save-temps, `<stem>.<suffix>` in
// the directory it names, kept.
class TemporaryFiles {
public:
  // The directory of -save-temps, or false after reporting an error.
  bool Configure(const InputArgList &args) {
    const llvm::opt::Arg *arg{args.getLastArg(OPT_save_temps_EQ)};
    if (!arg) {
      return true;
    }
    llvm::StringRef where{arg->getValue()};
    if (where != "cwd" && where != "obj") {
      reportError("-save-temps=" + where.str() +
          ": expected cwd or obj");
      return false;
    }
    keep_ = true;
    if (where == "obj") {
      dir_ = llvm::sys::path::parent_path(args.getLastArgValue(OPT_o)).str();
    }
    return true;
  }

  // Whether the files are kept (-save-temps).
  bool Kept() const { return keep_; }

  // A file's name, from `stem` and `suffix`.
  std::string Name(llvm::StringRef stem, llvm::StringRef suffix) {
    llvm::SmallString<128> name;
    if (keep_) {
      name = dir_;
      llvm::sys::path::append(name, stem + "." + suffix);
      return name.str().str();
    }
    llvm::sys::fs::getPotentiallyUniqueTempFileName(stem, suffix, name);
    removed_.push_back(name.str().str());
    return removed_.back();
  }

  // A new directory's name, from `stem`, or empty after reporting an error.
  std::string Directory(llvm::StringRef stem) {
    llvm::SmallString<128> name;
    if (keep_) {
      name = dir_;
      llvm::sys::path::append(name, stem);
      if (std::error_code error{llvm::sys::fs::create_directories(name)}) {
        reportError(
            "cannot create " + name.str().str() + ": " + error.message());
        return "";
      }
      return name.str().str();
    }
    if (std::error_code error{
            llvm::sys::fs::createUniqueDirectory(stem, name)}) {
      reportError("cannot create a temporary directory: " + error.message());
      return "";
    }
    directories_.push_back(name.str().str());
    return directories_.back();
  }

  void Remove() {
    for (const std::string &name : removed_) {
      llvm::sys::fs::remove(name);
    }
    for (const std::string &name : directories_) {
      llvm::sys::fs::remove_directories(name);
    }
  }

private:
  bool keep_{false};
  std::string dir_;
  std::vector<std::string> removed_;
  std::vector<std::string> directories_;
};
} // namespace

// The program that links: Clang, beside merkc or else on the PATH (design
// document, "Linking and offloading").
static std::string findLinker(llvm::StringRef executable) {
  std::string clang{findClang(executable)};
  return clang.empty() ? "clang" : clang;
}

// The directory of the compiled standard library and the runtime library:
// lib beside bin/merkc, in the build directory and the installation alike.
static std::string libraryDirectory(llvm::StringRef executable) {
  llvm::SmallString<128> dir{
      llvm::sys::path::parent_path(llvm::sys::path::parent_path(executable))};
  llvm::sys::path::append(dir, "lib");
  return dir.str().str();
}

// The waves a SIMD that the kernel of GPU processes is built for on `gpu`
// when -fgpu-process-waves= does not say, 0 for the backend's choice
// (docs/INPROGRESS.md, Register pressure in GPU processes), as Clang's
// driver chooses a GPU's defaults and gives them to -cc1
// (clang/lib/Driver/ToolChains/AMDGPU.cpp). A kernel's registers are the most
// that any of its code needs, its heaviest loop's body's, and with none set a
// team of 256 threads lets the backend take a whole SIMD's for each lane. On
// gfx90a it then takes AGPRs beyond a SIMD's half of the registers, one wave
// a SIMD. Two keep the half's 256 VGPRs; 3 and 4 make swe-muscl 19 to 88%
// slower than 2 (docs/EXPERIMENTS.md, 3). On gfx1030 caps cost swe-muscl's
// step time (design document, Measurements, Shallow water, second order).
// gfx942 has gfx90a's register file, VGPRs and AGPRs in one of 512 a lane,
// and without a cap went the same way: swe-muscl, swe-sparse and UTS at one
// wave, with AGPRs; with gfx90a's defaults every GPU process kernel of the
// benchmarks and the companion programs has gfx90a's waves, not measured on
// an MI300X yet (static, utils/gpu/gpu-registers.py, 2026-12-07).
static bool isCDNA2Or3(llvm::AMDGPU::GPUKind gpu) {
  return gpu == llvm::AMDGPU::GK_GFX90A || gpu == llvm::AMDGPU::GK_GFX942;
}

static unsigned defaultProcessWaves(llvm::AMDGPU::GPUKind gpu) {
  return isCDNA2Or3(gpu) ? 2 : 0;
}

// Whether the kernel of GPU processes keeps no callee-saved registers on
// `gpu` when neither -fgpu-process-no-callee-saved nor
// -fgpu-process-callee-saved says. Each call of a function such as
// merk_team_loop otherwise saves and restores the registers its callers may
// keep: about 18 us a team loop in swe-muscl on gfx90a, where without them
// its kernels are 24 and 29% faster and nothing measured is slower
// (docs/EXPERIMENTS.md, 3h and 4). On gfx1030 it changed nothing. On gfx942
// it is gfx90a's default too: with the cap of waves above, it is what gives
// swe-muscl's kernel gfx90a's 256 VGPRs, two waves and least scratch (static;
// alone, the cap keeps more scratch). Other GPUs are not measured.
static bool defaultProcessNoCalleeSaved(llvm::AMDGPU::GPUKind gpu) {
  return isCDNA2Or3(gpu);
}

// The options of a device's compile of the kernels of a source's GPU process
// kinds, without OpenMP, for `arch`: the program's -fgpu-process-* options,
// or else the GPU's defaults.
static void addProcessKernelOptions(
    const InputArgList &args, Job &job, const OffloadArch &arch) {
  addFrontendOptions(args, job, arch.triple, /*openMP=*/false);
  job.push_back("-fprocess-kernels");
  if (const llvm::opt::Arg *arg = args.getLastArg(OPT_fgpu_process_waves_EQ)) {
    job.push_back(arg->getAsString(args));
  } else if (unsigned waves{defaultProcessWaves(arch.kind)}) {
    job.push_back("-fgpu-process-waves=" + std::to_string(waves));
  }
  if (const llvm::opt::Arg *arg = args.getLastArg(
          OPT_fgpu_process_no_callee_saved, OPT_fgpu_process_callee_saved)) {
    job.push_back(arg->getAsString(args));
  } else if (defaultProcessNoCalleeSaved(arch.kind)) {
    job.push_back("-fgpu-process-no-callee-saved");
  }
  // The loops that the kinds run across teams keep their directives, of
  // the host's OpenMP version, as a dyn_groupprivate clause needs 6.1.
  if (args.hasArg(OPT_fopenmp)) {
    job.push_back("-fprocess-loops");
    if (const llvm::opt::Arg *arg = args.getLastArg(OPT_fopenmp_version_EQ)) {
      job.push_back(arg->getAsString(args));
    }
  }
}

// The jobs that make the image of `input`'s process kinds that run on a GPU,
// for each of `archs` (docs/INPROGRESS.md, GPU processes without omp target,
// step 4b): the kernels' bitcode, compiled without OpenMP; and the image, a
// shared object that Clang links from it with LTO, with the start object
// that exports what the offload plugin and the runtime look up, the
// device's runtime library, and libc and libm for the GPU, which Clang finds
// beside itself. The link optimizes at the -O given, or else at -O2, as the
// linker wrapper does for OpenMP's device code: AMDGPU's code generation is
// not well tested at -O0. At -O0 and -O1 it fails on a musttail call in
// divergent control flow ("failed to annotate CFG"), which code generation
// makes of a tail call between procedures of the same type (design document,
// LLVM bugs to report), but not in a process's code, whose branches are
// uniform (Lowering.cpp, MarkProcessCodeSingleLane). The host's compile of
// `input` embeds each image with the options that come back. A module without
// such kinds gets an image without kernels, which its host compile leaves out.
static std::vector<std::string> addProcessImageJobs(const InputArgList &args,
    llvm::StringRef executable, const std::string &input,
    const std::vector<OffloadArch> &archs,
    const std::vector<std::string> &moduleDirs, std::vector<Job> &jobs,
    TemporaryFiles &temporaries) {
  llvm::StringRef stem{llvm::sys::path::stem(input)};
  std::string libraryDir{libraryDirectory(executable)};
  std::vector<std::string> embeds;
  for (const OffloadArch &arch : archs) {
    // Bitcode named as an object, which Clang gives to the linker as it is,
    // for LTO, rather than compile it again.
    std::string kernels{
        temporaries.Name((stem + "-" + arch.arch + "-processes").str(), "o")};
    Job device{executable.str(), "-fc1", "-emit-llvm-bc"};
    addProcessKernelOptions(args, device, arch);
    if (!moduleDirs.empty()) {
      device.insert(device.end(),
          {"-device-module-dir", moduleDirs[&arch - archs.data()]});
    }
    device.insert(device.end(), {"-o", kernels, input});
    jobs.push_back(std::move(device));
    std::string image{
        temporaries.Name((stem + "-" + arch.arch + "-processes").str(), "elf")};
    const llvm::opt::Arg *level{args.getLastArg(OPT_O)};
    Job link{findLinker(executable), "--target=amdgcn-amd-amdhsa",
        "-mcpu=" + arch.arch, "-flto",
        level ? level->getAsString(args) : std::string{"-O2"}};
    link.insert(link.end(),
        {kernels, libraryDir + "/merk-process-start-amdgcn.o",
            libraryDir + "/libmerkdevice-amdgcn.a", "-lc", "-lm", "-o", image});
    jobs.push_back(link);
    // With -save-temps, the image's assembly too, which shows each
    // function's registers, stack and spills (utils/gpu/gpu-registers.py):
    // the same link, which lld writes as assembly to the name it is given
    // and .lto.s, here <stem>-<arch>-processes.lto.s beside the image.
    if (temporaries.Kept()) {
      link.back() = llvm::StringRef{image}.drop_back(4).str();
      link.push_back("-Wl,--lto-emit-asm");
      jobs.push_back(std::move(link));
    }
    embeds.push_back("-fembed-process-image=" + arch.arch + ":" + image);
  }
  return embeds;
}

// The jobs that write, for each of `archs`, every Merkurius source's merk
// module as merk bytecode, <module>.merkbc, in a directory of its own for
// each kind of device compile that the program has: of GPU processes'
// kernels, in `processDirs`, and of target regions, in `offloadDirs`, one
// directory for each GPU in order. Each is written as that device compile
// makes the module, without copying the other modules' procedures, which
// the device compiles copy from these (-device-module-dir), so that the
// modules may be written in any order. A module is found by its name, so a
// source must be named after its module, as the module loader finds them.
// False after reporting an error.
// Whether a source declares a process kind that runs on a GPU, an item
// ":- process ... on gpu": only such a source needs process images, so that a
// program without GPU processes does not pay for their compiles and device
// links. A source that cannot be read or lexed, or standard input, is taken
// to, so that its compile reports what is wrong rather than its link.
static bool declaresGpuProcesses(const std::string &input) {
  namespace parser = merkurius::parser;
  if (input == "-") {
    return true;
  }
  parser::AllSources sources;
  std::string error;
  llvm::raw_string_ostream errors{error};
  parser::SourceFile *file{sources.OpenPath(input, errors)};
  if (!file) {
    return true;
  }
  parser::Messages messages;
  parser::TokenSequence sequence{
      parser::Lex(*file, parser::LexerOptions{}, messages)};
  if (messages.AnyFatalError()) {
    return true;
  }
  const std::vector<parser::Token> &tokens{sequence.tokens};
  auto isName{[&](std::size_t i, llvm::StringRef name) {
    return i < tokens.size() && tokens[i].kind == parser::TokenKind::Name &&
        parser::UnquoteSpelling(tokens[i].spelling) == name;
  }};
  bool itemStart{true};
  for (std::size_t i{0}; i < tokens.size(); ++i) {
    if (itemStart && isName(i, ":-") && isName(i + 1, "process")) {
      for (; i < tokens.size() && tokens[i].kind != parser::TokenKind::End;
          ++i) {
        if (isName(i, "on") && isName(i + 1, "gpu")) {
          return true;
        }
      }
    }
    itemStart = i < tokens.size() && tokens[i].kind == parser::TokenKind::End;
  }
  return false;
}

static bool addDeviceModuleJobs(const InputArgList &args,
    llvm::StringRef executable, const std::vector<std::string> &inputs,
    const std::vector<OffloadArch> &archs, bool processImages, bool offload,
    std::vector<std::string> &processDirs,
    std::vector<std::string> &offloadDirs, std::vector<Job> &jobs,
    TemporaryFiles &temporaries) {
  for (const OffloadArch &arch : archs) {
    for (bool processes : {true, false}) {
      if (processes ? !processImages : !offload) {
        continue;
      }
      std::string dir{temporaries.Directory(
          "merk-modules-" + arch.arch + (processes ? "-processes" : ""))};
      if (dir.empty()) {
        return false;
      }
      (processes ? processDirs : offloadDirs).push_back(dir);
      for (const std::string &input : inputs) {
        if (!isMerkuriusSource(input) || input == "-") {
          continue;
        }
        Job job{executable.str(), "-fc1", "-emit-merk-bc",
            "-fno-copy-device-procedures"};
        if (processes) {
          addProcessKernelOptions(args, job, arch);
        } else {
          addFrontendOptions(args, job, arch.triple);
          job.push_back("-fopenmp-is-target-device");
        }
        llvm::SmallString<256> output{dir};
        llvm::sys::path::append(
            output, llvm::sys::path::stem(input) + ".merkbc");
        job.insert(job.end(), {"-o", output.str().str(), input});
        jobs.push_back(std::move(job));
      }
    }
  }
  return true;
}

// The jobs that write each Merkurius source's throw summary,
// <module>.merkthrow, into a directory of their own, which `options` then
// names for the host compiles, from the merk module that the front end
// makes. A module is found by its name, so a source must be named after its
// module. False after reporting an error.
static bool addThrowSummaryJobs(const InputArgList &args,
    llvm::StringRef executable, const std::vector<std::string> &inputs,
    std::vector<std::string> &options, std::vector<Job> &jobs,
    TemporaryFiles &temporaries) {
  std::string dir{temporaries.Directory("merk-throws")};
  if (dir.empty()) {
    return false;
  }
  for (const std::string &input : inputs) {
    if (!isMerkuriusSource(input) || input == "-") {
      continue;
    }
    llvm::StringRef stem{llvm::sys::path::stem(input)};
    llvm::SmallString<256> summary{dir};
    llvm::sys::path::append(summary, stem + ".merkthrow");
    Job job{executable.str(), "-fc1", "-emit-merk"};
    addFrontendOptions(args, job);
    job.insert(job.end(), {"-throw-summary", summary.str().str(), "-o",
                              temporaries.Name(stem, "mlir"), input});
    jobs.push_back(std::move(job));
  }
  options.insert(options.end(), {"-throw-summary-dir", dir});
  return true;
}

// The jobs that compile `input` to the object file `object` with its target
// regions offloaded to `archs`, as Flang's are: the host's bitcode, with its
// offload entries and the options in `hostOptions`; each GPU's, which
// matches them; the GPUs' code in one offload binary; and the host's object
// file, from its bitcode, with the offload binary embedded, for the linker
// wrapper to extract.
static void addOffloadJobs(const InputArgList &args, llvm::StringRef executable,
    const std::string &input, const std::string &object,
    const std::vector<OffloadArch> &archs,
    const std::vector<std::string> &hostOptions,
    const std::vector<std::string> &moduleDirs, std::vector<Job> &jobs,
    TemporaryFiles &temporaries) {
  llvm::StringRef stem{llvm::sys::path::stem(input)};
  std::string offloadTargets{"--offload-targets=" +
      std::string{kOffloadTargetAMDGPU}};
  std::string hostBitcode{temporaries.Name(stem, "bc")};
  Job host{executable.str(), "-fc1", "-emit-llvm-bc"};
  addFrontendOptions(args, host);
  host.insert(host.end(), hostOptions.begin(), hostOptions.end());
  // The module's foreign C's target regions are clang's to compile, for
  // the same GPUs.
  std::string foreignArchs{"-foreign-offload-arch="};
  for (const OffloadArch &arch : archs) {
    foreignArchs += (&arch == archs.data() ? "" : ",") + arch.arch;
  }
  host.insert(
      host.end(), {offloadTargets, foreignArchs, "-o", hostBitcode, input});
  jobs.push_back(std::move(host));
  Job binary{findTool(executable, "llvm-offload-binary")};
  if (binary[0].empty()) {
    binary[0] = "llvm-offload-binary";
  }
  std::string offloadBinary{temporaries.Name(stem, "out")};
  binary.insert(binary.end(), {"-o", offloadBinary});
  for (const OffloadArch &arch : archs) {
    std::string deviceBitcode{
        temporaries.Name((stem + "-" + arch.arch).str(), "bc")};
    Job device{executable.str(), "-fc1", "-emit-llvm-bc"};
    addFrontendOptions(args, device, arch.triple);
    if (!moduleDirs.empty()) {
      device.insert(device.end(),
          {"-device-module-dir", moduleDirs[&arch - archs.data()]});
    }
    device.insert(device.end(),
        {"-fopenmp-is-target-device", "-fopenmp-host-ir-file-path",
            hostBitcode, "-o", deviceBitcode, input});
    jobs.push_back(std::move(device));
    binary.push_back("--image=file=" + deviceBitcode + ",triple=" +
        arch.triple + ",arch=" + arch.arch + ",kind=openmp");
  }
  jobs.push_back(std::move(binary));
  Job embed{executable.str(), "-fc1", "-emit-obj"};
  addFrontendOptions(args, embed);
  embed.insert(embed.end(),
      {"-fembed-offload-object=" + offloadBinary, offloadTargets, "-o", object,
          "-x", "ir", hostBitcode});
  jobs.push_back(std::move(embed));
}

// The jobs for the command line, or false after reporting an error: with
// -E, -S or -c, one -fc1 job per source; otherwise one per source, writing
// a temporary object file, and a link of the objects with the runtime
// library. With --offload-arch= and -fopenmp, each source's object file comes
// from the offload jobs instead; with --offload-arch= and
// -fprocess-declarations, the images of its GPU process kinds come first.
// `temporaries` names the intermediate files.
static bool buildJobs(const InputArgList &args, llvm::StringRef executable,
    std::vector<Job> &jobs, TemporaryFiles &temporaries) {
  std::vector<std::string> inputs{args.getAllArgValues(OPT_INPUT)};
  if (inputs.empty()) {
    reportError("no input files");
    return false;
  }
  std::vector<std::string> hostCPUOptions;
  if (!getHostCPUOptions(args, hostCPUOptions)) {
    return false;
  }
  bool preprocess{args.hasArg(OPT_E)};
  bool assemble{!preprocess && args.hasArg(OPT_S)};
  bool compile{!preprocess && !assemble && args.hasArg(OPT_c)};
  bool link{!preprocess && !assemble && !compile};
  llvm::StringRef output{args.getLastArgValue(OPT_o)};
  unsigned sources{0};
  for (const std::string &input : inputs) {
    sources += isMerkuriusSource(input);
  }
  if (!output.empty() && !link && sources > 1) {
    reportError("cannot specify -o when generating multiple output files");
    return false;
  }
  std::vector<OffloadArch> archs;
  if (!getOffloadArchs(args, archs)) {
    return false;
  }
  bool offload{!archs.empty() && !preprocess && args.hasArg(OPT_fopenmp)};
  if (offload && assemble) {
    reportError("-S with --offload-arch is not supported yet");
    return false;
  }
  // The sources whose GPU process kinds need images; other sources' device
  // modules are still made for them, as the kinds' code may call theirs.
  llvm::StringSet<> gpuKindSources;
  if (!archs.empty() && !preprocess && processDeclarations(args)) {
    for (const std::string &input : inputs) {
      if (isMerkuriusSource(input) && declaresGpuProcesses(input)) {
        gpuKindSources.insert(input);
      }
    }
  }
  bool processImages{!gpuKindSources.empty()};
  // Without -fopenmp, --offload-arch= is only for GPU process kinds.
  if (!archs.empty() && !preprocess && !processImages &&
      !args.hasArg(OPT_fopenmp)) {
    llvm::WithColor::warning(llvm::errs(), "merkc")
        << "--offload-arch has no effect: no source declares a process kind "
           "that runs on a GPU, and -fopenmp is not given\n";
  }
  // With several sources, each one's device code may call the others'
  // procedures, which its device compile copies from their merk bytecode,
  // as it copies the library's: for each GPU, every source's merk module
  // as its device compile makes it, before any device compile reads them.
  std::vector<std::string> processModuleDirs, offloadModuleDirs;
  if (sources > 1 && (processImages || offload) &&
      !addDeviceModuleJobs(args, executable, inputs, archs, processImages,
          offload, processModuleDirs, offloadModuleDirs, jobs, temporaries)) {
    return false;
  }
  // Other modules' throw summaries, by which a host compile removes a try
  // around a call that cannot throw: the library's, and, with several
  // sources, each source's, which jobs before the compiles write.
  std::vector<std::string> throwOptions;
  if (!preprocess && !args.hasArg(OPT_fno_throw_summaries)) {
    // Beside the library's modules, lib/merkurius, or in -library-dir.
    std::string modules{args.getLastArgValue(OPT_library_dir).str()};
    if (modules.empty()) {
      modules = libraryDirectory(executable) + "/merkurius";
    }
    throwOptions = {"-throw-summary-dir", modules};
    if (sources > 1 &&
        !addThrowSummaryJobs(args, executable, inputs, throwOptions, jobs,
            temporaries)) {
      return false;
    }
  }
  bool ok{true};
  std::vector<std::string> objects;
  for (const std::string &input : inputs) {
    if (link && isLinkerInput(input)) {
      objects.push_back(input);
      continue;
    }
    if (!isMerkuriusSource(input)) {
      reportError("'" + input + "' is not a Merkurius source file (.m)");
      ok = false;
      continue;
    }
    std::vector<std::string> hostOptions{hostCPUOptions};
    hostOptions.insert(
        hostOptions.end(), throwOptions.begin(), throwOptions.end());
    if (const llvm::opt::Arg *arg = args.getLastArg(OPT_throw_summary)) {
      hostOptions.insert(hostOptions.end(), {"-throw-summary", arg->getValue()});
    }
    if (gpuKindSources.contains(input)) {
      std::vector<std::string> images{addProcessImageJobs(args, executable,
          input, archs, processModuleDirs, jobs, temporaries)};
      hostOptions.insert(hostOptions.end(), images.begin(), images.end());
    }
    if (offload) {
      std::string object{link ? temporaries.Name(
                                    llvm::sys::path::stem(input), "o")
              : !output.empty()
              ? output.str()
              : (llvm::sys::path::stem(input) + ".o").str()};
      if (link) {
        objects.push_back(object);
      }
      addOffloadJobs(args, executable, input, object, archs, hostOptions,
          offloadModuleDirs, jobs, temporaries);
      continue;
    }
    Job job{executable.str(), "-fc1"};
    if (preprocess) {
      job.push_back("-E");
    } else if (assemble) {
      job.push_back("-S");
    } else {
      job.push_back("-emit-obj");
    }
    addFrontendOptions(args, job);
    job.insert(job.end(), hostOptions.begin(), hostOptions.end());
    std::string jobOutput{link ? "" : output.str()};
    if (link) {
      jobOutput = temporaries.Name(llvm::sys::path::stem(input), "o");
      objects.push_back(jobOutput);
    }
    if (!jobOutput.empty()) {
      job.push_back("-o");
      job.push_back(jobOutput);
    }
    job.push_back(input);
    jobs.push_back(std::move(job));
  }
  if (ok && link) {
    // The standard library's foreign code may call C's maths library.
    std::string libraryDir{libraryDirectory(executable)};
    Job job{findLinker(executable)};
    // -v shows the link's own jobs too, such as the linker wrapper's for
    // the GPUs' code, as Flang's -v does.
    if (args.hasArg(OPT_v)) {
      job.push_back("-v");
    }
    // Clang keeps the link's own intermediate files, such as the linker
    // wrapper's for the GPUs' code: the device link's LTO stages and its
    // image.
    if (const llvm::opt::Arg *arg = args.getLastArg(OPT_save_temps_EQ)) {
      job.push_back("-save-temps=" + std::string{arg->getValue()});
    }
    if (const llvm::opt::Arg *arg = args.getLastArg(OPT_target_EQ)) {
      job.push_back(arg->getAsString(args));
    }
    // OpenMP links as Clang does with -fopenmp, which adds the OpenMP
    // runtime library, and with --offload-arch=, which runs the linker
    // wrapper, which links the GPUs' code, and adds the offloading
    // libraries.
    if (args.hasArg(OPT_fopenmp)) {
      job.push_back("-fopenmp");
    }
    if (offload) {
      std::string offloadArch{"--offload-arch="};
      for (const OffloadArch &arch : archs) {
        offloadArch += (&arch == &archs.front() ? "" : ",") + arch.arch;
      }
      job.push_back(offloadArch);
      // The linker wrapper compiles the GPUs' code at the -O given, or else
      // at -O2, as Clang's and Flang's links do with the compile's -O.
      if (const llvm::opt::Arg *arg = args.getLastArg(OPT_O)) {
        job.push_back(arg->getAsString(args));
      }
      // The device's runtime, which target regions call to send and
      // receive, goes into the device image, as the linker wrapper links
      // the OpenMP device runtime. Only AMD GPUs are offloaded to so far.
      job.push_back("-Xoffload-linker-amdgcn-amd-amdhsa");
      job.push_back(libraryDir + "/libmerkdevice-amdgcn.a");
      // A kernel with statements around a parallel region stays generic:
      // OpenMPOpt's guarded SPMD form of one faults at address 0 when a value
      // read from memory before the region reaches it through a call
      // (test/CodeGen/omp-target-parallel-do.m).
      job.push_back("-Xoffload-linker-amdgcn-amd-amdhsa");
      job.push_back("-mllvm=-openmp-opt-disable-spmdization");
    }
    job.push_back("-o");
    job.push_back(output.empty() ? "a.out" : output.str());
    job.insert(job.end(), objects.begin(), objects.end());
    for (const std::string &dir : args.getAllArgValues(OPT_L)) {
      job.push_back("-L" + dir);
    }
    job.push_back("-L" + libraryDir);
    // The user's libraries, after the objects that use them.
    for (const std::string &library : args.getAllArgValues(OPT_l)) {
      job.push_back("-l" + library);
    }
    if (const llvm::opt::Arg *arg = args.getLastArg(OPT_fuse_ld_EQ)) {
      job.push_back(arg->getAsString(args));
    }
    // With -frtlib-add-rpath the program finds the runtime libraries it
    // loads, such as LLVM's offload library and OpenMP's, in the directory
    // Clang records: the target's under the install's lib. Only when asked,
    // as Clang and Flang; otherwise LD_LIBRARY_PATH names it.
    if (args.hasFlag(OPT_frtlib_add_rpath, OPT_fno_rtlib_add_rpath, false)) {
      job.push_back("-frtlib-add-rpath");
    }
    // The stack maps hold code addresses in a read-only section, which a
    // position-independent executable could only relocate at startup.
    job.push_back("-no-pie");
    // A build id names the binary, which nodes compare before they share
    // memory directly (runtime/machine.cpp; docs/INPROGRESS.md, Direct sends
    // between the nodes of one machine).
    job.push_back("-Wl,--build-id=sha1");
    job.push_back("-lmerkstd");
    job.push_back("-lmerkrt");
    // The runtime loads and launches GPU processes' kernels through LLVM's
    // offload library (runtime/gpu-processes.cpp), which -L must find when
    // it is not beside Clang.
    if (processImages) {
      job.push_back("-lLLVMOffload");
    }
    job.push_back("-lm");
#ifdef MERKURIUS_COVERAGE
    // A build with MERKURIUS_COVERAGE instruments the runtime, which then
    // needs clang's profile runtime, which this adds.
    job.push_back("-fprofile-instr-generate");
#endif
    jobs.push_back(std::move(job));
  }
  return ok;
}

static int runJob(const Job &job) {
  llvm::SmallVector<llvm::StringRef> argv(job.begin(), job.end());
  std::string errMsg;
  int rc{llvm::sys::ExecuteAndWait(argv[0], argv, /*Env=*/std::nullopt,
      /*Redirects=*/{}, /*SecondsToWait=*/0, /*MemoryLimit=*/0, &errMsg)};
  if (rc < 0) {
    reportError("unable to execute '" + job[0] + "': " + errMsg);
  }
  return rc;
}

int main(int argc, const char **argv) {
  llvm::InitLLVM initLLVM(argc, argv);
  llvm::ArrayRef<const char *> args(argv, argc);

  if (args.size() >= 2 && llvm::StringRef(args[1]) == "-fc1") {
    return fc1_main(args.drop_front(2));
  }

  std::optional<InputArgList> parsed{
      parseArgs(args.drop_front(), DriverOption)};
  if (!parsed) {
    return 1;
  }
  std::string executable{getExecutablePath(args[0])};

  if (parsed->hasArg(OPT_help)) {
    getDriverOptTable().printHelp(llvm::outs(), "merkc [options] file...",
        "Merkurius compiler", /*ShowHidden=*/false, /*ShowAllAliases=*/false,
        llvm::opt::Visibility(DriverOption));
    return 0;
  }
  if (parsed->hasArg(OPT_version)) {
    printVersion(llvm::outs(), executable);
    return 0;
  }

  bool printOnly{parsed->hasArg(OPT__HASH_HASH_HASH)};
  bool verbose{parsed->hasArg(OPT_v)};
  if (printOnly || verbose) {
    printVersion(llvm::errs(), executable);
    if (!parsed->hasArg(OPT_INPUT)) {
      return 0;
    }
  }

  std::vector<Job> jobs;
  TemporaryFiles temporaries;
  if (!temporaries.Configure(*parsed) ||
      !buildJobs(*parsed, executable, jobs, temporaries)) {
    return 1;
  }
  int result{0};
  for (const Job &job : jobs) {
    if (printOnly || verbose) {
      printJob(llvm::errs(), job);
    }
    if (!printOnly && runJob(job) != 0) {
      result = 1;
      break;
    }
  }
  temporaries.Remove();
  return result;
}
