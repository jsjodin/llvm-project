//===-- runtime/exception.cpp - Exceptions --------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Exceptions (docs/INPROGRESS.md, Exceptions). A try is a closure call of
// one of the entries below, which keeps a handler in its frame, on the
// process's list, and calls the goal; a throw jumps to the innermost
// handler, dropping the frames above it whole, as they hold nothing the
// collector needs. What else they hold is a target data region's device
// mappings, which a throw releases on its way (merk_target_data_push). An
// uncaught exception is reported as
// mmc's programs report it, and ends the process, or the program in main.
// The library's own errors, such as that of a division by zero, are not
// thrown as values yet, and nothing catches them.
//
//===----------------------------------------------------------------------===//

#include "copy.h"
#include "data_region.h"
#include "descriptor.h"
#include "fragment.h"
#include "process.h"
#include "trail.h"
#include "walk.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

extern "C" int omp_get_level(void) __attribute__((weak));
extern "C" void __tgt_target_data_end_mapper(void *, std::int64_t,
    std::int32_t, void **, void **, std::int64_t *, std::int64_t *, void **,
    void **) __attribute__((weak));

namespace merkurius::runtime {

// In the frame of a try's entry, at its stack pointer, where a throw puts the
// stack pointer back. The layout is the entries' (below).
struct TryFrame {
  TryFrame *previous;
  void *framePointer;
  void *resume;
  // The OpenMP level it was made at: a throw at another, inside a parallel
  // region that the goal started, cannot leave the region. An iteration of a
  // parallel loop catches with a frame of its own, made at the region's
  // level by merk_try_iteration.
  std::int32_t level;
  // The trail marks live when it was made. A throw releases those that
  // began after it, which the goal's conditions, disjunctions and choice
  // points took and the jump passes by: without that a process's trail
  // would keep a mark live, and trail every later binding, for the rest of
  // its life. Undoing the goal's bindings is code generation's, which takes
  // a mark around the try when the goal may bind an older variable
  // (MLIRGenCalls.cpp, Try).
  std::uint32_t marks;
  std::uint32_t mxcsr;
  std::uint16_t control;
};

// The entries (below) write these, and keep 40 bytes for the frame.
static_assert(offsetof(TryFrame, framePointer) == 8);
static_assert(offsetof(TryFrame, resume) == 16);
static_assert(offsetof(TryFrame, mxcsr) == 32);
static_assert(offsetof(TryFrame, control) == 36);
static_assert(sizeof(TryFrame) <= 40);

} // namespace merkurius::runtime

using namespace merkurius::runtime;

namespace {

// The tries of a thread that runs no process, as a parallel region's team
// threads.
thread_local TryFrame *threadTries{nullptr};

TryFrame *&Tries() {
  Process *process{CurrentProcess()};
  return process ? process->tries : threadTries;
}

std::int64_t Level() { return omp_get_level ? omp_get_level() : 0; }

// The target data regions of a thread that runs no process.
thread_local DataRegion *threadDataRegions{nullptr};

DataRegion *&DataRegions() {
  Process *process{CurrentProcess()};
  return process ? process->dataRegions : threadDataRegions;
}

// Ends a region a throw leaves: each array's mapping is released, as the
// region's end would, but nothing is copied back, since the goal's results
// are dropped. Without libomptarget nothing was mapped.
void Release(const DataRegion &region) {
  if (!__tgt_target_data_end_mapper || region.count <= 0) {
    return;
  }
  auto count{static_cast<std::size_t>(region.count)};
  auto **pointers{static_cast<void **>(std::malloc(count * sizeof(void *)))};
  auto *sizes{
      static_cast<std::int64_t *>(std::malloc(count * sizeof(std::int64_t)))};
  auto *types{static_cast<std::int64_t *>(
      std::calloc(count, sizeof(std::int64_t)))};
  if (!pointers || !sizes || !types) {
    std::abort();
  }
  for (std::size_t i{0}; i < count; ++i) {
    pointers[i] = region.arrays[i].pointer;
    sizes[i] = region.arrays[i].bytes;
  }
  __tgt_target_data_end_mapper(nullptr, region.device,
      static_cast<std::int32_t>(count), pointers, pointers, sizes, types,
      nullptr, nullptr);
  std::free(types);
  std::free(sizes);
  std::free(pointers);
}

// Releases the regions that started while `frame` was the innermost try,
// which a throw to it, or past it, leaves.
void LeaveDataRegions(TryFrame *frame) {
  DataRegion *&regions{DataRegions()};
  while (regions && regions->innermost == frame) {
    DataRegion *region{regions};
    regions = region->previous;
    Release(*region);
  }
}

} // namespace

// Not in the anonymous namespace, as process.cpp calls it.
void merkurius::runtime::LeaveAllDataRegions(Process *process) {
  while (DataRegion *region{process->dataRegions}) {
    process->dataRegions = region->previous;
    Release(*region);
  }
}

extern "C" [[noreturn]] void merk_uncaught_exception(const char *exception);

extern "C" void merk_try_push(TryFrame *frame) {
  TryFrame *&tries{Tries()};
  frame->previous = tries;
  frame->level = static_cast<std::int32_t>(Level());
  frame->marks =
      merk_trail ? static_cast<std::uint32_t>(merk_trail->live) : 0;
  tries = frame;
}

extern "C" void merk_try_pop(TryFrame *frame) { Tries() = frame->previous; }

// A target data region starts and ends: code generation calls these just
// before and just after its omp.target_data.
extern "C" void merk_target_data_push(DataRegion *region) {
  DataRegion *&regions{DataRegions()};
  region->previous = regions;
  region->innermost = Tries();
  regions = region;
}

extern "C" void merk_target_data_pop(DataRegion *region) {
  DataRegions() = region->previous;
}

// The exception's value and its type_info are for the report if nothing
// catches it: mmc writes a software_error's text after "Software Error: ",
// and any other value as io.write does.
extern "C" [[noreturn]] void merk_throw(
    Word univ, Word typeInfo, Word value) {
  TryFrame *&tries{Tries()};
  TryFrame *frame{tries};
  LeaveDataRegions(frame);
  if (!frame || frame->level != Level()) {
    // The text is also the reason a monitor of the process sees, failed(Text).
    char *text{nullptr};
    std::size_t size{0};
    std::FILE *stream{open_memstream(&text, &size)};
    if (!stream) {
      std::abort();
    }
    const auto *ctor{reinterpret_cast<const TypeCtor *>(typeInfo)};
    bool softwareError{(typeInfo & kTagMask) == 0 &&
        std::strcmp(ctor->module, "exception") == 0 &&
        std::strcmp(ctor->name, "software_error") == 0};
    if (softwareError) {
      std::fprintf(stream, "Software Error: %s",
          reinterpret_cast<const char *>(value));
    } else {
      WriteValue(stream, typeInfo, value);
    }
    std::fclose(stream);
    merk_uncaught_exception(text);
  }
  tries = frame->previous;
  // As merk_open_trail_release(frame->marks), which a program without open
  // terms does not link.
  if (MerkTrail *trail{merk_trail}; trail && trail->live > frame->marks) {
    trail->live = frame->marks;
    if (frame->marks == 0) {
      trail->top = 0;
    }
  }
#if defined(__x86_64__)
  __asm__ volatile("movq %0, %%rsp\n\t"
                   "movq %1, %%rbp\n\t"
                   "jmpq *%2"
                   :
                   : "c"(frame), "d"(frame->framePointer), "S"(frame->resume),
                   "a"(univ)
                   : "memory");
  __builtin_unreachable();
#else
  // Temporary (docs/INPROGRESS.md, Exceptions, step 3): a try on another
  // target, as a GPU, which has no entries yet, makes no TryFrame.
  std::abort();
#endif
}

// The descriptors of the library's own errors, software_error, domain_error
// and index_out_of_bounds, which exception.m's foreign code lists. Weak: a
// program that never calls try does not link exception.m, and nothing
// catches its errors.
extern "C" const Word merk_library_error_types[] __attribute__((weak));

namespace {

// A quoted string as mmc writes it, from after its opening quote to before
// its closing one, into a string of its own. False if it is not one.
bool Unquote(const char *from, const char *end, char *&text) {
  text = static_cast<char *>(std::malloc(end - from + 1));
  char *to{text};
  while (from < end) {
    char c{*from++};
    if (c == '\\') {
      if (from == end) {
        return false;
      }
      c = *from++;
      c = c == 'n' ? '\n' : c == 't' ? '\t' : c;
    }
    *to++ = c;
  }
  *to = '\0';
  return true;
}

} // namespace

// An error of the library's own, with its text as mmc reports it uncaught:
// "Software Error: " and the message, domain_error("message"), or
// index_out_of_bounds("message"). It is thrown as that value, so that a try
// catches it; if it is none of them, or the program links no try, it is
// reported. Code generation's checks call it (merk.throw_if), and the
// library's C, from Merkurius code, which holds no lock a jump would leave
// held, as a call from the runtime's own C++ may. The univ's cell and the
// message are outside the heap, which the collector neither moves nor
// frees: an error's few bytes are not given back.
extern "C" [[noreturn]] void merk_library_error(const char *text) {
  static constexpr char kSoftware[]{"Software Error: "};
  static constexpr char kDomain[]{"domain_error(\""};
  static constexpr char kIndex[]{"index_out_of_bounds(\""};
  if (!merk_library_error_types) {
    merk_uncaught_exception(text);
  }
  std::size_t length{std::strlen(text)};
  Word type{0};
  char *message{nullptr};
  if (std::strncmp(text, kSoftware, sizeof kSoftware - 1) == 0) {
    type = merk_library_error_types[0];
    message = strdup(text + sizeof kSoftware - 1);
  } else {
    for (int kind{1}; kind <= 2; ++kind) {
      const char *prefix{kind == 1 ? kDomain : kIndex};
      std::size_t size{std::strlen(prefix)};
      if (length >= size + 2 && std::strncmp(text, prefix, size) == 0 &&
          std::strcmp(text + length - 2, "\")") == 0 &&
          Unquote(text + size, text + length - 2, message)) {
        type = merk_library_error_types[kind];
        break;
      }
    }
  }
  if (!type) {
    merk_uncaught_exception(text);
  }
  auto *univ{static_cast<Word *>(std::malloc(2 * sizeof(Word)))};
  univ[0] = type;
  univ[1] = reinterpret_cast<Word>(message);
  merk_throw(reinterpret_cast<Word>(univ), type, univ[1]);
}

// A type's name, as mmc writes a type: its constructor qualified by its
// module, but for the builtin module's, and its arguments; cut short at the
// buffer's end. The runtime has no C++ library, so no std::string.
namespace {
struct NameBuffer {
  char text[1024];
  std::size_t length{0};
  void Append(const char *s) {
    for (; *s && length + 1 < sizeof text; ++s) {
      text[length++] = *s;
    }
    text[length] = '\0';
  }
};
} // namespace

static void AppendTypeName(NameBuffer &out, Word typeInfo, int depth) {
  if (depth > 64) {
    out.Append("...");
    return;
  }
  Type type{Resolve(typeInfo, nullptr)};
  const TypeCtor *ctor{type.ctor};
  std::size_t count{ctor->arity};
  if ((typeInfo & kTagMask) == 1 &&
      (ctor->kind == Tuple || ctor->kind == Closure)) {
    count = reinterpret_cast<const Word *>(typeInfo - 1)[1];
  }
  if (ctor->kind == Tuple) {
    out.Append("{");
  } else {
    if (ctor->module && *ctor->module &&
        std::strcmp(ctor->module, "builtin") != 0) {
      out.Append(ctor->module);
      out.Append(".");
    }
    out.Append(ctor->name);
    if (count == 0) {
      return;
    }
    out.Append("(");
  }
  for (std::size_t i{0}; i < count; ++i) {
    if (i != 0) {
      out.Append(", ");
    }
    AppendTypeName(out, type.environment.arguments[i], depth + 1);
  }
  out.Append(ctor->kind == Tuple ? "}" : ")");
}

// merk_library_error, with the name of the type of `typeInfo` in place of
// the first %T of the text (merk.throw_if with a type_info).
extern "C" [[noreturn]] void merk_library_error_typed(
    const char *text, Word typeInfo) {
  NameBuffer name;
  AppendTypeName(name, typeInfo, 0);
  const char *at{std::strstr(text, "%T")};
  if (!at) {
    merk_library_error(text);
  }
  std::size_t before{static_cast<std::size_t>(at - text)};
  std::size_t after{std::strlen(at + 2)};
  // Outside the heap, as merk_library_error's message: not given back.
  auto *message{
      static_cast<char *>(std::malloc(before + name.length + after + 1))};
  std::memcpy(message, text, before);
  std::memcpy(message + before, name.text, name.length);
  std::memcpy(message + before + name.length, at + 2, after + 1);
  merk_library_error(message);
}

#if defined(__x86_64__)

// The entries of a try, which the library calls as closures: in the tail
// calling convention, with the closure, the goal and, for try_io, the io
// state's word, and giving back words in rax, rdx and rcx.
// - merk_try_det: a det or cc_multi pred(out); gives the value and the
//   exception, a univ, or 0 if none.
// - merk_try_semidet: a semidet or cc_nondet pred(out); gives 0, 1 if the
//   goal failed, or 2 if it threw, then the value, or 0, and the exception.
// - merk_try_io: a det or cc_multi pred(out, di, uo); gives the value, the
//   exception, or 0, and the io state's word.
// A callee in the tail calling convention pops 8 bytes above its return
// address, which its caller gives back after the call, as the stack stays
// aligned to 16 bytes: so an entry returns with ret $8, and calls the goal
// with an unused 8 bytes under the TryFrame, which the goal may write.
// Each keeps its frame pointer, as a Merkurius frame does, so that the
// collector's walk goes from the goal's frames through this one to the
// caller's (roots.cpp, kTryReturns), and saves every callee-saved register,
// which a throw gets back from here. The TryFrame is at the stack pointer,
// 80 bytes below the frame pointer, under the five registers.
#define MERK_TRY_ENTRY(name, resume)                                           \
  "    .p2align 4\n"                                                           \
  "    .globl " #name "\n"                                                     \
  "    .hidden " #name "\n"                                                    \
  "    .type " #name ", @function\n"                                           \
  #name ":\n"                                                                  \
  "    pushq %rbp\n"                                                           \
  "    movq %rsp, %rbp\n"                                                      \
  "    pushq %rbx\n"                                                           \
  "    pushq %r12\n"                                                           \
  "    pushq %r13\n"                                                           \
  "    pushq %r14\n"                                                           \
  "    pushq %r15\n"                                                           \
  "    subq $40, %rsp\n"                                                       \
  "    movq %rsi, %r12\n"                                                      \
  "    movq %rdx, %r13\n"                                                      \
  "    movq %rbp, 8(%rsp)\n"                                                   \
  "    leaq " #resume "(%rip), %rax\n"                                         \
  "    movq %rax, 16(%rsp)\n"                                                  \
  "    stmxcsr 32(%rsp)\n"                                                     \
  "    fnstcw 36(%rsp)\n"                                                      \
  "    movq %rsp, %rdi\n"                                                      \
  "    callq merk_try_push\n"                                                  \
  "    movq %r12, %rdi\n"                                                      \
  "    movq %r13, %rsi\n"                                                      \
  "    subq $16, %rsp\n"                                                       \
  "    callq *(%rdi)\n"                                                        \
  "    .globl " #name "_return\n"                                              \
  "    .hidden " #name "_return\n"                                             \
  #name "_return:\n"                                                           \
  "    leaq -80(%rbp), %rsp\n"

#define MERK_TRY_RESUME(resume)                                                \
  #resume ":\n"                                                                \
  "    ldmxcsr 32(%rsp)\n"                                                     \
  "    fldcw 36(%rsp)\n"

#define MERK_TRY_EPILOGUE(name)                                                \
  "1:\n"                                                                       \
  "    leaq -40(%rbp), %rsp\n"                                                 \
  "    popq %r15\n"                                                            \
  "    popq %r14\n"                                                            \
  "    popq %r13\n"                                                            \
  "    popq %r12\n"                                                            \
  "    popq %rbx\n"                                                            \
  "    popq %rbp\n"                                                            \
  "    ret $8\n"                                                               \
  "    .size " #name ", .-" #name "\n"

__asm__("    .text\n"
        // The value in rax.
        MERK_TRY_ENTRY(merk_try_det, .Lmerk_try_det_resume)
        "    movq %rax, %r12\n"
        "    movq %rsp, %rdi\n"
        "    callq merk_try_pop\n"
        "    movq %r12, %rax\n"
        "    xorl %edx, %edx\n"
        "    jmp 1f\n"
        MERK_TRY_RESUME(.Lmerk_try_det_resume)
        "    movq %rax, %rdx\n"
        "    xorl %eax, %eax\n"
        MERK_TRY_EPILOGUE(merk_try_det)

        // Whether it succeeded in al, the value in rdx.
        MERK_TRY_ENTRY(merk_try_semidet, .Lmerk_try_semidet_resume)
        "    movq %rdx, %r12\n"
        "    movl %eax, %r13d\n"
        "    movq %rsp, %rdi\n"
        "    callq merk_try_pop\n"
        "    xorl %ecx, %ecx\n"
        "    testb $1, %r13b\n"
        "    jz 2f\n"
        "    xorl %eax, %eax\n"
        "    movq %r12, %rdx\n"
        "    jmp 1f\n"
        "2:\n"
        "    movl $1, %eax\n"
        "    xorl %edx, %edx\n"
        "    jmp 1f\n"
        MERK_TRY_RESUME(.Lmerk_try_semidet_resume)
        "    movq %rax, %rcx\n"
        "    movl $2, %eax\n"
        "    xorl %edx, %edx\n"
        MERK_TRY_EPILOGUE(merk_try_semidet)

        // The value in rax, the io state's word in rdx.
        MERK_TRY_ENTRY(merk_try_io, .Lmerk_try_io_resume)
        "    movq %rax, %r12\n"
        "    movq %rdx, %r13\n"
        "    movq %rsp, %rdi\n"
        "    callq merk_try_pop\n"
        "    movq %r12, %rax\n"
        "    xorl %edx, %edx\n"
        "    movq %r13, %rcx\n"
        "    jmp 1f\n"
        MERK_TRY_RESUME(.Lmerk_try_io_resume)
        "    movq %rax, %rdx\n"
        "    xorl %eax, %eax\n"
        "    xorl %ecx, %ecx\n"
        MERK_TRY_EPILOGUE(merk_try_io)

        // merk_try_nondet: a nondet or multi pred(out), for try_all, called
        // as a nondet closure, with the closure, the goal, the continuation
        // and its environment. It calls the goal with merk_try_nondet_solution
        // as the continuation and, as its environment, the continuation and
        // the environment it was given, stored above the TryFrame. Each
        // solution goes on to the continuation as (0, the value, 0), with the
        // TryFrame still on the list; if the goal throws, the exception goes
        // as (1, 0, the univ), in a tail call, and the goal gives no more.
        // The continuation's flag, whether to stop, comes back in al. An
        // exception that the continuation throws is caught here too, so its
        // caller's continuation must not throw, as try_all's does not: it
        // only adds the solution to the list (exception.m).
        "    .p2align 4\n"
        "    .globl merk_try_nondet\n"
        "    .hidden merk_try_nondet\n"
        "    .type merk_try_nondet, @function\n"
        "merk_try_nondet:\n"
        "    pushq %rbp\n"
        "    movq %rsp, %rbp\n"
        "    pushq %rbx\n"
        "    pushq %r12\n"
        "    pushq %r13\n"
        "    pushq %r14\n"
        "    pushq %r15\n"
        "    subq $56, %rsp\n"
        "    movq %rsi, %r12\n"
        "    movq %rdx, 40(%rsp)\n"
        "    movq %rcx, 48(%rsp)\n"
        "    movq %rbp, 8(%rsp)\n"
        "    leaq .Lmerk_try_nondet_resume(%rip), %rax\n"
        "    movq %rax, 16(%rsp)\n"
        "    stmxcsr 32(%rsp)\n"
        "    fnstcw 36(%rsp)\n"
        "    movq %rsp, %rdi\n"
        "    callq merk_try_push\n"
        "    movq %r12, %rdi\n"
        "    leaq merk_try_nondet_solution(%rip), %rsi\n"
        "    leaq 40(%rsp), %rdx\n"
        "    subq $16, %rsp\n"
        "    callq *(%rdi)\n"
        "    .globl merk_try_nondet_return\n"
        "    .hidden merk_try_nondet_return\n"
        "merk_try_nondet_return:\n"
        "    leaq -96(%rbp), %rsp\n"
        "    movl %eax, %r13d\n"
        "    movq %rsp, %rdi\n"
        "    callq merk_try_pop\n"
        "    movl %r13d, %eax\n"
        "    leaq -40(%rbp), %rsp\n"
        "    popq %r15\n"
        "    popq %r14\n"
        "    popq %r13\n"
        "    popq %r12\n"
        "    popq %rbx\n"
        "    popq %rbp\n"
        "    ret $8\n"
        ".Lmerk_try_nondet_resume:\n"
        "    ldmxcsr 32(%rsp)\n"
        "    fldcw 36(%rsp)\n"
        "    movq 40(%rsp), %r10\n"
        "    movq 48(%rsp), %rdi\n"
        "    movl $1, %esi\n"
        "    xorl %edx, %edx\n"
        "    movq %rax, %rcx\n"
        "    leaq -40(%rbp), %rsp\n"
        "    popq %r15\n"
        "    popq %r14\n"
        "    popq %r13\n"
        "    popq %r12\n"
        "    popq %rbx\n"
        "    popq %rbp\n"
        "    jmpq *%r10\n"
        "    .size merk_try_nondet, .-merk_try_nondet\n"

        // A solution of merk_try_nondet's goal, which goes on to the
        // continuation in its environment, as a tail call.
        "    .p2align 4\n"
        "    .type merk_try_nondet_solution, @function\n"
        "merk_try_nondet_solution:\n"
        "    movq %rsi, %rdx\n"
        "    movq (%rdi), %r10\n"
        "    movq 8(%rdi), %rdi\n"
        "    xorl %esi, %esi\n"
        "    xorl %ecx, %ecx\n"
        "    jmpq *%r10\n"
        "    .size merk_try_nondet_solution, .-merk_try_nondet_solution\n");

extern "C" void merk_try_det(void);
extern "C" void merk_try_semidet(void);
extern "C" void merk_try_io(void);
extern "C" void merk_try_nondet(void);

// The entries as closures of nothing captured: a closure's cell has its
// entry's code, then the layout of what it captured, which a cell outside
// the heap does not need, as the collector neither moves nor reads it.
extern "C" const Word merk_try_det_closure[2]{
    reinterpret_cast<Word>(&merk_try_det), 0};
extern "C" const Word merk_try_semidet_closure[2]{
    reinterpret_cast<Word>(&merk_try_semidet), 0};
extern "C" const Word merk_try_io_closure[2]{
    reinterpret_cast<Word>(&merk_try_io), 0};
extern "C" const Word merk_try_nondet_closure[2]{
    reinterpret_cast<Word>(&merk_try_nondet), 0};

// merk_try_iteration(closure, environment, index): an iteration of a
// parallel loop on the host, called from the loop's code in the C convention
// (MLIRGenOpenMP.cpp, GenerateParallelLoop). It calls the closure's code, in
// the tail calling convention, with the closure and its other arguments: the
// iteration's procedure, which takes the loop's values and its reductions'
// private copies from the environment, calls the loop's body and stores its
// reductions' values. If the body throws, the exception is recorded in the
// loop's record, which is the environment's first word, and the iteration
// ends; the loop goes on, so that its threads still meet at its end. The
// environment and the index are kept above the TryFrame for that.
__asm__("    .text\n"
        "    .p2align 4\n"
        "    .globl merk_try_iteration\n"
        "    .hidden merk_try_iteration\n"
        "    .type merk_try_iteration, @function\n"
        "merk_try_iteration:\n"
        "    pushq %rbp\n"
        "    movq %rsp, %rbp\n"
        "    pushq %rbx\n"
        "    pushq %r12\n"
        "    pushq %r13\n"
        "    pushq %r14\n"
        "    pushq %r15\n"
        "    subq $56, %rsp\n"
        "    movq %rsi, 40(%rsp)\n"
        "    movq %rdx, 48(%rsp)\n"
        "    movq %rdi, %r12\n"
        "    movq %rbp, 8(%rsp)\n"
        "    leaq .Lmerk_try_iteration_resume(%rip), %rax\n"
        "    movq %rax, 16(%rsp)\n"
        "    stmxcsr 32(%rsp)\n"
        "    fnstcw 36(%rsp)\n"
        "    movq %rsp, %rdi\n"
        "    callq merk_try_push\n"
        "    movq %r12, %rdi\n"
        "    movq 40(%rsp), %rsi\n"
        "    movq 48(%rsp), %rdx\n"
        "    subq $16, %rsp\n"
        "    callq *(%rdi)\n"
        "    .globl merk_try_iteration_return\n"
        "    .hidden merk_try_iteration_return\n"
        "merk_try_iteration_return:\n"
        "    leaq -96(%rbp), %rsp\n"
        "    movq %rsp, %rdi\n"
        "    callq merk_try_pop\n"
        "    jmp 1f\n"
        ".Lmerk_try_iteration_resume:\n"
        "    ldmxcsr 32(%rsp)\n"
        "    fldcw 36(%rsp)\n"
        "    movq 40(%rsp), %rdi\n"
        "    movq (%rdi), %rdi\n"
        "    movq 48(%rsp), %rsi\n"
        "    movq %rax, %rdx\n"
        "    callq merk_iteration_caught\n"
        "1:\n"
        "    leaq -40(%rbp), %rsp\n"
        "    popq %r15\n"
        "    popq %r14\n"
        "    popq %r13\n"
        "    popq %r12\n"
        "    popq %rbx\n"
        "    popq %rbp\n"
        "    retq\n"
        "    .size merk_try_iteration, .-merk_try_iteration\n");

#endif

// The exception of a parallel loop on the host: of the iterations that
// threw, the first in the loop's order, the one that the loop run
// sequentially would have thrown (design document, "Parallel loop
// annotations", Exceptions). In the frame of the procedure that runs the
// loop, on the process's stack, which never moves; code generation makes it
// with merk_iteration_begin before the region and ends it with
// merk_iteration_end after the join.
struct IterationRecord {
  std::int64_t index;
  Word univ;
  // Whether the loop counts down, so that its first iteration is its
  // highest index.
  std::int32_t descending;
  std::atomic<std::int32_t> lock;
};

extern "C" void merk_iteration_begin(
    IterationRecord *record, std::int64_t descending) {
  record->index = 0;
  record->univ = 0;
  record->descending = static_cast<std::int32_t>(descending);
  record->lock.store(0, std::memory_order_relaxed);
}

// From merk_try_iteration, on the thread whose iteration threw. Rare, so a
// spin lock, which needs no library.
extern "C" void merk_iteration_caught(
    IterationRecord *record, std::int64_t index, Word univ) {
  while (record->lock.exchange(1, std::memory_order_acquire) != 0) {
    __builtin_ia32_pause();
  }
  if (record->univ == 0 ||
      (record->descending ? index > record->index : index < record->index)) {
    record->index = index;
    record->univ = univ;
  }
  record->lock.store(0, std::memory_order_release);
}

// After the join, on the thread of the loop's process: the exception, if an
// iteration threw, thrown again. A team thread made it in chunks of its own,
// which are not the process's heap, so it is copied into the process's heap
// first, with its type_info, as a message is (mailbox.cpp, merk_mailbox_send),
// and the copy's chunks become the process's. Without a process, as in a
// program that never spawned, there is no collector, and the copy is kept.
extern "C" void merk_iteration_end(IterationRecord *record) {
  if (record->univ == 0) {
    return;
  }
  const auto *univ{reinterpret_cast<const Word *>(record->univ)};
  Fragment fragment;
  auto *copy{static_cast<Word *>(fragment.Allocate(2 * sizeof(Word)))};
  copy[0] = CopyTypeInfo(univ[0], fragment);
  copy[1] = CopyValue(univ[1], univ[0], nullptr, fragment);
  ChunkLink *chunks{fragment.Take()};
  if (Process *process{CurrentProcess()}) {
    ChunkLink *last{chunks};
    for (;; last = last->next) {
      process->allocatedBytes += last->bytes;
      if (!last->next) {
        break;
      }
    }
    last->next = process->chunks;
    process->chunks = chunks;
  }
  merk_throw(reinterpret_cast<Word>(copy), copy[0], copy[1]);
}

// 1 if the program was compiled with -fmercury-messages, whose main module
// defines it: the messages that mmc's programs have too are printed as
// those print them.
extern "C" __attribute__((weak)) const std::int32_t merk_mercury_messages{0};

const char *merkurius::runtime::UncaughtExceptionHeader() {
  // Read through a volatile pointer, so that the weak definition's 0 is not
  // folded in.
  const volatile std::int32_t *flag{&merk_mercury_messages};
  return *flag ? "Uncaught Mercury exception:" : "Uncaught Merkurius exception:";
}

extern "C" [[noreturn]] void merk_uncaught_exception(const char *exception) {
  // The threads of a parallel region may all fail at once, as each
  // computes a parallel do's bounds: the first reports and ends the
  // program, and the others wait for it to end.
  static std::atomic<bool> ending{false};
  if (merkurius::runtime::FailureEndsProgram() && ending.exchange(true)) {
    for (;;) {
      pause();
    }
  }
  std::fflush(stdout);
  std::fprintf(stderr, "%s\n%s\n",
      merkurius::runtime::UncaughtExceptionHeader(), exception);
  merkurius::runtime::EndAfterFailure(exception);
  merkurius::runtime::ExitProgram(1);
}

// Temporary (chunk 1 step 6, docs/INPROGRESS.md): the body of a library
// procedure that code generation cannot make yet, with
// -fstub-unimplemented, such as a nondet mode; it goes when code generation
// makes every procedure of the library.
extern "C" [[noreturn]] void merk_not_implemented(const char *what) {
  std::fflush(stdout);
  std::fprintf(stderr, "Not yet implemented: %s\n", what);
  merkurius::runtime::ExitProgram(1);
}
