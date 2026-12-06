//===-- runtime/read.cpp - Reading the standard input ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// What library/io.m reads from the standard input or another stream, with
// C's stdio, as mmc's programs read it: a line is its bytes up to and with its newline, which
// the last line may lack, kept as they are even when they are not UTF-8.
//
//===----------------------------------------------------------------------===//

#include "process.h"

#include <poll.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" char *merk_string_new(std::int64_t bytes);

namespace {

// What merk_read_line found.
enum ReadLine : std::int64_t {
  kLine = 0,
  kEndOfFile = 1,
  // A NUL, which no string may hold: the line up to it is dropped, and the
  // next read starts after it, as in mmc.
  kNull = 2,
  kError = 3,
};

// Before a character is read: if that would wait for input, the process waits
// on a thread of the blocking pool, and holds up no worker. What is in the
// stdio buffer, or ready to be read, costs no move, nor does a file's, which
// poll says is always ready.
void MoveIfInputWouldWait(std::FILE *file, bool &moved) {
#ifdef __GLIBC__
  if (moved || file->_IO_read_ptr < file->_IO_read_end) {
    return;
  }
#else
  if (moved) {
    return;
  }
#endif
  pollfd input{fileno(file), POLLIN, 0};
  if (poll(&input, 1, 0) == 0) {
    merkurius::runtime::Pin();
    moved = true;
  }
}

std::int64_t ReadLine(std::FILE *file, char **line, bool &moved);

} // namespace

// The next line of `file` (ReadLine).
extern "C" std::int64_t merk_read_line_from(std::FILE *file, char **line) {
  bool moved{false};
  std::int64_t result{ReadLine(file, line, moved)};
  if (moved) {
    merkurius::runtime::Unpin();
  }
  return result;
}

extern "C" std::int64_t merk_read_line(char **line) {
  return merk_read_line_from(stdin, line);
}

namespace {
// The next line of `file` in `*line`, a new string, for kLine; for kError,
// the C library's message in `*line`.
std::int64_t ReadLine(std::FILE *file, char **line, bool &moved) {
  std::size_t size{0}, capacity{128};
  char *buffer{static_cast<char *>(std::malloc(capacity))};
  int c;
  for (;;) {
    MoveIfInputWouldWait(file, moved);
    c = std::getc(file);
    if (c == EOF) {
      break;
    }
    if (c == 0) {
      std::free(buffer);
      return kNull;
    }
    if (size == capacity) {
      capacity *= 2;
      buffer = static_cast<char *>(std::realloc(buffer, capacity));
    }
    buffer[size++] = static_cast<char>(c);
    if (c == '\n') {
      break;
    }
  }
  if (c == EOF && std::ferror(file)) {
    const char *message{std::strerror(errno)};
    std::size_t bytes{std::strlen(message)};
    *line = merk_string_new(static_cast<std::int64_t>(bytes));
    std::memcpy(*line, message, bytes);
    std::free(buffer);
    return kError;
  }
  if (c == EOF && size == 0) {
    std::free(buffer);
    return kEndOfFile;
  }
  *line = merk_string_new(static_cast<std::int64_t>(size));
  std::memcpy(*line, buffer, size);
  std::free(buffer);
  return kLine;
}

} // namespace

// The rest of `file`, for io.read_file_as_string: kLine with the text in
// `*text`; or the text before a NUL, as for a line, with kNull, or before an
// error, with kError and the C library's message in `*message`.
extern "C" std::int64_t merk_read_file_from(
    std::FILE *file, char **text, char **message) {
  bool moved{false};
  std::size_t size{0}, capacity{4096};
  char *buffer{static_cast<char *>(std::malloc(capacity))};
  std::int64_t result{kLine};
  for (;;) {
    MoveIfInputWouldWait(file, moved);
    int c{std::getc(file)};
    if (c == EOF) {
      if (std::ferror(file)) {
        const char *error{std::strerror(errno)};
        std::size_t bytes{std::strlen(error)};
        *message = merk_string_new(static_cast<std::int64_t>(bytes));
        std::memcpy(*message, error, bytes);
        result = kError;
      }
      break;
    }
    if (c == 0) {
      result = kNull;
      break;
    }
    if (size == capacity) {
      capacity *= 2;
      buffer = static_cast<char *>(std::realloc(buffer, capacity));
    }
    buffer[size++] = static_cast<char>(c);
  }
  if (moved) {
    merkurius::runtime::Unpin();
  }
  *text = merk_string_new(static_cast<std::int64_t>(size));
  std::memcpy(*text, buffer, size);
  std::free(buffer);
  return result;
}
