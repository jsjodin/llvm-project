//===-- runtime/start.cpp - Starting nodes from a running program ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// process.start_node (docs/INPROGRESS.md, Nodes, step 4), after Erlang's
// peer module. The starter runs a command, a prefix such as ssh in batch
// mode or srun, or none for this machine, then `env MERK_START=stdin` and
// the program. The new node reads its bootstrap from its standard input
// before anything else (merk_node_bootstrap):
//
//   merk-start 1
//   starter HOST:PORT
//   cookie COOKIE
//   token 32 HEX DIGITS
//   env NAME=VALUE       (any number of these, for the GPUs it may use)
//   end
//
// Standard input rides ssh's encrypted channel, where a command line is
// visible to everyone on the host and ssh passes almost no environment. The
// node sets the variables, runs as a worker (its initialisers, then serving,
// no main), and connects back to the starter with the token (node.cpp,
// `started`), so that nobody parses a port from output. Its standard output
// and error come back on pipes, each line prefixed with its name.
//
// The node ends when the starter sends `end` (stop_node, or the starter's
// own end), when its connection to the starter is lost, or when its
// standard input ends, which is the reliable signal that the starter is
// gone, as a TCP connection can stay half open. Its standard input is one
// end of a socket pair, so that a write to a node that has died sends no
// SIGPIPE.
//
//===----------------------------------------------------------------------===//

#include "start.h"
#include "process.h"
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <initializer_list>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <poll.h>
#include <pthread.h>
#include <spawn.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern char **environ;

namespace merkurius::runtime {

namespace {

// A node this one started, kept until the program ends.
struct Child {
  pid_t pid;
  // This end of its standard input, -1 once closed.
  int input;
  int output;
  int error;
  std::uint8_t token[kStartTokenBytes];
  char name[64];
  // Connected back; its id.
  bool connected;
  Word high;
  Word low;
  // Its process has ended, with the status; and whether this node killed it.
  bool exited;
  int status;
  bool killed;
  Child *next;
};

pthread_mutex_t startLock = PTHREAD_MUTEX_INITIALIZER;
pthread_once_t startOnce = PTHREAD_ONCE_INIT;
pthread_cond_t startChanged;
Child *children{nullptr};
std::uint64_t startCount{0};
// Held while a node's line is written, so that lines do not mix.
pthread_mutex_t outputLock = PTHREAD_MUTEX_INITIALIZER;

void InitializeStart() {
  pthread_condattr_t attributes;
  pthread_condattr_init(&attributes);
  pthread_condattr_setclock(&attributes, CLOCK_MONOTONIC);
  pthread_cond_init(&startChanged, &attributes);
  pthread_condattr_destroy(&attributes);
}

std::int64_t Now() {
  timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  return now.tv_sec * std::int64_t{1000000000} + now.tv_nsec;
}

// Waits on startChanged until the deadline, or for ever if it is negative.
// Called with startLock held.
void WaitUntil(std::int64_t deadline) {
  if (deadline < 0) {
    pthread_cond_wait(&startChanged, &startLock);
    return;
  }
  timespec until{static_cast<time_t>(deadline / 1000000000),
      static_cast<long>(deadline % 1000000000)};
  pthread_cond_timedwait(&startChanged, &startLock, &until);
}

// A line of a node's output, `file` its standard output or error, with the
// node's name before it.
void WriteLine(FILE *file, const char *name, const char *line,
    std::size_t bytes) {
  pthread_mutex_lock(&outputLock);
  std::fflush(stdout);
  std::fprintf(file, "[%s] %.*s\n", name, static_cast<int>(bytes), line);
  std::fflush(file);
  pthread_mutex_unlock(&outputLock);
}

// What has come from one of a node's streams, and its lines.
struct Stream {
  int fd;
  FILE *to;
  char buffer[8192];
  std::size_t held;
};

// Reads what there is, and writes each complete line: false at its end,
// once what is left is written.
bool Pass(Stream &s, const char *name) {
  ssize_t got{read(s.fd, s.buffer + s.held, sizeof s.buffer - s.held)};
  if (got < 0 && (errno == EINTR || errno == EAGAIN)) {
    return true;
  }
  if (got <= 0) {
    if (s.held > 0) {
      WriteLine(s.to, name, s.buffer, s.held);
      s.held = 0;
    }
    return false;
  }
  s.held += static_cast<std::size_t>(got);
  std::size_t start{0};
  for (std::size_t i{0}; i < s.held; ++i) {
    if (s.buffer[i] == '\n') {
      WriteLine(s.to, name, s.buffer + start, i - start);
      start = i + 1;
    }
  }
  // A line longer than the buffer is written in pieces.
  if (start == 0 && s.held == sizeof s.buffer) {
    WriteLine(s.to, name, s.buffer, s.held);
    s.held = 0;
  } else {
    std::memmove(s.buffer, s.buffer + start, s.held - start);
    s.held -= start;
  }
  return true;
}

// Closes this end of its input, which ends a node that runs. Called with
// startLock held.
void CloseInput(Child *child);

// A node's output, until both of its streams end, then its exit.
void *Pump(void *argument) {
  auto *child{static_cast<Child *>(argument)};
  Stream streams[2]{{child->output, stdout, {}, 0},
      {child->error, stderr, {}, 0}};
  bool open[2]{true, true};
  while (open[0] || open[1]) {
    pollfd polled[2];
    nfds_t count{0};
    int which[2];
    for (int i{0}; i < 2; ++i) {
      if (open[i]) {
        polled[count] = {streams[i].fd, POLLIN, 0};
        which[count++] = i;
      }
    }
    if (poll(polled, count, -1) < 0) {
      if (errno == EINTR) {
        continue;
      }
      break;
    }
    for (nfds_t k{0}; k < count; ++k) {
      if (polled[k].revents != 0) {
        int i{which[k]};
        open[i] = Pass(streams[i], child->name);
      }
    }
  }
  close(child->output);
  close(child->error);
  int status{0};
  while (waitpid(child->pid, &status, 0) < 0 && errno == EINTR) {
  }
  int code{WIFEXITED(status) ? WEXITSTATUS(status)
          : WIFSIGNALED(status) ? 128 + WTERMSIG(status)
                                : 1};
  pthread_mutex_lock(&startLock);
  child->exited = true;
  child->status = code;
  CloseInput(child);
  // One that never connected back is start_node's error.
  bool said{child->killed || code == 0 || !child->connected};
  pthread_cond_broadcast(&startChanged);
  pthread_mutex_unlock(&startLock);
  if (!said) {
    pthread_mutex_lock(&outputLock);
    std::fflush(stdout);
    std::fprintf(stderr, "Merkurius runtime: the node %s exited with %d\n",
        child->name, code);
    pthread_mutex_unlock(&outputLock);
  }
  return nullptr;
}

// Splits text at newlines into `words`, up to `room`; the text is changed.
std::size_t Lines(char *text, char **words, std::size_t room) {
  std::size_t count{0};
  char *at{text};
  while (*at && count < room) {
    char *end{std::strchr(at, '\n')};
    words[count++] = at;
    if (!end) {
      break;
    }
    *end = '\0';
    at = end + 1;
  }
  return count;
}

void Hex(const std::uint8_t *bytes, std::size_t count, char *text) {
  static const char digits[]{"0123456789abcdef"};
  for (std::size_t i{0}; i < count; ++i) {
    text[2 * i] = digits[bytes[i] >> 4];
    text[2 * i + 1] = digits[bytes[i] & 15];
  }
  text[2 * count] = '\0';
}

bool SendAll(int fd, const char *bytes, std::size_t count) {
  while (count > 0) {
    ssize_t sent{send(fd, bytes, count, MSG_NOSIGNAL)};
    if (sent < 0 && errno == EINTR) {
      continue;
    }
    if (sent <= 0) {
      return false;
    }
    bytes += sent;
    count -= static_cast<std::size_t>(sent);
  }
  return true;
}

void CloseInput(Child *child) {
  if (child->input >= 0) {
    close(child->input);
    child->input = -1;
  }
}

// Called with startLock held.
void Kill(Child *child) {
  if (!child->exited) {
    child->killed = true;
    kill(-child->pid, SIGKILL);
  }
  CloseInput(child);
}

} // namespace

// Starts a node: true and its id once it has connected back, or false and
// why not. `command` and `environment` are lines, the command's words and
// the variables as NAME=VALUE.
bool StartNode(const char *command, const char *program, const char *name,
    const char *environment, std::int64_t milliseconds, Word &high, Word &low,
    char *error, std::size_t room) {
  pthread_once(&startOnce, InitializeStart);
  std::size_t cookieBytes;
  const char *cookie{CookieForNode(cookieBytes, error, room)};
  if (!cookie) {
    return false;
  }
  char commandText[4096];
  char environmentText[8192];
  if (std::snprintf(commandText, sizeof commandText, "%s", command) >=
          static_cast<int>(sizeof commandText) ||
      std::snprintf(environmentText, sizeof environmentText, "%s",
          environment) >= static_cast<int>(sizeof environmentText)) {
    std::snprintf(error, room, "the command or the environment is too long");
    return false;
  }
  char *words[64];
  std::size_t wordCount{Lines(commandText, words, 60)};
  char *variables[128];
  std::size_t variableCount{Lines(environmentText, variables, 128)};
  for (std::size_t i{0}; i < variableCount; ++i) {
    const char *equals{std::strchr(variables[i], '=')};
    if (!equals || equals == variables[i]) {
      std::snprintf(error, room, "the environment variable %s has no name",
          variables[i]);
      return false;
    }
  }
  char self[4096];
  if (!*program) {
    ssize_t bytes{readlink("/proc/self/exe", self, sizeof self - 1)};
    if (bytes <= 0) {
      std::snprintf(error, room, "cannot find this program's path");
      return false;
    }
    self[bytes] = '\0';
    program = self;
  }
  char starter[320];
  if (!StarterAddress(wordCount == 0, starter, sizeof starter, error, room)) {
    return false;
  }
  std::uint8_t token[kStartTokenBytes];
  while (getrandom(token, sizeof token, 0) != sizeof token) {
  }
  // The bootstrap.
  char tokenText[2 * kStartTokenBytes + 1];
  Hex(token, sizeof token, tokenText);
  std::size_t bootstrapRoom{1024 + cookieBytes + sizeof environmentText};
  auto *bootstrap{static_cast<char *>(std::malloc(bootstrapRoom))};
  int length{std::snprintf(bootstrap, bootstrapRoom,
      "merk-start 1\nstarter %s\ncookie %.*s\ntoken %s\n", starter,
      static_cast<int>(cookieBytes), cookie, tokenText)};
  for (std::size_t i{0}; i < variableCount; ++i) {
    length += std::snprintf(bootstrap + length, bootstrapRoom - length,
        "env %s\n", variables[i]);
  }
  length += std::snprintf(bootstrap + length, bootstrapRoom - length, "end\n");
  // Its streams, which it does not keep open in this node's other children.
  int input[2], output[2], errors[2];
  if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, input) != 0) {
    std::snprintf(error, room, "cannot make the node's input: %s",
        std::strerror(errno));
    std::free(bootstrap);
    return false;
  }
  if (pipe2(output, O_CLOEXEC) != 0 || pipe2(errors, O_CLOEXEC) != 0) {
    std::snprintf(error, room, "cannot make the node's output: %s",
        std::strerror(errno));
    std::free(bootstrap);
    return false;
  }
  const char *argv[72];
  std::size_t argc{0};
  for (std::size_t i{0}; i < wordCount; ++i) {
    argv[argc++] = words[i];
  }
  argv[argc++] = "env";
  argv[argc++] = "MERK_START=stdin";
  argv[argc++] = program;
  argv[argc] = nullptr;
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_adddup2(&actions, input[1], 0);
  posix_spawn_file_actions_adddup2(&actions, output[1], 1);
  posix_spawn_file_actions_adddup2(&actions, errors[1], 2);
  // A process group of its own, which a time-out kills together.
  posix_spawnattr_t attributes;
  posix_spawnattr_init(&attributes);
  sigset_t none, defaults;
  sigemptyset(&none);
  sigemptyset(&defaults);
  sigaddset(&defaults, SIGPIPE);
  posix_spawnattr_setsigmask(&attributes, &none);
  posix_spawnattr_setsigdefault(&attributes, &defaults);
  posix_spawnattr_setpgroup(&attributes, 0);
  posix_spawnattr_setflags(&attributes,
      POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF);
  pid_t pid;
  int spawned{posix_spawnp(&pid, argv[0], &actions, &attributes,
      const_cast<char *const *>(argv), environ)};
  posix_spawn_file_actions_destroy(&actions);
  posix_spawnattr_destroy(&attributes);
  close(input[1]);
  close(output[1]);
  close(errors[1]);
  if (spawned != 0) {
    std::snprintf(error, room, "cannot run %s: %s", argv[0],
        std::strerror(spawned));
    close(input[0]);
    close(output[0]);
    close(errors[0]);
    std::free(bootstrap);
    return false;
  }
  auto *child{static_cast<Child *>(std::calloc(1, sizeof(Child)))};
  child->pid = pid;
  child->input = input[0];
  child->output = output[0];
  child->error = errors[0];
  std::memcpy(child->token, token, sizeof token);
  pthread_mutex_lock(&startLock);
  ++startCount;
  if (*name) {
    std::snprintf(child->name, sizeof child->name, "%s", name);
  } else {
    std::snprintf(child->name, sizeof child->name, "node-%llu",
        static_cast<unsigned long long>(startCount));
  }
  child->next = children;
  children = child;
  pthread_mutex_unlock(&startLock);
  // A node that dies before it reads the bootstrap is found by its exit.
  SendAll(child->input, bootstrap, static_cast<std::size_t>(length));
  std::free(bootstrap);
  pthread_t thread;
  pthread_attr_t threadAttributes;
  pthread_attr_init(&threadAttributes);
  pthread_attr_setdetachstate(&threadAttributes, PTHREAD_CREATE_DETACHED);
  if (pthread_create(&thread, &threadAttributes, Pump, child) != 0) {
    std::abort();
  }
  pthread_attr_destroy(&threadAttributes);
  std::int64_t deadline{Now() + milliseconds * 1000000};
  pthread_mutex_lock(&startLock);
  while (!child->connected && !child->exited && Now() < deadline) {
    WaitUntil(deadline);
  }
  bool connected{child->connected};
  if (connected) {
    high = child->high;
    low = child->low;
  } else if (child->exited) {
    std::snprintf(error, room,
        "the node %s exited with %d before it connected back", child->name,
        child->status);
  } else {
    Kill(child);
    std::snprintf(error, room,
        "the node %s did not connect back within %lld ms; it was killed",
        child->name, static_cast<long long>(milliseconds));
  }
  pthread_mutex_unlock(&startLock);
  return connected;
}

// Stops a node this one started: `end`, and its input closes. Nothing
// happens for another node.
void StopNode(Word high, Word low) {
  pthread_once(&startOnce, InitializeStart);
  pthread_mutex_lock(&startLock);
  Child *found{nullptr};
  for (Child *c{children}; c; c = c->next) {
    if (c->connected && c->high == high && c->low == low) {
      found = c;
    }
  }
  pthread_mutex_unlock(&startLock);
  if (!found) {
    return;
  }
  // Its input stays open while it can get `end`, as its end would
  // otherwise race with the frame, and it would end as for a lost starter.
  if (!SendEndToNode(high, low)) {
    pthread_mutex_lock(&startLock);
    CloseInput(found);
    pthread_mutex_unlock(&startLock);
  }
}

// As this node ends: each node it started that runs gets `end`, and its
// input closes; the nodes are waited for, so that their output is written,
// and those left after `seconds` are killed.
void EndStartedNodes(std::int64_t seconds) {
  pthread_once(&startOnce, InitializeStart);
  pthread_mutex_lock(&startLock);
  Child *all{children};
  pthread_mutex_unlock(&startLock);
  if (!all) {
    return;
  }
  // It waits for the nodes, holding up no worker.
  Pin();
  // A node that gets `end` keeps its input until it exits, as in StopNode;
  // the others' inputs close, which ends them.
  for (Child *c{all}; c; c = c->next) {
    pthread_mutex_lock(&startLock);
    bool tell{c->connected && !c->exited};
    pthread_mutex_unlock(&startLock);
    bool told{tell && SendEndToNode(c->high, c->low)};
    if (!told) {
      pthread_mutex_lock(&startLock);
      CloseInput(c);
      pthread_mutex_unlock(&startLock);
    }
  }
  std::int64_t deadline{Now() + seconds * 1000000000};
  pthread_mutex_lock(&startLock);
  for (Child *c{all}; c; c = c->next) {
    while (!c->exited && Now() < deadline) {
      WaitUntil(deadline);
    }
  }
  for (Child *c{all}; c; c = c->next) {
    Kill(c);
  }
  // A killed node's output ends at once.
  std::int64_t last{Now() + 1000000000};
  for (Child *c{all}; c; c = c->next) {
    while (!c->exited && Now() < last) {
      WaitUntil(last);
    }
  }
  pthread_mutex_unlock(&startLock);
  Unpin();
}

bool StartedWithToken(
    const std::uint8_t token[kStartTokenBytes], Word high, Word low) {
  pthread_once(&startOnce, InitializeStart);
  pthread_mutex_lock(&startLock);
  bool found{false};
  for (Child *c{children}; c && !found; c = c->next) {
    if (!c->connected && !c->exited &&
        std::memcmp(c->token, token, kStartTokenBytes) == 0) {
      c->connected = true;
      c->high = high;
      c->low = low;
      found = true;
    }
  }
  pthread_cond_broadcast(&startChanged);
  pthread_mutex_unlock(&startLock);
  return found;
}

namespace {

[[noreturn]] void BadBootstrap(const char *what) {
  std::fprintf(stderr,
      "Merkurius runtime: this node was not started properly by "
      "process.start_node: %s\n",
      what);
  std::exit(1);
}

int HexDigit(char c) {
  return c >= '0' && c <= '9' ? c - '0'
      : c >= 'a' && c <= 'f'  ? c - 'a' + 10
                              : -1;
}

// Waits for its standard input to end.
void *WatchInput(void *) {
  char byte;
  for (;;) {
    ssize_t got{read(0, &byte, 1)};
    if (got < 0 && errno == EINTR) {
      continue;
    }
    if (got <= 0) {
      break;
    }
  }
  StarterGone();
  return nullptr;
}

} // namespace

} // namespace merkurius::runtime

using namespace merkurius::runtime;

// On a node that start_node started (MERK_START=stdin), before anything
// else: reads the bootstrap, sets its variables, and watches its standard
// input. The bootstrap is read a byte at a time, so that nothing after it is
// taken from the input.
extern "C" void merk_node_bootstrap(void) {
  const char *start{std::getenv("MERK_START")};
  if (!start) {
    return;
  }
  if (std::strcmp(start, "stdin") != 0) {
    BadBootstrap("MERK_START is not stdin");
  }
  char starter[320]{};
  std::uint8_t token[kStartTokenBytes];
  bool haveToken{false}, haveCookie{false}, first{true};
  for (;;) {
    char line[8192];
    std::size_t length{0};
    for (;;) {
      char byte;
      ssize_t got{read(0, &byte, 1)};
      if (got < 0 && errno == EINTR) {
        continue;
      }
      if (got <= 0) {
        BadBootstrap("its input ended before the bootstrap did");
      }
      if (byte == '\n') {
        break;
      }
      if (length + 1 >= sizeof line) {
        BadBootstrap("a line of the bootstrap is too long");
      }
      line[length++] = byte;
    }
    line[length] = '\0';
    if (first) {
      if (std::strcmp(line, "merk-start 1") != 0) {
        BadBootstrap("the bootstrap is of another version");
      }
      first = false;
    } else if (std::strcmp(line, "end") == 0) {
      break;
    } else if (std::strncmp(line, "starter ", 8) == 0) {
      if (std::strlen(line + 8) >= sizeof starter) {
        BadBootstrap("the starter's address is too long");
      }
      std::snprintf(starter, sizeof starter, "%s", line + 8);
    } else if (std::strncmp(line, "cookie ", 7) == 0) {
      setenv("MERK_COOKIE", line + 7, 1);
      haveCookie = true;
    } else if (std::strncmp(line, "token ", 6) == 0) {
      if (std::strlen(line + 6) != 2 * kStartTokenBytes) {
        BadBootstrap("the token is not of 32 hexadecimal digits");
      }
      for (std::size_t i{0}; i < kStartTokenBytes; ++i) {
        int high{HexDigit(line[6 + 2 * i])};
        int low{HexDigit(line[7 + 2 * i])};
        if (high < 0 || low < 0) {
          BadBootstrap("the token is not of 32 hexadecimal digits");
        }
        token[i] = static_cast<std::uint8_t>(high * 16 + low);
      }
      haveToken = true;
    } else if (std::strncmp(line, "env ", 4) == 0) {
      char *equals{std::strchr(line + 4, '=')};
      if (!equals || equals == line + 4) {
        BadBootstrap("an environment variable has no name");
      }
      *equals = '\0';
      setenv(line + 4, equals + 1, 1);
    } else {
      BadBootstrap("the bootstrap has a line of another kind");
    }
  }
  if (!*starter || !haveToken || !haveCookie) {
    BadBootstrap("the bootstrap lacks the starter, the token or the cookie");
  }
  // Not for the programs it runs, and not a job's node.
  for (const char *name : {"MERK_START", "MERK_ROOT", "MERK_RANK",
           "MERK_SIZE", "MERK_SPMD"}) {
    unsetenv(name);
  }
  BeStartedNode(starter, token);
  pthread_t thread;
  pthread_attr_t attributes;
  pthread_attr_init(&attributes);
  pthread_attr_setdetachstate(&attributes, PTHREAD_CREATE_DETACHED);
  if (pthread_create(&thread, &attributes, WatchInput, nullptr) != 0) {
    std::abort();
  }
  pthread_attr_destroy(&attributes);
}
