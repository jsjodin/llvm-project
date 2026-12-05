//===-- runtime/node.cpp - Connections to other nodes ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// TCP connections between nodes, after Erlang's distribution
// (docs/INPROGRESS.md, Remote handles and TCP): listen and connect by
// address, a handshake that exchanges node ids and proves that both nodes
// know the cookie, frames of a 4-byte length
// and a kind, lookups of registered names by their type's fingerprint,
// messages to remote mailboxes, and ticks that find a peer that has gone
// silent.
//
// Monitors and stops cross nodes as frames (docs/INPROGRESS.md, Failure,
// step 2): `monitor` with the watcher's id for it and the target's handle,
// `demonitor` with that id, `down` with it, the reason and its text, and
// `stop` with a handle. When the last connection to a node is lost, the
// node is down: its targets' monitors fire with noconnection, and it is
// fenced, as Erlang's `dist_auto_connect once`: a connection from or to its
// id is refused from then on, so a node that was only cut off cannot come
// back after its processes were taken for dead, and must start again, with
// a new id. A connection replaced by a newer one is not a loss.
//
// Each connection has a reader thread, which routes each message it reads
// as a local send would queue it. A sender encodes in its own thread and
// writes the frame under the connection's write lock, so a full socket
// holds it back. A write that makes no progress for a whole tick time, as a
// read that hears nothing for one, loses the connection.
//
// Between two nodes, one connection is current, and messages and lookups go
// on it. The node with the greater id decides which: the newest connection
// that has finished its handshake, whoever started it, so that two nodes
// connecting to each other at once end up with one connection, and a node
// that lost its connection can make a new one before the other has noticed.
// Erlang decides during the handshake, by the names the nodes connect by;
// these ids are learned only in the handshake, so the deciding node tells the
// other with frames:
//
// - It sends `up` on the connection, with the decision's number, and makes
//   it current; it decides on no other connection to that node until this
//   one is acknowledged, so the other node sees the decisions in order.
// - The other node answers `ack` on it, before writing anything else there,
//   makes it current, and stops writing on its older connections to the
//   deciding node, which then see the end of their input.
// - On `ack`, the deciding node stops writing on its older connections too.
//
// Older means decided earlier: a connection that has had no `up` yet is
// left alone, as the deciding node decides on every connection in turn, so
// it is about to become current. Stopping it would leave its `up` with no
// `ack`, and the two nodes with different current connections.
//
// The current connection's reader delivers a message only once every other
// connection to the peer has been read to the end, so messages sent on an
// older connection come first, and the order between two nodes is kept
// across a change of connection.
//
// MERK_TICK_TIME is the tick time in seconds, 60 by default as Erlang's
// net_ticktime.
//
// The cookie is MERK_COOKIE, or else the first line of ~/.merkurius.cookie,
// which is made with 20 random capital letters if it is missing, and must
// be readable by its owner only, as ~/.erlang.cookie. A connection is kept
// only if each node answers the other's random challenge with the HMAC of
// it under the cookie, which is never sent. An answer covers both ids in
// the order of who answers, so that a node's answer on one connection is no
// answer on another, as when it is relayed back to it.
//
// Connections' records are never freed, so that a thread that has found
// one never sees it go; one is a few words per connection ever made.
//
//===----------------------------------------------------------------------===//

#include "process.h"

#include "node.h"
#include "node-routes.h"
#include "fragment.h"
#include "heap.h"
#include "sha256.h"
#include "start.h"
#include <cerrno>
#include <initializer_list>
#include <fcntl.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <ifaddrs.h>
#include <pthread.h>
#include <sched.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

using namespace merkurius::runtime;

namespace {

enum Kind : std::uint32_t {
  kUp = 1,
  kAck = 2,
  kMessage = 3,
  kLookup = 4,
  kFound = 5,
  kTick = 6,
  kMonitor = 7,
  kDemonitor = 8,
  kDown = 9,
  kStop = 10,
  kJoin = 11,
  kTable = 12,
  kEnd = 13,
  kStarted = 14,
  kWhere = 15,
  kHere = 16,
  kRoute = 17,
  kRouted = 18,
  kRelease = 19,
  kReleased = 20,
};

// 0 had no cookie; 1 has the challenges; 2 has monitors and stops; 3 has
// the job's start-up; 4 has start_node's `started`; 5 has the address in
// `started`, and `where` and `here`; 6 has `route`, `routed`, `release` and
// `released` (node-routes.h).
constexpr std::uint32_t kVersion{6};
constexpr std::size_t kChallengeBytes{32};
constexpr std::size_t kHelloBytes{24 + kChallengeBytes};
// What an answer's HMAC covers first, so that it is for nothing else.
constexpr char kAnswerLabel[]{"merkurius node answer"};
constexpr std::size_t kCookieBytes{1024};
constexpr std::size_t kHeaderBytes{8};
constexpr std::size_t kHandleBytes{40};
constexpr std::size_t kFoundBytes{16 + kHandleBytes};
constexpr std::size_t kLookupHeadBytes{8 + kFingerprintBytes + 8};
constexpr std::size_t kMonitorBytes{8 + kHandleBytes};
constexpr std::size_t kDownHeadBytes{24};
// A reader thread decodes values nested up to kMaxDecodeDepth deep.
constexpr std::size_t kReaderStackBytes{std::size_t{64} << 20};

[[noreturn]] void Fail(const char *message, const char *detail) {
  std::fflush(stdout);
  std::fprintf(stderr, "Merkurius runtime: %s%s\n", message, detail);
  merkurius::runtime::ExitProgram(1);
}

void Put32(std::uint8_t *at, std::uint32_t value) {
  for (int i{0}; i < 4; ++i) {
    at[i] = static_cast<std::uint8_t>(value >> (8 * i));
  }
}

void Put64(std::uint8_t *at, std::uint64_t value) {
  for (int i{0}; i < 8; ++i) {
    at[i] = static_cast<std::uint8_t>(value >> (8 * i));
  }
}

std::uint32_t Get32(const std::uint8_t *at) {
  std::uint32_t value{0};
  for (int i{3}; i >= 0; --i) {
    value = (value << 8) | at[i];
  }
  return value;
}

std::uint64_t Get64(const std::uint8_t *at) {
  std::uint64_t value{0};
  for (int i{7}; i >= 0; --i) {
    value = (value << 8) | at[i];
  }
  return value;
}

void PutHandle(std::uint8_t *at, const Handle &handle) {
  Put64(at, handle.nodeHigh);
  Put64(at + 8, handle.nodeLow);
  Put64(at + 16, handle.placeAndSlot);
  Put64(at + 24, static_cast<std::uint64_t>(handle.generation));
  Put64(at + 32, handle.secret);
}

Handle GetHandle(const std::uint8_t *at) {
  return {Get64(at), Get64(at + 8), Get64(at + 16),
      static_cast<std::int64_t>(Get64(at + 24)), Get64(at + 32)};
}

struct Connection {
  // Set before the record is published, and never changed.
  Word peerHigh;
  Word peerLow;
  Connection *next;
  // Under `lock`. Its reader has read it to the end and closed it: `done`
  // is also read without the lock, by the tick thread.
  bool current;
  bool stopped;
  bool done;
  // The deciding node's number for it, once it has sent `up`; on the
  // deciding node, whether the other has acknowledged it.
  std::uint64_t decision;
  bool upSent;
  bool acknowledged;
  // Held while a frame is written. `writable` is under it, and the socket
  // is closed only with it held, so a writer that finds it writable can use
  // the socket.
  pthread_mutex_t writeLock;
  bool writable;
  // Guards closing the socket against the tick thread's shutdown, which
  // must not wait for a writer blocked on a full socket.
  pthread_mutex_t socketLock;
  int socket;
  // Nanoseconds on the monotonic clock, read and written atomically.
  std::int64_t lastHeard;
  std::int64_t lastSent;
  // The fault injector's partition (faults.cpp): nothing more is written,
  // and what is read is dropped and not heard, so that the ticks lose it.
  // Read and written atomically.
  bool silenced;
};

// A lookup waiting for its answer.
struct Pending {
  Pending *next;
  std::uint64_t request;
  Word peerHigh;
  Word peerLow;
  bool answered;
  std::int64_t status;
  Handle handle;
};

pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
// Broadcast when a connection becomes current or done, or a lookup is
// answered.
pthread_cond_t changed;
pthread_once_t once = PTHREAD_ONCE_INIT;
// Every connection ever made, newest first; the head is read atomically.
Connection *connections{nullptr};
std::uint64_t decisions{0};
// The nodes that are down, under `lock`.
struct Lost {
  Lost *next;
  Word high;
  Word low;
};
Lost *lostNodes{nullptr};
// Every node this one has connected to, in the order of their first
// connections, under `lock`; for the fault injector, whose schedule names a
// peer by its number, as ids are new in each run.
struct Peer {
  Peer *next;
  Word high;
  Word low;
  std::uint64_t number;
};
Peer *peers{nullptr};
std::uint64_t peerCount{0};
std::uint64_t requests{0};
Pending *pendings{nullptr};
std::int64_t tickTime{60 * std::int64_t{1000000000}};

// The addresses this node knows of nodes outside its job's table
// (docs/INPROGRESS.md, Nodes, step 6): of those it started, from their
// `started`, and of those its peers told it of, in `here`; under `lock`.
struct Known {
  Known *next;
  Word high;
  Word low;
  char address[320];
};
Known *knowns{nullptr};

// A `where` waiting for its peers' answers: the first address, or none once
// every peer asked has said it knows none.
struct Where {
  Where *next;
  std::uint64_t request;
  std::uint64_t waiting;
  bool found;
  char address[320];
};
Where *wheres{nullptr};

// A question to a peer that its answer is waited for: a `route`, or a
// `release`, by its number (node-routes.h). Under the lock.
struct Ask {
  Ask *next;
  std::uint64_t request;
  Word high;
  Word low;
  bool answered;
  NodeRouteAnswer answer;
};
Ask *asks{nullptr};

// Set on a connection's reader thread, which asks no peer for an address:
// the answer could be one it is to read itself.
thread_local bool onReader{false};

bool AddressOf(Word high, Word low, char (&address)[320]);
void Remember(Word high, Word low, const char *address);

// The job this node was started in (docs/INPROGRESS.md, Nodes, step 1): its
// nodes by rank, with the addresses they listen on, under `lock`. Node 0
// fills it in as the others join; the others get it whole. A program not
// started as a job has none, and is a job of one node.
constexpr std::size_t kAddressBytes{320};
struct Member {
  Word high;
  Word low;
  char address[kAddressBytes];
  bool joined;
};
Member *members{nullptr};
std::int64_t memberCount{0};
std::int64_t thisRank{-1};
bool tableKnown{false};
// Every node runs main (MERK_SPMD=1), else only node 0 does, and the others
// are workers, which end when node 0 ends (docs/INPROGRESS.md, Nodes, step
// 2). Set before the nodes meet.
bool spmd{false};
// On a worker: node 0 has said that the job ends.
bool ended{false};
// Node 0's id, on the others.
Word rootHigh{0};
Word rootLow{0};
// MERK_ROOT and MERK_START_SECONDS, from merk_node_start to merk_node_meet.
char rootAddress[kAddressBytes];
std::int64_t startSeconds{60};
// A node that process.start_node started (start.cpp): its starter's address
// and token, from the bootstrap. Its root is the starter, which it serves
// as a worker does node 0, and its input's end is the starter's.
bool startedNode{false};
char starterAddress[kAddressBytes];
std::uint8_t startToken[kStartTokenBytes];
bool starterGone{false};
// The first address this node listens on, for the nodes it starts: its
// host as given, which may be empty for every address, and its port.
bool listening{false};
char listenHost[256];
std::int64_t listenPort{0};
// Held while a node of the table is connected to on first use, so that
// threads sending to it at once make one connection.
pthread_mutex_t dialLock = PTHREAD_MUTEX_INITIALIZER;

// The member with the id, once the table is known: null if none. Called
// with the lock held.
Member *MemberOf(Word high, Word low) {
  for (std::int64_t r{0}; tableKnown && r < memberCount; ++r) {
    if (members[r].high == high && members[r].low == low) {
      return &members[r];
    }
  }
  return nullptr;
}

// The fault injector's number for a peer: its rank in the job, or, for a
// node outside the job, the ranks' count and then its number in the order
// of first connections, so that a schedule names the same peers in every
// run of a job. Called with the lock held.
std::uint64_t NumberOf(const Peer *p) {
  if (const Member *m{MemberOf(p->high, p->low)}) {
    return static_cast<std::uint64_t>(m - members);
  }
  return static_cast<std::uint64_t>(memberCount) + p->number;
}

std::int64_t Now() {
  timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  return static_cast<std::int64_t>(now.tv_sec) * 1000000000 + now.tv_nsec;
}

// Waits on `changed` until the deadline, or for ever if it is negative.
// Called with the lock held.
void WaitUntil(std::int64_t deadline) {
  if (deadline < 0) {
    pthread_cond_wait(&changed, &lock);
    return;
  }
  timespec until{static_cast<time_t>(deadline / 1000000000),
      static_cast<long>(deadline % 1000000000)};
  pthread_cond_timedwait(&changed, &lock, &until);
}

void *Ticker(void *);

void StartThread(void *(*body)(void *), void *argument) {
  pthread_attr_t attributes;
  pthread_attr_init(&attributes);
  pthread_attr_setdetachstate(&attributes, PTHREAD_CREATE_DETACHED);
  pthread_attr_setstacksize(&attributes, kReaderStackBytes);
  pthread_t thread;
  if (pthread_create(&thread, &attributes, body, argument) != 0) {
    Fail("cannot start a thread for a connection", "");
  }
  pthread_attr_destroy(&attributes);
}

void Initialize() {
  pthread_condattr_t attributes;
  pthread_condattr_init(&attributes);
  pthread_condattr_setclock(&attributes, CLOCK_MONOTONIC);
  pthread_cond_init(&changed, &attributes);
  pthread_condattr_destroy(&attributes);
  if (const char *text{std::getenv("MERK_TICK_TIME")}) {
    char *end;
    long seconds{std::strtol(text, &end, 10)};
    if (*text == '\0' || *end != '\0' || seconds <= 0 || seconds > 86400) {
      Fail("MERK_TICK_TIME is not a number of seconds from 1 to 86400: ",
          text);
    }
    tickTime = seconds * std::int64_t{1000000000};
  }
  StartThread(Ticker, nullptr);
}

// The cookie, or why there is none.
pthread_once_t cookieOnce = PTHREAD_ONCE_INIT;
char cookie[kCookieBytes];
std::size_t cookieBytes{0};
char cookieError[4096 + 128];

void CookieProblem(const char *where, const char *problem) {
  std::snprintf(cookieError, sizeof cookieError, "%s: %s", where, problem);
}

// The file's first line, without the spaces after it, into `cookie`; it is
// made first if it is missing. False, with the problem in cookieError, if
// it cannot be read, is not its owner's alone, or is empty.
bool ReadCookieFile(const char *path) {
  int file{open(path, O_RDONLY | O_CLOEXEC)};
  if (file < 0 && errno == ENOENT) {
    int made{open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0400)};
    if (made >= 0) {
      char letters[20];
      std::uint8_t random[sizeof letters];
      while (getrandom(random, sizeof random, 0) != sizeof random) {
      }
      for (std::size_t i{0}; i < sizeof letters; ++i) {
        // 256 is not a multiple of 26, but the bias does not matter for a
        // cookie of 20 letters.
        letters[i] = static_cast<char>('A' + random[i] % 26);
      }
      bool written{write(made, letters, sizeof letters) ==
          static_cast<ssize_t>(sizeof letters)};
      close(made);
      if (!written) {
        CookieProblem(path, "cannot write the new cookie");
        return false;
      }
    } else if (errno != EEXIST) {
      CookieProblem(path, std::strerror(errno));
      return false;
    }
    // Made by this node or, at the same time, by another.
    file = open(path, O_RDONLY | O_CLOEXEC);
  }
  if (file < 0) {
    CookieProblem(path, std::strerror(errno));
    return false;
  }
  struct stat status;
  if (fstat(file, &status) != 0 || !S_ISREG(status.st_mode) ||
      status.st_uid != geteuid() || (status.st_mode & 077) != 0) {
    close(file);
    CookieProblem(path, "the cookie file must be its owner's and readable by "
                        "its owner only");
    return false;
  }
  ssize_t got{read(file, cookie, sizeof cookie)};
  close(file);
  if (got < 0) {
    CookieProblem(path, std::strerror(errno));
    return false;
  }
  std::size_t bytes{0};
  while (bytes < static_cast<std::size_t>(got) && cookie[bytes] != '\n') {
    ++bytes;
  }
  while (bytes > 0 && (cookie[bytes - 1] == ' ' || cookie[bytes - 1] == '\t' ||
                          cookie[bytes - 1] == '\r')) {
    --bytes;
  }
  if (bytes == 0) {
    CookieProblem(path, "the cookie file is empty");
    return false;
  }
  cookieBytes = bytes;
  return true;
}

void LoadCookie() {
  if (const char *text{std::getenv("MERK_COOKIE")}) {
    std::size_t bytes{std::strlen(text)};
    if (bytes == 0 || bytes > sizeof cookie) {
      CookieProblem("MERK_COOKIE", bytes == 0 ? "the cookie is empty"
                                              : "the cookie is too long");
      return;
    }
    std::memcpy(cookie, text, bytes);
    cookieBytes = bytes;
    return;
  }
  const char *home{std::getenv("HOME")};
  if (!home || !*home) {
    CookieProblem("~/.merkurius.cookie",
        "HOME is not set, and neither is MERK_COOKIE");
    return;
  }
  char path[4096];
  if (std::snprintf(path, sizeof path, "%s/.merkurius.cookie", home) >=
      static_cast<int>(sizeof path)) {
    CookieProblem("~/.merkurius.cookie", "HOME is too long");
    return;
  }
  ReadCookieFile(path);
}

// Null once the cookie is known, or why it is not.
const char *CookieError() {
  pthread_once(&cookieOnce, LoadCookie);
  return cookieBytes > 0 ? nullptr : cookieError;
}

// The HMAC under the cookie of the label, a challenge, and the answering
// node's id and then the other's.
void Answer(const std::uint8_t *challenge, Word answerHigh, Word answerLow,
    Word otherHigh, Word otherLow, std::uint8_t answer[Sha256::kDigestBytes]) {
  std::uint8_t data[sizeof kAnswerLabel + kChallengeBytes + 32];
  std::memcpy(data, kAnswerLabel, sizeof kAnswerLabel);
  std::uint8_t *at{data + sizeof kAnswerLabel};
  std::memcpy(at, challenge, kChallengeBytes);
  at += kChallengeBytes;
  Put64(at, answerHigh);
  Put64(at + 8, answerLow);
  Put64(at + 16, otherHigh);
  Put64(at + 24, otherLow);
  HmacSha256(cookie, cookieBytes, data, sizeof data, answer);
}

// Whether two answers are equal, in a time that does not depend on where
// they differ.
bool SameAnswer(const std::uint8_t *a, const std::uint8_t *b) {
  std::uint8_t differ{0};
  for (std::size_t i{0}; i < Sha256::kDigestBytes; ++i) {
    differ |= a[i] ^ b[i];
  }
  return differ == 0;
}

bool IsPeer(const Connection *connection, Word high, Word low) {
  return connection->peerHigh == high && connection->peerLow == low;
}

// Whether this node decides between its connections to the peer.
bool Decides(Word peerHigh, Word peerLow) {
  Word high, low;
  ThisNode(high, low);
  return high != peerHigh ? high > peerHigh : low > peerLow;
}

Connection *First() { return __atomic_load_n(&connections, __ATOMIC_ACQUIRE); }

// Whether the node is down. Called with the lock held.
bool IsLost(Word high, Word low) {
  for (Lost *l{lostNodes}; l; l = l->next) {
    if (l->high == high && l->low == low) {
      return true;
    }
  }
  return false;
}

// Called with the lock held.
Connection *CurrentOf(Word high, Word low) {
  for (Connection *c{First()}; c; c = c->next) {
    if (c->current && IsPeer(c, high, low)) {
      return c;
    }
  }
  return nullptr;
}

// A connection to the peer, other than `except`, that is not done, and that
// is still to be decided on if `undecided`. Called with the lock held.
Connection *OtherOf(
    const Connection *except, Word high, Word low, bool undecided) {
  for (Connection *c{First()}; c; c = c->next) {
    if (c != except && !c->done && IsPeer(c, high, low) &&
        (!undecided || (!c->current && !c->stopped))) {
      return c;
    }
  }
  return nullptr;
}

// Sends every byte of the parts; false on an error, or a send that makes no
// progress for a tick time (SO_SNDTIMEO).
bool SendAll(int socket, iovec *parts, int count) {
  msghdr message{};
  message.msg_iov = parts;
  message.msg_iovlen = count;
  for (;;) {
    while (message.msg_iovlen > 0 && message.msg_iov[0].iov_len == 0) {
      ++message.msg_iov;
      --message.msg_iovlen;
    }
    if (message.msg_iovlen == 0) {
      return true;
    }
    ssize_t sent{sendmsg(socket, &message, MSG_NOSIGNAL)};
    if (sent < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    auto left{static_cast<std::size_t>(sent)};
    while (left > 0) {
      iovec &part{message.msg_iov[0]};
      std::size_t taken{left < part.iov_len ? left : part.iov_len};
      part.iov_base = static_cast<char *>(part.iov_base) + taken;
      part.iov_len -= taken;
      left -= taken;
      if (part.iov_len == 0) {
        ++message.msg_iov;
        --message.msg_iovlen;
      }
    }
  }
}

// As recv, looking for what is there for a while before it blocks.
ssize_t Receive(int socket, void *into, std::size_t bytes) {
  if (std::int64_t spin{SpinNanoseconds()}; spin != 0) {
    std::int64_t end{Now() + spin};
    do {
      ssize_t got{recv(socket, into, bytes, MSG_DONTWAIT)};
      if (got >= 0 || errno != EAGAIN) {
        return got;
      }
      sched_yield();
    } while (Now() < end);
  }
  return recv(socket, into, bytes, 0);
}

bool ReadAll(int socket, void *into, std::size_t bytes) {
  auto *at{static_cast<char *>(into)};
  while (bytes > 0) {
    ssize_t got{Receive(socket, at, bytes)};
    if (got < 0 && errno == EINTR) {
      continue;
    }
    if (got <= 0) {
      return false;
    }
    at += got;
    bytes -= static_cast<std::size_t>(got);
  }
  return true;
}

// Writes a frame: false if the connection takes no more, or the write
// fails, which loses the connection. Called with the write lock held.
bool WriteLocked(Connection *c, std::uint32_t kind, const void *head,
    std::size_t headBytes, const void *body, std::size_t bodyBytes) {
  if (!c->writable) {
    return false;
  }
  if (__atomic_load_n(&c->silenced, __ATOMIC_RELAXED)) {
    // Lost in the partition.
    return true;
  }
  std::uint8_t header[kHeaderBytes];
  Put32(header, static_cast<std::uint32_t>(headBytes + bodyBytes));
  Put32(header + 4, kind);
  iovec parts[3]{{header, kHeaderBytes}, {const_cast<void *>(head), headBytes},
      {const_cast<void *>(body), bodyBytes}};
  if (!SendAll(c->socket, parts, 3)) {
    c->writable = false;
    shutdown(c->socket, SHUT_RDWR);
    return false;
  }
  __atomic_store_n(&c->lastSent, Now(), __ATOMIC_RELAXED);
  return true;
}

bool Write(Connection *c, std::uint32_t kind, const void *head,
    std::size_t headBytes, const void *body = nullptr,
    std::size_t bodyBytes = 0) {
  pthread_mutex_lock(&c->writeLock);
  bool written{WriteLocked(c, kind, head, headBytes, body, bodyBytes)};
  pthread_mutex_unlock(&c->writeLock);
  return written;
}

// This side writes nothing more on it; the peer sees the end of its input.
void StopWriting(Connection *c) {
  pthread_mutex_lock(&c->writeLock);
  if (c->writable) {
    c->writable = false;
    shutdown(c->socket, SHUT_WR);
  }
  pthread_mutex_unlock(&c->writeLock);
}

// Stops writing on the connections to c's peer that were decided before c.
void StopOthers(Connection *c) {
  for (;;) {
    pthread_mutex_lock(&lock);
    Connection *other{nullptr};
    for (Connection *x{First()}; x; x = x->next) {
      if (x != c && !x->current && !x->stopped && !x->done &&
          x->decision != 0 && x->decision < c->decision &&
          IsPeer(x, c->peerHigh, c->peerLow)) {
        other = x;
        break;
      }
    }
    if (other) {
      other->stopped = true;
      pthread_cond_broadcast(&changed);
    }
    pthread_mutex_unlock(&lock);
    if (!other) {
      return;
    }
    StopWriting(other);
  }
}

// Makes c the peer's current connection. Called with the lock held.
void MakeCurrent(Connection *c) {
  for (Connection *x{First()}; x; x = x->next) {
    if (IsPeer(x, c->peerHigh, c->peerLow)) {
      x->current = false;
    }
  }
  c->current = true;
  pthread_cond_broadcast(&changed);
}

// On the deciding node: c becomes current once no earlier decision waits
// for its acknowledgement.
void Decide(Connection *c) {
  pthread_mutex_lock(&lock);
  for (;;) {
    bool waiting{false};
    for (Connection *x{First()}; x; x = x->next) {
      if (x != c && x->upSent && !x->acknowledged && !x->done &&
          IsPeer(x, c->peerHigh, c->peerLow)) {
        waiting = true;
        break;
      }
    }
    if (!waiting || c->done) {
      break;
    }
    WaitUntil(-1);
  }
  std::uint8_t number[8];
  c->decision = ++decisions;
  Put64(number, c->decision);
  c->upSent = true;
  if (Write(c, kUp, number, sizeof number)) {
    MakeCurrent(c);
  }
  pthread_mutex_unlock(&lock);
}

// The frame goes on the peer's current connection, waiting while a
// connection to it is still to be decided on; false if there is none.
bool DialKnown(Word high, Word low);

// A node with no connection is connected to first, if this node knows its
// address or a peer tells it (DialKnown), so that a handle that came from a
// third node works.
bool SendToPeer(Word high, Word low, std::uint32_t kind, const void *head,
    std::size_t headBytes, const void *body, std::size_t bodyBytes) {
  bool dialed{false};
  for (;;) {
    pthread_mutex_lock(&lock);
    Connection *c{CurrentOf(high, low)};
    while (!c && OtherOf(nullptr, high, low, true)) {
      WaitUntil(-1);
      c = CurrentOf(high, low);
    }
    pthread_mutex_unlock(&lock);
    if (!c) {
      if (!dialed && DialKnown(high, low)) {
        dialed = true;
        continue;
      }
      return false;
    }
    if (Write(c, kind, head, headBytes, body, bodyBytes)) {
      return true;
    }
    // It was replaced or lost; the next current takes the frame.
    pthread_mutex_lock(&lock);
    if (c->current) {
      c->current = false;
      pthread_cond_broadcast(&changed);
    }
    pthread_mutex_unlock(&lock);
  }
}

void Lose(Connection *c) {
  pthread_mutex_lock(&c->socketLock);
  if (c->socket >= 0) {
    shutdown(c->socket, SHUT_RDWR);
  }
  pthread_mutex_unlock(&c->socketLock);
}

// Sends ticks on idle connections and loses silent ones.
void *Ticker(void *) {
  for (;;) {
    timespec quarter{static_cast<time_t>(tickTime / 4 / 1000000000),
        static_cast<long>(tickTime / 4 % 1000000000)};
    while (clock_nanosleep(CLOCK_MONOTONIC, 0, &quarter, &quarter) == EINTR) {
    }
    std::int64_t now{Now()};
    for (Connection *c{First()}; c; c = c->next) {
      if (__atomic_load_n(&c->done, __ATOMIC_ACQUIRE)) {
        continue;
      }
      if (now - __atomic_load_n(&c->lastHeard, __ATOMIC_RELAXED) >= tickTime) {
        Lose(c);
        continue;
      }
      if (now - __atomic_load_n(&c->lastSent, __ATOMIC_RELAXED) >=
              tickTime / 4 &&
          pthread_mutex_trylock(&c->writeLock) == 0) {
        WriteLocked(c, kTick, nullptr, 0, nullptr, 0);
        pthread_mutex_unlock(&c->writeLock);
      }
    }
  }
  return nullptr;
}

// The end of a connection, from its reader: nothing more is read or
// written, and the socket is closed.
void Finish(Connection *c) {
  shutdown(c->socket, SHUT_RDWR);
  pthread_mutex_lock(&c->writeLock);
  c->writable = false;
  pthread_mutex_lock(&c->socketLock);
  close(c->socket);
  c->socket = -1;
  pthread_mutex_unlock(&c->socketLock);
  pthread_mutex_unlock(&c->writeLock);
  pthread_mutex_lock(&lock);
  c->current = false;
  __atomic_store_n(&c->done, true, __ATOMIC_RELEASE);
  pthread_cond_broadcast(&changed);
  // The node is down once no connection to it is left; under the lock, so
  // that no connection to it is registered meanwhile.
  bool down{!IsLost(c->peerHigh, c->peerLow) &&
      !OtherOf(nullptr, c->peerHigh, c->peerLow, false)};
  if (down) {
    auto *lost{static_cast<Lost *>(Malloc(sizeof(Lost)))};
    *lost = {lostNodes, c->peerHigh, c->peerLow};
    lostNodes = lost;
  }
  pthread_mutex_unlock(&lock);
  if (down) {
    // The lost node's GPU memory is let go before its monitors fire, so
    // that a watcher that has seen noconnection takes no direct message
    // from it after that (node-routes.h).
    CloseNodeHops(c->peerHigh, c->peerLow, false);
    PeerDown(c->peerHigh, c->peerLow);
  }
}

// `up` on the other node: c becomes current, unless a later decision has.
// False for a frame the deciding node would not send.
bool Up(Connection *c, const std::uint8_t *frame, std::size_t size) {
  if (size != 8 || Decides(c->peerHigh, c->peerLow)) {
    return false;
  }
  std::uint64_t decision{Get64(frame)};
  pthread_mutex_lock(&lock);
  Connection *current{CurrentOf(c->peerHigh, c->peerLow)};
  bool later{!current || current->decision < decision};
  c->decision = decision;
  if (later) {
    // Acknowledged before it is current, so that nothing is written on it
    // before the `ack`.
    if (Write(c, kAck, nullptr, 0)) {
      MakeCurrent(c);
    }
  } else {
    c->stopped = true;
    pthread_cond_broadcast(&changed);
  }
  pthread_mutex_unlock(&lock);
  if (later) {
    StopOthers(c);
  } else {
    StopWriting(c);
  }
  return true;
}

bool Ack(Connection *c, std::size_t size) {
  if (size != 0 || !Decides(c->peerHigh, c->peerLow)) {
    return false;
  }
  pthread_mutex_lock(&lock);
  bool expected{c->upSent && !c->acknowledged};
  c->acknowledged = true;
  pthread_cond_broadcast(&changed);
  pthread_mutex_unlock(&lock);
  if (expected) {
    StopOthers(c);
  }
  return expected;
}

// Waits, on the current connection, until every other connection to the
// peer is read to the end, so that messages sent on them come first.
void WaitForOthers(Connection *c) {
  pthread_mutex_lock(&lock);
  while (c->current && OtherOf(c, c->peerHigh, c->peerLow, false)) {
    WaitUntil(-1);
  }
  pthread_mutex_unlock(&lock);
}

bool Message(Connection *c, const std::uint8_t *frame, std::size_t size) {
  if (size < kHandleBytes) {
    return false;
  }
  WaitForOthers(c);
  return Route(GetHandle(frame), frame + kHandleBytes, size - kHandleBytes) !=
      Delivery::Undecodable;
}

bool Lookup(Connection *c, const std::uint8_t *frame, std::size_t size) {
  if (size < kLookupHeadBytes) {
    return false;
  }
  std::uint64_t length{Get64(frame + 8 + kFingerprintBytes)};
  std::size_t left{size - kLookupHeadBytes};
  if (length > left || (length + 7) / 8 * 8 != left) {
    return false;
  }
  const std::uint8_t *text{frame + kLookupHeadBytes};
  if (std::memchr(text, '\0', length)) {
    return false;
  }
  auto *name{static_cast<char *>(Malloc(length + 1))};
  std::memcpy(name, text, length);
  name[length] = '\0';
  Handle found{};
  std::int64_t status{LookupForPeer(name, frame + 8, found)};
  std::free(name);
  std::uint8_t answer[kFoundBytes]{};
  std::memcpy(answer, frame, 8);
  Put64(answer + 8, static_cast<std::uint64_t>(status));
  if (status == 0) {
    PutHandle(answer + 16, found);
  }
  SendToPeer(c->peerHigh, c->peerLow, kFound, answer, sizeof answer, nullptr, 0);
  return true;
}

bool Found(Connection *c, const std::uint8_t *frame, std::size_t size) {
  if (size != kFoundBytes) {
    return false;
  }
  std::uint64_t request{Get64(frame)};
  std::uint64_t status{Get64(frame + 8)};
  Handle handle{GetHandle(frame + 16)};
  // A handle of another node, or of a place, is not one of its names'.
  if (status > 2 || (status == 0 &&
                        (!IsPeer(c, handle.nodeHigh, handle.nodeLow) ||
                            handle.placeAndSlot >> kPlaceShift != 0))) {
    return false;
  }
  pthread_mutex_lock(&lock);
  for (Pending *p{pendings}; p; p = p->next) {
    if (p->request == request && !p->answered &&
        IsPeer(c, p->peerHigh, p->peerLow)) {
      p->answered = true;
      p->status = static_cast<std::int64_t>(status);
      p->handle = handle;
      pthread_cond_broadcast(&changed);
      break;
    }
  }
  pthread_mutex_unlock(&lock);
  return true;
}

// Frames about monitors keep their order with the messages: a `down` comes
// after what the target sent before it ended.
bool MonitorFrame(Connection *c, const std::uint8_t *frame, std::size_t size) {
  if (size != kMonitorBytes) {
    return false;
  }
  Handle target{GetHandle(frame + 8)};
  if (!IsThisNode(target.nodeHigh, target.nodeLow)) {
    return false;
  }
  WaitForOthers(c);
  MonitorForPeer(c->peerHigh, c->peerLow, Get64(frame), target);
  return true;
}

bool DemonitorFrame(
    Connection *c, const std::uint8_t *frame, std::size_t size) {
  if (size != 8) {
    return false;
  }
  WaitForOthers(c);
  DemonitorForPeer(c->peerHigh, c->peerLow, Get64(frame));
  return true;
}

bool DownFrame(Connection *c, const std::uint8_t *frame, std::size_t size) {
  if (size < kDownHeadBytes) {
    return false;
  }
  std::uint64_t kind{Get64(frame + 8)};
  std::uint64_t length{Get64(frame + 16)};
  std::size_t left{size - kDownHeadBytes};
  // noconnection is never the peer's to say.
  if (kind < std::uint64_t{kDownNormal} ||
      kind > std::uint64_t{kDownKernelEnded} || length > left ||
      (length + 7) / 8 * 8 != left) {
    return false;
  }
  const std::uint8_t *text{frame + kDownHeadBytes};
  if (std::memchr(text, '\0', length)) {
    return false;
  }
  auto *copy{static_cast<char *>(Malloc(length + 1))};
  std::memcpy(copy, text, length);
  copy[length] = '\0';
  WaitForOthers(c);
  bool valid{DownFromPeer(c->peerHigh, c->peerLow, Get64(frame),
      static_cast<std::int64_t>(kind), copy)};
  std::free(copy);
  return valid;
}

bool StopFrame(Connection *c, const std::uint8_t *frame, std::size_t size) {
  if (size != kHandleBytes) {
    return false;
  }
  Handle target{GetHandle(frame)};
  if (!IsThisNode(target.nodeHigh, target.nodeLow)) {
    return false;
  }
  WaitForOthers(c);
  StopForPeer(target);
  return true;
}

// Reads frames until the connection ends, or a frame is not one the peer
// may send, which ends it too.
// A node joining the job, on node 0 during start-up: its rank and the
// address it listens on. Two nodes with one rank end the job, as the
// launcher made a mistake.
bool JoinFrame(Connection *c, const std::uint8_t *frame, std::size_t size) {
  if (size < 16) {
    return false;
  }
  std::uint64_t rank{Get64(frame)};
  std::uint64_t length{Get64(frame + 8)};
  if (length >= kAddressBytes || length > size - 16) {
    return false;
  }
  pthread_mutex_lock(&lock);
  bool starting{thisRank == 0 && !tableKnown && members};
  bool valid{starting && rank >= 1 &&
      rank < static_cast<std::uint64_t>(memberCount)};
  if (valid && members[rank].joined) {
    pthread_mutex_unlock(&lock);
    char text[64];
    std::snprintf(text, sizeof text, "%llu",
        static_cast<unsigned long long>(rank));
    Fail("two nodes joined the job as rank ", text);
  }
  if (valid) {
    Member &m{members[rank]};
    m.high = c->peerHigh;
    m.low = c->peerLow;
    std::memcpy(m.address, frame + 16, length);
    m.address[length] = '\0';
    m.joined = true;
    pthread_cond_broadcast(&changed);
  }
  pthread_mutex_unlock(&lock);
  return valid;
}

// The job's end, from node 0, on a worker.
bool EndFrame(Connection *c, std::size_t size) {
  pthread_mutex_lock(&lock);
  bool valid{size == 0 && IsPeer(c, rootHigh, rootLow) &&
      ((thisRank > 0 && !spmd && tableKnown) || startedNode)};
  if (valid) {
    ended = true;
    pthread_cond_broadcast(&changed);
  }
  pthread_mutex_unlock(&lock);
  return valid;
}

// A node that this one started has connected back with its token, and the
// address it listens on, which third nodes ask this node for.
bool StartedFrame(Connection *c, const std::uint8_t *frame, std::size_t size) {
  if (size < kStartTokenBytes + 8) {
    return false;
  }
  std::uint64_t length{Get64(frame + kStartTokenBytes)};
  if (length >= kAddressBytes || length > size - kStartTokenBytes - 8) {
    return false;
  }
  if (!StartedWithToken(frame, c->peerHigh, c->peerLow)) {
    return false;
  }
  char address[kAddressBytes];
  std::memcpy(address, frame + kStartTokenBytes + 8, length);
  address[length] = '\0';
  pthread_mutex_lock(&lock);
  Remember(c->peerHigh, c->peerLow, address);
  pthread_mutex_unlock(&lock);
  return true;
}

// A peer asks for a node's address: the answer is `here`, empty if this node
// knows none.
bool WhereFrame(Connection *c, const std::uint8_t *frame, std::size_t size) {
  if (size != 24) {
    return false;
  }
  char address[kAddressBytes]{};
  pthread_mutex_lock(&lock);
  bool known{AddressOf(Get64(frame + 8), Get64(frame + 16), address)};
  pthread_mutex_unlock(&lock);
  std::size_t length{known ? std::strlen(address) : 0};
  std::uint8_t answer[16 + kAddressBytes]{};
  Put64(answer, Get64(frame));
  Put64(answer + 8, length);
  std::memcpy(answer + 16, address, length);
  SendToPeer(c->peerHigh, c->peerLow, kHere, answer, 16 + (length + 7) / 8 * 8,
      nullptr, 0);
  return true;
}

// A peer's answer to this node's `where`: an answer for no question waiting
// is dropped, as the question may have timed out.
bool HereFrame(Connection *c, const std::uint8_t *frame, std::size_t size) {
  if (size < 16) {
    return false;
  }
  std::uint64_t request{Get64(frame)};
  std::uint64_t length{Get64(frame + 8)};
  if (length >= kAddressBytes || length > size - 16) {
    return false;
  }
  pthread_mutex_lock(&lock);
  for (Where *w{wheres}; w; w = w->next) {
    if (w->request == request) {
      if (length > 0 && !w->found) {
        std::memcpy(w->address, frame + 16, length);
        w->address[length] = '\0';
        w->found = true;
      }
      if (w->waiting > 0) {
        --w->waiting;
      }
      pthread_cond_broadcast(&changed);
    }
  }
  pthread_mutex_unlock(&lock);
  return true;
}

// A peer's GPU process asks for a direct route to a process of this node
// (node-routes.h). Answered on the reader's thread: attaching the peer's
// memory takes no lock that waits for a GPU.
bool RouteFrame(Connection *c, const std::uint8_t *frame, std::size_t size) {
  if (size != 8 + sizeof(NodeRouteRequest)) {
    return false;
  }
  NodeRouteRequest request;
  std::memcpy(&request, frame + 8, sizeof request);
  std::uint8_t answer[8 + sizeof(NodeRouteAnswer)]{};
  NodeRouteAnswer routed{};
  AnswerNodeRoute(c->peerHigh, c->peerLow, request, routed);
  std::memcpy(answer, frame, 8);
  std::memcpy(answer + 8, &routed, sizeof routed);
  SendToPeer(c->peerHigh, c->peerLow, kRouted, answer, sizeof answer,
      nullptr, 0);
  return true;
}

// The answer to a question of this node's, `routed` or `released`: one for
// no question waiting is dropped, as the question may have timed out.
bool AnswerFrame(Connection *c, const std::uint8_t *frame, std::size_t size,
    bool routed) {
  if (size != (routed ? 8 + sizeof(NodeRouteAnswer) : 8)) {
    return false;
  }
  std::uint64_t request{Get64(frame)};
  pthread_mutex_lock(&lock);
  for (Ask *a{asks}; a; a = a->next) {
    if (a->request == request && IsPeer(c, a->high, a->low)) {
      if (routed) {
        std::memcpy(&a->answer, frame + 8, sizeof a->answer);
      }
      a->answered = true;
      pthread_cond_broadcast(&changed);
    }
  }
  pthread_mutex_unlock(&lock);
  return true;
}

// A peer is about to exit: this node's kernels let go of its memory before
// the answer (node-routes.h).
bool ReleaseFrame(Connection *c, const std::uint8_t *frame, std::size_t size) {
  if (size != 8) {
    return false;
  }
  CloseNodeHops(c->peerHigh, c->peerLow, false);
  SendToPeer(c->peerHigh, c->peerLow, kReleased, frame, 8, nullptr, 0);
  return true;
}

// The job's table, from node 0, once: each rank's id and address.
bool TableFrame(Connection *c, const std::uint8_t *frame, std::size_t size) {
  if (size < 8) {
    return false;
  }
  std::uint64_t count{Get64(frame)};
  pthread_mutex_lock(&lock);
  bool valid{thisRank > 0 && !tableKnown && members &&
      IsPeer(c, rootHigh, rootLow) &&
      count == static_cast<std::uint64_t>(memberCount)};
  std::size_t at{8};
  for (std::uint64_t r{0}; valid && r < count; ++r) {
    if (size - at < 24) {
      valid = false;
      break;
    }
    std::uint64_t length{Get64(frame + at + 16)};
    std::uint64_t padded{(length + 7) / 8 * 8};
    if (length >= kAddressBytes || padded > size - at - 24) {
      valid = false;
      break;
    }
    Member &m{members[r]};
    m.high = Get64(frame + at);
    m.low = Get64(frame + at + 8);
    std::memcpy(m.address, frame + at + 24, length);
    m.address[length] = '\0';
    m.joined = true;
    at += 24 + padded;
  }
  Word high, low;
  ThisNode(high, low);
  if (valid && (members[thisRank].high != high || members[thisRank].low != low)) {
    valid = false;
  }
  if (valid) {
    tableKnown = true;
    pthread_cond_broadcast(&changed);
  }
  pthread_mutex_unlock(&lock);
  return valid;
}

void Read(Connection *c) {
  std::uint8_t *buffer{nullptr};
  std::size_t capacity{0};
  for (;;) {
    std::uint8_t header[kHeaderBytes];
    if (!ReadAll(c->socket, header, sizeof header)) {
      break;
    }
    std::size_t size{Get32(header)};
    std::uint32_t kind{Get32(header + 4)};
    // The buffer grows as the bytes arrive, so a length alone allocates
    // nothing.
    std::size_t got{0};
    bool complete{true};
    while (got < size) {
      if (got == capacity) {
        std::size_t grown{capacity < 65536 ? 65536 : 2 * capacity};
        capacity = grown < size ? grown : size;
        buffer = static_cast<std::uint8_t *>(std::realloc(buffer, capacity));
        if (!buffer) {
          Fail("out of memory", "");
        }
      }
      std::size_t chunk{(capacity < size ? capacity : size) - got};
      if (!ReadAll(c->socket, buffer + got, chunk)) {
        complete = false;
        break;
      }
      got += chunk;
    }
    if (!complete) {
      break;
    }
    if (__atomic_load_n(&c->silenced, __ATOMIC_RELAXED)) {
      continue;
    }
    __atomic_store_n(&c->lastHeard, Now(), __ATOMIC_RELAXED);
    bool valid{false};
    switch (kind) {
    case kUp:
      valid = Up(c, buffer, size);
      break;
    case kAck:
      valid = Ack(c, size);
      break;
    case kMessage:
      valid = Message(c, buffer, size);
      break;
    case kLookup:
      valid = Lookup(c, buffer, size);
      break;
    case kFound:
      valid = Found(c, buffer, size);
      break;
    case kTick:
      valid = size == 0;
      break;
    case kMonitor:
      valid = MonitorFrame(c, buffer, size);
      break;
    case kDemonitor:
      valid = DemonitorFrame(c, buffer, size);
      break;
    case kDown:
      valid = DownFrame(c, buffer, size);
      break;
    case kStop:
      valid = StopFrame(c, buffer, size);
      break;
    case kJoin:
      valid = JoinFrame(c, buffer, size);
      break;
    case kTable:
      valid = TableFrame(c, buffer, size);
      break;
    case kEnd:
      valid = EndFrame(c, size);
      break;
    case kStarted:
      valid = StartedFrame(c, buffer, size);
      break;
    case kWhere:
      valid = WhereFrame(c, buffer, size);
      break;
    case kHere:
      valid = HereFrame(c, buffer, size);
      break;
    case kRoute:
      valid = RouteFrame(c, buffer, size);
      break;
    case kRouted:
      valid = AnswerFrame(c, buffer, size, true);
      break;
    case kRelease:
      valid = ReleaseFrame(c, buffer, size);
      break;
    case kReleased:
      valid = AnswerFrame(c, buffer, size, false);
      break;
    }
    if (!valid) {
      break;
    }
  }
  std::free(buffer);
  Finish(c);
}

void *Reader(void *argument) {
  onReader = true;
  Read(static_cast<Connection *>(argument));
  return nullptr;
}

void SetTimeout(int socket, int option, std::int64_t nanoseconds) {
  timeval time{static_cast<time_t>(nanoseconds / 1000000000),
      static_cast<suseconds_t>(nanoseconds % 1000000000 / 1000)};
  setsockopt(socket, SOL_SOCKET, option, &time, sizeof time);
}

// Both sides send `MERK`, the version, their id and a random challenge, and
// read the other's; then each sends its answer to the other's challenge,
// and checks the other's answer to its own: null and the peer's id, or why
// the connection is refused. A handshake that hears nothing for a tick time
// fails.
const char *Handshake(int socket, Word &peerHigh, Word &peerLow) {
  int one{1};
  setsockopt(socket, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
  SetTimeout(socket, SO_SNDTIMEO, tickTime);
  SetTimeout(socket, SO_RCVTIMEO, tickTime);
  Word high, low;
  ThisNode(high, low);
  std::uint8_t hello[kHelloBytes];
  std::memcpy(hello, "MERK", 4);
  Put32(hello + 4, kVersion);
  Put64(hello + 8, high);
  Put64(hello + 16, low);
  std::uint8_t *challenge{hello + 24};
  while (getrandom(challenge, kChallengeBytes, 0) !=
      static_cast<ssize_t>(kChallengeBytes)) {
  }
  iovec part{hello, sizeof hello};
  if (!SendAll(socket, &part, 1)) {
    return "the other node did not take the handshake";
  }
  std::uint8_t theirs[kHelloBytes];
  if (!ReadAll(socket, theirs, sizeof theirs)) {
    return "the other node did not answer the handshake";
  }
  if (std::memcmp(theirs, "MERK", 4) != 0) {
    return "the other side is not a Merkurius node";
  }
  if (Get32(theirs + 4) != kVersion) {
    return "the other node speaks another version of the protocol";
  }
  peerHigh = Get64(theirs + 8);
  peerLow = Get64(theirs + 16);
  if (peerHigh == high && peerLow == low) {
    return "a node cannot connect to itself";
  }
  std::uint8_t answer[Sha256::kDigestBytes];
  Answer(theirs + 24, high, low, peerHigh, peerLow, answer);
  iovec answerPart{answer, sizeof answer};
  if (!SendAll(socket, &answerPart, 1)) {
    return "the other node did not take the handshake";
  }
  std::uint8_t theirAnswer[Sha256::kDigestBytes];
  if (!ReadAll(socket, theirAnswer, sizeof theirAnswer)) {
    return "the other node did not answer the handshake";
  }
  std::uint8_t expected[Sha256::kDigestBytes];
  Answer(challenge, peerHigh, peerLow, high, low, expected);
  if (!SameAnswer(theirAnswer, expected)) {
    return "the other node has another cookie";
  }
  SetTimeout(socket, SO_RCVTIMEO, 0);
  return nullptr;
}

// Publishes a connection whose handshake is done, and on the deciding node
// decides on it; null, with the socket closed, for a node that is down.
Connection *Register(int socket, Word peerHigh, Word peerLow) {
  auto *c{static_cast<Connection *>(Malloc(sizeof(Connection)))};
  c->peerHigh = peerHigh;
  c->peerLow = peerLow;
  c->current = false;
  c->stopped = false;
  c->done = false;
  c->decision = 0;
  c->upSent = false;
  c->acknowledged = false;
  pthread_mutex_init(&c->writeLock, nullptr);
  c->writable = true;
  pthread_mutex_init(&c->socketLock, nullptr);
  c->socket = socket;
  c->lastHeard = Now();
  c->lastSent = c->lastHeard;
  c->silenced = false;
  pthread_mutex_lock(&lock);
  if (IsLost(peerHigh, peerLow)) {
    pthread_mutex_unlock(&lock);
    pthread_mutex_destroy(&c->writeLock);
    pthread_mutex_destroy(&c->socketLock);
    std::free(c);
    close(socket);
    return nullptr;
  }
  c->next = connections;
  __atomic_store_n(&connections, c, __ATOMIC_RELEASE);
  bool known{false};
  for (Peer *p{peers}; p && !known; p = p->next) {
    known = p->high == peerHigh && p->low == peerLow;
  }
  if (!known) {
    auto *peer{static_cast<Peer *>(Malloc(sizeof(Peer)))};
    *peer = {peers, peerHigh, peerLow, ++peerCount};
    peers = peer;
  }
  pthread_mutex_unlock(&lock);
  if (Decides(peerHigh, peerLow)) {
    Decide(c);
  }
  return c;
}

// An accepted connection's thread: the handshake, then its reader.
void *Join(void *argument) {
  int socket{static_cast<int>(reinterpret_cast<std::intptr_t>(argument))};
  Word peerHigh, peerLow;
  if (Handshake(socket, peerHigh, peerLow)) {
    close(socket);
    return nullptr;
  }
  if (Connection * c{Register(socket, peerHigh, peerLow)}) {
    Read(c);
  }
  return nullptr;
}

void *Accept(void *argument) {
  int listener{static_cast<int>(reinterpret_cast<std::intptr_t>(argument))};
  for (;;) {
    int socket{accept4(listener, nullptr, nullptr, SOCK_CLOEXEC)};
    if (socket < 0) {
      if (errno != EINTR && errno != ECONNABORTED) {
        // Out of descriptors or memory, say: try again a little later.
        timespec pause{0, 100000000};
        nanosleep(&pause, nullptr);
      }
      continue;
    }
    StartThread(Join, reinterpret_cast<void *>(std::intptr_t{socket}));
  }
  return nullptr;
}

// Why something failed, in a buffer of its caller's, so that threads that
// are not processes, and the start-up before main, can say it too.
struct Problem {
  char text[1024];
};

void Say(Problem &problem, const char *what, const char *detail) {
  std::snprintf(problem.text, sizeof problem.text, "%s: %s", what, detail);
}

void SaySystem(Problem &problem, const char *what, int error) {
  char buffer[128];
  Say(problem, what, strerror_r(error, buffer, sizeof buffer));
}

// A copy of a text on the calling thread's heap, for Merkurius.
const char *HeapCopy(const char *text) {
  std::size_t bytes{std::strlen(text)};
  auto *copy{static_cast<char *>(Allocate((bytes + 8) & ~std::size_t{7}))};
  std::memcpy(copy, text, bytes + 1);
  return copy;
}

// Splits "host:port" at its last colon, and "[host]:port" too; false if
// there is no colon, or a part is too long.
bool SplitAddress(const char *address, char (&host)[256], char (&port)[32]) {
  const char *colon{std::strrchr(address, ':')};
  if (!colon) {
    return false;
  }
  const char *start{address};
  const char *end{colon};
  if (end - start >= 2 && *start == '[' && end[-1] == ']') {
    ++start;
    --end;
  }
  auto hostBytes{static_cast<std::size_t>(end - start)};
  std::size_t portBytes{std::strlen(colon + 1)};
  if (hostBytes >= sizeof host || portBytes >= sizeof port || portBytes == 0) {
    return false;
  }
  std::memcpy(host, start, hostBytes);
  host[hostBytes] = '\0';
  std::memcpy(port, colon + 1, portBytes + 1);
  return true;
}

// The addresses of "host:port": false, and why there are none.
bool Addresses(const char *address, bool passive, addrinfo *&found,
    Problem &problem) {
  char host[256];
  char port[32];
  if (!SplitAddress(address, host, port)) {
    Say(problem, "not an address of the form host:port", address);
    return false;
  }
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = passive ? AI_PASSIVE : 0;
  int error{getaddrinfo(host[0] ? host : nullptr, port, &hints, &found)};
  if (error) {
    Say(problem, address, gai_strerror(error));
    return false;
  }
  return true;
}

// Listens on "host:port", where port 0 picks a free one, and accepts
// connections on a thread of its own: false, and why not.
bool Bind(const char *address, std::int64_t &port, Problem &problem) {
  addrinfo *found;
  if (!Addresses(address, true, found, problem)) {
    return false;
  }
  int listener{-1};
  int last{0};
  for (addrinfo *a{found}; a && listener < 0; a = a->ai_next) {
    listener = socket(a->ai_family, a->ai_socktype | SOCK_CLOEXEC, 0);
    if (listener < 0) {
      last = errno;
      continue;
    }
    int one{1};
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (bind(listener, a->ai_addr, a->ai_addrlen) != 0 ||
        ::listen(listener, 128) != 0) {
      last = errno;
      close(listener);
      listener = -1;
    }
  }
  freeaddrinfo(found);
  if (listener < 0) {
    SaySystem(problem, address, last);
    return false;
  }
  sockaddr_storage bound{};
  socklen_t bytes{sizeof bound};
  getsockname(listener, reinterpret_cast<sockaddr *>(&bound), &bytes);
  port = bound.ss_family == AF_INET6
      ? ntohs(reinterpret_cast<sockaddr_in6 *>(&bound)->sin6_port)
      : ntohs(reinterpret_cast<sockaddr_in *>(&bound)->sin_port);
  StartThread(Accept, reinterpret_cast<void *>(std::intptr_t{listener}));
  char host[256], service[32];
  pthread_mutex_lock(&lock);
  if (!listening && SplitAddress(address, host, service)) {
    std::snprintf(listenHost, sizeof listenHost, "%s", host);
    listenPort = port;
    listening = true;
  }
  pthread_mutex_unlock(&lock);
  return true;
}

// Connects to the node listening on "host:port": true and its id once the
// connection is current, or false and why not. `refused` says whether
// nobody listened there, which a node joining a job tries again.
bool Dial(const char *address, Word &peerHigh, Word &peerLow,
    Problem &problem, bool *refused = nullptr) {
  addrinfo *found;
  if (!Addresses(address, false, found, problem)) {
    return false;
  }
  int connected{-1};
  int last{0};
  for (addrinfo *a{found}; a && connected < 0; a = a->ai_next) {
    connected = socket(a->ai_family, a->ai_socktype | SOCK_CLOEXEC, 0);
    if (connected < 0) {
      last = errno;
      continue;
    }
    if (::connect(connected, a->ai_addr, a->ai_addrlen) != 0) {
      last = errno;
      close(connected);
      connected = -1;
    }
  }
  freeaddrinfo(found);
  if (connected < 0) {
    if (refused) {
      *refused = last == ECONNREFUSED;
    }
    SaySystem(problem, address, last);
    return false;
  }
  if (const char *why{Handshake(connected, peerHigh, peerLow)}) {
    close(connected);
    Say(problem, address, why);
    return false;
  }
  Connection *c{Register(connected, peerHigh, peerLow)};
  if (!c) {
    Say(problem, address,
        "the node was lost before, and is not connected to again: it must "
        "start again");
    return false;
  }
  StartThread(Reader, c);
  // The other node decides; wait for a current connection to it, this one
  // or one that replaced it.
  std::int64_t deadline{Now() + tickTime};
  pthread_mutex_lock(&lock);
  while (!CurrentOf(peerHigh, peerLow) && !c->done && Now() < deadline) {
    WaitUntil(deadline);
  }
  bool connectedNow{CurrentOf(peerHigh, peerLow) != nullptr};
  pthread_mutex_unlock(&lock);
  if (!connectedNow) {
    Say(problem, address, "the connection closed during the handshake");
    return false;
  }
  return true;
}

// The address of a node of the job's table, or of one this node knows:
// false if none. Called with the lock held.
bool AddressOf(Word high, Word low, char (&address)[kAddressBytes]) {
  if (const Member *m{MemberOf(high, low)}) {
    std::memcpy(address, m->address, kAddressBytes);
    return true;
  }
  for (Known *k{knowns}; k; k = k->next) {
    if (k->high == high && k->low == low) {
      std::memcpy(address, k->address, kAddressBytes);
      return true;
    }
  }
  return false;
}

// Records a node's address, unless it is known. Called with the lock held.
void Remember(Word high, Word low, const char *address) {
  char known[kAddressBytes];
  if (AddressOf(high, low, known)) {
    return;
  }
  auto *k{static_cast<Known *>(Malloc(sizeof(Known)))};
  k->next = knowns;
  k->high = high;
  k->low = low;
  std::snprintf(k->address, sizeof k->address, "%s", address);
  knowns = k;
}

// Asks every peer with a current connection for the node's address, and
// waits for the first that knows it, or for all to say they do not, up to
// ten seconds: false if none does.
bool AskWhere(Word high, Word low, char (&address)[kAddressBytes]) {
  pthread_mutex_lock(&lock);
  std::uint64_t count{0};
  for (Peer *p{peers}; p; p = p->next) {
    if (CurrentOf(p->high, p->low) && !(p->high == high && p->low == low)) {
      ++count;
    }
  }
  if (count == 0) {
    pthread_mutex_unlock(&lock);
    return false;
  }
  auto *asked{static_cast<Peer *>(Malloc(sizeof(Peer) * count))};
  std::uint64_t n{0};
  for (Peer *p{peers}; p && n < count; p = p->next) {
    if (CurrentOf(p->high, p->low) && !(p->high == high && p->low == low)) {
      asked[n++] = *p;
    }
  }
  Where where{wheres, ++requests, count, false, {}};
  wheres = &where;
  pthread_mutex_unlock(&lock);
  std::uint8_t frame[24];
  Put64(frame, where.request);
  Put64(frame + 8, high);
  Put64(frame + 16, low);
  for (std::uint64_t i{0}; i < n; ++i) {
    if (!SendToPeer(asked[i].high, asked[i].low, kWhere, frame, sizeof frame,
            nullptr, 0)) {
      pthread_mutex_lock(&lock);
      --where.waiting;
      pthread_mutex_unlock(&lock);
    }
  }
  std::free(asked);
  std::int64_t deadline{Now() + std::int64_t{10} * 1000000000};
  pthread_mutex_lock(&lock);
  while (!where.found && where.waiting > 0 && Now() < deadline) {
    WaitUntil(deadline);
  }
  for (Where **w{&wheres}; *w; w = &(*w)->next) {
    if (*w == &where) {
      *w = where.next;
      break;
    }
  }
  bool found{where.found};
  if (found) {
    std::memcpy(address, where.address, kAddressBytes);
    Remember(high, low, address);
  }
  pthread_mutex_unlock(&lock);
  return found;
}

// Connects to a node that has no connection: false if this node knows no
// address for it and, off a reader's thread, no peer does; if it was lost;
// or if the connection fails.
bool DialKnown(Word high, Word low) {
  char address[kAddressBytes];
  pthread_mutex_lock(&lock);
  bool lost{IsLost(high, low)};
  bool known{!lost && AddressOf(high, low, address)};
  pthread_mutex_unlock(&lock);
  if (lost || (!known && (onReader || !AskWhere(high, low, address)))) {
    return false;
  }
  pthread_mutex_lock(&dialLock);
  pthread_mutex_lock(&lock);
  bool connected{CurrentOf(high, low) != nullptr};
  pthread_mutex_unlock(&lock);
  if (!connected) {
    Problem problem;
    Word peerHigh, peerLow;
    connected = Dial(address, peerHigh, peerLow, problem) &&
        peerHigh == high && peerLow == low;
  }
  pthread_mutex_unlock(&dialLock);
  return connected;
}

} // namespace

namespace merkurius::runtime {

Delivery Route(
    const Handle &handle, const std::uint8_t *bytes, std::size_t size) {
  if (IsThisNode(handle.nodeHigh, handle.nodeLow)) {
    // A place this node does not have finds no mailbox: Temporary (GPU
    // processes, docs/INPROGRESS.md): until the bridge, that is every place
    // but the host.
    return DeliverEncoded(handle, bytes, size);
  }
  pthread_once(&once, Initialize);
  if (size > 0xFFFFFFFFu - kHandleBytes) {
    Fail("a message is too large to send to another node: its encoding is "
         "over 4 GiB",
        "");
  }
  std::uint8_t head[kHandleBytes];
  PutHandle(head, handle);
  return SendToPeer(handle.nodeHigh, handle.nodeLow, kMessage, head,
             sizeof head, bytes, size)
      ? Delivery::Delivered
      : Delivery::Dropped;
}

bool SendMonitorToPeer(
    Word peerHigh, Word peerLow, std::uint64_t id, const Handle &target) {
  pthread_once(&once, Initialize);
  std::uint8_t head[kMonitorBytes];
  Put64(head, id);
  PutHandle(head + 8, target);
  return SendToPeer(peerHigh, peerLow, kMonitor, head, sizeof head, nullptr, 0);
}

void SendDemonitorToPeer(Word peerHigh, Word peerLow, std::uint64_t id) {
  pthread_once(&once, Initialize);
  std::uint8_t head[8];
  Put64(head, id);
  // Lost or not, the monitor is gone here.
  SendToPeer(peerHigh, peerLow, kDemonitor, head, sizeof head, nullptr, 0);
}

void SendDownToPeer(Word peerHigh, Word peerLow, std::uint64_t peerId,
    std::int64_t kind, const char *text) {
  pthread_once(&once, Initialize);
  std::size_t length{std::strlen(text)};
  std::size_t padded{(length + 7) / 8 * 8};
  if (padded > 0xFFFF0000u) {
    length = 0;
    padded = 0;
  }
  std::uint8_t head[kDownHeadBytes];
  Put64(head, peerId);
  Put64(head + 8, static_cast<std::uint64_t>(kind));
  Put64(head + 16, length);
  auto *body{static_cast<std::uint8_t *>(Malloc(padded + 1))};
  std::memset(body, 0, padded + 1);
  std::memcpy(body, text, length);
  // A peer that is lost fires the monitor itself, with noconnection.
  SendToPeer(peerHigh, peerLow, kDown, head, sizeof head, body, padded);
  std::free(body);
}

void SendStopToPeer(const Handle &target) {
  pthread_once(&once, Initialize);
  std::uint8_t head[kHandleBytes];
  PutHandle(head, target);
  SendToPeer(
      target.nodeHigh, target.nodeLow, kStop, head, sizeof head, nullptr, 0);
}

std::uint64_t LivePeers(std::uint64_t *numbers, std::uint64_t capacity) {
  pthread_once(&once, Initialize);
  pthread_mutex_lock(&lock);
  std::uint64_t count{0};
  for (Peer *p{peers}; p && count < capacity; p = p->next) {
    Connection *c{CurrentOf(p->high, p->low)};
    if (c && !__atomic_load_n(&c->silenced, __ATOMIC_RELAXED)) {
      numbers[count++] = NumberOf(p);
    }
  }
  pthread_mutex_unlock(&lock);
  return count;
}

bool Partition(std::uint64_t number) {
  pthread_once(&once, Initialize);
  pthread_mutex_lock(&lock);
  Peer *peer{peers};
  while (peer && NumberOf(peer) != number) {
    peer = peer->next;
  }
  bool silenced{false};
  for (Connection *c{First()}; peer && c; c = c->next) {
    if (IsPeer(c, peer->high, peer->low) && !c->done) {
      __atomic_store_n(&c->silenced, true, __ATOMIC_RELAXED);
      silenced = true;
    }
  }
  pthread_mutex_unlock(&lock);
  return silenced;
}

} // namespace merkurius::runtime

// Listens on "host:port", where port 0 picks a free one: 0 and the port, or
// 1 and why not.
static std::int64_t ListenOnNode(
    const char *address, std::int64_t *port, const char **error) {
  pthread_once(&once, Initialize);
  Problem problem;
  if (const char *missing{CookieError()}) {
    Say(problem, "no cookie", missing);
  } else if (Bind(address, *port, problem)) {
    return 0;
  }
  *error = HeapCopy(problem.text);
  return 1;
}

// Connects to the node listening on "host:port": 0 and its id once the
// connection is current, or 1 and why not.
static std::int64_t ConnectNode(const char *address,
    std::int64_t *high, std::int64_t *low, const char **error) {
  pthread_once(&once, Initialize);
  Problem problem;
  Word peerHigh, peerLow;
  if (const char *missing{CookieError()}) {
    Say(problem, "no cookie", missing);
  } else if (Dial(address, peerHigh, peerLow, problem)) {
    *high = static_cast<std::int64_t>(peerHigh);
    *low = static_cast<std::int64_t>(peerLow);
    return 0;
  }
  *error = HeapCopy(problem.text);
  return 1;
}

// The mailbox registered under a name on another node, whose messages have
// the type: 0 and its handle's slot, generation and secret; 1 if no mailbox
// has the name, 2 if its type is another, 3 if this node is not connected
// to that one, 4 if the connection is lost before the answer, and 5 if the
// answer does not come within the milliseconds, if they are not negative.
static std::int64_t LookupOnNode(std::int64_t high, std::int64_t low,
    const char *name, Word typeInfo, std::int64_t milliseconds,
    std::int64_t *placeAndSlot, std::int64_t *generation,
    std::int64_t *secret) {
  pthread_once(&once, Initialize);
  auto peerHigh{static_cast<Word>(high)};
  auto peerLow{static_cast<Word>(low)};
  std::int64_t deadline{milliseconds < 0 ? -1 : Now() + milliseconds * 1000000};
  std::size_t length{std::strlen(name)};
  std::size_t padded{(length + 7) / 8 * 8};
  if (padded > 0xFFFF0000u) {
    return 1;
  }
  auto *frame{static_cast<std::uint8_t *>(Malloc(kLookupHeadBytes + padded))};
  std::memset(frame, 0, kLookupHeadBytes + padded);
  Pending pending{};
  pending.peerHigh = peerHigh;
  pending.peerLow = peerLow;
  pthread_mutex_lock(&lock);
  pending.request = ++requests;
  pending.next = pendings;
  pendings = &pending;
  pthread_mutex_unlock(&lock);
  Put64(frame, pending.request);
  Fingerprint(typeInfo, frame + 8);
  Put64(frame + 8 + kFingerprintBytes, length);
  std::memcpy(frame + kLookupHeadBytes, name, length);
  bool sent{SendToPeer(peerHigh, peerLow, kLookup, frame,
      kLookupHeadBytes + padded, nullptr, 0)};
  std::free(frame);
  pthread_mutex_lock(&lock);
  std::int64_t status{3};
  if (sent) {
    for (;;) {
      if (pending.answered) {
        status = pending.status;
        break;
      }
      // Lost once no connection to the node is left to answer on.
      if (!CurrentOf(peerHigh, peerLow) &&
          !OtherOf(nullptr, peerHigh, peerLow, false)) {
        status = 4;
        break;
      }
      if (deadline >= 0 && Now() >= deadline) {
        status = 5;
        break;
      }
      WaitUntil(deadline);
    }
  }
  for (Pending **link{&pendings}; *link; link = &(*link)->next) {
    if (*link == &pending) {
      *link = pending.next;
      break;
    }
  }
  pthread_mutex_unlock(&lock);
  if (status == 0) {
    *placeAndSlot = static_cast<std::int64_t>(pending.handle.placeAndSlot);
    *generation = pending.handle.generation;
    *secret = static_cast<std::int64_t>(pending.handle.secret);
  }
  return status;
}

// For tests: the connections that are not done.
// These wait for the network, or a name server, so the process waits on a
// thread of the blocking pool and holds up no worker.
extern "C" std::int64_t merk_node_listen(
    const char *address, std::int64_t *port, const char **error) {
  merkurius::runtime::Pin();
  std::int64_t result{ListenOnNode(address, port, error)};
  merkurius::runtime::Unpin();
  return result;
}

extern "C" std::int64_t merk_node_connect(const char *address,
    std::int64_t *high, std::int64_t *low, const char **error) {
  merkurius::runtime::Pin();
  std::int64_t result{ConnectNode(address, high, low, error)};
  merkurius::runtime::Unpin();
  return result;
}

extern "C" std::int64_t merk_node_lookup(std::int64_t high, std::int64_t low,
    const char *name, Word typeInfo, std::int64_t milliseconds,
    std::int64_t *placeAndSlot, std::int64_t *generation,
    std::int64_t *secret) {
  merkurius::runtime::Pin();
  std::int64_t result{LookupOnNode(
      high, low, name, typeInfo, milliseconds, placeAndSlot, generation, secret)};
  merkurius::runtime::Unpin();
  return result;
}

extern "C" std::int64_t merk_node_connection_count() {
  pthread_mutex_lock(&lock);
  std::int64_t count{0};
  for (Connection *c{First()}; c; c = c->next) {
    count += c->done ? 0 : 1;
  }
  pthread_mutex_unlock(&lock);
  return count;
}

// The job's start-up (docs/INPROGRESS.md, Nodes, steps 1 and 2). A
// launcher starts the job's nodes, each with MERK_ROOT, node 0's address,
// and its rank and the job's size: MERK_RANK and MERK_SIZE, as merkrun
// gives them, or else Slurm's, Open MPI's or a PMI launcher's. Every node
// listens; each other node connects to node 0 and says its rank and address;
// node 0 sends them all the table once every rank has joined; and main
// starts only then, so that no node sends to one that is not listening, and
// every node can connect to every other on first use. Each node runs its
// initialisers before it meets the others (merk_node_meet), so that what
// they register on any node is there when node 0's main starts. Without
// MERK_ROOT the program is not a job, and nothing happens.
//
// Only node 0 runs main, and the others are workers, which serve what is
// sent and spawned to them and end when node 0 ends, or when node 0 is
// lost; MERK_SPMD=1 has every node run main instead, as MPI's ranks do.
//
// A node other than 0 listens on MERK_HOST, else on the address of the
// network interface MERK_SOCKET_IFNAME, else on node 0's host if that is a
// loopback address, as for a job on one machine, else on its host name.
// MERK_START_SECONDS, 60 by default, bounds the start-up.

namespace {

// The first of the variables that is set, or null.
const char *FirstSet(std::initializer_list<const char *> names) {
  for (const char *name : names) {
    if (const char *value{std::getenv(name)}) {
      return value;
    }
  }
  return nullptr;
}

std::int64_t StartNumber(const char *name, const char *text, std::int64_t low,
    std::int64_t high) {
  char *end;
  long long value{std::strtoll(text, &end, 10)};
  if (*text == '\0' || *end != '\0' || value < low || value > high) {
    char message[128];
    std::snprintf(message, sizeof message,
        "%s is not a number from %lld to %lld: ", name,
        static_cast<long long>(low), static_cast<long long>(high));
    Fail(message, text);
  }
  return value;
}

bool IsLoopback(const char *host) {
  return std::strncmp(host, "127.", 4) == 0 ||
      std::strcmp(host, "localhost") == 0 || std::strcmp(host, "::1") == 0;
}

// The host this node listens on and tells the others.
void ListenHost(const char *rootHost, char (&host)[256]) {
  if (const char *given{std::getenv("MERK_HOST")}) {
    std::snprintf(host, sizeof host, "%s", given);
    return;
  }
  if (const char *name{std::getenv("MERK_SOCKET_IFNAME")}) {
    ifaddrs *all;
    if (getifaddrs(&all) != 0) {
      Fail("cannot list the network interfaces for MERK_SOCKET_IFNAME", "");
    }
    bool found{false};
    // IPv4 first, as most clusters' fabrics are reached by it.
    for (int family : {AF_INET, AF_INET6}) {
      for (ifaddrs *i{all}; i && !found; i = i->ifa_next) {
        if (!i->ifa_addr || i->ifa_addr->sa_family != family ||
            std::strcmp(i->ifa_name, name) != 0) {
          continue;
        }
        const void *address{family == AF_INET
                ? static_cast<const void *>(
                      &reinterpret_cast<sockaddr_in *>(i->ifa_addr)->sin_addr)
                : static_cast<const void *>(
                      &reinterpret_cast<sockaddr_in6 *>(i->ifa_addr)
                           ->sin6_addr)};
        found = inet_ntop(family, address, host, sizeof host) != nullptr;
      }
    }
    freeifaddrs(all);
    if (!found) {
      Fail("MERK_SOCKET_IFNAME names no network interface with an address: ",
          name);
    }
    return;
  }
  if (IsLoopback(rootHost)) {
    std::snprintf(host, sizeof host, "%s", rootHost);
    return;
  }
  if (gethostname(host, sizeof host) != 0) {
    Fail("cannot find this machine's host name; set MERK_HOST", "");
  }
  host[sizeof host - 1] = '\0';
}

// Waits for a change, or fails at the deadline. Called with the lock held.
void WaitForStart(std::int64_t deadline, const char *what, const char *more) {
  if (Now() >= deadline) {
    pthread_mutex_unlock(&lock);
    Fail(what, more);
  }
  WaitUntil(deadline);
}

void StartAsRoot(const char *root, std::int64_t deadline,
    std::int64_t seconds) {
  Problem problem;
  std::int64_t port;
  if (!Bind(root, port, problem)) {
    Fail("node 0 cannot listen on MERK_ROOT: ", problem.text);
  }
  pthread_mutex_lock(&lock);
  for (;;) {
    char missing[512]{};
    std::int64_t count{0};
    for (std::int64_t r{1}; r < memberCount; ++r) {
      if (!members[r].joined && count++ < 16) {
        std::size_t at{std::strlen(missing)};
        std::snprintf(missing + at, sizeof missing - at, "%s%lld",
            count > 1 ? ", " : "", static_cast<long long>(r));
      }
    }
    if (count == 0) {
      break;
    }
    char why[640];
    std::snprintf(why, sizeof why,
        "%s%s did not join within %lld seconds (MERK_START_SECONDS)", missing,
        count > 16 ? " and others" : "", static_cast<long long>(seconds));
    WaitForStart(deadline, "the job did not start: ranks ", why);
  }
  // The table: each rank's id, its address's length and the address.
  std::size_t bytes{8};
  for (std::int64_t r{0}; r < memberCount; ++r) {
    bytes += 24 + (std::strlen(members[r].address) + 7) / 8 * 8;
  }
  auto *frame{static_cast<std::uint8_t *>(Malloc(bytes))};
  std::memset(frame, 0, bytes);
  Put64(frame, static_cast<std::uint64_t>(memberCount));
  std::size_t at{8};
  for (std::int64_t r{0}; r < memberCount; ++r) {
    std::size_t length{std::strlen(members[r].address)};
    Put64(frame + at, members[r].high);
    Put64(frame + at + 8, members[r].low);
    Put64(frame + at + 16, length);
    std::memcpy(frame + at + 24, members[r].address, length);
    at += 24 + (length + 7) / 8 * 8;
  }
  tableKnown = true;
  pthread_mutex_unlock(&lock);
  for (std::int64_t r{1}; r < memberCount; ++r) {
    if (!SendToPeer(members[r].high, members[r].low, kTable, frame, bytes,
            nullptr, 0)) {
      char text[64];
      std::snprintf(text, sizeof text, "%lld", static_cast<long long>(r));
      Fail("the job did not start: node 0 lost rank ", text);
    }
  }
  std::free(frame);
}

void StartAsOther(const char *root, std::int64_t deadline,
    std::int64_t seconds) {
  char rootHost[256];
  char rootPort[32];
  if (!SplitAddress(root, rootHost, rootPort)) {
    Fail("MERK_ROOT is not an address of the form host:port: ", root);
  }
  char host[256];
  ListenHost(rootHost, host);
  char address[kAddressBytes];
  std::snprintf(address, sizeof address,
      std::strchr(host, ':') ? "[%s]:0" : "%s:0", host);
  Problem problem;
  std::int64_t port;
  if (!Bind(address, port, problem)) {
    Fail("this node cannot listen to join the job: ", problem.text);
  }
  std::snprintf(address, sizeof address,
      std::strchr(host, ':') ? "[%s]:%lld" : "%s:%lld", host,
      static_cast<long long>(port));
  // Node 0 may not listen yet: try again until the deadline.
  Word high, low;
  for (;;) {
    bool refused{false};
    if (Dial(root, high, low, problem, &refused)) {
      break;
    }
    if (!refused) {
      Fail("this node cannot join the job: ", problem.text);
    }
    if (Now() >= deadline) {
      char why[1200];
      std::snprintf(why, sizeof why,
          "%s, for %lld seconds (MERK_START_SECONDS)", problem.text,
          static_cast<long long>(seconds));
      Fail("this node cannot join the job: nobody listens at ", why);
    }
    timespec pause{0, 100000000};
    nanosleep(&pause, nullptr);
  }
  pthread_mutex_lock(&lock);
  rootHigh = high;
  rootLow = low;
  pthread_mutex_unlock(&lock);
  std::size_t length{std::strlen(address)};
  std::size_t padded{(length + 7) / 8 * 8};
  std::uint8_t join[16 + kAddressBytes]{};
  Put64(join, static_cast<std::uint64_t>(thisRank));
  Put64(join + 8, length);
  std::memcpy(join + 16, address, length);
  if (!SendToPeer(high, low, kJoin, join, 16 + padded, nullptr, 0)) {
    Fail("this node cannot join the job: node 0 was lost", "");
  }
  char why[128];
  std::snprintf(why, sizeof why, "within %lld seconds (MERK_START_SECONDS)",
      static_cast<long long>(seconds));
  pthread_mutex_lock(&lock);
  while (!tableKnown) {
    if (!CurrentOf(high, low) && !OtherOf(nullptr, high, low, false)) {
      pthread_mutex_unlock(&lock);
      Fail("this node cannot join the job: node 0 was lost before the job "
           "started",
          "");
    }
    WaitForStart(deadline, "the job did not start: no table from node 0 ",
        why);
  }
  pthread_mutex_unlock(&lock);
}

// A started node connects back to its starter with its token, which ends its
// start_node; the starter is then its root, as node 0 is a worker's.
void MeetStarter() {
  pthread_once(&once, Initialize);
  if (const char *missing{CookieError()}) {
    Fail("this node cannot connect back to its starter: no cookie: ", missing);
  }
  Problem problem;
  // It listens, for third nodes, which its starter tells its address
  // (Nodes, step 6): on loopback if its starter is, as a job's node does.
  char starterHost[256], starterPort[32];
  if (!SplitAddress(starterAddress, starterHost, starterPort)) {
    Fail("the starter's address is not of the form host:port: ",
        starterAddress);
  }
  char host[256];
  ListenHost(starterHost, host);
  char address[kAddressBytes];
  std::snprintf(address, sizeof address,
      std::strchr(host, ':') ? "[%s]:0" : "%s:0", host);
  std::int64_t port;
  if (!Bind(address, port, problem)) {
    Fail("this node cannot listen for other nodes: ", problem.text);
  }
  std::snprintf(address, sizeof address,
      std::strchr(host, ':') ? "[%s]:%lld" : "%s:%lld", host,
      static_cast<long long>(port));
  Word high, low;
  std::int64_t deadline{Now() + std::int64_t{60} * 1000000000};
  for (;;) {
    bool refused{false};
    if (Dial(starterAddress, high, low, problem, &refused)) {
      break;
    }
    if (!refused || Now() >= deadline) {
      Fail("this node cannot connect back to its starter: ", problem.text);
    }
    timespec pause{0, 100000000};
    nanosleep(&pause, nullptr);
  }
  pthread_mutex_lock(&lock);
  rootHigh = high;
  rootLow = low;
  Remember(high, low, starterAddress);
  pthread_mutex_unlock(&lock);
  std::size_t length{std::strlen(address)};
  std::uint8_t started[kStartTokenBytes + 8 + kAddressBytes]{};
  std::memcpy(started, startToken, kStartTokenBytes);
  Put64(started + kStartTokenBytes, length);
  std::memcpy(started + kStartTokenBytes + 8, address, length);
  if (!SendToPeer(high, low, kStarted, started,
          kStartTokenBytes + 8 + (length + 7) / 8 * 8, nullptr, 0)) {
    Fail("this node cannot connect back to its starter: the connection was "
         "lost",
        "");
  }
}

} // namespace

namespace merkurius::runtime {

const char *CookieForNode(std::size_t &bytes, char *error, std::size_t room) {
  if (const char *missing{CookieError()}) {
    std::snprintf(error, room, "no cookie: %s", missing);
    return nullptr;
  }
  bytes = cookieBytes;
  return cookie;
}

bool StarterAddress(bool local, char *address, std::size_t room, char *error,
    std::size_t errorRoom) {
  pthread_once(&once, Initialize);
  pthread_mutex_lock(&lock);
  bool have{listening};
  char host[256];
  std::snprintf(host, sizeof host, "%s", listenHost);
  std::int64_t port{listenPort};
  pthread_mutex_unlock(&lock);
  bool any{have &&
      (!*host || std::strcmp(host, "0.0.0.0") == 0 ||
          std::strcmp(host, "::") == 0)};
  if (!have || any) {
    if (local) {
      std::snprintf(host, sizeof host, "127.0.0.1");
    } else {
      // As a job's node finds the address the others reach it by.
      ListenHost("", host);
    }
  }
  if (!local && IsLoopback(host)) {
    std::snprintf(error, errorRoom,
        "this node listens on %s, which another machine cannot reach; "
        "listen on another address, or set MERK_HOST",
        host);
    return false;
  }
  if (!have) {
    char wanted[kAddressBytes];
    std::snprintf(wanted, sizeof wanted,
        std::strchr(host, ':') ? "[%s]:0" : "%s:0", host);
    Problem problem;
    if (!Bind(wanted, port, problem)) {
      std::snprintf(error, errorRoom, "this node cannot listen for it: %s",
          problem.text);
      return false;
    }
  }
  std::snprintf(address, room,
      std::strchr(host, ':') ? "[%s]:%lld" : "%s:%lld", host,
      static_cast<long long>(port));
  return true;
}

void BeStartedNode(
    const char *starter, const std::uint8_t token[kStartTokenBytes]) {
  std::snprintf(starterAddress, sizeof starterAddress, "%s", starter);
  std::memcpy(startToken, token, kStartTokenBytes);
  startedNode = true;
}

void StarterGone() {
  pthread_once(&once, Initialize);
  pthread_mutex_lock(&lock);
  starterGone = true;
  pthread_cond_broadcast(&changed);
  pthread_mutex_unlock(&lock);
}

bool SendEndToNode(Word high, Word low) {
  return SendToPeer(high, low, kEnd, nullptr, 0, nullptr, 0);
}

} // namespace merkurius::runtime

// Reads the job's variables and checks them, before any process runs; the
// nodes meet later, in merk_node_meet.
extern "C" void merk_node_start(void) {
  const char *root{std::getenv("MERK_ROOT")};
  if (!root || startedNode) {
    return;
  }
  const char *rankText{FirstSet(
      {"MERK_RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK", "PMI_RANK"})};
  const char *sizeText{FirstSet(
      {"MERK_SIZE", "SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE"})};
  if (!rankText || !sizeText) {
    Fail("MERK_ROOT is set, but not this node's rank and the job's size: set "
         "MERK_RANK and MERK_SIZE, or start the program with merkrun, srun or "
         "mpirun",
        "");
  }
  std::int64_t size{StartNumber("the job's size", sizeText, 1, 65536)};
  std::int64_t rank{StartNumber("this node's rank", rankText, 0, size - 1)};
  const char *secondsText{std::getenv("MERK_START_SECONDS")};
  std::int64_t seconds{secondsText
          ? StartNumber("MERK_START_SECONDS", secondsText, 1, 86400)
          : 60};
  const char *spmdText{std::getenv("MERK_SPMD")};
  pthread_once(&once, Initialize);
  if (const char *missing{CookieError()}) {
    Fail("the job did not start: no cookie: ", missing);
  }
  Word high, low;
  ThisNode(high, low);
  pthread_mutex_lock(&lock);
  spmd = spmdText && std::strcmp(spmdText, "1") == 0;
  rootHigh = rank == 0 ? high : 0;
  rootLow = rank == 0 ? low : 0;
  startSeconds = seconds;
  members = static_cast<Member *>(Malloc(sizeof(Member) * size));
  std::memset(members, 0, sizeof(Member) * size);
  memberCount = size;
  thisRank = rank;
  members[rank].high = high;
  members[rank].low = low;
  members[rank].joined = true;
  if (rank == 0) {
    std::snprintf(members[0].address, kAddressBytes, "%s", root);
  }
  tableKnown = size == 1;
  std::snprintf(rootAddress, sizeof rootAddress, "%s", root);
  pthread_mutex_unlock(&lock);
}

// The nodes meet: a process that waits for the network pins its thread.
extern "C" void merk_node_meet(void) {
  if (startedNode) {
    merkurius::runtime::Pin();
    MeetStarter();
    merkurius::runtime::Unpin();
    return;
  }
  if (tableKnown || memberCount == 0) {
    return;
  }
  merkurius::runtime::Pin();
  std::int64_t deadline{Now() + startSeconds * 1000000000};
  if (thisRank == 0) {
    StartAsRoot(rootAddress, deadline, startSeconds);
  } else {
    StartAsOther(rootAddress, deadline, startSeconds);
  }
  merkurius::runtime::Unpin();
}

// Whether this node is a worker: a node of a job but node 0, without
// MERK_SPMD.
extern "C" std::int32_t merk_node_is_worker(void) {
  return (memberCount > 1 && thisRank > 0 && !spmd) || startedNode;
}

// A worker serves until node 0 ends the job: 0, or 1 if node 0 was lost
// first, which is said on the standard error.
extern "C" std::int32_t merk_node_serve(void) {
  merkurius::runtime::Pin();
  pthread_mutex_lock(&lock);
  while (!ended && !starterGone && !IsLost(rootHigh, rootLow)) {
    WaitUntil(-1);
  }
  bool lost{!ended};
  pthread_mutex_unlock(&lock);
  merkurius::runtime::Unpin();
  if (lost) {
    std::fflush(stdout);
    std::fprintf(stderr, startedNode
            ? "Merkurius runtime: the node that started this one was lost; "
              "this node ends\n"
            : "Merkurius runtime: node 0 was lost; this worker ends\n");
  }
  return lost ? 1 : 0;
}

// Node 0, as its main has ended: tells every worker that the job ends, and
// waits, up to the tick time, for each to close its connection, so that
// node 0's end resets no connection before a worker has read the frame.
extern "C" void merk_node_end_job(void) {
  if (memberCount <= 1 || thisRank != 0 || spmd || !tableKnown) {
    return;
  }
  merkurius::runtime::Pin();
  for (std::int64_t r{1}; r < memberCount; ++r) {
    SendToPeer(members[r].high, members[r].low, kEnd, nullptr, 0, nullptr, 0);
  }
  std::int64_t deadline{Now() + tickTime};
  pthread_mutex_lock(&lock);
  for (std::int64_t r{1}; r < memberCount; ++r) {
    while ((CurrentOf(members[r].high, members[r].low) ||
               OtherOf(nullptr, members[r].high, members[r].low, false)) &&
        Now() < deadline) {
      WaitUntil(deadline);
    }
  }
  pthread_mutex_unlock(&lock);
  merkurius::runtime::Unpin();
}

// For the library: the job's size, 1 for a program not started as one.
// Whether this node is one of a job of several nodes, which is known from
// the job's variables before the nodes meet, as initialisers run.
extern "C" std::int64_t merk_node_in_job(void) {
  return memberCount > 1 || startedNode;
}

extern "C" std::int64_t merk_node_job_size(void) {
  pthread_mutex_lock(&lock);
  std::int64_t size{tableKnown ? memberCount : 1};
  pthread_mutex_unlock(&lock);
  return size;
}

// The id of the job's node of a rank, from 0 to its size less 1.
extern "C" void merk_node_job_member(
    std::int64_t rank, std::int64_t *high, std::int64_t *low) {
  Word h, l;
  pthread_mutex_lock(&lock);
  if (tableKnown) {
    h = members[rank].high;
    l = members[rank].low;
  } else {
    ThisNode(h, l);
  }
  pthread_mutex_unlock(&lock);
  *high = static_cast<std::int64_t>(h);
  *low = static_cast<std::int64_t>(l);
}

// A node's rank in the job, or -1 for one outside it.
extern "C" std::int64_t merk_node_job_rank(std::int64_t high, std::int64_t low) {
  auto h{static_cast<Word>(high)};
  auto l{static_cast<Word>(low)};
  pthread_mutex_lock(&lock);
  std::int64_t rank{-1};
  if (tableKnown) {
    if (const Member *m{MemberOf(h, l)}) {
      rank = m - members;
    }
  } else if (IsThisNode(h, l)) {
    rank = 0;
  }
  pthread_mutex_unlock(&lock);
  return rank;
}

// process.start_node (start.cpp): 0 and the node's id, or 1 and why not.
extern "C" std::int64_t merk_node_start_node(const char *command,
    const char *program, const char *name, const char *environment,
    std::int64_t milliseconds, std::int64_t *high, std::int64_t *low,
    const char **error) {
  merkurius::runtime::Pin();
  Word nodeHigh, nodeLow;
  char why[1024];
  bool started{StartNode(command, program, name, environment, milliseconds,
      nodeHigh, nodeLow, why, sizeof why)};
  merkurius::runtime::Unpin();
  if (!started) {
    *error = HeapCopy(why);
    return 1;
  }
  *high = static_cast<std::int64_t>(nodeHigh);
  *low = static_cast<std::int64_t>(nodeLow);
  return 0;
}

extern "C" void merk_node_stop_node(std::int64_t high, std::int64_t low) {
  merkurius::runtime::Pin();
  StopNode(static_cast<Word>(high), static_cast<Word>(low));
  merkurius::runtime::Unpin();
}

// As the program ends, after main or a worker's serving: the nodes it
// started end, given 10 seconds. A program that started none does not wait,
// and stays on its worker.
extern "C" void merk_node_end_started(void) { EndStartedNodes(10); }

namespace {

// Whether a question to the node can still be answered: it is not lost, and
// a connection to it is open or being made. Called with the lock held.
bool Reachable(Word high, Word low) {
  return !IsLost(high, low) &&
      (CurrentOf(high, low) || OtherOf(nullptr, high, low, false));
}

// Waits with the lock held until the question is answered, the node is
// unreachable, or `deadline` passes; then takes the question off the list.
bool AwaitAnswer(Ask &ask, std::int64_t deadline) {
  while (!ask.answered && Reachable(ask.high, ask.low) && Now() < deadline) {
    std::int64_t soon{Now() + 100000000};
    WaitUntil(soon < deadline ? soon : deadline);
  }
  for (Ask **a{&asks}; *a; a = &(*a)->next) {
    if (*a == &ask) {
      *a = ask.next;
      break;
    }
  }
  return ask.answered;
}

} // namespace

namespace merkurius::runtime {

// On the plugin's RPC server, for a GPU process's first send to a process of
// the node, at most a few seconds: a timeout is the host route, which
// costs that sender a TCP round trip a message instead.
bool AskNodeRoute(Word high, Word low, const NodeRouteRequest &request,
    NodeRouteAnswer &answer) {
  pthread_once(&once, Initialize);
  pthread_mutex_lock(&lock);
  Ask ask{asks, ++requests, high, low, false, {}};
  asks = &ask;
  pthread_mutex_unlock(&lock);
  std::uint8_t frame[8 + sizeof(NodeRouteRequest)];
  Put64(frame, ask.request);
  std::memcpy(frame + 8, &request, sizeof request);
  bool sent{SendToPeer(high, low, kRoute, frame, sizeof frame, nullptr, 0)};
  pthread_mutex_lock(&lock);
  bool answered{
      AwaitAnswer(ask, sent ? Now() + std::int64_t{5} * 1000000000 : 0)};
  if (answered) {
    answer = ask.answer;
  }
  pthread_mutex_unlock(&lock);
  return answered;
}

} // namespace merkurius::runtime

// As the program ends, before it exits: this node's GPUs let go of the
// memory of the nodes they share it with, the copies of its messages there
// are given a moment to be received, and then each of those nodes is
// asked to let go of this node's, and answers once its kernels have, or is
// lost (node-routes.h). A node that shares no GPU memory sends nothing.
// Given 30 seconds; a node that has not answered by then is reported, and
// this one exits anyway. How many let go, by an answer or by being lost,
// which ends its kernels, of how many were asked, for MERK_ROUTE_STATS.
extern "C" void merk_node_release_shared(
    std::int64_t *answered, std::int64_t *asked) {
  using namespace merkurius::runtime;
  constexpr int kMostSharing{64};
  Word nodes[kMostSharing][2];
  int count{SharingNodes(nodes, kMostSharing)};
  *answered = 0;
  *asked = count;
  if (count == 0) {
    return;
  }
  // This node's kernels send no more, and the receivers there return what
  // they take of its messages, for a second at most: what is left is
  // dropped as the hops close.
  CloseNodeHops(0, 0, true);
  DrainNodeCopies(1000);
  Ask questions[kMostSharing];
  pthread_mutex_lock(&lock);
  for (int i{0}; i < count; ++i) {
    questions[i] = {asks, ++requests, nodes[i][0], nodes[i][1], false, {}};
    asks = &questions[i];
  }
  pthread_mutex_unlock(&lock);
  // A node that cannot be sent to is gone, and its kernels with it.
  bool gone[kMostSharing]{};
  for (int i{0}; i < count; ++i) {
    std::uint8_t frame[8];
    Put64(frame, questions[i].request);
    gone[i] = !SendToPeer(questions[i].high, questions[i].low, kRelease,
        frame, sizeof frame, nullptr, 0);
  }
  std::int64_t deadline{Now() + std::int64_t{30} * 1000000000};
  pthread_mutex_lock(&lock);
  for (int i{0}; i < count; ++i) {
    if (AwaitAnswer(questions[i], gone[i] ? 0 : deadline) ||
        !Reachable(questions[i].high, questions[i].low)) {
      ++*answered;
    } else {
      std::fprintf(stderr,
          "Merkurius runtime: a node sharing GPU memory with this one did "
          "not let go of it before this node exited\n");
    }
  }
  pthread_mutex_unlock(&lock);
}
