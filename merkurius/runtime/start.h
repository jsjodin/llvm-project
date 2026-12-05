//===-- runtime/start.h - Starting nodes ------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// What the starting of nodes (start.cpp) and the connections (node.cpp) give
// each other (docs/INPROGRESS.md, Nodes, step 4).
//
//===----------------------------------------------------------------------===//

#ifndef MERKURIUS_RUNTIME_START_H_
#define MERKURIUS_RUNTIME_START_H_

#include "descriptor.h"
#include <cstddef>
#include <cstdint>

namespace merkurius::runtime {

constexpr std::size_t kStartTokenBytes{16};

// node.cpp, for start.cpp.

// The cookie, for a node this one starts: null if there is none, with why
// in `error`.
const char *CookieForNode(std::size_t &bytes, char *error, std::size_t room);
// The address a started node connects back to, "host:port": this node's
// listener, made if there is none, on loopback for a node of this machine
// (`local`) and otherwise on the address the others reach this node by.
// False, and why, if there is none.
bool StarterAddress(bool local, char *address, std::size_t room, char *error,
    std::size_t errorRoom);
// On a started node, from its bootstrap, before main: the starter's address
// and the token it is to connect back with.
void BeStartedNode(
    const char *starter, const std::uint8_t token[kStartTokenBytes]);
// On a started node: its standard input has ended, as its starter has.
void StarterGone();
// The `end` frame, which a worker or a started node ends at: false if this
// node is not connected to the node.
bool SendEndToNode(Word high, Word low);

// start.cpp, for node.cpp.

// Starts a node: true and its id once it has connected back, or false and
// why not. `command` and `environment` are lines: the command's words, none
// for this machine, and the variables as NAME=VALUE. An empty program is
// this one, an empty name "node-N".
bool StartNode(const char *command, const char *program, const char *name,
    const char *environment, std::int64_t milliseconds, Word &high, Word &low,
    char *error, std::size_t room);
// Stops a node this one started; nothing happens for another node.
void StopNode(Word high, Word low);
// As this node ends: the nodes it started end, waited for up to `seconds`,
// then killed.
void EndStartedNodes(std::int64_t seconds);

// A started node has connected back with the token: false if no start
// waits for it, which makes the frame one the peer may not send.
bool StartedWithToken(
    const std::uint8_t token[kStartTokenBytes], Word high, Word low);

} // namespace merkurius::runtime

#endif // MERKURIUS_RUNTIME_START_H_
