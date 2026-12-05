//===-- runtime/node-routes.h - Direct routes between nodes -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Direct sends between GPU processes of two nodes on one machine
// (docs/INPROGRESS.md, Direct sends between the nodes of one machine, step
// 2): what the connections (node.cpp) and the GPU processes
// (gpu-processes.cpp) ask of each other.
//
// A GPU process's first send to a process of another node asks its host
// for a route (PlaceRoute). The host asks that node with a `route` frame:
// the mailbox's handle, its machine and binary, the sending GPU's PCI
// address, and the handles by which the other node maps the sending GPU's
// send pool and return ring. The other node answers `routed`: the peer
// queue of the mailbox's process, as the offset in a block of its GPU's
// peer queues and the handle by which the sender maps that block; where it
// maps the sender's pool and ring; and its GPU's hop to the sending node,
// which the sender's slots carry. Or it answers that the route goes
// through the hosts, as does a timeout.
//
// Before a node exits, it closes its GPUs' hops, and asks every node it
// shares memory with to close theirs to it (`release`), and waits for each
// to answer (`released`) or be lost, so that no kernel touches a node's
// memory after it is gone (place.h, HopTable).
//
//===----------------------------------------------------------------------===//

#ifndef MERKURIUS_RUNTIME_NODE_ROUTES_H_
#define MERKURIUS_RUNTIME_NODE_ROUTES_H_

#include "descriptor.h"
#include "machine.h"
#include <cstdint>

namespace merkurius::runtime {

constexpr std::size_t kNodeShareHandleBytes{64};

struct NodeRouteRequest {
  std::uint64_t handle[5];
  std::uint8_t machine[kMachineIdBytes];
  std::uint8_t binary[kBinaryIdBytes];
  std::uint8_t unused[4];
  char pci[32];
  std::uint64_t poolBytes;
  std::uint64_t ringBytes;
  unsigned char pool[kNodeShareHandleBytes];
  unsigned char ring[kNodeShareHandleBytes];
};

struct NodeRouteAnswer {
  // 0: through the hosts; the rest is then 0.
  std::uint64_t direct;
  std::uint64_t incarnation;
  // The block of peer queues, by its address on the answering node, which
  // names it, and its bytes; the queue's offset in it.
  std::uint64_t block;
  std::uint64_t blockBytes;
  std::uint64_t offset;
  // Where the answering node's process maps the sender's pool and ring.
  std::uint64_t pool;
  std::uint64_t ring;
  // The answering GPU's hop to the sending node (PeerQueueSlot's `from`).
  std::uint64_t from;
  unsigned char blockHandle[kNodeShareHandleBytes];
};

// A sending GPU's route to a mailbox of another node, which every later
// sender on that GPU to that mailbox takes: keyed by the GPU as well as the
// mailbox, as the answer's addresses are of that GPU's mappings, and a
// sender on another GPU of the node given them would write through the
// wrong ones (docs/INPROGRESS.md, Direct sends between the nodes of one
// machine, point 2). Not `direct`: through the hosts. `remote` is what the
// device keeps (device/device.cpp, Route).
constexpr int kNodeRouteHandleWords{5};

struct NodeRoute {
  int gpu;
  std::uint64_t handle[kNodeRouteHandleWords];
  bool direct;
  std::uint64_t queue;
  std::uint64_t incarnation;
  std::uint64_t remote[4];
  NodeRoute *next;
};

// The route on the list for the GPU and the mailbox, or null.
inline NodeRoute *FindNodeRoute(
    NodeRoute *list, int gpu, const std::uint64_t *handle) {
  for (NodeRoute *r{list}; r; r = r->next) {
    bool same{r->gpu == gpu};
    for (int i{0}; same && i < kNodeRouteHandleWords; ++i) {
      same = r->handle[i] == handle[i];
    }
    if (same) {
      return r;
    }
  }
  return nullptr;
}

// node.cpp: asks the node for a route, waiting for its answer for a few
// seconds; false if there was none, or no connection.
bool AskNodeRoute(Word high, Word low, const NodeRouteRequest &request,
    NodeRouteAnswer &answer);

// gpu-processes.cpp: the answer to a node's `route` frame, on the
// connection's reader thread.
void AnswerNodeRoute(Word high, Word low, const NodeRouteRequest &request,
    NodeRouteAnswer &answer);
// Closes this node's GPUs' hops to the node, or to every node if `all`,
// and waits until no kernel holds one.
void CloseNodeHops(Word high, Word low, bool all);
// Waits until the copies that this node's GPUs sent to other nodes have
// come back, or `milliseconds` pass (place.h, HopTable's `remoteSent`).
void DrainNodeCopies(int milliseconds);
// The nodes that this node shares GPU memory with, at most `most`: how
// many there are.
int SharingNodes(Word (*nodes)[2], int most);

} // namespace merkurius::runtime

#endif // MERKURIUS_RUNTIME_NODE_ROUTES_H_
