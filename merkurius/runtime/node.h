//===-- runtime/node.h - Between mailboxes and connections ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// What the mailboxes (mailbox.cpp) and the connections to other nodes
// (node.cpp) give each other (docs/INPROGRESS.md, Remote handles and TCP).
//
//===----------------------------------------------------------------------===//

#ifndef MERKURIUS_RUNTIME_NODE_H_
#define MERKURIUS_RUNTIME_NODE_H_

#include "descriptor.h"
#include "encode.h"
#include <cstddef>
#include <cstdint>

namespace merkurius::runtime {

// What a handle names: the node, the place, 0 for the host, in the top 16
// bits of the word whose other 48 are the slot, the generation and the
// secret.
struct Handle {
  Word nodeHigh;
  Word nodeLow;
  Word placeAndSlot;
  std::int64_t generation;
  Word secret;
};

constexpr unsigned kPlaceShift{48};
constexpr Word kSlotMask{(Word{1} << kPlaceShift) - 1};

// This node's id, chosen at random the first time it is asked for.
void ThisNode(Word &high, Word &low);

bool IsThisNode(Word high, Word low);

enum class Delivery {
  Delivered,
  // For a closed mailbox, a wrong secret, a place this node does not have,
  // or a node it is not connected to, as a local send to a closed mailbox
  // is dropped.
  Dropped,
  // Bytes that are not a value of the mailbox's type.
  Undecodable,
};

// mailbox.cpp: an encoded message for a mailbox of this node's host,
// decoded by the mailbox's own type and queued.
// How long a thread about to block for a message spins first, in
// nanoseconds: 50 microseconds, or MERK_SPIN_MICROSECONDS, 0 for none. A wake
// from blocking costs more than a round trip's other steps.
std::int64_t SpinNanoseconds();

Delivery DeliverEncoded(
    const Handle &handle, const std::uint8_t *bytes, std::size_t size);

// mailbox.cpp: the mailbox registered under a name, for another node's
// lookup: 0 and its handle if its type's fingerprint is the one given, 1 if
// no mailbox has the name, 2 if its type is another.
std::int64_t LookupForPeer(const char *name,
    const std::uint8_t fingerprint[kFingerprintBytes], Handle &found);

// node.cpp: the one entry for an encoded message, which a remote send, a
// connection's reader and, later, a device's bridge call: a mailbox of this
// node's host gets it, one of another node goes to that node's connection,
// and one of a place this node does not have is dropped.
Delivery Route(
    const Handle &handle, const std::uint8_t *bytes, std::size_t size);

// Monitors and stops across nodes (docs/INPROGRESS.md, Failure, step 2).
// node.cpp sends the frames: false if this node is not connected to the
// peer, or the frame could not be written.
bool SendMonitorToPeer(
    Word peerHigh, Word peerLow, std::uint64_t id, const Handle &target);
void SendDemonitorToPeer(Word peerHigh, Word peerLow, std::uint64_t id);
void SendDownToPeer(Word peerHigh, Word peerLow, std::uint64_t peerId,
    std::int64_t kind, const char *text);
void SendStopToPeer(const Handle &target);

// mailbox.cpp, from a connection's reader. The peer's monitor, by its id
// there, of a mailbox's owner here: a proxy, or `down` noproc at once.
void MonitorForPeer(
    Word peerHigh, Word peerLow, std::uint64_t peerId, const Handle &target);
void DemonitorForPeer(Word peerHigh, Word peerLow, std::uint64_t peerId);
// The peer's `down` for this node's monitor: false if the monitor is not
// one of that peer's targets, so the frame is not one it may send.
bool DownFromPeer(Word peerHigh, Word peerLow, std::uint64_t id,
    std::int64_t kind, const char *text);
// The last connection to the peer is lost: its targets' monitors fire with
// noconnection, and its proxies go.
void PeerDown(Word peerHigh, Word peerLow);
void StopForPeer(const Handle &target);

// node.cpp, for the fault injector (faults.cpp). A peer's number is its rank
// in the job, or, for a node outside it, the job's size and then from 1 in
// the order this node first connected to them, as for every peer of a
// program not started as a job. The numbers of those with a current
// connection that is not silenced, up to `capacity`.
std::uint64_t LivePeers(std::uint64_t *numbers, std::uint64_t capacity);
// Silences every connection to the peer, as a partition would, until the
// ticks lose them: false if it has none.
bool Partition(std::uint64_t number);

} // namespace merkurius::runtime

#endif // MERKURIUS_RUNTIME_NODE_H_
