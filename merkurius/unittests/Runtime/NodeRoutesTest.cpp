//===-- unittests/Runtime/NodeRoutesTest.cpp ------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The sending host's routes to mailboxes of other nodes
// (runtime/node-routes.h) are kept by the sending GPU as well as the
// mailbox: a route's addresses are that GPU's mappings, so a sender on
// another GPU of the node must not find it (docs/INPROGRESS.md, Direct sends
// between the nodes of one machine, point 2). A display's machine has one
// GPU and cannot show it otherwise.
//
//===----------------------------------------------------------------------===//

#include "node-routes.h"
#include "gtest/gtest.h"

using namespace merkurius::runtime;

namespace {

NodeRoute RouteFrom(int gpu, std::uint64_t queue, NodeRoute *next) {
  return NodeRoute{gpu, {1, 2, 3, 4, 5}, true, queue, 7, {}, next};
}

TEST(NodeRoutesTest, KeptByGpuAndMailbox) {
  NodeRoute first{RouteFrom(0, 0x1000, nullptr)};
  NodeRoute second{RouteFrom(1, 0x2000, &first)};
  const std::uint64_t mailbox[kNodeRouteHandleWords]{1, 2, 3, 4, 5};
  NodeRoute *onFirst{FindNodeRoute(&second, 0, mailbox)};
  NodeRoute *onSecond{FindNodeRoute(&second, 1, mailbox)};
  ASSERT_NE(onFirst, nullptr);
  ASSERT_NE(onSecond, nullptr);
  EXPECT_EQ(onFirst->queue, 0x1000u);
  EXPECT_EQ(onSecond->queue, 0x2000u);
  // A third GPU of the node asks for its own.
  EXPECT_EQ(FindNodeRoute(&second, 2, mailbox), nullptr);
}

TEST(NodeRoutesTest, EveryWordOfTheMailbox) {
  NodeRoute route{RouteFrom(0, 0x1000, nullptr)};
  for (int i{0}; i < kNodeRouteHandleWords; ++i) {
    std::uint64_t other[kNodeRouteHandleWords]{1, 2, 3, 4, 5};
    other[i] += 100;
    EXPECT_EQ(FindNodeRoute(&route, 0, other), nullptr) << "word " << i;
  }
}

} // namespace
