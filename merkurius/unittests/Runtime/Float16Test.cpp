//===-- unittests/Runtime/Float16Test.cpp ---------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// float16 and bfloat16 by their bits (runtime/float16.h): known values,
// every bit pattern decoded and rounded back, every midpoint between two
// neighbours rounded to the even one, and bfloat16 against the usual
// rounding of a float32's bits, an independent way to the same result.
//
//===----------------------------------------------------------------------===//

#include "float16.h"
#include "gtest/gtest.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>

using namespace merkurius::runtime;

namespace {

TEST(Float16Test, KnownValues) {
  EXPECT_EQ(Decode16(0x3c00, kFloat16), 1.0);
  EXPECT_EQ(Decode16(0xc000, kFloat16), -2.0);
  EXPECT_EQ(Decode16(0x7bff, kFloat16), 65504.0);
  EXPECT_EQ(Decode16(0x0400, kFloat16), std::ldexp(1.0, -14));
  EXPECT_EQ(Decode16(0x0001, kFloat16), std::ldexp(1.0, -24));
  EXPECT_TRUE(std::isinf(Decode16(0x7c00, kFloat16)));
  EXPECT_TRUE(std::isnan(Decode16(0x7e00, kFloat16)));
  EXPECT_EQ(Decode16(0x3f80, kBFloat16), 1.0);
  EXPECT_EQ(Decode16(0x7f7f, kBFloat16), std::ldexp(255.0, 120));
  EXPECT_EQ(Decode16(0x0001, kBFloat16), std::ldexp(1.0, -133));

  EXPECT_EQ(Round16(0.1, kFloat16), 0x2e66);
  EXPECT_EQ(Round16(0.1, kBFloat16), 0x3dcd);
  EXPECT_EQ(Round16(65504.0, kFloat16), 0x7bff);
  // Halfway between 65504 and the next, 65536, which is beyond: infinity.
  EXPECT_EQ(Round16(65520.0, kFloat16), 0x7c00);
  EXPECT_EQ(Round16(65519.0, kFloat16), 0x7bff);
  EXPECT_EQ(Round16(-1.0e10, kFloat16), 0xfc00);
  EXPECT_EQ(Round16(1.0e-30, kFloat16), 0x0000);
  EXPECT_EQ(Round16(-1.0e-30, kFloat16), 0x8000);
  EXPECT_EQ(Round16(-0.0, kBFloat16), 0x8000);
  // 2049 is halfway between 2048 and 2050: to 2048, whose last bit is 0.
  EXPECT_EQ(Decode16(Round16(2049.0, kFloat16), kFloat16), 2048.0);
  EXPECT_EQ(Decode16(Round16(2051.0, kFloat16), kFloat16), 2052.0);
  EXPECT_EQ(Decode16(Round16(257.0, kBFloat16), kBFloat16), 256.0);
  EXPECT_EQ(Round16(INFINITY, kBFloat16), 0x7f80);
  EXPECT_TRUE(std::isnan(Decode16(Round16(NAN, kFloat16), kFloat16)));
}

// Every value but a NaN rounds back to its own bits.
void ExpectRoundTrips(Format16 format) {
  for (unsigned bits{0}; bits < 0x10000; ++bits) {
    double value{Decode16(static_cast<std::uint16_t>(bits), format)};
    if (std::isnan(value)) {
      continue;
    }
    ASSERT_EQ(Round16(value, format), bits) << std::hex << bits;
  }
}

TEST(Float16Test, EveryValueRoundTrips) {
  ExpectRoundTrips(kFloat16);
  ExpectRoundTrips(kBFloat16);
}

// Between two neighbours, the midpoint rounds to the one whose last bit is
// 0, and a value a little to either side to the nearer; a double holds the
// midpoint of two 16-bit values exactly.
void ExpectMidpoints(Format16 format) {
  for (unsigned bits{0}; bits < 0x7fff; ++bits) {
    double low{Decode16(static_cast<std::uint16_t>(bits), format)};
    double high{Decode16(static_cast<std::uint16_t>(bits + 1), format)};
    if (std::isnan(low) || std::isnan(high)) {
      continue;
    }
    if (std::isinf(high)) {
      // Beyond the greatest value, its next would be 2 to the bias + 1.
      high = 2 * low - Decode16(static_cast<std::uint16_t>(bits - 1), format);
    }
    double middle{low + (high - low) / 2};
    unsigned even{(bits & 1) == 0 ? bits : bits + 1};
    ASSERT_EQ(Round16(middle, format), even) << std::hex << bits;
    ASSERT_EQ(Round16(-middle, format), even | 0x8000) << std::hex << bits;
    ASSERT_EQ(Round16(std::nextafter(middle, 0.0), format), bits)
        << std::hex << bits;
    ASSERT_EQ(Round16(std::nextafter(middle, INFINITY), format), bits + 1)
        << std::hex << bits;
  }
}

TEST(Float16Test, MidpointsRoundToEven) {
  ExpectMidpoints(kFloat16);
  ExpectMidpoints(kBFloat16);
}

// A float32 rounded to bfloat16 as its bits usually are: add half of the
// low 16 bits' range, less one unless the kept bits are odd, and keep the
// top 16.
std::uint16_t BFloat16OfFloat(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof bits);
  return static_cast<std::uint16_t>(
      (bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

TEST(Float16Test, BFloat16AsFloat32Bits) {
  std::mt19937 random{16};
  std::uniform_int_distribution<std::uint32_t> any;
  for (int i{0}; i < 1000000; ++i) {
    std::uint32_t bits{any(random)};
    float value;
    std::memcpy(&value, &bits, sizeof value);
    if (std::isnan(value)) {
      continue;
    }
    ASSERT_EQ(Round16(value, kBFloat16), BFloat16OfFloat(value))
        << std::hex << bits;
  }
}

} // namespace
