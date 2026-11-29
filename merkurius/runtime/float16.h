//===-- runtime/float16.h ---------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MERKURIUS_RUNTIME_FLOAT16_H_
#define MERKURIUS_RUNTIME_FLOAT16_H_

// float16 and bfloat16, a Merkurius extension (docs/INPROGRESS.md, Sized
// floating point types), as their bits: IEEE half precision, 5 exponent
// bits and 10 of fraction, and bfloat16, 8 and 7, a float32's top half. The
// runtime is compiled by the host's C++ compiler, which may have neither
// _Float16 nor __bf16, so it works on their bits: decoding is exact, and a
// double is rounded to the nearest value, ties to even, as the compiled
// code's conversions round.

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace merkurius::runtime {

// A 16-bit format: its exponent's and fraction's bits.
struct Format16 {
  int exponentBits;
  int fractionBits;
};

inline constexpr Format16 kFloat16{5, 10};
inline constexpr Format16 kBFloat16{8, 7};

// The value of a 16-bit float's bits, exactly, as a double.
inline double Decode16(std::uint16_t bits, Format16 format) {
  int bias{(1 << (format.exponentBits - 1)) - 1};
  unsigned exponentMask{(1u << format.exponentBits) - 1};
  unsigned fractionMask{(1u << format.fractionBits) - 1};
  bool negative{(bits >> 15) != 0};
  unsigned exponent{(bits >> format.fractionBits) & exponentMask};
  unsigned fraction{bits & fractionMask};
  double value;
  if (exponent == exponentMask) {
    value = fraction != 0 ? NAN : INFINITY;
  } else if (exponent == 0) {
    value = std::ldexp(fraction, 1 - bias - format.fractionBits);
  } else {
    value = std::ldexp(fraction | (1u << format.fractionBits),
        static_cast<int>(exponent) - bias - format.fractionBits);
  }
  return negative ? -value : value;
}

// The bits of the 16-bit float nearest a double, ties to even; out of its
// range, an infinity, and a NaN a quiet NaN.
inline std::uint16_t Round16(double x, Format16 format) {
  int bias{(1 << (format.exponentBits - 1)) - 1};
  unsigned exponentMask{(1u << format.exponentBits) - 1};
  std::uint16_t sign{static_cast<std::uint16_t>(std::signbit(x) ? 0x8000 : 0)};
  if (std::isnan(x)) {
    return static_cast<std::uint16_t>(sign |
        (exponentMask << format.fractionBits) |
        (1u << (format.fractionBits - 1)));
  }
  std::uint16_t infinity{
      static_cast<std::uint16_t>(sign | (exponentMask << format.fractionBits))};
  double magnitude{std::fabs(x)};
  if (std::isinf(magnitude)) {
    return infinity;
  }
  if (magnitude == 0) {
    return sign;
  }
  int exponent;
  std::frexp(magnitude, &exponent);
  // magnitude is 1.f times 2 to the power exponent - 1; below the least
  // normal exponent, the quantum is a subnormal's.
  int unbiased{std::max(exponent - 1, 1 - bias)};
  // A scaling by a power of two is exact, and nearbyint rounds ties to
  // even in the default rounding mode.
  double units{std::nearbyint(
      std::ldexp(magnitude, format.fractionBits - unbiased))};
  auto significand{static_cast<std::uint32_t>(units)};
  if (significand >> (format.fractionBits + 1)) {
    // Rounded up to the next power of two.
    significand >>= 1;
    ++unbiased;
  }
  if (significand >> format.fractionBits == 0) {
    // A subnormal, or zero: its exponent field is 0.
    return static_cast<std::uint16_t>(sign | significand);
  }
  if (unbiased > bias) {
    return infinity;
  }
  return static_cast<std::uint16_t>(sign |
      (static_cast<unsigned>(unbiased + bias) << format.fractionBits) |
      (significand & ((1u << format.fractionBits) - 1)));
}

} // namespace merkurius::runtime

#endif // MERKURIUS_RUNTIME_FLOAT16_H_
