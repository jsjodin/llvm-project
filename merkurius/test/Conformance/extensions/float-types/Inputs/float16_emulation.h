/* float16 and bfloat16 in C for the oracles' translations: a value is a
   double that holds one, and each operation computes in double and rounds
   once, which gives the exact result rounded, as a double's result of +,
   -, *, / and sqrt rounds to the same 16-bit value as the exact one. A
   translation defines EXPONENT_BITS, FRACTION_BITS, FEWEST and MOST, the
   digits it is written with, and SUFFIX, then includes this. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* x rounded to the nearest value, ties to even (runtime/float16.h). */
static double r16(double x) {
  const int e = EXPONENT_BITS, f = FRACTION_BITS, bias = (1 << (e - 1)) - 1;
  double a = fabs(x);
  int exponent;
  if (isnan(x) || isinf(x) || a == 0.0) {
    return x;
  }
  frexp(a, &exponent);
  int unbiased = exponent - 1 < 1 - bias ? 1 - bias : exponent - 1;
  a = ldexp(nearbyint(ldexp(a, f - unbiased)), unbiased - f);
  if (a > ldexp((double)((1 << (f + 1)) - 1), bias - f)) {
    a = INFINITY;
  }
  return x < 0 ? -a : a;
}

/* As the runtime writes one with io.write: the fewest digits that read
   back as the same value, and the suffix. */
static const char *w16(double x) {
  static char buffer[8][64];
  static int next;
  char *b = buffer[next++ % 8];
  for (int p = FEWEST; p <= MOST; ++p) {
    snprintf(b, 64, "%.*g", p, x);
    if (r16(strtod(b, NULL)) == x) {
      break;
    }
  }
  if (!strpbrk(b, ".e")) {
    strcat(b, ".0");
  }
  strcat(b, SUFFIX);
  return b;
}
