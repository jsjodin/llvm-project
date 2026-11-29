/* run-bfloat16-processes.m in C: each value a double holding a
   bfloat16, rounded after each operation (float16_emulation.h), and
   printed as the Merkurius runtime prints it. */
#define EXPONENT_BITS 8
#define FRACTION_BITS 7
#define FEWEST 2
#define MOST 4
#define SUFFIX "bf16"
#include "float16_emulation.h"

int main(void) {
  printf("message(half(%s))\n", w16(r16(r16(0.1) / 2.0)));
  double a[4] = {1.0, 2.5, -3.0, r16(1.0e-3)}, s = 0.0;
  for (int i = 0; i < 4; ++i) {
    a[i] = r16(0.5 * a[i]);
    s = r16(s + a[i]);
  }
  printf("message(scaled(%s, array([%s, %s, %s, %s])))\n", w16(s), w16(a[0]),
      w16(a[1]), w16(a[2]), w16(a[3]));
  printf("message(length(%s, 7))\n",
      w16(r16(sqrt(r16(r16(3.0 * 3.0) + r16(4.0 * 4.0))))));
  printf("message(length(%s, 8))\n",
      w16(r16(sqrt(r16(r16(1.0 * 1.0) + r16(1.0 * 1.0))))));
  return 0;
}
