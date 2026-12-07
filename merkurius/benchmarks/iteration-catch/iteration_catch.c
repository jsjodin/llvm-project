// iteration_catch.m's loops in C with OpenMP, the bar (README.md).
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static int64_t now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static double pi(int64_t n) {
  double step = 1.0 / (double)n, sum = 0.0;
#pragma omp parallel for reduction(+ : sum)
  for (int64_t i = 0; i < n; ++i) {
    double x = ((double)i + 0.5) * step;
    sum += 4.0 / (1.0 + x * x);
  }
  return step * sum;
}

static void map(const double *x, const double *y, double *a, int64_t n) {
#pragma omp parallel for
  for (int64_t i = 0; i < n; ++i)
    a[i] = x[i] / (y[i] + 1.0);
}

int main(int argc, char **argv) {
  int64_t n = argc > 2 ? atoll(argv[1]) : 50000000;
  int r = argc > 2 ? atoi(argv[2]) : 10;
  int64_t best = INT64_MAX;
  double p = 0;
  for (int k = 0; k < r; ++k) {
    int64_t t0 = now();
    p = pi(n);
    int64_t t = now() - t0;
    if (t < best) best = t;
  }
  printf("%-14s %8.3f ns/iteration  checksum %.12g\n", "pi C",
         (double)best / (double)n, p);
  int64_t m = n / 5;
  double *x = malloc(m * sizeof *x), *y = malloc(m * sizeof *y),
         *a = calloc(m, sizeof *a);
  for (int64_t i = 0; i < m; ++i) {
    x[i] = (double)(i % 1000);
    y[i] = (double)(i % 7);
  }
  best = INT64_MAX;
  for (int k = 0; k < r; ++k) {
    int64_t t0 = now();
    map(x, y, a, m);
    int64_t t = now() - t0;
    if (t < best) best = t;
  }
  double check = 0;
  for (int64_t i = 0; i < m; ++i) check += a[i];
  printf("%-14s %8.3f ns/iteration  checksum %.12g\n", "map C",
         (double)best / (double)m, check);
  return 0;
}
