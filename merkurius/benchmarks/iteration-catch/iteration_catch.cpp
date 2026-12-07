// iteration_catch.m's checked loops in C++ (README.md): float division that
// throws on a zero divisor, each iteration in try/catch, as OpenMP forbids
// leaving the region, and the lowest index's exception rethrown after the
// loop. Also C-style hand checks that keep the lowest failing index. Best of
// R runs, in nanoseconds an iteration.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <time.h>
#include <vector>

static int64_t now() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

[[noreturn, gnu::noinline, gnu::cold]] static void zero() {
  throw std::domain_error("float./: division by zero");
}
static inline double divide(double a, double b) {
  if (b == 0.0) zero();
  return a / b;
}

struct First {
  std::mutex lock;
  int64_t index = INT64_MAX;
  std::exception_ptr error;
  void caught(int64_t i) {
    std::lock_guard<std::mutex> g(lock);
    if (i < index) { index = i; error = std::current_exception(); }
  }
  void rethrow() { if (error) std::rethrow_exception(error); }
};

static double pi_try(int64_t n) {
  double step = 1.0 / (double)n, sum = 0.0;
  First first;
#pragma omp parallel for reduction(+ : sum)
  for (int64_t i = 0; i < n; ++i) {
    try {
      double x = ((double)i + 0.5) * step;
      sum += divide(4.0, 1.0 + x * x);
    } catch (...) { first.caught(i); }
  }
  first.rethrow();
  return step * sum;
}

static void map_try(const double *x, const double *y, double *a, int64_t n) {
  First first;
#pragma omp parallel for
  for (int64_t i = 0; i < n; ++i) {
    try {
      a[i] = divide(x[i], y[i] + 1.0);
    } catch (...) { first.caught(i); }
  }
  first.rethrow();
}

// C: a hand check, the lowest failing index kept per thread.
static double pi_flag(int64_t n, int64_t *bad) {
  double step = 1.0 / (double)n, sum = 0.0;
  int64_t low = INT64_MAX;
#pragma omp parallel for reduction(+ : sum) reduction(min : low)
  for (int64_t i = 0; i < n; ++i) {
    double x = ((double)i + 0.5) * step, d = 1.0 + x * x;
    if (d == 0.0) { if (i < low) low = i; continue; }
    sum += 4.0 / d;
  }
  *bad = low;
  return step * sum;
}

static void map_flag(const double *x, const double *y, double *a, int64_t n,
                     int64_t *bad) {
  int64_t low = INT64_MAX;
#pragma omp parallel for reduction(min : low)
  for (int64_t i = 0; i < n; ++i) {
    double d = y[i] + 1.0;
    if (d == 0.0) { if (i < low) low = i; continue; }
    a[i] = x[i] / d;
  }
  *bad = low;
}

template <class F> static int64_t best(int r, F f) {
  int64_t b = INT64_MAX;
  for (int k = 0; k < r; ++k) {
    int64_t t0 = now();
    f();
    int64_t t = now() - t0;
    if (t < b) b = t;
  }
  return b;
}

int main(int argc, char **argv) {
  const int64_t n = argc > 2 ? atoll(argv[1]) : 50000000, m = n / 5;
  const int r = argc > 2 ? atoi(argv[2]) : 10;
  std::vector<double> x(m), y(m), a(m);
  for (int64_t i = 0; i < m; ++i) { x[i] = i % 1000; y[i] = i % 7; }
  double p = 0, c;
  int64_t bad;
  int64_t t = best(r, [&] { p = pi_try(n); });
  printf("%-14s %8.3f ns/iteration  checksum %.12g\n", "pi C++ try",
         (double)t / n, p);
  t = best(r, [&] { p = pi_flag(n, &bad); });
  printf("%-14s %8.3f ns/iteration  checksum %.12g\n", "pi C check",
         (double)t / n, p);
  t = best(r, [&] { map_try(x.data(), y.data(), a.data(), m); });
  c = 0; for (double v : a) c += v;
  printf("%-14s %8.3f ns/iteration  checksum %.12g\n", "map C++ try",
         (double)t / m, c);
  t = best(r, [&] { map_flag(x.data(), y.data(), a.data(), m, &bad); });
  c = 0; for (double v : a) c += v;
  printf("%-14s %8.3f ns/iteration  checksum %.12g\n", "map C check",
         (double)t / m, c);
}
