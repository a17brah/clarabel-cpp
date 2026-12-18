#include <nanobench.h>

#include <cmath>
#include <vector>

#include "algebra/vecops.hpp"

void bench_vector_kernels() {
    const std::size_t n = 1 << 16;
    std::vector<double> x(n), y(n);
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = std::sin(static_cast<double>(i) * 1e-3);
        y[i] = std::cos(static_cast<double>(i) * 1e-3);
    }
    ankerl::nanobench::Bench().unit("op").minEpochIterations(100).run("dot 65536", [&] {
        const double d = clarabel::simd::dot(x, y);
        ankerl::nanobench::doNotOptimizeAway(d);
    });
    ankerl::nanobench::Bench().unit("op").minEpochIterations(100).run("axpby 65536", [&] {
        clarabel::simd::axpby(1.5, x, 0.5, y);
        ankerl::nanobench::doNotOptimizeAway(y[n - 1]);
    });
}
