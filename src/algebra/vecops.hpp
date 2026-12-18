#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "clarabel/parallel/thread_pool.hpp"

namespace clarabel {

// Low-level vector kernels. The implementations are in src/algebra/kernels.cpp
// and use runtime-dispatched AVX2/FMA code when compiled with clang/gcc on x86-64,
// with a portable scalar fallback everywhere else.
namespace simd {

double dot(std::span<const double> x, std::span<const double> y);
double dist2(std::span<const double> x, std::span<const double> y);
void axpby(double a, std::span<const double> x, double b, std::span<double> y);
void waxpby(double a, std::span<const double> x, double b, std::span<const double> y,
            std::span<double> w);
void scale(std::span<double> x, double c);
void negate(std::span<double> x);
void add_scalar(std::span<double> x, double c);
void hadamard(std::span<double> x, std::span<const double> y);
void recip(std::span<double> x);
void sqrt(std::span<double> x);
void rsqrt(std::span<double> x);
void clip(std::span<double> x, double lo, double hi);
double sum(std::span<const double> x);
double minimum(std::span<const double> x);
double maximum(std::span<const double> x);
double sum_positive(std::span<const double> x);
double dot_shifted(std::span<const double> z, std::span<const double> s, std::span<const double> dz,
                   std::span<const double> ds, double alpha);
double norm_inf(std::span<const double> x);
double norm_inf_scaled(std::span<const double> x, std::span<const double> d);
double norm_inf_diff(std::span<const double> x, std::span<const double> y);
bool all_finite(std::span<const double> x);

// Fused dot products (||x||^2, x.y, ||y||^2) in a single pass.
void dot3(std::span<const double> x, std::span<const double> y, double& xx, double& xy, double& yy);

// Fused equilibration update: replaces zero entries in `work` with 1,
// sets work[i] = clip(1/sqrt(work[i]), lo/accum[i], hi/accum[i]), updates
// accum[i] *= work[i] and rhs[i] *= work[i], and returns ||rhs_new||_inf.
double equilibrate_step(std::span<double> work, std::span<double> accum, std::span<double> rhs,
                        double lo, double hi);

}  // namespace simd

// Stable 2-norms (overflow/underflow-safe, matching Clarabel's semantics).
double norm2(std::span<const double> x);
double norm2_scaled(std::span<const double> x, std::span<const double> d);
double norm2_shifted(std::span<const double> x, std::span<const double> dx, double alpha);
double normalize(std::span<double> x);

// Parallel, deterministic reductions. Results are combined per fixed-size chunk
// in chunk order, so they are bit-identical whether or not a pool is supplied
// and independent of the number of worker threads.
double pdot(std::span<const double> x, std::span<const double> y, ThreadPool* pool);
double pdot_shifted(std::span<const double> z, std::span<const double> s,
                    std::span<const double> dz, std::span<const double> ds, double alpha,
                    ThreadPool* pool);
double pnorm2(std::span<const double> x, ThreadPool* pool);
double pnorm2_scaled(std::span<const double> x, std::span<const double> d, ThreadPool* pool);
double psum(std::span<const double> x, ThreadPool* pool);
double pnorm_inf(std::span<const double> x, ThreadPool* pool);

namespace detail {
inline constexpr std::size_t kVecGrain = 8192;
inline std::size_t chunk_count(std::size_t n) {
    return n == 0 ? 0 : (n - 1) / kVecGrain + 1;
}
}  // namespace detail

}  // namespace clarabel
