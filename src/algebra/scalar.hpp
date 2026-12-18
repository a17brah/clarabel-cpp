#pragma once

#include <cmath>
#include <limits>
#include <numbers>

#ifndef CLARABEL_RESTRICT
#if defined(_MSC_VER) && !defined(__clang__)
#define CLARABEL_RESTRICT __restrict
#elif defined(__clang__) || defined(__GNUC__)
#define CLARABEL_RESTRICT __restrict__
#else
#define CLARABEL_RESTRICT
#endif
#endif

namespace clarabel {

inline constexpr double kInf = std::numeric_limits<double>::infinity();
inline constexpr double kEps = std::numeric_limits<double>::epsilon();
inline constexpr double kSqrt2 = std::numbers::sqrt2;
inline constexpr double kFrac1Sqrt2 = 0.70710678118654752440084436210484903928483593768847;

inline double logsafe(double x) noexcept {
    return (!(x > 0.0)) ? -kInf : std::log(x);
}

inline constexpr double clip(double x, double lo, double hi) noexcept {
    return x < lo ? lo : (x > hi ? hi : x);
}

}  // namespace clarabel
