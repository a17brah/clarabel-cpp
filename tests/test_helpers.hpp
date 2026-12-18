#pragma once

#include <cmath>
#include <span>
#include <vector>

#include <clarabel/clarabel.hpp>

namespace testutil {

using clarabel::ConeSpec;
using clarabel::CscMatrix;
using clarabel::Settings;

inline Settings silent_settings() {
    Settings s;
    s.verbose = false;
    return s;
}

inline double dist2(std::span<const double> a, std::span<const double> b) {
    double acc = 0.0;
    const std::size_t n = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) {
        const double d = a[i] - b[i];
        acc += d * d;
    }
    return std::sqrt(acc);
}

inline double dist(const std::vector<double>& a, const std::vector<double>& b) {
    return dist2(a, b);
}

inline CscMatrix hstack_neg_identity_vcat(const CscMatrix& A) {
    CscMatrix neg = A;
    neg.negate();
    return CscMatrix::vcat(neg, A);
}

}  // namespace testutil
