#include "algebra/vecops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "algebra/scalar.hpp"
#include "algebra/simd_dispatch.hpp"

namespace clarabel {

namespace {

// ---------------------------------------------------------------------------
// Scalar reference kernels
// ---------------------------------------------------------------------------

double dot_scalar(const double* CLARABEL_RESTRICT x, const double* CLARABEL_RESTRICT y,
                  std::size_t n) {
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) acc += x[i] * y[i];
    return acc;
}

void dot3_scalar(const double* CLARABEL_RESTRICT x, const double* CLARABEL_RESTRICT y,
                 std::size_t n, double& xx, double& xy, double& yy) {
    double axx = 0.0, axy = 0.0, ayy = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double xi = x[i];
        const double yi = y[i];
        axx += xi * xi;
        axy += xi * yi;
        ayy += yi * yi;
    }
    xx = axx;
    xy = axy;
    yy = ayy;
}

double dist2_scalar(const double* CLARABEL_RESTRICT x, const double* CLARABEL_RESTRICT y,
                    std::size_t n) {
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = x[i] - y[i];
        acc += d * d;
    }
    return acc;
}

void axpby_scalar(double a, const double* CLARABEL_RESTRICT x, double b,
                  double* CLARABEL_RESTRICT y, std::size_t n) {
    if (b == 0.0) {
        for (std::size_t i = 0; i < n; ++i) y[i] = a * x[i];
    } else if (b == 1.0) {
        for (std::size_t i = 0; i < n; ++i) y[i] += a * x[i];
    } else {
        for (std::size_t i = 0; i < n; ++i) y[i] = a * x[i] + b * y[i];
    }
}

void waxpby_scalar(double a, const double* CLARABEL_RESTRICT x, double b,
                   const double* CLARABEL_RESTRICT y, double* CLARABEL_RESTRICT w, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) w[i] = a * x[i] + b * y[i];
}

void scale_scalar(double* CLARABEL_RESTRICT x, double c, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) x[i] *= c;
}

void add_scalar_scalar(double* CLARABEL_RESTRICT x, double c, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) x[i] += c;
}

void hadamard_scalar(double* CLARABEL_RESTRICT x, const double* CLARABEL_RESTRICT y,
                     std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) x[i] *= y[i];
}

void recip_scalar(double* CLARABEL_RESTRICT x, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) x[i] = 1.0 / x[i];
}

void sqrt_scalar(double* CLARABEL_RESTRICT x, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) x[i] = std::sqrt(x[i]);
}

void rsqrt_scalar(double* CLARABEL_RESTRICT x, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) x[i] = 1.0 / std::sqrt(x[i]);
}

void clip_scalar(double* CLARABEL_RESTRICT x, double lo, double hi, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) x[i] = x[i] < lo ? lo : (x[i] > hi ? hi : x[i]);
}

double sum_scalar(const double* CLARABEL_RESTRICT x, std::size_t n) {
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) acc += x[i];
    return acc;
}

double minimum_scalar(const double* CLARABEL_RESTRICT x, std::size_t n) {
    double acc = kInf;
    for (std::size_t i = 0; i < n; ++i) acc = x[i] < acc ? x[i] : acc;
    return acc;
}

double maximum_scalar(const double* CLARABEL_RESTRICT x, std::size_t n) {
    double acc = -kInf;
    for (std::size_t i = 0; i < n; ++i) acc = x[i] > acc ? x[i] : acc;
    return acc;
}

double sum_positive_scalar(const double* CLARABEL_RESTRICT x, std::size_t n) {
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) acc += x[i] > 0.0 ? x[i] : 0.0;
    return acc;
}

double dot_shifted_scalar(const double* CLARABEL_RESTRICT z, const double* CLARABEL_RESTRICT s,
                          const double* CLARABEL_RESTRICT dz, const double* CLARABEL_RESTRICT ds,
                          double a, std::size_t n) {
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) acc += (z[i] + a * dz[i]) * (s[i] + a * ds[i]);
    return acc;
}

double norm_inf_scalar(const double* x, std::size_t n) {
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = x[i];
        if (std::isnan(v)) return v;
        const double av = std::abs(v);
        if (av > acc) acc = av;
    }
    return acc;
}

double norm_inf_scaled_scalar(const double* CLARABEL_RESTRICT x, const double* CLARABEL_RESTRICT d,
                              std::size_t n) {
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = std::abs(x[i] * d[i]);
        if (std::isnan(v)) return v;
        if (v > acc) acc = v;
    }
    return acc;
}

double norm_inf_diff_scalar(const double* CLARABEL_RESTRICT x, const double* CLARABEL_RESTRICT y,
                            std::size_t n) {
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = std::abs(x[i] - y[i]);
        if (std::isnan(v)) return v;
        if (v > acc) acc = v;
    }
    return acc;
}

bool all_finite_scalar(const double* x, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(x[i])) return false;
    }
    return true;
}

double norm2_blue_scalar(const double* x, std::size_t n) {
    double scale = 0.0;
    double sumsq = 1.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double xi = x[i];
        if (xi == 0.0) continue;
        const double a = std::abs(xi);
        if (scale < a) {
            const double r = scale / a;
            scale = a;
            sumsq = 1.0 + sumsq * r * r;
        } else {
            const double r = a / scale;
            sumsq += r * r;
        }
    }
    return scale * std::sqrt(sumsq);
}

double norm2_scalar(const double* x, std::size_t n) {
    double ssq = 0.0;
    for (std::size_t i = 0; i < n; ++i) ssq += x[i] * x[i];
    if (std::isfinite(ssq) && ssq > 1e-200) return std::sqrt(ssq);
    return norm2_blue_scalar(x, n);
}

double norm2_scaled_scalar(const double* CLARABEL_RESTRICT x, const double* CLARABEL_RESTRICT d,
                           std::size_t n) {
    double ssq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = x[i] * d[i];
        ssq += v * v;
    }
    if (std::isfinite(ssq) && ssq > 1e-200) return std::sqrt(ssq);
    double scale = 0.0;
    double sumsq = 1.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double xi = x[i] * d[i];
        if (xi == 0.0) continue;
        const double a = std::abs(xi);
        if (scale < a) {
            const double r = scale / a;
            scale = a;
            sumsq = 1.0 + sumsq * r * r;
        } else {
            const double r = a / scale;
            sumsq += r * r;
        }
    }
    return scale * std::sqrt(sumsq);
}

double norm2_shifted_scalar(const double* CLARABEL_RESTRICT x, const double* CLARABEL_RESTRICT dx,
                            double alpha, std::size_t n) {
    double ssq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = x[i] + alpha * dx[i];
        ssq += v * v;
    }
    if (std::isfinite(ssq) && ssq > 1e-200) return std::sqrt(ssq);
    double scale = 0.0;
    double sumsq = 1.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double xi = x[i] + alpha * dx[i];
        if (xi == 0.0) continue;
        const double a = std::abs(xi);
        if (scale < a) {
            const double r = scale / a;
            scale = a;
            sumsq = 1.0 + sumsq * r * r;
        } else {
            const double r = a / scale;
            sumsq += r * r;
        }
    }
    return scale * std::sqrt(sumsq);
}

double equilibrate_step_scalar(double* CLARABEL_RESTRICT work, double* CLARABEL_RESTRICT accum,
                               double* CLARABEL_RESTRICT rhs, double lo, double hi, std::size_t n) {
    double max_rhs = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double raw = work[i];
        const double w0 = (raw == 0.0) ? 1.0 : raw;
        const double inv_a = 1.0 / accum[i];
        double w = 1.0 / std::sqrt(w0);
        const double w_lo = lo * inv_a;
        const double w_hi = hi * inv_a;
        if (w < w_lo) w = w_lo;
        if (w > w_hi) w = w_hi;
        work[i] = w;
        accum[i] *= w;
        const double r = rhs[i] * w;
        rhs[i] = r;
        const double ar = std::abs(r);
        if (ar > max_rhs || std::isnan(ar)) max_rhs = ar;
    }
    return max_rhs;
}

#if CLARABEL_HAS_X86_DISPATCH

// ---------------------------------------------------------------------------
// AVX2/FMA kernels (runtime dispatched)
// ---------------------------------------------------------------------------

__attribute__((target("avx2,fma"))) inline double hsum256(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    __m128d t = _mm_unpackhi_pd(s, s);
    return _mm_cvtsd_f64(_mm_add_sd(s, t));
}

__attribute__((target("avx2,fma"))) inline double hmin256(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_min_pd(lo, hi);
    __m128d t = _mm_unpackhi_pd(s, s);
    return _mm_cvtsd_f64(_mm_min_sd(s, t));
}

__attribute__((target("avx2,fma"))) inline double hmax256(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_max_pd(lo, hi);
    __m128d t = _mm_unpackhi_pd(s, s);
    return _mm_cvtsd_f64(_mm_max_sd(s, t));
}

__attribute__((target("avx2,fma"))) double dot_avx2(const double* CLARABEL_RESTRICT x,
                                                    const double* CLARABEL_RESTRICT y,
                                                    std::size_t n) {
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    __m256d acc2 = _mm256_setzero_pd();
    __m256d acc3 = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i), acc0);
        acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i + 4), _mm256_loadu_pd(y + i + 4), acc1);
        acc2 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i + 8), _mm256_loadu_pd(y + i + 8), acc2);
        acc3 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i + 12), _mm256_loadu_pd(y + i + 12), acc3);
    }
    acc0 = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
    for (; i + 4 <= n; i += 4) {
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i), acc0);
    }
    double s = hsum256(acc0);
    for (; i < n; ++i) s += x[i] * y[i];
    return s;
}

__attribute__((target("avx2,fma"))) void dot3_avx2(const double* CLARABEL_RESTRICT x,
                                                   const double* CLARABEL_RESTRICT y, std::size_t n,
                                                   double& xx, double& xy, double& yy) {
    __m256d axx0 = _mm256_setzero_pd(), axx1 = _mm256_setzero_pd();
    __m256d axy0 = _mm256_setzero_pd(), axy1 = _mm256_setzero_pd();
    __m256d ayy0 = _mm256_setzero_pd(), ayy1 = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256d vx0 = _mm256_loadu_pd(x + i);
        const __m256d vy0 = _mm256_loadu_pd(y + i);
        const __m256d vx1 = _mm256_loadu_pd(x + i + 4);
        const __m256d vy1 = _mm256_loadu_pd(y + i + 4);
        axx0 = _mm256_fmadd_pd(vx0, vx0, axx0);
        axy0 = _mm256_fmadd_pd(vx0, vy0, axy0);
        ayy0 = _mm256_fmadd_pd(vy0, vy0, ayy0);
        axx1 = _mm256_fmadd_pd(vx1, vx1, axx1);
        axy1 = _mm256_fmadd_pd(vx1, vy1, axy1);
        ayy1 = _mm256_fmadd_pd(vy1, vy1, ayy1);
    }
    axx0 = _mm256_add_pd(axx0, axx1);
    axy0 = _mm256_add_pd(axy0, axy1);
    ayy0 = _mm256_add_pd(ayy0, ayy1);
    for (; i + 4 <= n; i += 4) {
        const __m256d vx = _mm256_loadu_pd(x + i);
        const __m256d vy = _mm256_loadu_pd(y + i);
        axx0 = _mm256_fmadd_pd(vx, vx, axx0);
        axy0 = _mm256_fmadd_pd(vx, vy, axy0);
        ayy0 = _mm256_fmadd_pd(vy, vy, ayy0);
    }
    double sxx = hsum256(axx0), sxy = hsum256(axy0), syy = hsum256(ayy0);
    for (; i < n; ++i) {
        const double xi = x[i];
        const double yi = y[i];
        sxx += xi * xi;
        sxy += xi * yi;
        syy += yi * yi;
    }
    xx = sxx;
    xy = sxy;
    yy = syy;
}

__attribute__((target("avx2,fma"))) double dist2_avx2(const double* CLARABEL_RESTRICT x,
                                                      const double* CLARABEL_RESTRICT y,
                                                      std::size_t n) {
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i));
        const __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(x + i + 4), _mm256_loadu_pd(y + i + 4));
        acc0 = _mm256_fmadd_pd(d0, d0, acc0);
        acc1 = _mm256_fmadd_pd(d1, d1, acc1);
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    for (; i + 4 <= n; i += 4) {
        const __m256d d = _mm256_sub_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i));
        acc0 = _mm256_fmadd_pd(d, d, acc0);
    }
    double s = hsum256(acc0);
    for (; i < n; ++i) {
        const double d = x[i] - y[i];
        s += d * d;
    }
    return s;
}

__attribute__((target("avx2,fma"))) void axpby_avx2(double a, const double* CLARABEL_RESTRICT x,
                                                    double b, double* CLARABEL_RESTRICT y,
                                                    std::size_t n) {
    const __m256d va = _mm256_set1_pd(a);
    std::size_t i = 0;
    if (b == 0.0) {
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(y + i, _mm256_mul_pd(va, _mm256_loadu_pd(x + i)));
            _mm256_storeu_pd(y + i + 4, _mm256_mul_pd(va, _mm256_loadu_pd(x + i + 4)));
            _mm256_storeu_pd(y + i + 8, _mm256_mul_pd(va, _mm256_loadu_pd(x + i + 8)));
            _mm256_storeu_pd(y + i + 12, _mm256_mul_pd(va, _mm256_loadu_pd(x + i + 12)));
        }
        for (; i + 4 <= n; i += 4) {
            _mm256_storeu_pd(y + i, _mm256_mul_pd(va, _mm256_loadu_pd(x + i)));
        }
        for (; i < n; ++i) y[i] = a * x[i];
    } else if (b == 1.0) {
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(y + i,
                             _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i)));
            _mm256_storeu_pd(y + i + 4, _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i + 4),
                                                        _mm256_loadu_pd(y + i + 4)));
            _mm256_storeu_pd(y + i + 8, _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i + 8),
                                                        _mm256_loadu_pd(y + i + 8)));
            _mm256_storeu_pd(y + i + 12, _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i + 12),
                                                         _mm256_loadu_pd(y + i + 12)));
        }
        for (; i + 4 <= n; i += 4) {
            _mm256_storeu_pd(y + i,
                             _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i)));
        }
        for (; i < n; ++i) y[i] += a * x[i];
    } else {
        const __m256d vb = _mm256_set1_pd(b);
        for (; i + 8 <= n; i += 8) {
            const __m256d vx0 = _mm256_loadu_pd(x + i);
            const __m256d vy0 = _mm256_loadu_pd(y + i);
            const __m256d vx1 = _mm256_loadu_pd(x + i + 4);
            const __m256d vy1 = _mm256_loadu_pd(y + i + 4);
            _mm256_storeu_pd(y + i, _mm256_fmadd_pd(va, vx0, _mm256_mul_pd(vb, vy0)));
            _mm256_storeu_pd(y + i + 4, _mm256_fmadd_pd(va, vx1, _mm256_mul_pd(vb, vy1)));
        }
        for (; i + 4 <= n; i += 4) {
            const __m256d vx = _mm256_loadu_pd(x + i);
            const __m256d vy = _mm256_loadu_pd(y + i);
            _mm256_storeu_pd(y + i, _mm256_fmadd_pd(va, vx, _mm256_mul_pd(vb, vy)));
        }
        for (; i < n; ++i) y[i] = a * x[i] + b * y[i];
    }
}

__attribute__((target("avx2,fma"))) void waxpby_avx2(double a, const double* CLARABEL_RESTRICT x,
                                                     double b, const double* CLARABEL_RESTRICT y,
                                                     double* CLARABEL_RESTRICT w, std::size_t n) {
    std::size_t i = 0;
    if (b == 0.0) {
        const __m256d va = _mm256_set1_pd(a);
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(w + i, _mm256_mul_pd(va, _mm256_loadu_pd(x + i)));
            _mm256_storeu_pd(w + i + 4, _mm256_mul_pd(va, _mm256_loadu_pd(x + i + 4)));
            _mm256_storeu_pd(w + i + 8, _mm256_mul_pd(va, _mm256_loadu_pd(x + i + 8)));
            _mm256_storeu_pd(w + i + 12, _mm256_mul_pd(va, _mm256_loadu_pd(x + i + 12)));
        }
        for (; i + 4 <= n; i += 4) {
            _mm256_storeu_pd(w + i, _mm256_mul_pd(va, _mm256_loadu_pd(x + i)));
        }
        for (; i < n; ++i) w[i] = a * x[i];
        return;
    }
    if (a == 1.0 && b == 1.0) {
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(w + i, _mm256_add_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i)));
            _mm256_storeu_pd(w + i + 4,
                             _mm256_add_pd(_mm256_loadu_pd(x + i + 4), _mm256_loadu_pd(y + i + 4)));
            _mm256_storeu_pd(w + i + 8,
                             _mm256_add_pd(_mm256_loadu_pd(x + i + 8), _mm256_loadu_pd(y + i + 8)));
            _mm256_storeu_pd(w + i + 12, _mm256_add_pd(_mm256_loadu_pd(x + i + 12),
                                                       _mm256_loadu_pd(y + i + 12)));
        }
        for (; i + 4 <= n; i += 4) {
            _mm256_storeu_pd(w + i, _mm256_add_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i)));
        }
        for (; i < n; ++i) w[i] = x[i] + y[i];
        return;
    }
    if (a == 1.0 && b == -1.0) {
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(w + i, _mm256_sub_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i)));
            _mm256_storeu_pd(w + i + 4,
                             _mm256_sub_pd(_mm256_loadu_pd(x + i + 4), _mm256_loadu_pd(y + i + 4)));
            _mm256_storeu_pd(w + i + 8,
                             _mm256_sub_pd(_mm256_loadu_pd(x + i + 8), _mm256_loadu_pd(y + i + 8)));
            _mm256_storeu_pd(w + i + 12, _mm256_sub_pd(_mm256_loadu_pd(x + i + 12),
                                                       _mm256_loadu_pd(y + i + 12)));
        }
        for (; i + 4 <= n; i += 4) {
            _mm256_storeu_pd(w + i, _mm256_sub_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i)));
        }
        for (; i < n; ++i) w[i] = x[i] - y[i];
        return;
    }
    if (a == 1.0) {
        const __m256d vb = _mm256_set1_pd(b);
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_pd(w + i,
                             _mm256_fmadd_pd(vb, _mm256_loadu_pd(y + i), _mm256_loadu_pd(x + i)));
            _mm256_storeu_pd(w + i + 4, _mm256_fmadd_pd(vb, _mm256_loadu_pd(y + i + 4),
                                                        _mm256_loadu_pd(x + i + 4)));
        }
        for (; i + 4 <= n; i += 4) {
            _mm256_storeu_pd(w + i,
                             _mm256_fmadd_pd(vb, _mm256_loadu_pd(y + i), _mm256_loadu_pd(x + i)));
        }
        for (; i < n; ++i) w[i] = x[i] + b * y[i];
        return;
    }
    const __m256d va = _mm256_set1_pd(a);
    const __m256d vb = _mm256_set1_pd(b);
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_pd(w + i, _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i),
                                                _mm256_mul_pd(vb, _mm256_loadu_pd(y + i))));
        _mm256_storeu_pd(w + i + 4, _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i + 4),
                                                    _mm256_mul_pd(vb, _mm256_loadu_pd(y + i + 4))));
    }
    for (; i + 4 <= n; i += 4) {
        _mm256_storeu_pd(w + i, _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i),
                                                _mm256_mul_pd(vb, _mm256_loadu_pd(y + i))));
    }
    for (; i < n; ++i) w[i] = a * x[i] + b * y[i];
}

__attribute__((target("avx2,fma"))) void scale_avx2(double* CLARABEL_RESTRICT x, double c,
                                                    std::size_t n) {
    const __m256d vc = _mm256_set1_pd(c);
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_pd(x + i, _mm256_mul_pd(_mm256_loadu_pd(x + i), vc));
        _mm256_storeu_pd(x + i + 4, _mm256_mul_pd(_mm256_loadu_pd(x + i + 4), vc));
    }
    for (; i + 4 <= n; i += 4) {
        _mm256_storeu_pd(x + i, _mm256_mul_pd(_mm256_loadu_pd(x + i), vc));
    }
    for (; i < n; ++i) x[i] *= c;
}

__attribute__((target("avx2,fma"))) void add_scalar_avx2(double* CLARABEL_RESTRICT x, double c,
                                                         std::size_t n) {
    const __m256d vc = _mm256_set1_pd(c);
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_pd(x + i, _mm256_add_pd(_mm256_loadu_pd(x + i), vc));
        _mm256_storeu_pd(x + i + 4, _mm256_add_pd(_mm256_loadu_pd(x + i + 4), vc));
    }
    for (; i + 4 <= n; i += 4) {
        _mm256_storeu_pd(x + i, _mm256_add_pd(_mm256_loadu_pd(x + i), vc));
    }
    for (; i < n; ++i) x[i] += c;
}

__attribute__((target("avx2,fma"))) void hadamard_avx2(double* CLARABEL_RESTRICT x,
                                                       const double* CLARABEL_RESTRICT y,
                                                       std::size_t n) {
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_pd(x + i, _mm256_mul_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i)));
        _mm256_storeu_pd(x + i + 4,
                         _mm256_mul_pd(_mm256_loadu_pd(x + i + 4), _mm256_loadu_pd(y + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
        _mm256_storeu_pd(x + i, _mm256_mul_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i)));
    }
    for (; i < n; ++i) x[i] *= y[i];
}

__attribute__((target("avx2,fma"))) void rsqrt_avx2(double* CLARABEL_RESTRICT x, std::size_t n) {
    const __m256d one = _mm256_set1_pd(1.0);
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        _mm256_storeu_pd(x + i, _mm256_div_pd(one, _mm256_sqrt_pd(_mm256_loadu_pd(x + i))));
    }
    for (; i < n; ++i) x[i] = 1.0 / std::sqrt(x[i]);
}

__attribute__((target("avx2,fma"))) void recip_avx2(double* CLARABEL_RESTRICT x, std::size_t n) {
    const __m256d one = _mm256_set1_pd(1.0);
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        _mm256_storeu_pd(x + i, _mm256_div_pd(one, _mm256_loadu_pd(x + i)));
    }
    for (; i < n; ++i) x[i] = 1.0 / x[i];
}

__attribute__((target("avx2,fma"))) void sqrt_avx2(double* CLARABEL_RESTRICT x, std::size_t n) {
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        _mm256_storeu_pd(x + i, _mm256_sqrt_pd(_mm256_loadu_pd(x + i)));
    }
    for (; i < n; ++i) x[i] = std::sqrt(x[i]);
}

__attribute__((target("avx2,fma"))) void clip_avx2(double* CLARABEL_RESTRICT x, double lo,
                                                   double hi, std::size_t n) {
    const __m256d vlo = _mm256_set1_pd(lo);
    const __m256d vhi = _mm256_set1_pd(hi);
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_loadu_pd(x + i);
        v = _mm256_max_pd(vlo, v);
        v = _mm256_min_pd(vhi, v);
        _mm256_storeu_pd(x + i, v);
    }
    for (; i < n; ++i) x[i] = x[i] < lo ? lo : (x[i] > hi ? hi : x[i]);
}

__attribute__((target("avx2,fma"))) double sum_avx2(const double* CLARABEL_RESTRICT x,
                                                    std::size_t n) {
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_add_pd(acc0, _mm256_loadu_pd(x + i));
        acc1 = _mm256_add_pd(acc1, _mm256_loadu_pd(x + i + 4));
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    for (; i + 4 <= n; i += 4) acc0 = _mm256_add_pd(acc0, _mm256_loadu_pd(x + i));
    double s = hsum256(acc0);
    for (; i < n; ++i) s += x[i];
    return s;
}

__attribute__((target("avx2,fma"))) double minimum_avx2(const double* CLARABEL_RESTRICT x,
                                                        std::size_t n) {
    __m256d acc = _mm256_set1_pd(kInf);
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) acc = _mm256_min_pd(_mm256_loadu_pd(x + i), acc);
    double s = hmin256(acc);
    for (; i < n; ++i) s = x[i] < s ? x[i] : s;
    return s;
}

__attribute__((target("avx2,fma"))) double maximum_avx2(const double* CLARABEL_RESTRICT x,
                                                        std::size_t n) {
    __m256d acc = _mm256_set1_pd(-kInf);
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) acc = _mm256_max_pd(_mm256_loadu_pd(x + i), acc);
    double s = hmax256(acc);
    for (; i < n; ++i) s = x[i] > s ? x[i] : s;
    return s;
}

__attribute__((target("avx2,fma"))) double sum_positive_avx2(const double* CLARABEL_RESTRICT x,
                                                             std::size_t n) {
    const __m256d zero = _mm256_setzero_pd();
    __m256d acc0 = zero, acc1 = zero;
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_add_pd(acc0, _mm256_max_pd(zero, _mm256_loadu_pd(x + i)));
        acc1 = _mm256_add_pd(acc1, _mm256_max_pd(zero, _mm256_loadu_pd(x + i + 4)));
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    for (; i + 4 <= n; i += 4) {
        acc0 = _mm256_add_pd(acc0, _mm256_max_pd(zero, _mm256_loadu_pd(x + i)));
    }
    double s = hsum256(acc0);
    for (; i < n; ++i) s += x[i] > 0.0 ? x[i] : 0.0;
    return s;
}

__attribute__((target("avx2,fma"))) double dot_shifted_avx2(const double* CLARABEL_RESTRICT z,
                                                            const double* CLARABEL_RESTRICT s,
                                                            const double* CLARABEL_RESTRICT dz,
                                                            const double* CLARABEL_RESTRICT ds,
                                                            double a, std::size_t n) {
    const __m256d va = _mm256_set1_pd(a);
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256d vz0 = _mm256_fmadd_pd(va, _mm256_loadu_pd(dz + i), _mm256_loadu_pd(z + i));
        const __m256d vs0 = _mm256_fmadd_pd(va, _mm256_loadu_pd(ds + i), _mm256_loadu_pd(s + i));
        const __m256d vz1 =
            _mm256_fmadd_pd(va, _mm256_loadu_pd(dz + i + 4), _mm256_loadu_pd(z + i + 4));
        const __m256d vs1 =
            _mm256_fmadd_pd(va, _mm256_loadu_pd(ds + i + 4), _mm256_loadu_pd(s + i + 4));
        acc0 = _mm256_fmadd_pd(vz0, vs0, acc0);
        acc1 = _mm256_fmadd_pd(vz1, vs1, acc1);
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    for (; i + 4 <= n; i += 4) {
        const __m256d vz = _mm256_fmadd_pd(va, _mm256_loadu_pd(dz + i), _mm256_loadu_pd(z + i));
        const __m256d vs = _mm256_fmadd_pd(va, _mm256_loadu_pd(ds + i), _mm256_loadu_pd(s + i));
        acc0 = _mm256_fmadd_pd(vz, vs, acc0);
    }
    double out = hsum256(acc0);
    for (; i < n; ++i) out += (z[i] + a * dz[i]) * (s[i] + a * ds[i]);
    return out;
}

__attribute__((target("avx2,fma"))) double norm_inf_avx2(const double* x, std::size_t n) {
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    __m256d vmax0 = _mm256_setzero_pd();
    __m256d vmax1 = _mm256_setzero_pd();
    __m256d vsum0 = _mm256_setzero_pd();
    __m256d vsum1 = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256d a0 = _mm256_andnot_pd(sign_mask, _mm256_loadu_pd(x + i));
        const __m256d a1 = _mm256_andnot_pd(sign_mask, _mm256_loadu_pd(x + i + 4));
        vmax0 = _mm256_max_pd(vmax0, a0);
        vmax1 = _mm256_max_pd(vmax1, a1);
        vsum0 = _mm256_add_pd(vsum0, a0);
        vsum1 = _mm256_add_pd(vsum1, a1);
    }
    vmax0 = _mm256_max_pd(vmax0, vmax1);
    vsum0 = _mm256_add_pd(vsum0, vsum1);
    for (; i + 4 <= n; i += 4) {
        const __m256d a = _mm256_andnot_pd(sign_mask, _mm256_loadu_pd(x + i));
        vmax0 = _mm256_max_pd(vmax0, a);
        vsum0 = _mm256_add_pd(vsum0, a);
    }
    const double sum_check = hsum256(vsum0);
    if (std::isnan(sum_check)) return sum_check;
    double acc = hmax256(vmax0);
    for (; i < n; ++i) {
        const double v = x[i];
        if (std::isnan(v)) return v;
        const double av = std::abs(v);
        if (av > acc) acc = av;
    }
    return acc;
}

__attribute__((target("avx2,fma"))) double norm_inf_scaled_avx2(const double* CLARABEL_RESTRICT x,
                                                                const double* CLARABEL_RESTRICT d,
                                                                std::size_t n) {
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    __m256d vmax0 = _mm256_setzero_pd();
    __m256d vmax1 = _mm256_setzero_pd();
    __m256d vsum0 = _mm256_setzero_pd();
    __m256d vsum1 = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256d a0 = _mm256_andnot_pd(
            sign_mask, _mm256_mul_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(d + i)));
        const __m256d a1 = _mm256_andnot_pd(
            sign_mask, _mm256_mul_pd(_mm256_loadu_pd(x + i + 4), _mm256_loadu_pd(d + i + 4)));
        vmax0 = _mm256_max_pd(vmax0, a0);
        vmax1 = _mm256_max_pd(vmax1, a1);
        vsum0 = _mm256_add_pd(vsum0, a0);
        vsum1 = _mm256_add_pd(vsum1, a1);
    }
    vmax0 = _mm256_max_pd(vmax0, vmax1);
    vsum0 = _mm256_add_pd(vsum0, vsum1);
    for (; i + 4 <= n; i += 4) {
        const __m256d a = _mm256_andnot_pd(
            sign_mask, _mm256_mul_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(d + i)));
        vmax0 = _mm256_max_pd(vmax0, a);
        vsum0 = _mm256_add_pd(vsum0, a);
    }
    const double sum_check = hsum256(vsum0);
    if (std::isnan(sum_check)) return sum_check;
    double acc = hmax256(vmax0);
    for (; i < n; ++i) {
        const double av = std::abs(x[i] * d[i]);
        if (std::isnan(av)) return av;
        if (av > acc) acc = av;
    }
    return acc;
}

__attribute__((target("avx2,fma"))) double norm_inf_diff_avx2(const double* CLARABEL_RESTRICT x,
                                                              const double* CLARABEL_RESTRICT y,
                                                              std::size_t n) {
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    __m256d vmax0 = _mm256_setzero_pd();
    __m256d vmax1 = _mm256_setzero_pd();
    __m256d vsum0 = _mm256_setzero_pd();
    __m256d vsum1 = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256d a0 = _mm256_andnot_pd(
            sign_mask, _mm256_sub_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i)));
        const __m256d a1 = _mm256_andnot_pd(
            sign_mask, _mm256_sub_pd(_mm256_loadu_pd(x + i + 4), _mm256_loadu_pd(y + i + 4)));
        vmax0 = _mm256_max_pd(vmax0, a0);
        vmax1 = _mm256_max_pd(vmax1, a1);
        vsum0 = _mm256_add_pd(vsum0, a0);
        vsum1 = _mm256_add_pd(vsum1, a1);
    }
    vmax0 = _mm256_max_pd(vmax0, vmax1);
    vsum0 = _mm256_add_pd(vsum0, vsum1);
    for (; i + 4 <= n; i += 4) {
        const __m256d a = _mm256_andnot_pd(
            sign_mask, _mm256_sub_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i)));
        vmax0 = _mm256_max_pd(vmax0, a);
        vsum0 = _mm256_add_pd(vsum0, a);
    }
    const double sum_check = hsum256(vsum0);
    if (std::isnan(sum_check)) return sum_check;
    double acc = hmax256(vmax0);
    for (; i < n; ++i) {
        const double av = std::abs(x[i] - y[i]);
        if (std::isnan(av)) return av;
        if (av > acc) acc = av;
    }
    return acc;
}

__attribute__((target("avx2,fma"))) bool all_finite_avx2(const double* x, std::size_t n) {
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    const __m256d vinf = _mm256_set1_pd(kInf);
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256d a0 = _mm256_andnot_pd(sign_mask, _mm256_loadu_pd(x + i));
        const __m256d a1 = _mm256_andnot_pd(sign_mask, _mm256_loadu_pd(x + i + 4));
        const __m256d ok0 = _mm256_cmp_pd(a0, vinf, _CMP_LT_OQ);
        const __m256d ok1 = _mm256_cmp_pd(a1, vinf, _CMP_LT_OQ);
        if (_mm256_movemask_pd(_mm256_and_pd(ok0, ok1)) != 0xF) return false;
    }
    for (; i + 4 <= n; i += 4) {
        const __m256d a0 = _mm256_andnot_pd(sign_mask, _mm256_loadu_pd(x + i));
        if (_mm256_movemask_pd(_mm256_cmp_pd(a0, vinf, _CMP_LT_OQ)) != 0xF) return false;
    }
    for (; i < n; ++i) {
        if (!std::isfinite(x[i])) return false;
    }
    return true;
}

__attribute__((target("avx2,fma"))) double norm2_avx2(const double* x, std::size_t n) {
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256d v0 = _mm256_loadu_pd(x + i);
        const __m256d v1 = _mm256_loadu_pd(x + i + 4);
        acc0 = _mm256_fmadd_pd(v0, v0, acc0);
        acc1 = _mm256_fmadd_pd(v1, v1, acc1);
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    for (; i + 4 <= n; i += 4) {
        const __m256d v = _mm256_loadu_pd(x + i);
        acc0 = _mm256_fmadd_pd(v, v, acc0);
    }
    double ssq = hsum256(acc0);
    for (; i < n; ++i) ssq += x[i] * x[i];
    if (std::isfinite(ssq) && ssq > 1e-200) return std::sqrt(ssq);
    return norm2_blue_scalar(x, n);
}

__attribute__((target("avx2,fma"))) double norm2_scaled_avx2(const double* CLARABEL_RESTRICT x,
                                                             const double* CLARABEL_RESTRICT d,
                                                             std::size_t n) {
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256d v0 = _mm256_mul_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(d + i));
        const __m256d v1 = _mm256_mul_pd(_mm256_loadu_pd(x + i + 4), _mm256_loadu_pd(d + i + 4));
        acc0 = _mm256_fmadd_pd(v0, v0, acc0);
        acc1 = _mm256_fmadd_pd(v1, v1, acc1);
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    for (; i + 4 <= n; i += 4) {
        const __m256d v = _mm256_mul_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(d + i));
        acc0 = _mm256_fmadd_pd(v, v, acc0);
    }
    double ssq = hsum256(acc0);
    for (; i < n; ++i) {
        const double v = x[i] * d[i];
        ssq += v * v;
    }
    if (std::isfinite(ssq) && ssq > 1e-200) return std::sqrt(ssq);
    return norm2_scaled_scalar(x, d, n);
}

__attribute__((target("avx2,fma"))) double norm2_shifted_avx2(const double* CLARABEL_RESTRICT x,
                                                              const double* CLARABEL_RESTRICT dx,
                                                              double alpha, std::size_t n) {
    const __m256d va = _mm256_set1_pd(alpha);
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256d v0 = _mm256_fmadd_pd(va, _mm256_loadu_pd(dx + i), _mm256_loadu_pd(x + i));
        const __m256d v1 =
            _mm256_fmadd_pd(va, _mm256_loadu_pd(dx + i + 4), _mm256_loadu_pd(x + i + 4));
        acc0 = _mm256_fmadd_pd(v0, v0, acc0);
        acc1 = _mm256_fmadd_pd(v1, v1, acc1);
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    for (; i + 4 <= n; i += 4) {
        const __m256d v = _mm256_fmadd_pd(va, _mm256_loadu_pd(dx + i), _mm256_loadu_pd(x + i));
        acc0 = _mm256_fmadd_pd(v, v, acc0);
    }
    double ssq = hsum256(acc0);
    for (; i < n; ++i) {
        const double v = x[i] + alpha * dx[i];
        ssq += v * v;
    }
    if (std::isfinite(ssq) && ssq > 1e-200) return std::sqrt(ssq);
    return norm2_shifted_scalar(x, dx, alpha, n);
}

__attribute__((target("avx2,fma"))) double equilibrate_step_avx2(double* CLARABEL_RESTRICT work,
                                                                 double* CLARABEL_RESTRICT accum,
                                                                 double* CLARABEL_RESTRICT rhs,
                                                                 double lo, double hi,
                                                                 std::size_t n) {
    const __m256d vzero = _mm256_setzero_pd();
    const __m256d vone = _mm256_set1_pd(1.0);
    const __m256d vlo = _mm256_set1_pd(lo);
    const __m256d vhi = _mm256_set1_pd(hi);
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    __m256d vmax = _mm256_setzero_pd();
    __m256d vsum = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256d raw = _mm256_loadu_pd(work + i);
        const __m256d is_zero = _mm256_cmp_pd(raw, vzero, _CMP_EQ_OQ);
        const __m256d w0 = _mm256_blendv_pd(raw, vone, is_zero);
        const __m256d a = _mm256_loadu_pd(accum + i);
        const __m256d inv_a = _mm256_div_pd(vone, a);
        __m256d w = _mm256_div_pd(vone, _mm256_sqrt_pd(w0));
        w = _mm256_max_pd(_mm256_mul_pd(vlo, inv_a), w);
        w = _mm256_min_pd(_mm256_mul_pd(vhi, inv_a), w);
        _mm256_storeu_pd(work + i, w);
        _mm256_storeu_pd(accum + i, _mm256_mul_pd(a, w));
        const __m256d r = _mm256_mul_pd(_mm256_loadu_pd(rhs + i), w);
        _mm256_storeu_pd(rhs + i, r);
        const __m256d ar = _mm256_andnot_pd(sign_mask, r);
        vmax = _mm256_max_pd(vmax, ar);
        vsum = _mm256_add_pd(vsum, ar);
    }
    const double sum_check = hsum256(vsum);
    double max_rhs = std::isnan(sum_check) ? sum_check : hmax256(vmax);
    for (; i < n; ++i) {
        const double raw = work[i];
        const double w0 = (raw == 0.0) ? 1.0 : raw;
        const double inv_a = 1.0 / accum[i];
        double w = 1.0 / std::sqrt(w0);
        const double w_lo = lo * inv_a;
        const double w_hi = hi * inv_a;
        if (w < w_lo) w = w_lo;
        if (w > w_hi) w = w_hi;
        work[i] = w;
        accum[i] *= w;
        const double r = rhs[i] * w;
        rhs[i] = r;
        const double ar = std::abs(r);
        if (ar > max_rhs || std::isnan(ar)) max_rhs = ar;
    }
    return max_rhs;
}

#endif  // CLARABEL_HAS_X86_DISPATCH

struct KernelTable {
    double (*dot)(const double* CLARABEL_RESTRICT, const double* CLARABEL_RESTRICT, std::size_t);
    void (*dot3)(const double* CLARABEL_RESTRICT, const double* CLARABEL_RESTRICT, std::size_t,
                 double&, double&, double&);
    double (*dist2)(const double* CLARABEL_RESTRICT, const double* CLARABEL_RESTRICT, std::size_t);
    void (*axpby)(double, const double* CLARABEL_RESTRICT, double, double* CLARABEL_RESTRICT,
                  std::size_t);
    void (*waxpby)(double, const double* CLARABEL_RESTRICT, double, const double* CLARABEL_RESTRICT,
                   double* CLARABEL_RESTRICT, std::size_t);
    void (*scale)(double* CLARABEL_RESTRICT, double, std::size_t);
    void (*add_scalar)(double* CLARABEL_RESTRICT, double, std::size_t);
    void (*hadamard)(double* CLARABEL_RESTRICT, const double* CLARABEL_RESTRICT, std::size_t);
    void (*recip)(double* CLARABEL_RESTRICT, std::size_t);
    void (*sqrt)(double* CLARABEL_RESTRICT, std::size_t);
    void (*rsqrt)(double* CLARABEL_RESTRICT, std::size_t);
    void (*clip)(double* CLARABEL_RESTRICT, double, double, std::size_t);
    double (*sum)(const double* CLARABEL_RESTRICT, std::size_t);
    double (*minimum)(const double* CLARABEL_RESTRICT, std::size_t);
    double (*maximum)(const double* CLARABEL_RESTRICT, std::size_t);
    double (*sum_positive)(const double* CLARABEL_RESTRICT, std::size_t);
    double (*dot_shifted)(const double* CLARABEL_RESTRICT, const double* CLARABEL_RESTRICT,
                          const double* CLARABEL_RESTRICT, const double* CLARABEL_RESTRICT, double,
                          std::size_t);
    double (*norm_inf)(const double*, std::size_t);
    double (*norm_inf_scaled)(const double* CLARABEL_RESTRICT, const double* CLARABEL_RESTRICT,
                              std::size_t);
    double (*norm_inf_diff)(const double* CLARABEL_RESTRICT, const double* CLARABEL_RESTRICT,
                            std::size_t);
    bool (*all_finite)(const double*, std::size_t);
    double (*norm2)(const double*, std::size_t);
    double (*norm2_scaled)(const double* CLARABEL_RESTRICT, const double* CLARABEL_RESTRICT,
                           std::size_t);
    double (*norm2_shifted)(const double* CLARABEL_RESTRICT, const double* CLARABEL_RESTRICT,
                            double, std::size_t);
    double (*equilibrate_step)(double* CLARABEL_RESTRICT, double* CLARABEL_RESTRICT,
                               double* CLARABEL_RESTRICT, double, double, std::size_t);
};

constexpr KernelTable make_scalar_table() noexcept {
    return {
        .dot = &dot_scalar,
        .dot3 = &dot3_scalar,
        .dist2 = &dist2_scalar,
        .axpby = &axpby_scalar,
        .waxpby = &waxpby_scalar,
        .scale = &scale_scalar,
        .add_scalar = &add_scalar_scalar,
        .hadamard = &hadamard_scalar,
        .recip = &recip_scalar,
        .sqrt = &sqrt_scalar,
        .rsqrt = &rsqrt_scalar,
        .clip = &clip_scalar,
        .sum = &sum_scalar,
        .minimum = &minimum_scalar,
        .maximum = &maximum_scalar,
        .sum_positive = &sum_positive_scalar,
        .dot_shifted = &dot_shifted_scalar,
        .norm_inf = &norm_inf_scalar,
        .norm_inf_scaled = &norm_inf_scaled_scalar,
        .norm_inf_diff = &norm_inf_diff_scalar,
        .all_finite = &all_finite_scalar,
        .norm2 = &norm2_scalar,
        .norm2_scaled = &norm2_scaled_scalar,
        .norm2_shifted = &norm2_shifted_scalar,
        .equilibrate_step = &equilibrate_step_scalar,
    };
}

#if CLARABEL_HAS_X86_DISPATCH
constexpr KernelTable make_avx2_table() noexcept {
    return {
        .dot = &dot_avx2,
        .dot3 = &dot3_avx2,
        .dist2 = &dist2_avx2,
        .axpby = &axpby_avx2,
        .waxpby = &waxpby_avx2,
        .scale = &scale_avx2,
        .add_scalar = &add_scalar_avx2,
        .hadamard = &hadamard_avx2,
        .recip = &recip_avx2,
        .sqrt = &sqrt_avx2,
        .rsqrt = &rsqrt_avx2,
        .clip = &clip_avx2,
        .sum = &sum_avx2,
        .minimum = &minimum_avx2,
        .maximum = &maximum_avx2,
        .sum_positive = &sum_positive_avx2,
        .dot_shifted = &dot_shifted_avx2,
        .norm_inf = &norm_inf_avx2,
        .norm_inf_scaled = &norm_inf_scaled_avx2,
        .norm_inf_diff = &norm_inf_diff_avx2,
        .all_finite = &all_finite_avx2,
        .norm2 = &norm2_avx2,
        .norm2_scaled = &norm2_scaled_avx2,
        .norm2_shifted = &norm2_shifted_avx2,
        .equilibrate_step = &equilibrate_step_avx2,
    };
}
#endif

// Constinit scalar table upgraded once at startup if AVX2+FMA is present,
// avoiding per-call function-local static guard checks while remaining safe
// even if invoked during dynamic initialization.
constinit KernelTable g_kernels = make_scalar_table();

#if CLARABEL_HAS_X86_DISPATCH
struct KernelDispatchInit {
    KernelDispatchInit() {
        if (detail::cpu_has_avx2_fma()) g_kernels = make_avx2_table();
    }
};
const KernelDispatchInit g_kernel_dispatch_init;
#endif

}  // namespace

namespace simd {

double dot(std::span<const double> x, std::span<const double> y) {
    return g_kernels.dot(x.data(), y.data(), x.size());
}
void dot3(std::span<const double> x, std::span<const double> y, double& xx, double& xy,
          double& yy) {
    g_kernels.dot3(x.data(), y.data(), x.size(), xx, xy, yy);
}
double dist2(std::span<const double> x, std::span<const double> y) {
    return g_kernels.dist2(x.data(), y.data(), x.size());
}
void axpby(double a, std::span<const double> x, double b, std::span<double> y) {
    g_kernels.axpby(a, x.data(), b, y.data(), y.size());
}
void waxpby(double a, std::span<const double> x, double b, std::span<const double> y,
            std::span<double> w) {
    g_kernels.waxpby(a, x.data(), b, y.data(), w.data(), w.size());
}
void scale(std::span<double> x, double c) {
    g_kernels.scale(x.data(), c, x.size());
}
void negate(std::span<double> x) {
    g_kernels.scale(x.data(), -1.0, x.size());
}
void add_scalar(std::span<double> x, double c) {
    g_kernels.add_scalar(x.data(), c, x.size());
}
void hadamard(std::span<double> x, std::span<const double> y) {
    g_kernels.hadamard(x.data(), y.data(), x.size());
}
void recip(std::span<double> x) {
    g_kernels.recip(x.data(), x.size());
}
void sqrt(std::span<double> x) {
    g_kernels.sqrt(x.data(), x.size());
}
void rsqrt(std::span<double> x) {
    g_kernels.rsqrt(x.data(), x.size());
}
void clip(std::span<double> x, double lo, double hi) {
    g_kernels.clip(x.data(), lo, hi, x.size());
}
double sum(std::span<const double> x) {
    return g_kernels.sum(x.data(), x.size());
}
double minimum(std::span<const double> x) {
    return g_kernels.minimum(x.data(), x.size());
}
double maximum(std::span<const double> x) {
    return g_kernels.maximum(x.data(), x.size());
}
double sum_positive(std::span<const double> x) {
    return g_kernels.sum_positive(x.data(), x.size());
}
double dot_shifted(std::span<const double> z, std::span<const double> s, std::span<const double> dz,
                   std::span<const double> ds, double alpha) {
    return g_kernels.dot_shifted(z.data(), s.data(), dz.data(), ds.data(), alpha, z.size());
}
double norm_inf(std::span<const double> x) {
    return g_kernels.norm_inf(x.data(), x.size());
}
double norm_inf_scaled(std::span<const double> x, std::span<const double> d) {
    return g_kernels.norm_inf_scaled(x.data(), d.data(), x.size());
}
double norm_inf_diff(std::span<const double> x, std::span<const double> y) {
    return g_kernels.norm_inf_diff(x.data(), y.data(), x.size());
}
bool all_finite(std::span<const double> x) {
    return g_kernels.all_finite(x.data(), x.size());
}

double equilibrate_step(std::span<double> work, std::span<double> accum, std::span<double> rhs,
                        double lo, double hi) {
    return g_kernels.equilibrate_step(work.data(), accum.data(), rhs.data(), lo, hi, work.size());
}

}  // namespace simd

double norm2(std::span<const double> x) {
    return g_kernels.norm2(x.data(), x.size());
}

double norm2_scaled(std::span<const double> x, std::span<const double> d) {
    return g_kernels.norm2_scaled(x.data(), d.data(), x.size());
}

double norm2_shifted(std::span<const double> x, std::span<const double> dx, double alpha) {
    return g_kernels.norm2_shifted(x.data(), dx.data(), alpha, x.size());
}

double normalize(std::span<double> x) {
    const double nrm = norm2(x);
    if (nrm == 0.0) return 0.0;
    simd::scale(x, 1.0 / nrm);
    return nrm;
}

namespace {

template <class ChunkFn, class CombineFn>
double chunked_reduce(std::size_t n, ThreadPool* pool, ChunkFn&& chunk, CombineFn&& combine) {
    if (n == 0) return 0.0;
    const std::size_t nchunks = detail::chunk_count(n);
    if (nchunks <= 1) return chunk(std::size_t(0), n);
    std::array<double, 64> stack_partials;
    std::vector<double> heap_partials;
    double* pbuf = stack_partials.data();
    if (nchunks > stack_partials.size()) {
        heap_partials.assign(nchunks, 0.0);
        pbuf = heap_partials.data();
    }
    if (pool != nullptr && pool->size() > 1) {
        pool->parallel_for(n, detail::kVecGrain, [&, pbuf](std::size_t b, std::size_t e) {
            pbuf[b / detail::kVecGrain] = chunk(b, e);
        });
    } else {
        for (std::size_t c = 0; c < nchunks; ++c) {
            const std::size_t b = c * detail::kVecGrain;
            const std::size_t e = std::min(n, b + detail::kVecGrain);
            pbuf[c] = chunk(b, e);
        }
    }
    return combine(std::span<const double>(pbuf, nchunks));
}

double sum_combine(std::span<const double> partials) {
    double acc = 0.0;
    for (double v : partials) acc += v;
    return acc;
}

}  // namespace

double pdot(std::span<const double> x, std::span<const double> y, ThreadPool* pool) {
    return chunked_reduce(
        x.size(), pool,
        [&](std::size_t b, std::size_t e) {
            return simd::dot(x.subspan(b, e - b), y.subspan(b, e - b));
        },
        sum_combine);
}

double pdot_shifted(std::span<const double> z, std::span<const double> s,
                    std::span<const double> dz, std::span<const double> ds, double alpha,
                    ThreadPool* pool) {
    return chunked_reduce(
        z.size(), pool,
        [&](std::size_t b, std::size_t e) {
            return simd::dot_shifted(z.subspan(b, e - b), s.subspan(b, e - b), dz.subspan(b, e - b),
                                     ds.subspan(b, e - b), alpha);
        },
        sum_combine);
}

double pnorm2(std::span<const double> x, ThreadPool* pool) {
    if (x.empty()) return 0.0;
    const std::size_t nchunks = detail::chunk_count(x.size());
    if (nchunks <= 1) return norm2(x);
    return chunked_reduce(
        x.size(), pool, [&](std::size_t b, std::size_t e) { return norm2(x.subspan(b, e - b)); },
        [](std::span<const double> partials) { return norm2(partials); });
}

double pnorm2_scaled(std::span<const double> x, std::span<const double> d, ThreadPool* pool) {
    if (x.empty()) return 0.0;
    const std::size_t nchunks = detail::chunk_count(x.size());
    if (nchunks <= 1) return norm2_scaled(x, d);
    return chunked_reduce(
        x.size(), pool,
        [&](std::size_t b, std::size_t e) {
            return norm2_scaled(x.subspan(b, e - b), d.subspan(b, e - b));
        },
        [](std::span<const double> partials) { return norm2(partials); });
}

double psum(std::span<const double> x, ThreadPool* pool) {
    return chunked_reduce(
        x.size(), pool,
        [&](std::size_t b, std::size_t e) { return simd::sum(x.subspan(b, e - b)); }, sum_combine);
}

double pnorm_inf(std::span<const double> x, ThreadPool* pool) {
    return chunked_reduce(
        x.size(), pool,
        [&](std::size_t b, std::size_t e) { return simd::norm_inf(x.subspan(b, e - b)); },
        [](std::span<const double> partials) {
            double acc = 0.0;
            for (double v : partials) {
                if (std::isnan(v)) return v;
                if (v > acc) acc = v;
            }
            return acc;
        });
}

}  // namespace clarabel
