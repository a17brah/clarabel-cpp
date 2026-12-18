#include "core/cones.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <type_traits>

#include "algebra/scalar.hpp"

namespace clarabel {

namespace {

template <class F>
void for_each_chunk(std::size_t n, ThreadPool* pool, F&& fn) {
    if (n == 0) return;
    const std::size_t grain = detail::kVecGrain;
    const std::size_t nchunks = (n - 1) / grain + 1;
    if (pool != nullptr && pool->size() > 1 && n >= 32768 && nchunks > 1) {
        pool->parallel_for(n, grain, [&](std::size_t b, std::size_t e) { fn(b, e, b / grain); });
    } else {
        for (std::size_t c = 0; c < nchunks; ++c) {
            const std::size_t b = c * grain;
            const std::size_t e = std::min(n, b + grain);
            fn(b, e, c);
        }
    }
}

std::size_t chunk_count(std::size_t n) {
    return n == 0 ? 1 : (n - 1) / detail::kVecGrain + 1;
}

template <class C>
void ds_from_dz_offset_symmetric(C& cone, std::span<double> out, std::span<const double> ds,
                                 std::span<double> work) {
    cone.lambda_inv_circ_op(work, ds);  // work = lambda \ ds
    cone.mul_W(true, out, work, 1.0, 0.0);
}

// Second-order cone helpers ------------------------------------------------

double soc_residual(std::span<const double> z) {
    const double z1norm = norm2(z.subspan(1));
    return (z[0] - z1norm) * (z[0] + z1norm);
}

double sqrt_soc_residual(std::span<const double> z) {
    const double res = soc_residual(z);
    return res > 0.0 ? std::sqrt(res) : 0.0;
}

double soc_residual_shifted(std::span<const double> z, std::span<const double> dz, double a) {
    const double x0 = z[0] + a * dz[0];
    const double x1norm = norm2_shifted(z.subspan(1), dz.subspan(1), a);
    return (x0 - x1norm) * (x0 + x1norm);
}

double step_length_soc_component(std::span<const double> x, std::span<const double> y,
                                 double alpha_max) {
    if (x.empty()) return alpha_max;
    double amax = alpha_max;
    if (x[0] >= 0.0 && y[0] < 0.0) amax = std::min(amax, -x[0] / y[0]);
    double x1sq = 0.0, xy1 = 0.0, y1sq = 0.0;
    simd::dot3(x.subspan(1), y.subspan(1), x1sq, xy1, y1sq);
    const double x1norm =
        (std::isfinite(x1sq) && x1sq > 1e-200) ? std::sqrt(x1sq) : norm2(x.subspan(1));
    const double y1norm =
        (std::isfinite(y1sq) && y1sq > 1e-200) ? std::sqrt(y1sq) : norm2(y.subspan(1));
    if (!std::isfinite(xy1)) xy1 = 0.0;
    const double a = (y[0] - y1norm) * (y[0] + y1norm);
    const double b = 2.0 * (x[0] * y[0] - xy1);
    const double c = std::max(0.0, (x[0] - x1norm) * (x[0] + x1norm));
    if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c)) return 0.0;
    if (a == 0.0) {
        if (b < 0.0) return std::min(amax, -c / b);
        return amax;
    }
    if (c == 0.0) {
        if (a < 0.0 && b > 0.0) return std::min(amax, -b / a);
        return (a >= 0.0 && b >= 0.0) ? amax : 0.0;
    }
    const double d = b * b - 4.0 * a * c;
    if ((a > 0.0 && b > 0.0) || d < 0.0) return amax;
    if (!std::isfinite(d)) return 0.0;
    const double t = b >= 0.0 ? -b - std::sqrt(d) : -b + std::sqrt(d);
    double r1 = (2.0 * c) / t;
    double r2 = t / (2.0 * a);
    if (r1 < 0.0) r1 = kInf;
    if (r2 < 0.0) r2 = kInf;
    return std::min({amax, r1, r2});
}

void soc_mul_W_inner(std::span<double> y, std::span<const double> x, double alpha, double beta,
                     std::span<const double> w, double eta) {
    const std::size_t n = x.size();
    const double* CLARABEL_RESTRICT wp = w.data();
    const double* CLARABEL_RESTRICT xp = x.data();
    double* CLARABEL_RESTRICT yp = y.data();

    const double zeta = simd::dot(w.subspan(1), x.subspan(1));
    const double ae = alpha * eta;
    const double aec = ae * (xp[0] + zeta / (1.0 + wp[0]));
    yp[0] = ae * (wp[0] * xp[0] + zeta) + beta * yp[0];
    if (beta == 0.0) {
        for (std::size_t i = 1; i < n; ++i) yp[i] = ae * xp[i] + aec * wp[i];
    } else if (beta == 1.0) {
        for (std::size_t i = 1; i < n; ++i) yp[i] += ae * xp[i] + aec * wp[i];
    } else {
        for (std::size_t i = 1; i < n; ++i) yp[i] = beta * yp[i] + ae * xp[i] + aec * wp[i];
    }
}

void soc_mul_Winv_inner(std::span<double> y, std::span<const double> x, double alpha, double beta,
                        std::span<const double> w, double eta) {
    const std::size_t n = x.size();
    const double* CLARABEL_RESTRICT wp = w.data();
    const double* CLARABEL_RESTRICT xp = x.data();
    double* CLARABEL_RESTRICT yp = y.data();

    const double zeta = simd::dot(w.subspan(1), x.subspan(1));
    const double ae = alpha / eta;
    const double aec = ae * (-xp[0] + zeta / (1.0 + wp[0]));
    yp[0] = ae * (wp[0] * xp[0] - zeta) + beta * yp[0];
    if (beta == 0.0) {
        for (std::size_t i = 1; i < n; ++i) yp[i] = ae * xp[i] + aec * wp[i];
    } else if (beta == 1.0) {
        for (std::size_t i = 1; i < n; ++i) yp[i] += ae * xp[i] + aec * wp[i];
    } else {
        for (std::size_t i = 1; i < n; ++i) yp[i] = beta * yp[i] + ae * xp[i] + aec * wp[i];
    }
}

void soc_circ_op(std::span<double> x, std::span<const double> y, std::span<const double> z) {
    x[0] = simd::dot(y, z);
    simd::waxpby(y[0], z.subspan(1), z[0], y.subspan(1), x.subspan(1));
}

void soc_inv_circ_op(std::span<double> x, std::span<const double> y, std::span<const double> z) {
    const double p = soc_residual(y);
    const double pinv = 1.0 / p;
    const double v = simd::dot(y.subspan(1), z.subspan(1));
    x[0] = (y[0] * z[0] - v) * pinv;
    const double c1 = pinv * (v / y[0] - z[0]);
    const double c2 = 1.0 / y[0];
    simd::waxpby(c1, y.subspan(1), c2, z.subspan(1), x.subspan(1));
}

}  // namespace

// ---------------------------------------------------------------------------
// ZeroCone
// ---------------------------------------------------------------------------

bool ZeroCone::rectify_equilibration(std::span<double> delta, std::span<const double>) const {
    std::fill(delta.begin(), delta.end(), 1.0);
    return false;
}

std::pair<double, double> ZeroCone::margins(std::span<double>, PrimalOrDualCone) {
    return {std::numeric_limits<double>::max(), 0.0};
}

void ZeroCone::scaled_unit_shift(std::span<double> z, double, PrimalOrDualCone pd) {
    if (pd == PrimalOrDualCone::PrimalCone) std::fill(z.begin(), z.end(), 0.0);
}

void ZeroCone::warm_shift_to_interior(std::span<double> v, double, PrimalOrDualCone pd) {
    if (pd == PrimalOrDualCone::PrimalCone) std::fill(v.begin(), v.end(), 0.0);
}

void ZeroCone::unit_initialization(std::span<double> z, std::span<double> s) {
    std::fill(z.begin(), z.end(), 0.0);
    std::fill(s.begin(), s.end(), 0.0);
}

bool ZeroCone::update_scaling(std::span<const double>, std::span<const double>, double,
                              ScalingStrategy) {
    return true;
}

void ZeroCone::get_Hs(std::span<double> Hsblock) const {
    std::fill(Hsblock.begin(), Hsblock.end(), 0.0);
}

void ZeroCone::mul_Hs(std::span<double> y, std::span<const double>, std::span<double>) {
    std::fill(y.begin(), y.end(), 0.0);
}

void ZeroCone::affine_ds(std::span<double> ds, std::span<const double>) {
    std::fill(ds.begin(), ds.end(), 0.0);
}

void ZeroCone::combined_ds_shift(std::span<double> shift, std::span<double>, std::span<double>,
                                 double) {
    std::fill(shift.begin(), shift.end(), 0.0);
}

void ZeroCone::ds_from_dz_offset(std::span<double> out, std::span<const double>, std::span<double>,
                                 std::span<const double>) {
    std::fill(out.begin(), out.end(), 0.0);
}

void ZeroCone::step_length(std::span<const double>, std::span<const double>,
                           std::span<const double>, std::span<const double>, const Settings&,
                           double alpha_max, double& alpha_z, double& alpha_s) {
    alpha_z = alpha_max;
    alpha_s = alpha_max;
}

double ZeroCone::compute_barrier(std::span<const double>, std::span<const double>,
                                 std::span<const double>, std::span<const double>, double) {
    return 0.0;
}

// ---------------------------------------------------------------------------
// NonnegativeCone
// ---------------------------------------------------------------------------

NonnegativeCone::NonnegativeCone(std::size_t dim)
    : dim_(dim),
      w_(dim, 0.0),
      lambda_(dim, 0.0),
      scratch_a_(chunk_count(dim), 0.0),
      scratch_b_(chunk_count(dim), 0.0) {}

bool NonnegativeCone::rectify_equilibration(std::span<double> delta,
                                            std::span<const double>) const {
    std::fill(delta.begin(), delta.end(), 1.0);
    return false;
}

std::pair<double, double> NonnegativeCone::margins(std::span<double> z, PrimalOrDualCone) {
    const double* CLARABEL_RESTRICT zp = z.data();
    for_each_chunk(dim_, pool_, [&](std::size_t b, std::size_t e, std::size_t c) {
        double mn = kInf;
        double sp = 0.0;
        for (std::size_t i = b; i < e; ++i) {
            const double v = zp[i];
            mn = v < mn ? v : mn;
            sp += v > 0.0 ? v : 0.0;
        }
        scratch_a_[c] = mn;
        scratch_b_[c] = sp;
    });
    double alpha = kInf;
    double beta = 0.0;
    const std::size_t nc = chunk_count(dim_);
    for (std::size_t c = 0; c < nc; ++c) {
        alpha = std::min(alpha, scratch_a_[c]);
        beta += scratch_b_[c];
    }
    return {alpha, beta};
}

void NonnegativeCone::scaled_unit_shift(std::span<double> z, double alpha, PrimalOrDualCone) {
    for_each_chunk(dim_, pool_, [&](std::size_t b, std::size_t e, std::size_t) {
        simd::add_scalar(z.subspan(b, e - b), alpha);
    });
}

void NonnegativeCone::warm_shift_to_interior(std::span<double> v, double min_margin,
                                             PrimalOrDualCone) {
    double* CLARABEL_RESTRICT vp = v.data();
    for_each_chunk(dim_, pool_, [&](std::size_t b, std::size_t e, std::size_t) {
        for (std::size_t i = b; i < e; ++i) {
            if (!(vp[i] >= min_margin) || !std::isfinite(vp[i])) vp[i] = min_margin;
        }
    });
}

void NonnegativeCone::unit_initialization(std::span<double> z, std::span<double> s) {
    std::fill(z.begin(), z.end(), 1.0);
    std::fill(s.begin(), s.end(), 1.0);
}

void NonnegativeCone::set_identity_scaling() {
    std::fill(w_.begin(), w_.end(), 1.0);
}

bool NonnegativeCone::update_scaling(std::span<const double> s, std::span<const double> z, double,
                                     ScalingStrategy) {
    const double* CLARABEL_RESTRICT sp = s.data();
    const double* CLARABEL_RESTRICT zp = z.data();
    double* CLARABEL_RESTRICT lp = lambda_.data();
    double* CLARABEL_RESTRICT wp = w_.data();
    for_each_chunk(dim_, pool_, [&](std::size_t b, std::size_t e, std::size_t) {
        for (std::size_t i = b; i < e; ++i) {
            const double si = sp[i];
            const double zi = zp[i];
            lp[i] = std::sqrt(si * zi);
            wp[i] = std::sqrt(si / zi);
        }
    });
    return true;
}

void NonnegativeCone::get_Hs(std::span<double> Hsblock) const {
    const double* CLARABEL_RESTRICT wp = w_.data();
    double* CLARABEL_RESTRICT hp = Hsblock.data();
    for_each_chunk(dim_, pool_, [&](std::size_t b, std::size_t e, std::size_t) {
        for (std::size_t i = b; i < e; ++i) hp[i] = wp[i] * wp[i];
    });
}

void NonnegativeCone::mul_Hs(std::span<double> y, std::span<const double> x, std::span<double>) {
    const double* CLARABEL_RESTRICT wp = w_.data();
    const double* CLARABEL_RESTRICT xp = x.data();
    double* CLARABEL_RESTRICT yp = y.data();
    for_each_chunk(dim_, pool_, [&](std::size_t b, std::size_t e, std::size_t) {
        for (std::size_t i = b; i < e; ++i) {
            const double wi = wp[i];
            yp[i] = wi * (wi * xp[i]);
        }
    });
}

void NonnegativeCone::affine_ds(std::span<double> ds, std::span<const double>) {
    const double* CLARABEL_RESTRICT lp = lambda_.data();
    double* CLARABEL_RESTRICT dsp = ds.data();
    for_each_chunk(dim_, pool_, [&](std::size_t b, std::size_t e, std::size_t) {
        for (std::size_t i = b; i < e; ++i) dsp[i] = lp[i] * lp[i];
    });
}

void NonnegativeCone::combined_ds_shift(std::span<double> shift, std::span<double> step_z,
                                        std::span<double> step_s, double sigma_mu) {
    const double* CLARABEL_RESTRICT wp = w_.data();
    double* CLARABEL_RESTRICT shp = shift.data();
    double* CLARABEL_RESTRICT szp = step_z.data();
    double* CLARABEL_RESTRICT ssp = step_s.data();
    for_each_chunk(dim_, pool_, [&](std::size_t b, std::size_t e, std::size_t) {
        for (std::size_t i = b; i < e; ++i) {
            const double wi = wp[i];
            const double dz = wi * szp[i];
            const double ds = ssp[i] / wi;
            szp[i] = dz;
            ssp[i] = ds;
            shp[i] = ds * dz - sigma_mu;
        }
    });
}

void NonnegativeCone::ds_from_dz_offset(std::span<double> out, std::span<const double> ds,
                                        std::span<double>, std::span<const double> z) {
    double* CLARABEL_RESTRICT op = out.data();
    const double* CLARABEL_RESTRICT dsp = ds.data();
    const double* CLARABEL_RESTRICT zp = z.data();
    for_each_chunk(dim_, pool_, [&](std::size_t b, std::size_t e, std::size_t) {
        for (std::size_t i = b; i < e; ++i) op[i] = dsp[i] / zp[i];
    });
}

void NonnegativeCone::step_length(std::span<const double> dz, std::span<const double> ds,
                                  std::span<const double> z, std::span<const double> s,
                                  const Settings&, double alpha_max, double& alpha_z,
                                  double& alpha_s) {
    const double* CLARABEL_RESTRICT dzp = dz.data();
    const double* CLARABEL_RESTRICT dsp = ds.data();
    const double* CLARABEL_RESTRICT zp = z.data();
    const double* CLARABEL_RESTRICT sp = s.data();
    for_each_chunk(dim_, pool_, [&](std::size_t b, std::size_t e, std::size_t c) {
        double az = alpha_max;
        double as = alpha_max;
        for (std::size_t i = b; i < e; ++i) {
            const double dzi = dzp[i];
            const double dsi = dsp[i];
            if (dzi < 0.0) az = std::min(az, -zp[i] / dzi);
            if (dsi < 0.0) as = std::min(as, -sp[i] / dsi);
        }
        scratch_a_[c] = az;
        scratch_b_[c] = as;
    });
    double az = alpha_max;
    double as = alpha_max;
    const std::size_t nc = chunk_count(dim_);
    for (std::size_t c = 0; c < nc; ++c) {
        az = std::min(az, scratch_a_[c]);
        as = std::min(as, scratch_b_[c]);
    }
    alpha_z = az;
    alpha_s = as;
}

double NonnegativeCone::compute_barrier(std::span<const double> z, std::span<const double> s,
                                        std::span<const double> dz, std::span<const double> ds,
                                        double alpha) {
    for_each_chunk(dim_, pool_, [&](std::size_t b, std::size_t e, std::size_t c) {
        double acc = 0.0;
        for (std::size_t i = b; i < e; ++i) {
            const double si = s[i] + alpha * ds[i];
            const double zi = z[i] + alpha * dz[i];
            acc -= logsafe(si * zi);
        }
        scratch_a_[c] = acc;
    });
    double barrier = 0.0;
    const std::size_t nc = chunk_count(dim_);
    for (std::size_t c = 0; c < nc; ++c) barrier += scratch_a_[c];
    return barrier;
}

void NonnegativeCone::mul_W(bool, std::span<double> y, std::span<const double> x, double alpha,
                            double beta) {
    for_each_chunk(dim_, pool_, [&](std::size_t b, std::size_t e, std::size_t) {
        for (std::size_t i = b; i < e; ++i) y[i] = alpha * (x[i] * w_[i]) + beta * y[i];
    });
}

void NonnegativeCone::mul_Winv(bool, std::span<double> y, std::span<const double> x, double alpha,
                               double beta) {
    for_each_chunk(dim_, pool_, [&](std::size_t b, std::size_t e, std::size_t) {
        for (std::size_t i = b; i < e; ++i) y[i] = alpha * (x[i] / w_[i]) + beta * y[i];
    });
}

void NonnegativeCone::circ_op(std::span<double> x, std::span<const double> y,
                              std::span<const double> z) {
    for_each_chunk(dim_, pool_, [&](std::size_t b, std::size_t e, std::size_t) {
        for (std::size_t i = b; i < e; ++i) x[i] = y[i] * z[i];
    });
}

void NonnegativeCone::lambda_inv_circ_op(std::span<double> x, std::span<const double> z) {
    for_each_chunk(dim_, pool_, [&](std::size_t b, std::size_t e, std::size_t) {
        for (std::size_t i = b; i < e; ++i) x[i] = z[i] / lambda_[i];
    });
}

// ---------------------------------------------------------------------------
// SecondOrderCone
// ---------------------------------------------------------------------------

SecondOrderCone::SecondOrderCone(std::size_t dim)
    : dim_(dim), w_(dim, 0.0), lambda_(dim, 0.0), sparse_enabled_(dim > 4) {
    if (sparse_enabled_) {
        u_.assign(dim, 0.0);
        v_.assign(dim, 0.0);
        d_ = 1.0;
    }
}

bool SecondOrderCone::rectify_equilibration(std::span<double> delta,
                                            std::span<const double> e) const {
    detail::scalar_rectify(delta, e);
    return true;
}

std::pair<double, double> SecondOrderCone::margins(std::span<double> z, PrimalOrDualCone) {
    if (dim_ == 0) return {std::numeric_limits<double>::max(), 0.0};
    const double alpha = z[0] - norm2(z.subspan(1));
    return {alpha, std::max(0.0, alpha)};
}

void SecondOrderCone::scaled_unit_shift(std::span<double> z, double alpha, PrimalOrDualCone) {
    if (dim_ == 0) return;
    z[0] += alpha;
}

void SecondOrderCone::warm_shift_to_interior(std::span<double> v, double min_margin,
                                             PrimalOrDualCone) {
    if (dim_ == 0) return;
    for (std::size_t i = 1; i < dim_; ++i) {
        if (!std::isfinite(v[i])) v[i] = 0.0;
    }
    const double x1norm = norm2(v.subspan(1));
    const double margin = v[0] - x1norm;
    const double safe_margin = std::max(min_margin, 1e-11 * (1.0 + x1norm));
    if (!std::isfinite(v[0]) || !(margin >= safe_margin)) v[0] = x1norm + safe_margin;
}

void SecondOrderCone::unit_initialization(std::span<double> z, std::span<double> s) {
    if (dim_ == 0) return;
    std::fill(z.begin(), z.end(), 0.0);
    std::fill(s.begin(), s.end(), 0.0);
    s[0] = 1.0;
    z[0] = 1.0;
}

void SecondOrderCone::set_identity_scaling() {
    if (dim_ == 0) return;
    std::fill(w_.begin(), w_.end(), 0.0);
    w_[0] = 1.0;
    eta_ = 1.0;
    if (sparse_enabled_) {
        d_ = 0.5;
        std::fill(u_.begin(), u_.end(), 0.0);
        u_[0] = kFrac1Sqrt2;
        std::fill(v_.begin(), v_.end(), 0.0);
    }
}

bool SecondOrderCone::update_scaling(std::span<const double> s, std::span<const double> z, double,
                                     ScalingStrategy) {
    if (dim_ == 0) return true;
    const double zscale = sqrt_soc_residual(z);
    const double sscale = sqrt_soc_residual(s);
    if (zscale == 0.0 || sscale == 0.0) return false;
    eta_ = std::sqrt(sscale / zscale);

    const std::size_t n = dim_;
    const double* CLARABEL_RESTRICT sp = s.data();
    const double* CLARABEL_RESTRICT zp = z.data();
    double* CLARABEL_RESTRICT wp = w_.data();
    double* CLARABEL_RESTRICT lp = lambda_.data();

    const double inv_s = 1.0 / sscale;
    const double inv_z = 1.0 / zscale;
    const double s0s = sp[0] * inv_s;
    const double z0z = zp[0] * inv_z;
    wp[0] = s0s + z0z;

    double w1sq_raw = 0.0;
    for (std::size_t i = 1; i < n; ++i) {
        const double wi = sp[i] * inv_s - zp[i] * inv_z;
        wp[i] = wi;
        w1sq_raw += wi * wi;
    }

    const double w1norm = (std::isfinite(w1sq_raw) && w1sq_raw > 1e-200)
                              ? std::sqrt(w1sq_raw)
                              : norm2(std::span<const double>(wp + 1, n - 1));
    const double wres = (wp[0] - w1norm) * (wp[0] + w1norm);
    const double wscale = wres > 0.0 ? std::sqrt(wres) : 0.0;
    if (wscale == 0.0) return false;

    const double inv_w = 1.0 / wscale;
    const double w1norm_scaled = w1norm * inv_w;
    const double w1sq = w1norm_scaled * w1norm_scaled;
    wp[0] = std::sqrt(1.0 + w1sq);

    const double gamma = 0.5 * wscale;
    const double sqrt_sz = std::sqrt(sscale * zscale);
    lp[0] = gamma * sqrt_sz;
    const double inv_denom = sqrt_sz / (s0s + z0z + 2.0 * gamma);
    const double cs = (gamma + z0z) * inv_s * inv_denom;
    const double cz = (gamma + s0s) * inv_z * inv_denom;

    if (sparse_enabled_) {
        const double alpha = 2.0 * wp[0];
        const double wsq = wp[0] * wp[0] + w1sq;
        const double wsqinv = 1.0 / wsq;
        d_ = 0.5 * wsqinv;
        const double u0 = std::sqrt(wsq - d_);
        const double u1 = alpha / u0;
        const double v1 = std::sqrt(2.0 * (2.0 + wsqinv) / (2.0 * wsq - wsqinv));
        double* CLARABEL_RESTRICT up = u_.data();
        double* CLARABEL_RESTRICT vp = v_.data();
        up[0] = u0;
        vp[0] = 0.0;
        for (std::size_t i = 1; i < n; ++i) {
            const double wi = wp[i] * inv_w;
            wp[i] = wi;
            up[i] = wi * u1;
            vp[i] = wi * v1;
            lp[i] = cs * sp[i] + cz * zp[i];
        }
    } else {
        for (std::size_t i = 1; i < n; ++i) {
            wp[i] *= inv_w;
            lp[i] = cs * sp[i] + cz * zp[i];
        }
    }
    return true;
}

void SecondOrderCone::get_Hs(std::span<double> Hsblock) const {
    if (sparse_enabled_) {
        std::fill(Hsblock.begin(), Hsblock.end(), eta_ * eta_);
        Hsblock[0] *= d_;
        return;
    }
    const double eta2 = eta_ * eta_;
    Hsblock[0] = eta2 * (kSqrt2 * w_[0] - 1.0) * (kSqrt2 * w_[0] + 1.0);
    std::size_t hidx = 1;
    for (std::size_t col = 1; col < dim_; ++col) {
        const double wcol2 = (2.0 * eta2) * w_[col];
        for (std::size_t row = 0; row <= col; ++row) {
            Hsblock[hidx++] = w_[row] * wcol2;
        }
        Hsblock[hidx - 1] += eta2;
    }
}

void SecondOrderCone::mul_Hs(std::span<double> y, std::span<const double> x, std::span<double>) {
    const std::size_t n = dim_;
    const double* CLARABEL_RESTRICT wp = w_.data();
    const double* CLARABEL_RESTRICT xp = x.data();
    double* CLARABEL_RESTRICT yp = y.data();
    const double c = 2.0 * simd::dot(std::span<const double>(wp, n), x);
    const double eta2 = eta_ * eta_;
    const double ceta2 = c * eta2;
    yp[0] = eta2 * (-xp[0]) + ceta2 * wp[0];
    for (std::size_t i = 1; i < n; ++i) yp[i] = eta2 * xp[i] + ceta2 * wp[i];
}

void SecondOrderCone::affine_ds(std::span<double> ds, std::span<const double>) {
    soc_circ_op(ds, std::span<const double>(lambda_.data(), dim_),
                std::span<const double>(lambda_.data(), dim_));
}

void SecondOrderCone::combined_ds_shift(std::span<double> shift, std::span<double> step_z,
                                        std::span<double> step_s, double sigma_mu) {
    detail::combined_ds_shift_symmetric(*this, shift, step_z, step_s, sigma_mu);
}

void SecondOrderCone::ds_from_dz_offset(std::span<double> out, std::span<const double> ds,
                                        std::span<double>, std::span<const double> z) {
    const std::size_t n = dim_;
    const double resz = soc_residual(z);
    const double* CLARABEL_RESTRICT lp = lambda_.data();
    const double* CLARABEL_RESTRICT wp = w_.data();
    const double* CLARABEL_RESTRICT dsp = ds.data();
    const double* CLARABEL_RESTRICT zp = z.data();
    double* CLARABEL_RESTRICT op = out.data();

    double lambda1ds1 = 0.0;
    double w1ds1 = 0.0;
    for (std::size_t i = 1; i < n; ++i) {
        const double dsi = dsp[i];
        lambda1ds1 += lp[i] * dsi;
        w1ds1 += wp[i] * dsi;
    }

    const double inv_lam0 = 1.0 / lp[0];
    const double c_over_resz = (lp[0] * dsp[0] - lambda1ds1) / resz;
    const double cw = w1ds1 / (1.0 + wp[0]);
    const double eta_inv_lam0 = eta_ * inv_lam0;
    const double z_scale = c_over_resz * inv_lam0;
    const double cw_eta_inv_lam0 = cw * eta_inv_lam0;

    op[0] = z_scale * zp[0] + eta_inv_lam0 * w1ds1;
    for (std::size_t i = 1; i < n; ++i) {
        op[i] = eta_inv_lam0 * dsp[i] + cw_eta_inv_lam0 * wp[i] - z_scale * zp[i];
    }
}

void SecondOrderCone::step_length(std::span<const double> dz, std::span<const double> ds,
                                  std::span<const double> z, std::span<const double> s,
                                  const Settings&, double alpha_max, double& alpha_z,
                                  double& alpha_s) {
    if (dim_ == 0) {
        alpha_z = alpha_max;
        alpha_s = alpha_max;
        return;
    }
    alpha_z = step_length_soc_component(z, dz, alpha_max);
    alpha_s = step_length_soc_component(s, ds, alpha_max);
}

double SecondOrderCone::compute_barrier(std::span<const double> z, std::span<const double> s,
                                        std::span<const double> dz, std::span<const double> ds,
                                        double alpha) {
    if (dim_ == 0) return 0.0;
    const double res_s = soc_residual_shifted(s, ds, alpha);
    const double res_z = soc_residual_shifted(z, dz, alpha);
    if (res_s > 0.0 && res_z > 0.0) return -0.5 * logsafe(res_s * res_z);
    return kInf;
}

void SecondOrderCone::mul_W(bool, std::span<double> y, std::span<const double> x, double alpha,
                            double beta) {
    soc_mul_W_inner(y, x, alpha, beta, std::span<const double>(w_.data(), dim_), eta_);
}

void SecondOrderCone::mul_Winv(bool, std::span<double> y, std::span<const double> x, double alpha,
                               double beta) {
    soc_mul_Winv_inner(y, x, alpha, beta, std::span<const double>(w_.data(), dim_), eta_);
}

void SecondOrderCone::circ_op(std::span<double> x, std::span<const double> y,
                              std::span<const double> z) {
    soc_circ_op(x, y, z);
}

void SecondOrderCone::lambda_inv_circ_op(std::span<double> x, std::span<const double> z) {
    soc_inv_circ_op(x, std::span<const double>(lambda_.data(), dim_), z);
}

// ---------------------------------------------------------------------------
// Cone collapsing and the composite cone
// ---------------------------------------------------------------------------

std::vector<ConeSpec> collapse_cones(std::span<const ConeSpec> specs) {
    std::vector<ConeSpec> out;
    out.reserve(specs.size());
    std::size_t i = 0;
    const std::size_t n = specs.size();
    auto collapsible = [](const ConeSpec& c) {
        return c.type == ConeType::Nonnegative || (c.type == ConeType::SecondOrder && c.dim == 1) ||
               (c.type == ConeType::PsdTriangle && c.dim == 1);
    };
    while (i < n) {
        const ConeSpec& c = specs[i];
        const std::size_t cnum = c.checked_numel().value_or(0);
        if (cnum == 0) {
            ++i;
            continue;
        }
        if (collapsible(c)) {
            std::size_t total = cnum;
            ++i;
            while (i < n) {
                const ConeSpec& nxt = specs[i];
                const std::size_t nnum = nxt.checked_numel().value_or(0);
                if (nnum == 0) {
                    ++i;
                    continue;
                }
                if (!collapsible(nxt)) break;
                assert(nnum <= std::numeric_limits<std::size_t>::max() - total);
                total += nnum;
                ++i;
            }
            out.push_back(ConeSpec::nonnegative(total));
        } else {
            out.push_back(c);
            ++i;
        }
    }
    return out;
}

CompositeCone::CompositeCone(std::span<const ConeSpec> specs) {
    cones_.reserve(specs.size());
    for (const ConeSpec& spec : specs) {
        switch (spec.type) {
            case ConeType::Zero:
                cones_.emplace_back(ZeroCone(spec.dim));
                break;
            case ConeType::Nonnegative:
                cones_.emplace_back(NonnegativeCone(spec.dim));
                break;
            case ConeType::SecondOrder:
                cones_.emplace_back(SecondOrderCone(spec.dim));
                break;
            case ConeType::Exponential:
                cones_.emplace_back(ExponentialCone());
                break;
            case ConeType::Power:
                cones_.emplace_back(PowerCone(spec.alpha));
                break;
            case ConeType::GenPower:
                cones_.emplace_back(GenPowerCone(spec.alphas, spec.dim2));
                break;
            case ConeType::PsdTriangle:
                cones_.emplace_back(PsdTriangleCone(spec.dim));
                break;
        }
    }
    ranges_.reserve(cones_.size());
    block_offsets_.reserve(cones_.size());
    block_sizes_.reserve(cones_.size());
    for (const auto& cone : cones_) {
        std::visit(
            [&](const auto& c) {
                const std::size_t nv = c.numel();
                ranges_.push_back({.start = numel_, .stop = numel_ + nv});
                numel_ += nv;
                degree_ += c.degree();
                is_symmetric_ = is_symmetric_ && c.is_symmetric();
                has_symmetric_ = has_symmetric_ || c.is_symmetric();
                allows_pd_scaling_ = allows_pd_scaling_ && c.allows_primal_dual_scaling();
                using CT = std::decay_t<std::decay_t<decltype(c)>>;
                std::size_t weight = 0;
                std::size_t mweight = 0;
                std::size_t sweight = 0;
                if constexpr (std::is_same_v<CT, NonnegativeCone>) {
                    weight = c.numel();
                    mweight = c.numel();
                    sweight = c.numel();
                } else if constexpr (std::is_same_v<CT, SecondOrderCone>) {
                    weight = c.numel();
                    mweight = c.numel();
                    sweight = c.numel();
                } else if constexpr (std::is_same_v<CT, ExponentialCone>) {
                    weight = 200;
                    sweight = 200;
                } else if constexpr (std::is_same_v<CT, PowerCone>) {
                    weight = 300;
                    sweight = 300;
                } else if constexpr (std::is_same_v<CT, GenPowerCone>) {
                    weight = 50 * c.numel();
                    mweight = 4 * c.numel();
                    sweight = 50 * c.numel();
                } else if constexpr (std::is_same_v<CT, PsdTriangleCone>) {
                    const std::size_t n = c.degree();
                    weight = 10 * n * n * n;
                    mweight = 4 * n * n * n;
                    sweight = 2 * n * n * n;
                }
                work_weight_ += weight;
                mul_weight_ += mweight;
                step_weight_ += sweight;
                block_offsets_.push_back(0);
                const std::size_t bsz = c.Hs_is_diagonal() ? nv : dense::triangular_number(nv);
                block_sizes_.push_back(bsz);
            },
            cone);
    }
    std::size_t off = 0;
    for (std::size_t i = 0; i < cones_.size(); ++i) {
        block_offsets_[i] = off;
        off += block_sizes_[i];
    }
    if (!cones_.empty()) {
        const std::size_t idx0 = cones_[0].index();
        bool same = true;
        for (std::size_t i = 1; i < cones_.size(); ++i) {
            if (cones_[i].index() != idx0) {
                same = false;
                break;
            }
        }
        uniform_idx_ = same ? static_cast<int>(idx0) : -1;
        if (uniform_idx_ == 3) {
            exp_batch_ = std::make_unique<ExpConeBatch>(cones_.size());
        }
    }
    scratch_a_.assign(cones_.size() == 0 ? 1 : cones_.size(), 0.0);
    scratch_b_.assign(cones_.size() == 0 ? 1 : cones_.size(), 0.0);
}

void CompositeCone::set_thread_pool(ThreadPool* pool) {
    pool_ = pool;
    for (auto& cone : cones_) {
        std::visit([&](auto& c) { c.set_thread_pool(pool); }, cone);
    }
}

bool CompositeCone::use_pool() const {
    return pool_ != nullptr && pool_->size() > 1 && cones_.size() > 1 && work_weight_ >= 50000;
}

bool CompositeCone::use_pool_copy() const {
    return use_pool() && numel_ >= 32768;
}

bool CompositeCone::use_pool_mul() const {
    return use_pool() && (mul_weight_ >= 200000 || numel_ >= 32768);
}

bool CompositeCone::use_pool_step() const {
    return use_pool() && (step_weight_ >= 50000 || numel_ >= 32768);
}

std::size_t CompositeCone::block_grain() const {
    if (exp_batch_) {
        return 16;
    }
    return std::max<std::size_t>(1, cones_.size() / 16);
}

namespace {

template <class BlockFn>
void dispatch_blocks(ThreadPool* pool, bool parallel, std::size_t ncones, std::size_t grain,
                     int uniform_idx, std::vector<Cone>& cones, BlockFn&& fn) {
    auto run_range = [&](std::size_t b, std::size_t e) {
        switch (uniform_idx) {
            case 0:
                for (std::size_t i = b; i < e; ++i) fn(i, std::get<ZeroCone>(cones[i]));
                break;
            case 1:
                for (std::size_t i = b; i < e; ++i) fn(i, std::get<NonnegativeCone>(cones[i]));
                break;
            case 2:
                for (std::size_t i = b; i < e; ++i) fn(i, std::get<SecondOrderCone>(cones[i]));
                break;
            case 3:
                for (std::size_t i = b; i < e; ++i) fn(i, std::get<ExponentialCone>(cones[i]));
                break;
            case 4:
                for (std::size_t i = b; i < e; ++i) fn(i, std::get<PowerCone>(cones[i]));
                break;
            case 5:
                for (std::size_t i = b; i < e; ++i) fn(i, std::get<GenPowerCone>(cones[i]));
                break;
            case 6:
                for (std::size_t i = b; i < e; ++i) fn(i, std::get<PsdTriangleCone>(cones[i]));
                break;
            default:
                for (std::size_t i = b; i < e; ++i) {
                    std::visit([&](auto& c) { fn(i, c); }, cones[i]);
                }
                break;
        }
    };
    if (parallel) {
        pool->parallel_for_dynamic(ncones, grain, run_range);
    } else {
        run_range(0, ncones);
    }
}

template <class BlockFn>
void dispatch_blocks_const(ThreadPool* pool, bool parallel, std::size_t ncones, std::size_t grain,
                           int uniform_idx, const std::vector<Cone>& cones, BlockFn&& fn) {
    auto run_range = [&](std::size_t b, std::size_t e) {
        switch (uniform_idx) {
            case 0:
                for (std::size_t i = b; i < e; ++i) fn(i, std::get<ZeroCone>(cones[i]));
                break;
            case 1:
                for (std::size_t i = b; i < e; ++i) fn(i, std::get<NonnegativeCone>(cones[i]));
                break;
            case 2:
                for (std::size_t i = b; i < e; ++i) fn(i, std::get<SecondOrderCone>(cones[i]));
                break;
            case 3:
                for (std::size_t i = b; i < e; ++i) fn(i, std::get<ExponentialCone>(cones[i]));
                break;
            case 4:
                for (std::size_t i = b; i < e; ++i) fn(i, std::get<PowerCone>(cones[i]));
                break;
            case 5:
                for (std::size_t i = b; i < e; ++i) fn(i, std::get<GenPowerCone>(cones[i]));
                break;
            case 6:
                for (std::size_t i = b; i < e; ++i) fn(i, std::get<PsdTriangleCone>(cones[i]));
                break;
            default:
                for (std::size_t i = b; i < e; ++i) {
                    std::visit([&](const auto& c) { fn(i, c); }, cones[i]);
                }
                break;
        }
    };
    if (parallel) {
        pool->parallel_for_dynamic(ncones, grain, run_range);
    } else {
        run_range(0, ncones);
    }
}

}  // namespace

bool CompositeCone::rectify_equilibration(std::span<double> delta,
                                          std::span<const double> e) const {
    std::atomic<bool> any_changed{false};
    std::fill(delta.begin(), delta.end(), 1.0);
    dispatch_blocks_const(pool_, use_pool(), cones_.size(), block_grain(), uniform_idx_, cones_,
                          [&](std::size_t i, const auto& c) {
                              const auto& r = ranges_[i];
                              const bool ch =
                                  c.rectify_equilibration(delta.subspan(r.start, r.stop - r.start),
                                                          e.subspan(r.start, r.stop - r.start));
                              if (ch) any_changed.store(true, std::memory_order_relaxed);
                          });
    return any_changed.load();
}

std::pair<double, double> CompositeCone::margins(std::span<double> z, PrimalOrDualCone pd) {
    dispatch_blocks(pool_, use_pool(), cones_.size(), block_grain(), uniform_idx_, cones_,
                    [&](std::size_t i, auto& c) {
                        const auto& r = ranges_[i];
                        auto res = c.margins(z.subspan(r.start, r.stop - r.start), pd);
                        scratch_a_[i] = res.first;
                        scratch_b_[i] = res.second;
                    });
    double alpha = std::numeric_limits<double>::max();
    double beta = 0.0;
    for (std::size_t i = 0; i < cones_.size(); ++i) {
        alpha = std::min(alpha, scratch_a_[i]);
        beta += scratch_b_[i];
    }
    return {alpha, beta};
}

void CompositeCone::scaled_unit_shift(std::span<double> z, double alpha, PrimalOrDualCone pd) {
    dispatch_blocks(pool_, use_pool_copy(), cones_.size(), block_grain(), uniform_idx_, cones_,
                    [&](std::size_t i, auto& c) {
                        const auto& r = ranges_[i];
                        c.scaled_unit_shift(z.subspan(r.start, r.stop - r.start), alpha, pd);
                    });
}

void CompositeCone::warm_shift_to_interior(std::span<double> v, double min_margin,
                                           PrimalOrDualCone pd) {
    dispatch_blocks(pool_, use_pool_copy(), cones_.size(), block_grain(), uniform_idx_, cones_,
                    [&](std::size_t i, auto& c) {
                        const auto& r = ranges_[i];
                        c.warm_shift_to_interior(v.subspan(r.start, r.stop - r.start), min_margin,
                                                 pd);
                    });
}

void CompositeCone::unit_initialization(std::span<double> z, std::span<double> s) {
    for (std::size_t i = 0; i < cones_.size(); ++i) {
        auto& r = ranges_[i];
        std::visit(
            [&](auto& c) {
                c.unit_initialization(z.subspan(r.start, r.stop - r.start),
                                      s.subspan(r.start, r.stop - r.start));
            },
            cones_[i]);
    }
}

void CompositeCone::set_identity_scaling() {
    for (auto& cone : cones_) {
        std::visit([](auto& c) { c.set_identity_scaling(); }, cone);
    }
}

bool CompositeCone::update_scaling(std::span<const double> s, std::span<const double> z, double mu,
                                   ScalingStrategy strategy) {
    if (exp_batch_) {
        return exp_batch_->update_scaling(s.data(), z.data(), mu, strategy, pool_, use_pool(),
                                          block_grain());
    }
    std::atomic<bool> ok{true};
    dispatch_blocks(pool_, use_pool(), cones_.size(), block_grain(), uniform_idx_, cones_,
                    [&](std::size_t i, auto& c) {
                        const auto& r = ranges_[i];
                        const bool success =
                            c.update_scaling(s.subspan(r.start, r.stop - r.start),
                                             z.subspan(r.start, r.stop - r.start), mu, strategy);
                        if (!success) ok.store(false, std::memory_order_relaxed);
                    });
    return ok.load();
}

void CompositeCone::get_Hs(std::span<double> Hsblock) const {
    if (exp_batch_) {
        exp_batch_->get_Hs(Hsblock.data(), pool_, use_pool_copy(), block_grain());
        return;
    }
    dispatch_blocks_const(pool_, use_pool_copy(), cones_.size(), block_grain(), uniform_idx_,
                          cones_, [&](std::size_t i, const auto& c) {
                              const auto& r = block_offsets_[i];
                              const std::size_t bsz = block_sizes_[i];
                              c.get_Hs(Hsblock.subspan(r, bsz));
                          });
}

void CompositeCone::mul_Hs(std::span<double> y, std::span<const double> x, std::span<double> work) {
    if (exp_batch_) {
        exp_batch_->mul_Hs(y.data(), x.data(), pool_, use_pool_mul(), block_grain());
        return;
    }
    dispatch_blocks(pool_, use_pool_mul(), cones_.size(), block_grain(), uniform_idx_, cones_,
                    [&](std::size_t i, auto& c) {
                        const auto& r = ranges_[i];
                        const std::size_t len = r.stop - r.start;
                        c.mul_Hs(y.subspan(r.start, len), x.subspan(r.start, len),
                                 work.subspan(r.start, len));
                    });
}

void CompositeCone::affine_ds(std::span<double> ds, std::span<const double> s) {
    if (exp_batch_) {
        if (numel_ > 0) std::memcpy(ds.data(), s.data(), numel_ * sizeof(double));
        return;
    }
    dispatch_blocks(pool_, use_pool_copy(), cones_.size(), block_grain(), uniform_idx_, cones_,
                    [&](std::size_t i, auto& c) {
                        const auto& r = ranges_[i];
                        const std::size_t len = r.stop - r.start;
                        c.affine_ds(ds.subspan(r.start, len), s.subspan(r.start, len));
                    });
}

void CompositeCone::combined_ds_shift(std::span<double> shift, std::span<double> step_z,
                                      std::span<double> step_s, double sigma_mu) {
    if (exp_batch_) {
        exp_batch_->combined_ds_shift(shift.data(), step_z.data(), step_s.data(), sigma_mu, pool_,
                                      use_pool_step(), block_grain());
        return;
    }
    dispatch_blocks(pool_, use_pool_step(), cones_.size(), block_grain(), uniform_idx_, cones_,
                    [&](std::size_t i, auto& c) {
                        const auto& r = ranges_[i];
                        const std::size_t len = r.stop - r.start;
                        c.combined_ds_shift(shift.subspan(r.start, len),
                                            step_z.subspan(r.start, len),
                                            step_s.subspan(r.start, len), sigma_mu);
                    });
}

void CompositeCone::ds_from_dz_offset(std::span<double> out, std::span<const double> ds,
                                      std::span<double> work, std::span<const double> z) {
    if (exp_batch_) {
        if (numel_ > 0) std::memcpy(out.data(), ds.data(), numel_ * sizeof(double));
        return;
    }
    dispatch_blocks(pool_, use_pool_mul(), cones_.size(), block_grain(), uniform_idx_, cones_,
                    [&](std::size_t i, auto& c) {
                        const auto& r = ranges_[i];
                        const std::size_t len = r.stop - r.start;
                        c.ds_from_dz_offset(out.subspan(r.start, len), ds.subspan(r.start, len),
                                            work.subspan(r.start, len), z.subspan(r.start, len));
                    });
}

void CompositeCone::step_length(std::span<const double> dz, std::span<const double> ds,
                                std::span<const double> z, std::span<const double> s,
                                const Settings& settings, double alpha_max, double& alpha_z,
                                double& alpha_s) {
    if (exp_batch_) {
        exp_batch_->step_length(dz.data(), ds.data(), z.data(), s.data(), settings, alpha_max,
                                scratch_a_.data(), pool_, use_pool_step(), block_grain(), alpha_z,
                                alpha_s);
        return;
    }

    double alpha = alpha_max;

    // Mirror Clarabel.rs ordering: symmetric cones first, apply asymmetric safety
    // ceiling, then pass the reduced step length to nonsymmetric cones.
    if (use_pool_step()) {
        if (has_symmetric_) {
            dispatch_blocks(pool_, true, cones_.size(), block_grain(), uniform_idx_, cones_,
                            [&](std::size_t i, auto& c) {
                                if (!c.is_symmetric()) {
                                    scratch_a_[i] = alpha_max;
                                    return;
                                }
                                const auto& r = ranges_[i];
                                const std::size_t len = r.stop - r.start;
                                double az = alpha_max;
                                double as = alpha_max;
                                c.step_length(dz.subspan(r.start, len), ds.subspan(r.start, len),
                                              z.subspan(r.start, len), s.subspan(r.start, len),
                                              settings, alpha_max, az, as);
                                scratch_a_[i] = std::min(az, as);
                            });
            for (std::size_t i = 0; i < cones_.size(); ++i) alpha = std::min(alpha, scratch_a_[i]);
        }
        if (!is_symmetric_) {
            alpha = std::min(alpha, 1.0 - std::sqrt(kEps));
            const double alpha_asym = alpha;
            dispatch_blocks(pool_, true, cones_.size(), block_grain(), uniform_idx_, cones_,
                            [&](std::size_t i, auto& c) {
                                if (c.is_symmetric()) {
                                    scratch_a_[i] = alpha_asym;
                                    return;
                                }
                                const auto& r = ranges_[i];
                                const std::size_t len = r.stop - r.start;
                                double az = alpha_asym;
                                double as = alpha_asym;
                                c.step_length(dz.subspan(r.start, len), ds.subspan(r.start, len),
                                              z.subspan(r.start, len), s.subspan(r.start, len),
                                              settings, alpha_asym, az, as);
                                scratch_a_[i] = std::min(az, as);
                            });
            for (std::size_t i = 0; i < cones_.size(); ++i) alpha = std::min(alpha, scratch_a_[i]);
        }
    } else {
        auto run_phase = [&](bool sym_target) {
            for (std::size_t i = 0; i < cones_.size(); ++i) {
                std::visit(
                    [&](auto& c) {
                        if (c.is_symmetric() != sym_target) return;
                        const auto& r = ranges_[i];
                        const std::size_t len = r.stop - r.start;
                        double az = alpha;
                        double as = alpha;
                        c.step_length(dz.subspan(r.start, len), ds.subspan(r.start, len),
                                      z.subspan(r.start, len), s.subspan(r.start, len), settings,
                                      alpha, az, as);
                        alpha = std::min({alpha, az, as});
                    },
                    cones_[i]);
            }
        };
        run_phase(true);
        if (!is_symmetric_) {
            alpha = std::min(alpha, 1.0 - std::sqrt(kEps));
            run_phase(false);
        }
    }

    alpha_z = alpha;
    alpha_s = alpha;
}

double CompositeCone::compute_barrier(std::span<const double> z, std::span<const double> s,
                                      std::span<const double> dz, std::span<const double> ds,
                                      double alpha) {
    if (exp_batch_) {
        return exp_batch_->compute_barrier(z.data(), s.data(), dz.data(), ds.data(), alpha,
                                           scratch_a_.data(), pool_, use_pool(), block_grain());
    }
    dispatch_blocks(pool_, use_pool(), cones_.size(), block_grain(), uniform_idx_, cones_,
                    [&](std::size_t i, auto& c) {
                        const auto& r = ranges_[i];
                        const std::size_t len = r.stop - r.start;
                        scratch_a_[i] = c.compute_barrier(
                            z.subspan(r.start, len), s.subspan(r.start, len),
                            dz.subspan(r.start, len), ds.subspan(r.start, len), alpha);
                    });
    double barrier = 0.0;
    for (std::size_t i = 0; i < cones_.size(); ++i) barrier += scratch_a_[i];
    return barrier;
}

}  // namespace clarabel
