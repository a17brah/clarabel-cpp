#include "core/cones.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <numbers>
#include <vector>

#include "algebra/scalar.hpp"
#include "algebra/simd_dispatch.hpp"

namespace clarabel {

namespace {

template <class FeasFn>
double backtrack_search(std::span<const double> dq, std::span<const double> q, double alpha_init,
                        double alpha_min, double step, FeasFn&& is_in_cone,
                        std::span<double> work) {
    // NOLINTNEXTLINE(readability-simplify-boolean-expr)
    if (!(alpha_init > 0.0) || !(step > 0.0 && step < 1.0)) {
        return 0.0;
    }
    double alpha = alpha_init;
    for (int k = 0; k < 512; ++k) {
        for (std::size_t i = 0; i < q.size(); ++i) work[i] = q[i] + alpha * dq[i];
        if (is_in_cone(work)) return alpha;
        alpha *= step;
        if (!(alpha >= alpha_min) || alpha == 0.0) break;
    }
    return 0.0;
}

template <class F0, class F1>
double newton_raphson_onesided(double x0, F0&& f0, F1&& f1) {
    double x = x0;
    int iter = 0;
    while (iter < 100) {
        ++iter;
        const double dfdx = f1(x);
        const double dx = -f0(x) / dfdx;
        if (dx < kEps || std::abs(dx / x) < std::sqrt(kEps) || std::abs(dfdx) < kEps) break;
        x += dx;
    }
    return x;
}

inline void normalize3(double a[3]) {
    const double n2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
    if (std::isfinite(n2) && n2 > 1e-200) {
        const double inv = 1.0 / std::sqrt(n2);
        a[0] *= inv;
        a[1] *= inv;
        a[2] *= inv;
        return;
    }
    const double m = std::max({std::abs(a[0]), std::abs(a[1]), std::abs(a[2])});
    if (m == 0.0) return;
    const double inv_m = 1.0 / m;
    const double b0 = a[0] * inv_m;
    const double b1 = a[1] * inv_m;
    const double b2 = a[2] * inv_m;
    const double inv = inv_m / std::sqrt(b0 * b0 + b1 * b1 + b2 * b2);
    a[0] *= inv;
    a[1] *= inv;
    a[2] *= inv;
}

inline bool exp_is_primal_feasible(const double s[3]) noexcept {
    if (std::isfinite(s[0]) && std::isfinite(s[1]) && std::isfinite(s[2]) && s[2] > 0.0 &&
        s[1] > 0.0) {
        const double res = s[1] * logsafe(s[2] / s[1]) - s[0];
        if (res > 0.0) return true;
    }
    return false;
}

inline bool exp_is_dual_feasible(const double z[3]) noexcept {
    if (std::isfinite(z[0]) && std::isfinite(z[1]) && std::isfinite(z[2]) && z[2] > 0.0 &&
        z[0] < 0.0) {
        const double res = z[1] - z[0] - z[0] * logsafe(-z[2] / z[0]);
        if (res > 0.0) return true;
    }
    return false;
}

inline bool dense_sym3_is_finite(const DenseSym3& sym) noexcept {
    for (double v : sym.data) {
        if (!std::isfinite(v)) return false;
    }
    return true;
}

inline bool power_cone_feasible(const double x[3], double alpha, double d0, double d1) {
    // NOLINTNEXTLINE(readability-simplify-boolean-expr)
    if (!(x[0] > 0.0 && x[1] > 0.0) || !std::isfinite(x[0]) || !std::isfinite(x[1]) ||
        !std::isfinite(x[2])) {
        return false;
    }
    const double scale = std::max({x[0], x[1], std::abs(x[2])});
    const double inv = 1.0 / scale;
    const double u0 = (x[0] * inv) * d0;
    const double u1 = (x[1] * inv) * d1;
    const double u2 = x[2] * inv;
    const double phi = std::exp(2.0 * alpha * logsafe(u0) + 2.0 * (1.0 - alpha) * logsafe(u1));
    return phi > u2 * u2;
}

inline bool genpow_cone_feasible(std::span<const double> x, std::span<const double> alpha,
                                 bool dual) {
    const std::size_t dim1 = alpha.size();
    double scale = 0.0;
    for (std::size_t i = 0; i < dim1; ++i) {
        if (!(x[i] > 0.0) || !std::isfinite(x[i])) return false;
        scale = std::max(scale, x[i]);
    }
    for (std::size_t i = dim1; i < x.size(); ++i) {
        if (!std::isfinite(x[i])) return false;
        scale = std::max(scale, std::abs(x[i]));
    }
    const double inv = 1.0 / scale;
    double res = 0.0;
    for (std::size_t i = 0; i < dim1; ++i) {
        const double scaled = x[i] * inv;
        res += 2.0 * alpha[i] * logsafe(dual ? scaled / alpha[i] : scaled);
    }
    double w2 = 0.0;
    for (std::size_t i = dim1; i < x.size(); ++i) {
        const double ui = x[i] * inv;
        w2 += ui * ui;
    }
    return std::exp(res) > w2;
}

template <class GradFn>
void use_primal_dual_scaling_3d(DenseSym3& H_dual, DenseSym3& Hs, const double grad[3],
                                const double s_in[3], const double z_in[3], GradFn&& grad_fn) {
    double zt_local[3];
    grad_fn(s_in, zt_local);
    const double* st = grad;

    constexpr double kInv3 = 1.0 / 3.0;
    const double dot_sz = s_in[0] * z_in[0] + s_in[1] * z_in[1] + s_in[2] * z_in[2];
    const double mu = dot_sz * kInv3;
    const double mu_t = (st[0] * zt_local[0] + st[1] * zt_local[1] + st[2] * zt_local[2]) * kInv3;

    const double ds[3] = {s_in[0] + mu * st[0], s_in[1] + mu * st[1], s_in[2] + mu * st[2]};
    const double dz[3] = {z_in[0] + mu * zt_local[0], z_in[1] + mu * zt_local[1],
                          z_in[2] + mu * zt_local[2]};
    const double dot_dsz = ds[0] * dz[0] + ds[1] * dz[1] + ds[2] * dz[2];
    const double de1 = mu * mu_t - 1.0;
    const double de2 = H_dual.quad_form(zt_local, zt_local) - 3.0 * mu_t * mu_t;

    if (std::abs(de1) > std::sqrt(kEps) && std::abs(de2) > kEps && dot_sz > 0.0 && dot_dsz > 0.0) {
        double tmp[3];
        H_dual.mul(tmp, zt_local);
        tmp[0] = mu_t * st[0] - tmp[0];
        tmp[1] = mu_t * st[1] - tmp[1];
        tmp[2] = mu_t * st[2] - tmp[2];
        const double inv_de2 = 1.0 / de2;
        Hs.copy_from(H_dual);
        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t j = i; j < 3; ++j) {
                Hs(i, j) -= st[i] * st[j] * kInv3 + tmp[i] * tmp[j] * inv_de2;
            }
        }
        const double t = mu * Hs.norm_fro();
        double axis_z[3] = {
            z_in[1] * zt_local[2] - z_in[2] * zt_local[1],
            z_in[2] * zt_local[0] - z_in[0] * zt_local[2],
            z_in[0] * zt_local[1] - z_in[1] * zt_local[0],
        };
        normalize3(axis_z);
        const double inv_sz = 1.0 / dot_sz;
        const double inv_dsz = 1.0 / dot_dsz;
        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t j = i; j < 3; ++j) {
                Hs(i, j) = s_in[i] * s_in[j] * inv_sz + ds[i] * ds[j] * inv_dsz +
                           t * axis_z[i] * axis_z[j];
            }
        }
    } else {
        Hs.scaled_from(mu, H_dual);
    }
}

// ---------------------------------------------------------------------------
// Exponential cone helpers
// ---------------------------------------------------------------------------

double wright_omega(double z) {
    assert(z >= 0.0);
    double w;
    if (z < 1.0 + std::numbers::pi) {
        const double zm1 = z - 1.0;
        double p = zm1;
        w = 1.0 + p * 0.5;
        p *= zm1;
        w += p * (1.0 / 16.0);
        p *= zm1;
        w -= p * (1.0 / 192.0);
        p *= zm1;
        w -= p * (1.0 / 3072.0);
        p *= zm1;
        w += p * (13.0 / 61440.0);
    } else {
        const double logz = logsafe(z);
        const double zinv = 1.0 / z;
        w = z - logz;
        double q = logz * zinv;
        w += q;
        q *= zinv;
        w += q * (logz / 2.0 - 1.0);
        q *= zinv;
        w += q * (logz * logz / 3.0 - logz * 1.5 + 1.0);
    }
    double r = z - w - logsafe(w);
    for (int i = 0; i < 2; ++i) {
        const double wp1 = w + 1.0;
        const double t = wp1 * (wp1 + (r * 2.0) / 3.0);
        w *= 1.0 + (r / wp1) * (t - r * 0.5) / (t - r);
        if (i == 0) {
            const double r4 = r * r * r * r;
            const double wp1_6 = wp1 * wp1 * wp1 * wp1 * wp1 * wp1;
            r = (w * w * 2.0 - w * 8.0 - 1.0) / (wp1_6 * 72.0) * r4;
        }
    }
    return w;
}

double newton_raphson_powcone(double s3, double phi, double alpha) {
    const double x0 =
        -1.0 / s3 + (s3 * 2.0 + std::sqrt((phi * phi) / (s3 * s3) + phi * 3.0)) / (phi - s3 * s3);
    const double t0 = -2.0 * alpha * logsafe(alpha) - 2.0 * (1.0 - alpha) * logsafe(1.0 - alpha);
    auto f0 = [&](double x) {
        const double t1 = x * x;
        const double t2 = (x * 2.0) / s3;
        return 2.0 * alpha * logsafe(2.0 * alpha * t1 + (1.0 + alpha) * t2) +
               2.0 * (1.0 - alpha) * logsafe(2.0 * (1.0 - alpha) * t1 + (2.0 - alpha) * t2) -
               logsafe(phi) - logsafe(t1 + t2) - 2.0 * logsafe(t2) + t0;
    };
    auto f1 = [&](double x) {
        const double t1 = x * x;
        const double t2 = (2.0 * x) / s3;
        return (alpha * alpha * 2.0) / (alpha * x + (1.0 + alpha) / s3) +
               ((1.0 - alpha) * 2.0) * (1.0 - alpha) / ((1.0 - alpha) * x + (2.0 - alpha) / s3) -
               ((x + 1.0 / s3) * 2.0) / (t1 + t2);
    };
    return newton_raphson_onesided(x0, f0, f1);
}

double newton_raphson_genpowcone(double norm_r, std::span<const double> p, double phi,
                                 std::span<const double> alpha, double psi) {
    const double x0 = -1.0 / norm_r +
                      (psi * norm_r + std::sqrt((phi / norm_r / norm_r + psi * psi - 1.0) * phi)) /
                          (phi - norm_r * norm_r);
    auto f0 = [&](double x) {
        double f = -logsafe(2.0 * x / norm_r + x * x);
        for (std::size_t i = 0; i < alpha.size(); ++i) {
            f += 2.0 * alpha[i] *
                 (logsafe(x * norm_r + (1.0 + alpha[i]) / alpha[i]) - logsafe(p[i]));
        }
        return f;
    };
    auto f1 = [&](double x) {
        double f = -(2.0 * x + 2.0 / norm_r) / (x * x + 2.0 * x / norm_r);
        for (const double a : alpha) {
            f += 2.0 * a * norm_r / (norm_r * x + (1.0 + a) / a);
        }
        return f;
    };
    return newton_raphson_onesided(x0, f0, f1);
}

}  // namespace

// ---------------------------------------------------------------------------
// ExponentialCone
// ---------------------------------------------------------------------------

ExponentialCone::ExponentialCone() = default;

bool ExponentialCone::rectify_equilibration(std::span<double> delta,
                                            std::span<const double> e) const {
    detail::scalar_rectify(delta, e);
    return true;
}

std::pair<double, double> ExponentialCone::margins(std::span<double>, PrimalOrDualCone) {
    return {std::numeric_limits<double>::max(), 0.0};
}

namespace {

template <class ConeT, class StrictInteriorFn>
void nonsym_warm_shift_to_interior(ConeT& cone, std::span<double> v, double min_margin,
                                   PrimalOrDualCone pd, StrictInteriorFn&& is_strict) {
    const double margin_cap = std::min(min_margin, 1e-2);
    if (is_strict(v, margin_cap)) return;
    const std::size_t d = v.size();
    double stack_uz[16], stack_us[16], stack_orig[16];
    std::vector<double> heap_u, heap_orig;
    std::span<double> uz, us;
    double* orig = nullptr;
    if (d <= 16) {
        uz = std::span<double>(stack_uz, d);
        us = std::span<double>(stack_us, d);
        orig = stack_orig;
    } else {
        heap_u.resize(2 * d);
        heap_orig.resize(d);
        uz = std::span<double>(heap_u.data(), d);
        us = std::span<double>(heap_u.data() + d, d);
        orig = heap_orig.data();
    }
    cone.unit_initialization(uz, us);
    std::span<const double> u = (pd == PrimalOrDualCone::PrimalCone) ? us : uz;
    std::copy(v.begin(), v.end(), orig);
    for (double beta : {1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.25, 0.5, 1.0}) {
        const double b_eff = beta == 1.0 ? 1.0 : std::max(beta, margin_cap);
        for (std::size_t i = 0; i < d; ++i) v[i] = (1.0 - b_eff) * orig[i] + b_eff * u[i];
        if (b_eff == 1.0 || is_strict(v, margin_cap)) return;
    }
}

}  // namespace

void ExponentialCone::scaled_unit_shift(std::span<double>, double, PrimalOrDualCone) {}

void ExponentialCone::warm_shift_to_interior(std::span<double> v, double min_margin,
                                             PrimalOrDualCone pd) {
    nonsym_warm_shift_to_interior(
        *this, v, min_margin, pd, [pd](std::span<const double> w, double m) {
            if (pd == PrimalOrDualCone::PrimalCone) {
                return w[2] > m && w[1] > m && (w[1] * logsafe(w[2] / w[1]) - w[0]) > m;
            }
            return w[2] > m && w[0] < -m && (w[1] - w[0] - w[0] * logsafe(-w[2] / w[0])) > m;
        });
}

void ExponentialCone::unit_initialization(std::span<double> z, std::span<double> s) {
    s[0] = -1.051383945322714;
    s[1] = 0.556409619469370;
    s[2] = 1.258967884768947;
    z[0] = s[0];
    z[1] = s[1];
    z[2] = s[2];
}

void ExponentialCone::set_identity_scaling() {}

bool ExponentialCone::update_scaling(std::span<const double> s, std::span<const double> z,
                                     double mu, ScalingStrategy strategy) {
    const double zv[3] = {z[0], z[1], z[2]};
    const double sv[3] = {s[0], s[1], s[2]};
    if (!is_primal_feasible(sv) || !is_dual_feasible(zv)) return false;
    update_dual_grad_H(zv);
    update_Hs(sv, zv, mu, strategy);
    if (!dense_sym3_is_finite(Hs_) || !std::isfinite(grad_[0]) || !std::isfinite(grad_[1]) ||
        !std::isfinite(grad_[2])) {
        return false;
    }
    z_[0] = z[0];
    z_[1] = z[1];
    z_[2] = z[2];
    return true;
}

void ExponentialCone::get_Hs(std::span<double> Hsblock) const {
    for (std::size_t i = 0; i < 6; ++i) Hsblock[i] = Hs_.data[i];
}

void ExponentialCone::mul_Hs(std::span<double> y, std::span<const double> x, std::span<double>) {
    const double xv[3] = {x[0], x[1], x[2]};
    double yv[3];
    Hs_.mul(yv, xv);
    y[0] = yv[0];
    y[1] = yv[1];
    y[2] = yv[2];
}

void ExponentialCone::affine_ds(std::span<double> ds, std::span<const double> s) {
    ds[0] = s[0];
    ds[1] = s[1];
    ds[2] = s[2];
}

void ExponentialCone::combined_ds_shift(std::span<double> shift, std::span<double> step_z,
                                        std::span<double> step_s, double sigma_mu) {
    double eta[3] = {0.0, 0.0, 0.0};
    const double dsv[3] = {step_s[0], step_s[1], step_s[2]};
    const double vv[3] = {step_z[0], step_z[1], step_z[2]};
    higher_correction(eta, dsv, vv);
    for (int i = 0; i < 3; ++i) shift[i] = grad_[i] * sigma_mu - eta[i];
}

void ExponentialCone::ds_from_dz_offset(std::span<double> out, std::span<const double> ds,
                                        std::span<double>, std::span<const double>) {
    out[0] = ds[0];
    out[1] = ds[1];
    out[2] = ds[2];
}

void ExponentialCone::step_length(std::span<const double> dz, std::span<const double> ds,
                                  std::span<const double> z, std::span<const double> s,
                                  const Settings& settings, double alpha_max, double& alpha_z,
                                  double& alpha_s) {
    const double step = settings.linesearch_backtrack_step;
    const double alpha_min = settings.min_terminate_step_length;
    if (!(step > 0.0 && step < 1.0)) {  // NOLINT(readability-simplify-boolean-expr)
        alpha_z = 0.0;
        alpha_s = 0.0;
        return;
    }
    const double z0 = z[0], z1 = z[1], z2 = z[2];
    const double dz0 = dz[0], dz1 = dz[1], dz2 = dz[2];
    double az = alpha_max;
    for (int k = 0; k < 512; ++k) {
        const double w0 = z0 + az * dz0;
        const double w2 = z2 + az * dz2;
        if (w2 > 0.0 && w0 < 0.0) {
            const double w1 = z1 + az * dz1;
            if (w1 - w0 - w0 * std::log(-w2 / w0) > 0.0) break;
        }
        az *= step;
        if (!(az >= alpha_min) || az == 0.0) {
            az = 0.0;
            break;
        }
        if (k == 511) az = 0.0;
    }
    alpha_z = az;

    const double s0 = s[0], s1 = s[1], s2 = s[2];
    const double ds0 = ds[0], ds1 = ds[1], ds2 = ds[2];
    double as = alpha_max;
    for (int k = 0; k < 512; ++k) {
        const double w1 = s1 + as * ds1;
        const double w2 = s2 + as * ds2;
        if (w2 > 0.0 && w1 > 0.0) {
            const double w0 = s0 + as * ds0;
            if (w1 * std::log(w2 / w1) - w0 > 0.0) break;
        }
        as *= step;
        if (!(as >= alpha_min) || as == 0.0) {
            as = 0.0;
            break;
        }
        if (k == 511) as = 0.0;
    }
    alpha_s = as;
}

double ExponentialCone::compute_barrier(std::span<const double> z, std::span<const double> s,
                                        std::span<const double> dz, std::span<const double> ds,
                                        double alpha) {
    double cur_z[3];
    double cur_s[3];
    for (int i = 0; i < 3; ++i) {
        cur_z[i] = z[i] + alpha * dz[i];
        cur_s[i] = s[i] + alpha * ds[i];
    }
    if (!is_dual_feasible(cur_z) || !is_primal_feasible(cur_s)) return kInf;
    return barrier_dual(cur_z) + barrier_primal(cur_s);
}

bool ExponentialCone::is_primal_feasible(const double s[3]) const {
    return exp_is_primal_feasible(s);
}

bool ExponentialCone::is_dual_feasible(const double z[3]) const {
    return exp_is_dual_feasible(z);
}

double ExponentialCone::barrier_primal(const double s[3]) const {
    const double omega = wright_omega(1.0 - s[0] / s[1] - logsafe(s[1] / s[2]));
    const double w2 = (omega - 1.0) * (omega - 1.0) / omega;
    return -logsafe(w2) - logsafe(s[1]) * 2.0 - logsafe(s[2]) - 3.0;
}

double ExponentialCone::barrier_dual(const double z[3]) const {
    const double l = logsafe(-z[2] / z[0]);
    return -logsafe(-z[2] * z[0]) - logsafe(z[1] - z[0] - z[0] * l);
}

void ExponentialCone::higher_correction(double eta[3], const double ds[3],
                                        const double v[3]) const {
    double u[3] = {0.0, 0.0, 0.0};
    DenseSym3 cholH;
    if (cholH.cholesky_3x3_explicit_factor(H_dual_)) {
        cholH.cholesky_3x3_explicit_solve(u, ds);
    } else {
        eta[0] = eta[1] = eta[2] = 0.0;
        return;
    }
    const double iz0 = 1.0 / z_[0];
    const double iz2 = 1.0 / z_[2];
    eta[1] = 1.0;
    eta[2] = -z_[0] * iz2;
    eta[0] = -l_dual_;
    const double psi = z_[0] * eta[0] - z_[0] + z_[1];
    const double ipsi = 1.0 / psi;
    const double inv_psi2 = ipsi * ipsi;
    const double dot_psi_u = u[0] * eta[0] + u[1] * eta[1] + u[2] * eta[2];
    const double dot_psi_v = v[0] * eta[0] + v[1] * eta[1] + v[2] * eta[2];
    const double u0z0_m_u2z2 = u[0] * iz0 - u[2] * iz2;
    const double v0z0_m_v2z2 = v[0] * iz0 - v[2] * iz2;
    const double coef = ((u[0] * v0z0_m_v2z2 + u[2] * (z_[0] * v[2] * iz2 - v[0]) * iz2) * psi -
                         2.0 * dot_psi_u * dot_psi_v) *
                        (inv_psi2 * ipsi);
    eta[0] *= coef;
    eta[1] *= coef;
    eta[2] *= coef;
    const double iz0_2 = iz0 * iz0;
    const double iz2_2 = iz2 * iz2;
    eta[0] += (ipsi - 2.0 * iz0) * u[0] * v[0] * iz0_2 - u[2] * v[2] * iz2_2 * ipsi +
              dot_psi_u * inv_psi2 * v0z0_m_v2z2 + dot_psi_v * inv_psi2 * u0z0_m_u2z2;
    eta[2] += 2.0 * (z_[0] * ipsi - 1.0) * u[2] * v[2] * (iz2_2 * iz2) -
              (u[2] * v[0] + u[0] * v[2]) * iz2_2 * ipsi +
              dot_psi_u * inv_psi2 * (z_[0] * v[2] * iz2_2 - v[0] * iz2) +
              dot_psi_v * inv_psi2 * (z_[0] * u[2] * iz2_2 - u[0] * iz2);
    eta[0] *= 0.5;
    eta[1] *= 0.5;
    eta[2] *= 0.5;
}

void ExponentialCone::update_dual_grad_H(const double z[3]) {
    const double iz0 = 1.0 / z[0];
    const double iz2 = 1.0 / z[2];
    const double l = logsafe(-z[2] * iz0);
    l_dual_ = l;
    const double r = -z[0] * l - z[0] + z[1];
    const double ir = 1.0 / r;
    const double ir2 = ir * ir;
    grad_[0] = ir * l - iz0;
    grad_[1] = -ir;
    grad_[2] = (ir * z[0] - 1.0) * iz2;
    H_dual_(0, 0) = (r * r - z[0] * r + l * l * z[0] * z[0]) * (ir2 * iz0 * iz0);
    H_dual_(0, 1) = -l * ir2;
    H_dual_(1, 1) = ir2;
    H_dual_(0, 2) = (z[1] - z[0]) * (ir2 * iz2);
    H_dual_(1, 2) = -z[0] * (ir2 * iz2);
    H_dual_(2, 2) = (r * r - z[0] * r + z[0] * z[0]) * (ir2 * iz2 * iz2);
}

void ExponentialCone::update_Hs(const double s[3], const double z[3], double mu,
                                ScalingStrategy strategy) {
    if (strategy == ScalingStrategy::Dual) {
        use_dual_scaling(mu);
    } else {
        use_primal_dual_scaling(s, z);
    }
}

void ExponentialCone::use_dual_scaling(double mu) {
    Hs_.scaled_from(mu, H_dual_);
}

void ExponentialCone::use_primal_dual_scaling(const double s[3], const double z[3]) {
    use_primal_dual_scaling_3d(H_dual_, Hs_, grad_, s, z,
                               [&](const double sv[3], double g[3]) { gradient_primal(sv, g); });
}

void ExponentialCone::gradient_primal(const double s[3], double g[3]) const {
    const double is1 = 1.0 / s[1];
    const double is2 = 1.0 / s[2];
    const double l12 = logsafe(s[1] * is2);
    const double z_arg = 1.0 - s[0] * is1 - l12;
    const double omega = wright_omega(z_arg);
    const double inv_om1 = 1.0 / (omega - 1.0);
    g[0] = is1 * inv_om1;
    g[1] = g[0] + g[0] * ((z_arg - omega) + l12) - is1;
    g[2] = -omega * is2 * inv_om1;
}

// ---------------------------------------------------------------------------
// PowerCone
// ---------------------------------------------------------------------------

PowerCone::PowerCone(double alpha) : alpha_(alpha) {}

bool PowerCone::rectify_equilibration(std::span<double> delta, std::span<const double> e) const {
    detail::scalar_rectify(delta, e);
    return true;
}

std::pair<double, double> PowerCone::margins(std::span<double>, PrimalOrDualCone) {
    return {std::numeric_limits<double>::max(), 0.0};
}

void PowerCone::scaled_unit_shift(std::span<double>, double, PrimalOrDualCone) {}

void PowerCone::warm_shift_to_interior(std::span<double> v, double min_margin,
                                       PrimalOrDualCone pd) {
    nonsym_warm_shift_to_interior(
        *this, v, min_margin, pd, [this, pd](std::span<const double> w, double m) {
            const double w2 = w[2] * w[2];
            if (!std::isfinite(w2)) return false;
            if (pd == PrimalOrDualCone::PrimalCone) {
                // NOLINTNEXTLINE(readability-simplify-boolean-expr)
                if (!(w[0] > m && w[1] > m)) {
                    return false;
                }
                const double lp =
                    2.0 * alpha_ * logsafe(w[0]) + 2.0 * (1.0 - alpha_) * logsafe(w[1]);
                const double phi = std::exp(lp);
                return phi == kInf || (phi - w2 > m * m);
            }
            // NOLINTNEXTLINE(readability-simplify-boolean-expr)
            if (!(w[0] > m * alpha_ && w[1] > m * (1.0 - alpha_))) {
                return false;
            }
            const double lp = 2.0 * alpha_ * logsafe(w[0] / alpha_) +
                              2.0 * (1.0 - alpha_) * logsafe(w[1] / (1.0 - alpha_));
            const double phi = std::exp(lp);
            return phi == kInf || (phi - w2 > m * m);
        });
}

void PowerCone::unit_initialization(std::span<double> z, std::span<double> s) {
    s[0] = std::sqrt(1.0 + alpha_);
    s[1] = std::sqrt(1.0 + (1.0 - alpha_));
    s[2] = 0.0;
    z[0] = s[0];
    z[1] = s[1];
    z[2] = s[2];
}

void PowerCone::set_identity_scaling() {}

bool PowerCone::update_scaling(std::span<const double> s, std::span<const double> z, double mu,
                               ScalingStrategy strategy) {
    const double zv[3] = {z[0], z[1], z[2]};
    const double sv[3] = {s[0], s[1], s[2]};
    if (!is_primal_feasible(sv) || !is_dual_feasible(zv)) return false;
    update_dual_grad_H(zv);
    update_Hs(sv, zv, mu, strategy);
    z_[0] = z[0];
    z_[1] = z[1];
    z_[2] = z[2];
    return dense_sym3_is_finite(Hs_) && std::isfinite(grad_[0]) && std::isfinite(grad_[1]) &&
           std::isfinite(grad_[2]);
}

void PowerCone::get_Hs(std::span<double> Hsblock) const {
    for (std::size_t i = 0; i < 6; ++i) Hsblock[i] = Hs_.data[i];
}

void PowerCone::mul_Hs(std::span<double> y, std::span<const double> x, std::span<double>) {
    const double xv[3] = {x[0], x[1], x[2]};
    double yv[3];
    Hs_.mul(yv, xv);
    y[0] = yv[0];
    y[1] = yv[1];
    y[2] = yv[2];
}

void PowerCone::affine_ds(std::span<double> ds, std::span<const double> s) {
    ds[0] = s[0];
    ds[1] = s[1];
    ds[2] = s[2];
}

void PowerCone::combined_ds_shift(std::span<double> shift, std::span<double> step_z,
                                  std::span<double> step_s, double sigma_mu) {
    double eta[3] = {0.0, 0.0, 0.0};
    const double dsv[3] = {step_s[0], step_s[1], step_s[2]};
    const double vv[3] = {step_z[0], step_z[1], step_z[2]};
    higher_correction(eta, dsv, vv);
    for (int i = 0; i < 3; ++i) shift[i] = grad_[i] * sigma_mu - eta[i];
}

void PowerCone::ds_from_dz_offset(std::span<double> out, std::span<const double> ds,
                                  std::span<double>, std::span<const double>) {
    out[0] = ds[0];
    out[1] = ds[1];
    out[2] = ds[2];
}

void PowerCone::step_length(std::span<const double> dz, std::span<const double> ds,
                            std::span<const double> z, std::span<const double> s,
                            const Settings& settings, double alpha_max, double& alpha_z,
                            double& alpha_s) {
    const double step = settings.linesearch_backtrack_step;
    const double alpha_min = settings.min_terminate_step_length;
    double work[3] = {0.0, 0.0, 0.0};
    alpha_z = backtrack_search(
        dz, z, alpha_max, alpha_min, step,
        [&](std::span<const double> w) {
            const double a[3] = {w[0], w[1], w[2]};
            return is_dual_feasible(a);
        },
        std::span<double>(work, 3));
    alpha_s = backtrack_search(
        ds, s, alpha_max, alpha_min, step,
        [&](std::span<const double> w) {
            const double a[3] = {w[0], w[1], w[2]};
            return is_primal_feasible(a);
        },
        std::span<double>(work, 3));
}

double PowerCone::compute_barrier(std::span<const double> z, std::span<const double> s,
                                  std::span<const double> dz, std::span<const double> ds,
                                  double alpha) {
    double cur_z[3];
    double cur_s[3];
    for (int i = 0; i < 3; ++i) {
        cur_z[i] = z[i] + alpha * dz[i];
        cur_s[i] = s[i] + alpha * ds[i];
    }
    if (!is_dual_feasible(cur_z) || !is_primal_feasible(cur_s)) return kInf;
    return barrier_dual(cur_z) + barrier_primal(cur_s);
}

bool PowerCone::is_primal_feasible(const double s[3]) const {
    return power_cone_feasible(s, alpha_, 1.0, 1.0);
}

bool PowerCone::is_dual_feasible(const double z[3]) const {
    return power_cone_feasible(z, alpha_, 1.0 / alpha_, 1.0 / (1.0 - alpha_));
}

double PowerCone::barrier_primal(const double s[3]) const {
    double g[3];
    gradient_primal(s, g);
    double out = 0.0;
    out += logsafe(std::pow(-g[0] / alpha_, 2.0 * alpha_) *
                       std::pow(-g[1] / (1.0 - alpha_), 2.0 - alpha_ * 2.0) -
                   g[2] * g[2]);
    out += (1.0 - alpha_) * logsafe(-g[0]);
    out += alpha_ * logsafe(-g[1]) - 3.0;
    return out;
}

double PowerCone::barrier_dual(const double z[3]) const {
    const double arg1 = std::pow(z[0] / alpha_, 2.0 * alpha_) *
                            std::pow(z[1] / (1.0 - alpha_), 2.0 - 2.0 * alpha_) -
                        z[2] * z[2];
    return -logsafe(arg1) - (1.0 - alpha_) * logsafe(z[0]) - alpha_ * logsafe(z[1]);
}

void PowerCone::higher_correction(double eta[3], const double ds[3], const double v[3]) const {
    double u[3] = {0.0, 0.0, 0.0};
    DenseSym3 cholH;
    if (cholH.cholesky_3x3_explicit_factor(H_dual_)) {
        cholH.cholesky_3x3_explicit_solve(u, ds);
    } else {
        eta[0] = eta[1] = eta[2] = 0.0;
        return;
    }
    const double phi = std::pow(z_[0] / alpha_, 2.0 * alpha_) *
                       std::pow(z_[1] / (1.0 - alpha_), 2.0 - 2.0 * alpha_);
    const double psi = phi - z_[2] * z_[2];
    DenseSym3 H_psi;
    eta[0] = 2.0 * alpha_ * phi / z_[0];
    eta[1] = 2.0 * (1.0 - alpha_) * phi / z_[1];
    eta[2] = -2.0 * z_[2];
    H_psi(0, 1) = 4.0 * alpha_ * (1.0 - alpha_) * phi / (z_[0] * z_[1]);
    H_psi(0, 0) = 2.0 * alpha_ * (2.0 * alpha_ - 1.0) * phi / (z_[0] * z_[0]);
    H_psi(0, 2) = 0.0;
    H_psi(1, 1) = 2.0 * (1.0 - alpha_) * (1.0 - 2.0 * alpha_) * phi / (z_[1] * z_[1]);
    H_psi(1, 2) = 0.0;
    H_psi(2, 2) = -2.0;

    const double dot_psi_u = u[0] * eta[0] + u[1] * eta[1] + u[2] * eta[2];
    const double dot_psi_v = v[0] * eta[0] + v[1] * eta[1] + v[2] * eta[2];
    double H_psi_v[3];
    H_psi.mul(H_psi_v, v);
    const double coef = ((u[0] * H_psi_v[0] + u[1] * H_psi_v[1] + u[2] * H_psi_v[2]) * psi -
                         2.0 * dot_psi_u * dot_psi_v) /
                        (psi * psi * psi);
    const double coef2 = 4.0 * alpha_ * (2.0 * alpha_ - 1.0) * (1.0 - alpha_) * phi *
                         (u[0] / z_[0] - u[1] / z_[1]) * (v[0] / z_[0] - v[1] / z_[1]) / psi;
    const double inv_psi2 = 1.0 / (psi * psi);

    eta[0] = coef * eta[0] - 2.0 * (1.0 - alpha_) * u[0] * v[0] / (z_[0] * z_[0] * z_[0]) +
             coef2 / z_[0] + H_psi_v[0] * dot_psi_u * inv_psi2;
    eta[1] = coef * eta[1] - 2.0 * alpha_ * u[1] * v[1] / (z_[1] * z_[1] * z_[1]) - coef2 / z_[1] +
             H_psi_v[1] * dot_psi_u * inv_psi2;
    eta[2] = coef * eta[2] + H_psi_v[2] * dot_psi_u * inv_psi2;

    double H_psi_u[3];
    H_psi.mul(H_psi_u, u);
    for (int i = 0; i < 3; ++i) {
        eta[i] += dot_psi_v * inv_psi2 * H_psi_u[i];
        eta[i] *= 0.5;
    }
}

void PowerCone::update_dual_grad_H(const double z[3]) {
    const double phi =
        std::pow(z[0] / alpha_, 2.0 * alpha_) * std::pow(z[1] / (1.0 - alpha_), 2.0 - 2.0 * alpha_);
    const double psi = phi - z[2] * z[2];
    double gpsi[3];
    gpsi[0] = 2.0 * alpha_ * phi / (z[0] * psi);
    gpsi[1] = 2.0 * (1.0 - alpha_) * phi / (z[1] * psi);
    gpsi[2] = -2.0 * z[2] / psi;
    H_dual_(0, 0) = gpsi[0] * gpsi[0] -
                    2.0 * alpha_ * (2.0 * alpha_ - 1.0) * phi / (z[0] * z[0] * psi) +
                    (1.0 - alpha_) / (z[0] * z[0]);
    H_dual_(0, 1) = gpsi[0] * gpsi[1] - 4.0 * alpha_ * (1.0 - alpha_) * phi / (z[0] * z[1] * psi);
    H_dual_(1, 1) = gpsi[1] * gpsi[1] -
                    2.0 * (1.0 - alpha_) * (1.0 - 2.0 * alpha_) * phi / (z[1] * z[1] * psi) +
                    alpha_ / (z[1] * z[1]);
    H_dual_(0, 2) = gpsi[0] * gpsi[2];
    H_dual_(1, 2) = gpsi[1] * gpsi[2];
    H_dual_(2, 2) = gpsi[2] * gpsi[2] + 2.0 / psi;
    grad_[0] = -2.0 * alpha_ * phi / (z[0] * psi) - (1.0 - alpha_) / z[0];
    grad_[1] = -2.0 * (1.0 - alpha_) * phi / (z[1] * psi) - alpha_ / z[1];
    grad_[2] = 2.0 * z[2] / psi;
}

void PowerCone::update_Hs(const double s[3], const double z[3], double mu,
                          ScalingStrategy strategy) {
    if (strategy == ScalingStrategy::Dual) {
        use_dual_scaling(mu);
    } else {
        use_primal_dual_scaling(s, z);
    }
}

void PowerCone::use_dual_scaling(double mu) {
    Hs_.scaled_from(mu, H_dual_);
}

void PowerCone::use_primal_dual_scaling(const double s[3], const double z[3]) {
    use_primal_dual_scaling_3d(H_dual_, Hs_, grad_, s, z,
                               [&](const double sv[3], double g[3]) { gradient_primal(sv, g); });
}

void PowerCone::gradient_primal(const double s[3], double g[3]) const {
    const double phi = std::pow(s[0], 2.0 * alpha_) * std::pow(s[1], 2.0 - 2.0 * alpha_);
    const double abs_s = std::abs(s[2]);
    if (abs_s > kEps) {
        g[2] = newton_raphson_powcone(abs_s, phi, alpha_);
        if (s[2] < 0.0) g[2] = -g[2];
        g[0] = -(alpha_ * g[2] * s[2] + 1.0 + alpha_) / s[0];
        g[1] = -((1.0 - alpha_) * g[2] * s[2] + 2.0 - alpha_) / s[1];
    } else {
        g[2] = 0.0;
        g[0] = -(1.0 + alpha_) / s[0];
        g[1] = -(2.0 - alpha_) / s[1];
    }
}

// ---------------------------------------------------------------------------
// GenPowerCone
// ---------------------------------------------------------------------------

GenPowerCone::GenPowerCone(std::vector<double> alpha, std::size_t dim2)
    : alpha_(std::move(alpha)), dim1_(alpha_.size()), dim2_(dim2) {
#ifndef NDEBUG
    double sum = 0.0;
    for (double a : alpha_) {
        assert(a > 0.0);
        sum += a;
    }
    assert(std::abs(1.0 - sum) <= 1e-10);
#endif
    const std::size_t dim = dim1_ + dim2_;
    grad_.assign(dim, 0.0);
    z_.assign(dim, 0.0);
    p_.assign(dim, 0.0);
    q_.assign(dim1_, 0.0);
    r_.assign(dim2_, 0.0);
    d1_.assign(dim1_, 0.0);
    work_.assign(dim, 0.0);
    work_pb_.assign(dim, 0.0);
    double sumsq = 0.0;
    for (double a : alpha_) sumsq += a * a;
    psi_ = 1.0 / sumsq;
}

bool GenPowerCone::rectify_equilibration(std::span<double> delta, std::span<const double> e) const {
    detail::scalar_rectify(delta, e);
    return true;
}

std::pair<double, double> GenPowerCone::margins(std::span<double>, PrimalOrDualCone) {
    return {std::numeric_limits<double>::max(), 0.0};
}

void GenPowerCone::scaled_unit_shift(std::span<double>, double, PrimalOrDualCone) {}

void GenPowerCone::warm_shift_to_interior(std::span<double> v, double min_margin,
                                          PrimalOrDualCone pd) {
    nonsym_warm_shift_to_interior(
        *this, v, min_margin, pd, [this, pd](std::span<const double> w, double m) {
            const double w2 = simd::dot(w.subspan(dim1_), w.subspan(dim1_));
            if (!std::isfinite(w2)) return false;
            if (pd == PrimalOrDualCone::PrimalCone) {
                for (std::size_t i = 0; i < dim1_; ++i) {
                    if (!(w[i] > m)) return false;
                }
                double res = 0.0;
                for (std::size_t i = 0; i < dim1_; ++i) res += 2.0 * alpha_[i] * logsafe(w[i]);
                const double phi = std::exp(res);
                return phi == kInf || (phi - w2 > m * m);
            }
            for (std::size_t i = 0; i < dim1_; ++i) {
                if (!(w[i] > m * alpha_[i])) return false;
            }
            double res = 0.0;
            for (std::size_t i = 0; i < dim1_; ++i) {
                res += 2.0 * alpha_[i] * logsafe(w[i] / alpha_[i]);
            }
            const double phi = std::exp(res);
            return phi == kInf || (phi - w2 > m * m);
        });
}

void GenPowerCone::unit_initialization(std::span<double> z, std::span<double> s) {
    for (std::size_t i = 0; i < dim1_; ++i) s[i] = std::sqrt(1.0 + alpha_[i]);
    for (std::size_t i = dim1_; i < dim(); ++i) s[i] = 0.0;
    for (std::size_t i = 0; i < dim(); ++i) z[i] = s[i];
}

void GenPowerCone::set_identity_scaling() {}

bool GenPowerCone::update_scaling(std::span<const double>, std::span<const double> z, double mu,
                                  ScalingStrategy) {
    if (!is_dual_feasible(z)) return false;
    update_dual_grad_H(z);
    if (!std::isfinite(d2_)) return false;
    for (double d : d1_) {
        if (!std::isfinite(d)) return false;
    }
    for (double g : grad_) {
        if (!std::isfinite(g)) return false;
    }
    mu_ = mu;
    std::copy(z.begin(), z.end(), z_.begin());
    return true;
}

void GenPowerCone::get_Hs(std::span<double> Hsblock) const {
    for (std::size_t i = 0; i < dim1_; ++i) Hsblock[i] = mu_ * d1_[i];
    for (std::size_t i = dim1_; i < dim(); ++i) Hsblock[i] = mu_ * d2_;
}

void GenPowerCone::mul_Hs(std::span<double> y, std::span<const double> x, std::span<double>) {
    const double coef_p = simd::dot(p_, x);
    const double coef_q = simd::dot(q_, x.subspan(0, dim1_));
    const double coef_r = simd::dot(r_, x.subspan(dim1_));
    for (std::size_t i = 0; i < dim1_; ++i) y[i] = d1_[i] * x[i] - coef_q * q_[i];
    for (std::size_t i = dim1_; i < dim(); ++i) y[i] = d2_ * x[i] - coef_r * r_[i - dim1_];
    simd::axpby(coef_p, p_, 1.0, y);
    simd::scale(y, mu_);
}

void GenPowerCone::affine_ds(std::span<double> ds, std::span<const double> s) {
    std::copy(s.begin(), s.end(), ds.begin());
}

void GenPowerCone::combined_ds_shift(std::span<double> shift, std::span<double>, std::span<double>,
                                     double sigma_mu) {
    for (std::size_t i = 0; i < dim(); ++i) shift[i] = grad_[i] * sigma_mu;
}

void GenPowerCone::ds_from_dz_offset(std::span<double> out, std::span<const double> ds,
                                     std::span<double>, std::span<const double>) {
    std::copy(ds.begin(), ds.end(), out.begin());
}

void GenPowerCone::step_length(std::span<const double> dz, std::span<const double> ds,
                               std::span<const double> z, std::span<const double> s,
                               const Settings& settings, double alpha_max, double& alpha_z,
                               double& alpha_s) {
    const double step = settings.linesearch_backtrack_step;
    const double alpha_min = settings.min_terminate_step_length;
    alpha_z = backtrack_search(
        dz, z, alpha_max, alpha_min, step,
        [&](std::span<const double> w) { return is_dual_feasible(w); }, work_);
    alpha_s = backtrack_search(
        ds, s, alpha_max, alpha_min, step,
        [&](std::span<const double> w) { return is_primal_feasible(w); }, work_);
}

double GenPowerCone::compute_barrier(std::span<const double> z, std::span<const double> s,
                                     std::span<const double> dz, std::span<const double> ds,
                                     double alpha) {
    for (std::size_t i = 0; i < dim(); ++i) work_[i] = s[i] + alpha * ds[i];
    if (!is_primal_feasible(work_)) return kInf;
    double barrier = barrier_primal(work_);
    for (std::size_t i = 0; i < dim(); ++i) work_[i] = z[i] + alpha * dz[i];
    if (!is_dual_feasible(work_)) return kInf;
    barrier += barrier_dual(work_);
    return barrier;
}

bool GenPowerCone::is_primal_feasible(std::span<const double> s) const {
    return genpow_cone_feasible(s, alpha_, false);
}

bool GenPowerCone::is_dual_feasible(std::span<const double> z) const {
    return genpow_cone_feasible(z, alpha_, true);
}

double GenPowerCone::barrier_primal(std::span<const double> s) {
    gradient_primal(work_pb_, s);
    simd::negate(work_pb_);
    return -barrier_dual(work_pb_) - static_cast<double>(degree());
}

double GenPowerCone::barrier_dual(std::span<const double> z) const {
    double res = 0.0;
    for (std::size_t i = 0; i < dim1_; ++i) res += 2.0 * alpha_[i] * logsafe(z[i] / alpha_[i]);
    const double w2 = simd::dot(z.subspan(dim1_), z.subspan(dim1_));
    res = std::exp(res) - w2;
    double barrier = -logsafe(res);
    for (std::size_t i = 0; i < dim1_; ++i) barrier -= logsafe(z[i]) * (1.0 - alpha_[i]);
    return barrier;
}

void GenPowerCone::update_dual_grad_H(std::span<const double> z) {
    double phi = 1.0;
    for (std::size_t i = 0; i < dim1_; ++i) {
        phi *= std::pow(z[i] / alpha_[i], 2.0 * alpha_[i]);
    }
    const double norm2w = simd::dot(z.subspan(dim1_), z.subspan(dim1_));
    const double zeta = phi - norm2w;
    assert(zeta > 0.0);
    for (std::size_t i = 0; i < dim1_; ++i) {
        const double tau = 2.0 * alpha_[i] / z[i];
        q_[i] = tau;
        grad_[i] = -tau * phi / zeta - (1.0 - alpha_[i]) / z[i];
    }
    for (std::size_t i = dim1_; i < dim(); ++i) grad_[i] = (2.0 / zeta) * z[i];

    const double p0 = std::sqrt(phi * (phi + norm2w) / 2.0);
    const double p1 = -2.0 * phi / p0;
    const double q0 = std::sqrt(zeta * phi / 2.0);
    const double r1 = 2.0 * std::sqrt(zeta / (phi + norm2w));

    for (std::size_t i = 0; i < dim1_; ++i) {
        d1_[i] = q_[i] * phi / (zeta * z[i]) + (1.0 - alpha_[i]) / (z[i] * z[i]);
    }
    d2_ = 2.0 / zeta;

    for (std::size_t i = 0; i < dim1_; ++i) p_[i] = (p0 / zeta) * q_[i];
    for (std::size_t i = dim1_; i < dim(); ++i) p_[i] = (p1 / zeta) * z[i];
    simd::scale(q_, q0 / zeta);
    for (std::size_t i = 0; i < dim2_; ++i) r_[i] = (r1 / zeta) * z[dim1_ + i];
}

void GenPowerCone::gradient_primal(std::span<double> g, std::span<const double> s) const {
    double phi = 1.0;
    for (std::size_t i = 0; i < dim1_; ++i) phi *= std::pow(s[i], 2.0 * alpha_[i]);
    const auto r = s.subspan(dim1_);
    const double norm_r = norm2(r);
    auto gp = g.subspan(0, dim1_);
    auto gr = g.subspan(dim1_);
    if (norm_r > kEps) {
        const double g1 = newton_raphson_genpowcone(norm_r, s.subspan(0, dim1_), phi, alpha_, psi_);
        for (std::size_t i = 0; i < dim2_; ++i) gr[i] = (g1 / norm_r) * r[i];
        for (std::size_t i = 0; i < dim1_; ++i) {
            gp[i] = -(1.0 + alpha_[i] + alpha_[i] * g1 * norm_r) / s[i];
        }
    } else {
        for (std::size_t i = 0; i < dim2_; ++i) gr[i] = 0.0;
        for (std::size_t i = 0; i < dim1_; ++i) gp[i] = -(1.0 + alpha_[i]) / s[i];
    }
}

namespace {

struct ExpBatchScalar {
#define CLARABEL_EXP_ATTR
#define CLARABEL_EXP_AVX2 0
#include "core/cones_exp_kernels.inl"
#undef CLARABEL_EXP_AVX2
#undef CLARABEL_EXP_ATTR
};

#if CLARABEL_HAS_X86_DISPATCH
struct ExpBatchAvx2 {
#define CLARABEL_EXP_ATTR __attribute__((target("avx2,fma")))
#define CLARABEL_EXP_AVX2 1
#include "core/cones_exp_kernels.inl"
#undef CLARABEL_EXP_AVX2
#undef CLARABEL_EXP_ATTR
};
#endif

struct ExpBatchKernelTable {
    void (*update_scaling)(ExpConeBatch&, std::size_t, std::size_t, const double*, const double*,
                           double, ScalingStrategy);
    void (*get_Hs)(const ExpConeBatch&, std::size_t, std::size_t, double*);
    void (*mul_Hs)(const ExpConeBatch&, std::size_t, std::size_t, double*, const double*);
    void (*combined_ds_shift)(const ExpConeBatch&, std::size_t, std::size_t, double*, const double*,
                              const double*, double);
    void (*step_length)(std::size_t, std::size_t, const double*, const double*, const double*,
                        const double*, double, double, double, double*);
    void (*compute_barrier)(std::size_t, std::size_t, const double*, const double*, const double*,
                            const double*, double, double*);
};

constexpr ExpBatchKernelTable make_exp_scalar_table() noexcept {
    return {
        .update_scaling = &ExpBatchScalar::update_scaling_range,
        .get_Hs = &ExpBatchScalar::get_Hs_range,
        .mul_Hs = &ExpBatchScalar::mul_Hs_range,
        .combined_ds_shift = &ExpBatchScalar::combined_ds_shift_range,
        .step_length = &ExpBatchScalar::step_length_range,
        .compute_barrier = &ExpBatchScalar::compute_barrier_range,
    };
}

#if CLARABEL_HAS_X86_DISPATCH
constexpr ExpBatchKernelTable make_exp_avx2_table() noexcept {
    return {
        .update_scaling = &ExpBatchAvx2::update_scaling_range,
        .get_Hs = &ExpBatchAvx2::get_Hs_range,
        .mul_Hs = &ExpBatchAvx2::mul_Hs_range,
        .combined_ds_shift = &ExpBatchAvx2::combined_ds_shift_range,
        .step_length = &ExpBatchAvx2::step_length_range,
        .compute_barrier = &ExpBatchAvx2::compute_barrier_range,
    };
}
#endif

constinit ExpBatchKernelTable g_exp_kernels = make_exp_scalar_table();

#if CLARABEL_HAS_X86_DISPATCH
struct ExpBatchDispatchInit {
    ExpBatchDispatchInit() {
        if (detail::cpu_has_avx2_fma()) g_exp_kernels = make_exp_avx2_table();
    }
};
const ExpBatchDispatchInit g_exp_dispatch_init;
#endif

}  // namespace

ExpConeBatch::ExpConeBatch(std::size_t n)
    : n_(n), stride_((n + 3) & ~std::size_t(3)), storage_(19 * stride_, 0.0) {}

bool ExpConeBatch::update_scaling(const double* s, const double* z, double mu,
                                  ScalingStrategy strategy, ThreadPool* pool, bool parallel,
                                  std::size_t grain) {
    for (std::size_t i = 0; i < n_; ++i) {
        if (!exp_is_primal_feasible(s + 3 * i) || !exp_is_dual_feasible(z + 3 * i)) return false;
    }
    if (parallel) {
        pool->parallel_for(n_, grain, [&](std::size_t b, std::size_t e) {
            g_exp_kernels.update_scaling(*this, b, e, s, z, mu, strategy);
        });
    } else {
        g_exp_kernels.update_scaling(*this, 0, n_, s, z, mu, strategy);
    }
    for (std::size_t f = 6; f < 15; ++f) {
        const double* fp = field(f);
        for (std::size_t i = 0; i < n_; ++i) {
            if (!std::isfinite(fp[i])) return false;
        }
    }
    return true;
}

void ExpConeBatch::get_Hs(double* Hsblock, ThreadPool* pool, bool parallel,
                          std::size_t grain) const {
    if (parallel) {
        pool->parallel_for(n_, grain, [&](std::size_t b, std::size_t e) {
            g_exp_kernels.get_Hs(*this, b, e, Hsblock);
        });
    } else {
        g_exp_kernels.get_Hs(*this, 0, n_, Hsblock);
    }
}

void ExpConeBatch::mul_Hs(double* y, const double* x, ThreadPool* pool, bool parallel,
                          std::size_t grain) const {
    if (parallel) {
        pool->parallel_for(n_, grain, [&](std::size_t b, std::size_t e) {
            g_exp_kernels.mul_Hs(*this, b, e, y, x);
        });
    } else {
        g_exp_kernels.mul_Hs(*this, 0, n_, y, x);
    }
}

void ExpConeBatch::combined_ds_shift(double* shift, const double* step_z, const double* step_s,
                                     double sigma_mu, ThreadPool* pool, bool parallel,
                                     std::size_t grain) const {
    if (parallel) {
        pool->parallel_for(n_, grain, [&](std::size_t b, std::size_t e) {
            g_exp_kernels.combined_ds_shift(*this, b, e, shift, step_z, step_s, sigma_mu);
        });
    } else {
        g_exp_kernels.combined_ds_shift(*this, 0, n_, shift, step_z, step_s, sigma_mu);
    }
}

void ExpConeBatch::step_length(const double* dz, const double* ds, const double* z, const double* s,
                               const Settings& settings, double alpha_max, double* scratch_a,
                               ThreadPool* pool, bool parallel, std::size_t grain, double& alpha_z,
                               double& alpha_s) const {
    const double step = settings.linesearch_backtrack_step;
    const double alpha_min = settings.min_terminate_step_length;
    if (parallel) {
        pool->parallel_for_dynamic(n_, grain, [&](std::size_t b, std::size_t e) {
            g_exp_kernels.step_length(b, e, dz, ds, z, s, step, alpha_min, alpha_max, scratch_a);
        });
    } else {
        g_exp_kernels.step_length(0, n_, dz, ds, z, s, step, alpha_min, alpha_max, scratch_a);
    }
    double alpha = alpha_max;
    for (std::size_t i = 0; i < n_; ++i) alpha = std::min(alpha, scratch_a[i]);
    const double ceil = 1.0 - std::sqrt(kEps);
    alpha = std::min(alpha, ceil);
    alpha_z = alpha;
    alpha_s = alpha;
}

double ExpConeBatch::compute_barrier(const double* z, const double* s, const double* dz,
                                     const double* ds, double alpha, double* scratch_a,
                                     ThreadPool* pool, bool parallel, std::size_t grain) const {
    if (parallel) {
        pool->parallel_for(n_, grain, [&](std::size_t b, std::size_t e) {
            g_exp_kernels.compute_barrier(b, e, z, s, dz, ds, alpha, scratch_a);
        });
    } else {
        g_exp_kernels.compute_barrier(0, n_, z, s, dz, ds, alpha, scratch_a);
    }
    double barrier = 0.0;
    for (std::size_t i = 0; i < n_; ++i) barrier += scratch_a[i];
    return barrier;
}

}  // namespace clarabel
