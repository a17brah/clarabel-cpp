#include <algorithm>
#include <cmath>
#include <limits>

#include "algebra/scalar.hpp"
#include "solver/internal.hpp"

namespace clarabel {

Variables::Variables(std::size_t n, std::size_t m) : x(n, 0.0), s(m, 0.0), z(m, 0.0) {}

double Variables::calc_mu(const Residuals& residuals, const CompositeCone& cones) const {
    const auto denom = static_cast<double>(cones.degree() + 1);
    return (residuals.dot_sz + tau * kappa) / denom;
}

void Variables::affine_step_rhs(const Residuals& residuals, const Variables& variables,
                                CompositeCone& cones) {
    std::copy(residuals.rx.begin(), residuals.rx.end(), x.begin());
    std::copy(residuals.rz.begin(), residuals.rz.end(), z.begin());
    cones.affine_ds(s, variables.s);
    tau = residuals.rtau;
    kappa = variables.tau * variables.kappa;
}

void Variables::combined_step_rhs(const Residuals& residuals, const Variables& variables,
                                  CompositeCone& cones, Variables& step, double sigma, double mu,
                                  double m) {
    const double dot_sigma_mu = sigma * mu;
    simd::axpby(1.0 - sigma, residuals.rx, 0.0, x);
    tau = (1.0 - sigma) * residuals.rtau;
    kappa = -dot_sigma_mu + m * step.tau * step.kappa + variables.tau * variables.kappa;
    if (m != 1.0) simd::scale(step.z, m);
    cones.combined_ds_shift(z, step.z, step.s, dot_sigma_mu);
    simd::axpby(1.0, z, 1.0, s);
    simd::axpby(1.0 - sigma, residuals.rz, 0.0, z);
}

double Variables::calc_step_length(const Variables& step, CompositeCone& cones,
                                   const Settings& settings, StepDirection direction) {
    const double alpha_tau = step.tau < 0.0 ? -tau / step.tau : std::numeric_limits<double>::max();
    const double alpha_kappa =
        step.kappa < 0.0 ? -kappa / step.kappa : std::numeric_limits<double>::max();
    double alpha = std::min({alpha_tau, alpha_kappa, 1.0});
    if (!std::isfinite(alpha) || !std::isfinite(step.tau) || !std::isfinite(step.kappa)) {
        return 0.0;
    }
    double az = alpha;
    double as = alpha;
    cones.step_length(step.z, step.s, z, s, settings, alpha, az, as);
    if (!std::isfinite(az) || !std::isfinite(as)) return 0.0;
    alpha = std::min(az, as);
    if (direction == StepDirection::Combined) alpha *= settings.max_step_fraction;
    return std::isfinite(alpha) ? alpha : 0.0;
}

void Variables::add_step(const Variables& step, double alpha) {
    simd::axpby(alpha, step.x, 1.0, x);
    simd::axpby(alpha, step.s, 1.0, s);
    simd::axpby(alpha, step.z, 1.0, z);
    tau += alpha * step.tau;
    kappa += alpha * step.kappa;
}

namespace {

void shift_to_cone_interior(std::span<double> v, CompositeCone& cones, PrimalOrDualCone pd) {
    const auto [min_margin, pos_margin] = cones.margins(v, pd);
    double target = 1.0;
    if (cones.degree() > 0) {
        target = std::max(1.0, (pos_margin * 0.1) / static_cast<double>(cones.degree()));
    }
    if (min_margin <= 0.0) {
        cones.scaled_unit_shift(v, -min_margin, pd);
        cones.scaled_unit_shift(v, target, pd);
    } else if (min_margin < target) {
        cones.scaled_unit_shift(v, target - min_margin, pd);
    } else {
        cones.scaled_unit_shift(v, 0.0, pd);
    }
}

}  // namespace

void Variables::symmetric_initialization(CompositeCone& cones) {
    shift_to_cone_interior(s, cones, PrimalOrDualCone::PrimalCone);
    shift_to_cone_interior(z, cones, PrimalOrDualCone::DualCone);
    tau = 1.0;
    kappa = 1.0;
}

void Variables::unit_initialization(CompositeCone& cones) {
    cones.unit_initialization(z, s);
    std::fill(x.begin(), x.end(), 0.0);
    tau = 1.0;
    kappa = 1.0;
}

void Variables::warm_initialization(const ProblemData& data, CompositeCone& cones,
                                    Residuals& residuals, const Settings& settings,
                                    std::span<const double> warm_x, std::span<const double> warm_s,
                                    bool has_s, std::span<const double> warm_z, bool has_z) {
    const EquilibrationData& eq = data.equilibration;
    const std::size_t n = x.size();
    const std::size_t m = s.size();
    for (std::size_t i = 0; i < n; ++i) x[i] = warm_x[i] * eq.dinv[i];

    if (has_s) {
        for (std::size_t j = 0; j < m; ++j) s[j] = warm_s[j] * eq.e[j];
    } else if (m > 0) {
        data.A.gemv(s, x, -1.0, 0.0);
        simd::axpby(1.0, data.b, 1.0, s);
        for (double& sj : s) {
            if (!std::isfinite(sj)) sj = 1.0;
        }
    }

    if (has_z) {
        for (std::size_t j = 0; j < m; ++j) z[j] = (warm_z[j] * eq.einv[j]) * eq.c;
    } else {
        std::fill(z.begin(), z.end(), 0.0);
    }

    tau = 1.0;
    kappa = 1.0;
    residuals.update(*this, data);
    const double err0 = std::max(simd::norm_inf(residuals.rz), simd::norm_inf(residuals.rx));
    const double eff_delta =
        std::isfinite(err0) ? std::clamp(err0 * settings.warm_start_shift_scale, 1e-7, 1e-1) : 1e-2;

    cones.warm_shift_to_interior(s, eff_delta, PrimalOrDualCone::PrimalCone);
    if (has_z) {
        cones.warm_shift_to_interior(z, eff_delta, PrimalOrDualCone::DualCone);
    } else {
        cones.warm_shift_to_interior(z, std::max(eff_delta, 1e-2), PrimalOrDualCone::DualCone);
    }

    const double sz = simd::dot(s, z);
    const auto deg = static_cast<double>(cones.degree());
    if (!std::isfinite(sz)) {
        cones.unit_initialization(z, s);
        kappa = 1.0;
    } else {
        kappa = std::max(1e-12, deg > 0.0 ? sz / deg : eff_delta);
    }
}

void Variables::copy_from(const Variables& src) {
    x = src.x;
    s = src.s;
    z = src.z;
    tau = src.tau;
    kappa = src.kappa;
}

bool Variables::scale_cones(CompositeCone& cones, double mu, ScalingStrategy strategy) {
    return cones.update_scaling(s, z, mu, strategy);
}

double Variables::barrier(const Variables& step, double alpha, CompositeCone& cones) {
    const auto central_coef = static_cast<double>(cones.degree() + 1);
    const double cur_tau = tau + alpha * step.tau;
    const double cur_kappa = kappa + alpha * step.kappa;
    const double sz = simd::dot_shifted(z, s, step.z, step.s, alpha);
    const double mu = (sz + cur_tau * cur_kappa) / central_coef;
    double barrier = central_coef * logsafe(mu) - logsafe(cur_tau) - logsafe(cur_kappa);
    barrier += cones.compute_barrier(z, s, step.z, step.s, alpha);
    return barrier;
}

void Variables::unscale(const ProblemData& data, bool is_infeasible) {
    const double denom = is_infeasible ? kappa : tau;
    if (!(denom > 0.0) || !std::isfinite(denom)) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        std::fill(x.begin(), x.end(), nan);
        std::fill(z.begin(), z.end(), nan);
        std::fill(s.begin(), s.end(), nan);
        return;
    }
    const double scaleinv = 1.0 / denom;
    const EquilibrationData& eq = data.equilibration;
    const double cinv = 1.0 / eq.c;
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = (x[i] * eq.d[i]) * scaleinv;
    for (std::size_t j = 0; j < z.size(); ++j) z[j] = (z[j] * eq.e[j]) * (scaleinv * cinv);
    for (std::size_t j = 0; j < s.size(); ++j) s[j] = (s[j] * eq.einv[j]) * scaleinv;
    tau *= scaleinv;
    kappa *= scaleinv;
}

}  // namespace clarabel
