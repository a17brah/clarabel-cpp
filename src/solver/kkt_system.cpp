#include <algorithm>
#include <cmath>
#include <cstring>

#include "algebra/vecops.hpp"
#include "solver/internal.hpp"

namespace clarabel {

KKTSystem::KKTSystem(const ProblemData& data, const CompositeCone& cones,
                     const Settings& settings) {
    const std::size_t m = data.m;
    const std::size_t n = data.n;
    kktsolver_ = std::make_unique<DirectLDLKKTSolver>(data.P, data.A, cones, m, n, settings);
    x1_.assign(n, 0.0);
    z1_.assign(m, 0.0);
    x2_.assign(n, 0.0);
    z2_.assign(m, 0.0);
    workx_.assign(n, 0.0);
    workz_.assign(m, 0.0);
    work_conic_.assign(m, 0.0);
}

bool KKTSystem::update(const ProblemData& data, const CompositeCone& cones,
                       const Settings& settings) {
    const bool is_success = kktsolver_->update(cones, settings);
    if (!is_success) return is_success;
    return solve_constant_rhs(data, settings);
}

bool KKTSystem::solve(Variables& lhs, const Variables& rhs, const ProblemData& data,
                      const Variables& variables, CompositeCone& cones, StepDirection direction,
                      const Settings& settings) {
    const std::size_t m = data.m;

    if (direction == StepDirection::Affine) {
        if (m > 0) std::memcpy(work_conic_.data(), variables.s.data(), m * sizeof(double));
    } else {
        cones.ds_from_dz_offset(work_conic_, rhs.s, lhs.z, variables.z);
    }
    // workz = work_conic - rhs.z
    simd::waxpby(1.0, work_conic_, -1.0, rhs.z, workz_);

    kktsolver_->setrhs(rhs.x, workz_);
    const bool is_success = kktsolver_->solve(x1_, z1_, settings);
    if (!is_success) return false;

    const double inv_tau = 1.0 / variables.tau;
    double tau_num =
        rhs.tau - rhs.kappa * inv_tau + simd::dot(data.q, x1_) + simd::dot(data.b, z1_);
    double tau_den = variables.kappa * inv_tau + const_tau_den_;
    if (data.P.nnz() > 0) {
        simd::waxpby(inv_tau, variables.x, 0.0, variables.x, workx_);
        tau_num += 2.0 * data.P.quad_form(workx_, x1_);
        simd::axpby(-1.0, x2_, 1.0, workx_);
        tau_den += data.P.quad_form(workx_, workx_);
    }

    if (!(tau_den > 0.0) || !std::isfinite(tau_den) || !std::isfinite(tau_num)) return false;
    lhs.tau = tau_num / tau_den;
    simd::waxpby(1.0, x1_, lhs.tau, x2_, lhs.x);
    simd::waxpby(1.0, z1_, lhs.tau, z2_, lhs.z);

    // Solve for ds = -(Hs * dz + work_conic).
    cones.mul_Hs(lhs.s, lhs.z, workz_);
    simd::axpby(-1.0, work_conic_, -1.0, lhs.s);

    // Solve for dkappa.
    lhs.kappa = -(rhs.kappa + variables.kappa * lhs.tau) * inv_tau;
    return is_success;
}

bool KKTSystem::solve_initial_point(Variables& variables, const ProblemData& data,
                                    const Settings& settings) {
    bool is_success;
    if (data.P.nnz() == 0) {
        // LP initialization: solve with [0; b] for (x, -s).
        std::fill(workx_.begin(), workx_.end(), 0.0);
        kktsolver_->setrhs(workx_, data.b);
        is_success = kktsolver_->solve(variables.x, variables.s, settings);
        simd::negate(variables.s);
        if (!is_success) return is_success;
        // Solve with [-q; 0] for z.
        for (std::size_t i = 0; i < data.n; ++i) workx_[i] = -data.q[i];
        std::fill(workz_.begin(), workz_.end(), 0.0);
        kktsolver_->setrhs(workx_, workz_);
        is_success = kktsolver_->solve({}, variables.z, settings);
    } else {
        // QP initialization.
        for (std::size_t i = 0; i < data.n; ++i) workx_[i] = -data.q[i];
        kktsolver_->setrhs(workx_, data.b);
        is_success = kktsolver_->solve(variables.x, variables.z, settings);
        simd::waxpby(-1.0, variables.z, 0.0, variables.z, variables.s);
    }
    return is_success;
}

bool KKTSystem::solve_constant_rhs(const ProblemData& data, const Settings& settings) {
    for (std::size_t i = 0; i < data.n; ++i) workx_[i] = -data.q[i];
    kktsolver_->setrhs(workx_, data.b);
    if (!kktsolver_->solve(x2_, z2_, settings)) return false;
    const_tau_den_ = -simd::dot(data.q, x2_) - simd::dot(data.b, z2_);
    if (data.P.nnz() > 0) const_tau_den_ -= data.P.quad_form(x2_, x2_);
    return true;
}

void KKTSystem::update_P(const CscMatrix& P) {
    kktsolver_->update_P(P);
}

void KKTSystem::update_A(const CscMatrix& A) {
    kktsolver_->update_A(A);
}

}  // namespace clarabel
