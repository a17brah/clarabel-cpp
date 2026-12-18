#include <algorithm>
#include <cmath>

#include "algebra/scalar.hpp"
#include "solver/internal.hpp"

namespace clarabel {

EquilibrationData::EquilibrationData(std::size_t n, std::size_t m)
    : d(n, 1.0), dinv(n, 1.0), e(m, 1.0), einv(m, 1.0) {}

double ProblemData::get_normq() {
    if (normq.has_value()) return *normq;
    const double cinv = 1.0 / equilibration.c;
    const double norm =
        simd::norm_inf_scaled(std::span<const double>(q.data(), q.size()),
                              std::span<const double>(equilibration.dinv.data(), n)) *
        cinv;
    normq = norm;
    return norm;
}

double ProblemData::get_normb() {
    if (normb.has_value()) return *normb;
    const double norm =
        simd::norm_inf_scaled(std::span<const double>(b.data(), b.size()),
                              std::span<const double>(equilibration.einv.data(), m));
    normb = norm;
    return norm;
}

void ProblemData::equilibrate(const CompositeCone& cone_ops, const Settings& settings) {
    if (!settings.equilibrate_enable) return;
    EquilibrationData& eq = equilibration;
    std::vector<double>& d = eq.d;
    std::vector<double>& e = eq.e;
    std::vector<double>& dwork = eq.dinv;
    std::vector<double>& ework = eq.einv;
    const double scale_min = settings.equilibrate_min_scaling;
    const double scale_max = settings.equilibrate_max_scaling;

    for (std::uint32_t it = 0; it < settings.equilibrate_max_iter; ++it) {
        // KKT column norms: P (symmetric) plus A columns; A row norms on the RHS.
        P.col_norms_sym(dwork);
        A.col_row_norms_no_reset(dwork, ework);

        const double inf_norm_q = simd::equilibrate_step(dwork, d, q, scale_min, scale_max);
        simd::equilibrate_step(ework, e, b, scale_min, scale_max);

        // Scale the problem data matrices using the clipped step scalings in dwork/ework.
        P.lrscale(dwork, dwork);
        A.lrscale(ework, dwork);

        // Objective scaling from the mean column norm of P and ||q||_inf.
        P.col_norms(dwork);
        double mean_col_norm_P = 0.0;
        if (!dwork.empty()) mean_col_norm_P = simd::sum(dwork) / static_cast<double>(dwork.size());
        if (mean_col_norm_P != 0.0 && inf_norm_q != 0.0) {
            const double scale_cost = std::max(inf_norm_q, mean_col_norm_P);
            const double inv_c = 1.0 / eq.c;
            const double ctmp = clip(1.0 / scale_cost, scale_min * inv_c, scale_max * inv_c);
            P.scale(ctmp);
            simd::scale(q, ctmp);
            eq.c *= ctmp;
        }
    }

    // Rectify elementwise scalings for cones that require scalar scaling.
    if (cone_ops.rectify_equilibration(ework, e)) {
        A.lscale(ework);
        simd::hadamard(b, ework);
        simd::hadamard(e, ework);
    }

    std::copy(d.begin(), d.end(), eq.dinv.begin());
    simd::recip(eq.dinv);
    std::copy(e.begin(), e.end(), eq.einv.begin());
    simd::recip(eq.einv);
}

}  // namespace clarabel
