#include "algebra/scalar.hpp"
#include "algebra/vecops.hpp"
#include "solver/internal.hpp"

#include <cstring>

namespace clarabel {

Residuals::Residuals(std::size_t n, std::size_t m)
    : rx(n, 0.0), rz(m, 0.0), rx_inf(n, 0.0), rz_inf(m, 0.0), Px(n, 0.0) {}

void Residuals::update(const Variables& variables, const ProblemData& data) {
    // Products used multiple times.
    const double qx = simd::dot(data.q, variables.x);
    const double bz = simd::dot(data.b, variables.z);
    const double sz = simd::dot(variables.s, variables.z);

    // Px = P * x, with P symmetric (upper triangular storage).
    const bool has_P = data.P.nnz() > 0;
    double xPx = 0.0;
    if (has_P) {
        data.P.symv_upper(Px, variables.x, 1.0, 0.0);
        xPx = simd::dot(variables.x, Px);
    }

    // Partial residuals for infeasibility checks.
    data.A.tgemv(rx_inf, variables.z, -1.0, 0.0);  // rx_inf = -A^T z
    if (!variables.s.empty()) {
        std::memcpy(rz_inf.data(), variables.s.data(), variables.s.size() * sizeof(double));
    }
    data.A.gemv(rz_inf, variables.x, 1.0, 1.0);  // rz_inf = A x + s

    // Complete residuals.
    const double tau = variables.tau;
    const std::size_t n = rx.size();
    double* CLARABEL_RESTRICT rxp = rx.data();
    const double* CLARABEL_RESTRICT qp = data.q.data();
    const double* CLARABEL_RESTRICT rxip = rx_inf.data();
    if (has_P) {
        const double* CLARABEL_RESTRICT pxp = Px.data();
        for (std::size_t i = 0; i < n; ++i) {
            rxp[i] = rxip[i] - pxp[i] - tau * qp[i];
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            rxp[i] = rxip[i] - tau * qp[i];
        }
    }

    const std::size_t m = rz.size();
    double* CLARABEL_RESTRICT rzp = rz.data();
    const double* CLARABEL_RESTRICT rzip = rz_inf.data();
    const double* CLARABEL_RESTRICT bp = data.b.data();
    for (std::size_t j = 0; j < m; ++j) {
        rzp[j] = rzip[j] - tau * bp[j];
    }
    rtau = qx + bz + variables.kappa + (tau != 0.0 ? xPx / tau : 0.0);

    dot_qx = qx;
    dot_bz = bz;
    dot_sz = sz;
    dot_xPx = xPx;
}

}  // namespace clarabel
