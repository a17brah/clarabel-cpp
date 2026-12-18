#include "core/cones.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "algebra/scalar.hpp"

namespace clarabel {

namespace {

// Symmetric Kronecker product: upper triangle of A (x) A in svec space.
// `A` is symmetric of size n x n (full matrix populated).
void skron(std::vector<double>& out, const dense::Matrix& A, std::size_t n) {
    double* CLARABEL_RESTRICT op = out.data();
    const double* CLARABEL_RESTRICT ad = A.data.data();
    std::size_t col = 0;
    for (std::size_t l = 0; l < n; ++l) {
        const double* CLARABEL_RESTRICT Al = ad + l * n;
        for (std::size_t k = 0; k < l; ++k) {
            const double* CLARABEL_RESTRICT Ak = ad + k * n;
            double* CLARABEL_RESTRICT ocol = op + col * (col + 1) / 2;
            std::size_t row = 0;
            for (std::size_t j = 0; j < l; ++j) {
                const double Ajl = Al[j];
                const double Ajk = Ak[j];
                for (std::size_t i = 0; i < j; ++i) {
                    ocol[row + i] = Ak[i] * Ajl + Al[i] * Ajk;
                }
                ocol[row + j] = kSqrt2 * Ajl * Ajk;
                row += j + 1;
            }
            {
                const double Ajl = Al[l];
                const double Ajk = Ak[l];
                for (std::size_t i = 0; i <= k; ++i) {
                    ocol[row + i] = Ak[i] * Ajl + Al[i] * Ajk;
                }
            }
            ++col;
        }
        // k == l:
        {
            double* CLARABEL_RESTRICT ocol = op + col * (col + 1) / 2;
            std::size_t row = 0;
            for (std::size_t j = 0; j < l; ++j) {
                const double Ajl = Al[j];
                const double s2_ajl = kSqrt2 * Ajl;
                for (std::size_t i = 0; i < j; ++i) {
                    ocol[row + i] = s2_ajl * Al[i];
                }
                ocol[row + j] = Ajl * Ajl;
                row += j + 1;
            }
            {
                const double Ajl = Al[l];
                const double s2_ajl = kSqrt2 * Ajl;
                for (std::size_t i = 0; i < l; ++i) {
                    ocol[row + i] = s2_ajl * Al[i];
                }
                ocol[row + l] = Ajl * Ajl;
            }
            ++col;
        }
    }
}

}  // namespace

PsdTriangleCone::Workspace::Workspace(std::size_t n, std::size_t bm)
    : chol1_(n),
      chol2_(n),
      svd_(n),
      lambda_(n, 0.0),
      lambda_isqrt_(n, 0.0),
      R_(n, n),
      Rinv_(n, n),
      Hs_packed_(dense::triangular_number(bm), 0.0),
      workmat1_(n, n),
      workmat2_(n, n),
      workmat3_(n, n),
      workvec_(bm, 0.0) {}

PsdTriangleCone::PsdTriangleCone(std::size_t n)
    : n_(n),
      numel_(dense::triangular_number(n)),
      bm_(dense::triangular_number(n)),
      ws_(std::make_unique<Workspace>(n, dense::triangular_number(n))) {}

bool PsdTriangleCone::rectify_equilibration(std::span<double> delta,
                                            std::span<const double> e) const {
    detail::scalar_rectify(delta, e);
    return true;
}

std::pair<double, double> PsdTriangleCone::margins(std::span<double> z, PrimalOrDualCone) {
    if (z.empty()) return {std::numeric_limits<double>::max(), 0.0};
    dense::svec_to_mat(ws_->workmat1_, z);
    dense::symmetric_eigenvalues_inplace(ws_->workmat1_, ws_->eigwork_);
    double alpha = std::numeric_limits<double>::max();
    double beta = 0.0;
    for (double e : ws_->eigwork_) {
        if (!std::isfinite(e)) {
            return {e, std::numeric_limits<double>::quiet_NaN()};
        }
        alpha = std::min(alpha, e);
        beta += std::max(e, 0.0);
    }
    return {alpha, beta};
}

void PsdTriangleCone::scaled_unit_shift(std::span<double> z, double alpha, PrimalOrDualCone) {
    for (std::size_t k = 0; k < n_; ++k) z[dense::triangular_index(k)] += alpha;
}

void PsdTriangleCone::warm_shift_to_interior(std::span<double> v, double min_margin,
                                             PrimalOrDualCone pd) {
    if (v.empty()) return;
    const auto [min_eig, pos_sum] = margins(v, pd);
    if (!std::isfinite(min_eig) || !std::isfinite(pos_sum)) {
        std::fill(v.begin(), v.end(), 0.0);
        scaled_unit_shift(v, min_margin, pd);
        return;
    }
    const double safe_margin = std::max(min_margin, 1e-11 * (1.0 + pos_sum));
    if (!(min_eig >= safe_margin)) scaled_unit_shift(v, safe_margin - min_eig, pd);
}

void PsdTriangleCone::unit_initialization(std::span<double> z, std::span<double> s) {
    std::fill(z.begin(), z.end(), 0.0);
    std::fill(s.begin(), s.end(), 0.0);
    scaled_unit_shift(s, 1.0, PrimalOrDualCone::PrimalCone);
    scaled_unit_shift(z, 1.0, PrimalOrDualCone::DualCone);
}

void PsdTriangleCone::set_identity_scaling() {
    ws_->R_.set_identity();
    ws_->Rinv_.set_identity();
    std::fill(ws_->Hs_packed_.begin(), ws_->Hs_packed_.end(), 0.0);
    for (std::size_t k = 0; k < bm_; ++k) {
        ws_->Hs_packed_[k * (k + 1) / 2 + k] = 1.0;
    }
}

bool PsdTriangleCone::update_scaling(std::span<const double> s, std::span<const double> z, double,
                                     ScalingStrategy) {
    if (s.empty()) return true;
    Workspace& w = *ws_;
    dense::svec_to_mat(w.workmat1_, s);
    dense::svec_to_mat(w.workmat2_, z);
    if (!w.chol1_.factor(w.workmat1_) || !w.chol2_.factor(w.workmat2_)) return false;
    const dense::Matrix& L1 = w.chol1_.L();
    const dense::Matrix& L2 = w.chol2_.L();

    dense::gemm_At_B(w.workmat2_, L2, L1, 1.0, 0.0);
    w.svd_.factor(w.workmat2_);
    const std::vector<double>& sv = w.svd_.singular_values();
    for (std::size_t k = 0; k < n_; ++k) {
        if (!(sv[k] > 0.0) || !std::isfinite(sv[k])) return false;
        w.lambda_[k] = sv[k];
        w.lambda_isqrt_[k] = 1.0 / std::sqrt(sv[k]);
    }

    dense::gemm_A_Bt(w.R_, L1, w.svd_.Vt(), 1.0, 0.0);
    dense::rscale(w.R_, w.lambda_isqrt_);

    dense::transpose(w.workmat3_, L2);
    dense::gemm_At_B(w.Rinv_, w.svd_.U(), w.workmat3_, 1.0, 0.0);
    dense::lscale(w.Rinv_, w.lambda_isqrt_);

    dense::syrk_upper(w.workmat1_, w.R_);
    for (std::size_t j = 0; j < n_; ++j) {
        for (std::size_t i = 0; i < j; ++i) {
            w.workmat1_(j, i) = w.workmat1_(i, j);
        }
    }
    skron(w.Hs_packed_, w.workmat1_, n_);
    for (double h : w.Hs_packed_) {
        if (!std::isfinite(h)) return false;
    }
    return true;
}

void PsdTriangleCone::get_Hs(std::span<double> Hsblock) const {
    if (!ws_->Hs_packed_.empty()) {
        std::memcpy(Hsblock.data(), ws_->Hs_packed_.data(),
                    ws_->Hs_packed_.size() * sizeof(double));
    }
}

void PsdTriangleCone::mul_Wx_inner(bool transpose, std::span<double> y, std::span<const double> x,
                                   double alpha, double beta, const dense::Matrix& Rx) {
    Workspace& w = *ws_;
    dense::svec_to_mat(w.workmat1_, x);
    if (beta != 0.0) dense::svec_to_mat(w.workmat2_, y);
    if (transpose) {
        dense::gemm_A_Bt(w.workmat3_, w.workmat1_, Rx, 1.0, 0.0);
        dense::gemm(w.workmat2_, Rx, w.workmat3_, alpha, beta);
    } else {
        dense::gemm_At_B(w.workmat3_, Rx, w.workmat1_, 1.0, 0.0);
        dense::gemm(w.workmat2_, w.workmat3_, Rx, alpha, beta);
    }
    dense::mat_to_svec(y, w.workmat2_);
}

void PsdTriangleCone::mul_W(bool transpose, std::span<double> y, std::span<const double> x,
                            double alpha, double beta) {
    mul_Wx_inner(transpose, y, x, alpha, beta, ws_->R_);
}

void PsdTriangleCone::mul_Winv(bool transpose, std::span<double> y, std::span<const double> x,
                               double alpha, double beta) {
    mul_Wx_inner(transpose, y, x, alpha, beta, ws_->Rinv_);
}

void PsdTriangleCone::mul_Hs(std::span<double> y, std::span<const double> x,
                             std::span<double> work) {
    mul_W(false, work, x, 1.0, 0.0);
    mul_W(true, y, work, 1.0, 0.0);
}

void PsdTriangleCone::affine_ds(std::span<double> ds, std::span<const double>) {
    std::fill(ds.begin(), ds.end(), 0.0);
    const auto& lam = ws_->lambda_;
    for (std::size_t k = 0; k < n_; ++k) {
        ds[dense::triangular_index(k)] = lam[k] * lam[k];
    }
}

void PsdTriangleCone::combined_ds_shift(std::span<double> shift, std::span<double> step_z,
                                        std::span<double> step_s, double sigma_mu) {
    detail::combined_ds_shift_symmetric(*this, shift, step_z, step_s, sigma_mu);
}

void PsdTriangleCone::ds_from_dz_offset(std::span<double> out, std::span<const double> ds,
                                        std::span<double> work, std::span<const double>) {
    lambda_inv_circ_op(work, ds);
    mul_W(true, out, work, 1.0, 0.0);
}

double PsdTriangleCone::step_length_psd_component(std::span<const double> d, double alpha_max) {
    if (d.empty()) return std::numeric_limits<double>::max();
    Workspace& w = *ws_;
    dense::svec_to_mat(w.workmat1_, d);
    dense::lrscale(w.workmat1_, w.lambda_isqrt_, w.lambda_isqrt_);
    dense::symmetric_eigenvalues_inplace(w.workmat1_, w.eigwork_);
    double gamma = std::numeric_limits<double>::max();
    for (double e : w.eigwork_) {
        if (!std::isfinite(e)) return 0.0;
        gamma = std::min(gamma, e);
    }
    if (gamma < 0.0) return std::min(-1.0 / gamma, alpha_max);
    return alpha_max;
}

void PsdTriangleCone::step_length(std::span<const double> dz, std::span<const double> ds,
                                  std::span<const double>, std::span<const double>, const Settings&,
                                  double alpha_max, double& alpha_z, double& alpha_s) {
    Workspace& w = *ws_;
    mul_Wx_inner(false, w.workvec_, dz, 1.0, 0.0, w.R_);
    alpha_z = step_length_psd_component(w.workvec_, alpha_max);
    mul_Wx_inner(true, w.workvec_, ds, 1.0, 0.0, w.Rinv_);
    alpha_s = step_length_psd_component(w.workvec_, alpha_max);
}

double PsdTriangleCone::logdet_barrier(std::span<const double> x, std::span<const double> dx,
                                       double alpha) {
    Workspace& w = *ws_;
    for (std::size_t i = 0; i < w.workvec_.size(); ++i) w.workvec_[i] = x[i] + alpha * dx[i];
    dense::svec_to_mat(w.workmat1_, w.workvec_);
    if (w.chol1_.factor(w.workmat1_)) return w.chol1_.logdet();
    return -kInf;
}

double PsdTriangleCone::compute_barrier(std::span<const double> z, std::span<const double> s,
                                        std::span<const double> dz, std::span<const double> ds,
                                        double alpha) {
    double barrier = 0.0;
    barrier -= logdet_barrier(z, dz, alpha);
    barrier -= logdet_barrier(s, ds, alpha);
    return barrier;
}

void PsdTriangleCone::lambda_inv_circ_op(std::span<double> x, std::span<const double> z) {
    Workspace& w = *ws_;
    dense::svec_to_mat(w.workmat2_, z);
    const std::size_t n = n_;
    double* CLARABEL_RESTRICT w1 = w.workmat1_.data.data();
    const double* CLARABEL_RESTRICT w2 = w.workmat2_.data.data();
    const double* CLARABEL_RESTRICT lam = w.lambda_.data();
    for (std::size_t j = 0; j < n; ++j) {
        const double lam_j = lam[j];
        double* CLARABEL_RESTRICT c1 = w1 + j * n;
        const double* CLARABEL_RESTRICT c2 = w2 + j * n;
        for (std::size_t i = 0; i < n; ++i) {
            c1[i] = (2.0 * c2[i]) / (lam[i] + lam_j);
        }
    }
    dense::mat_to_svec(x, w.workmat1_);
}

void PsdTriangleCone::circ_op(std::span<double> x, std::span<const double> y,
                              std::span<const double> z) {
    Workspace& w = *ws_;
    dense::svec_to_mat(w.workmat1_, y);
    dense::svec_to_mat(w.workmat2_, z);
    dense::syr2k_sym(w.workmat3_, w.workmat1_, w.workmat2_);
    dense::mat_to_svec(x, w.workmat3_);
}

}  // namespace clarabel
