#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <variant>
#include <vector>

#include "algebra/dense.hpp"
#include "algebra/scalar.hpp"
#include "algebra/vecops.hpp"
#include "clarabel/cone.hpp"
#include "clarabel/settings.hpp"
#include "clarabel/types.hpp"

namespace clarabel {

namespace detail {

inline void scalar_rectify(std::span<double> delta, std::span<const double> e) {
    if (e.empty()) {
        std::fill(delta.begin(), delta.end(), 1.0);
        return;
    }
    double sum = 0.0;
    for (double v : e) sum += v;
    const double mean = sum / static_cast<double>(e.size());
    for (std::size_t i = 0; i < delta.size(); ++i) delta[i] = mean / e[i];
}

template <class C>
inline void combined_ds_shift_symmetric(C& cone, std::span<double> shift, std::span<double> step_z,
                                        std::span<double> step_s, double sigma_mu) {
    // The shift buffer doubles as workspace.
    std::copy(step_z.begin(), step_z.end(), shift.begin());
    cone.mul_W(false, step_z, shift, 1.0, 0.0);  // step_z <- W * old_step_z
    std::copy(step_s.begin(), step_s.end(), shift.begin());
    cone.mul_Winv(true, step_s, shift, 1.0, 0.0);  // step_s <- W^{-T} * old_step_s
    cone.circ_op(shift, step_s, step_z);           // shift = W^{-T}ds o W dz
    cone.scaled_unit_shift(shift, -sigma_mu, PrimalOrDualCone::PrimalCone);
}

}  // namespace detail

struct DenseSym3 {
    double data[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    static constexpr std::size_t idx(std::size_t r, std::size_t c) {
        return r <= c ? r + (c * (c + 1)) / 2 : c + (r * (r + 1)) / 2;
    }
    double& operator()(std::size_t r, std::size_t c) { return data[idx(r, c)]; }
    double operator()(std::size_t r, std::size_t c) const { return data[idx(r, c)]; }

    void set_zero() {
        for (double& v : data) v = 0.0;
    }
    void scaled_from(double c, const DenseSym3& B) {
        for (std::size_t i = 0; i < 6; ++i) data[i] = c * B.data[i];
    }
    void copy_from(const DenseSym3& B) {
        for (std::size_t i = 0; i < 6; ++i) data[i] = B.data[i];
    }
    void mul(double y[3], const double x[3]) const {
        y[0] = data[0] * x[0] + data[1] * x[1] + data[3] * x[2];
        y[1] = data[1] * x[0] + data[2] * x[1] + data[4] * x[2];
        y[2] = data[3] * x[0] + data[4] * x[1] + data[5] * x[2];
    }
    double quad_form(const double y[3], const double x[3]) const {
        double out = 0.0;
        out += y[0] * (data[0] * x[0] + data[1] * x[1] + data[3] * x[2]);
        out += y[1] * (data[1] * x[0] + data[2] * x[1] + data[4] * x[2]);
        out += y[2] * (data[3] * x[0] + data[4] * x[1] + data[5] * x[2]);
        return out;
    }
    double norm_fro() const {
        const double sumsq = data[0] * data[0] + data[2] * data[2] + data[5] * data[5] +
                             2.0 * (data[1] * data[1] + data[3] * data[3] + data[4] * data[4]);
        return std::sqrt(sumsq);
    }
    bool cholesky_3x3_explicit_factor(const DenseSym3& A) {
        DenseSym3& L = *this;
        double t = A(0, 0);
        if (!(t > 0.0) || !std::isfinite(t)) return false;
        L(0, 0) = std::sqrt(t);
        L(1, 0) = A(1, 0) / L(0, 0);
        t = A(1, 1) - L(1, 0) * L(1, 0);
        if (!(t > 0.0) || !std::isfinite(t)) return false;
        L(1, 1) = std::sqrt(t);
        L(2, 0) = A(2, 0) / L(0, 0);
        L(2, 1) = (A(2, 1) - L(1, 0) * L(2, 0)) / L(1, 1);
        t = A(2, 2) - L(2, 0) * L(2, 0) - L(2, 1) * L(2, 1);
        if (!(t > 0.0) || !std::isfinite(t)) return false;
        L(2, 2) = std::sqrt(t);
        return true;
    }
    void cholesky_3x3_explicit_solve(double x[3], const double b[3]) const {
        const DenseSym3& L = *this;
        const double i0 = 1.0 / L(0, 0);
        const double i1 = 1.0 / L(1, 1);
        const double i2 = 1.0 / L(2, 2);
        const double c0 = b[0] * i0;
        const double c1 = (b[1] - L(1, 0) * c0) * i1;
        const double c2 = (b[2] - L(2, 0) * c0 - L(2, 1) * c1) * i2;
        x[2] = c2 * i2;
        x[1] = (c1 - L(2, 1) * x[2]) * i1;
        x[0] = (c0 - L(1, 0) * x[1] - L(2, 0) * x[2]) * i0;
    }
};

class ZeroCone {
public:
    explicit ZeroCone(std::size_t dim) : dim_(dim) {}
    std::size_t degree() const { return 0; }
    std::size_t numel() const { return dim_; }
    bool is_symmetric() const { return true; }
    bool is_sparse_expandable() const { return false; }
    bool allows_primal_dual_scaling() const { return true; }
    bool rectify_equilibration(std::span<double> delta, std::span<const double> e) const;
    std::pair<double, double> margins(std::span<double> z, PrimalOrDualCone pd);
    void scaled_unit_shift(std::span<double> z, double alpha, PrimalOrDualCone pd);
    void warm_shift_to_interior(std::span<double> v, double min_margin, PrimalOrDualCone pd);
    void unit_initialization(std::span<double> z, std::span<double> s);
    void set_identity_scaling() {}
    bool update_scaling(std::span<const double> s, std::span<const double> z, double mu,
                        ScalingStrategy strategy);
    bool Hs_is_diagonal() const { return true; }
    void get_Hs(std::span<double> Hsblock) const;
    void mul_Hs(std::span<double> y, std::span<const double> x, std::span<double> work);
    void affine_ds(std::span<double> ds, std::span<const double> s);
    void combined_ds_shift(std::span<double> shift, std::span<double> step_z,
                           std::span<double> step_s, double sigma_mu);
    void ds_from_dz_offset(std::span<double> out, std::span<const double> ds,
                           std::span<double> work, std::span<const double> z);
    void step_length(std::span<const double> dz, std::span<const double> ds,
                     std::span<const double> z, std::span<const double> s, const Settings& settings,
                     double alpha_max, double& alpha_z, double& alpha_s);
    double compute_barrier(std::span<const double> z, std::span<const double> s,
                           std::span<const double> dz, std::span<const double> ds, double alpha);
    void set_thread_pool(ThreadPool*) {}

private:
    std::size_t dim_;
};

class NonnegativeCone {
public:
    explicit NonnegativeCone(std::size_t dim);
    std::size_t degree() const { return dim_; }
    std::size_t numel() const { return dim_; }
    bool is_symmetric() const { return true; }
    bool is_sparse_expandable() const { return false; }
    bool allows_primal_dual_scaling() const { return true; }
    bool rectify_equilibration(std::span<double> delta, std::span<const double> e) const;
    std::pair<double, double> margins(std::span<double> z, PrimalOrDualCone pd);
    void scaled_unit_shift(std::span<double> z, double alpha, PrimalOrDualCone pd);
    void warm_shift_to_interior(std::span<double> v, double min_margin, PrimalOrDualCone pd);
    void unit_initialization(std::span<double> z, std::span<double> s);
    void set_identity_scaling();
    bool update_scaling(std::span<const double> s, std::span<const double> z, double mu,
                        ScalingStrategy strategy);
    bool Hs_is_diagonal() const { return true; }
    void get_Hs(std::span<double> Hsblock) const;
    void mul_Hs(std::span<double> y, std::span<const double> x, std::span<double> work);
    void affine_ds(std::span<double> ds, std::span<const double> s);
    void combined_ds_shift(std::span<double> shift, std::span<double> step_z,
                           std::span<double> step_s, double sigma_mu);
    void ds_from_dz_offset(std::span<double> out, std::span<const double> ds,
                           std::span<double> work, std::span<const double> z);
    void step_length(std::span<const double> dz, std::span<const double> ds,
                     std::span<const double> z, std::span<const double> s, const Settings& settings,
                     double alpha_max, double& alpha_z, double& alpha_s);
    double compute_barrier(std::span<const double> z, std::span<const double> s,
                           std::span<const double> dz, std::span<const double> ds, double alpha);
    void set_thread_pool(ThreadPool* pool) { pool_ = pool; }

    // Symmetric-cone algebra interface (used by shared helpers).
    void mul_W(bool is_transpose, std::span<double> y, std::span<const double> x, double alpha,
               double beta);
    void mul_Winv(bool is_transpose, std::span<double> y, std::span<const double> x, double alpha,
                  double beta);
    void circ_op(std::span<double> x, std::span<const double> y, std::span<const double> z);
    void lambda_inv_circ_op(std::span<double> x, std::span<const double> z);

private:
    std::size_t dim_;
    std::vector<double> w_;
    std::vector<double> lambda_;
    ThreadPool* pool_ = nullptr;
    mutable std::vector<double> scratch_a_;
    mutable std::vector<double> scratch_b_;
};

class SecondOrderCone {
public:
    explicit SecondOrderCone(std::size_t dim);
    std::size_t degree() const { return 1; }
    std::size_t numel() const { return dim_; }
    bool is_symmetric() const { return true; }
    bool is_sparse_expandable() const { return sparse_enabled_; }
    bool allows_primal_dual_scaling() const { return true; }
    bool rectify_equilibration(std::span<double> delta, std::span<const double> e) const;
    std::pair<double, double> margins(std::span<double> z, PrimalOrDualCone pd);
    void scaled_unit_shift(std::span<double> z, double alpha, PrimalOrDualCone pd);
    void warm_shift_to_interior(std::span<double> v, double min_margin, PrimalOrDualCone pd);
    void unit_initialization(std::span<double> z, std::span<double> s);
    void set_identity_scaling();
    bool update_scaling(std::span<const double> s, std::span<const double> z, double mu,
                        ScalingStrategy strategy);
    bool Hs_is_diagonal() const { return sparse_enabled_; }
    void get_Hs(std::span<double> Hsblock) const;
    void mul_Hs(std::span<double> y, std::span<const double> x, std::span<double> work);
    void affine_ds(std::span<double> ds, std::span<const double> s);
    void combined_ds_shift(std::span<double> shift, std::span<double> step_z,
                           std::span<double> step_s, double sigma_mu);
    void ds_from_dz_offset(std::span<double> out, std::span<const double> ds,
                           std::span<double> work, std::span<const double> z);
    void step_length(std::span<const double> dz, std::span<const double> ds,
                     std::span<const double> z, std::span<const double> s, const Settings& settings,
                     double alpha_max, double& alpha_z, double& alpha_s);
    double compute_barrier(std::span<const double> z, std::span<const double> s,
                           std::span<const double> dz, std::span<const double> ds, double alpha);
    void set_thread_pool(ThreadPool*) {}

    void mul_W(bool is_transpose, std::span<double> y, std::span<const double> x, double alpha,
               double beta);
    void mul_Winv(bool is_transpose, std::span<double> y, std::span<const double> x, double alpha,
                  double beta);
    void circ_op(std::span<double> x, std::span<const double> y, std::span<const double> z);
    void lambda_inv_circ_op(std::span<double> x, std::span<const double> z);

    // Data for sparse expansion KKT representation (only when dim > 4).
    double eta() const { return eta_; }
    const std::vector<double>& sparse_u() const { return u_; }
    const std::vector<double>& sparse_v() const { return v_; }
    double sparse_d() const { return d_; }
    std::size_t dim() const { return dim_; }

private:
    std::size_t dim_;
    std::vector<double> w_;
    std::vector<double> lambda_;
    double eta_ = 0.0;
    bool sparse_enabled_ = false;
    std::vector<double> u_;
    std::vector<double> v_;
    double d_ = 1.0;
};

class ExponentialCone {
public:
    ExponentialCone();
    std::size_t degree() const { return 3; }
    std::size_t numel() const { return 3; }
    bool is_symmetric() const { return false; }
    bool is_sparse_expandable() const { return false; }
    bool allows_primal_dual_scaling() const { return true; }
    bool rectify_equilibration(std::span<double> delta, std::span<const double> e) const;
    std::pair<double, double> margins(std::span<double> z, PrimalOrDualCone pd);
    void scaled_unit_shift(std::span<double> z, double alpha, PrimalOrDualCone pd);
    void warm_shift_to_interior(std::span<double> v, double min_margin, PrimalOrDualCone pd);
    void unit_initialization(std::span<double> z, std::span<double> s);
    void set_identity_scaling();
    bool update_scaling(std::span<const double> s, std::span<const double> z, double mu,
                        ScalingStrategy strategy);
    bool Hs_is_diagonal() const { return false; }
    void get_Hs(std::span<double> Hsblock) const;
    void mul_Hs(std::span<double> y, std::span<const double> x, std::span<double> work);
    void affine_ds(std::span<double> ds, std::span<const double> s);
    void combined_ds_shift(std::span<double> shift, std::span<double> step_z,
                           std::span<double> step_s, double sigma_mu);
    void ds_from_dz_offset(std::span<double> out, std::span<const double> ds,
                           std::span<double> work, std::span<const double> z);
    void step_length(std::span<const double> dz, std::span<const double> ds,
                     std::span<const double> z, std::span<const double> s, const Settings& settings,
                     double alpha_max, double& alpha_z, double& alpha_s);
    double compute_barrier(std::span<const double> z, std::span<const double> s,
                           std::span<const double> dz, std::span<const double> ds, double alpha);
    void set_thread_pool(ThreadPool*) {}

private:
    bool is_primal_feasible(const double s[3]) const;
    bool is_dual_feasible(const double z[3]) const;
    double barrier_primal(const double s[3]) const;
    double barrier_dual(const double z[3]) const;
    void higher_correction(double eta[3], const double ds[3], const double v[3]) const;
    void gradient_primal(const double s[3], double g[3]) const;
    void update_dual_grad_H(const double z[3]);
    void update_Hs(const double s[3], const double z[3], double mu, ScalingStrategy strategy);
    void use_dual_scaling(double mu);
    void use_primal_dual_scaling(const double s[3], const double z[3]);

    DenseSym3 H_dual_;
    DenseSym3 Hs_;
    double grad_[3] = {0.0, 0.0, 0.0};
    double z_[3] = {0.0, 0.0, 0.0};
    double l_dual_ = 0.0;
};

class PowerCone {
public:
    explicit PowerCone(double alpha);
    std::size_t degree() const { return 3; }
    std::size_t numel() const { return 3; }
    bool is_symmetric() const { return false; }
    bool is_sparse_expandable() const { return false; }
    bool allows_primal_dual_scaling() const { return true; }
    bool rectify_equilibration(std::span<double> delta, std::span<const double> e) const;
    std::pair<double, double> margins(std::span<double> z, PrimalOrDualCone pd);
    void scaled_unit_shift(std::span<double> z, double alpha, PrimalOrDualCone pd);
    void warm_shift_to_interior(std::span<double> v, double min_margin, PrimalOrDualCone pd);
    void unit_initialization(std::span<double> z, std::span<double> s);
    void set_identity_scaling();
    bool update_scaling(std::span<const double> s, std::span<const double> z, double mu,
                        ScalingStrategy strategy);
    bool Hs_is_diagonal() const { return false; }
    void get_Hs(std::span<double> Hsblock) const;
    void mul_Hs(std::span<double> y, std::span<const double> x, std::span<double> work);
    void affine_ds(std::span<double> ds, std::span<const double> s);
    void combined_ds_shift(std::span<double> shift, std::span<double> step_z,
                           std::span<double> step_s, double sigma_mu);
    void ds_from_dz_offset(std::span<double> out, std::span<const double> ds,
                           std::span<double> work, std::span<const double> z);
    void step_length(std::span<const double> dz, std::span<const double> ds,
                     std::span<const double> z, std::span<const double> s, const Settings& settings,
                     double alpha_max, double& alpha_z, double& alpha_s);
    double compute_barrier(std::span<const double> z, std::span<const double> s,
                           std::span<const double> dz, std::span<const double> ds, double alpha);
    void set_thread_pool(ThreadPool*) {}

private:
    bool is_primal_feasible(const double s[3]) const;
    bool is_dual_feasible(const double z[3]) const;
    double barrier_primal(const double s[3]) const;
    double barrier_dual(const double z[3]) const;
    void higher_correction(double eta[3], const double ds[3], const double v[3]) const;
    void gradient_primal(const double s[3], double g[3]) const;
    void update_dual_grad_H(const double z[3]);
    void update_Hs(const double s[3], const double z[3], double mu, ScalingStrategy strategy);
    void use_dual_scaling(double mu);
    void use_primal_dual_scaling(const double s[3], const double z[3]);

    double alpha_;
    DenseSym3 H_dual_;
    DenseSym3 Hs_;
    double grad_[3] = {0.0, 0.0, 0.0};
    double z_[3] = {0.0, 0.0, 0.0};
};

class GenPowerCone {
public:
    GenPowerCone(std::vector<double> alpha, std::size_t dim2);
    std::size_t dim1() const { return dim1_; }
    std::size_t dim2() const { return dim2_; }
    std::size_t dim() const { return dim1_ + dim2_; }
    std::size_t degree() const { return dim1_ + 1; }
    std::size_t numel() const { return dim1_ + dim2_; }
    bool is_symmetric() const { return false; }
    bool is_sparse_expandable() const { return true; }
    bool allows_primal_dual_scaling() const { return false; }
    bool rectify_equilibration(std::span<double> delta, std::span<const double> e) const;
    std::pair<double, double> margins(std::span<double> z, PrimalOrDualCone pd);
    void scaled_unit_shift(std::span<double> z, double alpha, PrimalOrDualCone pd);
    void warm_shift_to_interior(std::span<double> v, double min_margin, PrimalOrDualCone pd);
    void unit_initialization(std::span<double> z, std::span<double> s);
    void set_identity_scaling();
    bool update_scaling(std::span<const double> s, std::span<const double> z, double mu,
                        ScalingStrategy strategy);
    bool Hs_is_diagonal() const { return true; }
    void get_Hs(std::span<double> Hsblock) const;
    void mul_Hs(std::span<double> y, std::span<const double> x, std::span<double> work);
    void affine_ds(std::span<double> ds, std::span<const double> s);
    void combined_ds_shift(std::span<double> shift, std::span<double> step_z,
                           std::span<double> step_s, double sigma_mu);
    void ds_from_dz_offset(std::span<double> out, std::span<const double> ds,
                           std::span<double> work, std::span<const double> z);
    void step_length(std::span<const double> dz, std::span<const double> ds,
                     std::span<const double> z, std::span<const double> s, const Settings& settings,
                     double alpha_max, double& alpha_z, double& alpha_s);
    double compute_barrier(std::span<const double> z, std::span<const double> s,
                           std::span<const double> dz, std::span<const double> ds, double alpha);
    void set_thread_pool(ThreadPool*) {}

    // Sparse expansion data for the KKT assembly.
    double mu() const { return mu_; }
    const std::vector<double>& sparse_p() const { return p_; }
    const std::vector<double>& sparse_q() const { return q_; }
    const std::vector<double>& sparse_r() const { return r_; }

private:
    bool is_primal_feasible(std::span<const double> s) const;
    bool is_dual_feasible(std::span<const double> z) const;
    double barrier_primal(std::span<const double> s);
    double barrier_dual(std::span<const double> z) const;
    void gradient_primal(std::span<double> g, std::span<const double> s) const;
    void update_dual_grad_H(std::span<const double> z);

    std::vector<double> alpha_;
    std::size_t dim1_ = 0;
    std::size_t dim2_ = 0;
    std::vector<double> grad_;
    std::vector<double> z_;
    double mu_ = 1.0;
    std::vector<double> p_, q_, r_, d1_;
    double d2_ = 0.0;
    double psi_ = 1.0;
    std::vector<double> work_;
    std::vector<double> work_pb_;
};

class PsdTriangleCone {
public:
    explicit PsdTriangleCone(std::size_t n);
    std::size_t degree() const { return n_; }
    std::size_t numel() const { return numel_; }
    bool is_symmetric() const { return true; }
    bool is_sparse_expandable() const { return false; }
    bool allows_primal_dual_scaling() const { return true; }
    bool rectify_equilibration(std::span<double> delta, std::span<const double> e) const;
    std::pair<double, double> margins(std::span<double> z, PrimalOrDualCone pd);
    void scaled_unit_shift(std::span<double> z, double alpha, PrimalOrDualCone pd);
    void warm_shift_to_interior(std::span<double> v, double min_margin, PrimalOrDualCone pd);
    void unit_initialization(std::span<double> z, std::span<double> s);
    void set_identity_scaling();
    bool update_scaling(std::span<const double> s, std::span<const double> z, double mu,
                        ScalingStrategy strategy);
    bool Hs_is_diagonal() const { return false; }
    void get_Hs(std::span<double> Hsblock) const;
    void mul_Hs(std::span<double> y, std::span<const double> x, std::span<double> work);
    void affine_ds(std::span<double> ds, std::span<const double> s);
    void combined_ds_shift(std::span<double> shift, std::span<double> step_z,
                           std::span<double> step_s, double sigma_mu);
    void ds_from_dz_offset(std::span<double> out, std::span<const double> ds,
                           std::span<double> work, std::span<const double> z);
    void step_length(std::span<const double> dz, std::span<const double> ds,
                     std::span<const double> z, std::span<const double> s, const Settings& settings,
                     double alpha_max, double& alpha_z, double& alpha_s);
    double compute_barrier(std::span<const double> z, std::span<const double> s,
                           std::span<const double> dz, std::span<const double> ds, double alpha);
    void set_thread_pool(ThreadPool*) {}

    void mul_W(bool is_transpose, std::span<double> y, std::span<const double> x, double alpha,
               double beta);
    void mul_Winv(bool is_transpose, std::span<double> y, std::span<const double> x, double alpha,
                  double beta);
    void circ_op(std::span<double> x, std::span<const double> y, std::span<const double> z);
    void lambda_inv_circ_op(std::span<double> x, std::span<const double> z);

private:
    void mul_Wx_inner(bool transpose, std::span<double> y, std::span<const double> x, double alpha,
                      double beta, const dense::Matrix& Rx);
    double logdet_barrier(std::span<const double> x, std::span<const double> dx, double alpha);
    double step_length_psd_component(std::span<const double> d, double alpha_max);

    std::size_t n_ = 0;
    std::size_t numel_ = 0;
    std::size_t bm_ = 0;
    struct Workspace {
        dense::Cholesky chol1_, chol2_;
        dense::Svd svd_;
        std::vector<double> lambda_, lambda_isqrt_;
        dense::Matrix R_, Rinv_;
        std::vector<double> Hs_packed_;
        dense::Matrix workmat1_, workmat2_, workmat3_;
        std::vector<double> workvec_;
        std::vector<double> eigwork_;
        explicit Workspace(std::size_t n, std::size_t bm);
    };
    std::unique_ptr<Workspace> ws_;
};

using Cone = std::variant<ZeroCone, NonnegativeCone, SecondOrderCone, ExponentialCone, PowerCone,
                          GenPowerCone, PsdTriangleCone>;

struct ConeRange {
    std::size_t start = 0;
    std::size_t stop = 0;
};

// Collapse adjacent nonnegative cones / singleton SOC / PSD cones and drop
// empty cones, matching Clarabel's SupportedConeT::new_collapsed.
// Batched SoA storage and SIMD-dispatched kernels for homogeneous ExponentialCone problems.
class ExpConeBatch {
public:
    explicit ExpConeBatch(std::size_t n);

    std::size_t size() const noexcept { return n_; }
    std::size_t stride() const noexcept { return stride_; }
    double* field(std::size_t idx) noexcept { return storage_.data() + idx * stride_; }
    const double* field(std::size_t idx) const noexcept { return storage_.data() + idx * stride_; }

    bool update_scaling(const double* s, const double* z, double mu, ScalingStrategy strategy,
                        ThreadPool* pool, bool parallel, std::size_t grain);
    void get_Hs(double* Hsblock, ThreadPool* pool, bool parallel, std::size_t grain) const;
    void mul_Hs(double* y, const double* x, ThreadPool* pool, bool parallel,
                std::size_t grain) const;
    void combined_ds_shift(double* shift, const double* step_z, const double* step_s,
                           double sigma_mu, ThreadPool* pool, bool parallel,
                           std::size_t grain) const;
    void step_length(const double* dz, const double* ds, const double* z, const double* s,
                     const Settings& settings, double alpha_max, double* scratch_a,
                     ThreadPool* pool, bool parallel, std::size_t grain, double& alpha_z,
                     double& alpha_s) const;
    double compute_barrier(const double* z, const double* s, const double* dz, const double* ds,
                           double alpha, double* scratch_a, ThreadPool* pool, bool parallel,
                           std::size_t grain) const;

private:
    std::size_t n_ = 0;
    std::size_t stride_ = 0;
    std::vector<double> storage_;
};

std::vector<ConeSpec> collapse_cones(std::span<const ConeSpec> specs);

// Composite bundle of cones implementing all conic operations on full-length
// vectors, dispatching to each cone block and parallelising across blocks
// when a thread pool is attached and the problem is large enough.
class CompositeCone {
public:
    CompositeCone() = default;
    explicit CompositeCone(std::span<const ConeSpec> specs);

    std::size_t numel() const { return numel_; }
    std::size_t degree() const { return degree_; }
    std::size_t size() const { return cones_.size(); }
    bool empty() const { return cones_.empty(); }
    bool is_symmetric() const { return is_symmetric_; }
    std::size_t work_weight() const { return work_weight_; }
    bool allows_primal_dual_scaling() const { return allows_pd_scaling_; }

    const std::vector<Cone>& cones() const { return cones_; }
    const std::vector<ConeRange>& ranges() const { return ranges_; }
    const std::vector<std::size_t>& block_offsets() const { return block_offsets_; }
    const std::vector<std::size_t>& block_sizes() const { return block_sizes_; }

    void set_thread_pool(ThreadPool* pool);

    bool rectify_equilibration(std::span<double> delta, std::span<const double> e) const;
    std::pair<double, double> margins(std::span<double> z, PrimalOrDualCone pd);
    void scaled_unit_shift(std::span<double> z, double alpha, PrimalOrDualCone pd);
    void warm_shift_to_interior(std::span<double> v, double min_margin, PrimalOrDualCone pd);
    void unit_initialization(std::span<double> z, std::span<double> s);
    void set_identity_scaling();
    bool update_scaling(std::span<const double> s, std::span<const double> z, double mu,
                        ScalingStrategy strategy);
    void get_Hs(std::span<double> Hsblock) const;
    void mul_Hs(std::span<double> y, std::span<const double> x, std::span<double> work);
    void affine_ds(std::span<double> ds, std::span<const double> s);
    void combined_ds_shift(std::span<double> shift, std::span<double> step_z,
                           std::span<double> step_s, double sigma_mu);
    void ds_from_dz_offset(std::span<double> out, std::span<const double> ds,
                           std::span<double> work, std::span<const double> z);
    void step_length(std::span<const double> dz, std::span<const double> ds,
                     std::span<const double> z, std::span<const double> s, const Settings& settings,
                     double alpha_max, double& alpha_z, double& alpha_s);
    double compute_barrier(std::span<const double> z, std::span<const double> s,
                           std::span<const double> dz, std::span<const double> ds, double alpha);

private:
    bool use_pool() const;
    bool use_pool_copy() const;
    bool use_pool_mul() const;
    bool use_pool_step() const;
    std::size_t block_grain() const;

    std::vector<Cone> cones_;
    std::vector<ConeRange> ranges_;
    std::vector<std::size_t> block_offsets_;
    std::vector<std::size_t> block_sizes_;
    std::size_t numel_ = 0;
    std::size_t degree_ = 0;
    std::size_t work_weight_ = 0;
    std::size_t mul_weight_ = 0;
    std::size_t step_weight_ = 0;
    bool is_symmetric_ = true;
    bool has_symmetric_ = false;
    bool allows_pd_scaling_ = true;
    int uniform_idx_ = -1;
    std::unique_ptr<ExpConeBatch> exp_batch_;
    ThreadPool* pool_ = nullptr;
    mutable std::vector<double> scratch_a_, scratch_b_;
};

}  // namespace clarabel
