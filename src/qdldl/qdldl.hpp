#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "qdldl/amd.hpp"

#include "clarabel/csc.hpp"

namespace clarabel::qdldl {

struct Settings {
    double amd_dense_scale = 1.0;
    std::vector<std::size_t> perm;
    bool has_perm = false;
    bool logical = false;
    std::vector<std::int8_t> dsigns;
    bool has_dsigns = false;
    bool regularize_enable = true;
    double regularize_eps = 1e-12;
    double regularize_delta = 1e-7;
};

// Quasidefinite LDL^T factorisation of an upper triangular CSC matrix.
class QdldlFactorization {
public:
    QdldlFactorization() = default;

    bool init(const CscMatrix& A, const Settings& opts = Settings{});

    // Update values of the (unpermuted) matrix entries whose indices in the
    // KKT matrix are given by `indices`.
    void update_values(std::span<const std::size_t> indices, std::span<const double> values);
    void scale_values(std::span<const std::size_t> indices, double scale);
    void offset_values(std::span<const std::size_t> indices, double offset,
                       std::span<const std::int8_t> signs);

    // Re-run the numerical factorisation with the currently stored values,
    // optionally adding `static_reg_eps * dsigns_[k]` to each permuted diagonal.
    bool refactor(double static_reg_eps = 0.0);
    void set_regularization(bool enable, double eps, double delta) noexcept {
        regularize_enable_ = enable;
        regularize_eps_ = eps;
        regularize_delta_ = delta;
    }

    // Solve A x = b in the unpermuted space. `b` is not modified.
    void solve(std::span<double> x, std::span<const double> b) const;

    // Permuted-space operations for zero-copy KKT solves & refinement.
    void solve_permuted(double* x, const double* b) const;
    void symv_residual_permuted(double* e, const double* b, const double* x) const;
    double max_abs_diag() const;

    double* triuA_nzval() noexcept { return Ax_.data(); }
    const double* triuA_nzval() const noexcept { return Ax_.data(); }
    const std::vector<std::uint32_t>& perm32() const noexcept { return perm_; }
    const std::vector<std::uint32_t>& iperm32() const noexcept { return iperm_; }
    const std::vector<std::uint32_t>& a_to_papt() const noexcept { return AtoPAPt_; }

    bool is_logical() const { return is_symbolic_; }
    std::size_t n() const { return n_; }
    std::size_t nnz_A() const { return Ax_.size(); }
    std::size_t nnz_L() const { return Lx_.size(); }
    std::size_t positive_inertia() const { return positive_inertia_; }
    std::size_t regularize_count() const { return regularize_count_; }
    const amd::Info& amd_info() const noexcept { return amd_info_; }

private:
    friend struct QdldlKernels;
    struct RowEntry {
        std::uint32_t cidx;
        std::uint32_t lpos;
    };

    bool factor_symbolic();
    bool factor_numeric(double static_reg_eps);

    std::size_t n_ = 0;
    std::vector<std::uint32_t> perm_;
    std::vector<std::uint32_t> iperm_;

    // Factor L (CSC, strictly lower triangle without unit diagonal) and D^{-1}.
    std::vector<std::uint32_t> Lp_;
    std::vector<std::uint32_t> Li_;
    std::vector<double> Lx_;
    std::vector<double> Dinv_;

    // Permuted upper-triangular matrix P A P^T with diagonal placed at end of each column.
    // Within each column, Ai_[Ap_[k] .. offdiag_end_[k]) is strictly sorted ascending,
    // and offdiag_end_[k] < Ap_[k + 1] indicates a diagonal entry at offdiag_end_[k].
    std::vector<std::uint32_t> Ap_;
    std::vector<std::uint32_t> Ai_;
    std::vector<double> Ax_;
    std::vector<std::uint32_t> offdiag_end_;
    std::vector<std::uint32_t> AtoPAPt_;

    // Precomputed row-wise elimination traversal order (computed once in init).
    std::vector<std::uint32_t> row_col_ptr_;
    std::vector<RowEntry> row_entries_;

    // Workspace.
    std::vector<double> y_vals_;
    mutable std::vector<double> fwork_;
    std::vector<double> dsigns_;

    bool regularize_enable_ = true;
    double regularize_eps_ = 1e-12;
    double regularize_delta_ = 1e-7;
    bool is_symbolic_ = false;
    bool use_contig_L_ = false;
    bool use_contig_A_ = false;
    std::size_t positive_inertia_ = 0;
    std::size_t regularize_count_ = 0;
    amd::Info amd_info_;
};

}  // namespace clarabel::qdldl
