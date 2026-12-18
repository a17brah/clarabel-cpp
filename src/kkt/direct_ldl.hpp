#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "clarabel/csc.hpp"
#include "clarabel/settings.hpp"
#include "clarabel/types.hpp"
#include "core/cones.hpp"
#include "qdldl/qdldl.hpp"

namespace clarabel {

// Direct KKT solver using the symmetric quasi-definite LDL^T factorisation
// (the Clarabel "direct LDL" KKT solver).
class DirectLDLKKTSolver {
public:
    DirectLDLKKTSolver(const CscMatrix& P, const CscMatrix& A, const CompositeCone& cones,
                       std::size_t m, std::size_t n, const Settings& settings);

    bool update(const CompositeCone& cones, const Settings& settings);
    void setrhs(std::span<const double> rhsx, std::span<const double> rhsz);
    bool solve(std::span<double> lhsx, std::span<double> lhsz, const Settings& settings);
    void update_P(const CscMatrix& P);
    void update_A(const CscMatrix& A);
    void update_settings(const Settings& settings) noexcept {
        ldl_.set_regularization(settings.dynamic_regularization_enable,
                                settings.dynamic_regularization_eps,
                                settings.dynamic_regularization_delta);
    }
    bool is_initialized() const noexcept { return initialized_; }

    LinearSolverInfo linear_solver_info() const;

    // Analytics accessors.
    std::size_t refinement_iterations() const { return refinement_iterations_; }
    std::size_t last_refinement_iterations() const { return last_refinement_iterations_; }
    std::size_t refactorizations() const { return refactorizations_; }
    std::size_t dynamic_regularizations() const { return dynamic_regularizations_; }
    double max_diagonal_regularizer() const { return max_diagonal_regularizer_; }
    double diagonal_regularizer() const { return diagonal_regularizer_; }
    std::size_t kkt_dim() const { return N_; }
    std::size_t kkt_nnz() const { return ldl_.nnz_A(); }
    const qdldl::QdldlFactorization& factorization() const { return ldl_; }

private:
    struct SparseMap {
        enum class Kind : std::uint8_t { Soc, GenPow } kind = Kind::Soc;
        std::uint32_t cone_idx = 0;
        std::vector<std::uint32_t> u, v;
        std::vector<std::uint32_t> p, q, r;
        std::uint32_t D[3] = {0, 0, 0};
        std::size_t pdim() const { return kind == Kind::Soc ? 2 : 3; }
    };

    struct LdlDataMap {
        std::vector<std::uint32_t> P, A, Hsblocks;
        std::vector<SparseMap> sparse_maps;
    };

    bool regularize_and_refactor(const Settings& settings, double maxdiag);
    bool iterative_refinement(const Settings& settings);
    double get_refine_error_permuted(std::vector<double>& e, const std::vector<double>& xi) const;

    std::size_t m_ = 0;
    std::size_t n_ = 0;
    std::size_t p_ = 0;
    std::size_t N_ = 0;

    std::vector<double> x_perm_, b_perm_, work1_, work2_;
    LdlDataMap map_;
    std::vector<double> Hsblocks_;
    std::vector<std::uint32_t> p_diag_idx_;
    std::vector<std::uint32_t> hs_diag_offsets_;
    bool hs_all_diag_ = true;
    bool has_genpow_ = false;
    double max_P_diag_ = 0.0;
    qdldl::QdldlFactorization ldl_;
    bool initialized_ = false;
    double diagonal_regularizer_ = 0.0;

    std::size_t refinement_iterations_ = 0;
    std::size_t last_refinement_iterations_ = 0;
    std::size_t refactorizations_ = 0;
    std::size_t dynamic_regularizations_ = 0;
    double max_diagonal_regularizer_ = 0.0;
};

}  // namespace clarabel
