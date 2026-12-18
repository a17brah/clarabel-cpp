#include "kkt/direct_ldl.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "algebra/scalar.hpp"
#include "algebra/vecops.hpp"

namespace clarabel {

namespace {

struct ConeExpansionInfo {
    bool sparse_soc = false;
    bool sparse_genpow = false;
    std::size_t soc_dim = 0;
    std::size_t gp_dim1 = 0;
    std::size_t gp_dim2 = 0;
    bool any() const { return sparse_soc || sparse_genpow; }
    std::size_t pdim() const { return sparse_soc ? 2 : (sparse_genpow ? 3 : 0); }
};

ConeExpansionInfo expansion_info(const Cone& cone) {
    ConeExpansionInfo info;
    std::visit(
        [&](const auto& c) {
            using T = std::decay_t<decltype(c)>;
            if constexpr (std::is_same_v<T, SecondOrderCone>) {
                if (c.is_sparse_expandable()) {
                    info.sparse_soc = true;
                    info.soc_dim = c.dim();
                }
            } else if constexpr (std::is_same_v<T, GenPowerCone>) {
                info.sparse_genpow = true;
                info.gp_dim1 = c.dim1();
                info.gp_dim2 = c.dim2();
            }
        },
        cone);
    return info;
}

inline void write_scaled(double* CLARABEL_RESTRICT dst, const std::uint32_t* CLARABEL_RESTRICT idx,
                         const double* CLARABEL_RESTRICT src, std::size_t count, double scale) {
    std::size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        dst[idx[k]] = scale * src[k];
        dst[idx[k + 1]] = scale * src[k + 1];
        dst[idx[k + 2]] = scale * src[k + 2];
        dst[idx[k + 3]] = scale * src[k + 3];
    }
    for (; k < count; ++k) {
        dst[idx[k]] = scale * src[k];
    }
}

inline void scatter_perm(double* CLARABEL_RESTRICT dst, const std::uint32_t* CLARABEL_RESTRICT idx,
                         const double* CLARABEL_RESTRICT src, std::size_t count) {
    std::size_t j = 0;
    for (; j + 4 <= count; j += 4) {
        dst[idx[j]] = src[j];
        dst[idx[j + 1]] = src[j + 1];
        dst[idx[j + 2]] = src[j + 2];
        dst[idx[j + 3]] = src[j + 3];
    }
    for (; j < count; ++j) dst[idx[j]] = src[j];
}

inline void scatter_zero(double* CLARABEL_RESTRICT dst, const std::uint32_t* CLARABEL_RESTRICT idx,
                         std::size_t count) {
    std::size_t j = 0;
    for (; j + 4 <= count; j += 4) {
        dst[idx[j]] = 0.0;
        dst[idx[j + 1]] = 0.0;
        dst[idx[j + 2]] = 0.0;
        dst[idx[j + 3]] = 0.0;
    }
    for (; j < count; ++j) dst[idx[j]] = 0.0;
}

inline void gather_perm(double* CLARABEL_RESTRICT dst, const double* CLARABEL_RESTRICT src,
                        const std::uint32_t* CLARABEL_RESTRICT idx, std::size_t count) {
    std::size_t j = 0;
    for (; j + 4 <= count; j += 4) {
        dst[j] = src[idx[j]];
        dst[j + 1] = src[idx[j + 1]];
        dst[j + 2] = src[idx[j + 2]];
        dst[j + 3] = src[idx[j + 3]];
    }
    for (; j < count; ++j) dst[j] = src[idx[j]];
}

}  // namespace

DirectLDLKKTSolver::DirectLDLKKTSolver(const CscMatrix& P, const CscMatrix& A,
                                       const CompositeCone& cones, std::size_t m, std::size_t n,
                                       const Settings& settings)
    : m_(m), n_(n) {
    bool any_sparse = false;
    for (const Cone& c : cones.cones()) {
        if (std::holds_alternative<SecondOrderCone>(c)) {
            if (std::get<SecondOrderCone>(c).is_sparse_expandable()) {
                any_sparse = true;
                break;
            }
        } else if (std::holds_alternative<GenPowerCone>(c)) {
            any_sparse = true;
            break;
        }
    }
    std::vector<ConeExpansionInfo> einfo;
    p_ = 0;
    if (any_sparse) {
        einfo.resize(cones.size());
        for (std::size_t i = 0; i < cones.size(); ++i) {
            einfo[i] = expansion_info(cones.cones()[i]);
            p_ += einfo[i].pdim();
        }
    }
    N_ = n_ + m_ + p_;

    // Total number of Hs block entries.
    std::size_t total_hs = 0;
    if (!cones.block_offsets().empty()) {
        const auto& bo = cones.block_offsets();
        const auto& bs = cones.block_sizes();
        total_hs = bo.back() + bs.back();
    }

    // Build KKT column offsets directly in K.colptr (no separate `counts` alloc).
    CscMatrix K;
    K.nrows = N_;
    K.ncols = N_;
    K.colptr.assign(N_ + 1, 0);
    std::size_t* cnt = K.colptr.data() + 1;

    for (std::size_t j = 0; j < n_; ++j) {
        bool has_diag = false;
        for (std::size_t q = P.colptr[j]; q < P.colptr[j + 1]; ++q) {
            if (P.rowval[q] == j) has_diag = true;
        }
        cnt[j] = (P.colptr[j + 1] - P.colptr[j]) + (has_diag ? 0 : 1);
    }
    for (std::size_t j = 0; j < n_; ++j) {
        for (std::size_t q = A.colptr[j]; q < A.colptr[j + 1]; ++q) {
            const std::size_t k = A.rowval[q];
            if (k < m_) ++cnt[n_ + k];
        }
    }
    for (std::size_t i = 0; i < cones.size(); ++i) {
        const auto& r = cones.ranges()[i];
        const std::size_t d = r.stop - r.start;
        const std::size_t bs = cones.block_sizes()[i];
        if (bs == d) {
            for (std::size_t b = 0; b < d; ++b) cnt[n_ + r.start + b] += 1;
        } else {
            hs_all_diag_ = false;
            for (std::size_t b = 0; b < d; ++b) cnt[n_ + r.start + b] += b + 1;
        }
    }
    if (!hs_all_diag_) {
        hs_diag_offsets_.reserve(m_);
        for (std::size_t i = 0; i < cones.size(); ++i) {
            const auto& r = cones.ranges()[i];
            const std::size_t d = r.stop - r.start;
            const std::size_t base = cones.block_offsets()[i];
            const std::size_t bs = cones.block_sizes()[i];
            if (bs == d) {
                for (std::size_t b = 0; b < d; ++b) {
                    hs_diag_offsets_.push_back(static_cast<std::uint32_t>(base + b));
                }
            } else {
                for (std::size_t b = 0; b < d; ++b) {
                    hs_diag_offsets_.push_back(
                        static_cast<std::uint32_t>(base + b * (b + 1) / 2 + b));
                }
            }
        }
    }
    if (any_sparse) {
        std::size_t pcol = n_ + m_;
        for (std::size_t i = 0; i < cones.size(); ++i) {
            if (!einfo[i].any()) continue;
            if (einfo[i].sparse_soc) {
                const std::size_t d = einfo[i].soc_dim;
                cnt[pcol] = d + 1;
                cnt[pcol + 1] = d + 1;
                pcol += 2;
            } else {
                const std::size_t d1 = einfo[i].gp_dim1;
                const std::size_t d2 = einfo[i].gp_dim2;
                cnt[pcol] = d1 + 1;
                cnt[pcol + 1] = d2 + 1;
                cnt[pcol + 2] = d1 + d2 + 1;
                pcol += 3;
            }
        }
    }

    for (std::size_t j = 0; j < N_; ++j) K.colptr[j + 1] += K.colptr[j];
    K.rowval.resize(K.colptr[N_]);
    K.nzval.assign(K.colptr[N_], 0.0);

    map_.P.resize(P.nnz());
    map_.A.resize(A.nnz());
    map_.Hsblocks.resize(total_hs);
    struct TempSparseMap {
        SparseMap::Kind kind = SparseMap::Kind::Soc;
        std::uint32_t cone_idx = 0;
        std::vector<std::size_t> u, v, p, q, r;
        std::size_t D[3] = {0, 0, 0};
    };
    std::vector<TempSparseMap> temp_smaps;

    std::vector<std::size_t> next(K.colptr.begin(),
                                  K.colptr.begin() + static_cast<std::ptrdiff_t>(N_));

    // Columns 0..n-1: P (upper) plus a structural diagonal if missing.
    p_diag_idx_.reserve(n_);
    for (std::size_t j = 0; j < n_; ++j) {
        bool has_diag = false;
        for (std::size_t q = P.colptr[j]; q < P.colptr[j + 1]; ++q) {
            const std::size_t row = P.rowval[q];
            const std::size_t pos = next[j]++;
            K.rowval[pos] = row;
            K.nzval[pos] = P.nzval[q];
            map_.P[q] = static_cast<std::uint32_t>(pos);
            if (row == j) {
                has_diag = true;
                p_diag_idx_.push_back(static_cast<std::uint32_t>(q));
                const double a = std::abs(P.nzval[q]);
                if (a > max_P_diag_) max_P_diag_ = a;
            }
        }
        if (!has_diag) {
            const std::size_t pos = next[j]++;
            K.rowval[pos] = j;
            K.nzval[pos] = 0.0;
        }
    }

    // Columns n..n+m-1: A^T entries scattered in increasing column order j = 0..n-1,
    // which yields strictly sorted row indices without per-row allocations or sorting.
    for (std::size_t j = 0; j < n_; ++j) {
        for (std::size_t q = A.colptr[j]; q < A.colptr[j + 1]; ++q) {
            const std::size_t k = A.rowval[q];
            if (k < m_) {
                const std::size_t col = n_ + k;
                const std::size_t pos = next[col]++;
                K.rowval[pos] = j;
                K.nzval[pos] = A.nzval[q];
                map_.A[q] = static_cast<std::uint32_t>(pos);
            }
        }
    }

    // Columns n..n+m-1: Hs blocks on the diagonal.
    for (std::size_t i = 0; i < cones.size(); ++i) {
        const auto& r = cones.ranges()[i];
        const std::size_t d = r.stop - r.start;
        const std::size_t base = cones.block_offsets()[i];
        const std::size_t bs = cones.block_sizes()[i];
        if (bs == d) {
            for (std::size_t b = 0; b < d; ++b) {
                const std::size_t col = n_ + r.start + b;
                const std::size_t pos = next[col]++;
                K.rowval[pos] = col;
                map_.Hsblocks[base + b] = static_cast<std::uint32_t>(pos);
            }
        } else {
            for (std::size_t b = 0; b < d; ++b) {
                const std::size_t col = n_ + r.start + b;
                for (std::size_t a = 0; a <= b; ++a) {
                    const std::size_t pos = next[col]++;
                    K.rowval[pos] = n_ + r.start + a;
                    map_.Hsblocks[base + b * (b + 1) / 2 + a] = static_cast<std::uint32_t>(pos);
                }
            }
        }
    }

    // Extra columns for sparse cone expansions.
    if (any_sparse) {
        std::size_t pcol = n_ + m_;
        for (std::size_t i = 0; i < cones.size(); ++i) {
            if (!einfo[i].any()) continue;
            const auto& r = cones.ranges()[i];
            if (einfo[i].sparse_soc) {
                TempSparseMap sm;
                sm.kind = SparseMap::Kind::Soc;
                sm.cone_idx = static_cast<std::uint32_t>(i);
                const std::size_t d = einfo[i].soc_dim;
                sm.v.resize(d);
                sm.u.resize(d);
                for (std::size_t k = 0; k < d; ++k) {
                    const std::size_t pos = next[pcol]++;
                    K.rowval[pos] = n_ + r.start + k;
                    sm.v[k] = pos;
                }
                {
                    const std::size_t pos = next[pcol]++;
                    K.rowval[pos] = pcol;
                    sm.D[0] = pos;
                }
                for (std::size_t k = 0; k < d; ++k) {
                    const std::size_t pos = next[pcol + 1]++;
                    K.rowval[pos] = n_ + r.start + k;
                    sm.u[k] = pos;
                }
                {
                    const std::size_t pos = next[pcol + 1]++;
                    K.rowval[pos] = pcol + 1;
                    sm.D[1] = pos;
                }
                temp_smaps.push_back(std::move(sm));
                pcol += 2;
            } else {
                TempSparseMap sm;
                sm.kind = SparseMap::Kind::GenPow;
                sm.cone_idx = static_cast<std::uint32_t>(i);
                has_genpow_ = true;
                const std::size_t d1 = einfo[i].gp_dim1;
                const std::size_t d2 = einfo[i].gp_dim2;
                sm.q.resize(d1);
                sm.r.resize(d2);
                sm.p.resize(d1 + d2);
                for (std::size_t k = 0; k < d1; ++k) {
                    const std::size_t pos = next[pcol]++;
                    K.rowval[pos] = n_ + r.start + k;
                    sm.q[k] = pos;
                }
                {
                    const std::size_t pos = next[pcol]++;
                    K.rowval[pos] = pcol;
                    sm.D[0] = pos;
                }
                for (std::size_t k = 0; k < d2; ++k) {
                    const std::size_t pos = next[pcol + 1]++;
                    K.rowval[pos] = n_ + r.start + d1 + k;
                    sm.r[k] = pos;
                }
                {
                    const std::size_t pos = next[pcol + 1]++;
                    K.rowval[pos] = pcol + 1;
                    sm.D[1] = pos;
                }
                for (std::size_t k = 0; k < d1 + d2; ++k) {
                    const std::size_t pos = next[pcol + 2]++;
                    K.rowval[pos] = n_ + r.start + k;
                    sm.p[k] = pos;
                }
                {
                    const std::size_t pos = next[pcol + 2]++;
                    K.rowval[pos] = pcol + 2;
                    sm.D[2] = pos;
                }
                temp_smaps.push_back(std::move(sm));
                pcol += 3;
            }
        }
    }

    // Expected signs of D in LDL^T.
    std::vector<std::int8_t> dsigns(N_, 1);
    for (std::size_t i = n_; i < n_ + m_; ++i) dsigns[i] = -1;
    {
        std::size_t off = n_ + m_;
        for (const auto& sm : temp_smaps) {
            if (sm.kind == SparseMap::Kind::Soc) {
                dsigns[off] = -1;
                dsigns[off + 1] = 1;
                off += 2;
            } else {
                dsigns[off] = -1;
                dsigns[off + 1] = -1;
                dsigns[off + 2] = 1;
                off += 3;
            }
        }
    }

    qdldl::Settings opts;
    opts.logical = true;
    opts.has_dsigns = true;
    opts.dsigns = std::move(dsigns);
    opts.regularize_enable = settings.dynamic_regularization_enable;
    opts.regularize_eps = settings.dynamic_regularization_eps;
    opts.regularize_delta = settings.dynamic_regularization_delta;
    opts.amd_dense_scale = 1.5;
    initialized_ = ldl_.init(K, opts);
    if (!initialized_) return;

    // Pre-compose KKT indices with AtoPAPt so runtime updates write directly
    // into ldl_.triuA_nzval() without double indirection or a duplicate KKT matrix.
    const std::uint32_t* papt = ldl_.a_to_papt().data();
    for (std::uint32_t& v : map_.P) v = papt[v];
    for (std::uint32_t& v : map_.A) v = papt[v];
    for (std::uint32_t& v : map_.Hsblocks) v = papt[v];
    auto remap = [papt](const std::vector<std::size_t>& src, std::vector<std::uint32_t>& dst) {
        dst.resize(src.size());
        for (std::size_t i = 0; i < src.size(); ++i) dst[i] = papt[src[i]];
    };
    map_.sparse_maps.reserve(temp_smaps.size());
    for (const auto& tsm : temp_smaps) {
        SparseMap sm;
        sm.kind = tsm.kind;
        sm.cone_idx = tsm.cone_idx;
        remap(tsm.u, sm.u);
        remap(tsm.v, sm.v);
        remap(tsm.p, sm.p);
        remap(tsm.q, sm.q);
        remap(tsm.r, sm.r);
        for (std::size_t k = 0; k < sm.pdim(); ++k) sm.D[k] = papt[tsm.D[k]];
        map_.sparse_maps.push_back(std::move(sm));
    }

    x_perm_.assign(N_, 0.0);
    b_perm_.assign(N_, 0.0);
    work1_.assign(N_, 0.0);
    work2_.assign(N_, 0.0);
    Hsblocks_.assign(total_hs, 0.0);
}

bool DirectLDLKKTSolver::update(const CompositeCone& cones, const Settings& settings) {
    cones.get_Hs(Hsblocks_);

    double* CLARABEL_RESTRICT ax = ldl_.triuA_nzval();
    const double* CLARABEL_RESTRICT hs = Hsblocks_.data();
    {
        const std::uint32_t* CLARABEL_RESTRICT hs_map = map_.Hsblocks.data();
        const std::size_t nhs = Hsblocks_.size();
        std::size_t i = 0;
        for (; i + 4 <= nhs; i += 4) {
            ax[hs_map[i]] = -hs[i];
            ax[hs_map[i + 1]] = -hs[i + 1];
            ax[hs_map[i + 2]] = -hs[i + 2];
            ax[hs_map[i + 3]] = -hs[i + 3];
        }
        for (; i < nhs; ++i) ax[hs_map[i]] = -hs[i];
    }

    double maxdiag = max_P_diag_;
    if (hs_all_diag_) {
        const double max_hs = simd::norm_inf(Hsblocks_);
        if (!(max_hs <= maxdiag)) maxdiag = max_hs;
    } else {
        for (std::uint32_t off : hs_diag_offsets_) {
            const double a = std::abs(hs[off]);
            if (!(a <= maxdiag)) maxdiag = a;
        }
    }

    // Update sparse cone expansion entries directly into permuted triuA_ in one pass.
    if (!map_.sparse_maps.empty()) {
        if (has_genpow_ && 1.0 > maxdiag) maxdiag = 1.0;
        for (const SparseMap& sm : map_.sparse_maps) {
            if (sm.kind == SparseMap::Kind::Soc) {
                const auto& c = std::get<SecondOrderCone>(cones.cones()[sm.cone_idx]);
                const double eta2 = c.eta() * c.eta();
                const double neg_eta2 = -eta2;
                if (eta2 > maxdiag) maxdiag = eta2;
                const auto& su = c.sparse_u();
                const auto& sv = c.sparse_v();
                write_scaled(ax, sm.u.data(), su.data(), su.size(), neg_eta2);
                write_scaled(ax, sm.v.data(), sv.data(), sv.size(), neg_eta2);
                ax[sm.D[0]] = neg_eta2;
                ax[sm.D[1]] = eta2;
            } else {
                const auto& c = std::get<GenPowerCone>(cones.cones()[sm.cone_idx]);
                const double neg_sqrt_mu = -std::sqrt(c.mu());
                const auto& sq = c.sparse_q();
                const auto& sr = c.sparse_r();
                const auto& sp = c.sparse_p();
                write_scaled(ax, sm.q.data(), sq.data(), sq.size(), neg_sqrt_mu);
                write_scaled(ax, sm.r.data(), sr.data(), sr.size(), neg_sqrt_mu);
                write_scaled(ax, sm.p.data(), sp.data(), sp.size(), neg_sqrt_mu);
                ax[sm.D[0]] = -1.0;
                ax[sm.D[1]] = -1.0;
                ax[sm.D[2]] = 1.0;
            }
        }
    }

    return regularize_and_refactor(settings, maxdiag);
}

void DirectLDLKKTSolver::setrhs(std::span<const double> rhsx, std::span<const double> rhsz) {
    assert(rhsx.empty() || rhsx.size() == n_);
    assert(rhsz.empty() || rhsz.size() == m_);
    double* CLARABEL_RESTRICT bp = b_perm_.data();
    const std::uint32_t* CLARABEL_RESTRICT iperm = ldl_.iperm32().data();

    if (!rhsx.empty()) {
        scatter_perm(bp, iperm, rhsx.data(), n_);
    } else {
        scatter_zero(bp, iperm, n_);
    }
    if (!rhsz.empty()) {
        scatter_perm(bp, iperm + n_, rhsz.data(), m_);
    } else {
        scatter_zero(bp, iperm + n_, m_);
    }
    if (p_ > 0) {
        scatter_zero(bp, iperm + n_ + m_, p_);
    }
}

bool DirectLDLKKTSolver::solve(std::span<double> lhsx, std::span<double> lhsz,
                               const Settings& settings) {
    assert(lhsx.empty() || lhsx.size() == n_);
    assert(lhsz.empty() || lhsz.size() == m_);
    ldl_.solve_permuted(x_perm_.data(), b_perm_.data());
    last_refinement_iterations_ = 0;
    bool is_success;
    if (settings.iterative_refinement_enable) {
        is_success = iterative_refinement(settings);
    } else {
        is_success = simd::all_finite(x_perm_);
    }
    if (is_success) {
        const double* CLARABEL_RESTRICT xp = x_perm_.data();
        const std::uint32_t* CLARABEL_RESTRICT iperm = ldl_.iperm32().data();
        if (!lhsx.empty()) {
            gather_perm(lhsx.data(), xp, iperm, n_);
        }
        if (!lhsz.empty()) {
            gather_perm(lhsz.data(), xp, iperm + n_, m_);
        }
    }
    return is_success;
}

void DirectLDLKKTSolver::update_P(const CscMatrix& P) {
    double* CLARABEL_RESTRICT ax = ldl_.triuA_nzval();
    const std::uint32_t* CLARABEL_RESTRICT idx = map_.P.data();
    const double* CLARABEL_RESTRICT vals = P.nzval.data();
    const std::size_t nnz = P.nnz();
    for (std::size_t q = 0; q < nnz; ++q) ax[idx[q]] = vals[q];

    double max_p = 0.0;
    for (std::uint32_t q : p_diag_idx_) {
        const double a = std::abs(vals[q]);
        if (a > max_p) max_p = a;
    }
    max_P_diag_ = max_p;
}

void DirectLDLKKTSolver::update_A(const CscMatrix& A) {
    double* CLARABEL_RESTRICT ax = ldl_.triuA_nzval();
    const std::uint32_t* CLARABEL_RESTRICT idx = map_.A.data();
    const double* CLARABEL_RESTRICT vals = A.nzval.data();
    const std::size_t nnz = A.nnz();
    for (std::size_t q = 0; q < nnz; ++q) ax[idx[q]] = vals[q];
}

bool DirectLDLKKTSolver::regularize_and_refactor(const Settings& settings, double maxdiag) {
    double static_reg_eps = 0.0;
    if (settings.static_regularization_enable) {
        static_reg_eps = settings.static_regularization_constant +
                         settings.static_regularization_proportional * maxdiag;
        diagonal_regularizer_ = static_reg_eps;
        if (static_reg_eps > max_diagonal_regularizer_) {
            max_diagonal_regularizer_ = static_reg_eps;
        }
    } else {
        diagonal_regularizer_ = 0.0;
    }
    const bool ok = ldl_.refactor(static_reg_eps);
    ++refactorizations_;
    dynamic_regularizations_ += ldl_.regularize_count();
    return ok;
}

double DirectLDLKKTSolver::get_refine_error_permuted(std::vector<double>& e,
                                                     const std::vector<double>& xi) const {
    ldl_.symv_residual_permuted(e.data(), b_perm_.data(), xi.data());
    return simd::norm_inf(std::span<const double>(e.data(), N_));
}

bool DirectLDLKKTSolver::iterative_refinement(const Settings& settings) {
    const double reltol = settings.iterative_refinement_reltol;
    const double abstol = settings.iterative_refinement_abstol;
    const std::uint32_t maxiter = settings.iterative_refinement_max_iter;
    const double stopratio = settings.iterative_refinement_stop_ratio;

    double norme = get_refine_error_permuted(work1_, x_perm_);
    if (!std::isfinite(norme)) return false;
    if (norme <= abstol) return true;

    const double normb = simd::norm_inf(std::span<const double>(b_perm_.data(), N_));
    const double tol = abstol + reltol * normb;

    for (std::uint32_t it = 0; it < maxiter; ++it) {
        if (norme <= tol) break;
        const double lastnorme = norme;
        ldl_.solve_permuted(work1_.data(), work1_.data());
        ++last_refinement_iterations_;
        ++refinement_iterations_;
        simd::waxpby(1.0, x_perm_, 1.0, work1_, work2_);
        norme = get_refine_error_permuted(work1_, work2_);
        if (!std::isfinite(norme)) return false;
        const double improved_ratio = lastnorme / norme;
        if (improved_ratio < stopratio) {
            if (improved_ratio > 1.0) x_perm_.swap(work2_);
            break;
        }
        x_perm_.swap(work2_);
    }
    return true;
}

LinearSolverInfo DirectLDLKKTSolver::linear_solver_info() const {
    LinearSolverInfo info;
    info.name = "qdldl";
    info.n = N_;
    info.nnz_L = ldl_.nnz_L();
    info.nnz_A = ldl_.nnz_A();
    info.positive_inertia = ldl_.positive_inertia();
    info.regularize_count = ldl_.regularize_count();
    info.amd_lnz = ldl_.amd_info().lnz;
    info.amd_n_dense = ldl_.amd_info().n_dense;
    info.amd_n_cmp_a = ldl_.amd_info().n_cmp_a;
    info.amd_flops_ldl = ldl_.amd_info().n_mult_subs_ldl;
    return info;
}

}  // namespace clarabel
