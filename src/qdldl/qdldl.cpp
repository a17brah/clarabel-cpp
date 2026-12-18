#include "qdldl/qdldl.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "algebra/simd_dispatch.hpp"
#include "qdldl/amd.hpp"

namespace clarabel::qdldl {

namespace {

constexpr std::uint32_t kInvalidIdx = std::numeric_limits<std::uint32_t>::max();

bool invert_perm(const std::vector<std::size_t>& p, std::vector<std::uint32_t>& perm_out,
                 std::vector<std::uint32_t>& inv_out) {
    const std::size_t n = p.size();
    perm_out.resize(n);
    inv_out.assign(n, 0);
    std::vector<std::uint8_t> seen(n, 0);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t j = p[i];
        if (j >= n || seen[j]) return false;
        seen[j] = 1;
        perm_out[i] = static_cast<std::uint32_t>(j);
        inv_out[j] = static_cast<std::uint32_t>(i);
    }
    return true;
}

void permute_symmetric(const CscMatrix& A, const std::vector<std::uint32_t>& iperm,
                       std::vector<std::uint32_t>& Ap, std::vector<std::uint32_t>& Ai,
                       std::vector<double>& Ax, std::vector<std::uint32_t>& offdiag_end,
                       std::vector<std::uint32_t>& AtoPAPt) {
    const std::size_t n = A.nrows;
    AtoPAPt.assign(A.nnz(), 0);
    if (n == 0) {
        Ap.assign(1, 0);
        Ai.clear();
        Ax.clear();
        offdiag_end.clear();
        return;
    }
    std::vector<std::uint32_t> work(2 * n, 0);
    std::uint32_t* off_counts = work.data();
    std::uint32_t* diag_counts = work.data() + n;

    for (std::size_t colA = 0; colA < n; ++colA) {
        const std::uint32_t colP = iperm[colA];
        for (std::size_t p = A.colptr[colA]; p < A.colptr[colA + 1]; ++p) {
            const std::size_t rowA = A.rowval[p];
            if (rowA < colA) {
                const std::uint32_t rowP = iperm[rowA];
                ++off_counts[std::max(rowP, colP)];
            } else if (rowA == colA) {
                ++diag_counts[colP];
            }
        }
    }

    Ap.resize(n + 1);
    offdiag_end.resize(n);

    std::uint32_t acc = 0;
    for (std::size_t k = 0; k < n; ++k) {
        Ap[k] = acc;
        const std::uint32_t off_end = acc + off_counts[k];
        offdiag_end[k] = off_end;
        acc = off_end + diag_counts[k];
    }
    Ap[n] = acc;
    Ai.resize(acc);
    Ax.resize(acc);

    work.resize(2 * n + acc);
    std::uint32_t* next_off = work.data();
    std::uint32_t* next_diag = work.data() + n;
    std::uint32_t* orig_src = work.data() + 2 * n;
    std::memcpy(next_off, Ap.data(), n * sizeof(std::uint32_t));
    std::memcpy(next_diag, offdiag_end.data(), n * sizeof(std::uint32_t));

    for (std::size_t colA = 0; colA < n; ++colA) {
        const std::uint32_t colP = iperm[colA];
        for (std::size_t p = A.colptr[colA]; p < A.colptr[colA + 1]; ++p) {
            const std::size_t rowA = A.rowval[p];
            if (rowA < colA) {
                const std::uint32_t rowP = iperm[rowA];
                const std::uint32_t col_idx = std::max(colP, rowP);
                const std::uint32_t pos = next_off[col_idx]++;
                Ai[pos] = std::min(colP, rowP);
                Ax[pos] = A.nzval[p];
                AtoPAPt[p] = pos;
                orig_src[pos] = static_cast<std::uint32_t>(p);
            } else if (rowA == colA) {
                const std::uint32_t pos = next_diag[colP]++;
                Ai[pos] = colP;
                Ax[pos] = A.nzval[p];
                AtoPAPt[p] = pos;
            }
        }
    }

    // Sort off-diagonal rows within each column of PAP^T ascending so symv,
    // etree, and symbolic factorization traverse sorted indices and detect
    // contiguous runs in O(1).
    struct SortItem {
        std::uint32_t row;
        std::uint32_t src;
        double val;
    };
    std::vector<SortItem> sort_buf;
    for (std::size_t k = 0; k < n; ++k) {
        const std::uint32_t a0 = Ap[k];
        const std::uint32_t a1 = offdiag_end[k];
        const std::uint32_t len = a1 - a0;
        if (len <= 1) continue;
        bool sorted = true;
        for (std::uint32_t p = a0 + 1; p < a1; ++p) {
            if (Ai[p] < Ai[p - 1]) {
                sorted = false;
                break;
            }
        }
        if (sorted) continue;
        sort_buf.resize(len);
        for (std::uint32_t t = 0; t < len; ++t) {
            const std::uint32_t pos = a0 + t;
            sort_buf[t] = {.row = Ai[pos], .src = orig_src[pos], .val = Ax[pos]};
        }
        if (len <= 24) {
            for (std::uint32_t i = 1; i < len; ++i) {
                const SortItem key = sort_buf[i];
                std::uint32_t j = i;
                while (j > 0 && sort_buf[j - 1].row > key.row) {
                    sort_buf[j] = sort_buf[j - 1];
                    --j;
                }
                sort_buf[j] = key;
            }
        } else {
            std::sort(sort_buf.begin(), sort_buf.end(),
                      [](const SortItem& lhs, const SortItem& rhs) { return lhs.row < rhs.row; });
        }
        for (std::uint32_t t = 0; t < len; ++t) {
            const std::uint32_t pos = a0 + t;
            Ai[pos] = sort_buf[t].row;
            Ax[pos] = sort_buf[t].val;
            AtoPAPt[sort_buf[t].src] = pos;
        }
    }
}

void compute_etree(std::size_t n, const std::vector<std::uint32_t>& Ap,
                   const std::vector<std::uint32_t>& offdiag_end,
                   const std::vector<std::uint32_t>& Ai, std::uint32_t* Lnz, std::uint32_t* etree,
                   std::uint32_t* work) {
    std::fill_n(work, n, 0);
    std::fill_n(Lnz, n, 0);
    std::fill_n(etree, n, kInvalidIdx);
    for (std::size_t j = 0; j < n; ++j) {
        const auto uj = static_cast<std::uint32_t>(j);
        work[j] = uj;
        for (std::uint32_t p = Ap[j]; p < offdiag_end[j]; ++p) {
            std::uint32_t i = Ai[p];
            while (work[i] != uj) {
                if (etree[i] == kInvalidIdx) etree[i] = uj;
                ++Lnz[i];
                work[i] = uj;
                i = etree[i];
            }
        }
    }
}

}  // namespace

bool QdldlFactorization::init(const CscMatrix& Ain, const Settings& opts) {
    if (!Ain.check_format()) return false;
    if (!Ain.is_square()) return false;
    if (!Ain.is_triu()) return false;
    if (!opts.regularize_enable) {
        for (std::size_t j = 0; j < Ain.ncols; ++j) {
            if (!(Ain.colptr[j] < Ain.colptr[j + 1])) return false;
        }
    }

    const std::size_t n = Ain.nrows;
    n_ = n;
    regularize_enable_ = opts.regularize_enable;
    regularize_eps_ = opts.regularize_eps;
    regularize_delta_ = opts.regularize_delta;
    is_symbolic_ = opts.logical;

    if (opts.has_dsigns && opts.dsigns.size() != n) return false;

    if (opts.has_perm) {
        if (opts.perm.size() != n || !invert_perm(opts.perm, perm_, iperm_)) return false;
        amd_info_ = amd::Info{};
    } else {
        amd::OrderResult res = amd::order(n, Ain.colptr, Ain.rowval, 10.0 * opts.amd_dense_scale);
        perm_.resize(n);
        iperm_.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            perm_[i] = static_cast<std::uint32_t>(res.perm[i]);
            iperm_[i] = static_cast<std::uint32_t>(res.iperm[i]);
        }
        amd_info_ = res.info;
    }

    permute_symmetric(Ain, iperm_, Ap_, Ai_, Ax_, offdiag_end_, AtoPAPt_);

    dsigns_.assign(n, 1.0);
    if (opts.has_dsigns) {
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t orig = perm_[i];
            dsigns_[i] = static_cast<double>(opts.dsigns[orig]);
        }
    }

    if (!factor_symbolic()) return false;

    Dinv_.assign(n, 0.0);
    y_vals_.assign(n, 0.0);
    fwork_.assign(n, 0.0);

    if (opts.logical) {
        std::fill(Lx_.begin(), Lx_.end(), 1.0);
        positive_inertia_ = 0;
        regularize_count_ = 0;
        is_symbolic_ = true;
        return true;
    }

    is_symbolic_ = false;
    return factor_numeric(0.0);
}

bool QdldlFactorization::factor_symbolic() {
    const std::size_t n = n_;
    if (n == 0) {
        Lp_.assign(1, 0);
        Li_.clear();
        Lx_.clear();
        row_col_ptr_.assign(1, 0);
        row_entries_.clear();
        return true;
    }

    std::vector<std::uint32_t> sym_work(6 * n);
    std::uint32_t* Lnz = sym_work.data();
    std::uint32_t* etree = sym_work.data() + n;
    std::uint32_t* tree_work = sym_work.data() + 2 * n;
    compute_etree(n, Ap_, offdiag_end_, Ai_, Lnz, etree, tree_work);

    Lp_.resize(n + 1);
    std::uint32_t acc = 0;
    for (std::size_t j = 0; j < n; ++j) {
        Lp_[j] = acc;
        acc += Lnz[j];
    }
    Lp_[n] = acc;

    Li_.assign(acc, 0);
    Lx_.assign(acc, 0.0);
    row_col_ptr_.resize(n + 1);
    row_entries_.resize(acc);

    std::vector<std::uint8_t> y_markers(n, 0);
    std::uint32_t* y_idx = sym_work.data() + 2 * n;
    std::uint32_t* elim_buffer = sym_work.data() + 3 * n;
    std::uint32_t* next_colspace = sym_work.data() + 4 * n;
    std::memcpy(next_colspace, Lp_.data(), n * sizeof(std::uint32_t));

    row_col_ptr_[0] = 0;
    row_col_ptr_[1] = 0;
    std::uint32_t row_pos = 0;

    for (std::uint32_t k = 1; k < static_cast<std::uint32_t>(n); ++k) {
        std::uint32_t nnz_y = 0;
        const std::uint32_t a0 = Ap_[k];
        const std::uint32_t a1 = offdiag_end_[k];
        for (std::uint32_t i = a0; i < a1; ++i) {
            const std::uint32_t bidx = Ai_[i];
            if (y_markers[bidx] == 0) {
                y_markers[bidx] = 1;
                elim_buffer[0] = bidx;
                std::uint32_t nnz_e = 1;
                std::uint32_t next_idx = etree[bidx];
                while (next_idx != kInvalidIdx && next_idx < k) {
                    if (y_markers[next_idx] != 0) break;
                    y_markers[next_idx] = 1;
                    elim_buffer[nnz_e++] = next_idx;
                    next_idx = etree[next_idx];
                }
                while (nnz_e != 0) {
                    --nnz_e;
                    y_idx[nnz_y++] = elim_buffer[nnz_e];
                }
            }
        }

        for (std::uint32_t ii = nnz_y; ii-- > 0;) {
            const std::uint32_t cidx = y_idx[ii];
            const std::uint32_t tmp_idx = next_colspace[cidx]++;
            Li_[tmp_idx] = k;
            row_entries_[row_pos] = {.cidx = cidx, .lpos = tmp_idx};
            ++row_pos;
            y_markers[cidx] = 0;
        }
        row_col_ptr_[k + 1] = row_pos;
    }
    use_contig_L_ = false;
    use_contig_A_ = false;
    if (n > 0) {
        std::size_t contig_l = 0;
        for (std::size_t j = 0; j < n; ++j) {
            const std::uint32_t p0 = Lp_[j];
            const std::uint32_t p1 = Lp_[j + 1];
            const std::uint32_t len = p1 - p0;
            if (len >= 8 && (Li_[p1 - 1] - Li_[p0]) == (len - 1)) contig_l += len;
        }
        use_contig_L_ = (contig_l * 8 >= static_cast<std::size_t>(acc));

        std::size_t contig_a = 0;
        const std::uint32_t nnz_a = Ap_[n];
        for (std::size_t j = 0; j < n; ++j) {
            const std::uint32_t p0 = Ap_[j];
            const std::uint32_t p1 = offdiag_end_[j];
            const std::uint32_t len = p1 - p0;
            if (len >= 8 && (Ai_[p1 - 1] - Ai_[p0]) == (len - 1)) contig_a += len;
        }
        use_contig_A_ = (contig_a * 8 >= static_cast<std::size_t>(nnz_a));
    }
    return true;
}

struct QdldlKernels {
    struct Scalar {
#define CLARABEL_QDLDL_ATTR
#define CLARABEL_QDLDL_CONTIG 0
#include "qdldl/qdldl_kernels.inl"
#undef CLARABEL_QDLDL_CONTIG
#undef CLARABEL_QDLDL_ATTR
    };

#if CLARABEL_HAS_X86_DISPATCH
    struct Avx2Sparse {
#define CLARABEL_QDLDL_ATTR __attribute__((target("avx2,fma")))
#define CLARABEL_QDLDL_CONTIG 0
#include "qdldl/qdldl_kernels.inl"
#undef CLARABEL_QDLDL_CONTIG
#undef CLARABEL_QDLDL_ATTR
    };

    struct Avx2Contig {
#define CLARABEL_QDLDL_ATTR __attribute__((target("avx2,fma")))
#define CLARABEL_QDLDL_CONTIG 1
#include "qdldl/qdldl_kernels.inl"
#undef CLARABEL_QDLDL_CONTIG
#undef CLARABEL_QDLDL_ATTR
    };
#endif
};

namespace {

struct QdldlKernelTable {
    bool (*factor_numeric)(QdldlFactorization&, double);
    void (*solve_permuted)(const QdldlFactorization&, double*, const double*);
    void (*symv_residual_permuted)(const QdldlFactorization&, double*, const double*,
                                   const double*);
};

constexpr QdldlKernelTable make_qdldl_scalar_table() noexcept {
    return {
        .factor_numeric = &QdldlKernels::Scalar::factor_numeric,
        .solve_permuted = &QdldlKernels::Scalar::solve_permuted,
        .symv_residual_permuted = &QdldlKernels::Scalar::symv_residual_permuted,
    };
}

#if CLARABEL_HAS_X86_DISPATCH
constexpr QdldlKernelTable make_qdldl_avx2_sparse_table() noexcept {
    return {
        .factor_numeric = &QdldlKernels::Avx2Sparse::factor_numeric,
        .solve_permuted = &QdldlKernels::Avx2Sparse::solve_permuted,
        .symv_residual_permuted = &QdldlKernels::Avx2Sparse::symv_residual_permuted,
    };
}

constexpr QdldlKernelTable make_qdldl_avx2_contig_table() noexcept {
    return {
        .factor_numeric = &QdldlKernels::Avx2Contig::factor_numeric,
        .solve_permuted = &QdldlKernels::Avx2Contig::solve_permuted,
        .symv_residual_permuted = &QdldlKernels::Avx2Contig::symv_residual_permuted,
    };
}
#endif

constinit QdldlKernelTable g_qdldl_sparse = make_qdldl_scalar_table();
constinit QdldlKernelTable g_qdldl_contig = make_qdldl_scalar_table();

#if CLARABEL_HAS_X86_DISPATCH
struct QdldlDispatchInit {
    QdldlDispatchInit() {
        if (detail::cpu_has_avx2_fma()) {
            g_qdldl_sparse = make_qdldl_avx2_sparse_table();
            g_qdldl_contig = make_qdldl_avx2_contig_table();
        }
    }
};
const QdldlDispatchInit g_qdldl_dispatch_init;
#endif

}  // namespace

bool QdldlFactorization::factor_numeric(double static_reg_eps) {
    return (use_contig_L_ ? g_qdldl_contig : g_qdldl_sparse).factor_numeric(*this, static_reg_eps);
}

void QdldlFactorization::update_values(std::span<const std::size_t> indices,
                                       std::span<const double> values) {
    double* CLARABEL_RESTRICT nzval = Ax_.data();
    const std::uint32_t* CLARABEL_RESTRICT map = AtoPAPt_.data();
    const std::size_t* CLARABEL_RESTRICT idx = indices.data();
    const double* CLARABEL_RESTRICT vals = values.data();
    const std::size_t m = indices.size();
    for (std::size_t i = 0; i < m; ++i) {
        nzval[map[idx[i]]] = vals[i];
    }
}

void QdldlFactorization::scale_values(std::span<const std::size_t> indices, double scale) {
    double* CLARABEL_RESTRICT nzval = Ax_.data();
    const std::uint32_t* CLARABEL_RESTRICT map = AtoPAPt_.data();
    for (std::size_t idx : indices) nzval[map[idx]] *= scale;
}

void QdldlFactorization::offset_values(std::span<const std::size_t> indices, double offset,
                                       std::span<const std::int8_t> signs) {
    assert(indices.size() == signs.size());
    double* CLARABEL_RESTRICT nzval = Ax_.data();
    const std::uint32_t* CLARABEL_RESTRICT map = AtoPAPt_.data();
    for (std::size_t i = 0; i < indices.size(); ++i) {
        if (signs[i] > 0) {
            nzval[map[indices[i]]] += offset;
        } else if (signs[i] < 0) {
            nzval[map[indices[i]]] -= offset;
        }
    }
}

bool QdldlFactorization::refactor(double static_reg_eps) {
    is_symbolic_ = false;
    return factor_numeric(static_reg_eps);
}

void QdldlFactorization::solve_permuted(double* x, const double* b) const {
    (use_contig_L_ ? g_qdldl_contig : g_qdldl_sparse).solve_permuted(*this, x, b);
}

void QdldlFactorization::symv_residual_permuted(double* CLARABEL_RESTRICT e,
                                                const double* CLARABEL_RESTRICT b,
                                                const double* CLARABEL_RESTRICT x) const {
    (use_contig_A_ ? g_qdldl_contig : g_qdldl_sparse).symv_residual_permuted(*this, e, b, x);
}

double QdldlFactorization::max_abs_diag() const {
    const std::size_t n = n_;
    const double* CLARABEL_RESTRICT Ax = Ax_.data();
    const std::uint32_t* CLARABEL_RESTRICT Ap = Ap_.data();
    const std::uint32_t* CLARABEL_RESTRICT offdiag_end = offdiag_end_.data();
    double m = 0.0;
    for (std::size_t k = 0; k < n; ++k) {
        const std::uint32_t p1 = offdiag_end[k];
        if (p1 < Ap[k + 1]) {
            const double a = std::abs(Ax[p1]);
            if (a > m) m = a;
        }
    }
    return m;
}

void QdldlFactorization::solve(std::span<double> x, std::span<const double> b) const {
    assert(!is_symbolic_);
    assert(b.size() == n_ && x.size() == n_);
    const std::size_t n = n_;
    if (n == 0) return;
    double* CLARABEL_RESTRICT fw = fwork_.data();
    const double* CLARABEL_RESTRICT bp = b.data();
    const std::uint32_t* CLARABEL_RESTRICT perm = perm_.data();
    for (std::size_t i = 0; i < n; ++i) fw[i] = bp[perm[i]];

    solve_permuted(fw, fw);

    double* CLARABEL_RESTRICT xp = x.data();
    for (std::size_t i = 0; i < n; ++i) xp[perm[i]] = fw[i];
}

}  // namespace clarabel::qdldl
