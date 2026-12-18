#include "clarabel/csc.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "algebra/scalar.hpp"

namespace clarabel {

CscMatrix::CscMatrix(std::size_t m, std::size_t n, std::vector<std::size_t> cp,
                     std::vector<std::size_t> rv, std::vector<double> v)
    : nrows(m), ncols(n), colptr(std::move(cp)), rowval(std::move(rv)), nzval(std::move(v)) {}

CscMatrix CscMatrix::zeros(std::size_t m, std::size_t n) {
    CscMatrix out;
    out.nrows = m;
    out.ncols = n;
    out.colptr.assign(n + 1, 0);
    return out;
}

CscMatrix CscMatrix::identity(std::size_t n) {
    CscMatrix out;
    out.nrows = n;
    out.ncols = n;
    out.colptr.resize(n + 1);
    out.rowval.resize(n);
    out.nzval.assign(n, 1.0);
    for (std::size_t j = 0; j <= n; ++j) out.colptr[j] = j;
    for (std::size_t j = 0; j < n; ++j) out.rowval[j] = j;
    return out;
}

CscMatrix CscMatrix::spalloc(std::size_t m, std::size_t n, std::size_t nnz) {
    CscMatrix out;
    out.nrows = m;
    out.ncols = n;
    out.colptr.assign(n + 1, 0);
    out.rowval.assign(nnz, 0);
    out.nzval.assign(nnz, 0.0);
    return out;
}

CscMatrix CscMatrix::from_triplets(std::size_t m, std::size_t n, std::span<const Triplet> trips) {
    std::vector<Triplet> sorted(trips.begin(), trips.end());
    std::stable_sort(sorted.begin(), sorted.end(), [](const Triplet& a, const Triplet& b) {
        if (a.col != b.col) return a.col < b.col;
        return a.row < b.row;
    });
    CscMatrix out;
    out.nrows = m;
    out.ncols = n;
    out.colptr.assign(n + 1, 0);
    for (const auto& t : sorted) {
        if (t.col >= n || t.row >= m) {
            throw std::out_of_range("CscMatrix::from_triplets: index out of range");
        }
        out.colptr[t.col + 1]++;
    }
    for (std::size_t j = 0; j < n; ++j) out.colptr[j + 1] += out.colptr[j];
    out.rowval.reserve(sorted.size());
    out.nzval.reserve(sorted.size());
    for (const auto& t : sorted) {
        out.rowval.push_back(t.row);
        out.nzval.push_back(t.value);
    }
    // Merge duplicates in place.
    std::vector<std::size_t> new_colptr(n + 1, 0);
    std::vector<std::size_t> new_rowval;
    std::vector<double> new_nzval;
    new_rowval.reserve(out.rowval.size());
    new_nzval.reserve(out.nzval.size());
    for (std::size_t j = 0; j < n; ++j) {
        new_colptr[j] = new_rowval.size();
        for (std::size_t p = out.colptr[j]; p < out.colptr[j + 1]; ++p) {
            if (new_rowval.size() > new_colptr[j] && new_rowval.back() == out.rowval[p]) {
                new_nzval.back() += out.nzval[p];
            } else {
                new_rowval.push_back(out.rowval[p]);
                new_nzval.push_back(out.nzval[p]);
            }
        }
    }
    new_colptr[n] = new_rowval.size();
    out.colptr = std::move(new_colptr);
    out.rowval = std::move(new_rowval);
    out.nzval = std::move(new_nzval);
    return out;
}

CscMatrix CscMatrix::from_dense_colmajor(std::span<const double> data, std::size_t m,
                                         std::size_t n) {
    if (m != 0 && n > std::numeric_limits<std::size_t>::max() / m) {
        throw std::invalid_argument("CscMatrix::from_dense_colmajor: dimension overflow");
    }
    if (data.size() != m * n) {
        throw std::invalid_argument("CscMatrix::from_dense_colmajor: dimension mismatch");
    }
    std::vector<Triplet> trips;
    trips.reserve(data.size());
    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t i = 0; i < m; ++i) {
            const double v = data[j * m + i];
            if (v != 0.0) trips.push_back({.row = i, .col = j, .value = v});
        }
    }
    return from_triplets(m, n, trips);
}

CscMatrix CscMatrix::from_rows(std::span<const double> rowmajor, std::size_t m, std::size_t n) {
    if (m != 0 && n > std::numeric_limits<std::size_t>::max() / m) {
        throw std::invalid_argument("CscMatrix::from_rows: dimension overflow");
    }
    if (rowmajor.size() != m * n) {
        throw std::invalid_argument("CscMatrix::from_rows: dimension mismatch");
    }
    std::vector<double> colmajor(m * n);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            colmajor[j * m + i] = rowmajor[i * n + j];
        }
    }
    return from_dense_colmajor(colmajor, m, n);
}

CscMatrix CscMatrix::vcat(const CscMatrix& top, const CscMatrix& bottom) {
    if (top.ncols != bottom.ncols) {
        throw std::invalid_argument("CscMatrix::vcat: column count mismatch");
    }
    CscMatrix out;
    out.nrows = top.nrows + bottom.nrows;
    out.ncols = top.ncols;
    out.colptr.resize(out.ncols + 1);
    out.rowval.reserve(top.nnz() + bottom.nnz());
    out.nzval.reserve(top.nnz() + bottom.nnz());
    out.colptr[0] = 0;
    for (std::size_t j = 0; j < out.ncols; ++j) {
        for (std::size_t p = top.colptr[j]; p < top.colptr[j + 1]; ++p) {
            out.rowval.push_back(top.rowval[p]);
            out.nzval.push_back(top.nzval[p]);
        }
        for (std::size_t p = bottom.colptr[j]; p < bottom.colptr[j + 1]; ++p) {
            out.rowval.push_back(bottom.rowval[p] + top.nrows);
            out.nzval.push_back(bottom.nzval[p]);
        }
        out.colptr[j + 1] = out.rowval.size();
    }
    return out;
}

bool CscMatrix::check_format() const {
    if (colptr.size() != ncols + 1) return false;
    if (colptr[0] != 0 || colptr[ncols] != rowval.size()) return false;
    if (rowval.size() != nzval.size()) return false;
    for (std::size_t j = 0; j < ncols; ++j) {
        if (colptr[j] > colptr[j + 1]) return false;
        for (std::size_t p = colptr[j]; p < colptr[j + 1]; ++p) {
            if (rowval[p] >= nrows) return false;
            if (p > colptr[j] && rowval[p] <= rowval[p - 1]) return false;
        }
    }
    return true;
}

bool CscMatrix::is_triu() const {
    for (std::size_t j = 0; j < ncols; ++j) {
        for (std::size_t p = colptr[j]; p < colptr[j + 1]; ++p) {
            if (rowval[p] > j) return false;
        }
    }
    return true;
}

bool CscMatrix::check_equal_sparsity(const CscMatrix& other) const {
    return nrows == other.nrows && ncols == other.ncols && colptr == other.colptr &&
           rowval == other.rowval;
}

std::pair<std::size_t, std::size_t> CscMatrix::index_to_coord(std::size_t idx) const {
    if (idx >= nzval.size() || colptr.size() != ncols + 1) {
        throw std::out_of_range("CscMatrix::index_to_coord: index out of range");
    }
    // Find the column containing idx.
    auto it = std::upper_bound(colptr.begin(), colptr.end(), idx);
    std::size_t col = static_cast<std::size_t>(it - colptr.begin()) - 1;
    return {rowval[idx], col};
}

CscMatrix CscMatrix::to_triu() const {
    CscMatrix out;
    out.nrows = nrows;
    out.ncols = ncols;
    out.colptr.assign(ncols + 1, 0);
    out.rowval.reserve(nnz());
    out.nzval.reserve(nnz());
    for (std::size_t j = 0; j < ncols; ++j) {
        for (std::size_t p = colptr[j]; p < colptr[j + 1]; ++p) {
            if (rowval[p] <= j) {
                out.rowval.push_back(rowval[p]);
                out.nzval.push_back(nzval[p]);
            }
        }
        out.colptr[j + 1] = out.rowval.size();
    }
    return out;
}

std::size_t CscMatrix::dropzeros() {
    bool any_zero = false;
    for (double v : nzval) {
        if (v == 0.0) {
            any_zero = true;
            break;
        }
    }
    if (!any_zero) return 0;

    std::size_t dropped = 0;
    std::size_t out = 0;
    std::vector<std::size_t> new_colptr(ncols + 1, 0);
    for (std::size_t j = 0; j < ncols; ++j) {
        new_colptr[j] = out;
        for (std::size_t p = colptr[j]; p < colptr[j + 1]; ++p) {
            if (nzval[p] != 0.0) {
                rowval[out] = rowval[p];
                nzval[out] = nzval[p];
                ++out;
            } else {
                ++dropped;
            }
        }
    }
    new_colptr[ncols] = out;
    rowval.resize(out);
    nzval.resize(out);
    colptr = std::move(new_colptr);
    return dropped;
}

CscMatrix CscMatrix::select_rows(const std::vector<bool>& keep) const {
    if (keep.size() != nrows) {
        throw std::invalid_argument("CscMatrix::select_rows: keep size mismatch");
    }
    std::vector<std::size_t> new_index(nrows, 0);
    std::size_t count = 0;
    for (std::size_t i = 0; i < nrows; ++i) {
        if (keep[i]) new_index[i] = count++;
    }
    CscMatrix out;
    out.nrows = count;
    out.ncols = ncols;
    out.colptr.assign(ncols + 1, 0);
    out.rowval.reserve(nnz());
    out.nzval.reserve(nnz());
    for (std::size_t j = 0; j < ncols; ++j) {
        for (std::size_t p = colptr[j]; p < colptr[j + 1]; ++p) {
            if (keep[rowval[p]]) {
                out.rowval.push_back(new_index[rowval[p]]);
                out.nzval.push_back(nzval[p]);
            }
        }
        out.colptr[j + 1] = out.rowval.size();
    }
    return out;
}

CscMatrix CscMatrix::transpose() const {
    CscMatrix out;
    out.nrows = ncols;
    out.ncols = nrows;
    out.colptr.assign(nrows + 1, 0);
    for (std::size_t r : rowval) out.colptr[r + 1]++;
    for (std::size_t i = 0; i < nrows; ++i) out.colptr[i + 1] += out.colptr[i];
    out.rowval.resize(nnz());
    out.nzval.resize(nnz());
    std::vector<std::size_t> next = out.colptr;
    for (std::size_t j = 0; j < ncols; ++j) {
        for (std::size_t p = colptr[j]; p < colptr[j + 1]; ++p) {
            const std::size_t pos = next[rowval[p]]++;
            out.rowval[pos] = j;
            out.nzval[pos] = nzval[p];
        }
    }
    // Sort row indices within each column of the transpose.
    std::vector<std::pair<std::size_t, double>> tmp;
    for (std::size_t i = 0; i < nrows; ++i) {
        const std::size_t b = out.colptr[i];
        const std::size_t e = out.colptr[i + 1];
        tmp.clear();
        for (std::size_t p = b; p < e; ++p) tmp.emplace_back(out.rowval[p], out.nzval[p]);
        std::sort(tmp.begin(), tmp.end(),
                  [](const auto& x, const auto& y) { return x.first < y.first; });
        for (std::size_t k = 0; k < tmp.size(); ++k) {
            out.rowval[b + k] = tmp[k].first;
            out.nzval[b + k] = tmp[k].second;
        }
    }
    return out;
}

void CscMatrix::scale(double c) {
    for (double& v : nzval) v *= c;
}

void CscMatrix::negate() {
    for (double& v : nzval) v = -v;
}

void CscMatrix::lscale(std::span<const double> l) {
    double* CLARABEL_RESTRICT nz = nzval.data();
    const std::size_t* CLARABEL_RESTRICT rv = rowval.data();
    const double* CLARABEL_RESTRICT lp = l.data();
    const std::size_t nnz_cnt = nzval.size();
    for (std::size_t p = 0; p < nnz_cnt; ++p) nz[p] *= lp[rv[p]];
}

void CscMatrix::rscale(std::span<const double> r) {
    double* CLARABEL_RESTRICT nz = nzval.data();
    const std::size_t* CLARABEL_RESTRICT cp = colptr.data();
    const double* CLARABEL_RESTRICT rp = r.data();
    for (std::size_t j = 0; j < ncols; ++j) {
        const double rj = rp[j];
        for (std::size_t p = cp[j]; p < cp[j + 1]; ++p) nz[p] *= rj;
    }
}

void CscMatrix::lrscale(std::span<const double> l, std::span<const double> r) {
    double* CLARABEL_RESTRICT nz = nzval.data();
    const std::size_t* CLARABEL_RESTRICT cp = colptr.data();
    const std::size_t* CLARABEL_RESTRICT rv = rowval.data();
    const double* CLARABEL_RESTRICT lp = l.data();
    const double* CLARABEL_RESTRICT rp = r.data();
    for (std::size_t j = 0; j < ncols; ++j) {
        const double rj = rp[j];
        for (std::size_t p = cp[j]; p < cp[j + 1]; ++p) {
            nz[p] *= lp[rv[p]] * rj;
        }
    }
}

void CscMatrix::col_norms(std::span<double> out) const {
    std::fill(out.begin(), out.end(), 0.0);
    col_norms_no_reset(out);
}

void CscMatrix::col_norms_no_reset(std::span<double> out) const {
    double* CLARABEL_RESTRICT op = out.data();
    const std::size_t* CLARABEL_RESTRICT cp = colptr.data();
    const double* CLARABEL_RESTRICT nz = nzval.data();
    for (std::size_t j = 0; j < ncols; ++j) {
        double m = op[j];
        for (std::size_t p = cp[j]; p < cp[j + 1]; ++p) {
            const double a = std::abs(nz[p]);
            if (a > m) m = a;
        }
        op[j] = m;
    }
}

void CscMatrix::col_norms_sym(std::span<double> out) const {
    std::fill(out.begin(), out.end(), 0.0);
    col_norms_sym_no_reset(out);
}

void CscMatrix::col_norms_sym_no_reset(std::span<double> out) const {
    double* CLARABEL_RESTRICT op = out.data();
    const std::size_t* CLARABEL_RESTRICT cp = colptr.data();
    const std::size_t* CLARABEL_RESTRICT rv = rowval.data();
    const double* CLARABEL_RESTRICT nz = nzval.data();
    for (std::size_t j = 0; j < ncols; ++j) {
        double mj = op[j];
        for (std::size_t p = cp[j]; p < cp[j + 1]; ++p) {
            const double a = std::abs(nz[p]);
            const std::size_t r = rv[p];
            if (a > mj) mj = a;
            if (a > op[r]) op[r] = a;
        }
        if (mj > op[j]) op[j] = mj;
    }
}

void CscMatrix::row_norms(std::span<double> out) const {
    std::fill(out.begin(), out.end(), 0.0);
    double* CLARABEL_RESTRICT op = out.data();
    const std::size_t* CLARABEL_RESTRICT rv = rowval.data();
    const double* CLARABEL_RESTRICT nz = nzval.data();
    const std::size_t nnz_cnt = nzval.size();
    for (std::size_t p = 0; p < nnz_cnt; ++p) {
        const double a = std::abs(nz[p]);
        const std::size_t r = rv[p];
        if (a > op[r]) op[r] = a;
    }
}

void CscMatrix::col_row_norms_no_reset(std::span<double> col_out, std::span<double> row_out) const {
    std::fill(row_out.begin(), row_out.end(), 0.0);
    double* CLARABEL_RESTRICT cp_out = col_out.data();
    double* CLARABEL_RESTRICT rp_out = row_out.data();
    const std::size_t* CLARABEL_RESTRICT cp = colptr.data();
    const std::size_t* CLARABEL_RESTRICT rv = rowval.data();
    const double* CLARABEL_RESTRICT nz = nzval.data();
    for (std::size_t j = 0; j < ncols; ++j) {
        double mj = cp_out[j];
        for (std::size_t p = cp[j]; p < cp[j + 1]; ++p) {
            const double a = std::abs(nz[p]);
            const std::size_t r = rv[p];
            if (a > mj) mj = a;
            if (a > rp_out[r]) rp_out[r] = a;
        }
        cp_out[j] = mj;
    }
}

void CscMatrix::lrscale_col_norms(std::span<const double> l, std::span<const double> r,
                                  std::span<double> col_out) {
    double* CLARABEL_RESTRICT nz = nzval.data();
    const std::size_t* CLARABEL_RESTRICT cp = colptr.data();
    const std::size_t* CLARABEL_RESTRICT rv = rowval.data();
    const double* CLARABEL_RESTRICT lp = l.data();
    const double* CLARABEL_RESTRICT rp = r.data();
    double* CLARABEL_RESTRICT co = col_out.data();
    for (std::size_t j = 0; j < ncols; ++j) {
        const double rj = rp[j];
        double mj = 0.0;
        for (std::size_t p = cp[j]; p < cp[j + 1]; ++p) {
            const double v = nz[p] * (lp[rv[p]] * rj);
            nz[p] = v;
            const double a = std::abs(v);
            if (a > mj) mj = a;
        }
        co[j] = mj;
    }
}

void CscMatrix::gemv(std::span<double> y, std::span<const double> x, double alpha,
                     double beta) const {
    assert(y.size() == nrows && x.size() == ncols);
    assert(y.empty() || x.empty() || y.data() != x.data());
    const std::size_t m = nrows;
    double* CLARABEL_RESTRICT yp = y.data();
    const double* CLARABEL_RESTRICT xp = x.data();
    const std::size_t* CLARABEL_RESTRICT cp = colptr.data();
    const std::size_t* CLARABEL_RESTRICT rv = rowval.data();
    const double* CLARABEL_RESTRICT nz = nzval.data();

    if (beta == 0.0) {
        std::fill_n(yp, m, 0.0);
    } else if (beta != 1.0) {
        for (std::size_t i = 0; i < m; ++i) yp[i] *= beta;
    }
    for (std::size_t j = 0; j < ncols; ++j) {
        const double xj = xp[j];
        if (xj == 0.0) continue;
        const double ax = alpha * xj;
        for (std::size_t p = cp[j]; p < cp[j + 1]; ++p) {
            yp[rv[p]] += ax * nz[p];
        }
    }
}

void CscMatrix::tgemv(std::span<double> y, std::span<const double> x, double alpha,
                      double beta) const {
    assert(y.size() == ncols && x.size() == nrows);
    assert(y.empty() || x.empty() || y.data() != x.data());
    double* CLARABEL_RESTRICT yp = y.data();
    const double* CLARABEL_RESTRICT xp = x.data();
    const std::size_t* CLARABEL_RESTRICT cp = colptr.data();
    const std::size_t* CLARABEL_RESTRICT rv = rowval.data();
    const double* CLARABEL_RESTRICT nz = nzval.data();

    if (beta == 0.0) {
        for (std::size_t j = 0; j < ncols; ++j) {
            double s = 0.0;
            for (std::size_t p = cp[j]; p < cp[j + 1]; ++p) s += nz[p] * xp[rv[p]];
            yp[j] = alpha * s;
        }
    } else if (beta == 1.0) {
        for (std::size_t j = 0; j < ncols; ++j) {
            double s = 0.0;
            for (std::size_t p = cp[j]; p < cp[j + 1]; ++p) s += nz[p] * xp[rv[p]];
            yp[j] += alpha * s;
        }
    } else {
        for (std::size_t j = 0; j < ncols; ++j) {
            double s = 0.0;
            for (std::size_t p = cp[j]; p < cp[j + 1]; ++p) s += nz[p] * xp[rv[p]];
            yp[j] = beta * yp[j] + alpha * s;
        }
    }
}

void CscMatrix::symv_upper(std::span<double> y, std::span<const double> x, double alpha,
                           double beta) const {
    assert(nrows == ncols && y.size() == nrows && x.size() == ncols);
    assert(y.empty() || x.empty() || y.data() != x.data());
    const std::size_t n = nrows;
    double* CLARABEL_RESTRICT yp = y.data();
    const double* CLARABEL_RESTRICT xp = x.data();
    const std::size_t* CLARABEL_RESTRICT cp = colptr.data();
    const std::size_t* CLARABEL_RESTRICT rv = rowval.data();
    const double* CLARABEL_RESTRICT nz = nzval.data();

    if (beta == 0.0) {
        std::fill_n(yp, n, 0.0);
    } else if (beta != 1.0) {
        for (std::size_t i = 0; i < n; ++i) yp[i] *= beta;
    }
    for (std::size_t j = 0; j < ncols; ++j) {
        const double xj = xp[j];
        double yj = 0.0;
        for (std::size_t p = cp[j]; p < cp[j + 1]; ++p) {
            const std::size_t i = rv[p];
            const double aij = alpha * nz[p];
            if (i == j) {
                yj += aij * xj;
            } else {
                yp[i] += aij * xj;
                yj += aij * xp[i];
            }
        }
        yp[j] += yj;
    }
}

double CscMatrix::quad_form(std::span<const double> x, std::span<const double> y) const {
    assert(nrows == ncols && x.size() == nrows && y.size() == ncols);
    const std::size_t* CLARABEL_RESTRICT cp = colptr.data();
    const std::size_t* CLARABEL_RESTRICT rv = rowval.data();
    const double* CLARABEL_RESTRICT nz = nzval.data();

    double acc = 0.0;
    if (x.data() == y.data()) {
        const double* xp = x.data();
        for (std::size_t j = 0; j < ncols; ++j) {
            const double xj = xp[j];
            double col_acc = 0.0;
            for (std::size_t p = cp[j]; p < cp[j + 1]; ++p) {
                const std::size_t i = rv[p];
                const double v = nz[p];
                if (i == j) {
                    acc += v * xj * xj;
                } else {
                    col_acc += v * xp[i];
                }
            }
            acc += 2.0 * xj * col_acc;
        }
        return acc;
    }
    const double* CLARABEL_RESTRICT xp = x.data();
    const double* CLARABEL_RESTRICT yp = y.data();
    for (std::size_t j = 0; j < ncols; ++j) {
        const double xj = xp[j];
        const double yj = yp[j];
        double col_acc = 0.0;
        for (std::size_t p = cp[j]; p < cp[j + 1]; ++p) {
            const std::size_t i = rv[p];
            const double v = nz[p];
            if (i == j) {
                acc += v * xj * yj;
            } else {
                col_acc += v * (xp[i] * yj + xj * yp[i]);
            }
        }
        acc += col_acc;
    }
    return acc;
}

}  // namespace clarabel
