#include "algebra/dense.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <numeric>

#include "algebra/scalar.hpp"

namespace clarabel::dense {

void Matrix::set_identity() {
    std::fill(data.begin(), data.end(), 0.0);
    const std::size_t n = std::min(nrows, ncols);
    for (std::size_t i = 0; i < n; ++i) (*this)(i, i) = 1.0;
}

void gemm(Matrix& C, const Matrix& A, const Matrix& B, double alpha, double beta) {
    assert(C.nrows == A.nrows && C.ncols == B.ncols && A.ncols == B.nrows);
    const std::size_t m = C.nrows;
    const std::size_t n = C.ncols;
    const std::size_t kdim = A.ncols;
    double* CLARABEL_RESTRICT cdata = C.data.data();
    const double* CLARABEL_RESTRICT adata = A.data.data();
    const double* CLARABEL_RESTRICT bdata = B.data.data();

    for (std::size_t j = 0; j < n; ++j) {
        double* CLARABEL_RESTRICT ccol = cdata + j * m;
        if (beta == 0.0) {
            std::fill_n(ccol, m, 0.0);
        } else if (beta != 1.0) {
            for (std::size_t i = 0; i < m; ++i) ccol[i] *= beta;
        }
        const double* CLARABEL_RESTRICT bcol = bdata + j * kdim;
        for (std::size_t k = 0; k < kdim; ++k) {
            const double bkj = alpha * bcol[k];
            if (bkj == 0.0) continue;
            const double* CLARABEL_RESTRICT acol = adata + k * m;
            for (std::size_t i = 0; i < m; ++i) ccol[i] += acol[i] * bkj;
        }
    }
}

void gemm_A_Bt(Matrix& C, const Matrix& A, const Matrix& B, double alpha, double beta) {
    assert(C.nrows == A.nrows && C.ncols == B.nrows && A.ncols == B.ncols);
    const std::size_t m = C.nrows;
    const std::size_t n = C.ncols;
    const std::size_t kdim = A.ncols;
    double* CLARABEL_RESTRICT cdata = C.data.data();
    const double* CLARABEL_RESTRICT adata = A.data.data();
    const double* CLARABEL_RESTRICT bdata = B.data.data();

    for (std::size_t j = 0; j < n; ++j) {
        double* CLARABEL_RESTRICT ccol = cdata + j * m;
        if (beta == 0.0) {
            std::fill_n(ccol, m, 0.0);
        } else if (beta != 1.0) {
            for (std::size_t i = 0; i < m; ++i) ccol[i] *= beta;
        }
        for (std::size_t k = 0; k < kdim; ++k) {
            const double bjk = alpha * bdata[k * n + j];
            if (bjk == 0.0) continue;
            const double* CLARABEL_RESTRICT acol = adata + k * m;
            for (std::size_t i = 0; i < m; ++i) ccol[i] += acol[i] * bjk;
        }
    }
}

void gemm_At_B(Matrix& C, const Matrix& A, const Matrix& B, double alpha, double beta) {
    assert(C.nrows == A.ncols && C.ncols == B.ncols && A.nrows == B.nrows);
    const std::size_t m = C.nrows;
    const std::size_t n = C.ncols;
    const std::size_t kdim = A.nrows;
    double* CLARABEL_RESTRICT cdata = C.data.data();
    const double* CLARABEL_RESTRICT adata = A.data.data();
    const double* CLARABEL_RESTRICT bdata = B.data.data();

    for (std::size_t j = 0; j < n; ++j) {
        double* CLARABEL_RESTRICT ccol = cdata + j * m;
        const double* CLARABEL_RESTRICT bcol = bdata + j * kdim;
        for (std::size_t i = 0; i < m; ++i) {
            const double* CLARABEL_RESTRICT acol = adata + i * kdim;
            double s = 0.0;
            for (std::size_t k = 0; k < kdim; ++k) s += acol[k] * bcol[k];
            ccol[i] = (beta == 0.0 ? 0.0 : beta * ccol[i]) + alpha * s;
        }
    }
}

void transpose(Matrix& out, const Matrix& A) {
    out.nrows = A.ncols;
    out.ncols = A.nrows;
    out.data.resize(out.nrows * out.ncols);
    double* CLARABEL_RESTRICT od = out.data.data();
    const double* CLARABEL_RESTRICT ad = A.data.data();
    const std::size_t m = A.nrows;
    const std::size_t n = A.ncols;
    for (std::size_t j = 0; j < n; ++j) {
        const double* CLARABEL_RESTRICT acol = ad + j * m;
        for (std::size_t i = 0; i < m; ++i) {
            od[i * n + j] = acol[i];
        }
    }
}

void lscale(Matrix& A, std::span<const double> l) {
    double* CLARABEL_RESTRICT ad = A.data.data();
    const double* CLARABEL_RESTRICT lp = l.data();
    const std::size_t m = A.nrows;
    const std::size_t n = A.ncols;
    for (std::size_t j = 0; j < n; ++j) {
        double* CLARABEL_RESTRICT acol = ad + j * m;
        for (std::size_t i = 0; i < m; ++i) acol[i] *= lp[i];
    }
}

void rscale(Matrix& A, std::span<const double> r) {
    double* CLARABEL_RESTRICT ad = A.data.data();
    const double* CLARABEL_RESTRICT rp = r.data();
    const std::size_t m = A.nrows;
    const std::size_t n = A.ncols;
    for (std::size_t j = 0; j < n; ++j) {
        const double rj = rp[j];
        double* CLARABEL_RESTRICT acol = ad + j * m;
        for (std::size_t i = 0; i < m; ++i) acol[i] *= rj;
    }
}

void lrscale(Matrix& A, std::span<const double> l, std::span<const double> r) {
    double* CLARABEL_RESTRICT ad = A.data.data();
    const double* CLARABEL_RESTRICT lp = l.data();
    const double* CLARABEL_RESTRICT rp = r.data();
    const std::size_t m = A.nrows;
    const std::size_t n = A.ncols;
    for (std::size_t j = 0; j < n; ++j) {
        const double rj = rp[j];
        double* CLARABEL_RESTRICT acol = ad + j * m;
        for (std::size_t i = 0; i < m; ++i) acol[i] *= lp[i] * rj;
    }
}

void syrk_upper(Matrix& C, const Matrix& A) {
    assert(A.nrows == A.ncols && C.nrows == A.nrows && C.ncols == A.ncols);
    const std::size_t n = A.nrows;
    double* CLARABEL_RESTRICT cdata = C.data.data();
    const double* CLARABEL_RESTRICT adata = A.data.data();
    for (std::size_t j = 0; j < n; ++j) {
        double* CLARABEL_RESTRICT ccol = cdata + j * n;
        std::fill_n(ccol, j + 1, 0.0);
        for (std::size_t k = 0; k < n; ++k) {
            const double* CLARABEL_RESTRICT acol = adata + k * n;
            const double ajk = acol[j];
            for (std::size_t i = 0; i <= j; ++i) ccol[i] += acol[i] * ajk;
        }
    }
}

void syr2k_sym(Matrix& X, const Matrix& Y, const Matrix& Z) {
    const std::size_t n = Y.nrows;
    double* CLARABEL_RESTRICT xdata = X.data.data();
    const double* CLARABEL_RESTRICT ydata = Y.data.data();
    const double* CLARABEL_RESTRICT zdata = Z.data.data();
    for (std::size_t j = 0; j < n; ++j) {
        double* CLARABEL_RESTRICT xcol = xdata + j * n;
        std::fill_n(xcol, n, 0.0);
        const double* CLARABEL_RESTRICT ycol_j = ydata + j * n;
        const double* CLARABEL_RESTRICT zcol_j = zdata + j * n;
        for (std::size_t k = 0; k < n; ++k) {
            const double zkj = 0.5 * zcol_j[k];
            const double ykj = 0.5 * ycol_j[k];
            const double* CLARABEL_RESTRICT ycol_k = ydata + k * n;
            const double* CLARABEL_RESTRICT zcol_k = zdata + k * n;
            for (std::size_t i = 0; i < n; ++i) {
                xcol[i] += ycol_k[i] * zkj + zcol_k[i] * ykj;
            }
        }
    }
}

bool Cholesky::factor(const Matrix& A) {
    const std::size_t n = n_;
    L_.set_zero();
    for (std::size_t j = 0; j < n; ++j) {
        double d = A(j, j);
        for (std::size_t k = 0; k < j; ++k) d -= L_(j, k) * L_(j, k);
        if (!(d > 0.0) || !std::isfinite(d)) return false;
        const double ljj = std::sqrt(d);
        const double inv_ljj = 1.0 / ljj;
        L_(j, j) = ljj;
        for (std::size_t i = j + 1; i < n; ++i) {
            double s = A(i, j);
            for (std::size_t k = 0; k < j; ++k) s -= L_(i, k) * L_(j, k);
            L_(i, j) = s * inv_ljj;
        }
    }
    return true;
}

double Cholesky::logdet() const {
    double acc = 0.0;
    for (std::size_t i = 0; i < n_; ++i) {
        const double d = L_(i, i);
        if (!(d > 0.0)) return -kInf;
        acc += std::log(d);
    }
    return 2.0 * acc;
}

void Svd::resize(std::size_t n) {
    n_ = n;
    U_ = Matrix(n, n);
    Vt_ = Matrix(n, n);
    V_ = Matrix(n, n);
    Ucopy_ = Matrix(n, n);
    work_ = Matrix(n, n);
    s_.assign(n, 0.0);
    sv_.assign(n, 0.0);
    order_.resize(n);
}

bool Svd::factor(const Matrix& A) {
    const std::size_t n = n_;
    assert(A.nrows == n && A.ncols == n);
    if (n == 0) return true;
    double max_abs = 0.0;
    for (std::size_t i = 0; i < n * n; ++i) {
        const double v = A.data[i];
        if (!std::isfinite(v)) return false;
        max_abs = std::max(max_abs, std::abs(v));
    }
    if (max_abs == 0.0) {
        U_.set_identity();
        Vt_.set_identity();
        V_.set_identity();
        std::fill(s_.begin(), s_.end(), 0.0);
        return true;
    }
    const double scale = (max_abs > 1.0e100 || max_abs < 1.0e-100) ? max_abs : 1.0;
    const double inv_scale = 1.0 / scale;
    double* CLARABEL_RESTRICT wd = work_.data.data();
    if (scale == 1.0) {
        std::memcpy(wd, A.data.data(), n * n * sizeof(double));
    } else {
        for (std::size_t i = 0; i < n * n; ++i) wd[i] = A.data[i] * inv_scale;
    }
    V_.set_identity();

    double* CLARABEL_RESTRICT vd = V_.data.data();

    const double tol = 1e-15;
    for (int sweep = 0; sweep < 60; ++sweep) {
        bool changed = false;
        for (std::size_t p = 0; p + 1 < n; ++p) {
            double* CLARABEL_RESTRICT wp = wd + p * n;
            double* CLARABEL_RESTRICT vp = vd + p * n;
            for (std::size_t q = p + 1; q < n; ++q) {
                double* CLARABEL_RESTRICT wq = wd + q * n;
                double* CLARABEL_RESTRICT vq = vd + q * n;
                double alpha = 0.0;
                double beta = 0.0;
                double gamma = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    const double ap = wp[i];
                    const double aq = wq[i];
                    alpha += ap * ap;
                    beta += aq * aq;
                    gamma += ap * aq;
                }
                if (gamma == 0.0) continue;
                if (std::abs(gamma) <= tol * std::sqrt(alpha * beta)) continue;
                changed = true;
                const double zeta = (beta - alpha) / (2.0 * gamma);
                const double denom = std::abs(zeta) + std::hypot(1.0, zeta);
                const double t = (zeta >= 0.0 ? 1.0 : -1.0) / denom;
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = c * t;
                for (std::size_t i = 0; i < n; ++i) {
                    const double ap = wp[i];
                    const double aq = wq[i];
                    wp[i] = c * ap - s * aq;
                    wq[i] = s * ap + c * aq;
                    const double vip = vp[i];
                    const double viq = vq[i];
                    vp[i] = c * vip - s * viq;
                    vq[i] = s * vip + c * viq;
                }
            }
        }
        if (!changed) break;
    }

    for (std::size_t j = 0; j < n; ++j) {
        const double* CLARABEL_RESTRICT wj = wd + j * n;
        double* CLARABEL_RESTRICT uj = U_.data.data() + j * n;
        double nrm2 = 0.0;
        for (std::size_t i = 0; i < n; ++i) nrm2 += wj[i] * wj[i];
        sv_[j] = std::sqrt(nrm2);
        const double inv = sv_[j] > 0.0 ? 1.0 / sv_[j] : 0.0;
        for (std::size_t i = 0; i < n; ++i) uj[i] = wj[i] * inv;
    }

    std::iota(order_.begin(), order_.end(), 0);
    std::stable_sort(order_.begin(), order_.end(),
                     [&](std::size_t a, std::size_t b) { return sv_[a] > sv_[b]; });

    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t j = order_[k];
        s_[k] = sv_[j] * scale;
        std::memcpy(Ucopy_.data.data() + k * n, U_.data.data() + j * n, n * sizeof(double));
    }
    U_.data.swap(Ucopy_.data);
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t j = order_[k];
        const double* CLARABEL_RESTRICT vj = vd + j * n;
        for (std::size_t i = 0; i < n; ++i) Vt_(k, i) = vj[i];
    }
    return true;
}

void symmetric_eigenvalues_inplace(Matrix& M, std::vector<double>& out) {
    const std::size_t n = M.nrows;
    out.assign(n, 0.0);
    if (n == 0) return;
    double* CLARABEL_RESTRICT md = M.data.data();

    double max_abs = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double diag_val = M(i, i);
        if (!std::isfinite(diag_val)) {
            std::fill(out.begin(), out.end(), std::numeric_limits<double>::quiet_NaN());
            return;
        }
        max_abs = std::max(max_abs, std::abs(diag_val));
        for (std::size_t j = i + 1; j < n; ++j) {
            const double avg = 0.5 * M(i, j) + 0.5 * M(j, i);
            if (!std::isfinite(avg)) {
                std::fill(out.begin(), out.end(), std::numeric_limits<double>::quiet_NaN());
                return;
            }
            M(i, j) = avg;
            M(j, i) = avg;
            max_abs = std::max(max_abs, std::abs(avg));
        }
    }
    if (max_abs == 0.0) return;
    const double inv_scale = 1.0 / max_abs;
    if (inv_scale != 1.0) {
        for (double& v : M.data) v *= inv_scale;
    }

    const int max_sweeps = 100;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double off = 0.0;
        double diag = 0.0;
        for (std::size_t q = 0; q < n; ++q) {
            const double* CLARABEL_RESTRICT mq = md + q * n;
            diag += mq[q] * mq[q];
            for (std::size_t p = 0; p < q; ++p) off += mq[p] * mq[p];
        }
        if (off <= 1e-30 * diag || off == 0.0) break;
        for (std::size_t p = 0; p + 1 < n; ++p) {
            double* CLARABEL_RESTRICT mp = md + p * n;
            for (std::size_t q = p + 1; q < n; ++q) {
                double* CLARABEL_RESTRICT mq = md + q * n;
                const double apq = mq[p];
                if (std::abs(apq) <= 1e-300) continue;
                const double theta = (mq[q] - mp[p]) / (2.0 * apq);
                const double t =
                    (theta >= 0.0 ? 1.0 : -1.0) / (std::abs(theta) + std::hypot(theta, 1.0));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                const double tau = s / (1.0 + c);
                const double h = t * apq;
                mp[p] -= h;
                mq[q] += h;
                mq[p] = 0.0;
                mp[q] = 0.0;
                // Maintain full symmetry across k != p, q for subsequent sweeps.
                for (std::size_t k = 0; k < p; ++k) {
                    const double mkp = mp[k];
                    const double mkq = mq[k];
                    mp[k] = mkp - s * (mkq + mkp * tau);
                    mq[k] = mkq + s * (mkp - mkq * tau);
                }
                for (std::size_t k = p + 1; k < q; ++k) {
                    const double mkp = md[k * n + p];  // M(p, k)
                    const double mkq = mq[k];          // M(k, q)
                    md[k * n + p] = mkp - s * (mkq + mkp * tau);
                    mq[k] = mkq + s * (mkp - mkq * tau);
                }
                for (std::size_t k = q + 1; k < n; ++k) {
                    double* CLARABEL_RESTRICT mk = md + k * n;
                    const double mkp = mk[p];  // M(p, k)
                    const double mkq = mk[q];  // M(q, k)
                    mk[p] = mkp - s * (mkq + mkp * tau);
                    mk[q] = mkq + s * (mkp - mkq * tau);
                }
            }
        }
    }
    for (std::size_t i = 0; i < n; ++i) out[i] = M(i, i) * max_abs;
}

void symmetric_eigenvalues(const Matrix& A, std::vector<double>& out) {
    if (A.nrows == 0) {
        out.clear();
        return;
    }
    Matrix M = A;
    symmetric_eigenvalues_inplace(M, out);
}

void svec_to_mat(Matrix& M, std::span<const double> x) {
    const std::size_t n = M.ncols;
    double* CLARABEL_RESTRICT md = M.data.data();
    const double* CLARABEL_RESTRICT xp = x.data();
    std::size_t idx = 0;
    for (std::size_t col = 0; col < n; ++col) {
        double* CLARABEL_RESTRICT mcol = md + col * n;
        for (std::size_t row = 0; row < col; ++row) {
            const double v = xp[idx++] * kFrac1Sqrt2;
            mcol[row] = v;
            md[row * n + col] = v;
        }
        mcol[col] = xp[idx++];
    }
}

void mat_to_svec(std::span<double> x, const Matrix& M) {
    const std::size_t n = M.ncols;
    const double* CLARABEL_RESTRICT md = M.data.data();
    double* CLARABEL_RESTRICT xp = x.data();
    std::size_t idx = 0;
    for (std::size_t col = 0; col < n; ++col) {
        const double* CLARABEL_RESTRICT mcol = md + col * n;
        for (std::size_t row = 0; row < col; ++row) {
            xp[idx++] = (mcol[row] + md[row * n + col]) * kFrac1Sqrt2;
        }
        xp[idx++] = mcol[col];
    }
}

}  // namespace clarabel::dense
