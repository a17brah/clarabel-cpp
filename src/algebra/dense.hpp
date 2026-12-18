#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <span>
#include <vector>

namespace clarabel::dense {

// Dense column-major matrix.
class Matrix {
public:
    std::size_t nrows = 0;
    std::size_t ncols = 0;
    std::vector<double> data;

    Matrix() = default;
    Matrix(std::size_t m, std::size_t n) : nrows(m), ncols(n), data(m * n, 0.0) {}

    double& operator()(std::size_t r, std::size_t c) { return data[c * nrows + r]; }
    double operator()(std::size_t r, std::size_t c) const { return data[c * nrows + r]; }

    void set_zero() { std::fill(data.begin(), data.end(), 0.0); }
    void set_identity();
    void copy_from(const Matrix& other) {
        assert(nrows == other.nrows && ncols == other.ncols);
        nrows = other.nrows;
        ncols = other.ncols;
        data = other.data;
    }
    std::size_t size() const { return data.size(); }
};

void gemm(Matrix& C, const Matrix& A, const Matrix& B, double alpha, double beta);
// C = alpha * A * B^T + beta * C
void gemm_A_Bt(Matrix& C, const Matrix& A, const Matrix& B, double alpha, double beta);
// C = alpha * A^T * B + beta * C
void gemm_At_B(Matrix& C, const Matrix& A, const Matrix& B, double alpha, double beta);
void transpose(Matrix& out, const Matrix& A);
void lscale(Matrix& A, std::span<const double> l);
void rscale(Matrix& A, std::span<const double> r);
void lrscale(Matrix& A, std::span<const double> l, std::span<const double> r);

// C = A * A^T stored in the upper triangle of C (entries (r,c), r <= c).
void syrk_upper(Matrix& C, const Matrix& A);
// X = 0.5 * (Y*Z + Z*Y) for symmetric Y, Z. Full symmetric result is stored.
void syr2k_sym(Matrix& X, const Matrix& Y, const Matrix& Z);

// Dense Cholesky factorisation of a symmetric positive definite matrix.
class Cholesky {
public:
    explicit Cholesky(std::size_t n = 0) : n_(n), L_(n, n) {}
    void resize(std::size_t n) {
        n_ = n;
        L_ = Matrix(n, n);
    }
    bool factor(const Matrix& A);
    double logdet() const;
    const Matrix& L() const { return L_; }
    std::size_t n() const { return n_; }

private:
    std::size_t n_ = 0;
    Matrix L_;
};

// Thin SVD via one-sided Jacobi rotations: A = U * diag(s) * Vt, with
// singular values sorted in descending order.
class Svd {
public:
    explicit Svd(std::size_t n = 0) { resize(n); }
    void resize(std::size_t n);
    bool factor(const Matrix& A);
    const Matrix& U() const { return U_; }
    const std::vector<double>& singular_values() const { return s_; }
    const Matrix& Vt() const { return Vt_; }
    std::size_t n() const { return n_; }

private:
    std::size_t n_ = 0;
    Matrix U_, Vt_, V_, Ucopy_, work_;
    std::vector<double> s_, sv_;
    std::vector<std::size_t> order_;
};

// Eigenvalues of a real symmetric matrix (cyclic Jacobi). Output is resized
// to n and filled with the eigenvalues in unspecified order.
void symmetric_eigenvalues(const Matrix& A, std::vector<double>& out);
// In-place variant that overwrites M (saving an allocation when caller provides scratch).
void symmetric_eigenvalues_inplace(Matrix& M, std::vector<double>& out);

// Symmetric vector <-> matrix conversions (lower triangle, off-diagonals
// scaled by 1/sqrt(2)).
void svec_to_mat(Matrix& M, std::span<const double> x);
void mat_to_svec(std::span<double> x, const Matrix& M);

inline std::size_t triangular_number(std::size_t k) {
    return (k * (k + 1)) >> 1;
}
inline std::size_t triangular_index(std::size_t k) {
    return (k * (k + 3)) >> 1;
}

}  // namespace clarabel::dense
