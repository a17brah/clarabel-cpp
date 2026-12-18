#pragma once

#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace clarabel {

struct Triplet {
    std::size_t row = 0;
    std::size_t col = 0;
    double value = 0.0;
};

// Compressed sparse column matrix.
class CscMatrix {
public:
    std::size_t nrows = 0;
    std::size_t ncols = 0;
    std::vector<std::size_t> colptr;  // ncols + 1 entries
    std::vector<std::size_t> rowval;
    std::vector<double> nzval;

    CscMatrix() = default;
    CscMatrix(std::size_t m, std::size_t n, std::vector<std::size_t> cp,
              std::vector<std::size_t> rv, std::vector<double> v);

    static CscMatrix zeros(std::size_t m, std::size_t n);
    static CscMatrix identity(std::size_t n);
    static CscMatrix spalloc(std::size_t m, std::size_t n, std::size_t nnz);
    static CscMatrix from_triplets(std::size_t m, std::size_t n, std::span<const Triplet> trips);
    static CscMatrix from_dense_colmajor(std::span<const double> data, std::size_t m,
                                         std::size_t n);
    static CscMatrix from_rows(std::span<const double> rowmajor, std::size_t m, std::size_t n);
    static CscMatrix vcat(const CscMatrix& top, const CscMatrix& bottom);

    std::size_t nnz() const { return nzval.size(); }
    bool is_square() const { return nrows == ncols; }
    bool is_triu() const;
    bool check_format() const;
    bool check_equal_sparsity(const CscMatrix& other) const;

    std::pair<std::size_t, std::size_t> index_to_coord(std::size_t idx) const;

    CscMatrix to_triu() const;
    std::size_t dropzeros();
    CscMatrix select_rows(const std::vector<bool>& keep) const;
    CscMatrix transpose() const;

    void scale(double c);
    void negate();
    void lscale(std::span<const double> l);
    void rscale(std::span<const double> r);
    void lrscale(std::span<const double> l, std::span<const double> r);

    void col_norms(std::span<double> out) const;
    void col_norms_no_reset(std::span<double> out) const;
    void col_norms_sym(std::span<double> out) const;
    void col_norms_sym_no_reset(std::span<double> out) const;
    void row_norms(std::span<double> out) const;
    void col_row_norms_no_reset(std::span<double> col_out, std::span<double> row_out) const;
    void lrscale_col_norms(std::span<const double> l, std::span<const double> r,
                           std::span<double> col_out);

    void gemv(std::span<double> y, std::span<const double> x, double alpha, double beta) const;
    void tgemv(std::span<double> y, std::span<const double> x, double alpha, double beta) const;
    void symv_upper(std::span<double> y, std::span<const double> x, double alpha,
                    double beta) const;
    double quad_form(std::span<const double> x, std::span<const double> y) const;
};

}  // namespace clarabel
