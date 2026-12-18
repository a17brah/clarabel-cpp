#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "algebra/scalar.hpp"
#include "algebra/vecops.hpp"
#include "clarabel/csc.hpp"
#include "clarabel/parallel/thread_pool.hpp"

using namespace clarabel;

TEST_CASE("csc construction and products") {
    // 2x3 dense matrix in row-major: [[1, 0, 2], [0, 3, 4]]
    const double dense[] = {1.0, 0.0, 2.0, 0.0, 3.0, 4.0};
    CscMatrix A = CscMatrix::from_rows(dense, 2, 3);
    CHECK(A.nrows == 2);
    CHECK(A.ncols == 3);
    CHECK(A.nnz() == 4);
    CHECK(A.check_format());

    const std::vector<double> x = {1.0, 2.0, 3.0};
    std::vector<double> y(2, 0.0);
    A.gemv(y, x, 1.0, 0.0);
    CHECK(y[0] == doctest::Approx(7.0));
    CHECK(y[1] == doctest::Approx(18.0));

    std::vector<double> z(3, 0.0);
    const std::vector<double> w = {2.0, -1.0};
    A.tgemv(z, w, 2.0, 0.0);
    CHECK(z[0] == doctest::Approx(4.0));
    CHECK(z[1] == doctest::Approx(-6.0));
    CHECK(z[2] == doctest::Approx(0.0));  // 2*(2*2 + 4*(-1)) = 0

    // Transpose round trip.
    CscMatrix At = A.transpose();
    CHECK(At.nrows == 3);
    CHECK(At.ncols == 2);
    std::vector<double> yt(3, 0.0);
    const std::vector<double> xt = {1.0, 2.0};
    At.gemv(yt, xt, 1.0, 0.0);
    CHECK(yt[0] == doctest::Approx(1.0));
    CHECK(yt[1] == doctest::Approx(6.0));
    CHECK(yt[2] == doctest::Approx(10.0));
}

TEST_CASE("csc triplets merge duplicates and sort") {
    std::vector<Triplet> trips = {{1, 0, 2.0}, {0, 0, 1.0}, {1, 0, 3.0}, {0, 1, 4.0}};
    CscMatrix A = CscMatrix::from_triplets(2, 2, trips);
    CHECK(A.colptr == std::vector<std::size_t>{0, 2, 3});
    CHECK(A.rowval == std::vector<std::size_t>{0, 1, 0});
    CHECK(A.nzval[0] == doctest::Approx(1.0));
    CHECK(A.nzval[1] == doctest::Approx(5.0));
    CHECK(A.nzval[2] == doctest::Approx(4.0));
}

TEST_CASE("csc vcat select_rows dropzeros and to_triu") {
    CscMatrix I = CscMatrix::identity(2);
    CscMatrix neg = I;
    neg.negate();
    CscMatrix A = CscMatrix::vcat(I, neg);
    CHECK(A.nrows == 4);
    CHECK(A.ncols == 2);
    CHECK(A.nnz() == 4);

    std::vector<bool> keep = {true, false, true, false};
    CscMatrix B = A.select_rows(keep);
    CHECK(B.nrows == 2);
    CHECK(B.nnz() == 2);
    CHECK(B.rowval == std::vector<std::size_t>{0, 1});
    CHECK(B.nzval[0] == doctest::Approx(1.0));
    CHECK(B.nzval[1] == doctest::Approx(-1.0));

    // to_triu on a full symmetric matrix keeps the upper triangle.
    const double full[] = {1.0, 2.0, 2.0, 3.0};
    CscMatrix S = CscMatrix::from_dense_colmajor(full, 2, 2);
    CHECK(!S.is_triu());
    CscMatrix U = S.to_triu();
    CHECK(U.is_triu());
    CHECK(U.nnz() == 3);

    // dropzeros removes structural zeros.
    CscMatrix Z = CscMatrix::spalloc(2, 2, 2);
    Z.colptr = {0, 1, 2};
    Z.rowval = {0, 1};
    Z.nzval = {0.0, 5.0};
    CHECK(Z.dropzeros() == 1);
    CHECK(Z.nnz() == 1);
    CHECK(Z.nzval[0] == doctest::Approx(5.0));
    CHECK(Z.colptr == std::vector<std::size_t>{0, 0, 1});
}

TEST_CASE("csc symmetric upper products") {
    // P = [[4, 1, 2], [1, 5, 0], [2, 0, 6]] stored upper triangular.
    const std::vector<double> Prow = {4.0, 1.0, 2.0, 0.0, 5.0, 0.0, 0.0, 0.0, 6.0};
    CscMatrix P = CscMatrix::from_rows(Prow, 3, 3);
    CscMatrix Pu = P.to_triu();
    CHECK(Pu.is_triu());
    const std::vector<double> x = {1.0, 2.0, 3.0};
    std::vector<double> y(3, 0.0);
    Pu.symv_upper(y, x, 1.0, 0.0);
    // P x = [4+2+6, 1+10, 2+18] = [12, 11, 20]
    CHECK(y[0] == doctest::Approx(12.0));
    CHECK(y[1] == doctest::Approx(11.0));
    CHECK(y[2] == doctest::Approx(20.0));

    const std::vector<double> z = {2.0, -1.0, 0.5};
    // x' P z = x' [8-1+1, 2-5, 4+3] = x' [8, -3, 7] = 8-6+21 = 23
    CHECK(Pu.quad_form(x, z) == doctest::Approx(23.0));

    // Norms.
    std::vector<double> norms(3, 0.0);
    Pu.col_norms_sym(norms);
    CHECK(norms[0] == doctest::Approx(4.0));
    CHECK(norms[1] == doctest::Approx(5.0));
    CHECK(norms[2] == doctest::Approx(6.0));
}

TEST_CASE("vector kernels") {
    std::vector<double> x = {1.0, -2.0, 3.0, 4.0, -5.0};
    std::vector<double> y = {2.0, 1.0, 0.5, -1.0, 3.0};
    CHECK(simd::dot(x, y) == doctest::Approx(2.0 - 2.0 + 1.5 - 4.0 - 15.0));
    CHECK(simd::sum(x) == doctest::Approx(1.0));
    CHECK(simd::minimum(x) == doctest::Approx(-5.0));
    CHECK(simd::maximum(x) == doctest::Approx(4.0));
    CHECK(simd::sum_positive(x) == doctest::Approx(8.0));
    CHECK(simd::norm_inf(x) == doctest::Approx(5.0));
    CHECK(norm2(x) == doctest::Approx(std::sqrt(55.0)));

    std::vector<double> w = {0.0, 0.0, 0.0, 0.0, 0.0};
    simd::axpby(2.0, x, 3.0, w);  // w = 2 x + 3 w = 2x
    for (int i = 0; i < 5; ++i) CHECK(w[i] == doctest::Approx(2.0 * x[i]));
    simd::axpby(1.0, y, 1.0, w);  // w = y + w
    for (int i = 0; i < 5; ++i) CHECK(w[i] == doctest::Approx(y[i] + 2.0 * x[i]));
    simd::waxpby(1.0, x, -1.0, y, w);
    for (int i = 0; i < 5; ++i) CHECK(w[i] == doctest::Approx(x[i] - y[i]));
    simd::hadamard(w, y);
    for (int i = 0; i < 5; ++i) CHECK(w[i] == doctest::Approx((x[i] - y[i]) * y[i]));

    // dot_shifted: sum (z + a dz)(s + a ds)
    const std::vector<double> z = {1.0, 2.0}, dz = {0.5, -1.0}, s = {3.0, 4.0}, ds = {1.0, 2.0};
    const double a = 0.5;
    const double expected = (1.0 + 0.25) * (3.0 + 0.5) + (2.0 - 0.5) * (4.0 + 1.0);
    CHECK(simd::dot_shifted(z, s, dz, ds, a) == doctest::Approx(expected));

    // Parallel reductions agree with direct sums.
    std::vector<double> big(50000);
    for (std::size_t i = 0; i < big.size(); ++i) big[i] = static_cast<double>(i % 17) - 5.0;
    CHECK(pdot(big, big, nullptr) == doctest::Approx(simd::dot(big, big)));
    CHECK(psum(big, nullptr) == doctest::Approx(simd::sum(big)));
    CHECK(pnorm_inf(big, nullptr) == doctest::Approx(simd::norm_inf(big)));
}

TEST_CASE("csc check_format rejects malformed matrices") {
    // Valid baseline 3x2 matrix.
    CscMatrix valid(3, 2, {0, 2, 3}, {0, 2, 1}, {1.0, 2.0, 3.0});
    CHECK(valid.check_format());

    // Wrong colptr size.
    {
        CscMatrix m = valid;
        m.colptr = {0, 2};
        CHECK(!m.check_format());
    }
    // Nonzero colptr[0].
    {
        CscMatrix m = valid;
        m.colptr[0] = 1;
        CHECK(!m.check_format());
    }
    // colptr[ncols] != rowval.size().
    {
        CscMatrix m = valid;
        m.colptr[2] = 2;
        CHECK(!m.check_format());
    }
    // rowval.size() != nzval.size().
    {
        CscMatrix m = valid;
        m.nzval.pop_back();
        CHECK(!m.check_format());
    }
    // Decreasing colptr.
    {
        CscMatrix m(3, 2, {0, 2, 1}, {0, 2, 1}, {1.0, 2.0, 3.0});
        CHECK(!m.check_format());
    }
    // Out-of-bounds rowval.
    {
        CscMatrix m(3, 2, {0, 2, 3}, {0, 3, 1}, {1.0, 2.0, 3.0});
        CHECK(!m.check_format());
    }
    // Unsorted rowval within a column.
    {
        CscMatrix m(3, 2, {0, 2, 3}, {2, 0, 1}, {1.0, 2.0, 3.0});
        CHECK(!m.check_format());
    }
    // Duplicate (row, col) within a column.
    {
        CscMatrix m(3, 2, {0, 2, 3}, {1, 1, 0}, {1.0, 2.0, 3.0});
        CHECK(!m.check_format());
    }
}

TEST_CASE("csc empty and degenerate dimensions") {
    // 0x0 matrix.
    {
        CscMatrix Z = CscMatrix::zeros(0, 0);
        CHECK(Z.check_format());
        CHECK(Z.is_square());
        CHECK(Z.is_triu());
        CHECK(Z.nnz() == 0);
        CHECK(Z.dropzeros() == 0);
        CscMatrix I0 = CscMatrix::identity(0);
        CHECK(I0.check_format());
        CHECK(I0.nnz() == 0);
        std::vector<double> y, x;
        Z.gemv(y, x, 2.0, 3.0);
        Z.tgemv(y, x, 2.0, 3.0);
        Z.symv_upper(y, x, 2.0, 3.0);
        CHECK(Z.quad_form(x, x) == doctest::Approx(0.0));
        CscMatrix T = Z.transpose();
        CHECK(T.nrows == 0);
        CHECK(T.ncols == 0);
        CHECK(T.check_format());
    }
    // 0x3 matrix.
    {
        CscMatrix A = CscMatrix::zeros(0, 3);
        CHECK(A.check_format());
        CHECK(!A.is_square());
        CHECK(A.is_triu());
        std::vector<Triplet> empty_trips;
        CscMatrix B = CscMatrix::from_triplets(0, 3, empty_trips);
        CHECK(A.check_equal_sparsity(B));
        std::vector<double> x3 = {1.0, 2.0, 3.0};
        std::vector<double> y0;
        A.gemv(y0, x3, 1.0, 0.0);
        std::vector<double> z3 = {5.0, -2.0, 4.0};
        A.tgemv(z3, y0, 1.0, 0.5);
        CHECK(z3[0] == doctest::Approx(2.5));
        CHECK(z3[1] == doctest::Approx(-1.0));
        CHECK(z3[2] == doctest::Approx(2.0));
        CscMatrix At = A.transpose();
        CHECK(At.nrows == 3);
        CHECK(At.ncols == 0);
        CHECK(At.check_format());
    }
    // 3x0 matrix.
    {
        CscMatrix A = CscMatrix::zeros(3, 0);
        CHECK(A.check_format());
        CHECK(!A.is_square());
        std::vector<double> x0;
        std::vector<double> y3 = {2.0, -4.0, 6.0};
        A.gemv(y3, x0, 1.0, 0.5);
        CHECK(y3[0] == doctest::Approx(1.0));
        CHECK(y3[1] == doctest::Approx(-2.0));
        CHECK(y3[2] == doctest::Approx(3.0));
        std::vector<double> z0;
        A.tgemv(z0, y3, 1.0, 1.0);
        CscMatrix At = A.transpose();
        CHECK(At.nrows == 0);
        CHECK(At.ncols == 3);
        CHECK(At.check_format());
    }
}

TEST_CASE("csc construction throws on dimension mismatch or out-of-range") {
    const std::vector<double> data = {1.0, 2.0, 3.0, 4.0, 5.0};
    CHECK_THROWS_AS(CscMatrix::from_dense_colmajor(data, 2, 3), std::invalid_argument);
    CHECK_THROWS_AS(CscMatrix::from_rows(data, 2, 3), std::invalid_argument);

    const std::vector<Triplet> oob_row = {{2, 0, 1.0}};
    CHECK_THROWS_AS(CscMatrix::from_triplets(2, 2, oob_row), std::out_of_range);
    const std::vector<Triplet> oob_col = {{0, 2, 1.0}};
    CHECK_THROWS_AS(CscMatrix::from_triplets(2, 2, oob_col), std::out_of_range);
}

TEST_CASE("csc scaling norms vcat select_rows to_triu and dropzeros") {
    // Rectangular 3x2 matrix: [[2, -6], [0, 4], [-5, 1]]
    const std::vector<double> dense_cm = {2.0, 0.0, -5.0, -6.0, 4.0, 1.0};
    CscMatrix A = CscMatrix::from_dense_colmajor(dense_cm, 3, 2);
    REQUIRE(A.check_format());
    CHECK(A.index_to_coord(0) == std::pair<std::size_t, std::size_t>{0, 0});
    CHECK(A.index_to_coord(1) == std::pair<std::size_t, std::size_t>{2, 0});
    CHECK(A.index_to_coord(2) == std::pair<std::size_t, std::size_t>{0, 1});
    CHECK(A.index_to_coord(4) == std::pair<std::size_t, std::size_t>{2, 1});

    // Row and column norms.
    std::vector<double> rnorms(3, 99.0);
    A.row_norms(rnorms);
    CHECK(rnorms[0] == doctest::Approx(6.0));
    CHECK(rnorms[1] == doctest::Approx(4.0));
    CHECK(rnorms[2] == doctest::Approx(5.0));

    std::vector<double> cnorms = {10.0, 1.0};
    std::vector<double> rnorms2(3, 99.0);
    A.col_row_norms_no_reset(cnorms, rnorms2);
    CHECK(cnorms[0] == doctest::Approx(10.0));  // kept prior larger norm
    CHECK(cnorms[1] == doctest::Approx(6.0));
    CHECK(rnorms2[0] == doctest::Approx(6.0));
    CHECK(rnorms2[1] == doctest::Approx(4.0));
    CHECK(rnorms2[2] == doctest::Approx(5.0));

    // lscale, rscale, lrscale, and lrscale_col_norms.
    CscMatrix B = A;
    const std::vector<double> l = {0.5, 2.0, -1.0};
    const std::vector<double> r = {3.0, -0.5};
    B.lscale(l);
    B.rscale(r);
    CscMatrix C = A;
    C.lrscale(l, r);
    CHECK(B.check_equal_sparsity(C));
    for (std::size_t p = 0; p < B.nnz(); ++p) CHECK(B.nzval[p] == doctest::Approx(C.nzval[p]));

    CscMatrix D = A;
    std::vector<double> lr_cnorms(2, 0.0);
    D.lrscale_col_norms(l, r, lr_cnorms);
    for (std::size_t p = 0; p < D.nnz(); ++p) CHECK(D.nzval[p] == doctest::Approx(C.nzval[p]));
    // Scaled matrix columns: col0 = [3, 0, 15], col1 = [1.5, -4, 0.5]
    CHECK(lr_cnorms[0] == doctest::Approx(15.0));
    CHECK(lr_cnorms[1] == doctest::Approx(4.0));

    D.scale(2.0);
    CHECK(D.nzval[0] == doctest::Approx(2.0 * C.nzval[0]));
    D.negate();
    CHECK(D.nzval[0] == doctest::Approx(-2.0 * C.nzval[0]));

    // vcat and select_rows edge cases (empty selection & all kept).
    CscMatrix V = CscMatrix::vcat(A, A);
    CHECK(V.nrows == 6);
    CHECK(V.ncols == 2);
    CHECK(V.nnz() == 2 * A.nnz());
    CHECK(V.check_format());

    CscMatrix none = A.select_rows({false, false, false});
    CHECK(none.nrows == 0);
    CHECK(none.ncols == 2);
    CHECK(none.nnz() == 0);
    CHECK(none.check_format());

    // to_triu on nonsymmetric 3x3 drops strictly lower entries.
    const std::vector<double> ns = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0};
    CscMatrix NS = CscMatrix::from_rows(ns, 3, 3);
    CscMatrix U = NS.to_triu();
    CHECK(U.is_triu());
    CHECK(U.nnz() == 6);
    CHECK(U.check_format());

    // dropzeros when no zeros vs all zeros.
    CHECK(U.dropzeros() == 0);
    CscMatrix AllZero(2, 2, {0, 1, 2}, {0, 1}, {0.0, 0.0});
    CHECK(AllZero.dropzeros() == 2);
    CHECK(AllZero.nnz() == 0);
    CHECK(AllZero.colptr == std::vector<std::size_t>{0, 0, 0});
}

TEST_CASE("csc gemv tgemv symv_upper beta != 0 and quad_form aliasing") {
    // A = [[2, -1, 0], [3, 4, -2]]
    const std::vector<double> Arows = {2.0, -1.0, 0.0, 3.0, 4.0, -2.0};
    CscMatrix A = CscMatrix::from_rows(Arows, 2, 3);
    const std::vector<double> x = {1.0, -2.0, 3.0};
    // Ax = [4, -11]

    // gemv with beta = 1.0 and beta = -0.5.
    std::vector<double> y1 = {10.0, 20.0};
    A.gemv(y1, x, 2.0, 1.0);
    CHECK(y1[0] == doctest::Approx(18.0));
    CHECK(y1[1] == doctest::Approx(-2.0));

    std::vector<double> y2 = {10.0, 20.0};
    A.gemv(y2, x, 1.5, -0.5);
    CHECK(y2[0] == doctest::Approx(1.0));
    CHECK(y2[1] == doctest::Approx(-26.5));

    // tgemv with beta = 1.0 and beta = -2.0.
    const std::vector<double> w = {3.0, -1.0};
    // A^T w = [3, -7, 2]
    std::vector<double> z1 = {1.0, 2.0, 3.0};
    A.tgemv(z1, w, 2.0, 1.0);
    CHECK(z1[0] == doctest::Approx(7.0));
    CHECK(z1[1] == doctest::Approx(-12.0));
    CHECK(z1[2] == doctest::Approx(7.0));

    std::vector<double> z2 = {1.0, 2.0, 3.0};
    A.tgemv(z2, w, 1.0, -2.0);
    CHECK(z2[0] == doctest::Approx(1.0));
    CHECK(z2[1] == doctest::Approx(-11.0));
    CHECK(z2[2] == doctest::Approx(-4.0));

    // Symmetric upper P = [[4, 1, -2], [1, 5, 3], [-2, 3, 6]].
    const std::vector<double> Prows = {4.0, 1.0, -2.0, 0.0, 5.0, 3.0, 0.0, 0.0, 6.0};
    CscMatrix Pu = CscMatrix::from_rows(Prows, 3, 3).to_triu();
    // Px = [4 - 2 - 6, 1 - 10 + 9, -2 - 6 + 18] = [-4, 0, 10]
    std::vector<double> sy1 = {2.0, -3.0, 4.0};
    Pu.symv_upper(sy1, x, 2.0, 1.0);
    CHECK(sy1[0] == doctest::Approx(-6.0));
    CHECK(sy1[1] == doctest::Approx(-3.0));
    CHECK(sy1[2] == doctest::Approx(24.0));

    std::vector<double> sy2 = {2.0, -3.0, 4.0};
    Pu.symv_upper(sy2, x, 1.0, -0.5);
    CHECK(sy2[0] == doctest::Approx(-5.0));
    CHECK(sy2[1] == doctest::Approx(1.5));
    CHECK(sy2[2] == doctest::Approx(8.0));

    // quad_form(x, x) uses the aliased fast path (x.data() == y.data()).
    // x^T P x = 1*(-4) + (-2)*0 + 3*10 = 26.
    std::vector<double> x_copy = x;
    CHECK(Pu.quad_form(x, x) == doctest::Approx(26.0));
    CHECK(Pu.quad_form(x, x_copy) == doctest::Approx(26.0));
}

TEST_CASE("simd kernels parity across tail and vector widths") {
    const std::size_t lengths[] = {0, 1, 3, 4, 7, 8, 15, 16, 17, 64};
    for (std::size_t n : lengths) {
        std::vector<double> x(n), y(n), d(n);
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = static_cast<double>((i % 7) - 3) + 0.25 * static_cast<double>(i);
            y[i] = static_cast<double>((i % 5) - 2) * 1.5 - 0.1 * static_cast<double>(i);
            d[i] = 0.5 + 0.2 * static_cast<double>(i % 4);
        }

        // Reference scalar expectations.
        double ref_dot = 0.0, ref_xx = 0.0, ref_yy = 0.0, ref_dist2 = 0.0;
        double ref_sum = 0.0, ref_sum_pos = 0.0;
        double ref_min = kInf, ref_max = -kInf;
        double ref_ninf = 0.0, ref_ninf_scaled = 0.0, ref_ninf_diff = 0.0;
        double ref_n2_scaled = 0.0, ref_n2_shifted = 0.0, ref_dot_shifted = 0.0;
        const double alpha = -0.35;
        for (std::size_t i = 0; i < n; ++i) {
            ref_dot += x[i] * y[i];
            ref_xx += x[i] * x[i];
            ref_yy += y[i] * y[i];
            const double diff = x[i] - y[i];
            ref_dist2 += diff * diff;
            ref_sum += x[i];
            if (x[i] > 0.0) ref_sum_pos += x[i];
            ref_min = std::min(ref_min, x[i]);
            ref_max = std::max(ref_max, x[i]);
            ref_ninf = std::max(ref_ninf, std::abs(x[i]));
            ref_ninf_scaled = std::max(ref_ninf_scaled, std::abs(x[i] * d[i]));
            ref_ninf_diff = std::max(ref_ninf_diff, std::abs(x[i] - y[i]));
            const double xd = x[i] * d[i];
            ref_n2_scaled += xd * xd;
            const double xs = x[i] + alpha * y[i];
            ref_n2_shifted += xs * xs;
            ref_dot_shifted += (x[i] + alpha * d[i]) * (y[i] + alpha * d[i]);
        }

        CHECK(simd::dot(x, y) == doctest::Approx(ref_dot).epsilon(1e-12));
        double xx = -1.0, xy = -1.0, yy = -1.0;
        simd::dot3(x, y, xx, xy, yy);
        CHECK(xx == doctest::Approx(ref_xx).epsilon(1e-12));
        CHECK(xy == doctest::Approx(ref_dot).epsilon(1e-12));
        CHECK(yy == doctest::Approx(ref_yy).epsilon(1e-12));
        CHECK(simd::dist2(x, y) == doctest::Approx(ref_dist2).epsilon(1e-12));
        CHECK(simd::sum(x) == doctest::Approx(ref_sum).epsilon(1e-12));
        CHECK(simd::sum_positive(x) == doctest::Approx(ref_sum_pos).epsilon(1e-12));
        CHECK(simd::minimum(x) == ref_min);
        CHECK(simd::maximum(x) == ref_max);
        CHECK(simd::norm_inf(x) == doctest::Approx(ref_ninf).epsilon(1e-12));
        CHECK(simd::norm_inf_scaled(x, d) == doctest::Approx(ref_ninf_scaled).epsilon(1e-12));
        CHECK(simd::norm_inf_diff(x, y) == doctest::Approx(ref_ninf_diff).epsilon(1e-12));
        CHECK(simd::all_finite(x));
        CHECK(norm2(x) == doctest::Approx(std::sqrt(ref_xx)).epsilon(1e-12));
        CHECK(norm2_scaled(x, d) == doctest::Approx(std::sqrt(ref_n2_scaled)).epsilon(1e-12));
        CHECK(norm2_shifted(x, y, alpha) ==
              doctest::Approx(std::sqrt(ref_n2_shifted)).epsilon(1e-12));
        CHECK(simd::dot_shifted(x, y, d, d, alpha) ==
              doctest::Approx(ref_dot_shifted).epsilon(1e-12));

        // clip
        std::vector<double> xc = x;
        simd::clip(xc, -1.0, 2.0);
        for (std::size_t i = 0; i < n; ++i) {
            CHECK(xc[i] == doctest::Approx(clarabel::clip(x[i], -1.0, 2.0)));
        }

        // equilibrate_step: test zero-entry replacement and clamping to [lo, hi].
        std::vector<double> work(n), accum(n, 2.0), rhs(n);
        std::vector<double> ref_work = work, ref_accum = accum, ref_rhs = rhs;
        const double lo = 1e-2, hi = 1e2;
        double ref_max_rhs = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            work[i] = (i % 5 == 0) ? 0.0 : (0.0001 + 100.0 * static_cast<double>(i % 4));
            rhs[i] = static_cast<double>(i + 1) * ((i % 2 == 0) ? 1.0 : -1.0);
            ref_work[i] = work[i];
            ref_rhs[i] = rhs[i];

            const double w0 = (ref_work[i] == 0.0) ? 1.0 : ref_work[i];
            const double inv_a = 1.0 / ref_accum[i];
            double w = 1.0 / std::sqrt(w0);
            w = std::max(lo * inv_a, std::min(hi * inv_a, w));
            ref_work[i] = w;
            ref_accum[i] *= w;
            ref_rhs[i] *= w;
            ref_max_rhs = std::max(ref_max_rhs, std::abs(ref_rhs[i]));
        }
        const double max_rhs = simd::equilibrate_step(work, accum, rhs, lo, hi);
        CHECK(max_rhs == doctest::Approx(ref_max_rhs).epsilon(1e-12));
        for (std::size_t i = 0; i < n; ++i) {
            CHECK(work[i] == doctest::Approx(ref_work[i]).epsilon(1e-12));
            CHECK(accum[i] == doctest::Approx(ref_accum[i]).epsilon(1e-12));
            CHECK(rhs[i] == doctest::Approx(ref_rhs[i]).epsilon(1e-12));
        }
    }
}

TEST_CASE("simd nan and infinity propagation checks") {
    const double nan_val = std::numeric_limits<double>::quiet_NaN();
    const double inf_val = std::numeric_limits<double>::infinity();

    for (std::size_t n : {std::size_t{1}, std::size_t{3}, std::size_t{4}, std::size_t{7},
                          std::size_t{8}, std::size_t{15}, std::size_t{16}, std::size_t{17}}) {
        for (std::size_t pos : {std::size_t{0}, n / 2, n - 1}) {
            std::vector<double> x(n, 1.5);
            x[pos] = nan_val;
            CHECK(!simd::all_finite(x));
            CHECK(std::isnan(simd::norm_inf(x)));
            CHECK(std::isnan(norm2(x)));

            x[pos] = inf_val;
            CHECK(!simd::all_finite(x));
            x[pos] = -inf_val;
            CHECK(!simd::all_finite(x));
        }

        // equilibrate_step NaN propagation in rhs.
        std::vector<double> work(n, 4.0), accum(n, 1.0), rhs(n, 1.0);
        rhs[n - 1] = nan_val;
        CHECK(std::isnan(simd::equilibrate_step(work, accum, rhs, 1e-3, 1e3)));
    }

    // Multi-chunk pnorm_inf NaN propagation in a trailing chunk (> 8192).
    std::vector<double> big(20000, 2.0);
    big[15000] = nan_val;
    ThreadPool pool(2);
    CHECK(std::isnan(pnorm_inf(big, nullptr)));
    CHECK(std::isnan(pnorm_inf(big, &pool)));
}

TEST_CASE("pnorm2 and pnorm2_scaled blue scaling overflow and underflow") {
    ThreadPool pool(4);

    // Small single-chunk Blue-scaling overflow & underflow.
    {
        std::vector<double> big_small = {3.0e155, 4.0e155, 0.0, 0.0, 0.0};
        std::vector<double> d_ones(5, 1.0);
        CHECK(norm2(big_small) == doctest::Approx(5.0e155).epsilon(1e-12));
        CHECK(norm2_scaled(big_small, d_ones) == doctest::Approx(5.0e155).epsilon(1e-12));
        CHECK(pnorm2(big_small, &pool) == doctest::Approx(5.0e155).epsilon(1e-12));
        CHECK(pnorm2_scaled(big_small, d_ones, &pool) == doctest::Approx(5.0e155).epsilon(1e-12));

        std::vector<double> tiny_small = {3.0e-165, 4.0e-165, 0.0, 0.0, 0.0};
        CHECK(norm2(tiny_small) == doctest::Approx(5.0e-165).epsilon(1e-12));
        CHECK(norm2_scaled(tiny_small, d_ones) == doctest::Approx(5.0e-165).epsilon(1e-12));
        CHECK(pnorm2(tiny_small, &pool) == doctest::Approx(5.0e-165).epsilon(1e-12));
        CHECK(pnorm2_scaled(tiny_small, d_ones, &pool) == doctest::Approx(5.0e-165).epsilon(1e-12));
    }

    // Multi-chunk (> kVecGrain = 8192) overflow (1e155) and underflow (1e-165).
    const std::size_t n = 20000;
    {
        std::vector<double> x(n, 1.0e155);
        std::vector<double> x_base(n, 1.0e100);
        std::vector<double> d(n, 1.0e55);
        const double expected = std::sqrt(static_cast<double>(n)) * 1.0e155;

        const double s_n2 = pnorm2(x, nullptr);
        const double p_n2 = pnorm2(x, &pool);
        CHECK(std::isfinite(s_n2));
        CHECK(s_n2 == doctest::Approx(expected).epsilon(1e-12));
        CHECK(p_n2 == s_n2);

        const double s_n2s = pnorm2_scaled(x_base, d, nullptr);
        const double p_n2s = pnorm2_scaled(x_base, d, &pool);
        CHECK(std::isfinite(s_n2s));
        CHECK(s_n2s == doctest::Approx(expected).epsilon(1e-12));
        CHECK(p_n2s == s_n2s);
    }
    {
        std::vector<double> x(n, 1.0e-165);
        std::vector<double> x_base(n, 1.0e-100);
        std::vector<double> d(n, 1.0e-65);
        const double expected = std::sqrt(static_cast<double>(n)) * 1.0e-165;

        const double s_n2 = pnorm2(x, nullptr);
        const double p_n2 = pnorm2(x, &pool);
        CHECK(s_n2 > 0.0);
        CHECK(s_n2 == doctest::Approx(expected).epsilon(1e-12));
        CHECK(p_n2 == s_n2);

        const double s_n2s = pnorm2_scaled(x_base, d, nullptr);
        const double p_n2s = pnorm2_scaled(x_base, d, &pool);
        CHECK(s_n2s > 0.0);
        CHECK(s_n2s == doctest::Approx(expected).epsilon(1e-12));
        CHECK(p_n2s == s_n2s);
    }
}

TEST_CASE("csc overflow, bad index bounds, and scaled norm nan parity") {
    const std::size_t half_max = std::numeric_limits<std::size_t>::max() / 2 + 1;
    std::vector<double> small = {1.0};
    CHECK_THROWS_AS(CscMatrix::from_dense_colmajor(small, half_max, 2), std::invalid_argument);
    CHECK_THROWS_AS(CscMatrix::from_rows(small, 2, half_max), std::invalid_argument);

    CscMatrix A = CscMatrix::identity(2);
    CscMatrix B = CscMatrix::identity(3);
    CHECK_THROWS_AS(CscMatrix::vcat(A, B), std::invalid_argument);
    CHECK_THROWS_AS(A.select_rows({true}), std::invalid_argument);
    CHECK_THROWS_AS(A.index_to_coord(2), std::out_of_range);

    const double nan_val = std::numeric_limits<double>::quiet_NaN();
    for (std::size_t n : {std::size_t{1}, std::size_t{3}, std::size_t{4}, std::size_t{7},
                          std::size_t{8}, std::size_t{15}, std::size_t{16}, std::size_t{17}}) {
        for (std::size_t pos : {std::size_t{0}, n / 2, n - 1}) {
            std::vector<double> x(n, 2.0), y(n, 1.0), d(n, 0.5);
            x[pos] = nan_val;
            CHECK(std::isnan(simd::norm_inf_scaled(x, d)));
            CHECK(std::isnan(simd::norm_inf_diff(x, y)));

            x[pos] = 2.0;
            d[pos] = nan_val;
            CHECK(std::isnan(simd::norm_inf_scaled(x, d)));

            y[pos] = nan_val;
            CHECK(std::isnan(simd::norm_inf_diff(x, y)));
        }
    }
}
