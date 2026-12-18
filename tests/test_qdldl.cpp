#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "clarabel/csc.hpp"
#include "core/cones.hpp"
#include "kkt/direct_ldl.hpp"
#include "qdldl/amd.hpp"
#include "qdldl/qdldl.hpp"

using namespace clarabel;

namespace {

double max_residual(const CscMatrix& K, const std::vector<double>& x, const std::vector<double>& b,
                    const std::vector<double>& dsigns_dummy = {}) {
    (void)dsigns_dummy;
    std::vector<double> y(K.nrows, 0.0);
    // Use full symmetric product from upper triangular storage.
    K.symv_upper(y, x, 1.0, 0.0);
    double err = 0.0;
    for (std::size_t i = 0; i < b.size(); ++i) err = std::max(err, std::abs(y[i] - b[i]));
    return err;
}

}  // namespace

TEST_CASE("amd returns valid ordering") {
    // 5x5 arrow pattern in upper triangular CSC.
    CscMatrix A = CscMatrix::spalloc(5, 5, 9);
    A.colptr = {0, 1, 3, 5, 7, 9};
    A.rowval = {0, 0, 1, 0, 2, 0, 3, 0, 4};
    A.nzval.assign(9, 1.0);

    auto res = amd::order(5, A.colptr, A.rowval);
    CHECK(res.perm.size() == 5);
    CHECK(res.iperm.size() == 5);
    std::vector<std::size_t> seen(5, 0);
    for (std::size_t i = 0; i < 5; ++i) {
        CHECK(res.perm[i] < 5);
        CHECK(res.iperm[res.perm[i]] == i);
        seen[res.perm[i]]++;
    }
    for (std::size_t i = 0; i < 5; ++i) CHECK(seen[i] == 1);

    // Empty matrix.
    auto empty = amd::order(0, std::vector<std::size_t>{0}, std::vector<std::size_t>{});
    CHECK(empty.perm.empty());
}

TEST_CASE("qdldl factor and solve symmetric positive definite") {
    // 3x3 SPD tridiagonal [[4,1,0],[1,4,1],[0,1,4]] stored upper triangular.
    CscMatrix A = CscMatrix::spalloc(3, 3, 6);
    A.colptr = {0, 1, 3, 6};
    A.rowval = {0, 0, 1, 0, 1, 2};
    A.nzval = {4.0, 1.0, 4.0, 0.0, 1.0, 4.0};

    qdldl::QdldlFactorization ldl;
    qdldl::Settings opts;
    opts.has_perm = true;
    opts.perm = {0, 1, 2};
    REQUIRE(ldl.init(A, opts));
    REQUIRE(ldl.refactor());

    const std::vector<double> x_true = {1.0, 2.0, 3.0};
    std::vector<double> b(3, 0.0);
    A.symv_upper(b, x_true, 1.0, 0.0);
    std::vector<double> x(3, 0.0);
    ldl.solve(x, b);
    for (std::size_t i = 0; i < 3; ++i) CHECK(x[i] == doctest::Approx(x_true[i]).epsilon(1e-12));

    // Update an entry and refactor.
    ldl.update_values(std::vector<std::size_t>{0}, std::vector<double>{8.0});
    REQUIRE(ldl.refactor());
    std::vector<double> x2(3, 0.0);
    ldl.solve(x2, b);
    // New matrix has diagonal 8 at row 0, and unchanged row 1: 1*x0 + 4*x1 + 1*x2 = b1.
    CHECK(8.0 * x2[0] + x2[1] == doctest::Approx(b[0]).epsilon(1e-12));
    CHECK(x2[0] + 4.0 * x2[1] + x2[2] == doctest::Approx(b[1]).epsilon(1e-12));
}

TEST_CASE("qdldl factor and solve quasidefinite with custom permutation and signs") {
    // Quasidefinite upper triangular matrix K =
    // [[2, 1, 0], [1, -2, 1], [0, 1, -3]]? Let us use positive/negative blocks
    // K = [[2, 1, 0],[1,-3,1],[0,1,-2]] stored triu:
    // col0: (0,0)=2; col1: (0,1)=1,(1,1)=-3; col2: (0,2)=0,(1,2)=1,(2,2)=-2
    CscMatrix K = CscMatrix::spalloc(3, 3, 6);
    K.colptr = {0, 1, 3, 6};
    K.rowval = {0, 0, 1, 0, 1, 2};
    K.nzval = {2.0, 1.0, -3.0, 0.0, 1.0, -2.0};

    qdldl::QdldlFactorization ldl;
    qdldl::Settings opts;
    opts.has_perm = true;
    opts.perm = {2, 0, 1};
    opts.has_dsigns = true;
    opts.dsigns = {1, -1, -1};
    REQUIRE(ldl.init(K, opts));
    REQUIRE(ldl.refactor());

    const std::vector<double> x_true = {0.5, -1.0, 2.0};
    std::vector<double> b(3, 0.0);
    K.symv_upper(b, x_true, 1.0, 0.0);
    std::vector<double> x(3, 0.0);
    ldl.solve(x, b);
    for (std::size_t i = 0; i < 3; ++i) CHECK(x[i] == doctest::Approx(x_true[i]).epsilon(1e-12));
    CHECK(max_residual(K, x, b) < 1e-12);
}

TEST_CASE("qdldl works with automatic amd ordering") {
    // Larger sparse SPD matrix: tridiagonal n=20.
    const std::size_t n = 20;
    std::vector<Triplet> trips;
    for (std::size_t i = 0; i < n; ++i) {
        trips.push_back({i, i, 4.0});
        if (i + 1 < n) {
            trips.push_back({i, i + 1, -1.0});
        }
    }
    CscMatrix A = CscMatrix::from_triplets(n, n, trips);
    CHECK(A.is_triu());

    qdldl::QdldlFactorization ldl;
    REQUIRE(ldl.init(A));

    std::vector<double> x_true(n);
    for (std::size_t i = 0; i < n; ++i) x_true[i] = std::sin(static_cast<double>(i) + 1.0);
    std::vector<double> b(n, 0.0);
    A.symv_upper(b, x_true, 1.0, 0.0);
    std::vector<double> x(n, 0.0);
    ldl.solve(x, b);
    CHECK(max_residual(A, x, b) < 1e-11);
}

TEST_CASE("qdldl n=0 and n=1 edge cases") {
    // n = 0
    {
        CscMatrix A = CscMatrix::zeros(0, 0);
        qdldl::QdldlFactorization ldl;
        REQUIRE(ldl.init(A));
        CHECK(ldl.n() == 0);
        CHECK(ldl.nnz_A() == 0);
        CHECK(ldl.nnz_L() == 0);
        CHECK(ldl.positive_inertia() == 0);
        CHECK(ldl.regularize_count() == 0);
        CHECK(ldl.max_abs_diag() == doctest::Approx(0.0));
        REQUIRE(ldl.refactor());
        std::vector<double> x, b;
        ldl.solve(x, b);
        ldl.symv_residual_permuted(nullptr, nullptr, nullptr);
    }

    // n = 1 positive
    {
        CscMatrix A(1, 1, {0, 1}, {0}, {5.0});
        qdldl::QdldlFactorization ldl;
        REQUIRE(ldl.init(A));
        CHECK(ldl.n() == 1);
        CHECK(ldl.positive_inertia() == 1);
        CHECK(ldl.max_abs_diag() == doctest::Approx(5.0));
        std::vector<double> b = {15.0}, x(1, 0.0);
        ldl.solve(x, b);
        CHECK(x[0] == doctest::Approx(3.0).epsilon(1e-12));
    }

    // n = 1 negative quasidefinite
    {
        CscMatrix A(1, 1, {0, 1}, {0}, {-4.0});
        qdldl::QdldlFactorization ldl;
        qdldl::Settings opts;
        opts.has_dsigns = true;
        opts.dsigns = {-1};
        REQUIRE(ldl.init(A, opts));
        CHECK(ldl.positive_inertia() == 0);
        CHECK(ldl.max_abs_diag() == doctest::Approx(4.0));
        std::vector<double> b = {10.0}, x(1, 0.0);
        ldl.solve(x, b);
        CHECK(x[0] == doctest::Approx(-2.5).epsilon(1e-12));
    }
}

TEST_CASE("qdldl disconnected two-block quasidefinite matrix") {
    // Block 1 (rows 0..1): [[4, 1], [1, 3]] (SPD)
    // Block 2 (rows 2..3): [[-5, 2], [2, -6]] (SND)
    CscMatrix K = CscMatrix::from_triplets(
        4, 4,
        std::vector<Triplet>{
            {0, 0, 4.0}, {0, 1, 1.0}, {1, 1, 3.0}, {2, 2, -5.0}, {2, 3, 2.0}, {3, 3, -6.0}});
    REQUIRE(K.is_triu());

    qdldl::QdldlFactorization ldl;
    qdldl::Settings opts;
    opts.has_dsigns = true;
    opts.dsigns = {1, 1, -1, -1};
    REQUIRE(ldl.init(K, opts));
    CHECK(ldl.positive_inertia() == 2);

    const std::vector<double> x_true = {1.5, -2.0, 0.5, 3.0};
    std::vector<double> b(4, 0.0), x(4, 0.0);
    K.symv_upper(b, x_true, 1.0, 0.0);
    ldl.solve(x, b);
    for (std::size_t i = 0; i < 4; ++i) CHECK(x[i] == doctest::Approx(x_true[i]).epsilon(1e-12));
    CHECK(max_residual(K, x, b) < 1e-12);
}

TEST_CASE("qdldl init rejects malformed duplicate non-square non-triu and bad perm") {
    qdldl::QdldlFactorization ldl;

    // Non-square
    CHECK(!ldl.init(CscMatrix::zeros(2, 3)));

    // Non-triu (entry below diagonal)
    {
        CscMatrix L(2, 2, {0, 2, 3}, {0, 1, 1}, {4.0, 1.0, 4.0});
        CHECK(L.check_format());
        CHECK(!L.is_triu());
        CHECK(!ldl.init(L));
    }

    // Duplicate row index in column (violates check_format)
    {
        CscMatrix dup(2, 2, {0, 2, 3}, {0, 0, 1}, {4.0, 1.0, 4.0});
        CHECK(!dup.check_format());
        CHECK(!ldl.init(dup));
    }

    // Unsorted row index in column (violates check_format)
    {
        CscMatrix unsort(2, 2, {0, 1, 3}, {0, 1, 0}, {4.0, 4.0, 1.0});
        CHECK(!unsort.check_format());
        CHECK(!ldl.init(unsort));
    }

    // Invalid user permutation (duplicate, out of range, wrong size)
    CscMatrix I2 = CscMatrix::identity(2);
    {
        qdldl::Settings opts;
        opts.has_perm = true;
        opts.perm = {0, 0};
        CHECK(!ldl.init(I2, opts));
    }
    {
        qdldl::Settings opts;
        opts.has_perm = true;
        opts.perm = {0, 2};
        CHECK(!ldl.init(I2, opts));
    }
    {
        qdldl::Settings opts;
        opts.has_perm = true;
        opts.perm = {0};
        CHECK(!ldl.init(I2, opts));
    }
}

TEST_CASE("qdldl empty column requires regularization") {
    // 3x3 matrix with column 1 completely empty: diag(4, 0, 5)
    CscMatrix A(3, 3, {0, 1, 1, 2}, {0, 2}, {4.0, 5.0});
    REQUIRE(A.check_format());
    REQUIRE(A.is_triu());

    {
        qdldl::QdldlFactorization ldl;
        qdldl::Settings opts;
        opts.regularize_enable = false;
        CHECK(!ldl.init(A, opts));
    }

    {
        qdldl::QdldlFactorization ldl;
        qdldl::Settings opts;
        opts.has_perm = true;
        opts.perm = {0, 1, 2};
        opts.regularize_enable = true;
        opts.regularize_eps = 1e-12;
        opts.regularize_delta = 1e-6;
        REQUIRE(ldl.init(A, opts));
        CHECK(ldl.regularize_count() == 1);
        std::vector<double> b = {8.0, 3.0, 10.0}, x(3, 0.0);
        ldl.solve(x, b);
        CHECK(x[0] == doctest::Approx(2.0).epsilon(1e-12));
        CHECK(x[1] == doctest::Approx(3.0 / 1e-6).epsilon(1e-12));
        CHECK(x[2] == doctest::Approx(2.0).epsilon(1e-12));
    }
}

TEST_CASE("qdldl scale_values offset_values and dynamic regularization") {
    // A = [[4, 1, 0], [1, 4, 1], [0, 1, 4]] (stored upper triangular)
    CscMatrix A(3, 3, {0, 1, 3, 5}, {0, 0, 1, 1, 2}, {4.0, 1.0, 4.0, 1.0, 4.0});
    // Entry indices in A: 0:(0,0)=4, 1:(0,1)=1, 2:(1,1)=4, 3:(1,2)=1, 4:(2,2)=4
    qdldl::QdldlFactorization ldl;
    qdldl::Settings opts;
    opts.has_perm = true;
    opts.perm = {0, 1, 2};
    opts.has_dsigns = true;
    opts.dsigns = {1, 1, 1};
    REQUIRE(ldl.init(A, opts));
    CHECK(ldl.regularize_count() == 0);

    // Scale diagonal entries by 2.0 -> diagonals become 8.0.
    ldl.scale_values(std::vector<std::size_t>{0, 2, 4}, 2.0);
    // Offset entries: diag 0 by +2.0 (to 10.0), diag 1 by -1.0 (to 7.0), diag 2 unchanged (0 sign).
    ldl.offset_values(std::vector<std::size_t>{0, 2, 4}, 2.0, std::vector<std::int8_t>{1, 0, -1});
    // Resulting diagonals: (0,0)=10.0, (1,1)=8.0, (2,2)=6.0
    REQUIRE(ldl.refactor());
    CHECK(ldl.max_abs_diag() == doctest::Approx(10.0));

    CscMatrix A_mod = A;
    A_mod.nzval[0] = 10.0;
    A_mod.nzval[2] = 8.0;
    A_mod.nzval[4] = 6.0;
    const std::vector<double> x_true = {1.0, -2.0, 0.5};
    std::vector<double> b(3, 0.0), x(3, 0.0);
    A_mod.symv_upper(b, x_true, 1.0, 0.0);
    ldl.solve(x, b);
    CHECK(max_residual(A_mod, x, b) < 1e-12);

    // Zero out pivot (1,1) to trigger dynamic regularization.
    ldl.update_values(std::vector<std::size_t>{0, 1, 2, 3, 4},
                      std::vector<double>{1.0, 1.0, 1.0, 0.0, 4.0});
    // Now row/col 0..1 submatrix [[1,1],[1,1]] is singular: d1 = 1 - 1*1 = 0!
    REQUIRE(ldl.refactor());
    CHECK(ldl.regularize_count() == 1);

    // Disabling dynamic regularization causes refactor() to fail on the zero pivot.
    ldl.set_regularization(false, 1e-12, 1e-7);
    CHECK(!ldl.refactor());

    // Static regularization rescues the zero pivot without dynamic regularization.
    REQUIRE(ldl.refactor(1e-6));
    CHECK(ldl.regularize_count() == 0);
}

TEST_CASE("qdldl nan and inf pivots fail refactor") {
    CscMatrix A(2, 2, {0, 1, 3}, {0, 0, 1}, {4.0, 1.0, 4.0});
    qdldl::QdldlFactorization ldl;
    qdldl::Settings opts;
    opts.has_perm = true;
    opts.perm = {0, 1};
    opts.regularize_enable = true;
    REQUIRE(ldl.init(A, opts));

    const double nan_val = std::numeric_limits<double>::quiet_NaN();
    const double inf_val = std::numeric_limits<double>::infinity();

    // NaN at pivot 0
    ldl.update_values(std::vector<std::size_t>{0}, std::vector<double>{nan_val});
    CHECK(!ldl.refactor());

    // Inf at pivot 0
    ldl.update_values(std::vector<std::size_t>{0}, std::vector<double>{inf_val});
    CHECK(!ldl.refactor());

    // Restore pivot 0; NaN at pivot 1
    ldl.update_values(std::vector<std::size_t>{0, 2}, std::vector<double>{4.0, nan_val});
    CHECK(!ldl.refactor());

    // Inf at pivot 1
    ldl.update_values(std::vector<std::size_t>{2}, std::vector<double>{inf_val});
    CHECK(!ldl.refactor());
}

TEST_CASE("qdldl symv_residual_permuted and max_abs_diag") {
    // K = [[2, 10, 0], [10, -3, 1], [0, 1, -5]]
    // Off-diagonal 10 is larger in magnitude than any diagonal (max |diag| = 5).
    CscMatrix K(3, 3, {0, 1, 3, 5}, {0, 0, 1, 1, 2}, {2.0, 10.0, -3.0, 1.0, -5.0});
    qdldl::QdldlFactorization ldl;
    qdldl::Settings opts;
    opts.has_perm = true;
    opts.perm = {2, 0, 1};
    opts.has_dsigns = true;
    opts.dsigns = {1, -1, -1};
    REQUIRE(ldl.init(K, opts));

    CHECK(ldl.max_abs_diag() == doctest::Approx(5.0));

    // Check symv_residual_permuted: e = b_perm - (P K P^T) x_perm.
    const std::vector<double> x_orig = {1.0, -2.0, 3.0};
    const std::vector<double> b_orig = {4.0, 5.0, -6.0};
    std::vector<double> kx(3, 0.0);
    K.symv_upper(kx, x_orig, 1.0, 0.0);

    std::vector<double> x_perm(3), b_perm(3), e_perm(3, 0.0);
    for (std::size_t i = 0; i < 3; ++i) {
        x_perm[i] = x_orig[ldl.perm32()[i]];
        b_perm[i] = b_orig[ldl.perm32()[i]];
    }
    ldl.symv_residual_permuted(e_perm.data(), b_perm.data(), x_perm.data());
    for (std::size_t i = 0; i < 3; ++i) {
        const std::size_t orig = ldl.perm32()[i];
        CHECK(e_perm[i] == doctest::Approx(b_orig[orig] - kx[orig]).epsilon(1e-12));
    }

    // Solve in permuted space and verify residual is ~0.
    ldl.solve_permuted(x_perm.data(), b_perm.data());
    ldl.symv_residual_permuted(e_perm.data(), b_perm.data(), x_perm.data());
    for (double ei : e_perm) CHECK(std::abs(ei) < 1e-12);
}

TEST_CASE("qdldl n=64 banded and arrowhead sparse matrix contiguous kernels") {
    // Build a 64x64 SPD banded+arrowhead matrix with bandwidth 10 and identity perm
    // so both off-diagonal columns of A and factor columns of L have contiguous runs >= 8.
    const std::size_t n = 64;
    const std::size_t bw = 10;
    std::vector<Triplet> trips;
    for (std::size_t j = 0; j < n; ++j) {
        trips.push_back({j, j, 50.0});
        const std::size_t r0 = j > bw ? j - bw : 0;
        for (std::size_t i = r0; i < j; ++i) {
            trips.push_back({i, j, -0.5});
        }
        // Connect first 10 rows to last 2 columns for arrowhead fill.
        if (j >= n - 2) {
            for (std::size_t i = 0; i < 10; ++i) {
                if (i < r0) trips.push_back({i, j, 0.1});
            }
        }
    }
    CscMatrix A = CscMatrix::from_triplets(n, n, trips);
    REQUIRE(A.is_triu());

    qdldl::QdldlFactorization ldl;
    qdldl::Settings opts;
    opts.has_perm = true;
    opts.perm.resize(n);
    for (std::size_t i = 0; i < n; ++i) opts.perm[i] = i;
    REQUIRE(ldl.init(A, opts));
    CHECK(ldl.positive_inertia() == n);

    std::vector<double> x_true(n);
    for (std::size_t i = 0; i < n; ++i) {
        x_true[i] = std::cos(0.3 * static_cast<double>(i)) + 0.1 * static_cast<double>(i);
    }
    std::vector<double> b(n, 0.0), x(n, 0.0), e(n, 0.0);
    A.symv_upper(b, x_true, 1.0, 0.0);
    ldl.solve(x, b);
    for (std::size_t i = 0; i < n; ++i) CHECK(x[i] == doctest::Approx(x_true[i]).epsilon(1e-11));
    CHECK(max_residual(A, x, b) < 1e-11);

    ldl.symv_residual_permuted(e.data(), b.data(), x.data());
    for (double ei : e) CHECK(std::abs(ei) < 1e-11);
}

TEST_CASE("qdldl init rejects mismatched dsigns size") {
    CscMatrix A = CscMatrix::identity(3);
    qdldl::QdldlFactorization ldl;
    qdldl::Settings opts;
    opts.has_dsigns = true;
    opts.dsigns = {1, -1};  // length 2 != 3
    CHECK(!ldl.init(A, opts));
}

TEST_CASE("direct ldl linear solver info populates amd stats and resets static regularizer") {
    const std::size_t n = 4;
    const std::size_t m = 4;
    CscMatrix P = CscMatrix::identity(n);
    CscMatrix A = CscMatrix::identity(m);
    A.negate();
    CompositeCone cones(std::vector<ConeSpec>{ConeSpec::nonnegative(m)});
    Settings s;
    s.verbose = false;
    s.static_regularization_enable = true;
    s.static_regularization_constant = 1e-7;
    DirectLDLKKTSolver kkt(P, A, cones, m, n, s);
    REQUIRE(kkt.is_initialized());
    const LinearSolverInfo info = kkt.linear_solver_info();
    CHECK(info.name == "qdldl");
    CHECK(info.nnz_A > 0);
    CHECK(info.nnz_L > 0);
    CHECK(info.amd_lnz > 0);
    CHECK(info.amd_flops_ldl > 0);

    // Enabling static reg updates diagonal_regularizer(), disabling resets it to 0.0.
    cones.set_identity_scaling();
    REQUIRE(kkt.update(cones, s));
    CHECK(kkt.diagonal_regularizer() > 0.0);

    s.static_regularization_enable = false;
    REQUIRE(kkt.update(cones, s));
    CHECK(kkt.diagonal_regularizer() == 0.0);
}
