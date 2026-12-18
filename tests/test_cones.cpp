#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "algebra/dense.hpp"
#include "algebra/scalar.hpp"
#include "core/cones.hpp"

using namespace clarabel;

TEST_CASE("dense cholesky svd and eigenvalues") {
    using namespace dense;
    // SPD matrix [[4,1,1],[1,3,0],[1,0,2]] (column-major)
    Matrix A(3, 3);
    A(0, 0) = 4;
    A(1, 0) = 1;
    A(2, 0) = 1;
    A(0, 1) = 1;
    A(1, 1) = 3;
    A(2, 1) = 0;
    A(0, 2) = 1;
    A(1, 2) = 0;
    A(2, 2) = 2;
    Cholesky chol(3);
    REQUIRE(chol.factor(A));
    // Reconstruct L L^T == A.
    const Matrix& L = chol.L();
    for (std::size_t j = 0; j < 3; ++j) {
        for (std::size_t i = 0; i < 3; ++i) {
            double s = 0.0;
            for (std::size_t k = 0; k < 3; ++k) s += L(i, k) * L(j, k);
            CHECK(s == doctest::Approx(A(i, j)).epsilon(1e-12));
        }
    }
    CHECK(std::exp(chol.logdet()) == doctest::Approx(19.0).epsilon(1e-12));

    // SVD of nonsymmetric matrix [[3, 1],[1, 2]].
    Matrix B(2, 2);
    B(0, 0) = 3;
    B(1, 0) = 1;
    B(0, 1) = 1;
    B(1, 1) = 2;
    Svd svd(2);
    REQUIRE(svd.factor(B));
    const auto& s = svd.singular_values();
    CHECK(s[0] >= s[1]);
    CHECK(s[0] > 0.0);
    // Reconstruct U diag(s) Vt.
    Matrix U = svd.U();
    Matrix Vt = svd.Vt();
    for (std::size_t j = 0; j < 2; ++j) {
        for (std::size_t i = 0; i < 2; ++i) {
            double acc = 0.0;
            for (std::size_t k = 0; k < 2; ++k) acc += U(i, k) * s[k] * Vt(k, j);
            CHECK(acc == doctest::Approx(B(i, j)).epsilon(1e-10));
        }
    }

    // Eigenvalues of symmetric [[2,1],[1,2]] are {1,3}.
    Matrix S(2, 2);
    S(0, 0) = 2;
    S(1, 0) = 1;
    S(0, 1) = 1;
    S(1, 1) = 2;
    std::vector<double> eig;
    symmetric_eigenvalues(S, eig);
    REQUIRE(eig.size() == 2);
    std::sort(eig.begin(), eig.end());
    CHECK(eig[0] == doctest::Approx(1.0).epsilon(1e-12));
    CHECK(eig[1] == doctest::Approx(3.0).epsilon(1e-12));
}

TEST_CASE("svec conversions round trip") {
    using namespace dense;
    const std::vector<double> x = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    Matrix M(3, 3);
    svec_to_mat(M, x);
    // Diagonals.
    CHECK(M(0, 0) == doctest::Approx(1.0));
    CHECK(M(1, 1) == doctest::Approx(3.0));
    CHECK(M(2, 2) == doctest::Approx(6.0));
    // Symmetric off-diagonal.
    CHECK(M(1, 0) == doctest::Approx(M(0, 1)));
    std::vector<double> y(6, 0.0);
    mat_to_svec(y, M);
    for (int i = 0; i < 6; ++i) CHECK(y[i] == doctest::Approx(x[i]).epsilon(1e-12));
}

TEST_CASE("cone collapsing") {
    using C = ConeSpec;
    {
        std::vector<C> cones = {C::nonnegative(3), C::soc(4), C::exponential()};
        auto out = collapse_cones(cones);
        REQUIRE(out.size() == 3);
        CHECK(out[0] == C::nonnegative(3));
        CHECK(out[1] == C::soc(4));
        CHECK(out[2] == C::exponential());
    }
    {
        std::vector<C> cones = {C::nonnegative(3), C::nonnegative(2), C::soc(4)};
        auto out = collapse_cones(cones);
        REQUIRE(out.size() == 2);
        CHECK(out[0] == C::nonnegative(5));
        CHECK(out[1] == C::soc(4));
    }
    {
        std::vector<C> cones = {C::nonnegative(3), C::zero(0), C::soc(4), C::nonnegative(0)};
        auto out = collapse_cones(cones);
        REQUIRE(out.size() == 2);
        CHECK(out[0] == C::nonnegative(3));
        CHECK(out[1] == C::soc(4));
    }
    {
        std::vector<C> cones = {C::soc(1), C::soc(4)};
        auto out = collapse_cones(cones);
        REQUIRE(out.size() == 2);
        CHECK(out[0] == C::nonnegative(1));
        CHECK(out[1] == C::soc(4));
    }
    {
        std::vector<C> cones = {C::soc(1),        C::nonnegative(3), C::nonnegative(2),
                                C::exponential(), C::nonnegative(0), C::soc(1)};
        auto out = collapse_cones(cones);
        REQUIRE(out.size() == 3);
        CHECK(out[0] == C::nonnegative(6));
        CHECK(out[1] == C::exponential());
        CHECK(out[2] == C::nonnegative(1));
    }
    {
        std::vector<C> cones = {C::psd(1), C::soc(4)};
        auto out = collapse_cones(cones);
        REQUIRE(out.size() == 2);
        CHECK(out[0] == C::nonnegative(1));
        CHECK(out[1] == C::soc(4));
    }
}

TEST_CASE("nonnegative cone operations") {
    NonnegativeCone cone(3);
    cone.set_identity_scaling();
    std::vector<double> s = {2.0, 4.0, 6.0};
    std::vector<double> z = {8.0, 1.0, 3.0};
    REQUIRE(cone.update_scaling(s, z, 1.0, ScalingStrategy::PrimalDual));
    // lambda = sqrt(s*z) = {4,2,sqrt(18)}; w = sqrt(s/z) = {0.5, 2, sqrt(2)}
    std::vector<double> ds(3, 0.0);
    cone.affine_ds(ds, s);
    CHECK(ds[0] == doctest::Approx(16.0));
    CHECK(ds[1] == doctest::Approx(4.0));
    CHECK(ds[2] == doctest::Approx(18.0));

    std::vector<double> hs(3, 0.0);
    cone.get_Hs(hs);
    CHECK(hs[0] == doctest::Approx(0.25));
    CHECK(hs[1] == doctest::Approx(4.0));
    CHECK(hs[2] == doctest::Approx(2.0));

    std::vector<double> x = {1.0, 2.0, 3.0};
    std::vector<double> y(3, 0.0);
    std::vector<double> work(3, 0.0);
    cone.mul_Hs(y, x, work);
    for (std::size_t i = 0; i < 3; ++i) CHECK(y[i] == doctest::Approx(hs[i] * x[i]));

    // Margins and barrier.
    auto m = cone.margins(z, PrimalOrDualCone::PrimalCone);
    CHECK(m.first == doctest::Approx(1.0));
    CHECK(m.second == doctest::Approx(12.0));

    std::vector<double> dz = {-1.0, -1.0, -1.0};
    std::vector<double> dsv = {-1.0, -1.0, -1.0};
    double az = 1.0, as = 1.0;
    Settings settings;
    cone.step_length(dz, dsv, z, s, settings, 1.0, az, as);
    CHECK(az == doctest::Approx(1.0));  // -min(z/dz) = min 8,1,3 = 1
    CHECK(as == doctest::Approx(1.0));  // capped by alpha_max = 1
}

TEST_CASE("psd cone scaling operator matches packed Hs") {
    // Construct interior svec vectors of 3x3 PD matrices (diag dominant).
    std::vector<double> s = {4.0, 0.2, 3.5, -0.1, 0.3, 4.2};
    std::vector<double> z = {3.0, -0.3, 2.5, 0.2, -0.1, 3.8};
    PsdTriangleCone cone(3);
    REQUIRE(cone.update_scaling(s, z, 1.0, ScalingStrategy::PrimalDual));

    const std::size_t bm = 6;
    const std::size_t hslen = dense::triangular_number(bm);
    std::vector<double> hs(hslen, 0.0);
    cone.get_Hs(hs);

    // Apply Hs as a symmetric bm x bm matrix to a random vector v.
    std::vector<double> v(bm);
    for (std::size_t i = 0; i < bm; ++i) v[i] = std::sin(static_cast<double>(i) + 0.5);
    std::vector<double> hv(bm, 0.0);
    for (std::size_t col = 0; col < bm; ++col) {
        for (std::size_t row = 0; row <= col; ++row) {
            const double val = hs[col * (col + 1) / 2 + row];
            hv[row] += val * v[col];
            if (row != col) hv[col] += val * v[row];
        }
    }
    std::vector<double> y(bm, 0.0), work(bm, 0.0);
    cone.mul_Hs(y, v, work);
    for (std::size_t i = 0; i < bm; ++i) {
        CHECK(y[i] == doctest::Approx(hv[i]).epsilon(1e-9));
    }

    // Barrier at the current point is finite.
    std::vector<double> dz(bm, 0.0), ds(bm, 0.0);
    const double barrier = cone.compute_barrier(z, s, dz, ds, 1.0);
    CHECK(std::isfinite(barrier));
}

TEST_CASE("zero cone unit operations") {
    for (std::size_t dim : {std::size_t{0}, std::size_t{4}}) {
        ZeroCone cone(dim);
        CHECK(cone.degree() == 0);
        CHECK(cone.numel() == dim);
        CHECK(cone.is_symmetric());
        CHECK(!cone.is_sparse_expandable());
        CHECK(cone.allows_primal_dual_scaling());
        CHECK(cone.Hs_is_diagonal());

        std::vector<double> e(dim, 2.5), delta(dim, 0.0);
        CHECK(!cone.rectify_equilibration(delta, e));
        for (double v : delta) CHECK(v == doctest::Approx(1.0));

        std::vector<double> z(dim, 3.0), s(dim, -2.0);
        auto m = cone.margins(z, PrimalOrDualCone::PrimalCone);
        CHECK(m.first == std::numeric_limits<double>::max());
        CHECK(m.second == doctest::Approx(0.0));

        cone.scaled_unit_shift(z, 1.0, PrimalOrDualCone::DualCone);
        for (double v : z) CHECK(v == doctest::Approx(3.0));
        cone.scaled_unit_shift(z, 1.0, PrimalOrDualCone::PrimalCone);
        for (double v : z) CHECK(v == doctest::Approx(0.0));

        std::vector<double> vp(dim, -5.0), vd(dim, -5.0);
        cone.warm_shift_to_interior(vp, 1e-2, PrimalOrDualCone::PrimalCone);
        cone.warm_shift_to_interior(vd, 1e-2, PrimalOrDualCone::DualCone);
        for (double v : vp) CHECK(v == doctest::Approx(0.0));
        for (double v : vd) CHECK(v == doctest::Approx(-5.0));

        std::vector<double> zi(dim, 7.0), si(dim, 7.0);
        cone.unit_initialization(zi, si);
        for (double v : zi) CHECK(v == doctest::Approx(0.0));
        for (double v : si) CHECK(v == doctest::Approx(0.0));

        CHECK(cone.update_scaling(s, z, 1.0, ScalingStrategy::PrimalDual));
        std::vector<double> hs(dim, 1.0), y(dim, 1.0), work(dim, 1.0), ds(dim, 1.0),
            shift(dim, 1.0), out(dim, 1.0), x(dim, 2.0);
        cone.get_Hs(hs);
        cone.mul_Hs(y, x, work);
        cone.affine_ds(ds, x);
        cone.combined_ds_shift(shift, y, ds, 0.5);
        cone.ds_from_dz_offset(out, x, work, z);
        for (std::size_t i = 0; i < dim; ++i) {
            CHECK(hs[i] == doctest::Approx(0.0));
            CHECK(y[i] == doctest::Approx(0.0));
            CHECK(ds[i] == doctest::Approx(0.0));
            CHECK(shift[i] == doctest::Approx(0.0));
            CHECK(out[i] == doctest::Approx(0.0));
        }

        double az = 0.0, as = 0.0;
        Settings settings;
        cone.step_length(x, x, z, s, settings, 0.9, az, as);
        CHECK(az == doctest::Approx(0.9));
        CHECK(as == doctest::Approx(0.9));
        CHECK(cone.compute_barrier(z, s, x, x, 1.0) == doctest::Approx(0.0));
    }
}

TEST_CASE("second order cone operations and boundary edge cases") {
    // dim = 0 degenerate case
    {
        SecondOrderCone c0(0);
        CHECK(c0.degree() == 1);
        CHECK(c0.numel() == 0);
        CHECK(!c0.is_sparse_expandable());
        std::vector<double> empty;
        auto m = c0.margins(empty, PrimalOrDualCone::PrimalCone);
        CHECK(m.first == std::numeric_limits<double>::max());
        CHECK(m.second == doctest::Approx(0.0));
        CHECK(c0.update_scaling(empty, empty, 1.0, ScalingStrategy::PrimalDual));
        double az = 0.0, as = 0.0;
        Settings settings;
        c0.step_length(empty, empty, empty, empty, settings, 0.75, az, as);
        CHECK(az == doctest::Approx(0.75));
        CHECK(as == doctest::Approx(0.75));
        CHECK(c0.compute_barrier(empty, empty, empty, empty, 1.0) == doctest::Approx(0.0));
    }

    // dim = 3 (dense Hs) and dim = 8 (sparse expanded)
    for (std::size_t dim : {std::size_t{3}, std::size_t{8}}) {
        SecondOrderCone cone(dim);
        CHECK(cone.is_sparse_expandable() == (dim > 4));
        CHECK(cone.Hs_is_diagonal() == (dim > 4));

        std::vector<double> s(dim, 0.0), z(dim, 0.0);
        s[0] = 5.0;
        z[0] = 6.0;
        for (std::size_t i = 1; i < dim; ++i) {
            s[i] = 0.4 * std::sin(static_cast<double>(i));
            z[i] = -0.3 * std::cos(static_cast<double>(i));
        }

        // Boundary / infeasible rejection in update_scaling.
        std::vector<double> s_bad = s;
        s_bad[0] = 0.1;
        s_bad[1] = 1.0;
        CHECK(!cone.update_scaling(s_bad, z, 1.0, ScalingStrategy::PrimalDual));

        REQUIRE(cone.update_scaling(s, z, 1.0, ScalingStrategy::PrimalDual));

        std::vector<double> x(dim), y(dim, 0.0), y_ww(dim, 0.0), tmp(dim, 0.0), work(dim, 0.0);
        for (std::size_t i = 0; i < dim; ++i) x[i] = 0.5 + static_cast<double>(i) * 0.25;
        cone.mul_Hs(y, x, work);
        cone.mul_W(false, tmp, x, 1.0, 0.0);
        cone.mul_W(true, y_ww, tmp, 1.0, 0.0);
        for (std::size_t i = 0; i < dim; ++i) {
            CHECK(y[i] == doctest::Approx(y_ww[i]).epsilon(1e-12));
        }

        if (dim <= 4) {
            const std::size_t hslen = dense::triangular_number(dim);
            std::vector<double> hs(hslen, 0.0), hv(dim, 0.0);
            cone.get_Hs(hs);
            for (std::size_t col = 0; col < dim; ++col) {
                for (std::size_t row = 0; row <= col; ++row) {
                    const double val = hs[col * (col + 1) / 2 + row];
                    hv[row] += val * x[col];
                    if (row != col) hv[col] += val * x[row];
                }
            }
            for (std::size_t i = 0; i < dim; ++i) {
                CHECK(y[i] == doctest::Approx(hv[i]).epsilon(1e-12));
            }
        } else {
            std::vector<double> hs(dim, 0.0);
            cone.get_Hs(hs);
            const double eta2 = cone.eta() * cone.eta();
            CHECK(hs[0] == doctest::Approx(eta2 * cone.sparse_d()).epsilon(1e-12));
            for (std::size_t i = 1; i < dim; ++i) {
                CHECK(hs[i] == doctest::Approx(eta2).epsilon(1e-12));
            }
            CHECK(cone.sparse_u().size() == dim);
            CHECK(cone.sparse_v().size() == dim);
            // Sparse identity: D_sparse + u u^T - v v^T should match (1/eta^2) * Hs on x.
            double ux = 0.0, vx = 0.0;
            for (std::size_t i = 0; i < dim; ++i) {
                ux += cone.sparse_u()[i] * x[i];
                vx += cone.sparse_v()[i] * x[i];
            }
            for (std::size_t i = 0; i < dim; ++i) {
                const double d_i = (i == 0) ? cone.sparse_d() : 1.0;
                const double h_sparse_x =
                    eta2 * (d_i * x[i] + ux * cone.sparse_u()[i] - vx * cone.sparse_v()[i]);
                CHECK(y[i] == doctest::Approx(h_sparse_x).epsilon(1e-11));
            }
        }

        // Barrier finite inside cone, kInf on boundary/infeasible.
        std::vector<double> dz(dim, 0.0), ds(dim, 0.0);
        CHECK(std::isfinite(cone.compute_barrier(z, s, dz, ds, 1.0)));
        CHECK(cone.compute_barrier(z, s_bad, dz, ds, 0.0) == kInf);

        // Extreme negative warm_shift_to_interior: v[0] = -1e16.
        std::vector<double> v(dim, 0.0);
        v[0] = -1e16;
        v[1] = 3.0;
        v[2] = 4.0;
        cone.warm_shift_to_interior(v, 1e-2, PrimalOrDualCone::PrimalCone);
        CHECK(cone.margins(v, PrimalOrDualCone::PrimalCone).first >= 1e-2 - 1e-12);
        CHECK(v[0] >= 5.0 + 1e-2 - 1e-12);
    }

    // Boundary step_length cases for SecondOrderCone(3).
    {
        SecondOrderCone cone(3);
        Settings settings;
        double az = 0.0, as = 0.0;

        // Case 1: a == 0 && b < 0.
        // z = (2, 1, 0) -> c = 3; dz = (-1, 1, 0) -> a = 1 - 1 = 0, b = 2*(-2 - 1) = -6 < 0.
        // Step length hits boundary at t = -c/b = 0.5.
        const std::vector<double> z1 = {2.0, 1.0, 0.0};
        const std::vector<double> dz1 = {-1.0, 1.0, 0.0};
        // Case 2: c == 0 && a < 0 && b > 0.
        // s = (1, 1, 0) -> c = 0; ds = (0, -1, 0) -> a = -1 < 0, b = 2*(0 - (-1)) = 2 > 0.
        // Step length stays feasible up to t = -b/a = 2.0, capped by alpha_max = 3.0 -> 2.0.
        const std::vector<double> s2 = {1.0, 1.0, 0.0};
        const std::vector<double> ds2 = {0.0, -1.0, 0.0};
        cone.step_length(dz1, ds2, z1, s2, settings, 3.0, az, as);
        CHECK(az == doctest::Approx(0.5).epsilon(1e-12));
        CHECK(as == doctest::Approx(2.0).epsilon(1e-12));

        // Case 3: c == 0 && a < 0 && b < 0 -> step length is 0.0.
        const std::vector<double> ds3 = {0.0, 1.0, 0.0};
        cone.step_length(dz1, ds3, z1, s2, settings, 1.0, az, as);
        CHECK(as == doctest::Approx(0.0));
    }
}

TEST_CASE("exponential cone and exp cone batch parity") {
    // Individual ExponentialCone checks including infeasible compute_barrier == kInf without
    // assert.
    {
        ExponentialCone cone;
        std::vector<double> z(3), s(3);
        cone.unit_initialization(z, s);
        REQUIRE(cone.update_scaling(s, z, 1.0, ScalingStrategy::PrimalDual));

        std::vector<double> dz(3, 0.0), ds(3, 0.0);
        CHECK(std::isfinite(cone.compute_barrier(z, s, dz, ds, 0.0)));

        // Primal infeasible (s[1] <= 0, s[2] <= 0, or s[1]*log(s[2]/s[1]) <= s[0]).
        const std::vector<double> s_bad1 = {1.0, -1.0, 1.0};
        const std::vector<double> s_bad2 = {5.0, 1.0, 1.0};
        CHECK(cone.compute_barrier(z, s_bad1, dz, ds, 0.0) == kInf);
        CHECK(cone.compute_barrier(z, s_bad2, dz, ds, 0.0) == kInf);
        CHECK(!cone.update_scaling(s_bad2, z, 1.0, ScalingStrategy::PrimalDual));

        // Dual infeasible (z[0] >= 0, z[2] <= 0, or z[1]-z[0]-z[0]*log(-z[2]/z[0]) <= 0).
        const std::vector<double> z_bad1 = {1.0, 1.0, 1.0};
        const std::vector<double> z_bad2 = {-1.0, -5.0, 1.0};
        CHECK(cone.compute_barrier(z_bad1, s, dz, ds, 0.0) == kInf);
        CHECK(cone.compute_barrier(z_bad2, s, dz, ds, 0.0) == kInf);
        CHECK(!cone.update_scaling(s, z_bad2, 1.0, ScalingStrategy::Dual));
    }

    // Batch vs individual ExponentialCone parity for n = 5 and n = 7.
    for (std::size_t n : {std::size_t{5}, std::size_t{7}}) {
        for (ScalingStrategy strat : {ScalingStrategy::Dual, ScalingStrategy::PrimalDual}) {
            std::vector<double> s(3 * n), z(3 * n), x(3 * n), ds_in(3 * n), dz_in(3 * n);
            for (std::size_t k = 0; k < n; ++k) {
                const double t = 0.1 * static_cast<double>(k);
                s[3 * k + 0] = -1.1 - 0.15 * t;
                s[3 * k + 1] = 0.6 + 0.2 * t;
                s[3 * k + 2] = 1.4 + 0.3 * t;
                z[3 * k + 0] = -0.9 - 0.1 * t;
                z[3 * k + 1] = 0.7 + 0.15 * t;
                z[3 * k + 2] = 1.3 + 0.25 * t;
                x[3 * k + 0] = 0.3 * static_cast<double>(k + 1);
                x[3 * k + 1] = -0.2 * static_cast<double>(k + 1);
                x[3 * k + 2] = 0.5;
                ds_in[3 * k + 0] = 0.1;
                ds_in[3 * k + 1] = -0.05 * static_cast<double>(k % 3 + 1);
                ds_in[3 * k + 2] = -0.08;
                dz_in[3 * k + 0] = 0.04 * static_cast<double>(k % 2 + 1);
                dz_in[3 * k + 1] = -0.07;
                dz_in[3 * k + 2] = -0.05;
            }

            std::vector<ExponentialCone> ref_cones(n);
            std::vector<double> ref_hs(6 * n, 0.0), ref_y(3 * n, 0.0), ref_shift(3 * n, 0.0);
            std::vector<double> ref_work(3, 0.0);
            const double mu = 0.75;
            const double sigma_mu = 0.25;
            for (std::size_t k = 0; k < n; ++k) {
                auto sk = std::span<const double>(s.data() + 3 * k, 3);
                auto zk = std::span<const double>(z.data() + 3 * k, 3);
                auto xk = std::span<const double>(x.data() + 3 * k, 3);
                REQUIRE(ref_cones[k].update_scaling(sk, zk, mu, strat));
                ref_cones[k].get_Hs(std::span<double>(ref_hs.data() + 6 * k, 6));
                ref_cones[k].mul_Hs(std::span<double>(ref_y.data() + 3 * k, 3), xk, ref_work);
                std::vector<double> sz(dz_in.data() + 3 * k, dz_in.data() + 3 * k + 3);
                std::vector<double> ss(ds_in.data() + 3 * k, ds_in.data() + 3 * k + 3);
                ref_cones[k].combined_ds_shift(std::span<double>(ref_shift.data() + 3 * k, 3), sz,
                                               ss, sigma_mu);
            }

            ExpConeBatch batch(n);
            REQUIRE(batch.update_scaling(s.data(), z.data(), mu, strat, nullptr, false, 1));
            std::vector<double> b_hs(6 * n, 0.0), b_y(3 * n, 0.0), b_shift(3 * n, 0.0);
            batch.get_Hs(b_hs.data(), nullptr, false, 1);
            batch.mul_Hs(b_y.data(), x.data(), nullptr, false, 1);
            batch.combined_ds_shift(b_shift.data(), dz_in.data(), ds_in.data(), sigma_mu, nullptr,
                                    false, 1);

            for (std::size_t i = 0; i < 6 * n; ++i) {
                CHECK(b_hs[i] == doctest::Approx(ref_hs[i]).epsilon(1e-11));
            }
            for (std::size_t i = 0; i < 3 * n; ++i) {
                CHECK(b_y[i] == doctest::Approx(ref_y[i]).epsilon(1e-11));
                CHECK(b_shift[i] == doctest::Approx(ref_shift[i]).epsilon(1e-11));
            }

            // step_length parity
            Settings settings;
            double ref_alpha = 1.0 - std::sqrt(kEps);
            for (std::size_t k = 0; k < n; ++k) {
                double az = 1.0, as = 1.0;
                ref_cones[k].step_length(std::span<const double>(dz_in.data() + 3 * k, 3),
                                         std::span<const double>(ds_in.data() + 3 * k, 3),
                                         std::span<const double>(z.data() + 3 * k, 3),
                                         std::span<const double>(s.data() + 3 * k, 3), settings,
                                         1.0, az, as);
                ref_alpha = std::min(ref_alpha, std::min(az, as));
            }
            std::vector<double> scratch(n, 0.0);
            double b_az = 0.0, b_as = 0.0;
            batch.step_length(dz_in.data(), ds_in.data(), z.data(), s.data(), settings, 1.0,
                              scratch.data(), nullptr, false, 1, b_az, b_as);
            CHECK(b_az == doctest::Approx(ref_alpha).epsilon(1e-12));
            CHECK(b_as == doctest::Approx(ref_alpha).epsilon(1e-12));

            // compute_barrier parity (feasible and infeasible)
            double ref_bar = 0.0;
            for (std::size_t k = 0; k < n; ++k) {
                ref_bar += ref_cones[k].compute_barrier(
                    std::span<const double>(z.data() + 3 * k, 3),
                    std::span<const double>(s.data() + 3 * k, 3),
                    std::span<const double>(dz_in.data() + 3 * k, 3),
                    std::span<const double>(ds_in.data() + 3 * k, 3), 0.25);
            }
            const double b_bar =
                batch.compute_barrier(z.data(), s.data(), dz_in.data(), ds_in.data(), 0.25,
                                      scratch.data(), nullptr, false, 1);
            CHECK(b_bar == doctest::Approx(ref_bar).epsilon(1e-11));

            // Make last cone primal infeasible -> batch barrier returns +kInf.
            std::vector<double> s_infeas = s;
            s_infeas[3 * (n - 1) + 1] = -1.0;
            const double b_bar_inf =
                batch.compute_barrier(z.data(), s_infeas.data(), dz_in.data(), ds_in.data(), 0.0,
                                      scratch.data(), nullptr, false, 1);
            CHECK(b_bar_inf == kInf);
        }
    }
}

TEST_CASE("power cone and generalized power cone edge cases") {
    // PowerCone(0.3)
    {
        PowerCone cone(0.3);
        std::vector<double> z(3), s(3);
        cone.unit_initialization(z, s);
        REQUIRE(cone.update_scaling(s, z, 1.0, ScalingStrategy::PrimalDual));

        std::vector<double> hs(6, 0.0), x = {1.0, -0.5, 0.25}, y(3, 0.0), work(3, 0.0);
        cone.get_Hs(hs);
        cone.mul_Hs(y, x, work);
        DenseSym3 H;
        for (std::size_t i = 0; i < 6; ++i) H.data[i] = hs[i];
        double y_ref[3];
        H.mul(y_ref, x.data());
        for (std::size_t i = 0; i < 3; ++i) CHECK(y[i] == doctest::Approx(y_ref[i]).epsilon(1e-12));

        // Boundary / infeasible compute_barrier == kInf.
        std::vector<double> dz(3, 0.0), ds(3, 0.0);
        CHECK(std::isfinite(cone.compute_barrier(z, s, dz, ds, 0.0)));
        const std::vector<double> s_bnd = {1.0, 1.0, 1.0};  // 1^(0.6)*1^(1.4) == 1^2 (boundary)
        const std::vector<double> s_neg = {-1.0, 1.0, 0.0};
        const std::vector<double> z_infeas = {0.3, 0.7, 1.0};  // phi == 1 == z2^2 (boundary)
        CHECK(cone.compute_barrier(z, s_bnd, dz, ds, 0.0) == kInf);
        CHECK(cone.compute_barrier(z, s_neg, dz, ds, 0.0) == kInf);
        CHECK(cone.compute_barrier(z_infeas, s, dz, ds, 0.0) == kInf);

        // +1e160 feasibility check (phi overflows to +kInf, so phi == kInf is feasible when |z2| is
        // finite).
        std::vector<double> s_huge = {1.0e160, 1.0e160, 1.0};
        std::vector<double> z_huge = {1.0e160, 1.0e160, 1.0};
        Settings settings;
        double az = 0.0, as = 0.0;
        cone.step_length(dz, ds, z_huge, s_huge, settings, 1.0, az, as);
        CHECK(az == doctest::Approx(1.0));
        CHECK(as == doctest::Approx(1.0));

        // Non-finite s2^2 (1e160^2 = inf) is rejected as infeasible.
        std::vector<double> s_huge_bad = {1.0e160, 1.0e160, 1.0e160};
        cone.step_length(dz, ds, z, s_huge_bad, settings, 1.0, az, as);
        CHECK(as == doctest::Approx(0.0));
    }

    // GenPowerCone with dim1 = 3, dim2 = 2
    {
        GenPowerCone cone({0.2, 0.3, 0.5}, 2);
        CHECK(cone.dim1() == 3);
        CHECK(cone.dim2() == 2);
        CHECK(cone.dim() == 5);
        CHECK(cone.degree() == 4);
        CHECK(cone.numel() == 5);
        CHECK(cone.is_sparse_expandable());
        CHECK(!cone.allows_primal_dual_scaling());
        CHECK(cone.Hs_is_diagonal());

        std::vector<double> z(5), s(5);
        cone.unit_initialization(z, s);
        REQUIRE(cone.update_scaling(s, z, 2.0, ScalingStrategy::Dual));
        CHECK(cone.mu() == doctest::Approx(2.0));
        CHECK(cone.sparse_p().size() == 5);
        CHECK(cone.sparse_q().size() == 3);
        CHECK(cone.sparse_r().size() == 2);

        const std::vector<double> x = {1.0, -2.0, 0.5, 0.25, -0.75};
        const std::vector<double> w = {-0.5, 1.0, 1.5, -1.0, 0.4};
        std::vector<double> hx(5, 0.0), hw(5, 0.0), work(5, 0.0);
        cone.mul_Hs(hx, x, work);
        cone.mul_Hs(hw, w, work);
        // Symmetry and positive definiteness of Hs.
        double xhw = 0.0, whx = 0.0, xhx = 0.0;
        for (std::size_t i = 0; i < 5; ++i) {
            xhw += x[i] * hw[i];
            whx += w[i] * hx[i];
            xhx += x[i] * hx[i];
        }
        CHECK(xhw == doctest::Approx(whx).epsilon(1e-12));
        CHECK(xhx > 0.0);

        // Boundary / infeasible compute_barrier == kInf.
        std::vector<double> dz(5, 0.0), ds(5, 0.0);
        CHECK(std::isfinite(cone.compute_barrier(z, s, dz, ds, 0.0)));
        std::vector<double> s_bnd = {1.0, 1.0, 1.0, 1.0, 0.0};  // phi=1 == ||w||^2
        std::vector<double> s_neg = {1.0, 0.0, 1.0, 0.0, 0.0};
        std::vector<double> z_bnd = {0.2, 0.3, 0.5, 1.0, 0.0};  // phi=1 == ||w||^2
        CHECK(cone.compute_barrier(z, s_bnd, dz, ds, 0.0) == kInf);
        CHECK(cone.compute_barrier(z, s_neg, dz, ds, 0.0) == kInf);
        CHECK(cone.compute_barrier(z_bnd, s, dz, ds, 0.0) == kInf);

        // +1e160 feasibility check in step_length and warm_shift_to_interior.
        std::vector<double> s_huge = {1.0e160, 1.0e160, 1.0e160, 1.0, -1.0};
        std::vector<double> z_huge = {1.0e160, 1.0e160, 1.0e160, 1.0, -1.0};
        Settings settings;
        double az = 0.0, as = 0.0;
        cone.step_length(dz, ds, z_huge, s_huge, settings, 1.0, az, as);
        CHECK(az == doctest::Approx(1.0));
        CHECK(as == doctest::Approx(1.0));
        std::vector<double> s_huge_copy = s_huge;
        cone.warm_shift_to_interior(s_huge_copy, 1e-2, PrimalOrDualCone::PrimalCone);
        for (std::size_t i = 0; i < 5; ++i) CHECK(s_huge_copy[i] == s_huge[i]);

        std::vector<double> s_huge_bad = {1.0e160, 1.0e160, 1.0e160, 1.0e160, 0.0};
        cone.step_length(dz, ds, z, s_huge_bad, settings, 1.0, az, as);
        CHECK(as == doctest::Approx(0.0));
    }
}

TEST_CASE("psd cone n=0 non-pd barrier sign and negative-eig warm shift") {
    // n = 0 degenerate PSD cone.
    {
        PsdTriangleCone c0(0);
        CHECK(c0.degree() == 0);
        CHECK(c0.numel() == 0);
        std::vector<double> empty;
        auto m = c0.margins(empty, PrimalOrDualCone::PrimalCone);
        CHECK(m.first == std::numeric_limits<double>::max());
        CHECK(m.second == doctest::Approx(0.0));
        CHECK(c0.update_scaling(empty, empty, 1.0, ScalingStrategy::PrimalDual));
        c0.get_Hs(empty);
        c0.warm_shift_to_interior(empty, 1e-2, PrimalOrDualCone::PrimalCone);
        CHECK(c0.compute_barrier(empty, empty, empty, empty, 1.0) == doctest::Approx(0.0));
    }

    // n = 3 non-PD barrier returns +kInf (not -kInf) and negative-eig warm_shift_to_interior.
    {
        PsdTriangleCone cone(3);
        const std::vector<double> pd = {2.0, 0.0, 2.0, 0.0, 0.0, 2.0};
        const std::vector<double> non_pd = {2.0, 0.0, -0.5, 0.0, 0.0, 2.0};
        const std::vector<double> zero(6, 0.0);

        const double b1 = cone.compute_barrier(pd, non_pd, zero, zero, 0.0);
        CHECK(b1 == kInf);
        CHECK(!std::signbit(b1));

        const double b2 = cone.compute_barrier(non_pd, pd, zero, zero, 0.0);
        CHECK(b2 == kInf);
        CHECK(!std::signbit(b2));

        const double b3 = cone.compute_barrier(non_pd, non_pd, zero, zero, 0.0);
        CHECK(b3 == kInf);
        CHECK(!std::signbit(b3));

        // Negative eigenvalues shifted strictly into interior.
        std::vector<double> v = {-5.0, 1.0, -2.0, 0.5, -0.3, 1.0};
        cone.warm_shift_to_interior(v, 1e-2, PrimalOrDualCone::PrimalCone);
        CHECK(cone.margins(v, PrimalOrDualCone::PrimalCone).first >= 1e-2 - 1e-12);

        dense::Matrix M(3, 3);
        dense::svec_to_mat(M, v);
        dense::Cholesky chol(3);
        CHECK(chol.factor(M));

        // NaN entry resets safely to min_margin * I.
        std::vector<double> v_nan = {
            std::numeric_limits<double>::quiet_NaN(), 0.0, 1.0, 0.0, 0.0, 1.0};
        cone.warm_shift_to_interior(v_nan, 0.25, PrimalOrDualCone::PrimalCone);
        CHECK(v_nan[0] == doctest::Approx(0.25));
        CHECK(v_nan[2] == doctest::Approx(0.25));
        CHECK(v_nan[5] == doctest::Approx(0.25));
    }
}

TEST_CASE("dense svd and symmetric_eigenvalues scaling and edge cases") {
    using namespace dense;

    // symmetric_eigenvalues: n=0, n=1, zero matrix, 1e160 and 1e-165 scaling, NaN/Inf.
    {
        std::vector<double> eig;
        Matrix M0(0, 0);
        symmetric_eigenvalues(M0, eig);
        CHECK(eig.empty());

        Matrix M1(1, 1);
        M1(0, 0) = -3.5;
        symmetric_eigenvalues(M1, eig);
        REQUIRE(eig.size() == 1);
        CHECK(eig[0] == doctest::Approx(-3.5));

        Matrix Mz(3, 3);
        symmetric_eigenvalues(Mz, eig);
        REQUIRE(eig.size() == 3);
        for (double v : eig) CHECK(v == doctest::Approx(0.0));

        // 1e160 scaling
        Matrix Mbig(2, 2);
        Mbig(0, 0) = 2.0e160;
        Mbig(1, 0) = 1.0e160;
        Mbig(0, 1) = 1.0e160;
        Mbig(1, 1) = 2.0e160;
        symmetric_eigenvalues(Mbig, eig);
        std::sort(eig.begin(), eig.end());
        CHECK(eig[0] == doctest::Approx(1.0e160).epsilon(1e-12));
        CHECK(eig[1] == doctest::Approx(3.0e160).epsilon(1e-12));

        // 1e-165 scaling
        Matrix Mtiny(2, 2);
        Mtiny(0, 0) = 2.0e-165;
        Mtiny(1, 0) = 1.0e-165;
        Mtiny(0, 1) = 1.0e-165;
        Mtiny(1, 1) = 2.0e-165;
        symmetric_eigenvalues(Mtiny, eig);
        std::sort(eig.begin(), eig.end());
        CHECK(eig[0] == doctest::Approx(1.0e-165).epsilon(1e-12));
        CHECK(eig[1] == doctest::Approx(3.0e-165).epsilon(1e-12));

        // Non-finite input produces NaNs.
        Matrix Minf(2, 2);
        Minf(0, 0) = kInf;
        Minf(1, 1) = 1.0;
        symmetric_eigenvalues(Minf, eig);
        CHECK(std::isnan(eig[0]));
        CHECK(std::isnan(eig[1]));
    }

    // Svd: n=0, n=1, rank-deficient, 3x3 orthogonality & reconstruction, 1e150 / 1e-150 scaling.
    {
        Svd svd0(0);
        Matrix A0(0, 0);
        CHECK(svd0.factor(A0));
        CHECK(svd0.singular_values().empty());

        Svd svd1(1);
        Matrix A1(1, 1);
        A1(0, 0) = -4.25;
        CHECK(svd1.factor(A1));
        CHECK(svd1.singular_values()[0] == doctest::Approx(4.25).epsilon(1e-12));
        CHECK((svd1.U()(0, 0) * svd1.singular_values()[0] * svd1.Vt()(0, 0)) ==
              doctest::Approx(-4.25).epsilon(1e-12));

        // Rank-1 3x3 matrix
        Matrix A_r1(3, 3);
        const double u_vec[3] = {1.0, 2.0, -1.0};
        const double v_vec[3] = {3.0, -1.0, 2.0};
        for (std::size_t j = 0; j < 3; ++j) {
            for (std::size_t i = 0; i < 3; ++i) A_r1(i, j) = u_vec[i] * v_vec[j];
        }
        Svd svd3(3);
        REQUIRE(svd3.factor(A_r1));
        const auto& s = svd3.singular_values();
        CHECK(s[0] == doctest::Approx(std::sqrt(6.0 * 14.0)).epsilon(1e-10));
        CHECK(s[1] < 1e-12);
        CHECK(s[2] < 1e-12);
        const Matrix& U = svd3.U();
        const Matrix& Vt = svd3.Vt();
        for (std::size_t j = 0; j < 3; ++j) {
            for (std::size_t i = 0; i < 3; ++i) {
                double acc = 0.0;
                for (std::size_t k = 0; k < 3; ++k) acc += U(i, k) * s[k] * Vt(k, j);
                CHECK(acc == doctest::Approx(A_r1(i, j)).epsilon(1e-10));
            }
        }

        // Large (1e150) and small (1e-150) scaling within Svd::factor's non-rescaled range.
        Matrix Abig(2, 2);
        Abig(0, 0) = 3.0e150;
        Abig(1, 0) = 1.0e150;
        Abig(0, 1) = 1.0e150;
        Abig(1, 1) = 2.0e150;
        Svd svd2(2);
        REQUIRE(svd2.factor(Abig));
        CHECK(svd2.singular_values()[0] ==
              doctest::Approx(0.5 * (5.0 + std::sqrt(5.0)) * 1.0e150).epsilon(1e-10));
        CHECK(svd2.singular_values()[1] ==
              doctest::Approx(0.5 * (5.0 - std::sqrt(5.0)) * 1.0e150).epsilon(1e-10));

        Matrix Atiny(2, 2);
        Atiny(0, 0) = 3.0e-150;
        Atiny(1, 0) = 1.0e-150;
        Atiny(0, 1) = 1.0e-150;
        Atiny(1, 1) = 2.0e-150;
        REQUIRE(svd2.factor(Atiny));
        CHECK(svd2.singular_values()[0] ==
              doctest::Approx(0.5 * (5.0 + std::sqrt(5.0)) * 1.0e-150).epsilon(1e-10));
        CHECK(svd2.singular_values()[1] ==
              doctest::Approx(0.5 * (5.0 - std::sqrt(5.0)) * 1.0e-150).epsilon(1e-10));
    }
}

TEST_CASE("cone validation: exp batch scaling parity, psd nan step_length, warm_shift inf/nan") {
    const double nan_val = std::numeric_limits<double>::quiet_NaN();
    const double inf_val = std::numeric_limits<double>::infinity();

    // ExpConeBatch::update_scaling must reject infeasible and non-finite (s, z) just like scalar.
    {
        const std::size_t n = 3;
        std::vector<double> s = {-1.0, 1.0, 2.0, -1.0, 1.0, 2.0, -1.0, 1.0, 2.0};
        std::vector<double> z = {-1.0, 1.0, 2.0, -1.0, 1.0, 2.0, -1.0, 1.0, 2.0};
        ExpConeBatch batch(n);
        REQUIRE(batch.update_scaling(s.data(), z.data(), 1.0, ScalingStrategy::PrimalDual, nullptr,
                                     false, 1));

        std::vector<double> s_infeas = s;
        s_infeas[3 * 1 + 0] = 5.0;  // infeasible 2nd cone
        CHECK(!batch.update_scaling(s_infeas.data(), z.data(), 1.0, ScalingStrategy::PrimalDual,
                                    nullptr, false, 1));

        std::vector<double> z_infeas = z;
        z_infeas[3 * 2 + 0] = 1.0;  // dual infeasible 3rd cone
        CHECK(!batch.update_scaling(s.data(), z_infeas.data(), 1.0, ScalingStrategy::Dual, nullptr,
                                    false, 1));

        std::vector<double> s_nan = s;
        s_nan[3 * 1 + 2] = nan_val;
        CHECK(!batch.update_scaling(s_nan.data(), z.data(), 1.0, ScalingStrategy::PrimalDual,
                                    nullptr, false, 1));

        std::vector<double> z_inf = z;
        z_inf[3 * 0 + 1] = inf_val;
        CHECK(!batch.update_scaling(s.data(), z_inf.data(), 1.0, ScalingStrategy::PrimalDual,
                                    nullptr, false, 1));
    }

    // PsdTriangleCone::step_length returns 0.0 when NaN is present.
    {
        PsdTriangleCone cone(2);
        std::vector<double> z = {1.0, 0.0, 1.0}, s = {1.0, 0.0, 1.0};
        REQUIRE(cone.update_scaling(s, z, 1.0, ScalingStrategy::PrimalDual));
        std::vector<double> dz = {nan_val, 0.0, 0.0}, ds = {0.0, 0.0, 0.0};
        Settings settings;
        double az = 1.0, as = 1.0;
        cone.step_length(dz, ds, z, s, settings, 1.0, az, as);
        CHECK(az == 0.0);
        CHECK(as == 1.0);
    }

    // NonnegativeCone and SecondOrderCone warm_shift_to_interior sanitize +Inf / NaN.
    {
        NonnegativeCone nn(3);
        std::vector<double> s = {-5.0, inf_val, nan_val};
        nn.warm_shift_to_interior(s, 1.0, PrimalOrDualCone::PrimalCone);
        for (double v : s) {
            CHECK(std::isfinite(v));
            CHECK(v > 0.0);
        }

        SecondOrderCone soc(3);
        std::vector<double> s2 = {inf_val, 1e200, nan_val};
        soc.warm_shift_to_interior(s2, 1.0, PrimalOrDualCone::PrimalCone);
        for (double v : s2) {
            CHECK(std::isfinite(v));
        }
        CHECK(s2[0] > std::hypot(s2[1], s2[2]));
    }
}
