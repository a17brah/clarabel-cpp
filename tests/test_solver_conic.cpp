#include <doctest.h>

#include <cmath>
#include <vector>

#include "test_helpers.hpp"

using namespace clarabel;
using namespace testutil;

namespace {

struct ConicData {
    CscMatrix P, A;
    std::vector<double> c, b;
    std::vector<ConeSpec> cones;
};

ConicData basic_socp_data() {
    ConicData d;
    const std::vector<double> nzval = {
        1.4652521089139698,  0.6137176286085666,  -1.1527861771130112,
        0.6137176286085666,  2.219109946678485,   -1.4400420548730628,
        -1.1527861771130112, -1.4400420548730628, 1.6014483534926371};
    d.P = CscMatrix(3, 3, {0, 3, 6, 9}, {0, 1, 2, 0, 1, 2, 0, 1, 2}, nzval);

    CscMatrix I1 = CscMatrix::identity(3);
    CscMatrix I2 = CscMatrix::identity(3);
    I2.negate();
    CscMatrix A = CscMatrix::vcat(I1, I2);
    A.scale(2.0);
    d.A = CscMatrix::vcat(A, I1);
    d.c = {0.1, -2.0, 1.0};
    d.b = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0};
    d.cones = {ConeSpec::nonnegative(3), ConeSpec::nonnegative(3), ConeSpec::soc(3)};
    return d;
}

ConicData basic_expcone_data() {
    ConicData d;
    d.P = CscMatrix::zeros(3, 3);
    d.c = {-1.0, 0.0, 0.0};
    CscMatrix A1 = CscMatrix::identity(3);
    A1.negate();
    std::vector<double> b1 = {0.0, 0.0, 0.0};
    CscMatrix A2(2, 3, {0, 0, 1, 2}, {0, 1}, {1.0, 1.0});
    std::vector<double> b2 = {1.0, std::exp(5.0)};
    d.A = CscMatrix::vcat(A1, A2);
    d.b = {b1[0], b1[1], b1[2], b2[0], b2[1]};
    d.cones = {ConeSpec::exponential(), ConeSpec::zero(2)};
    return d;
}

}  // namespace

TEST_CASE("socp feasible") {
    ConicData d = basic_socp_data();
    auto solver = DefaultSolver::create(d.P, d.c, d.A, d.b, d.cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const Solution& sol = solver->solution();
    INFO("status=", static_cast<int>(sol.status), " iter=", solver->info().iterations,
         " res_p=", solver->info().res_primal, " res_d=", solver->info().res_dual,
         " gap_a=", solver->info().gap_abs, " gap_r=", solver->info().gap_rel,
         " kt=", solver->info().ktratio, " mu=", solver->info().mu,
         " step=", solver->info().step_length);
    CHECK(sol.status == SolverStatus::Solved);
    const std::vector<double> refsol = {-0.5, 0.435603, -0.245459};
    CHECK(dist(sol.x, refsol) <= 1e-4);
    const double refobj = -0.84590;
    CHECK(std::abs(sol.obj_val - refobj) <= 1e-4);
    CHECK(std::abs(sol.obj_val_dual - refobj) <= 1e-4);
}

TEST_CASE("socp feasible sparse cone") {
    ConicData d = basic_socp_data();
    d.cones = {ConeSpec::nonnegative(3), ConeSpec::soc(6)};
    auto solver = DefaultSolver::create(d.P, d.c, d.A, d.b, d.cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const Solution& sol = solver->solution();
    INFO("status=", static_cast<int>(sol.status), " iter=", solver->info().iterations,
         " res_p=", solver->info().res_primal, " res_d=", solver->info().res_dual,
         " gap_a=", solver->info().gap_abs, " gap_r=", solver->info().gap_rel,
         " kt=", solver->info().ktratio, " mu=", solver->info().mu,
         " step=", solver->info().step_length);
    CHECK(sol.status == SolverStatus::Solved);
    CHECK(std::abs(sol.obj_val - sol.obj_val_dual) <= 1e-8);
    CHECK(sol.obj_val == doctest::Approx(-0.30321093).epsilon(1e-6));

    // Verify full KKT optimality (primal feas, dual feas, complementarity, soc(6) membership).
    std::vector<double> ax_s(d.b.size(), 0.0);
    d.A.gemv(ax_s, sol.x, 1.0, 0.0);
    double max_p_res = 0.0;
    for (std::size_t i = 0; i < d.b.size(); ++i) {
        max_p_res = std::max(max_p_res, std::abs(ax_s[i] + sol.s[i] - d.b[i]));
    }
    CHECK(max_p_res <= 1e-8);

    std::vector<double> d_res = d.c;
    d.P.to_triu().symv_upper(d_res, sol.x, 1.0, 1.0);
    d.A.tgemv(d_res, sol.z, 1.0, 1.0);
    double max_d_res = 0.0;
    for (double v : d_res) max_d_res = std::max(max_d_res, std::abs(v));
    CHECK(max_d_res <= 1e-8);

    double s_tail_sq = 0.0;
    double z_tail_sq = 0.0;
    for (std::size_t i = 4; i < 9; ++i) {
        s_tail_sq += sol.s[i] * sol.s[i];
        z_tail_sq += sol.z[i] * sol.z[i];
    }
    CHECK(sol.s[3] + 1e-9 >= std::sqrt(s_tail_sq));
    CHECK(sol.z[3] + 1e-9 >= std::sqrt(z_tail_sq));
    double comp = 0.0;
    for (std::size_t i = 0; i < d.b.size(); ++i) comp += sol.s[i] * sol.z[i];
    CHECK(std::abs(comp) <= 1e-8);
}

TEST_CASE("socp infeasible") {
    ConicData d = basic_socp_data();
    d.b[6] = -10.0;
    auto solver = DefaultSolver::create(d.P, d.c, d.A, d.b, d.cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const Solution& sol = solver->solution();
    CHECK(sol.status == SolverStatus::PrimalInfeasible);
    CHECK(std::isnan(sol.obj_val));
    CHECK(std::isnan(sol.obj_val_dual));
}

TEST_CASE("expcone feasible") {
    ConicData d = basic_expcone_data();
    auto solver = DefaultSolver::create(d.P, d.c, d.A, d.b, d.cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const Solution& sol = solver->solution();
    INFO("status=", static_cast<int>(sol.status), " iter=", solver->info().iterations,
         " res_p=", solver->info().res_primal, " res_d=", solver->info().res_dual,
         " gap_a=", solver->info().gap_abs, " gap_r=", solver->info().gap_rel,
         " kt=", solver->info().ktratio, " mu=", solver->info().mu,
         " step=", solver->info().step_length);
    CHECK(sol.status == SolverStatus::Solved);
    const std::vector<double> refsol = {5.0, 1.0, std::exp(5.0)};
    CHECK(dist(sol.x, refsol) <= 1e-6);
    CHECK(std::abs(solver->info().cost_primal - (-5.0)) <= 1e-6);
}

TEST_CASE("expcone primal infeasible") {
    ConicData d = basic_expcone_data();
    d.b[4] = -1.0;
    auto solver = DefaultSolver::create(d.P, d.c, d.A, d.b, d.cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    CHECK(solver->solution().status == SolverStatus::PrimalInfeasible);
}

TEST_CASE("expcone dual infeasible") {
    CscMatrix P = CscMatrix::zeros(3, 3);
    std::vector<double> c = {-1.0, 0.0, 0.0};
    CscMatrix A = CscMatrix::identity(3);
    A.negate();
    std::vector<double> b = {0.0, 0.0, 0.0};
    std::vector<ConeSpec> cones = {ConeSpec::exponential()};
    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    CHECK(solver->solution().status == SolverStatus::DualInfeasible);
}

TEST_CASE("powcone") {
    const std::size_t n = 6;
    CscMatrix P = CscMatrix::zeros(n, n);
    std::vector<double> c = {0.0, 0.0, -1.0, 0.0, 0.0, -1.0};
    CscMatrix A1 = CscMatrix::identity(n);
    A1.negate();
    std::vector<double> b1(n, 0.0);
    std::vector<ConeSpec> cones1 = {ConeSpec::power(0.6), ConeSpec::power(0.1)};
    const std::vector<double> rows = {1.0, 2.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0};
    CscMatrix A2 = CscMatrix::from_rows(rows, 2, n);
    std::vector<double> b2 = {3.0, 1.0};
    std::vector<ConeSpec> cones2 = {ConeSpec::zero(2)};
    CscMatrix A = CscMatrix::vcat(A1, A2);
    std::vector<double> b = {b1[0], b1[1], b1[2], b1[3], b1[4], b1[5], b2[0], b2[1]};
    std::vector<ConeSpec> cones = {cones1[0], cones1[1], cones2[0]};
    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    CHECK(solver->solution().status == SolverStatus::Solved);
    CHECK(std::abs(solver->info().cost_primal - (-1.84535509)) <= 1e-6);
    CHECK(std::abs(solver->info().cost_primal - solver->info().cost_dual) <= 1e-7);
}

TEST_CASE("genpowcone") {
    const std::size_t n = 6;
    CscMatrix P = CscMatrix::zeros(n, n);
    std::vector<double> c = {0.0, 0.0, -1.0, 0.0, 0.0, -1.0};
    CscMatrix A1 = CscMatrix::identity(n);
    A1.negate();
    std::vector<double> b1(n, 0.0);
    std::vector<ConeSpec> cones1 = {ConeSpec::gen_power({0.6, 0.4}, 1),
                                    ConeSpec::gen_power({0.1, 0.9}, 1)};
    const std::vector<double> rows = {1.0, 2.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0};
    CscMatrix A2 = CscMatrix::from_rows(rows, 2, n);
    std::vector<double> b2 = {3.0, 1.0};
    std::vector<ConeSpec> cones2 = {ConeSpec::zero(2)};
    CscMatrix A = CscMatrix::vcat(A1, A2);
    std::vector<double> b = {b1[0], b1[1], b1[2], b1[3], b1[4], b1[5], b2[0], b2[1]};
    std::vector<ConeSpec> cones = {cones1[0], cones1[1], cones2[0]};
    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    CHECK(solver->solution().status == SolverStatus::Solved);
    CHECK(std::abs(solver->info().cost_primal - (-1.84535509)) <= 1e-6);
    CHECK(std::abs(solver->info().cost_primal - solver->info().cost_dual) <= 1e-7);
}

TEST_CASE("mixed conic feasible with scaling strategy switch") {
    const std::size_t n = 3;
    CscMatrix P = CscMatrix::identity(n);
    std::vector<double> c(n, 1.0);
    CscMatrix I = CscMatrix::identity(3);
    std::vector<ConeSpec> cones = {ConeSpec::zero(3), ConeSpec::nonnegative(3), ConeSpec::soc(3),
                                   ConeSpec::power(0.5), ConeSpec::exponential()};
    CscMatrix A = CscMatrix::vcat(I, I);
    A = CscMatrix::vcat(A, A);
    A = CscMatrix::vcat(A, I);
    std::vector<double> b(15, 0.0);
    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    CHECK(solver->solution().status == SolverStatus::Solved);
    CHECK(std::abs(solver->info().cost_primal) <= 1e-8);

    Settings new_settings = silent_settings();
    new_settings.min_switch_step_length = 0.999;
    auto upd = solver->update_settings(new_settings);
    REQUIRE(upd.has_value());
    solver->solve();
    CHECK(solver->solution().status == SolverStatus::Solved);
    CHECK(std::abs(solver->info().cost_primal) <= 1e-8);
}

TEST_CASE("socp dual infeasible") {
    CscMatrix P = CscMatrix::zeros(3, 3);
    std::vector<double> c = {-2.0, 1.0, 0.0};
    CscMatrix A = CscMatrix::identity(3);
    A.negate();
    std::vector<double> b = {0.0, 0.0, 0.0};
    std::vector<ConeSpec> cones = {ConeSpec::soc(3)};
    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const Solution& sol = solver->solution();
    CHECK(sol.status == SolverStatus::DualInfeasible);
    CHECK(std::isnan(sol.obj_val));
    CHECK(std::isnan(sol.obj_val_dual));
}

TEST_CASE("powcone primal infeasible") {
    CscMatrix P = CscMatrix::zeros(3, 3);
    std::vector<double> c = {0.0, 0.0, -1.0};
    const std::vector<double> rows = {
        -1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    };
    CscMatrix A = CscMatrix::from_rows(rows, 5, 3);
    std::vector<double> b = {0.0, 0.0, 0.0, -1.0, 1.0};
    std::vector<ConeSpec> cones = {ConeSpec::power(0.5), ConeSpec::zero(2)};
    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const Solution& sol = solver->solution();
    CHECK(sol.status == SolverStatus::PrimalInfeasible);
    CHECK(std::isnan(sol.obj_val));
    CHECK(std::isnan(sol.obj_val_dual));
}

TEST_CASE("powcone dual infeasible") {
    CscMatrix P = CscMatrix::zeros(3, 3);
    std::vector<double> c = {-1.0, -1.0, 0.0};
    CscMatrix A = CscMatrix::identity(3);
    A.negate();
    std::vector<double> b = {0.0, 0.0, 0.0};
    std::vector<ConeSpec> cones = {ConeSpec::power(0.6)};
    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const Solution& sol = solver->solution();
    CHECK(sol.status == SolverStatus::DualInfeasible);
    CHECK(std::isnan(sol.obj_val));
    CHECK(std::isnan(sol.obj_val_dual));
}

TEST_CASE("genpowcone dim1 3 dim2 2 feasible") {
    // Maximize 3*w0 + 4*w1 s.t. u0^0.2 * u1^0.3 * u2^0.5 >= ||w||_2, u = (1, 1, 4).
    // Product is 2.0, so optimal w = 2.0 * (3/5, 4/5) = (1.2, 1.6), obj = -10.0.
    CscMatrix P = CscMatrix::zeros(5, 5);
    std::vector<double> c = {0.0, 0.0, 0.0, -3.0, -4.0};
    const std::vector<double> rows = {
        -1.0, 0.0, 0.0, 0.0, 0.0,  0.0, -1.0, 0.0, 0.0, 0.0, 0.0,  0.0, -1.0, 0.0,
        0.0,  0.0, 0.0, 0.0, -1.0, 0.0, 0.0,  0.0, 0.0, 0.0, -1.0, 1.0, 0.0,  0.0,
        0.0,  0.0, 0.0, 1.0, 0.0,  0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  0.0,
    };
    CscMatrix A = CscMatrix::from_rows(rows, 8, 5);
    std::vector<double> b = {0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 4.0};
    std::vector<ConeSpec> cones = {ConeSpec::gen_power({0.2, 0.3, 0.5}, 2), ConeSpec::zero(3)};
    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const Solution& sol = solver->solution();
    INFO("status=", static_cast<int>(sol.status), " iter=", solver->info().iterations,
         " res_p=", solver->info().res_primal, " res_d=", solver->info().res_dual,
         " gap_a=", solver->info().gap_abs, " gap_r=", solver->info().gap_rel,
         " kt=", solver->info().ktratio, " mu=", solver->info().mu,
         " step=", solver->info().step_length);
    CHECK(sol.status == SolverStatus::Solved);
    const std::vector<double> refsol = {1.0, 1.0, 4.0, 1.2, 1.6};
    CHECK(dist(sol.x, refsol) <= 1e-5);
    CHECK(std::abs(sol.obj_val - (-10.0)) <= 1e-5);
    CHECK(std::abs(sol.obj_val_dual - (-10.0)) <= 1e-5);
}

TEST_CASE("genpowcone dim1 3 dim2 2 primal infeasible") {
    CscMatrix P = CscMatrix::zeros(5, 5);
    std::vector<double> c = {0.0, 0.0, 0.0, -3.0, -4.0};
    const std::vector<double> rows = {
        -1.0, 0.0, 0.0, 0.0, 0.0,  0.0, -1.0, 0.0, 0.0, 0.0, 0.0,  0.0, -1.0, 0.0,
        0.0,  0.0, 0.0, 0.0, -1.0, 0.0, 0.0,  0.0, 0.0, 0.0, -1.0, 1.0, 0.0,  0.0,
        0.0,  0.0, 0.0, 1.0, 0.0,  0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  0.0,
    };
    CscMatrix A = CscMatrix::from_rows(rows, 8, 5);
    std::vector<double> b = {0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 4.0};
    std::vector<ConeSpec> cones = {ConeSpec::gen_power({0.2, 0.3, 0.5}, 2), ConeSpec::zero(3)};
    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const Solution& sol = solver->solution();
    CHECK(sol.status == SolverStatus::PrimalInfeasible);
    CHECK(std::isnan(sol.obj_val));
    CHECK(std::isnan(sol.obj_val_dual));
}

TEST_CASE("genpowcone dim1 3 dim2 2 dual infeasible") {
    CscMatrix P = CscMatrix::zeros(5, 5);
    std::vector<double> c = {-1.0, -1.0, -1.0, 0.0, 0.0};
    CscMatrix A = CscMatrix::identity(5);
    A.negate();
    std::vector<double> b(5, 0.0);
    std::vector<ConeSpec> cones = {ConeSpec::gen_power({0.2, 0.3, 0.5}, 2)};
    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const Solution& sol = solver->solution();
    CHECK(sol.status == SolverStatus::DualInfeasible);
    CHECK(std::isnan(sol.obj_val));
    CHECK(std::isnan(sol.obj_val_dual));
}

TEST_CASE("genpowcone alphas sum tolerance") {
    CscMatrix P = CscMatrix::zeros(5, 5);
    std::vector<double> c = {0.0, 0.0, 0.0, -3.0, -4.0};
    const std::vector<double> rows = {
        -1.0, 0.0, 0.0, 0.0, 0.0,  0.0, -1.0, 0.0, 0.0, 0.0, 0.0,  0.0, -1.0, 0.0,
        0.0,  0.0, 0.0, 0.0, -1.0, 0.0, 0.0,  0.0, 0.0, 0.0, -1.0, 1.0, 0.0,  0.0,
        0.0,  0.0, 0.0, 1.0, 0.0,  0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  0.0,
    };
    CscMatrix A = CscMatrix::from_rows(rows, 8, 5);
    std::vector<double> b = {0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 4.0};

    // Sum within 1e-12 of 1.0 succeeds cleanly without aborting.
    {
        std::vector<ConeSpec> cones = {ConeSpec::gen_power({0.2, 0.3, 0.5 + 1e-12}, 2),
                                       ConeSpec::zero(3)};
        auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
        REQUIRE(solver.has_value());
        solver->solve();
        const Solution& sol = solver->solution();
        CHECK(sol.status == SolverStatus::Solved);
        CHECK(dist(sol.x, {1.0, 1.0, 4.0, 1.2, 1.6}) <= 1e-5);
        CHECK(std::abs(sol.obj_val - (-10.0)) <= 1e-5);
    }

    // Sum outside tolerance is rejected cleanly with BadInputData.
    {
        std::vector<ConeSpec> cones = {ConeSpec::gen_power({0.2, 0.3, 0.5 + 1e-6}, 2),
                                       ConeSpec::zero(3)};
        auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
        REQUIRE(!solver.has_value());
        CHECK(solver.error().code == SolverErrorCode::BadInputData);
    }
}

TEST_CASE("data updates across SOC, Exp, Power, and PSD cones") {
    // 1) SOC
    {
        ConicData d = basic_socp_data();
        auto solver = DefaultSolver::create(d.P, d.c, d.A, d.b, d.cones, silent_settings());
        REQUIRE(solver.has_value());
        solver->solve();
        REQUIRE(solver->solution().status == SolverStatus::Solved);
        std::vector<double> c2 = {0.2, -1.5, 0.5};
        std::vector<double> b2 = d.b;
        b2[0] = 0.5;
        REQUIRE(solver->update_data({}, c2, {}, b2).has_value());
        solver->solve();
        auto fresh = DefaultSolver::create(d.P, c2, d.A, b2, d.cones, silent_settings());
        REQUIRE(fresh.has_value());
        fresh->solve();
        CHECK(solver->solution().status == SolverStatus::Solved);
        CHECK(std::abs(solver->solution().obj_val - fresh->solution().obj_val) <= 1e-7);
        CHECK(dist(solver->solution().x, fresh->solution().x) <= 1e-4);
    }

    // 2) Exponential cone
    {
        ConicData d = basic_expcone_data();
        auto solver = DefaultSolver::create(d.P, d.c, d.A, d.b, d.cones, silent_settings());
        REQUIRE(solver.has_value());
        solver->solve();
        REQUIRE(solver->solution().status == SolverStatus::Solved);
        std::vector<double> b2 = d.b;
        b2[4] = std::exp(3.0);
        REQUIRE(solver->update_b(b2).has_value());
        solver->solve();
        CHECK(solver->solution().status == SolverStatus::Solved);
        CHECK(dist(solver->solution().x, {3.0, 1.0, std::exp(3.0)}) <= 1e-5);
    }

    // 3) Power cone
    {
        CscMatrix P = CscMatrix::zeros(3, 3);
        std::vector<double> c = {0.0, 0.0, -1.0};
        CscMatrix A1 = CscMatrix::identity(3);
        A1.negate();
        CscMatrix A2(2, 3, {0, 1, 2, 2}, {0, 1}, {1.0, 1.0});
        CscMatrix A = CscMatrix::vcat(A1, A2);
        std::vector<double> b = {0.0, 0.0, 0.0, 1.0, 4.0};
        std::vector<ConeSpec> cones = {ConeSpec::power(0.5), ConeSpec::zero(2)};
        auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
        REQUIRE(solver.has_value());
        solver->solve();
        REQUIRE(solver->solution().status == SolverStatus::Solved);
        CHECK(solver->solution().obj_val == doctest::Approx(-2.0).epsilon(1e-7));

        std::vector<double> b2 = {0.0, 0.0, 0.0, 1.0, 9.0};
        REQUIRE(solver->update_b(b2).has_value());
        solver->solve();
        CHECK(solver->solution().status == SolverStatus::Solved);
        CHECK(solver->solution().obj_val == doctest::Approx(-3.0).epsilon(1e-7));
    }

    // 4) PSD cone
    {
        CscMatrix P = CscMatrix::zeros(3, 3);
        std::vector<double> c = {1.0, 0.0, 1.0};
        CscMatrix A = CscMatrix::identity(3);
        A.negate();
        std::vector<double> b = {-1.0, -1.0, -1.0};
        std::vector<ConeSpec> cones = {ConeSpec::psd(2)};
        auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
        REQUIRE(solver.has_value());
        solver->solve();
        REQUIRE(solver->solution().status == SolverStatus::Solved);

        std::vector<double> b2 = {-2.0, 0.0, -3.0};
        REQUIRE(solver->update_b(b2).has_value());
        solver->solve();
        auto fresh = DefaultSolver::create(P, c, A, b2, cones, silent_settings());
        REQUIRE(fresh.has_value());
        fresh->solve();
        CHECK(solver->solution().status == SolverStatus::Solved);
        CHECK(std::abs(solver->solution().obj_val - fresh->solution().obj_val) <= 1e-7);
        CHECK(dist(solver->solution().x, fresh->solution().x) <= 1e-4);
    }
}
