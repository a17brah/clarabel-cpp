#include <doctest.h>

#include <cmath>
#include <vector>

#include "test_helpers.hpp"

using namespace clarabel;
using namespace testutil;

namespace {

struct QPData {
    CscMatrix P, A;
    std::vector<double> c, b;
    std::vector<ConeSpec> cones;
};

QPData basic_qp_data() {
    QPData d;
    // P = [4 1; 1 2]
    d.P = CscMatrix(2, 2, {0, 2, 4}, {0, 1, 0, 1}, {4.0, 1.0, 1.0, 2.0});
    // A = [1 1; 1 0; 0 1]
    CscMatrix A(3, 2, {0, 2, 4}, {0, 1, 0, 2}, {1.0, 1.0, 1.0, 1.0});
    CscMatrix A1 = A;
    A1.negate();
    d.A = CscMatrix::vcat(A1, A);
    d.c = {1.0, 1.0};
    d.b = {-1.0, 0.0, 0.0, 1.0, 0.7, 0.7};
    d.cones = {ConeSpec::nonnegative(3), ConeSpec::nonnegative(3)};
    return d;
}

QPData basic_qp_data_dual_inf() {
    QPData d;
    d.P = CscMatrix(2, 2, {0, 2, 4}, {0, 1, 0, 1}, {1.0, 1.0, 1.0, 1.0});
    d.A = CscMatrix(2, 2, {0, 2, 3}, {0, 1, 0}, {1.0, 1.0, 1.0});
    d.c = {1.0, -1.0};
    d.b = {1.0, 1.0};
    d.cones = {ConeSpec::nonnegative(2)};
    return d;
}

}  // namespace

TEST_CASE("qp univariate") {
    CscMatrix P = CscMatrix::identity(1);
    std::vector<double> c = {0.0};
    CscMatrix A = CscMatrix::identity(1);
    std::vector<double> b = {1.0};
    std::vector<ConeSpec> cones = {ConeSpec::nonnegative(1)};
    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const Solution& sol = solver->solution();
    CHECK(sol.status == SolverStatus::Solved);
    CHECK(std::abs(sol.x[0]) <= 1e-6);
    CHECK(std::abs(sol.obj_val) <= 1e-6);
    CHECK(std::abs(sol.obj_val_dual) <= 1e-6);
}

TEST_CASE("qp feasible") {
    QPData d = basic_qp_data();
    auto solver = DefaultSolver::create(d.P, d.c, d.A, d.b, d.cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const Solution& sol = solver->solution();
    CHECK(sol.status == SolverStatus::Solved);
    const std::vector<double> refsol = {0.3, 0.7};
    CHECK(dist(sol.x, refsol) <= 1e-6);
    const double refobj = 1.8800000298331538;
    CHECK(std::abs(sol.obj_val - refobj) <= 1e-6);
    CHECK(std::abs(sol.obj_val_dual - refobj) <= 1e-6);
}

TEST_CASE("qp singleton constraints") {
    QPData d = basic_qp_data();
    auto s1 = DefaultSolver::create(d.P, d.c, d.A, d.b, d.cones, silent_settings());
    REQUIRE(s1.has_value());
    s1->solve();

    std::vector<ConeSpec> cones2(6, ConeSpec::nonnegative(1));
    auto s2 = DefaultSolver::create(d.P, d.c, d.A, d.b, cones2, silent_settings());
    REQUIRE(s2.has_value());
    s2->solve();

    std::vector<ConeSpec> cones3(6, ConeSpec::soc(1));
    auto s3 = DefaultSolver::create(d.P, d.c, d.A, d.b, cones3, silent_settings());
    REQUIRE(s3.has_value());
    s3->solve();

    CHECK(s1->solution().status == s2->solution().status);
    CHECK(s1->solution().status == s3->solution().status);
    CHECK(s1->solution().obj_val == s2->solution().obj_val);
    CHECK(s1->solution().obj_val == s3->solution().obj_val);
    CHECK(s1->solution().x == s2->solution().x);
    CHECK(s1->solution().x == s3->solution().x);
}

TEST_CASE("qp primal infeasible") {
    QPData d = basic_qp_data();
    d.b[0] = -1.0;
    d.b[3] = -1.0;
    auto solver = DefaultSolver::create(d.P, d.c, d.A, d.b, d.cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const Solution& sol = solver->solution();
    CHECK(sol.status == SolverStatus::PrimalInfeasible);
    CHECK(std::isnan(sol.obj_val));
    CHECK(std::isnan(sol.obj_val_dual));
}

TEST_CASE("qp dual infeasible") {
    QPData d = basic_qp_data_dual_inf();
    auto solver = DefaultSolver::create(d.P, d.c, d.A, d.b, d.cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const Solution& sol = solver->solution();
    CHECK(sol.status == SolverStatus::DualInfeasible);
    CHECK(std::isnan(sol.obj_val));
    CHECK(std::isnan(sol.obj_val_dual));
}

TEST_CASE("qp dual infeasible ill conditioned") {
    QPData d = basic_qp_data_dual_inf();
    CscMatrix A(1, 2, {0, 1, 2}, {0, 0}, {1.0, 1.0});
    std::vector<ConeSpec> cones = {ConeSpec::nonnegative(1)};
    std::vector<double> b = {1.0};
    auto solver = DefaultSolver::create(d.P, d.c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const Solution& sol = solver->solution();
    CHECK(sol.status == SolverStatus::DualInfeasible);
    CHECK(std::isnan(sol.obj_val));
    CHECK(std::isnan(sol.obj_val_dual));
}

TEST_CASE("qp unconstrained m0") {
    CscMatrix P(2, 2, {0, 1, 3}, {0, 0, 1}, {4.0, 1.0, 2.0});
    std::vector<double> c = {1.0, 1.0};
    CscMatrix A = CscMatrix::zeros(0, 2);
    std::vector<double> b;
    std::vector<ConeSpec> cones;
    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    CHECK(solver->num_variables() == 2);
    CHECK(solver->num_constraints() == 0);
    solver->solve();
    const Solution& sol = solver->solution();
    CHECK(sol.status == SolverStatus::Solved);
    CHECK(sol.s.empty());
    CHECK(sol.z.empty());
    const std::vector<double> refsol = {-1.0 / 7.0, -3.0 / 7.0};
    CHECK(dist(sol.x, refsol) <= 1e-8);
    const double refobj = -2.0 / 7.0;
    CHECK(std::abs(sol.obj_val - refobj) <= 1e-8);
    CHECK(std::abs(sol.obj_val_dual - refobj) <= 1e-8);
}

TEST_CASE("qp all zero P and A with dropzeros") {
    CscMatrix P(2, 2, {0, 1, 2}, {0, 1}, {0.0, 0.0});
    CscMatrix A(2, 2, {0, 1, 2}, {0, 1}, {0.0, 0.0});
    std::vector<double> c = {0.0, 0.0};
    std::vector<ConeSpec> cones = {ConeSpec::nonnegative(2)};

    for (bool dropzeros : {false, true}) {
        // Feasible case: 0*x + s = b >= 0
        {
            std::vector<double> b = {1.0, 2.0};
            Settings s = silent_settings();
            s.input_sparse_dropzeros = dropzeros;
            auto solver = DefaultSolver::create(P, c, A, b, cones, s);
            REQUIRE(solver.has_value());
            CHECK(solver->is_data_update_allowed() == !dropzeros);
            solver->solve();
            const Solution& sol = solver->solution();
            CHECK(sol.status == SolverStatus::Solved);
            CHECK(std::abs(sol.obj_val) <= 1e-8);
            CHECK(std::abs(sol.obj_val_dual) <= 1e-8);
            CHECK(dist(sol.s, b) <= 1e-8);
            CHECK(dist(sol.z, {0.0, 0.0}) <= 1e-8);
        }

        // Infeasible case: 0*x + s = b with b[0] < 0
        {
            std::vector<double> b = {-1.0, 2.0};
            Settings s = silent_settings();
            s.input_sparse_dropzeros = dropzeros;
            auto solver = DefaultSolver::create(P, c, A, b, cones, s);
            REQUIRE(solver.has_value());
            solver->solve();
            const Solution& sol = solver->solution();
            CHECK(sol.status == SolverStatus::PrimalInfeasible);
            CHECK(std::isnan(sol.obj_val));
            CHECK(std::isnan(sol.obj_val_dual));
        }
    }
}

TEST_CASE("qp full non upper triangular P") {
    // Symmetric PD P = [[4, 1, -1], [1, 3, 2], [-1, 2, 5]], x* = {1, 1, 1}, c = -P * x* = {-4, -6,
    // -6}
    const std::vector<double> Prows = {
        4.0, 1.0, -1.0, 1.0, 3.0, 2.0, -1.0, 2.0, 5.0,
    };
    CscMatrix P_full = CscMatrix::from_rows(Prows, 3, 3);
    REQUIRE(!P_full.is_triu());
    CscMatrix P_triu = P_full.to_triu();
    REQUIRE(P_triu.is_triu());

    std::vector<double> c = {-4.0, -6.0, -6.0};
    CscMatrix A = CscMatrix::identity(3);
    A.negate();
    std::vector<double> b = {0.0, 0.0, 0.0};
    std::vector<ConeSpec> cones = {ConeSpec::nonnegative(3)};

    auto solver_full = DefaultSolver::create(P_full, c, A, b, cones, silent_settings());
    REQUIRE(solver_full.has_value());
    solver_full->solve();

    auto solver_triu = DefaultSolver::create(P_triu, c, A, b, cones, silent_settings());
    REQUIRE(solver_triu.has_value());
    solver_triu->solve();

    const Solution& sol_full = solver_full->solution();
    const Solution& sol_triu = solver_triu->solution();
    CHECK(sol_full.status == SolverStatus::Solved);
    CHECK(sol_triu.status == SolverStatus::Solved);
    CHECK(dist(sol_full.x, {1.0, 1.0, 1.0}) <= 1e-8);
    CHECK(std::abs(sol_full.obj_val - (-8.0)) <= 1e-7);
    CHECK(std::abs(sol_full.obj_val_dual - (-8.0)) <= 1e-7);
    CHECK(dist(sol_full.x, sol_triu.x) <= 1e-12);
    CHECK(sol_full.obj_val == doctest::Approx(sol_triu.obj_val));
    CHECK(sol_full.iterations == sol_triu.iterations);
}

TEST_CASE("qp max_iter zero") {
    QPData d = basic_qp_data();
    Settings s = silent_settings();
    s.max_iter = 0;
    auto solver = DefaultSolver::create(d.P, d.c, d.A, d.b, d.cones, s);
    REQUIRE(solver.has_value());
    solver->solve();
    const Solution& sol = solver->solution();
    CHECK(sol.status == SolverStatus::MaxIterations);
    CHECK(sol.iterations == 0);
    CHECK(solver->info().iterations == 0);
}
