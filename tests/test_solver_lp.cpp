#include <doctest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "test_helpers.hpp"

using namespace clarabel;
using namespace testutil;

namespace {

struct LPData {
    CscMatrix P, A;
    std::vector<double> c, b;
    std::vector<ConeSpec> cones;
};

LPData basic_lp_data() {
    LPData d;
    d.P = CscMatrix::zeros(3, 3);
    CscMatrix I1 = CscMatrix::identity(3);
    CscMatrix I2 = CscMatrix::identity(3);
    I2.negate();
    d.A = CscMatrix::vcat(I1, I2);
    d.A.scale(2.0);
    d.c = {3.0, -2.0, 1.0};
    d.b = std::vector<double>(6, 1.0);
    d.cones = {ConeSpec::nonnegative(3), ConeSpec::nonnegative(3)};
    return d;
}

}  // namespace

TEST_CASE("lp feasible") {
    LPData d = basic_lp_data();
    auto solver = DefaultSolver::create(d.P, d.c, d.A, d.b, d.cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const Solution& sol = solver->solution();
    CHECK(sol.status == SolverStatus::Solved);
    const std::vector<double> refsol = {-0.5, 0.5, -0.5};
    CHECK(dist(sol.x, refsol) <= 1e-8);
    CHECK(std::abs(sol.obj_val - (-3.0)) <= 1e-8);
    CHECK(std::abs(sol.obj_val_dual - (-3.0)) <= 1e-8);
}

TEST_CASE("lp primal infeasible") {
    LPData d = basic_lp_data();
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

TEST_CASE("lp dual infeasible") {
    LPData d = basic_lp_data();
    d.A.nzval[1] = 1.0;
    d.c = {1.0, 0.0, 0.0};
    auto solver = DefaultSolver::create(d.P, d.c, d.A, d.b, d.cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const Solution& sol = solver->solution();
    CHECK(sol.status == SolverStatus::DualInfeasible);
    CHECK(std::isnan(sol.obj_val));
    CHECK(std::isnan(sol.obj_val_dual));
}

TEST_CASE("lp dual infeasible ill conditioned") {
    LPData d = basic_lp_data();
    d.A.nzval[0] = 2.220446049250313e-16;  // EPSILON
    d.A.nzval[1] = 0.0;
    d.c = {1.0, 0.0, 0.0};
    auto solver = DefaultSolver::create(d.P, d.c, d.A, d.b, d.cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const Solution& sol = solver->solution();
    CHECK(sol.status == SolverStatus::DualInfeasible);
    CHECK(std::isnan(sol.obj_val));
    CHECK(std::isnan(sol.obj_val_dual));
}

TEST_CASE("lp empty n0 m0") {
    CscMatrix P = CscMatrix::zeros(0, 0);
    std::vector<double> c;
    CscMatrix A = CscMatrix::zeros(0, 0);
    std::vector<double> b;
    std::vector<ConeSpec> cones;
    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    CHECK(solver->num_variables() == 0);
    CHECK(solver->num_constraints() == 0);
    solver->solve();
    const Solution& sol = solver->solution();
    CHECK(sol.status == SolverStatus::Solved);
    CHECK(sol.x.empty());
    CHECK(sol.s.empty());
    CHECK(sol.z.empty());
    CHECK(sol.obj_val == doctest::Approx(0.0));
    CHECK(sol.obj_val_dual == doctest::Approx(0.0));
}

TEST_CASE("lp n0 m positive feasible and infeasible") {
    CscMatrix P = CscMatrix::zeros(0, 0);
    std::vector<double> c;

    // Feasible: s = b in R_+^2 x {0}
    {
        CscMatrix A = CscMatrix::zeros(3, 0);
        std::vector<double> b = {1.0, 2.0, 0.0};
        std::vector<ConeSpec> cones = {ConeSpec::nonnegative(2), ConeSpec::zero(1)};
        auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
        REQUIRE(solver.has_value());
        CHECK(solver->num_variables() == 0);
        CHECK(solver->num_constraints() == 3);
        solver->solve();
        const Solution& sol = solver->solution();
        CHECK(sol.status == SolverStatus::Solved);
        CHECK(sol.x.empty());
        REQUIRE(sol.s.size() == 3);
        CHECK(dist(sol.s, b) <= 1e-8);
        CHECK(std::abs(sol.obj_val) <= 1e-8);
        CHECK(std::abs(sol.obj_val_dual) <= 1e-8);
    }

    // Infeasible on NonnegativeCone
    {
        CscMatrix A = CscMatrix::zeros(2, 0);
        std::vector<double> b = {-1.0, 2.0};
        std::vector<ConeSpec> cones = {ConeSpec::nonnegative(2)};
        auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
        REQUIRE(solver.has_value());
        solver->solve();
        const Solution& sol = solver->solution();
        CHECK(sol.status == SolverStatus::PrimalInfeasible);
        CHECK(std::isnan(sol.obj_val));
        CHECK(std::isnan(sol.obj_val_dual));
    }

    // Infeasible on ZeroCone
    {
        CscMatrix A = CscMatrix::zeros(2, 0);
        std::vector<double> b = {0.0, 1.0};
        std::vector<ConeSpec> cones = {ConeSpec::zero(2)};
        auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
        REQUIRE(solver.has_value());
        solver->solve();
        const Solution& sol = solver->solution();
        CHECK(sol.status == SolverStatus::PrimalInfeasible);
        CHECK(std::isnan(sol.obj_val));
        CHECK(std::isnan(sol.obj_val_dual));
    }
}

TEST_CASE("lp inf b nonnegative presolved vs zero and soc rejected") {
    constexpr double inf = std::numeric_limits<double>::infinity();

    // +Inf in b on NonnegativeCone is presolved cleanly.
    {
        CscMatrix P = CscMatrix::zeros(2, 2);
        std::vector<double> c = {1.0, 1.0};
        const std::vector<double> Arows = {
            -1.0, 0.0,   // x0 >= 1
            1.0,  1.0,   // x0 + x1 <= +Inf (presolved out)
            0.0,  -1.0,  // x1 >= 2
        };
        CscMatrix A = CscMatrix::from_rows(Arows, 3, 2);
        std::vector<double> b = {-1.0, inf, -2.0};
        std::vector<ConeSpec> cones = {ConeSpec::nonnegative(3)};
        auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
        REQUIRE(solver.has_value());
        CHECK(solver->num_constraints() == 3);
        CHECK(!solver->is_data_update_allowed());
        solver->solve();
        const Solution& sol = solver->solution();
        CHECK(sol.status == SolverStatus::Solved);
        CHECK(dist(sol.x, {1.0, 2.0}) <= 1e-8);
        CHECK(std::abs(sol.obj_val - 3.0) <= 1e-8);
        CHECK(std::abs(sol.obj_val_dual - 3.0) <= 1e-8);
        REQUIRE(sol.s.size() == 3);
        REQUIRE(sol.z.size() == 3);
        CHECK(sol.s[1] == doctest::Approx(1e20));
        CHECK(sol.z[1] == doctest::Approx(0.0));
    }

    // +Inf in b on ZeroCone is rejected.
    {
        CscMatrix P = CscMatrix::zeros(1, 1);
        std::vector<double> c = {1.0};
        CscMatrix A = CscMatrix::identity(1);
        std::vector<double> b = {inf};
        std::vector<ConeSpec> cones = {ConeSpec::zero(1)};
        auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
        REQUIRE(!solver.has_value());
        CHECK(solver.error().code == SolverErrorCode::BadInputData);
    }

    // +Inf in b on SecondOrderCone is rejected.
    {
        CscMatrix P = CscMatrix::zeros(3, 3);
        std::vector<double> c = {1.0, 0.0, 0.0};
        CscMatrix A = CscMatrix::identity(3);
        std::vector<double> b = {inf, 0.0, 0.0};
        std::vector<ConeSpec> cones = {ConeSpec::soc(3)};
        auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
        REQUIRE(!solver.has_value());
        CHECK(solver.error().code == SolverErrorCode::BadInputData);
    }
}

TEST_CASE("lp without equilibration and iterative refinement") {
    LPData d = basic_lp_data();
    const std::vector<double> refsol = {-0.5, 0.5, -0.5};

    for (bool eq : {false, true}) {
        for (bool ir : {false, true}) {
            if (eq && ir) continue;
            Settings s = silent_settings();
            s.equilibrate_enable = eq;
            s.iterative_refinement_enable = ir;
            auto solver = DefaultSolver::create(d.P, d.c, d.A, d.b, d.cones, s);
            REQUIRE(solver.has_value());
            solver->solve();
            const Solution& sol = solver->solution();
            CHECK(sol.status == SolverStatus::Solved);
            CHECK(dist(sol.x, refsol) <= 1e-8);
            CHECK(std::abs(sol.obj_val - (-3.0)) <= 1e-8);
            CHECK(std::abs(sol.obj_val_dual - (-3.0)) <= 1e-8);
            if (!ir) {
                CHECK(solver->info().refinement_iterations == 0);
            }
        }
    }
}

TEST_CASE("lp huge finite bound with presolve disabled matches upstream clarabel.rs") {
    // Inherited Clarabel.rs 0.11.1 behavior: when presolve_enable=false and b exceeds the
    // unbounded-ray threshold (1e21) while feasible, equilibration/unscaling hits DualInfeasible at
    // iteration 1 unless presolve removes the huge bound. Tested here to document exact parity.
    LPData d = basic_lp_data();
    d.b[1] = 1e21;
    Settings s = silent_settings();
    s.presolve_enable = false;
    auto solver = DefaultSolver::create(d.P, d.c, d.A, d.b, d.cones, s);
    REQUIRE(solver.has_value());
    solver->solve();
    CHECK(solver->solution().status == SolverStatus::DualInfeasible);
}
