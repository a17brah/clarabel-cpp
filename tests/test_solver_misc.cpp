#include <doctest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "test_helpers.hpp"

using namespace clarabel;
using namespace testutil;

namespace {

CscMatrix eq_constrained_A1() {
    return CscMatrix(2, 3, {0, 0, 2, 4}, {0, 1, 0, 1}, {1.0, 1.0, 1.0, -1.0});
}

CscMatrix eq_constrained_A2() {
    return CscMatrix(4, 3, {0, 2, 6, 10}, {2, 3, 0, 1, 2, 3, 0, 1, 2, 3},
                     {1.0, 2.0, 1.0, 1.0, 2.0, -1.0, 1.0, -1.0, -1.0, 3.0});
}

}  // namespace

TEST_CASE("unconstrained feasible") {
    CscMatrix P = CscMatrix::identity(3);
    std::vector<double> c = {1.0, 2.0, -3.0};
    CscMatrix A = CscMatrix::zeros(0, 3);
    std::vector<double> b;
    std::vector<ConeSpec> cones;
    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const std::vector<double> refsol = {-1.0, -2.0, 3.0};
    CHECK(solver->solution().status == SolverStatus::Solved);
    CHECK(dist(solver->solution().x, refsol) <= 1e-6);
}

TEST_CASE("unconstrained dual infeasible") {
    CscMatrix P = CscMatrix::zeros(3, 3);
    std::vector<double> c = {1.0, 0.0, 0.0};
    CscMatrix A = CscMatrix::zeros(0, 3);
    std::vector<double> b;
    std::vector<ConeSpec> cones;
    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    CHECK(solver->solution().status == SolverStatus::DualInfeasible);
}

TEST_CASE("equality constrained feasible") {
    CscMatrix P = CscMatrix::identity(3);
    std::vector<double> c = {0.0, 0.0, 0.0};
    CscMatrix A = eq_constrained_A1();
    std::vector<double> b = {2.0, 0.0};
    std::vector<ConeSpec> cones = {ConeSpec::zero(2)};
    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const std::vector<double> refsol = {0.0, 1.0, 1.0};
    CHECK(solver->solution().status == SolverStatus::Solved);
    CHECK(dist(solver->solution().x, refsol) <= 1e-6);
}

TEST_CASE("equality constrained primal infeasible") {
    CscMatrix P = CscMatrix::identity(3);
    std::vector<double> c = {0.0, 0.0, 0.0};
    CscMatrix A = eq_constrained_A2();
    std::vector<double> b = {1.0, 1.0, 1.0, 1.0};
    std::vector<ConeSpec> cones = {ConeSpec::zero(4)};
    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    CHECK(solver->solution().status == SolverStatus::PrimalInfeasible);
}

TEST_CASE("equality constrained dual infeasible") {
    CscMatrix P = CscMatrix::identity(3);
    P.nzval[0] = 0.0;
    std::vector<double> c = {1.0, 1.0, 1.0};
    CscMatrix A = eq_constrained_A1();
    std::vector<double> b = {2.0, 0.0};
    std::vector<ConeSpec> cones = {ConeSpec::zero(2)};
    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    CHECK(solver->solution().status == SolverStatus::DualInfeasible);
}

TEST_CASE("presolve removes infinite nonnegative bounds") {
    CscMatrix P = CscMatrix::identity(1);
    std::vector<double> c = {1.0};
    const std::vector<double> Arows = {1.0, -1.0};
    CscMatrix A = CscMatrix::from_rows(Arows, 2, 1);
    std::vector<double> b = {10.0, 1e21};
    std::vector<ConeSpec> cones = {ConeSpec::nonnegative(2)};
    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const Solution& sol = solver->solution();
    CHECK(sol.status == SolverStatus::Solved);
    CHECK(std::abs(sol.x[0] - (-1.0)) <= 1e-6);
    REQUIRE(sol.s.size() == 2);
    CHECK(sol.s[1] == doctest::Approx(1e20));
    CHECK(sol.z[1] == doctest::Approx(0.0));
    CHECK(!solver->is_data_update_allowed());
    auto upd = solver->update_q(std::vector<double>{0.0});
    CHECK(!upd.has_value());
}

TEST_CASE("data updating full and partial") {
    // basic QP data
    CscMatrix P(2, 2, {0, 2, 4}, {0, 1, 0, 1}, {4.0, 1.0, 1.0, 2.0});
    const CscMatrix A_base(3, 2, {0, 2, 4}, {0, 1, 0, 2}, {1.0, 1.0, 1.0, 1.0});
    CscMatrix A1 = A_base;
    A1.negate();
    CscMatrix A = CscMatrix::vcat(A1, A_base);
    std::vector<double> c = {1.0, 1.0};
    std::vector<double> b = {-1.0, 0.0, 0.0, 1.0, 0.7, 0.7};
    std::vector<ConeSpec> cones = {ConeSpec::nonnegative(3), ConeSpec::nonnegative(3)};

    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    CHECK(solver->is_data_update_allowed());
    solver->solve();
    REQUIRE(solver->solution().status == SolverStatus::Solved);

    // Full updates of q and b.
    std::vector<double> c2 = {0.5, -2.0};
    std::vector<double> b2 = {-0.5, 0.0, 0.0, 1.0, 0.3, 0.3};
    REQUIRE(solver->update_q(c2).has_value());
    REQUIRE(solver->update_b(b2).has_value());
    solver->solve();
    auto fresh = DefaultSolver::create(P, c2, A, b2, cones, silent_settings());
    REQUIRE(fresh.has_value());
    fresh->solve();
    CHECK(solver->solution().status == fresh->solution().status);
    CHECK(dist(solver->solution().x, fresh->solution().x) <= 1e-8);
    CHECK(std::abs(solver->solution().obj_val - fresh->solution().obj_val) <= 1e-8);

    // Partial update of q at index 0 back to 1.0 (matching fresh with c={1,-2}).
    REQUIRE(solver->update_q(std::vector<std::size_t>{0}, std::vector<double>{1.0}).has_value());
    solver->solve();
    auto fresh2 =
        DefaultSolver::create(P, std::vector<double>{1.0, -2.0}, A, b2, cones, silent_settings());
    REQUIRE(fresh2.has_value());
    fresh2->solve();
    CHECK(dist(solver->solution().x, fresh2->solution().x) <= 1e-8);

    // Partial update of A: entry 0 is A(0,0) = -1 -> -2, i.e. A_base(0,0) = 2.
    CscMatrix A_mod(3, 2, {0, 2, 4}, {0, 1, 0, 2}, {2.0, 1.0, 1.0, 1.0});
    CscMatrix A_mod_neg = A_mod;
    A_mod_neg.negate();
    CscMatrix A_new = CscMatrix::vcat(A_mod_neg, A_mod);
    REQUIRE(solver->update_A(std::vector<std::size_t>{0}, std::vector<double>{-2.0}).has_value());
    solver->solve();
    auto fresh3 = DefaultSolver::create(P, std::vector<double>{1.0, -2.0}, A_new, b2, cones,
                                        silent_settings());
    REQUIRE(fresh3.has_value());
    fresh3->solve();
    CHECK(solver->solution().status == fresh3->solution().status);
    CHECK(dist(solver->solution().x, fresh3->solution().x) <= 1e-8);

    // Full update of P.
    CscMatrix P2(2, 2, {0, 1, 3}, {0, 0, 1}, {6.0, 0.0, 4.0});
    REQUIRE(solver->update_P(P2.nzval).has_value());
    solver->solve();
    auto fresh4 = DefaultSolver::create(P2, std::vector<double>{1.0, -2.0}, A_new, b2, cones,
                                        silent_settings());
    REQUIRE(fresh4.has_value());
    fresh4->solve();
    CHECK(dist(solver->solution().x, fresh4->solution().x) <= 1e-8);
}

TEST_CASE("callback termination") {
    CscMatrix P = CscMatrix::identity(2);
    CscMatrix A = CscMatrix::identity(2);
    A.negate();
    std::vector<double> c = {1.0, 2.0};
    std::vector<double> b = {0.0, 0.0};
    std::vector<ConeSpec> cones = {ConeSpec::nonnegative(2)};
    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    int calls = 0;
    solver->set_termination_callback([&](const Info& info) {
        ++calls;
        return info.iterations >= 1;
    });
    solver->solve();
    CHECK(calls >= 2);
    CHECK(solver->solution().status == SolverStatus::CallbackTerminated);
    CHECK(solver->solution().iterations == 1);
}

TEST_CASE("callback exceptions, self-reset, and reentrancy guards") {
    CscMatrix P = CscMatrix::identity(2);
    CscMatrix A = CscMatrix::identity(2);
    A.negate();
    std::vector<double> c = {1.0, 2.0};
    std::vector<double> b = {0.0, 0.0};
    std::vector<ConeSpec> cones = {ConeSpec::nonnegative(2)};
    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());

    // 1) Throwing callback finalizes state and rethrows cleanly.
    solver->set_termination_callback([](const Info& info) -> bool {
        if (info.iterations >= 1) throw std::runtime_error("user stop");
        return false;
    });
    CHECK_THROWS_AS(solver->solve(), std::runtime_error);
    CHECK(solver->solution().status == SolverStatus::CallbackTerminated);

    // 2) Self-resetting callback does not corrupt active call; reentrant mutations fail cleanly.
    bool saw_solve_noop = false;
    bool saw_upd_err = false;
    bool saw_ws_err = false;
    bool saw_set_err = false;
    solver->set_termination_callback([&](const Info& info) -> bool {
        const auto before_iter = info.iterations;
        solver->solve();
        saw_solve_noop = (solver->info().iterations == before_iter);
        saw_upd_err = !solver->update_q(std::vector<double>{2.0, 2.0}).has_value();
        saw_ws_err = !solver->set_warm_start(std::vector<double>{0.0, 0.0}).has_value();
        saw_set_err = !solver->update_settings(silent_settings()).has_value();
        solver->set_termination_callback(nullptr);
        return false;
    });
    solver->solve();
    CHECK(saw_solve_noop);
    CHECK(saw_upd_err);
    CHECK(saw_ws_err);
    CHECK(saw_set_err);
    CHECK(solver->solution().status == SolverStatus::Solved);
}

TEST_CASE("cone overflow validation and max_threads upper bound") {
    CscMatrix P = CscMatrix::zeros(1, 1);
    std::vector<double> c = {1.0};
    CscMatrix A = CscMatrix::zeros(0, 1);
    std::vector<double> b;

    const std::size_t half_pow = std::size_t{1} << (sizeof(std::size_t) * 8 - 1);
    std::vector<ConeSpec> wrap_cones = {ConeSpec::nonnegative(half_pow),
                                        ConeSpec::nonnegative(half_pow)};
    auto r1 = DefaultSolver::create(P, c, A, b, wrap_cones, silent_settings());
    REQUIRE(!r1.has_value());
    CHECK(r1.error().code == SolverErrorCode::BadInputData);

    std::vector<ConeSpec> gp_wrap = {
        ConeSpec::gen_power({0.5, 0.5}, std::numeric_limits<std::size_t>::max())};
    auto r2 = DefaultSolver::create(P, c, A, b, gp_wrap, silent_settings());
    REQUIRE(!r2.has_value());
    CHECK(r2.error().code == SolverErrorCode::BadInputData);

    std::vector<ConeSpec> psd_huge = {ConeSpec::psd(100000)};
    auto r3 = DefaultSolver::create(P, c, A, b, psd_huge, silent_settings());
    REQUIRE(!r3.has_value());
    CHECK(r3.error().code == SolverErrorCode::BadInputData);

    Settings bad_thr = silent_settings();
    bad_thr.max_threads = std::numeric_limits<std::uint32_t>::max();
    CHECK(!bad_thr.validate().has_value());
    auto r4 = DefaultSolver::create(P, c, A, b, {}, bad_thr);
    REQUIRE(!r4.has_value());
    CHECK(r4.error().code == SolverErrorCode::SettingsError);
}

TEST_CASE("atomic updates, empty-span no-op on presolved solver, and moved-from safety") {
    // Atomic update_data and partial-update rollback followed by solve().
    CscMatrix P(2, 2, {0, 1, 2}, {0, 1}, {2.0, 4.0});
    std::vector<double> c = {-4.0, -8.0};
    CscMatrix A(2, 2, {0, 1, 2}, {0, 1}, {1.0, 1.0});
    std::vector<double> b = {10.0, 10.0};
    std::vector<ConeSpec> cones = {ConeSpec::nonnegative(2)};

    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    REQUIRE(solver->solution().status == SolverStatus::Solved);
    const std::vector<double> orig_x = solver->solution().x;
    const double orig_obj = solver->solution().obj_val;

    // Fail update_data due to mismatched A size after valid new P and c -> state unchanged.
    const std::vector<double> new_P = {8.0, 8.0};
    const std::vector<double> new_c = {-1.0, -1.0};
    const std::vector<double> bad_A = {1.0};  // wrong size
    CHECK(!solver->update_data(new_P, new_c, bad_A, b).has_value());
    solver->solve();
    CHECK(dist(solver->solution().x, orig_x) <= 1e-12);
    CHECK(solver->solution().obj_val == doctest::Approx(orig_obj).epsilon(1e-12));

    // Partial updates with out-of-range index after valid index -> state & KKT unchanged.
    CHECK(!solver->update_P(std::vector<std::size_t>{0, 99}, std::vector<double>{10.0, 1.0})
               .has_value());
    CHECK(!solver->update_A(std::vector<std::size_t>{0, 99}, std::vector<double>{5.0, 1.0})
               .has_value());
    CHECK(!solver->update_q(std::vector<std::size_t>{0, 99}, std::vector<double>{99.0, 1.0})
               .has_value());
    CHECK(!solver->update_b(std::vector<std::size_t>{0, 99}, std::vector<double>{-99.0, 1.0})
               .has_value());
    solver->solve();
    CHECK(dist(solver->solution().x, orig_x) <= 1e-12);
    CHECK(solver->solution().obj_val == doctest::Approx(orig_obj).epsilon(1e-12));

    // Presolved solver with +Inf in b rejects non-empty updates but treats empty spans as no-op.
    {
        std::vector<double> b_inf = {10.0, std::numeric_limits<double>::infinity()};
        auto presolved = DefaultSolver::create(P, c, A, b_inf, cones, silent_settings());
        REQUIRE(presolved.has_value());
        CHECK(!presolved->is_data_update_allowed());
        CHECK(presolved->update_P(std::span<const double>{}).has_value());
        CHECK(presolved->update_A(std::span<const double>{}).has_value());
        CHECK(presolved->update_q(std::span<const double>{}).has_value());
        CHECK(presolved->update_b(std::span<const double>{}).has_value());
        CHECK(presolved->update_data({}, {}, {}, {}).has_value());
        CHECK(!presolved->update_b(std::vector<double>{1.0, 2.0}).has_value());
    }

    // Moved-from solver guards.
    DefaultSolver moved_to = std::move(*solver);
    CHECK(moved_to.num_variables() == 2);
    CHECK(solver->num_variables() == 0);
    CHECK(solver->num_constraints() == 0);
    CHECK(!solver->is_data_update_allowed());
    solver->solve();
    CHECK(solver->solution().status == SolverStatus::Unsolved);
    CHECK(solver->info().status == SolverStatus::Unsolved);
    CHECK(solver->settings().max_iter == 200);
    CHECK(!solver->update_settings(silent_settings()).has_value());
    CHECK(!solver->update_q(std::vector<double>{1.0, 1.0}).has_value());
    CHECK(!solver->set_warm_start(std::vector<double>{0.0, 0.0}).has_value());
    solver->clear_warm_start();
}

TEST_CASE("max_time, almost_solved, numerical_error, insufficient_progress, and extreme warm x") {
    // 1) MaxTime termination on non-trivial problem with sub-nanosecond budget.
    {
        const std::size_t n = 40;
        CscMatrix P = CscMatrix::identity(n);
        std::vector<double> c(n, -1.0);
        CscMatrix A = CscMatrix::identity(n);
        std::vector<double> b(n, 1.0);
        std::vector<ConeSpec> cones = {ConeSpec::nonnegative(n)};
        Settings s = silent_settings();
        s.time_limit = 1e-12;
        s.max_iter = 1000;
        auto solver = DefaultSolver::create(P, c, A, b, cones, s);
        REQUIRE(solver.has_value());
        solver->solve();
        CHECK(solver->solution().status == SolverStatus::MaxTime);
    }

    // 2) AlmostSolved (tol_feas too strict while tol_gap_abs relaxed -> InsufficientProgress
    // promoted
    //    to AlmostSolved under default reduced tolerances) and raw InsufficientProgress.
    {
        CscMatrix P = CscMatrix::identity(3);
        std::vector<double> c = {-1.3, -2.7, -0.9};
        const std::vector<double> Arows = {
            1.0, 1.0, 0.0, 0.0, 1.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0,
        };
        CscMatrix A = CscMatrix::from_rows(Arows, 5, 3);
        std::vector<double> b = {1.5, 1.2, 0.0, 0.0, 0.0};
        std::vector<ConeSpec> cones = {ConeSpec::nonnegative(5)};

        Settings s_almost = silent_settings();
        s_almost.tol_gap_abs = 1e-3;
        s_almost.tol_gap_rel = 1e-3;
        s_almost.tol_feas = 1e-18;
        s_almost.tol_ktratio = 1e-18;
        auto solver_almost = DefaultSolver::create(P, c, A, b, cones, s_almost);
        REQUIRE(solver_almost.has_value());
        solver_almost->solve();
        CHECK(solver_almost->solution().status == SolverStatus::AlmostSolved);
        CHECK(solver_almost->info().linsolver.amd_lnz > 0);

        Settings s_insuff = s_almost;
        s_insuff.reduced_tol_feas = 1e-18;
        s_insuff.reduced_tol_ktratio = 1e-18;
        auto solver_insuff = DefaultSolver::create(P, c, A, b, cones, s_insuff);
        REQUIRE(solver_insuff.has_value());
        solver_insuff->solve();
        CHECK(solver_insuff->solution().status == SolverStatus::InsufficientProgress);
        CHECK(std::isfinite(solver_insuff->info().res_primal_inf));
        CHECK(std::isfinite(solver_insuff->info().res_dual_inf));
    }

    // 3) NumericalError on unregularized singular equality system with strictly positive gap.
    {
        CscMatrix P = CscMatrix::zeros(2, 2);
        std::vector<double> c = {1.0, 1.0};
        CscMatrix A = CscMatrix::zeros(2, 2);
        std::vector<double> b = {0.0, 0.0};
        std::vector<ConeSpec> cones = {ConeSpec::zero(2)};
        Settings s = silent_settings();
        s.static_regularization_enable = false;
        s.dynamic_regularization_enable = false;
        auto solver = DefaultSolver::create(P, c, A, b, cones, s);
        REQUIRE(solver.has_value());
        solver->solve();
        CHECK(solver->solution().status == SolverStatus::NumericalError);
    }

    // 4) Extreme finite warm start (x = 1e308 causing +Inf derived slack) recovers safely.
    {
        CscMatrix P = CscMatrix::identity(2);
        std::vector<double> c = {-1.0, -2.0};
        CscMatrix A = CscMatrix::identity(2);
        std::vector<double> b = {0.5, 0.5};
        std::vector<ConeSpec> cones = {ConeSpec::nonnegative(2)};
        Settings s = silent_settings();
        s.warm_start_enable = true;
        auto solver = DefaultSolver::create(P, c, A, b, cones, s);
        REQUIRE(solver.has_value());
        REQUIRE(solver->set_warm_start(std::vector<double>{1e308, -1e308}).has_value());
        solver->solve();
        CHECK(solver->solution().status == SolverStatus::Solved);
        CHECK(std::isfinite(solver->solution().obj_val));
        CHECK(dist(solver->solution().x, {0.5, 0.5}) <= 1e-8);
    }
}

TEST_CASE("settings validation and dimension errors") {
    Settings s;
    s.verbose = false;
    CHECK(s.validate().has_value());
    Settings bad = s;
    bad.direct_kkt_solver = false;
    CHECK(!bad.validate().has_value());

    Settings changed = s;
    changed.max_iter = 10;
    CHECK(s.validate_as_update(changed).has_value());
    Settings bad_threads = s;
    bad_threads.max_threads = 1;
    CHECK(!s.validate_as_update(bad_threads).has_value());
    CHECK(s.validate_as_update(bad).has_value() == false);

    CscMatrix P = CscMatrix::identity(2);
    CscMatrix A = CscMatrix::identity(2);
    std::vector<double> c = {1.0, 1.0};
    std::vector<double> b = {1.0, 1.0};
    std::vector<ConeSpec> cones = {ConeSpec::nonnegative(1)};
    auto r = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    CHECK(!r.has_value());  // cone dims inconsistent with b

    std::vector<ConeSpec> cones2 = {ConeSpec::nonnegative(2)};
    std::vector<double> short_b = {1.0};
    auto r2 = DefaultSolver::create(P, c, A, short_b, cones2, silent_settings());
    CHECK(!r2.has_value());

    CscMatrix P_rect = CscMatrix::zeros(2, 3);
    auto r3 = DefaultSolver::create(P_rect, c, A, b, cones2, silent_settings());
    CHECK(!r3.has_value());

    Settings bad_update = silent_settings();
    auto solver = DefaultSolver::create(P, c, A, b, cones2, silent_settings());
    REQUIRE(solver.has_value());
    Settings immutable = silent_settings();
    immutable.presolve_enable = false;
    CHECK(!solver->update_settings(immutable).has_value());
    CHECK(solver->update_settings(bad_update).has_value());
}

TEST_CASE("analytics trace and timings populated") {
    CscMatrix P(2, 2, {0, 2, 4}, {0, 1, 0, 1}, {4.0, 1.0, 1.0, 2.0});
    CscMatrix A_base(3, 2, {0, 2, 4}, {0, 1, 0, 2}, {1.0, 1.0, 1.0, 1.0});
    CscMatrix A1 = A_base;
    A1.negate();
    CscMatrix A = CscMatrix::vcat(A1, A_base);
    std::vector<double> c = {1.0, 1.0};
    std::vector<double> b = {-1.0, 0.0, 0.0, 1.0, 0.7, 0.7};
    std::vector<ConeSpec> cones = {ConeSpec::nonnegative(3), ConeSpec::nonnegative(3)};
    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const Info& info = solver->info();
    CHECK(info.status == SolverStatus::Solved);
    CHECK(info.iterations > 0);
    CHECK(info.trace.size() >= info.iterations);
    CHECK(info.trace.front().iter == 0);
    CHECK(info.trace.back().iter == info.iterations);
    CHECK(info.timings.setup > 0.0);
    CHECK(info.timings.solve > 0.0);
    CHECK(info.timings.kkt_update > 0.0);
    CHECK(info.timings.kkt_solve > 0.0);
    CHECK(info.kkt_updates == info.iterations);
    CHECK(info.linsolver.nnz_L > 0);
    CHECK(info.solve_time >= info.timings.setup);
    CHECK(solver->solution().solve_time == doctest::Approx(info.solve_time));
}

TEST_CASE("warm start disabled by default and mutable flag works") {
    CscMatrix P(2, 2, {0, 2, 4}, {0, 1, 0, 1}, {4.0, 1.0, 1.0, 2.0});
    CscMatrix A_base(3, 2, {0, 2, 4}, {0, 1, 0, 2}, {1.0, 1.0, 1.0, 1.0});
    CscMatrix A = hstack_neg_identity_vcat(A_base);
    std::vector<double> q = {1.0, 1.0};
    std::vector<double> b = {-1.0, 0.0, 0.0, 1.0, 0.7, 0.7};
    std::vector<ConeSpec> cones = {ConeSpec::nonnegative(6)};

    Settings s_default = silent_settings();
    CHECK(!s_default.warm_start_enable);
    CHECK(s_default.warm_start_shift_scale == doctest::Approx(1.0));

    Settings bad_scale = s_default;
    bad_scale.warm_start_shift_scale = 0.0;
    CHECK(!bad_scale.validate().has_value());
    bad_scale.warm_start_shift_scale = std::numeric_limits<double>::quiet_NaN();
    CHECK(!bad_scale.validate().has_value());

    // With flag off, small perturbation takes identical cold iterations as fresh solver.
    auto solver_off = DefaultSolver::create(P, q, A, b, cones, s_default);
    REQUIRE(solver_off.has_value());
    CHECK(!solver_off->has_warm_start());
    solver_off->solve();
    REQUIRE(solver_off->solution().status == SolverStatus::Solved);
    CHECK(solver_off->has_warm_start());

    std::vector<double> q2 = {1.0 + 1e-4, 1.0 - 1e-4};
    REQUIRE(solver_off->update_q(q2).has_value());
    solver_off->solve();

    auto fresh = DefaultSolver::create(P, q2, A, b, cones, s_default);
    REQUIRE(fresh.has_value());
    fresh->solve();
    CHECK(solver_off->solution().iterations == fresh->solution().iterations);

    // Enable warm start dynamically via update_settings and solve tiny perturbation.
    Settings s_warm = s_default;
    s_warm.warm_start_enable = true;
    REQUIRE(solver_off->update_settings(s_warm).has_value());
    std::vector<double> q3 = {1.0 + 2e-4, 1.0 - 2e-4};
    REQUIRE(solver_off->update_q(q3).has_value());
    solver_off->solve();
    auto fresh3 = DefaultSolver::create(P, q3, A, b, cones, s_default);
    REQUIRE(fresh3.has_value());
    fresh3->solve();
    REQUIRE(solver_off->solution().status == SolverStatus::Solved);
    CHECK(dist(solver_off->solution().x, fresh3->solution().x) <= 1e-8);
    CHECK(solver_off->solution().iterations < fresh3->solution().iterations);
}

TEST_CASE("warm start explicit set_warm_start, primal-only, presolve, and clear") {
    CscMatrix P = CscMatrix::identity(2);
    // 1 equality constraint + 2 nonnegative + 1 huge infbound row (triggers presolve)
    const std::vector<double> Arows = {
        1.0,  1.0,   // x0 + x1 == 1
        -1.0, 0.0,   // x0 >= 0.2
        0.0,  -1.0,  // x1 >= 0.0
        1.0,  0.0,   // x0 <= 1e21 (presolved out)
    };
    CscMatrix A = CscMatrix::from_rows(Arows, 4, 2);
    std::vector<double> q = {0.0, -2.0};
    std::vector<double> b = {1.0, -0.2, 0.0, 1e21};
    std::vector<ConeSpec> cones = {ConeSpec::zero(1), ConeSpec::nonnegative(3)};

    Settings ws = silent_settings();
    ws.warm_start_enable = true;
    auto cold = DefaultSolver::create(P, q, A, b, cones, silent_settings());
    REQUIRE(cold.has_value());
    cold->solve();
    REQUIRE(cold->solution().status == SolverStatus::Solved);

    auto warm = DefaultSolver::create(P, q, A, b, cones, ws);
    REQUIRE(warm.has_value());
    // Validation errors on wrong sizes or non-finite values.
    CHECK(!warm->set_warm_start(std::vector<double>{0.0}).has_value());
    CHECK(
        !warm->set_warm_start(std::vector<double>{0.2, 0.8}, std::vector<double>{0.0}).has_value());
    CHECK(!warm->set_warm_start(std::vector<double>{0.2, 0.8}, {}, std::vector<double>{0.0})
               .has_value());
    CHECK(!warm->set_warm_start(std::vector<double>{std::numeric_limits<double>::quiet_NaN(), 0.8})
               .has_value());

    // Transfer full solution across solver instances (including presolved mfull=4).
    const Solution& csol = cold->solution();
    REQUIRE(warm->set_warm_start(csol.x, csol.s, csol.z).has_value());
    CHECK(warm->has_warm_start());
    warm->solve();
    REQUIRE(warm->solution().status == SolverStatus::Solved);
    CHECK(warm->solution().iterations <= 2);
    CHECK(dist(warm->solution().x, csol.x) <= 1e-7);
    CHECK(std::abs(warm->solution().obj_val - csol.obj_val) <= 1e-7);

    // Clear and provide primal-only warm start.
    warm->clear_warm_start();
    CHECK(!warm->has_warm_start());
    REQUIRE(warm->set_warm_start(csol.x).has_value());
    warm->solve();
    REQUIRE(warm->solution().status == SolverStatus::Solved);
    CHECK(dist(warm->solution().x, csol.x) <= 1e-7);
    CHECK(std::abs(warm->solution().obj_val - csol.obj_val) <= 1e-7);
}

TEST_CASE("warm start works across SOC, Exp, Power, and PSD cones") {
    Settings ws = silent_settings();
    ws.warm_start_enable = true;

    // 1) SecondOrderCone
    {
        CscMatrix P = CscMatrix::identity(3);
        const std::vector<double> Arows = {
            0.0,  0.0, 0.0,  // s0 == b0
            -1.0, 0.0, 0.0, 0.0, -1.0, 0.0,
        };
        CscMatrix A = CscMatrix::from_rows(Arows, 3, 3);
        std::vector<double> q = {-1.0, -2.0, -0.5};
        std::vector<double> b = {1.5, 0.0, 0.0};
        std::vector<ConeSpec> cones = {ConeSpec::soc(3)};
        auto solver = DefaultSolver::create(P, q, A, b, cones, ws);
        REQUIRE(solver.has_value());
        solver->solve();
        REQUIRE(solver->solution().status == SolverStatus::Solved);
        const std::uint32_t cold_it = solver->solution().iterations;

        std::vector<double> q2 = {-1.001, -1.999, -0.5};
        REQUIRE(solver->update_q(q2).has_value());
        solver->solve();
        auto fresh = DefaultSolver::create(P, q2, A, b, cones, silent_settings());
        REQUIRE(fresh.has_value());
        fresh->solve();
        REQUIRE(solver->solution().status == SolverStatus::Solved);
        CHECK(std::abs(solver->solution().obj_val - fresh->solution().obj_val) <= 1e-7);
        CHECK(dist(solver->solution().x, fresh->solution().x) <= 1e-4);
        CHECK(solver->solution().iterations <= cold_it);
    }

    // 2) ExponentialCone + ZeroCone
    {
        CscMatrix P = CscMatrix::zeros(3, 3);
        CscMatrix A = CscMatrix::identity(3);
        A.negate();
        std::vector<double> q = {-1.0, 0.0, 0.0};
        std::vector<double> b = {0.0, -1.0, -std::exp(1.0)};
        // Maximize x0 s.t. x1 >= 1, x2 <= e? Better: s in Kexp, (x0, 1, e) in Kexp via b.
        // A*x + s = b with A = -I => s = b + x. Put ZeroCone fixing x1=1, x2=e:
        const std::vector<double> Arows = {
            -1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
        };
        A = CscMatrix::from_rows(Arows, 5, 3);
        b = {0.0, 0.0, 0.0, 1.0, std::exp(1.0)};
        std::vector<ConeSpec> cones = {ConeSpec::exponential(), ConeSpec::zero(2)};
        auto solver = DefaultSolver::create(P, q, A, b, cones, ws);
        REQUIRE(solver.has_value());
        solver->solve();
        REQUIRE(solver->solution().status == SolverStatus::Solved);

        b[4] = std::exp(1.01);
        REQUIRE(solver->update_b(b).has_value());
        solver->solve();
        auto fresh = DefaultSolver::create(P, q, A, b, cones, silent_settings());
        REQUIRE(fresh.has_value());
        fresh->solve();
        REQUIRE(solver->solution().status == SolverStatus::Solved);
        CHECK(dist(solver->solution().x, fresh->solution().x) <= 1e-6);
    }

    // 3) PowerCone
    {
        CscMatrix P = CscMatrix::zeros(3, 3);
        const std::vector<double> Arows = {
            -1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        };
        CscMatrix A = CscMatrix::from_rows(Arows, 5, 3);
        std::vector<double> q = {0.0, 0.0, -1.0};
        std::vector<double> b = {0.0, 0.0, 0.0, 4.0, 9.0};
        std::vector<ConeSpec> cones = {ConeSpec::power(0.5), ConeSpec::zero(2)};
        auto solver = DefaultSolver::create(P, q, A, b, cones, ws);
        REQUIRE(solver.has_value());
        solver->solve();
        REQUIRE(solver->solution().status == SolverStatus::Solved);

        b[4] = 9.05;
        REQUIRE(solver->update_b(b).has_value());
        solver->solve();
        auto fresh = DefaultSolver::create(P, q, A, b, cones, silent_settings());
        REQUIRE(fresh.has_value());
        fresh->solve();
        REQUIRE(solver->solution().status == SolverStatus::Solved);
        CHECK(dist(solver->solution().x, fresh->solution().x) <= 1e-6);
    }

    // 4) PsdTriangleCone (2x2 PSD cone: [[1+x0, x1], [x1, 1-x0]] >= 0)
    {
        CscMatrix P = CscMatrix::identity(2);
        const double s2 = std::sqrt(2.0);
        const std::vector<double> Arows = {
            -1.0, 0.0, 0.0, -s2, 1.0, 0.0,
        };
        CscMatrix A = CscMatrix::from_rows(Arows, 3, 2);
        std::vector<double> q = {-2.0, -2.0};
        std::vector<double> b = {1.0, 0.0, 1.0};
        std::vector<ConeSpec> cones = {ConeSpec::psd(2)};
        auto solver = DefaultSolver::create(P, q, A, b, cones, ws);
        REQUIRE(solver.has_value());
        solver->solve();
        REQUIRE(solver->solution().status == SolverStatus::Solved);

        std::vector<double> q2 = {-2.01, -1.99};
        REQUIRE(solver->update_q(q2).has_value());
        solver->solve();
        auto fresh = DefaultSolver::create(P, q2, A, b, cones, silent_settings());
        REQUIRE(fresh.has_value());
        fresh->solve();
        REQUIRE(solver->solution().status == SolverStatus::Solved);
        CHECK(std::abs(solver->solution().obj_val - fresh->solution().obj_val) <= 1e-7);
        CHECK(dist(solver->solution().x, fresh->solution().x) <= 1e-4);
    }
}

TEST_CASE("warm start handles infeasibility transition and wild start recovery") {
    CscMatrix P = CscMatrix::identity(2);
    // x0 >= 1, x1 >= 1, x0 + x1 <= u
    const std::vector<double> Arows = {
        -1.0, 0.0, 0.0, -1.0, 1.0, 1.0,
    };
    CscMatrix A = CscMatrix::from_rows(Arows, 3, 2);
    std::vector<double> q = {0.0, 0.0};
    std::vector<double> b_feas = {-1.0, -1.0, 3.0};
    std::vector<ConeSpec> cones = {ConeSpec::nonnegative(3)};

    Settings ws = silent_settings();
    ws.warm_start_enable = true;
    auto solver = DefaultSolver::create(P, q, A, b_feas, cones, ws);
    REQUIRE(solver.has_value());

    // Wild primal/dual warm start (far outside feasible region) still solves cleanly.
    REQUIRE(solver
                ->set_warm_start(std::vector<double>{1e6, -1e6},
                                 std::vector<double>{-50.0, -50.0, -50.0},
                                 std::vector<double>{1e4, 1e4, 1e4})
                .has_value());
    solver->solve();
    REQUIRE(solver->solution().status == SolverStatus::Solved);
    CHECK(std::abs(solver->solution().x[0] - 1.0) <= 1e-7);
    CHECK(std::abs(solver->solution().x[1] - 1.0) <= 1e-7);

    // Transition to primal infeasible must NOT be fooled by previous feasible warm start.
    std::vector<double> b_infeas = {-1.0, -1.0, 1.5};
    REQUIRE(solver->update_b(b_infeas).has_value());
    solver->solve();
    CHECK(solver->solution().status == SolverStatus::PrimalInfeasible);
    CHECK(!solver->has_warm_start());

    // Restoring feasible b recovers cleanly.
    REQUIRE(solver->update_b(b_feas).has_value());
    solver->solve();
    REQUIRE(solver->solution().status == SolverStatus::Solved);
    CHECK(solver->has_warm_start());
}

TEST_CASE("reject non-finite inputs and malformed CSC in create") {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double ninf = -std::numeric_limits<double>::infinity();
    constexpr double pinf = std::numeric_limits<double>::infinity();

    const CscMatrix P_ok = CscMatrix::identity(2);
    const std::vector<double> q_ok = {1.0, 1.0};
    const CscMatrix A_ok = CscMatrix::identity(2);
    const std::vector<double> b_ok = {1.0, 1.0};
    const std::vector<ConeSpec> cones_ok = {ConeSpec::nonnegative(2)};

    // Non-finite P, q, A
    for (double bad : {nan, ninf, pinf}) {
        CscMatrix P_bad = P_ok;
        P_bad.nzval[0] = bad;
        auto rP = DefaultSolver::create(P_bad, q_ok, A_ok, b_ok, cones_ok, silent_settings());
        REQUIRE(!rP.has_value());
        CHECK(rP.error().code == SolverErrorCode::BadInputData);

        std::vector<double> q_bad = q_ok;
        q_bad[1] = bad;
        auto rq = DefaultSolver::create(P_ok, q_bad, A_ok, b_ok, cones_ok, silent_settings());
        REQUIRE(!rq.has_value());
        CHECK(rq.error().code == SolverErrorCode::BadInputData);

        CscMatrix A_bad = A_ok;
        A_bad.nzval[0] = bad;
        auto rA = DefaultSolver::create(P_ok, q_ok, A_bad, b_ok, cones_ok, silent_settings());
        REQUIRE(!rA.has_value());
        CHECK(rA.error().code == SolverErrorCode::BadInputData);
    }

    // NaN and -Inf in b on NonnegativeCone, ZeroCone, and SOC
    for (double bad : {nan, ninf}) {
        for (const ConeSpec& c : {ConeSpec::nonnegative(2), ConeSpec::zero(2), ConeSpec::soc(2)}) {
            std::vector<double> b_bad = {bad, 1.0};
            std::vector<ConeSpec> cones_bad = {c};
            auto rb = DefaultSolver::create(P_ok, q_ok, A_ok, b_bad, cones_bad, silent_settings());
            REQUIRE(!rb.has_value());
            CHECK(rb.error().code == SolverErrorCode::BadInputData);
        }
    }

    // Unsorted CSC rows in P and A
    {
        CscMatrix P_unsorted(2, 2, {0, 2, 2}, {1, 0}, {1.0, 2.0});
        REQUIRE(!P_unsorted.check_format());
        auto rP = DefaultSolver::create(P_unsorted, q_ok, A_ok, b_ok, cones_ok, silent_settings());
        REQUIRE(!rP.has_value());
        CHECK(rP.error().code == SolverErrorCode::BadInputData);

        CscMatrix A_unsorted(2, 2, {0, 2, 2}, {1, 0}, {1.0, 2.0});
        REQUIRE(!A_unsorted.check_format());
        auto rA = DefaultSolver::create(P_ok, q_ok, A_unsorted, b_ok, cones_ok, silent_settings());
        REQUIRE(!rA.has_value());
        CHECK(rA.error().code == SolverErrorCode::BadInputData);
    }

    // Duplicate CSC rows in P and A
    {
        CscMatrix P_dup(2, 2, {0, 2, 2}, {0, 0}, {1.0, 2.0});
        REQUIRE(!P_dup.check_format());
        auto rP = DefaultSolver::create(P_dup, q_ok, A_ok, b_ok, cones_ok, silent_settings());
        REQUIRE(!rP.has_value());
        CHECK(rP.error().code == SolverErrorCode::BadInputData);

        CscMatrix A_dup(2, 2, {0, 2, 2}, {0, 0}, {1.0, 2.0});
        REQUIRE(!A_dup.check_format());
        auto rA = DefaultSolver::create(P_ok, q_ok, A_dup, b_ok, cones_ok, silent_settings());
        REQUIRE(!rA.has_value());
        CHECK(rA.error().code == SolverErrorCode::BadInputData);
    }
}

TEST_CASE("reject invalid settings") {
    const CscMatrix P = CscMatrix::identity(1);
    const std::vector<double> q = {0.0};
    const CscMatrix A = CscMatrix::identity(1);
    const std::vector<double> b = {1.0};
    const std::vector<ConeSpec> cones = {ConeSpec::nonnegative(1)};

    auto check_bad_settings = [&](Settings s) {
        auto v = s.validate();
        REQUIRE(!v.has_value());
        CHECK(v.error().code == SolverErrorCode::SettingsError);

        auto r = DefaultSolver::create(P, q, A, b, cones, s);
        REQUIRE(!r.has_value());
        CHECK(r.error().code == SolverErrorCode::SettingsError);
    };

    {
        Settings s = silent_settings();
        s.min_terminate_step_length = -1e-4;
        check_bad_settings(s);
    }
    {
        Settings s = silent_settings();
        s.linesearch_backtrack_step = 1.0;
        check_bad_settings(s);
        s.linesearch_backtrack_step = 1.2;
        check_bad_settings(s);
        s.linesearch_backtrack_step = 0.0;
        check_bad_settings(s);
    }
    {
        Settings s = silent_settings();
        s.max_step_fraction = 0.0;
        check_bad_settings(s);
        s.max_step_fraction = -0.1;
        check_bad_settings(s);
        s.max_step_fraction = 1.05;
        check_bad_settings(s);
    }
    {
        Settings s = silent_settings();
        s.equilibrate_min_scaling = 0.0;
        check_bad_settings(s);
        s.equilibrate_min_scaling = -1e-4;
        check_bad_settings(s);
    }
    {
        Settings s = silent_settings();
        s.tol_ktratio = 0.0;
        check_bad_settings(s);
        s.tol_ktratio = -1e-6;
        check_bad_settings(s);
    }
    {
        Settings s = silent_settings();
        s.time_limit = 0.0;
        check_bad_settings(s);
        s.time_limit = -1.0;
        check_bad_settings(s);
        s.time_limit = std::numeric_limits<double>::quiet_NaN();
        check_bad_settings(s);
    }
}

TEST_CASE("update_data full vector, error checks, update_settings, and move semantics") {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double pinf = std::numeric_limits<double>::infinity();
    constexpr double ninf = -std::numeric_limits<double>::infinity();

    CscMatrix P(2, 2, {0, 1, 3}, {0, 0, 1}, {4.0, 1.0, 2.0});
    CscMatrix A(2, 2, {0, 1, 2}, {0, 1}, {-1.0, -1.0});
    std::vector<double> q = {1.0, 1.0};
    std::vector<double> b = {0.0, 0.0};
    std::vector<ConeSpec> cones = {ConeSpec::nonnegative(2)};

    auto solver_exp = DefaultSolver::create(P, q, A, b, cones, silent_settings());
    REQUIRE(solver_exp.has_value());
    DefaultSolver solver = std::move(*solver_exp);

    // Reject non-finite values in full and partial update_* methods
    for (double bad : {nan, pinf, ninf}) {
        CHECK(!solver.update_P(std::vector<double>{bad, 1.0, 2.0}).has_value());
        CHECK(!solver.update_q(std::vector<double>{bad, 1.0}).has_value());
        CHECK(!solver.update_A(std::vector<double>{bad, -1.0}).has_value());
        CHECK(!solver.update_b(std::vector<double>{bad, 0.0}).has_value());

        const std::vector<std::size_t> idx0 = {0};
        const std::vector<double> val_bad = {bad};
        CHECK(!solver.update_P(idx0, val_bad).has_value());
        CHECK(!solver.update_q(idx0, val_bad).has_value());
        CHECK(!solver.update_A(idx0, val_bad).has_value());
        CHECK(!solver.update_b(idx0, val_bad).has_value());
    }

    // Reject wrong sizes and OOB indices in partial/full updates
    CHECK(!solver.update_P(std::vector<double>{1.0}).has_value());
    CHECK(!solver.update_q(std::vector<double>{1.0}).has_value());
    CHECK(!solver.update_A(std::vector<double>{1.0}).has_value());
    CHECK(!solver.update_b(std::vector<double>{1.0}).has_value());

    CHECK(!solver.update_P(std::vector<std::size_t>{3}, std::vector<double>{1.0}).has_value());
    CHECK(!solver.update_q(std::vector<std::size_t>{2}, std::vector<double>{1.0}).has_value());
    CHECK(!solver.update_A(std::vector<std::size_t>{2}, std::vector<double>{1.0}).has_value());
    CHECK(!solver.update_b(std::vector<std::size_t>{2}, std::vector<double>{1.0}).has_value());

    CHECK(!solver.update_P(std::vector<std::size_t>{0, 1}, std::vector<double>{1.0}).has_value());
    CHECK(!solver.update_q(std::vector<std::size_t>{0, 1}, std::vector<double>{1.0}).has_value());
    CHECK(!solver.update_A(std::vector<std::size_t>{0, 1}, std::vector<double>{1.0}).has_value());
    CHECK(!solver.update_b(std::vector<std::size_t>{0, 1}, std::vector<double>{1.0}).has_value());

    // Empty spans via update_data are a valid no-op
    REQUIRE(solver.update_data({}, {}, {}, {}).has_value());

    // Full simultaneous update_data(P, q, A, b)
    std::vector<double> P_new_vals = {6.0, -1.0, 4.0};
    std::vector<double> q_new = {-5.0, -3.0};
    std::vector<double> A_new_vals = {-2.0, -1.0};
    std::vector<double> b_new = {-1.0, -0.5};
    REQUIRE(solver.update_data(P_new_vals, q_new, A_new_vals, b_new).has_value());
    solver.solve();

    CscMatrix P_fresh = P;
    P_fresh.nzval = P_new_vals;
    CscMatrix A_fresh = A;
    A_fresh.nzval = A_new_vals;
    auto fresh = DefaultSolver::create(P_fresh, q_new, A_fresh, b_new, cones, silent_settings());
    REQUIRE(fresh.has_value());
    fresh->solve();
    REQUIRE(solver.solution().status == SolverStatus::Solved);
    CHECK(dist(solver.solution().x, fresh->solution().x) <= 1e-7);
    CHECK(std::abs(solver.solution().obj_val - fresh->solution().obj_val) <= 1e-8);

    // update_settings toggling dynamic_regularization_enable and tolerances
    Settings s_mod = solver.settings();
    s_mod.dynamic_regularization_enable = false;
    s_mod.tol_gap_abs = 1e-10;
    s_mod.tol_gap_rel = 1e-10;
    s_mod.tol_feas = 1e-10;
    REQUIRE(solver.update_settings(s_mod).has_value());
    CHECK(!solver.settings().dynamic_regularization_enable);
    CHECK(solver.settings().tol_gap_abs == doctest::Approx(1e-10));
    solver.solve();
    CHECK(solver.solution().status == SolverStatus::Solved);
    CHECK(dist(solver.solution().x, fresh->solution().x) <= 1e-8);

    s_mod.dynamic_regularization_enable = true;
    REQUIRE(solver.update_settings(s_mod).has_value());
    CHECK(solver.settings().dynamic_regularization_enable);

    // DefaultSolver move constructor and move assignment
    DefaultSolver moved_ctor(std::move(solver));
    CHECK(moved_ctor.num_variables() == 2);
    CHECK(moved_ctor.num_constraints() == 2);
    const std::vector<double> q_moved = {-4.0, -2.0};
    REQUIRE(moved_ctor.update_q(q_moved).has_value());
    moved_ctor.solve();
    CHECK(moved_ctor.solution().status == SolverStatus::Solved);
    const std::vector<double> moved_ctor_x = moved_ctor.solution().x;

    auto other_exp = DefaultSolver::create(P, q, A, b, cones, silent_settings());
    REQUIRE(other_exp.has_value());
    DefaultSolver moved_assign = std::move(*other_exp);
    moved_assign = std::move(moved_ctor);
    moved_assign.solve();
    CHECK(moved_assign.solution().status == SolverStatus::Solved);
    CHECK(dist(moved_assign.solution().x, moved_ctor_x) <= 1e-8);
}

TEST_CASE("warm start presolve eliminates all constraints and num_constraints") {
    CscMatrix P = CscMatrix::identity(2);
    std::vector<double> q = {-1.0, 2.0};
    CscMatrix A = CscMatrix::identity(2);
    std::vector<double> b = {1e21, 1e21};
    std::vector<ConeSpec> cones = {ConeSpec::nonnegative(2)};

    Settings ws = silent_settings();
    ws.warm_start_enable = true;
    auto solver = DefaultSolver::create(P, q, A, b, cones, ws);
    REQUIRE(solver.has_value());
    // num_constraints() must match user b.size() even when mreduced == 0.
    CHECK(solver->num_constraints() == 2);
    CHECK(!solver->is_data_update_allowed());

    // Explicit full warm start (x, s, z) when all constraints are presolved out.
    REQUIRE(solver
                ->set_warm_start(std::vector<double>{0.5, -1.5}, std::vector<double>{1e20, 1e20},
                                 std::vector<double>{0.0, 0.0})
                .has_value());
    CHECK(solver->has_warm_start());
    solver->solve();

    const Solution& sol = solver->solution();
    CHECK(sol.status == SolverStatus::Solved);
    CHECK(dist(sol.x, {1.0, -2.0}) <= 1e-8);
    CHECK(std::abs(sol.obj_val - (-2.5)) <= 1e-8);
    REQUIRE(sol.s.size() == 2);
    REQUIRE(sol.z.size() == 2);
    CHECK(sol.s[0] == doctest::Approx(1e20));
    CHECK(sol.s[1] == doctest::Approx(1e20));
    CHECK(sol.z[0] == doctest::Approx(0.0));
    CHECK(sol.z[1] == doctest::Approx(0.0));

    // Primal-only warm start with mreduced == 0 also succeeds.
    solver->clear_warm_start();
    REQUIRE(solver->set_warm_start(std::vector<double>{0.8, -1.8}).has_value());
    solver->solve();
    CHECK(solver->solution().status == SolverStatus::Solved);
    CHECK(dist(solver->solution().x, {1.0, -2.0}) <= 1e-8);

    // Partial presolve also reports user b.size() for num_constraints().
    std::vector<double> b_partial = {10.0, 1e21};
    auto partial_solver = DefaultSolver::create(P, q, A, b_partial, cones, ws);
    REQUIRE(partial_solver.has_value());
    CHECK(partial_solver->num_constraints() == 2);
}

TEST_CASE("warm start multi-step update_data and set_warm_start trace") {
    CscMatrix P(2, 2, {0, 1, 3}, {0, 0, 1}, {4.0, 1.0, 2.0});
    const CscMatrix A_base(3, 2, {0, 2, 4}, {0, 1, 0, 2}, {1.0, 1.0, 1.0, 1.0});
    CscMatrix A = hstack_neg_identity_vcat(A_base);
    std::vector<double> q = {1.0, 1.0};
    std::vector<double> b = {-1.0, 0.0, 0.0, 1.0, 0.7, 0.7};
    std::vector<ConeSpec> cones = {ConeSpec::nonnegative(6)};

    // Obtain an initial point via a cold solve.
    auto init_solver = DefaultSolver::create(P, q, A, b, cones, silent_settings());
    REQUIRE(init_solver.has_value());
    init_solver->solve();
    REQUIRE(init_solver->solution().status == SolverStatus::Solved);
    const Solution init_sol = init_solver->solution();

    Settings ws = silent_settings();
    ws.warm_start_enable = true;
    ws.collect_iteration_trace = true;
    auto solver = DefaultSolver::create(P, q, A, b, cones, ws);
    REQUIRE(solver.has_value());
    REQUIRE(solver->set_warm_start(init_sol.x, init_sol.s, init_sol.z).has_value());

    // Multi-step trace across successive update_data calls.
    for (int step = 0; step < 3; ++step) {
        const double delta = 1e-3 * static_cast<double>(step + 1);
        std::vector<double> P_step = {4.0 + delta, 1.0, 2.0 + delta};
        std::vector<double> q_step = {1.0 + delta, 1.0 - delta};
        std::vector<double> A_step = A.nzval;
        A_step[0] -= delta;
        std::vector<double> b_step = {-1.0 - delta, 0.0, 0.0, 1.0 + delta, 0.7, 0.7};

        REQUIRE(solver->update_data(P_step, q_step, A_step, b_step).has_value());
        solver->solve();
        REQUIRE(solver->solution().status == SolverStatus::Solved);
        CHECK(solver->has_warm_start());

        const Info& info = solver->info();
        REQUIRE(!info.trace.empty());
        CHECK(info.trace.front().iter == 0);
        CHECK(info.trace.back().iter == info.iterations);
        CHECK(info.trace.size() >= info.iterations);

        CscMatrix P_fresh = P;
        P_fresh.nzval = P_step;
        CscMatrix A_fresh = A;
        A_fresh.nzval = A_step;
        auto fresh =
            DefaultSolver::create(P_fresh, q_step, A_fresh, b_step, cones, silent_settings());
        REQUIRE(fresh.has_value());
        fresh->solve();
        REQUIRE(fresh->solution().status == SolverStatus::Solved);

        CHECK(dist(solver->solution().x, fresh->solution().x) <= 1e-7);
        CHECK(std::abs(solver->solution().obj_val - fresh->solution().obj_val) <= 1e-7);
        CHECK(solver->solution().iterations <= fresh->solution().iterations);
    }
}
