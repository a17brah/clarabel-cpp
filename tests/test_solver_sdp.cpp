#include <doctest.h>

#include <cmath>
#include <vector>

#include "test_helpers.hpp"

using namespace clarabel;
using namespace testutil;

namespace {

struct SDPData {
    CscMatrix P, A;
    std::vector<double> c, b;
    std::vector<ConeSpec> cones;
};

SDPData basic_sdp_data() {
    SDPData d;
    d.P = CscMatrix::identity(6);
    d.A = CscMatrix::identity(6);
    d.c = std::vector<double>(6, 0.0);
    d.b = {-3.0, 1.0, 4.0, 1.0, 2.0, 5.0};
    d.cones = {ConeSpec::psd(3)};
    return d;
}

std::vector<double> basic_sdp_solution() {
    return {-3.0729833267361095, 0.3696004167288786,    -0.022226685581313674,
            0.31441213129613066, -0.026739700851545107, -0.016084530571308823};
}

}  // namespace

TEST_CASE("sdp feasible") {
    SDPData d = basic_sdp_data();
    auto solver = DefaultSolver::create(d.P, d.c, d.A, d.b, d.cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const Solution& sol = solver->solution();
    CHECK(solver->info().status == SolverStatus::Solved);
    const std::vector<double> refsol = basic_sdp_solution();
    CHECK(dist(sol.x, refsol) <= 1e-6);
    CHECK(std::abs(sol.obj_val - 4.840076866013861) <= 1e-6);
}

TEST_CASE("sdp empty cone") {
    SDPData d = basic_sdp_data();
    d.cones.push_back(ConeSpec::psd(0));
    auto solver = DefaultSolver::create(d.P, d.c, d.A, d.b, d.cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const Solution& sol = solver->solution();
    CHECK(sol.status == SolverStatus::Solved);
    const std::vector<double> refsol = basic_sdp_solution();
    CHECK(dist(sol.x, refsol) <= 1e-6);
    CHECK(std::abs(sol.obj_val - 4.840076866013861) <= 1e-6);
}

TEST_CASE("sdp primal infeasible") {
    SDPData d = basic_sdp_data();
    CscMatrix A2 = d.A;
    A2.negate();
    d.A = CscMatrix::vcat(d.A, A2);
    d.b.insert(d.b.end(), 6, 0.0);
    d.cones.push_back(d.cones[0]);
    auto solver = DefaultSolver::create(d.P, d.c, d.A, d.b, d.cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    CHECK(solver->solution().status == SolverStatus::PrimalInfeasible);
}

TEST_CASE("sdp dual infeasible") {
    CscMatrix P = CscMatrix::zeros(6, 6);
    CscMatrix A = CscMatrix::identity(6);
    A.negate();
    std::vector<double> c = {-1.0, 0.0, -1.0, 0.0, 0.0, -1.0};
    std::vector<double> b(6, 0.0);
    std::vector<ConeSpec> cones = {ConeSpec::psd(3)};
    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();
    const Solution& sol = solver->solution();
    CHECK(sol.status == SolverStatus::DualInfeasible);
    CHECK(std::isnan(sol.obj_val));
    CHECK(std::isnan(sol.obj_val_dual));
}

TEST_CASE("sdp multi psd blocks") {
    // PSD(3) (dim 6) + PSD(4) (dim 10) projection problem.
    const double s2 = std::sqrt(2.0);
    CscMatrix P = CscMatrix::identity(16);
    CscMatrix A = CscMatrix::identity(16);
    std::vector<double> c(16, 0.0);

    std::vector<double> b = {-3.0, 1.0, 4.0, 1.0, 2.0, 5.0, 0.0, s2,
                             0.0,  0.0, 0.0, 1.0, 0.0, 0.0, s2,  1.0};
    std::vector<ConeSpec> cones = {ConeSpec::psd(3), ConeSpec::psd(4)};

    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    CHECK(solver->num_variables() == 16);
    CHECK(solver->num_constraints() == 16);
    solver->solve();

    const Solution& sol = solver->solution();
    CHECK(sol.status == SolverStatus::Solved);

    std::vector<double> refsol = basic_sdp_solution();
    const std::vector<double> block2_ref = {-0.5, 0.5 * s2, -0.5, 0.0, 0.0,
                                            0.0,  0.0,      0.0,  0.0, 0.0};
    refsol.insert(refsol.end(), block2_ref.begin(), block2_ref.end());

    // Block 2 contains a boundary eigenvalue at 0, so x has O(sqrt(mu)) ~ 1e-4 centrality offset
    // at default 1e-8 objective/gap tolerances.
    CHECK(dist(sol.x, refsol) <= 5e-4);
    const double refobj = 4.840076866013861 + 0.5;
    CHECK(std::abs(sol.obj_val - refobj) <= 1e-6);
    CHECK(std::abs(sol.obj_val_dual - refobj) <= 1e-6);
}

TEST_CASE("sdp psd6 feasible conic") {
    // Minimize t s.t. t * I_6 - (1 * 1^T + I_6) >= 0.
    // Eigenvalues of (1 * 1^T + I_6) are {7, 1, 1, 1, 1, 1}, so optimal t = 7.
    constexpr std::size_t kMatDim = 6;
    constexpr std::size_t kSvecDim = ConeSpec::triangular_number(kMatDim);  // 21
    const double s2 = std::sqrt(2.0);

    CscMatrix P = CscMatrix::zeros(1, 1);
    std::vector<double> c = {1.0};

    std::vector<Triplet> triplets;
    std::vector<double> b(kSvecDim, -s2);
    for (std::size_t col = 0; col < kMatDim; ++col) {
        const std::size_t diag_idx = ConeSpec::triangular_number(col) + col;
        triplets.push_back({diag_idx, 0, -1.0});
        b[diag_idx] = -2.0;
    }
    CscMatrix A = CscMatrix::from_triplets(kSvecDim, 1, triplets);
    std::vector<ConeSpec> cones = {ConeSpec::psd(kMatDim)};

    auto solver = DefaultSolver::create(P, c, A, b, cones, silent_settings());
    REQUIRE(solver.has_value());
    solver->solve();

    const Solution& sol = solver->solution();
    CHECK(sol.status == SolverStatus::Solved);
    REQUIRE(sol.x.size() == 1);
    CHECK(std::abs(sol.x[0] - 7.0) <= 1e-6);
    CHECK(std::abs(sol.obj_val - 7.0) <= 1e-6);
    CHECK(std::abs(sol.obj_val_dual - 7.0) <= 1e-6);
}
