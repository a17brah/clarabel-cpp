#include <cmath>
#include <cstdio>
#include <vector>

#include <clarabel/clarabel.hpp>

using namespace clarabel;

int main() {
    // Solve the SOCP
    //   min 0.1 x0 - 2 x1 + x2 + 1/2 x' P x
    //   s.t. [2I; -2I; I] x + s = b, s in R_+^3 x R_+^3 x SOC(3)
    // Symmetric positive semidefinite P (upper triangle supplied).
    CscMatrix P(3, 3, {0, 1, 3, 6}, {0, 0, 1, 0, 1, 2},
                {1.4652521089139698, 0.6137176286085666, 2.219109946678485, -1.1527861771130112,
                 -1.4400420548730628, 1.6014483534926371});
    std::vector<double> q = {0.1, -2.0, 1.0};

    CscMatrix I = CscMatrix::identity(3);
    CscMatrix negI = I;
    negI.negate();
    CscMatrix twoI = I;
    twoI.scale(2.0);
    CscMatrix negtwoI = negI;
    negtwoI.scale(2.0);
    CscMatrix full = CscMatrix::vcat(CscMatrix::vcat(twoI, negtwoI), I);
    // full = [2I; -2I; I]

    std::vector<double> b = {1, 1, 1, 1, 1, 1, 0, 0, 0};
    std::vector<ConeSpec> cones = {ConeSpec::nonnegative(3), ConeSpec::nonnegative(3),
                                   ConeSpec::soc(3)};

    auto solver = DefaultSolver::create(P, q, full, b, cones);
    if (!solver) {
        std::printf("Solver creation failed: %s\n", solver.error().message.c_str());
        return 1;
    }
    solver->solve();
    const Solution& sol = solver->solution();
    std::printf("status: %s\n", status_name(sol.status));
    std::printf("x = [%.6f, %.6f, %.6f]\n", sol.x[0], sol.x[1], sol.x[2]);
    std::printf("obj = %.8f (dual %.8f)\n", sol.obj_val, sol.obj_val_dual);
    std::printf("iterations = %u, solve time = %.6f s\n", sol.iterations, sol.solve_time);
    return 0;
}
