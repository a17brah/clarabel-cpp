#include <algorithm>
#include <chrono>
#include <utility>

#include "algebra/vecops.hpp"
#include "solver/internal.hpp"

namespace clarabel {

std::expected<ProblemData, SolverError> ProblemData::create(
    const CscMatrix& P, std::span<const double> q, const CscMatrix& A, std::span<const double> b,
    std::span<const ConeSpec> cone_specs, const Settings& settings, Timings* timings) {
    const auto t0 = std::chrono::steady_clock::now();
    const double infbound = 1e20;

    std::vector<ConeSpec> cones = collapse_cones(cone_specs);

    std::optional<CscMatrix> P_new;
    if (!P.is_triu()) P_new = P.to_triu();

    std::optional<Presolver> presolver;
    if (settings.presolve_enable) {
        presolver = Presolver::make(b, cones, infbound);
    }

    std::optional<CscMatrix> A_new;
    std::optional<std::vector<double>> b_new;
    std::optional<std::vector<ConeSpec>> cones_new;
    if (presolver.has_value()) {
        A_new = presolver->reduce_A(A);
        b_new = presolver->reduce_b(b);
        cones_new = presolver->reduce_cones(cones);
    }

    CscMatrix P2 = P_new.has_value() ? std::move(*P_new) : CscMatrix(P);
    std::vector<double> q2(q.begin(), q.end());
    CscMatrix A2 = A_new.has_value() ? std::move(*A_new) : CscMatrix(A);
    std::vector<double> b2 =
        b_new.has_value() ? std::move(*b_new) : std::vector<double>(b.begin(), b.end());
    std::vector<ConeSpec> cones2 = cones_new.has_value() ? std::move(*cones_new) : cones;

    // Cap entries of b at the infinity bound.
    for (double& v : b2) v = std::min(v, infbound);

    const std::size_t m = A2.nrows;
    const std::size_t n = A2.ncols;

    std::size_t dropped_zeros = 0;
    if (settings.input_sparse_dropzeros) {
        dropped_zeros += P2.dropzeros();
        dropped_zeros += A2.dropzeros();
    }

    ProblemData data;
    data.P = std::move(P2);
    data.q = std::move(q2);
    data.A = std::move(A2);
    data.b = std::move(b2);
    data.cones = std::move(cones2);
    data.n = n;
    data.m = m;
    data.equilibration = EquilibrationData(n, m);
    data.normq = simd::norm_inf(std::span<const double>(data.q.data(), data.q.size()));
    data.normb = simd::norm_inf(std::span<const double>(data.b.data(), data.b.size()));
    data.presolver = std::move(presolver);
    data.dropped_zeros = dropped_zeros;
    data.infbound = infbound;

    if (timings != nullptr) {
        const auto t1 = std::chrono::steady_clock::now();
        timings->presolve += std::chrono::duration<double>(t1 - t0).count();
    }
    return data;
}

}  // namespace clarabel
