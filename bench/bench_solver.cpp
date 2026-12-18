#define ANKERL_NANOBENCH_IMPLEMENT
#include <nanobench.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

#include <clarabel/clarabel.hpp>

using namespace clarabel;

void bench_vector_kernels();

namespace {

struct Stats {
    double min_ms = 0.0;
    double median_ms = 0.0;
    double mean_ms = 0.0;
};

template <class F>
Stats time_repeated(F&& f, int reps, int warmup = 3) {
    for (int i = 0; i < warmup; ++i) f();
    std::vector<double> times(static_cast<std::size_t>(reps));
    for (int i = 0; i < reps; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        f();
        const auto t1 = std::chrono::steady_clock::now();
        times[static_cast<std::size_t>(i)] =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    double sum = 0.0;
    for (double t : times) sum += t;
    std::sort(times.begin(), times.end());
    Stats s;
    s.min_ms = times.front();
    s.median_ms = times[times.size() / 2];
    s.mean_ms = sum / static_cast<double>(reps);
    return s;
}

void bench_qp_incl_setup() {
    const std::size_t n = 200;
    const std::size_t m = 400;
    std::vector<Triplet> p_trips;
    for (std::size_t i = 0; i < n; ++i) {
        p_trips.push_back({i, i, 2.0});
        if (i + 1 < n) p_trips.push_back({i, i + 1, -0.25});
    }
    CscMatrix P = CscMatrix::from_triplets(n, n, p_trips);
    std::vector<double> q(n);
    for (std::size_t i = 0; i < n; ++i) q[i] = std::cos(static_cast<double>(i) * 0.1);
    std::vector<Triplet> a_trips;
    std::vector<double> b(m, 1.0);
    for (std::size_t i = 0; i < n; ++i) {
        a_trips.push_back({i, i, 1.0});
        a_trips.push_back({n + i, i, -1.0});
    }
    for (std::size_t i = n; i < m; ++i) {
        a_trips.push_back({i, i - n, 0.5});
        if (i - n + 1 < n) a_trips.push_back({i, i - n + 1, 0.5});
        b[i] = 0.5;
    }
    CscMatrix A = CscMatrix::from_triplets(m, n, a_trips);
    std::vector<ConeSpec> cones = {ConeSpec::nonnegative(m)};
    Settings settings;
    settings.verbose = false;

    unsigned iter = 0;
    double obj = 0.0;
    const Stats st = time_repeated(
        [&] {
            auto s = DefaultSolver::create(P, q, A, b, cones, settings);
            if (!s) {
                std::printf("QP incl setup FAILED: %s\n", s.error().message.c_str());
                return;
            }
            s->solve();
            iter = s->info().iterations;
            obj = s->solution().obj_val;
        },
        50);
    std::printf(
        "QP chain n=200 m=400 (incl. setup): min=%.4f ms median=%.4f ms mean=%.4f ms "
        "iter=%u obj=%.6f\n",
        st.min_ms, st.median_ms, st.mean_ms, iter, obj);

    auto qp_solver = DefaultSolver::create(P, q, A, b, cones, settings);
    if (!qp_solver) {
        std::printf("QP reused FAILED: %s\n", qp_solver.error().message.c_str());
        return;
    }
    qp_solver->solve();
    const Stats st2 = time_repeated([&] { qp_solver->solve(); }, 30, 3);
    std::printf(
        "QP chain n=200 m=400 (reused solver): min=%.4f ms median=%.4f ms mean=%.4f ms "
        "iter=%u obj=%.6f\n",
        st2.min_ms, st2.median_ms, st2.mean_ms, qp_solver->info().iterations,
        qp_solver->solution().obj_val);
}

void bench_persistent(const char* name, const CscMatrix& P, const std::vector<double>& q,
                      const CscMatrix& A, const std::vector<double>& b,
                      const std::vector<ConeSpec>& cones, unsigned nthreads, int reps) {
    Settings settings;
    settings.verbose = false;
    settings.max_threads = nthreads;
    auto solver = DefaultSolver::create(P, q, A, b, cones, settings);
    if (!solver) {
        std::printf("%-40s FAILED: %s\n", name, solver.error().message.c_str());
        return;
    }
    solver->solve();
    const Stats st = time_repeated([&] { solver->solve(); }, reps, 3);
    std::printf("%-40s min=%.4f ms median=%.4f ms mean=%.4f ms iter=%u obj=%.4f\n", name, st.min_ms,
                st.median_ms, st.mean_ms, solver->info().iterations, solver->solution().obj_val);
}

void bench_many_socs() {
    const std::size_t k = 200;
    const std::size_t dim = 64;
    std::vector<Triplet> trips;
    std::vector<double> b(dim * k, 0.0);
    for (std::size_t j = 0; j < k; ++j) {
        trips.push_back({dim * j, j, -1.0});
        b[dim * j + 1] = 0.5;
        b[dim * j + 2] = 0.1;
    }
    CscMatrix A = CscMatrix::from_triplets(dim * k, k, trips);
    CscMatrix P = CscMatrix::identity(k);
    std::vector<double> q(k, -2.0);
    std::vector<ConeSpec> cones(k, ConeSpec::soc(dim));
    bench_persistent("200 SOC(64) cones (serial)", P, q, A, b, cones, 1, 30);
}

void bench_many_psd() {
    const std::size_t k = 16;
    const std::size_t dim = 10;
    const std::size_t blk = dim * (dim + 1) / 2;
    std::vector<Triplet> trips;
    std::vector<double> b(blk * k, 0.0);
    for (std::size_t j = 0; j < k; ++j) {
        trips.push_back({blk * j, j, -1.0});
        for (std::size_t d = 0; d < dim; ++d) {
            b[blk * j + d * (d + 3) / 2] = 1.0;
        }
        b[blk * j] = 0.0;
    }
    CscMatrix A = CscMatrix::from_triplets(blk * k, k, trips);
    CscMatrix P = CscMatrix::identity(k);
    std::vector<double> q(k, -2.0);
    std::vector<ConeSpec> cones(k, ConeSpec::psd(dim));
    bench_persistent("16 PSD(10) cones (1 thread)", P, q, A, b, cones, 1, 30);
    bench_persistent("16 PSD(10) cones (4 threads)", P, q, A, b, cones, 4, 30);
}

void bench_many_exp() {
    const std::size_t k = 300;
    std::vector<Triplet> trips;
    std::vector<double> b(3 * k, 0.0);
    for (std::size_t j = 0; j < k; ++j) {
        trips.push_back({3 * j, j, -1.0});
        b[3 * j] = -2.0;
        b[3 * j + 1] = 1.0;
        b[3 * j + 2] = 1.0;
    }
    CscMatrix A = CscMatrix::from_triplets(3 * k, k, trips);
    CscMatrix P = CscMatrix::identity(k);
    std::vector<double> q(k, -4.0);
    std::vector<ConeSpec> cones(k, ConeSpec::exponential());
    bench_persistent("300 exp cones (1 thread)", P, q, A, b, cones, 1, 60);
    bench_persistent("300 exp cones (4 threads)", P, q, A, b, cones, 4, 60);
}

}  // namespace

int main() {
    bench_vector_kernels();
    bench_qp_incl_setup();
    bench_many_socs();
    bench_many_psd();
    bench_many_exp();
    return 0;
}
