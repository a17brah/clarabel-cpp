#include <doctest.h>

#include <atomic>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "algebra/dense.hpp"
#include "algebra/scalar.hpp"
#include "algebra/vecops.hpp"
#include "clarabel/parallel/thread_pool.hpp"
#include "core/cones.hpp"
#include "test_helpers.hpp"

using namespace clarabel;
using namespace testutil;

TEST_CASE("thread pool parallel_for and deterministic reductions") {
    ThreadPool pool(4);
    CHECK(pool.size() == 4);
    std::vector<int> hits(1000, 0);
    pool.parallel_for(1000, 37, [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) hits[i] += 1;
    });
    for (int h : hits) CHECK(h == 1);

    std::vector<double> x(100000);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.001 * static_cast<double>(i));
    const double serial = psum(x, nullptr);
    const double parallel = psum(x, &pool);
    CHECK(parallel == serial);
    const double serial_dot = pdot(x, x, nullptr);
    const double parallel_dot = pdot(x, x, &pool);
    CHECK(parallel_dot == serial_dot);

    // Many small jobs to exercise spin/sleep/wake transitions.
    double acc = 0.0;
    for (int rep = 0; rep < 200; ++rep) {
        std::vector<double> partials(8, 0.0);
        pool.parallel_for(8, 1, [&](std::size_t b, std::size_t e) {
            double s = 0.0;
            for (std::size_t i = b; i < e; ++i) s += static_cast<double>(i + rep);
            partials[b] = s;
        });
        for (double v : partials) acc += v;
    }
    CHECK(acc > 0.0);

    // Nested parallel_for must fall back to serial instead of deadlocking.
    std::vector<int> outer(8, 0);
    std::vector<std::atomic<int>> inner(8);
    for (auto& v : inner) v.store(0);
    pool.parallel_for(8, 1, [&](std::size_t b, std::size_t e) {
        pool.parallel_for(8, 1, [&](std::size_t ib, std::size_t ie) {
            for (std::size_t i = ib; i < ie; ++i) inner[i].fetch_add(1);
        });
        for (std::size_t i = b; i < e; ++i) outer[i] += 1;
    });
    for (int i = 0; i < 8; ++i) {
        CHECK(outer[i] == 1);
        CHECK(inner[i].load() == 8);
    }
}

TEST_CASE("parallel cone operations yield deterministic results") {
    // 300 independent exponential cones. The constraint for block j is
    // s_j = (x_j - 2, 1, 1) in K_exp, i.e. exp(x_j - 2) <= 1, so x_j <= 2.
    // With q_j = -4 the optimum is x_j = 2 and the objective is -1800.
    // The total cone work weight is large enough to trigger the thread pool.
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

    Settings serial_settings = silent_settings();
    serial_settings.max_threads = 1;
    Settings parallel_settings = silent_settings();
    parallel_settings.max_threads = 4;

    auto s1 = DefaultSolver::create(P, q, A, b, cones, serial_settings);
    auto s2 = DefaultSolver::create(P, q, A, b, cones, parallel_settings);
    REQUIRE(s1.has_value());
    REQUIRE(s2.has_value());
    s1->solve();
    s2->solve();
    REQUIRE(s1->solution().status == SolverStatus::Solved);
    REQUIRE(s2->solution().status == SolverStatus::Solved);
    CHECK(s1->info().iterations == s2->info().iterations);
    CHECK(std::abs(s1->solution().obj_val - s2->solution().obj_val) <= 1e-12);
    CHECK(std::abs(s1->solution().obj_val - (-1800.0)) <= 1e-5);
    CHECK(dist(s1->solution().x, s2->solution().x) <= 1e-12);
    for (double xj : s1->solution().x) CHECK(std::abs(xj - 2.0) <= 1e-4);
}

TEST_CASE("thread pool zero one size n=0 grain=0 and dynamic dispatch") {
    ThreadPool pool0(0);
    CHECK(pool0.size() == 1);
    ThreadPool pool1(1);
    CHECK(pool1.size() == 1);
    ThreadPool pool4(4);
    CHECK(pool4.size() == 4);

    for (ThreadPool* pool : {&pool0, &pool1, &pool4}) {
        // n = 0 must not invoke callback.
        std::atomic<int> calls{0};
        pool->parallel_for(0, 4, [&](std::size_t, std::size_t) { calls.fetch_add(1); });
        pool->parallel_for_dynamic(0, 4, [&](std::size_t, std::size_t) { calls.fetch_add(1); });
        CHECK(calls.load() == 0);

        // grain = 0 clamps to 1 and covers [0, n) exactly once.
        std::vector<int> hits_static(37, 0), hits_dyn(37, 0);
        pool->parallel_for(37, 0, [&](std::size_t b, std::size_t e) {
            CHECK(e - b == 1);
            for (std::size_t i = b; i < e; ++i) hits_static[i] += 1;
        });
        pool->parallel_for_dynamic(37, 0, [&](std::size_t b, std::size_t e) {
            CHECK(e - b == 1);
            for (std::size_t i = b; i < e; ++i) hits_dyn[i] += 1;
        });
        for (int h : hits_static) CHECK(h == 1);
        for (int h : hits_dyn) CHECK(h == 1);
    }

    // parallel_for_dynamic with heterogeneous chunk work.
    std::vector<double> out(500, 0.0);
    pool4.parallel_for_dynamic(500, 7, [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) {
            double acc = 0.0;
            const std::size_t reps = (i % 13) + 1;
            for (std::size_t r = 0; r < reps; ++r) acc += static_cast<double>(i + r);
            out[i] = acc;
        }
    });
    for (std::size_t i = 0; i < 500; ++i) {
        double expected = 0.0;
        const std::size_t reps = (i % 13) + 1;
        for (std::size_t r = 0; r < reps; ++r) expected += static_cast<double>(i + r);
        CHECK(out[i] == doctest::Approx(expected));
    }
}

TEST_CASE("thread pool exception propagation reuse and nested dynamic fallback") {
    ThreadPool pool(4);

    // Exception from worker/caller in parallel_for is rethrown and pool remains usable.
    CHECK_THROWS_AS(pool.parallel_for(64, 4,
                                      [](std::size_t b, std::size_t e) {
                                          if (b <= 24 && 24 < e) {
                                              throw std::runtime_error("boom static");
                                          }
                                      }),
                    std::runtime_error);

    std::vector<int> after_static(128, 0);
    pool.parallel_for(128, 8, [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) after_static[i] += 1;
    });
    for (int h : after_static) CHECK(h == 1);

    // Exception in parallel_for_dynamic is rethrown and pool remains usable.
    CHECK_THROWS_AS(pool.parallel_for_dynamic(64, 4,
                                              [](std::size_t b, std::size_t e) {
                                                  if (b <= 40 && 40 < e) {
                                                      throw std::runtime_error("boom dynamic");
                                                  }
                                              }),
                    std::runtime_error);

    std::vector<int> after_dyn(128, 0);
    pool.parallel_for_dynamic(128, 8, [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) after_dyn[i] += 1;
    });
    for (int h : after_dyn) CHECK(h == 1);

    // Nested parallel_for_dynamic inside parallel_for_dynamic falls back to serial.
    std::vector<int> outer(8, 0);
    std::vector<std::atomic<int>> inner(8);
    for (auto& v : inner) v.store(0);
    pool.parallel_for_dynamic(8, 1, [&](std::size_t b, std::size_t e) {
        pool.parallel_for_dynamic(8, 1, [&](std::size_t ib, std::size_t ie) {
            for (std::size_t i = ib; i < ie; ++i) inner[i].fetch_add(1);
        });
        for (std::size_t i = b; i < e; ++i) outer[i] += 1;
    });
    for (int i = 0; i < 8; ++i) {
        CHECK(outer[i] == 1);
        CHECK(inner[i].load() == 8);
    }
}

TEST_CASE("parallel nonnegative cone dim >= 40000 parity") {
    const std::size_t n = 45000;

    // Direct chunked NonnegativeCone parity between ThreadPool(1) and ThreadPool(4).
    {
        ThreadPool pool1(1), pool4(4);
        NonnegativeCone c1(n), c4(n);
        c1.set_thread_pool(&pool1);
        c4.set_thread_pool(&pool4);

        std::vector<double> s(n), z(n), dz(n), ds(n);
        for (std::size_t i = 0; i < n; ++i) {
            s[i] = 1.0 + 0.1 * static_cast<double>(i % 17);
            z[i] = 2.0 + 0.05 * static_cast<double>(i % 13);
            dz[i] = -0.25 * static_cast<double>((i % 5) + 1);
            ds[i] = -0.15 * static_cast<double>((i % 7) + 1);
        }
        REQUIRE(c1.update_scaling(s, z, 1.0, ScalingStrategy::PrimalDual));
        REQUIRE(c4.update_scaling(s, z, 1.0, ScalingStrategy::PrimalDual));

        std::vector<double> hs1(n), hs4(n), y1(n), y4(n), work(n);
        c1.get_Hs(hs1);
        c4.get_Hs(hs4);
        c1.mul_Hs(y1, dz, work);
        c4.mul_Hs(y4, dz, work);
        for (std::size_t i = 0; i < n; ++i) {
            CHECK(hs1[i] == hs4[i]);
            CHECK(y1[i] == y4[i]);
        }

        double az1 = 1.0, as1 = 1.0, az4 = 1.0, as4 = 1.0;
        Settings settings;
        c1.step_length(dz, ds, z, s, settings, 1.0, az1, as1);
        c4.step_length(dz, ds, z, s, settings, 1.0, az4, as4);
        CHECK(az1 == az4);
        CHECK(as1 == as4);
        CHECK(c1.compute_barrier(z, s, dz, ds, 0.1) == c4.compute_barrier(z, s, dz, ds, 0.1));
    }

    // End-to-end DefaultSolver parity on QP with NonnegativeCone(45000):
    // min 0.5 ||x||^2 s.t. x >= 1  =>  x_i = 1, obj = 22500.
    CscMatrix P = CscMatrix::identity(n);
    std::vector<double> q(n, 0.0);
    CscMatrix A = CscMatrix::identity(n);
    A.negate();
    std::vector<double> b(n, -1.0);
    std::vector<ConeSpec> cones = {ConeSpec::nonnegative(n)};

    Settings s_serial = silent_settings();
    s_serial.max_threads = 1;
    Settings s_par = silent_settings();
    s_par.max_threads = 4;

    auto sol1 = DefaultSolver::create(P, q, A, b, cones, s_serial);
    auto sol4 = DefaultSolver::create(P, q, A, b, cones, s_par);
    REQUIRE(sol1.has_value());
    REQUIRE(sol4.has_value());
    sol1->solve();
    sol4->solve();
    REQUIRE(sol1->solution().status == SolverStatus::Solved);
    REQUIRE(sol4->solution().status == SolverStatus::Solved);
    CHECK(sol1->info().iterations == sol4->info().iterations);
    CHECK(std::abs(sol1->solution().obj_val - sol4->solution().obj_val) <= 1e-12);
    CHECK(dist(sol1->solution().x, sol4->solution().x) <= 1e-12);
    CHECK(sol1->solution().obj_val == doctest::Approx(22500.0).epsilon(1e-6));
}

TEST_CASE("parallel 16 x psd triangle cone(8) parity") {
    // 16 independent 8x8 PSD cones (svec dim = 36 each, total m = 576, work_weight = 81920 >=
    // 50000). For block k in 0..15:
    //   s_k = (k + 1) * I_8 - x_k * I_8 in S_+^8   <=>  x_k <= k + 1
    //   min sum_k (0.5 * x_k^2 - 20 * x_k)
    // Exact optimum: x_k = k + 1, obj = sum_{k=1}^{16} (0.5*k^2 - 20*k) = 748 - 2720 = -1972.
    const std::size_t nblocks = 16;
    const std::size_t pdim = 8;
    const std::size_t bm = dense::triangular_number(pdim);  // 36
    const std::size_t m = nblocks * bm;

    CscMatrix P = CscMatrix::identity(nblocks);
    std::vector<double> q(nblocks, -20.0);
    std::vector<Triplet> trips;
    trips.reserve(nblocks * pdim);
    std::vector<double> b(m, 0.0);
    for (std::size_t k = 0; k < nblocks; ++k) {
        const std::size_t row_off = k * bm;
        const double rhs_diag = static_cast<double>(k + 1);
        for (std::size_t d = 0; d < pdim; ++d) {
            const std::size_t r = row_off + dense::triangular_index(d);
            trips.push_back({r, k, 1.0});
            b[r] = rhs_diag;
        }
    }
    CscMatrix A = CscMatrix::from_triplets(m, nblocks, trips);
    std::vector<ConeSpec> cones(nblocks, ConeSpec::psd(pdim));

    Settings s_serial = silent_settings();
    s_serial.max_threads = 1;
    Settings s_par = silent_settings();
    s_par.max_threads = 4;

    auto sol1 = DefaultSolver::create(P, q, A, b, cones, s_serial);
    auto sol4 = DefaultSolver::create(P, q, A, b, cones, s_par);
    REQUIRE(sol1.has_value());
    REQUIRE(sol4.has_value());
    sol1->solve();
    sol4->solve();
    REQUIRE(sol1->solution().status == SolverStatus::Solved);
    REQUIRE(sol4->solution().status == SolverStatus::Solved);
    CHECK(sol1->info().iterations == sol4->info().iterations);
    CHECK(std::abs(sol1->solution().obj_val - sol4->solution().obj_val) <= 1e-12);
    CHECK(dist(sol1->solution().x, sol4->solution().x) <= 1e-12);
    CHECK(sol1->solution().obj_val == doctest::Approx(-1972.0).epsilon(1e-6));
    for (std::size_t k = 0; k < nblocks; ++k) {
        CHECK(sol1->solution().x[k] == doctest::Approx(static_cast<double>(k + 1)).epsilon(1e-5));
    }
}

TEST_CASE("thread pool alternating partial and full chunk dispatches") {
    ThreadPool pool(4);
    std::vector<int> counts(16, 0);
    for (int iter = 0; iter < 500; ++iter) {
        // 2 chunks (< pool.size()) followed immediately by 16 chunks (> pool.size()).
        std::fill(counts.begin(), counts.end(), 0);
        pool.parallel_for(2, 1, [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i) counts[i] += 1;
        });
        for (std::size_t i = 0; i < 2; ++i) CHECK(counts[i] == 1);
        for (std::size_t i = 2; i < counts.size(); ++i) CHECK(counts[i] == 0);

        std::fill(counts.begin(), counts.end(), 0);
        pool.parallel_for(counts.size(), 1, [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i) counts[i] += 1;
        });
        for (int c : counts) CHECK(c == 1);
    }
}
