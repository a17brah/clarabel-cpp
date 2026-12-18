# ClarabelCpp

A zero-dependency C++23 port of [Clarabel.rs](https://github.com/oxfordcontrol/Clarabel.rs),
the interior point conic solver for problems in the form

```
minimize    1/2 x' P x + q' x
subject to  A x + s = b,   s in K
```

with `P` symmetric positive semidefinite (upper triangle supplied) and `K` a
product of supported cones. Supported cones:

- `ZeroCone` (equality constraints)
- `NonnegativeCone`
- `SecondOrderCone` (dense or sparse-expanded KKT representation)
- `ExponentialCone`
- `PowerCone`
- `GenPowerCone` (sparse-expanded KKT representation, dual scaling)
- `PsdTriangleCone` (symmetric three-factor scaling, own dense Cholesky/SVD/eigen kernels)

## Highlights

- **Zero dependencies**: sparse CSC algebra, AMD ordering (ported from
  SuiteSparse AMD), QDLDL sparse quasi-definite LDL^T, all conic operations,
  dense linear algebra for the PSD cone, and a thread pool are implemented in
  the library itself.
- **Modern C++23 design**: value types, `std::span` views, `std::expected`
  for recoverable errors, pimpl solver with move semantics, no exceptions
  across the API, deterministic fixed-chunk parallelism.
- **Performance**:
  - Runtime-dispatched AVX2/FMA vector kernels on clang/gcc x86-64 with a
    portable scalar fallback (MSVC builds cleanly with scalar/auto-vectorized
    kernels).
  - Custom deterministic thread pool: caller acts as worker 0, dispatch
    uses a cache-line-aligned atomic epoch with a short spin followed by
    `atomic::wait`, work is distributed via static partition or dynamic atomic
    cursor, and `optimal_threads()` pins workers to P-cores on hybrid CPUs on
    Windows and Linux. Cone-block operations are parallelized across a fixed
    grain independent of thread count, so results are bit-identical between
    `max_threads = 1` and `max_threads = N`; nested parallel calls fall back
    to serial, and exceptions propagate to the caller. Large nonnegative cones
    parallelize internally over fixed 8192-element chunks.
  - Preallocated workspaces, single-matrix permuted KKT updates with
    pre-composed `AtoPAPt` indices, sorted `PAP^T` columns, symbolic/numeric-separated
    QDLDL with 32-bit interleaved row entries and runtime AVX2+FMA contiguous
    slice / 4-column super-tile kernels, in-place permuted-space iterative
    refinement, 4-wide AVX2+FMA SoA `ExponentialCone` batching, fused
    equilibration/cone/dense kernels, and `constinit`-dispatched AVX2+FMA
    `norm2`/`norm_inf`/`dot3`.
- **Analytics**: per-phase wall-clock timings (setup, presolve, equilibration,
  KKT init, residuals, scaling, KKT update/solve, step length, post-process),
  per-iteration trace records with phase timings, KKT fill/inertia/refinement/
  dynamic-regularization counters, and optional termination callbacks.
- **Warm starting** between solves via `settings.warm_start_enable = true`
  (automatically reusing the previous solve's iterate after `update_*` calls,
  or explicitly supplying `(x, s, z)` with `set_warm_start()`).
- **Data updating** between solves (full or indexed partial updates of `P`,
  `q`, `A`, `b`) with the original equilibration reapplied.

## Layout

```
.github/workflows/       CI workflow (Linux GCC/Clang + lint, macOS, Windows)
include/clarabel/        public headers (clarabel.hpp, solver.hpp, csc.hpp, ...)
src/algebra/             CSC matrix, AVX2 kernels, dense matrices
src/qdldl/               AMD ordering and QDLDL factorisation
src/core/                cone implementations and composite cone
src/kkt/                 KKT assembly, direct LDL KKT solver
src/solver/              equilibration, presolve, problem data, KKT system,
                         variables, residuals, info/printing, default solver
tests/                   doctest suite (101 test cases, 95,100+ assertions)
bench/                   nanobench benchmarks
examples/                conic example
third_party/             doctest and nanobench single headers
```

## Build

Requires CMake >= 3.28, Ninja, and a C++23 compiler (clang >= 19 or clang >= 18
with `-stdlib=libc++`, GCC >= 14, or MSVC 2022+).

```powershell
cmake --preset clang-release
cmake --build --preset clang-release
ctest --preset clang-release
.\build\clang-release\clarabel_example.exe
.\build\clang-release\clarabel_bench.exe
```

Presets are provided for `clang-release`, `clang-debug`, `msvc-release`, and
`msvc-debug`. Formatting and static analysis are configured with
`.clang-format` and `.clang-tidy`:

```powershell
clang-format --dry-run --Werror (Get-ChildItem -File -Recurse include, src, tests, bench, examples -Include *.hpp,*.cpp,*.inl)
clang-tidy -p build/clang-release --warnings-as-errors='*' --header-filter='(include[/\\]clarabel|src[/\\](algebra|core|kkt|qdldl|solver))[/\\]' src/**/*.cpp
```

The core library has no external dependencies; tests and benchmarks use only
the vendored single-header `doctest` and `nanobench` files in `third_party/`.

## Usage

```cpp
#include <clarabel/clarabel.hpp>
#include <vector>

using namespace clarabel;

int main() {
    // min x0 + x1  s.t.  x + s = [2, 2],  s in R_+^2
    CscMatrix P = CscMatrix::zeros(2, 2);
    std::vector<double> q = {1.0, 1.0};
    CscMatrix A = CscMatrix::identity(2);
    std::vector<double> b = {2.0, 2.0};
    std::vector<ConeSpec> cones = {ConeSpec::nonnegative(2)};

    auto solver = DefaultSolver::create(P, q, A, b, cones);
    if (!solver) {
        // solver.error().message
        return 1;
    }
    solver->solve();
    const Solution& sol = solver->solution();
    // sol.x, sol.z, sol.s, sol.status (SolverStatus::Solved), sol.obj_val
    // solver->info(): timings, iteration trace, KKT analytics
}
```

Settings:

```cpp
Settings settings;
settings.verbose = false;
settings.max_threads = 4;     // 0 = hardware concurrency, 1 = serial
settings.tol_gap_abs = 1e-8;
settings.max_iter = 200;
auto solver = DefaultSolver::create(P, q, A, b, cones, settings);
```

Cone specs cover all supported cones, e.g. `ConeSpec::zero(m)`,
`ConeSpec::nonnegative(m)`, `ConeSpec::soc(d)`, `ConeSpec::exponential()`,
`ConeSpec::power(0.6)`, `ConeSpec::gen_power({0.6, 0.4}, 1)`, and
`ConeSpec::psd(n)`.

Updating data between solves (presolver reductions and dropped structural
zeros disable updates, as in Clarabel):

```cpp
solver->update_q(std::vector<double>{0.5, -2.0});          // full vector
solver->update_q({0}, std::vector<double>{0.25});          // indexed partial
solver->update_b(std::vector<double>{...});
solver->update_P(P.nzval);                                  // full nz values
solver->update_A({3, 7}, std::vector<double>{1.0, 2.0});    // partial CSC values
solver->solve();                                            // reuses factors/workspace
```

Termination callback:

```cpp
solver->set_termination_callback([](const Info& info) {
    return info.iterations >= 10;   // terminates with CallbackTerminated
});
```

Warm starting (opt-in via `settings.warm_start_enable = true`):

```cpp
Settings ws;
ws.warm_start_enable = true;
ws.warm_start_shift_scale = 1.0;

auto solver = DefaultSolver::create(P, q, A, b, cones, ws);
solver->solve();                  // auto-captures solution for the next solve

// Solve a perturbed problem starting near the previous iterate:
solver->update_q(q_perturbed);
solver->solve();

// Or provide an explicit warm start in original (unscaled) coordinates:
solver->set_warm_start(x0);       // s derived from b - A*x0; z shifted into dual cone
solver->solve();
solver->clear_warm_start();       // revert next solve to cold start
```

## Benchmarks

Reference measurements on desktop x86-64 (clang 21 `-O3`, AVX2+FMA enabled;
50-60 runs per row). Solver-creation rows include setup per solve; reused-solver
rows time `solve()` repeatedly on one solver.

### C++ vs Rust Clarabel 0.11.1 (same problems, Rust release build)

| benchmark | ClarabelCpp (C++23) | Clarabel.rs 0.11.1 (earlier ref) |
|---|---:|---:|
| QP chain `n=200, m=400`, incl. setup (7 iters, obj `-33.976230`) | 0.279-0.284 ms min (0.284-0.291 ms median) | 0.441 ms min (0.450 ms median) |
| QP chain `n=200, m=400`, reused solver | 0.166-0.170 ms min (0.168-0.171 ms median) | 0.327 ms min (0.330 ms median) |
| 200 SOC(64) cones, reused solver, serial (12 iters, obj `-400`) | 7.04-7.20 ms min (7.08-7.60 ms median) | 15.23 ms min (15.34 ms median) |
| 300 exponential cones, reused solver, serial (7 iters, obj `-1800`) | 0.320-0.327 ms min (0.327-0.330 ms median) | 0.821 ms min (0.832 ms median) |

Summary: ClarabelCpp is now ~35-36% faster on setup-inclusive QP, ~46-49%
faster on reused QP, ~53% faster on 200 SOC(64), and ~60-64% faster on
300 exponential cones compared to both our prior C++23 baseline and the
earlier Clarabel.rs 0.11.1 reference (and ~3.0x faster on 16 PSD(10) than our
initial C++23 baseline). PSD is not comparable directly because Clarabel.rs
requires its `sdp` feature (BLAS/LAPACK) for `PSDConeT`.

### C++ parallel scaling (ClarabelCpp, reused solver)

| benchmark | 1 thread | 4 threads (default pool) |
|---|---:|---:|
| 16 PSD(10) cones | 1.87-1.92 ms min / 1.90-1.94 ms median | **1.82-1.86 ms min / 1.85-1.92 ms median** |
| 300 exponential cones | 0.320-0.327 ms min / 0.327-0.330 ms median | **0.294-0.325 ms min / 0.305-0.337 ms median** |

The solver's KKT factorisation and solves remain sequential, so threading
targets cone-dominated work; small problems stay serial by design (a cone
work-weight threshold avoids paying dispatch overhead when the KKT factor
dominates). Chunk boundaries are fixed by grain, independent of the thread
count, so serial and parallel runs produce identical iterates (checked by
tests).

Run `clarabel_bench` to reproduce. Release builds on clang/gcc x86-64
enable the AVX2/FMA runtime dispatch path.

## Tests

The test suite covers the Clarabel.rs test fixtures alongside extended unit,
numerical edge-case, and warm-start tests verifying status, solutions,
objectives, infeasibility certificates, duals, and validation errors:

- LP (feasible, empty `n=0`/`m=0`, primal/dual infeasible, ill-conditioned, presolved `inf` bounds)
- QP (univariate, unconstrained, full vs upper-tri `P`, zero-drop, `max_iter=0`, infeasible)
- SOCP (dense and sparse SOC representations, primal/dual infeasible)
- Exponential cone (feasible, primal/dual infeasible, AVX2 batch parity)
- Power cone and generalized power cone (feasible, primal/dual infeasible, parameter checks)
- PSD cone (feasible, multi-block, `PSD(6)`, empty `PSD(0)`, primal/dual infeasible)
- Mixed symmetric/asymmetric cones with scaling strategy switching
- Equilibration, presolve (including eliminating all constraints), data updating,
  warm starting (auto-capture, explicit `set_warm_start`, infeasible transitions),
  callbacks, settings/data validation, and analytics trace
- CSC algebra, SIMD AVX2/scalar NaN/Inf/Blue-norm parity, AMD/QDLDL factor/solve/refactor
  & dynamic regularization, dense Cholesky/SVD/eigenvalue extreme scaling, thread-pool determinism

## Notes and current limitations

- Scalar type is `double` (Clarabel.rs also supports `f32`).
- Chordal decomposition for PSD cones, JSON serialization, Python/Julia/C FFI
  bindings, alternate LDL backends (faer/Pardiso), and supernodal/parallel
  sparse factorization are not included. PSD KKT blocks are dense triangles;
  PSD dense linear algebra uses unblocked Jacobi SVD/eigenvalues (well suited
  for small-to-medium PSD blocks, slower than LAPACK for large dense SDP blocks).
- KKT factorization/solve is sequential; threading targets cone operations and
  large nonnegative-cone vector loops.
- The parallel work thresholds are tuned via `CompositeCone::work_weight()`
  (50k weight; `SecondOrderCone` weight `2*numel`, `ExponentialCone` `200`,
  `PsdTriangleCone` `10*n^3`) so small cone problems stay serial and avoid
  thread overhead. The pool is created lazily on the first solve that needs
  it (`settings.max_threads = 0` uses `ThreadPool::optimal_threads()`). Workers
  spin briefly then park on `atomic::wait`; nested `parallel_for` calls fall
  back to serial. The cone implementations are compiled as a unity TU
  (`src/core/cones_unity.cpp`) to encourage inlining of per-cone kernels.
- On MSVC, runtime AVX2 dispatch is disabled (scalar loops rely on compiler
  auto-vectorization); clang/gcc x86-64 enable AVX2+FMA kernels via target
  attributes. On Windows, clang builds define
  `_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH` when paired with newer MSVC STL
  headers.

## License

Licensed under the [Apache License, Version 2.0](LICENSE) (derived from
Clarabel.rs, Copyright 2022 University of Oxford Control Group). Vendored single-header
test/benchmark dependencies in `third_party/` are MIT-licensed.
