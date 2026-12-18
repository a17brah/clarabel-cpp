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
  for recoverable solver setup/update/settings errors, pimpl solver with move
  semantics, deterministic chunked parallelism (`CscMatrix` factories/checked
  accessors and user termination callbacks may throw; see public headers).
- **Performance**:
  - Runtime-dispatched AVX2/FMA vector kernels on clang/gcc x86-64 with a
    portable scalar fallback (MSVC builds cleanly with scalar/auto-vectorized
    kernels).
  - Custom deterministic thread pool: caller acts as worker 0, dispatch
    uses a cache-line-aligned atomic epoch with a short spin followed by
    `atomic::wait`, work is distributed via static partition or dynamic atomic
    cursor, and `optimal_threads()` selects physical P-cores (capped at 4) and
    pins workers to P-cores on hybrid CPUs on Windows and Linux. Cone-block
    operations use `block_grain()` (`16` for uniform exponential batches,
    `max(1, ncones / 16)` otherwise), independent of the thread count, so
    results are bit-identical between `max_threads = 1` and `max_threads = N`;
    nested parallel calls fall back to serial, and exceptions propagate to the
    caller. Nonnegative cones with `dim >= 32768` parallelize internally over
    fixed 8192-element chunks.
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
tests/                   doctest suite (112 test cases, 111,333 assertions)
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
    // min 0.5*(x0^2 + x1^2) + x0 + x1  s.t.  x + s = [2, 2],  s in R_+^2
    CscMatrix P = CscMatrix::identity(2);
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
settings.max_threads = 4;     // 0 = auto (physical P-cores, capped at 4), 1 = serial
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

Reference measurements on `Intel(R) Core(TM) i5-14600K` (6 P-cores + 8 E-cores,
Windows x64), `clang version 21.1.7` (`-O3 -DNDEBUG`, runtime AVX2+FMA dispatch).
`clarabel_bench` runs 3 warmup iterations followed by 50 reps (setup-inclusive
QP), 30 reps (reused QP, 200 SOC(64), 16 PSD(10)), or 60 reps (300 exp cones).
Solver-creation rows include setup per solve; reused-solver rows time `solve()`
repeatedly on one solver.

### C++ (`clarabel_bench`) vs Rust Clarabel 0.11.1

Clarabel.rs 0.11.1 (`rustc 1.99.1`, `opt-level=3`) timings below come from both
default release (SSE2 baseline) and `-C target-cpu=x86-64-v3`, pinned to CPU 0
for serial runs.

| benchmark | ClarabelCpp (C++23, `clarabel_bench`) | Clarabel.rs 0.11.1 (default SSE2) | Clarabel.rs 0.11.1 (`x86-64-v3`) |
|---|---:|---:|---:|
| QP chain `n=200, m=400`, incl. setup (7 iters, obj `-33.976230`) | 0.2814 ms min (0.2874 ms median) | 0.417 ms min (0.432 ms median) | 0.426 ms min (0.438 ms median) |
| QP chain `n=200, m=400`, reused solver | 0.1652 ms min (0.1658 ms median) | 0.319 ms min (0.325 ms median) | 0.336 ms min (0.338 ms median) |
| 200 SOC(64) cones, reused solver, serial (12 iters, obj `-400`) | 7.2607 ms min (7.4157 ms median) | 15.00 ms min (15.23 ms median) | 15.30 ms min (15.51 ms median) |
| 300 exponential cones, reused solver, serial (7 iters, obj `-1800`) | 0.3483 ms min (0.3492 ms median) | 0.812 ms min (0.821 ms median) | 0.874 ms min (0.888 ms median) |

Summary (median timings vs Clarabel.rs 0.11.1 default SSE2 / `x86-64-v3`):
ClarabelCpp is ~33% / ~34% faster on setup-inclusive QP, ~49% / ~51% faster on
reused QP, ~51% / ~52% faster on 200 SOC(64), and ~57% / ~61% faster on 300
exponential cones. PSD is not comparable directly because Clarabel.rs requires
its `sdp` feature (BLAS/LAPACK) for `PSDConeT`.

### C++ parallel scaling (ClarabelCpp, reused solver, explicit `max_threads=4`)

| benchmark | 1 thread (`max_threads=1`) | 4 threads (`max_threads=4`) |
|---|---:|---:|
| 16 PSD(10) cones | 1.9307 ms min / 1.9479 ms median | **1.8162 ms min / 1.9629 ms median** |
| 300 exponential cones | 0.3483 ms min / 0.3492 ms median | **0.3335 ms min / 0.3431 ms median** |

The default `max_threads = 0` calls `ThreadPool::optimal_threads()`, which caps
to `min(physical_p_cores, 4)` (4 on this CPU). The solver's KKT factorisation
and solves remain sequential, so threading targets cone-dominated work; small
problems stay serial by design (a cone work-weight threshold avoids paying
dispatch overhead when the KKT factor dominates). Chunk boundaries are fixed
by `block_grain()`, independent of the thread count, so serial and parallel
runs produce identical iterates (checked by tests).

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
  (50k weight; `NonnegativeCone` weight `numel`, `SecondOrderCone` weight
  `numel`, `ExponentialCone` `200`, `PowerCone` `300`, `GenPowerCone`
  `50*numel`, `PsdTriangleCone` `10*n^3`) so small cone problems stay serial
  and avoid thread overhead. Copy/mul/step operations additionally require
  `numel >= 32768` (or `mul_weight >= 200000` / `step_weight >= 50000`). The
  pool is created lazily on the first solve that needs it
  (`settings.max_threads = 0` uses `ThreadPool::optimal_threads()`). Workers
  spin briefly then park on `atomic::wait`; nested `parallel_for` calls fall
  back to serial. The cone implementations are compiled as a unity TU
  (`src/core/cones_unity.cpp`) to encourage inlining of per-cone kernels.
- Inherited Clarabel.rs `0.11.1` behavior: with `presolve_enable = false` and
  a huge finite nonnegative bound (`b = 1e21`), equilibration/unscaling hits
  `DualInfeasible` at iteration 1 even when mathematically feasible (covered
  by a parity test in `tests/test_solver_lp.cpp`).
- Error-handling contract: `DefaultSolver::create`, `update_*`,
  `update_settings`, and `set_warm_start` return `std::expected<...,
  SolverError>` (allocation/length errors inside `create()` are mapped to
  `SolverErrorCode::BadInputData`). `CscMatrix` factories/checked accessors
  (`std::invalid_argument`/`std::out_of_range`) and user termination callbacks
  may throw.
- On MSVC, runtime AVX2 dispatch is disabled (scalar loops rely on compiler
  auto-vectorization); clang/gcc x86-64 enable AVX2+FMA kernels via target
  attributes. On Windows, clang builds define
  `_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH` when paired with newer MSVC STL
  headers.

## License

Licensed under the [Apache License, Version 2.0](LICENSE) (derived from
Clarabel.rs, Copyright 2022 University of Oxford Control Group). Third-party
notices — including the complete BSD-3-Clause text for the AMD ordering port
(`amd 0.2.2`, Copyright 2011-2022 Richard W. Lincoln) and MIT notices for the
vendored single-header test/benchmark dependencies (`doctest`, `nanobench`) —
are collected in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
