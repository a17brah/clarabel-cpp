#pragma once

#include <cstdint>
#include <expected>
#include <limits>

#include "clarabel/types.hpp"

namespace clarabel {

struct Settings {
    // Maximum number of interior point iterations.
    std::uint32_t max_iter = 200;
    // Maximum run time (seconds).
    double time_limit = std::numeric_limits<double>::infinity();
    // Print progress information to stdout.
    bool verbose = true;
    // Maximum interior point step length.
    double max_step_fraction = 0.99;

    // Absolute / relative duality gap tolerances.
    double tol_gap_abs = 1e-8;
    double tol_gap_rel = 1e-8;
    // Primal and dual feasibility tolerance.
    double tol_feas = 1e-8;
    // Absolute / relative infeasibility tolerances.
    double tol_infeas_abs = 1e-8;
    double tol_infeas_rel = 1e-8;
    // Kappa / tau ratio tolerance.
    double tol_ktratio = 1e-6;

    // Reduced accuracy ("almost") tolerances.
    double reduced_tol_gap_abs = 5e-5;
    double reduced_tol_gap_rel = 5e-5;
    double reduced_tol_feas = 1e-4;
    double reduced_tol_infeas_abs = 5e-12;
    double reduced_tol_infeas_rel = 5e-5;
    double reduced_tol_ktratio = 1e-4;

    // Ruiz equilibration.
    bool equilibrate_enable = true;
    std::uint32_t equilibrate_max_iter = 10;
    double equilibrate_min_scaling = 1e-4;
    double equilibrate_max_scaling = 1e+4;

    // Asymmetric cone line search controls.
    double linesearch_backtrack_step = 0.8;
    double min_switch_step_length = 1e-1;
    double min_terminate_step_length = 1e-4;

    // Threads for parallel cone/residual operations. 0 = auto (P-core count on hybrid CPUs).
    std::uint32_t max_threads = 0;

    // Direct KKT solver (only qdldl is supported).
    bool direct_kkt_solver = true;
    bool static_regularization_enable = true;
    double static_regularization_constant = 1e-8;
    double static_regularization_proportional = 4.930380657631324e-32;  // eps^2
    bool dynamic_regularization_enable = true;
    double dynamic_regularization_eps = 1e-13;
    double dynamic_regularization_delta = 2e-7;

    // Iterative refinement of the KKT solve.
    bool iterative_refinement_enable = true;
    double iterative_refinement_reltol = 1e-13;
    double iterative_refinement_abstol = 1e-12;
    std::uint32_t iterative_refinement_max_iter = 10;
    double iterative_refinement_stop_ratio = 5.0;

    // Presolve (removes nonnegative rows with infinite bounds).
    bool presolve_enable = true;
    // Drop explicit structural zeros from the input matrices.
    bool input_sparse_dropzeros = false;

    // Analytics: record per-iteration statistics into Info::trace.
    bool collect_iteration_trace = true;

    // Warm start on subsequent solves (auto-captures Solved/AlmostSolved iterates
    // or uses explicit set_warm_start; falls back to cold start if errored or
    // hitting MaxIterations with max_iter > 0).
    bool warm_start_enable = false;
    // Adaptive cone-interior shift scale applied to initial residual magnitude.
    double warm_start_shift_scale = 1.0;

    std::expected<void, SolverError> validate() const;
    std::expected<void, SolverError> validate_as_update(const Settings& previous) const;
};

}  // namespace clarabel
