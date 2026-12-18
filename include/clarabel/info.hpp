#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <span>
#include <vector>

#include "clarabel/cone.hpp"
#include "clarabel/csc.hpp"
#include "clarabel/settings.hpp"
#include "clarabel/types.hpp"

namespace clarabel {

// One interior point iteration record (analytic tracing).
struct IterationRecord {
    std::uint32_t iter = 0;
    double mu = 0.0;
    double sigma = 0.0;
    double step_length = 0.0;
    double cost_primal = 0.0;
    double cost_dual = 0.0;
    double res_primal = 0.0;
    double res_dual = 0.0;
    double res_primal_inf = 0.0;
    double res_dual_inf = 0.0;
    double gap_abs = 0.0;
    double gap_rel = 0.0;
    double ktratio = 0.0;
    double time_residuals = 0.0;
    double time_scale_cones = 0.0;
    double time_kkt_update = 0.0;
    double time_kkt_solve = 0.0;
    double time_step_length = 0.0;
};

// Wall-clock breakdown of a solver run (in seconds).
struct Timings {
    double setup = 0.0;
    double presolve = 0.0;
    double equilibration = 0.0;
    double kkt_init = 0.0;

    double solve = 0.0;
    double default_start = 0.0;
    double ip_iterations = 0.0;
    double residuals = 0.0;
    double scale_cones = 0.0;
    double kkt_update = 0.0;
    double kkt_solve = 0.0;
    double step_length = 0.0;
    double post_process = 0.0;

    double total() const { return setup + solve; }
};

struct Info {
    // Current iterate scalars.
    double mu = 0.0;
    double sigma = 0.0;
    double step_length = 0.0;
    std::uint32_t iterations = 0;

    // Costs and convergence measures.
    double cost_primal = 0.0;
    double cost_dual = 0.0;
    double res_primal = 0.0;
    double res_dual = 0.0;
    double res_primal_inf = 0.0;
    double res_dual_inf = 0.0;
    double gap_abs = 0.0;
    double gap_rel = 0.0;
    double ktratio = 0.0;

    // Previous iterate values (for insufficient progress rollback).
    double prev_cost_primal = 0.0;
    double prev_cost_dual = 0.0;
    double prev_res_primal = 0.0;
    double prev_res_dual = 0.0;
    double prev_gap_abs = 0.0;
    double prev_gap_rel = 0.0;

    double solve_time = 0.0;
    SolverStatus status = SolverStatus::Unsolved;
    LinearSolverInfo linsolver;

    // Analytics.
    Timings timings;
    std::size_t kkt_updates = 0;
    std::size_t kkt_refactorizations = 0;
    std::size_t refinement_iterations = 0;
    std::size_t dynamic_regularizations = 0;
    double max_diagonal_regularizer = 0.0;
    std::vector<IterationRecord> trace;
};

void print_banner(std::ostream& os, const Settings& settings);
void print_configuration(std::ostream& os, const Settings& settings, std::size_t n, std::size_t m,
                         const CscMatrix& P, const CscMatrix& A, std::span<const ConeSpec> cones);
void print_status_header(std::ostream& os);
void print_status_line(std::ostream& os, const Info& info);
void print_footer(std::ostream& os, const Settings& settings, const Info& info);

}  // namespace clarabel
