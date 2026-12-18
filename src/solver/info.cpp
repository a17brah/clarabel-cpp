#include "clarabel/info.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ostream>

#include "algebra/scalar.hpp"
#include "algebra/vecops.hpp"
#include "solver/internal.hpp"

namespace clarabel {

namespace detail {

void info_reset(Info& info) {
    info.status = SolverStatus::Unsolved;
    info.iterations = 0;
    info.solve_time = 0.0;
    info.mu = 0.0;
    info.sigma = 0.0;
    info.step_length = 0.0;
    info.trace.clear();
    info.kkt_updates = 0;
    info.kkt_refactorizations = 0;
    info.refinement_iterations = 0;
    info.dynamic_regularizations = 0;
    info.max_diagonal_regularizer = 0.0;
    info.timings.solve = 0.0;
    info.timings.default_start = 0.0;
    info.timings.ip_iterations = 0.0;
    info.timings.residuals = 0.0;
    info.timings.scale_cones = 0.0;
    info.timings.kkt_update = 0.0;
    info.timings.kkt_solve = 0.0;
    info.timings.step_length = 0.0;
    info.timings.post_process = 0.0;
}

void info_update(Info& info, ProblemData& data, const Variables& variables,
                 const Residuals& residuals, double elapsed_total) {
    const double tauinv = 1.0 / variables.tau;
    const double normb = data.get_normb();
    const double normq = data.get_normq();
    const EquilibrationData& eq = data.equilibration;
    const double cinv = 1.0 / eq.c;

    const double xPx_tauinv2_over2 = residuals.dot_xPx * tauinv * tauinv / 2.0;
    info.cost_primal = (residuals.dot_qx * tauinv + xPx_tauinv2_over2) * cinv;
    info.cost_dual = (-residuals.dot_bz * tauinv - xPx_tauinv2_over2) * cinv;

    double normx = norm2_scaled(variables.x, eq.d);
    double normz = norm2_scaled(variables.z, eq.e) * cinv;
    double norms = norm2_scaled(variables.s, eq.einv);

    info.res_primal_inf = (norm2_scaled(residuals.rx_inf, eq.dinv) * cinv) / std::max(1.0, normz);
    const double norm_Px =
        data.P.nnz() > 0 ? norm2_scaled(residuals.Px, eq.dinv) / std::max(1.0, normx) : 0.0;
    info.res_dual_inf =
        std::max(norm_Px, norm2_scaled(residuals.rz_inf, eq.einv) / std::max(1.0, normx + norms));

    normx *= tauinv;
    normz *= tauinv;
    norms *= tauinv;

    info.res_primal =
        norm2_scaled(residuals.rz, eq.einv) * tauinv / std::max(1.0, normb + normx + norms);
    info.res_dual =
        norm2_scaled(residuals.rx, eq.dinv) * tauinv * cinv / std::max(1.0, normq + normx + normz);

    info.gap_abs = std::abs(info.cost_primal - info.cost_dual);
    info.gap_rel = info.gap_abs /
                   std::max(1.0, std::min(std::abs(info.cost_primal), std::abs(info.cost_dual)));
    info.ktratio = variables.kappa * tauinv;
    info.solve_time = elapsed_total;
}

namespace {

void check_convergence_impl(Info& info, const Residuals& residuals,
                            const ConvergenceTolerances& tol) {
    const bool solved = info.ktratio <= 1.0 &&
                        ((info.gap_abs < tol.tol_gap_abs) || (info.gap_rel < tol.tol_gap_rel)) &&
                        info.res_primal < tol.tol_feas && info.res_dual < tol.tol_feas;
    if (solved) {
        info.status = tol.solved_status;
    } else if (info.ktratio > (1.0 / tol.tol_ktratio) * 1000.0) {
        const bool pinf = (residuals.dot_bz < -tol.tol_infeas_abs) &&
                          (info.res_primal_inf < -tol.tol_infeas_rel * residuals.dot_bz);
        if (pinf) {
            info.status = tol.pinf_status;
        } else {
            const bool dinf = (residuals.dot_qx < -tol.tol_infeas_abs) &&
                              (info.res_dual_inf < -tol.tol_infeas_rel * residuals.dot_qx);
            if (dinf) info.status = tol.dinf_status;
        }
    }
}

void check_convergence_full(Info& info, const Residuals& residuals, const Settings& settings) {
    ConvergenceTolerances tol;
    tol.tol_gap_abs = settings.tol_gap_abs;
    tol.tol_gap_rel = settings.tol_gap_rel;
    tol.tol_feas = settings.tol_feas;
    tol.tol_infeas_abs = settings.tol_infeas_abs;
    tol.tol_infeas_rel = settings.tol_infeas_rel;
    tol.tol_ktratio = settings.tol_ktratio;
    tol.solved_status = SolverStatus::Solved;
    tol.pinf_status = SolverStatus::PrimalInfeasible;
    tol.dinf_status = SolverStatus::DualInfeasible;
    check_convergence_impl(info, residuals, tol);
}

void check_convergence_almost(Info& info, const Residuals& residuals, const Settings& settings) {
    ConvergenceTolerances tol;
    tol.tol_gap_abs = settings.reduced_tol_gap_abs;
    tol.tol_gap_rel = settings.reduced_tol_gap_rel;
    tol.tol_feas = settings.reduced_tol_feas;
    tol.tol_infeas_abs = settings.reduced_tol_infeas_abs;
    tol.tol_infeas_rel = settings.reduced_tol_infeas_rel;
    tol.tol_ktratio = settings.reduced_tol_ktratio;
    tol.solved_status = SolverStatus::AlmostSolved;
    tol.pinf_status = SolverStatus::AlmostPrimalInfeasible;
    tol.dinf_status = SolverStatus::AlmostDualInfeasible;
    check_convergence_impl(info, residuals, tol);
}

}  // namespace

bool info_check_termination(Info& info, const Residuals& residuals, const Settings& settings,
                            std::uint32_t iter) {
    check_convergence_full(info, residuals, settings);

    if (info.status == SolverStatus::Unsolved && iter > 1 &&
        (info.res_dual > info.prev_res_dual || info.res_primal > info.prev_res_primal)) {
        if (info.ktratio < kEps * 100.0 && (info.prev_gap_abs < settings.tol_gap_abs ||
                                            info.prev_gap_rel < settings.tol_gap_rel)) {
            info.status = SolverStatus::InsufficientProgress;
        }
        if (info.ktratio < 1.0) {
            if ((info.res_dual > settings.tol_feas * 100.0 &&
                 info.res_dual > info.prev_res_dual * 100.0) ||
                (info.res_primal > settings.tol_feas * 100.0 &&
                 info.res_primal > info.prev_res_primal * 100.0)) {
                info.status = SolverStatus::InsufficientProgress;
            }
        }
    }

    if (info.status == SolverStatus::Unsolved) {
        if (settings.max_iter == info.iterations) {
            info.status = SolverStatus::MaxIterations;
        } else if (info.solve_time > settings.time_limit) {
            info.status = SolverStatus::MaxTime;
        }
    }
    return info.status != SolverStatus::Unsolved;
}

void info_post_process(Info& info, const Residuals& residuals, const Settings& settings) {
    if (is_errored(info.status) || info.status == SolverStatus::MaxIterations ||
        info.status == SolverStatus::MaxTime) {
        check_convergence_almost(info, residuals, settings);
    }
}

void info_save_prev_iterate(Info& info, const Variables& variables, Variables& prev) {
    info.prev_cost_primal = info.cost_primal;
    info.prev_cost_dual = info.cost_dual;
    info.prev_res_primal = info.res_primal;
    info.prev_res_dual = info.res_dual;
    info.prev_gap_abs = info.gap_abs;
    info.prev_gap_rel = info.gap_rel;
    prev.copy_from(variables);
}

void info_reset_to_prev_iterate(Info& info, Variables& variables, const Variables& prev) {
    info.cost_primal = info.prev_cost_primal;
    info.cost_dual = info.prev_cost_dual;
    info.res_primal = info.prev_res_primal;
    info.res_dual = info.prev_res_dual;
    info.gap_abs = info.prev_gap_abs;
    info.gap_rel = info.prev_gap_rel;
    variables.copy_from(prev);
}

void info_save_scalars(Info& info, double mu, double alpha, double sigma, std::uint32_t iter) {
    info.mu = mu;
    info.step_length = alpha;
    info.sigma = sigma;
    info.iterations = iter;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Printing
// ---------------------------------------------------------------------------

#ifndef CLARABEL_VERSION
#define CLARABEL_VERSION "0.1.0"
#endif

void print_banner(std::ostream& os, const Settings& settings) {
    if (!settings.verbose) return;
    os << "-------------------------------------------------------------\n";
    os << "           ClarabelCpp v" << CLARABEL_VERSION << "  -  Clever Acronym\n";
    os << "                   C++23 port of Clarabel\n";
    os << "-------------------------------------------------------------\n";
}

void print_configuration(std::ostream& os, const Settings& settings, std::size_t n, std::size_t m,
                         const CscMatrix& P, const CscMatrix& A, std::span<const ConeSpec> cones) {
    if (!settings.verbose) return;
    char buf[256];
    os << "\nproblem:\n";
    std::snprintf(buf, sizeof(buf), "  variables     = %zu\n", n);
    os << buf;
    std::snprintf(buf, sizeof(buf), "  constraints   = %zu\n", m);
    os << buf;
    std::snprintf(buf, sizeof(buf), "  nnz(P)        = %zu\n", P.nnz());
    os << buf;
    std::snprintf(buf, sizeof(buf), "  nnz(A)        = %zu\n", A.nnz());
    os << buf;
    std::snprintf(buf, sizeof(buf), "  cones (total) = %zu\n", cones.size());
    os << buf;

    const std::array<ConeType, 7> order = {
        ConeType::Zero,  ConeType::Nonnegative, ConeType::SecondOrder, ConeType::Exponential,
        ConeType::Power, ConeType::GenPower,    ConeType::PsdTriangle,
    };
    for (ConeType t : order) {
        std::vector<std::size_t> dims;
        for (const ConeSpec& c : cones) {
            if (c.type == t) dims.push_back(c.numel());
        }
        if (dims.empty()) continue;
        const char* name = "Cone";
        switch (t) {
            case ConeType::Zero:
                name = "Zero";
                break;
            case ConeType::Nonnegative:
                name = "Nonnegative";
                break;
            case ConeType::SecondOrder:
                name = "SecondOrder";
                break;
            case ConeType::Exponential:
                name = "Exponential";
                break;
            case ConeType::Power:
                name = "Power";
                break;
            case ConeType::GenPower:
                name = "GenPower";
                break;
            case ConeType::PsdTriangle:
                name = "PSDTriangle";
                break;
        }
        std::snprintf(buf, sizeof(buf), "    : %11s = %zu, ", name, dims.size());
        os << buf;
        if (dims.size() == 1) {
            std::snprintf(buf, sizeof(buf), " numel = %zu", dims[0]);
            os << buf;
        } else {
            os << " numel = (";
            const std::size_t maxlist = 5;
            if (dims.size() <= maxlist) {
                for (std::size_t i = 0; i < dims.size(); ++i) {
                    std::snprintf(buf, sizeof(buf), i + 1 < dims.size() ? "%zu," : "%zu", dims[i]);
                    os << buf;
                }
            } else {
                for (std::size_t i = 0; i + 1 < maxlist; ++i) {
                    std::snprintf(buf, sizeof(buf), "%zu,", dims[i]);
                    os << buf;
                }
                std::snprintf(buf, sizeof(buf), "...,%zu", dims.back());
                os << buf;
            }
            os << ")";
        }
        os << "\n";
    }

    os << "\nsettings:\n";
    os << "  linear algebra: direct / qdldl, precision: 64 bit\n";
    std::snprintf(buf, sizeof(buf), "  max iter = %u, time limit = %.3g, max step = %.3f\n",
                  settings.max_iter, settings.time_limit, settings.max_step_fraction);
    os << buf;
    std::snprintf(buf, sizeof(buf), "  tol_feas = %.1e, tol_gap_abs = %.1e, tol_gap_rel = %.1e,\n",
                  settings.tol_feas, settings.tol_gap_abs, settings.tol_gap_rel);
    os << buf;
    std::snprintf(buf, sizeof(buf), "  static reg : %s, e1 = %.1e, e2 = %.1e\n",
                  settings.static_regularization_enable ? "on" : "off",
                  settings.static_regularization_constant,
                  settings.static_regularization_proportional);
    os << buf;
    std::snprintf(buf, sizeof(buf), "  dynamic reg: %s, eps = %.1e, delta = %.1e\n",
                  settings.dynamic_regularization_enable ? "on" : "off",
                  settings.dynamic_regularization_eps, settings.dynamic_regularization_delta);
    os << buf;
    std::snprintf(
        buf, sizeof(buf), "  iter refine: %s, reltol = %.1e, abstol = %.1e, max iter = %u\n",
        settings.iterative_refinement_enable ? "on" : "off", settings.iterative_refinement_reltol,
        settings.iterative_refinement_abstol, settings.iterative_refinement_max_iter);
    os << buf;
    std::snprintf(buf, sizeof(buf),
                  "  equilibrate: %s, min_scale = %.1e, max_scale = %.1e, max iter = %u\n\n",
                  settings.equilibrate_enable ? "on" : "off", settings.equilibrate_min_scaling,
                  settings.equilibrate_max_scaling, settings.equilibrate_max_iter);
    os << buf;
}

void print_status_header(std::ostream& os) {
    os << "iter    pcost        dcost       gap       pres      dres      k/t        mu        "
          "step\n";
    os << "----------------------------------------------------------------------------------------"
          "-----\n";
}

namespace {

void fmt_exp(char* out, std::size_t outsz, const char* fmt, double v) {
    std::snprintf(out, outsz, fmt, v);
}

}  // namespace

void print_status_line(std::ostream& os, const Info& info) {
    char b1[32], b2[32], b3[32], b4[32], b5[32], b6[32], b7[32], b8[32];
    fmt_exp(b1, sizeof(b1), "%+8.4e", info.cost_primal);
    fmt_exp(b2, sizeof(b2), "%+8.4e", info.cost_dual);
    fmt_exp(b3, sizeof(b3), "%8.2e", std::min(info.gap_abs, info.gap_rel));
    fmt_exp(b4, sizeof(b4), "%8.2e", info.res_primal);
    fmt_exp(b5, sizeof(b5), "%8.2e", info.res_dual);
    fmt_exp(b6, sizeof(b6), "%8.2e", info.ktratio);
    fmt_exp(b7, sizeof(b7), "%8.2e", info.mu);
    if (info.iterations > 0) {
        fmt_exp(b8, sizeof(b8), "%8.2e", info.step_length);
    } else {
        std::snprintf(b8, sizeof(b8), " ------ ");
    }
    char line[320];
    std::snprintf(line, sizeof(line), "%3u  %s  %s  %s  %s  %s  %s  %s  %s\n", info.iterations, b1,
                  b2, b3, b4, b5, b6, b7, b8);
    os << line;
}

void print_footer(std::ostream& os, const Settings& settings, const Info& info) {
    if (!settings.verbose) return;
    os << "----------------------------------------------------------------------------------------"
          "-----\n";
    os << "Terminated with status = " << status_name(info.status) << "\n";
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "iterations = %u, solve time = %.6f s (setup %.6f s, presolve %.6f s, "
                  "equilibration %.6f s, kkt init %.6f s)\n",
                  info.iterations, info.solve_time, info.timings.setup, info.timings.presolve,
                  info.timings.equilibration, info.timings.kkt_init);
    os << buf;
    std::snprintf(buf, sizeof(buf),
                  "kkt: n=%zu nnz(A)=%zu nnz(L)=%zu, updates=%zu, refinements=%zu, "
                  "dynamic reg=%zu, max static reg=%.2e\n",
                  info.linsolver.n, info.linsolver.nnz_A, info.linsolver.nnz_L, info.kkt_updates,
                  info.refinement_iterations, info.dynamic_regularizations,
                  info.max_diagonal_regularizer);
    os << buf;
}

}  // namespace clarabel
