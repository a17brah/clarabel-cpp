#include "clarabel/solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#include "algebra/scalar.hpp"
#include "algebra/vecops.hpp"
#include "solver/internal.hpp"

namespace clarabel {

// ---------------------------------------------------------------------------
// Settings validation
// ---------------------------------------------------------------------------

std::expected<void, SolverError> Settings::validate() const {
    auto fail = [](const char* msg) {
        return std::unexpected(SolverError(SolverErrorCode::SettingsError, msg));
    };
    if (!direct_kkt_solver) return fail("direct_kkt_solver must be true");
    // NOLINTNEXTLINE(readability-simplify-boolean-expr)
    if (!(max_step_fraction > 0.0 && max_step_fraction <= 1.0) ||
        !std::isfinite(max_step_fraction)) {
        return fail("max_step_fraction must lie in (0, 1]");
    }
    if (!(equilibrate_min_scaling > 0.0) || !std::isfinite(equilibrate_min_scaling) ||
        !(equilibrate_max_scaling >= equilibrate_min_scaling) ||
        !std::isfinite(equilibrate_max_scaling)) {
        return fail("equilibrate scaling bounds must satisfy 0 < min <= max < inf");
    }
    if (!(tol_gap_abs >= 0.0) || !std::isfinite(tol_gap_abs) || !(tol_gap_rel >= 0.0) ||
        !std::isfinite(tol_gap_rel) || !(tol_feas >= 0.0) || !std::isfinite(tol_feas) ||
        !(tol_infeas_abs >= 0.0) || !std::isfinite(tol_infeas_abs) || !(tol_infeas_rel >= 0.0) ||
        !std::isfinite(tol_infeas_rel) || !(tol_ktratio > 0.0) || !std::isfinite(tol_ktratio)) {
        return fail("convergence tolerances must be non-negative (tol_ktratio > 0) and finite");
    }
    if (!(reduced_tol_gap_abs >= 0.0) || !std::isfinite(reduced_tol_gap_abs) ||
        !(reduced_tol_gap_rel >= 0.0) || !std::isfinite(reduced_tol_gap_rel) ||
        !(reduced_tol_feas >= 0.0) || !std::isfinite(reduced_tol_feas) ||
        !(reduced_tol_infeas_abs >= 0.0) || !std::isfinite(reduced_tol_infeas_abs) ||
        !(reduced_tol_infeas_rel >= 0.0) || !std::isfinite(reduced_tol_infeas_rel) ||
        !(reduced_tol_ktratio > 0.0) || !std::isfinite(reduced_tol_ktratio)) {
        return fail("reduced tolerances must be non-negative (reduced_tol_ktratio > 0) and finite");
    }
    if (std::isnan(time_limit) || !(time_limit > 0.0)) {
        return fail("time_limit must be positive");
    }
    // NOLINTNEXTLINE(readability-simplify-boolean-expr)
    if (!(linesearch_backtrack_step > 0.0 && linesearch_backtrack_step < 1.0) ||
        !std::isfinite(linesearch_backtrack_step)) {
        return fail("linesearch_backtrack_step must lie in (0, 1)");
    }
    if (!(min_switch_step_length >= 0.0) || !std::isfinite(min_switch_step_length) ||
        !(min_terminate_step_length >= 0.0) || !std::isfinite(min_terminate_step_length)) {
        return fail("step length thresholds must be non-negative and finite");
    }
    if (!(static_regularization_constant >= 0.0) ||
        !std::isfinite(static_regularization_constant) ||
        !(static_regularization_proportional >= 0.0) ||
        !std::isfinite(static_regularization_proportional) ||
        !(dynamic_regularization_eps >= 0.0) || !std::isfinite(dynamic_regularization_eps) ||
        !(dynamic_regularization_delta >= 0.0) || !std::isfinite(dynamic_regularization_delta)) {
        return fail("regularization parameters must be non-negative and finite");
    }
    if (!(iterative_refinement_reltol >= 0.0) || !std::isfinite(iterative_refinement_reltol) ||
        !(iterative_refinement_abstol >= 0.0) || !std::isfinite(iterative_refinement_abstol) ||
        !(iterative_refinement_stop_ratio > 0.0) ||
        !std::isfinite(iterative_refinement_stop_ratio)) {
        return fail(
            "iterative refinement parameters must be non-negative (stop_ratio > 0) and finite");
    }
    if (!(warm_start_shift_scale > 0.0) || !std::isfinite(warm_start_shift_scale)) {
        return fail("warm_start_shift_scale must be finite and positive");
    }
    if (max_threads > 256) {
        return fail("max_threads exceeds maximum supported threads (256)");
    }
    return {};
}

std::expected<void, SolverError> Settings::validate_as_update(const Settings& previous) const {
    auto valid = validate();
    if (!valid) return valid;
    auto check = [&](bool equal, const char* name) -> std::expected<void, SolverError> {
        if (!equal) {
            return std::unexpected(
                SolverError(SolverErrorCode::ImmutableSetting,
                            std::string("Attempt to modify immutable setting \"") + name + "\""));
        }
        return {};
    };
    if (auto r = check(equilibrate_enable == previous.equilibrate_enable, "equilibrate_enable");
        !r) {
        return r;
    }
    if (auto r =
            check(equilibrate_max_iter == previous.equilibrate_max_iter, "equilibrate_max_iter");
        !r) {
        return r;
    }
    if (auto r = check(equilibrate_min_scaling == previous.equilibrate_min_scaling,
                       "equilibrate_min_scaling");
        !r) {
        return r;
    }
    if (auto r = check(equilibrate_max_scaling == previous.equilibrate_max_scaling,
                       "equilibrate_max_scaling");
        !r) {
        return r;
    }
    if (auto r = check(max_threads == previous.max_threads, "max_threads"); !r) return r;
    if (auto r = check(direct_kkt_solver == previous.direct_kkt_solver, "direct_kkt_solver"); !r) {
        return r;
    }
    if (auto r = check(presolve_enable == previous.presolve_enable, "presolve_enable"); !r) {
        return r;
    }
    if (auto r = check(input_sparse_dropzeros == previous.input_sparse_dropzeros,
                       "input_sparse_dropzeros");
        !r) {
        return r;
    }
    return {};
}

// ---------------------------------------------------------------------------
// Solver implementation
// ---------------------------------------------------------------------------

struct DefaultSolver::Impl {
    ProblemData data;
    CompositeCone cones;
    Variables variables, step_lhs, step_rhs, prev_vars;
    Residuals residuals;
    std::unique_ptr<KKTSystem> kktsystem;
    Info info;
    Solution solution;
    Settings settings;
    std::function<bool(const Info&)> callback;
    std::unique_ptr<ThreadPool> pool;
    bool pool_initialized = false;
    std::vector<double> warm_x_, warm_s_, warm_z_;
    bool has_warm_x_ = false;
    bool has_warm_s_ = false;
    bool has_warm_z_ = false;
    bool in_solve = false;

    struct SolveGuard {
        bool& flag;
        explicit SolveGuard(bool& f) noexcept : flag(f) { flag = true; }
        ~SolveGuard() { flag = false; }
        SolveGuard(const SolveGuard&) = delete;
        SolveGuard& operator=(const SolveGuard&) = delete;
    };

    using Clock = std::chrono::steady_clock;
    static double seconds_since(Clock::time_point t0) {
        return std::chrono::duration<double>(Clock::now() - t0).count();
    }

    void ensure_pool() {
        if (pool_initialized) return;
        const unsigned nthreads =
            settings.max_threads != 0 ? settings.max_threads : ThreadPool::optimal_threads();
        if (nthreads <= 1) {
            pool_initialized = true;
            return;
        }
        const bool worth = cones.work_weight() >= 50000 || cones.numel() >= 32768;
        if (!worth) {
            pool_initialized = true;
            return;
        }
        try {
            auto created = std::make_unique<ThreadPool>(nthreads);
            pool = std::move(created);
            cones.set_thread_pool(pool.get());
            pool_initialized = true;
        } catch (const std::system_error&) {
            pool_initialized = true;
        } catch (const std::bad_alloc&) {
            pool_initialized = true;
        }
    }

    enum class CpKind : std::uint8_t { NoUpdate, Update, Fail };
    struct Checkpoint {
        CpKind kind = CpKind::NoUpdate;
        ScalingStrategy strategy = ScalingStrategy::PrimalDual;
    };

    double get_step_length(StepDirection direction, ScalingStrategy scaling) {
        double alpha = variables.calc_step_length(step_lhs, cones, settings, direction);
        if (!cones.is_symmetric() && direction == StepDirection::Combined &&
            scaling == ScalingStrategy::Dual) {
            const double step = settings.linesearch_backtrack_step;
            for (int k = 0; k < 50; ++k) {
                const double barrier = variables.barrier(step_lhs, alpha, cones);
                if (barrier < 1.0) break;
                alpha = step * alpha;
            }
        }
        return alpha;
    }

    Checkpoint checkpoint_insufficient_progress(ScalingStrategy scaling) {
        if (info.status != SolverStatus::InsufficientProgress) {
            return {.kind = CpKind::NoUpdate, .strategy = scaling};
        }
        detail::info_reset_to_prev_iterate(info, variables, prev_vars);
        residuals.update(variables, data);
        detail::info_update(info, data, variables, residuals, info.solve_time);
        if (!cones.is_symmetric() && scaling == ScalingStrategy::PrimalDual) {
            info.status = SolverStatus::Unsolved;
            return {.kind = CpKind::Update, .strategy = ScalingStrategy::Dual};
        }
        return {.kind = CpKind::Fail, .strategy = scaling};
    }

    Checkpoint checkpoint_numerical_error(bool is_kkt_solve_success, ScalingStrategy scaling) {
        if (is_kkt_solve_success) return {.kind = CpKind::NoUpdate, .strategy = scaling};
        if (!cones.is_symmetric() && scaling == ScalingStrategy::PrimalDual) {
            return {.kind = CpKind::Update, .strategy = ScalingStrategy::Dual};
        }
        info.status = SolverStatus::NumericalError;
        return {.kind = CpKind::Fail, .strategy = scaling};
    }

    Checkpoint checkpoint_small_step(double alpha, ScalingStrategy scaling) {
        if (!cones.is_symmetric() && scaling == ScalingStrategy::PrimalDual &&
            alpha < settings.min_switch_step_length) {
            return {.kind = CpKind::Update, .strategy = ScalingStrategy::Dual};
        }
        if (alpha <= std::max(0.0, settings.min_terminate_step_length)) {
            info.status = SolverStatus::InsufficientProgress;
            return {.kind = CpKind::Fail, .strategy = scaling};
        }
        return {.kind = CpKind::NoUpdate, .strategy = scaling};
    }

    bool checkpoint_is_scaling_success(bool is_scaling_success) {
        if (is_scaling_success) return true;
        info.status = SolverStatus::NumericalError;
        return false;
    }

    void finalize_solve(double setup_seconds, Clock::time_point t_solve_start,
                        std::size_t base_refactorizations, std::size_t base_refinements,
                        std::size_t base_regularizations) {
        (void)setup_seconds;
        const auto t0 = Clock::now();
        detail::info_post_process(info, residuals, settings);

        solution.status = info.status;
        const bool infeasible = is_infeasible(info.status);
        const double nan = std::numeric_limits<double>::quiet_NaN();
        solution.obj_val = infeasible ? nan : info.cost_primal;
        solution.obj_val_dual = infeasible ? nan : info.cost_dual;
        solution.iterations = info.iterations;
        solution.r_prim = info.res_primal;
        solution.r_dual = info.res_dual;

        variables.unscale(data, infeasible);
        capture_or_clear_warm_start(infeasible);
        if (data.presolver.has_value()) {
            data.presolver->reverse(solution.x, solution.z, solution.s, variables.x, variables.z,
                                    variables.s);
        } else {
            solution.x = variables.x;
            solution.z = variables.z;
            solution.s = variables.s;
        }
        info.timings.post_process += seconds_since(t0);

        const double solve_elapsed = seconds_since(t_solve_start);
        info.timings.solve = solve_elapsed;
        info.solve_time = info.timings.setup + solve_elapsed;
        solution.solve_time = info.solve_time;

        info.kkt_refactorizations = kktsystem->solver().refactorizations() - base_refactorizations;
        info.refinement_iterations = kktsystem->solver().refinement_iterations() - base_refinements;
        info.dynamic_regularizations =
            kktsystem->solver().dynamic_regularizations() - base_regularizations;
        info.linsolver = kktsystem->solver().linear_solver_info();
    }

    void solve() {
        if (in_solve) return;
        const SolveGuard guard(in_solve);
        ensure_pool();

        const auto t_solve_start = Clock::now();
        const double setup_seconds = info.timings.setup;

        print_banner(std::cout, settings);
        print_configuration(std::cout, settings, data.n, data.m, data.P, data.A, data.cones);
        if (settings.verbose) print_status_header(std::cout);

        const auto& solver_impl = kktsystem->solver();
        const std::size_t base_refactorizations = solver_impl.refactorizations();
        const std::size_t base_refinements = solver_impl.refinement_iterations();
        const std::size_t base_regularizations = solver_impl.dynamic_regularizations();

        const bool try_warm = settings.warm_start_enable && has_warm_x_;
        (void)run_ip_solve(try_warm, setup_seconds, t_solve_start);
        if (try_warm && (is_errored(info.status) ||
                         (info.status == SolverStatus::MaxIterations && settings.max_iter > 0))) {
            // Fall back to a fresh cold start when warm-starting errors or stalls.
            const double warm_start_time = info.timings.default_start + info.timings.ip_iterations;
            (void)run_ip_solve(false, setup_seconds, t_solve_start);
            info.timings.default_start += warm_start_time;
        }

        finalize_solve(setup_seconds, t_solve_start, base_refactorizations, base_refinements,
                       base_regularizations);
        print_footer(std::cout, settings, info);
    }

    double run_ip_solve(bool use_warm_start, double setup_seconds,
                        Clock::time_point t_solve_start) {
        const std::size_t base_refactorizations = kktsystem->solver().refactorizations();
        const std::size_t base_refinements = kktsystem->solver().refinement_iterations();
        const std::size_t base_regularizations = kktsystem->solver().dynamic_regularizations();
        detail::info_reset(info);
        auto elapsed_total = [&]() { return setup_seconds + seconds_since(t_solve_start); };

        std::uint32_t iter = 0;
        double sigma = 1.0;
        double alpha = 0.0;
        double mu = 0.0;

        {
            const auto t0 = Clock::now();
            if (use_warm_start) {
                cones.set_identity_scaling();
                variables.warm_initialization(data, cones, residuals, settings, warm_x_, warm_s_,
                                              has_warm_s_, warm_z_, has_warm_z_);
            } else if (cones.is_symmetric()) {
                cones.set_identity_scaling();
                const bool init_ok = kktsystem->update(data, cones, settings) &&
                                     kktsystem->solve_initial_point(variables, data, settings);
                if (!init_ok) {
                    variables.unit_initialization(cones);
                    residuals.update(variables, data);
                    detail::info_update(info, data, variables, residuals, elapsed_total());
                    info.status = SolverStatus::NumericalError;
                    info.timings.default_start += seconds_since(t0);
                    return 0.0;
                }
                variables.symmetric_initialization(cones);
            } else {
                variables.unit_initialization(cones);
            }
            info.timings.default_start += seconds_since(t0);
        }

        ScalingStrategy scaling = cones.allows_primal_dual_scaling() ? ScalingStrategy::PrimalDual
                                                                     : ScalingStrategy::Dual;

        double pending_res = 0.0, pending_scale = 0.0, pending_kktu = 0.0, pending_kkts = 0.0,
               pending_step = 0.0;
        const auto t_ip_start = Clock::now();

        for (;;) {
            {
                const auto t0 = Clock::now();
                residuals.update(variables, data);
                const double d = seconds_since(t0);
                info.timings.residuals += d;
                pending_res += d;
            }
            mu = variables.calc_mu(residuals, cones);
            detail::info_save_scalars(info, mu, alpha, sigma, iter);
            detail::info_update(info, data, variables, residuals, elapsed_total());

            if (settings.collect_iteration_trace) {
                IterationRecord rec;
                rec.iter = iter;
                rec.mu = info.mu;
                rec.sigma = info.sigma;
                rec.step_length = info.step_length;
                rec.cost_primal = info.cost_primal;
                rec.cost_dual = info.cost_dual;
                rec.res_primal = info.res_primal;
                rec.res_dual = info.res_dual;
                rec.res_primal_inf = info.res_primal_inf;
                rec.res_dual_inf = info.res_dual_inf;
                rec.gap_abs = info.gap_abs;
                rec.gap_rel = info.gap_rel;
                rec.ktratio = info.ktratio;
                rec.time_residuals = pending_res;
                rec.time_scale_cones = pending_scale;
                rec.time_kkt_update = pending_kktu;
                rec.time_kkt_solve = pending_kkts;
                rec.time_step_length = pending_step;
                info.trace.push_back(rec);
            }
            pending_res = pending_scale = pending_kktu = pending_kkts = pending_step = 0.0;

            if (settings.verbose) print_status_line(std::cout, info);

            auto cb = callback;
            if (cb) {
                bool stop = false;
                try {
                    stop = cb(static_cast<const Info&>(info));
                } catch (...) {
                    info.status = SolverStatus::CallbackTerminated;
                    finalize_solve(setup_seconds, t_solve_start, base_refactorizations,
                                   base_refinements, base_regularizations);
                    throw;
                }
                if (stop) {
                    info.status = SolverStatus::CallbackTerminated;
                    break;
                }
            }

            const bool is_done = detail::info_check_termination(info, residuals, settings, iter);
            if (is_done) {
                const Checkpoint cp = checkpoint_insufficient_progress(scaling);
                if (cp.kind == CpKind::Update) {
                    scaling = cp.strategy;
                    continue;
                }
                break;
            }

            // Update scalings.
            {
                const auto t0 = Clock::now();
                const bool is_scaling_success = variables.scale_cones(cones, mu, scaling);
                const double d = seconds_since(t0);
                info.timings.scale_cones += d;
                pending_scale = d;
                if (!checkpoint_is_scaling_success(is_scaling_success)) break;
            }

            ++iter;

            bool is_kkt_solve_success;
            {
                const auto t0 = Clock::now();
                is_kkt_solve_success = kktsystem->update(data, cones, settings);
                const double d = seconds_since(t0);
                info.timings.kkt_update += d;
                pending_kktu = d;
                ++info.kkt_updates;
                info.max_diagonal_regularizer = std::max(
                    info.max_diagonal_regularizer, kktsystem->solver().diagonal_regularizer());
            }

            // Affine step.
            {
                const auto t0 = Clock::now();
                step_rhs.affine_step_rhs(residuals, variables, cones);
                const double d = seconds_since(t0);
                info.timings.residuals += d;
                pending_res += d;
            }
            {
                const auto t0 = Clock::now();
                is_kkt_solve_success = is_kkt_solve_success &&
                                       kktsystem->solve(step_lhs, step_rhs, data, variables, cones,
                                                        StepDirection::Affine, settings);
                const double d = seconds_since(t0);
                info.timings.kkt_solve += d;
                pending_kkts = d;
            }

            if (is_kkt_solve_success) {
                {
                    const auto t0 = Clock::now();
                    alpha = get_step_length(StepDirection::Affine, scaling);
                    sigma = (1.0 - alpha) * (1.0 - alpha) * (1.0 - alpha);
                    const double d = seconds_since(t0);
                    info.timings.step_length += d;
                    pending_step = d;
                }
                const double m_corr = iter > 1 ? 1.0 : alpha;
                step_rhs.combined_step_rhs(residuals, variables, cones, step_lhs, sigma, mu,
                                           m_corr);
                {
                    const auto t0 = Clock::now();
                    is_kkt_solve_success =
                        kktsystem->solve(step_lhs, step_rhs, data, variables, cones,
                                         StepDirection::Combined, settings);
                    const double d = seconds_since(t0);
                    info.timings.kkt_solve += d;
                    pending_kkts += d;
                }
            }

            {
                const Checkpoint cp = checkpoint_numerical_error(is_kkt_solve_success, scaling);
                if (cp.kind == CpKind::Update) {
                    alpha = 0.0;
                    scaling = cp.strategy;
                    continue;
                }
                if (cp.kind == CpKind::Fail) {
                    alpha = 0.0;
                    break;
                }
            }

            {
                const auto t0 = Clock::now();
                alpha = get_step_length(StepDirection::Combined, scaling);
                const double d = seconds_since(t0);
                info.timings.step_length += d;
                pending_step += d;
            }

            {
                const Checkpoint cp = checkpoint_small_step(alpha, scaling);
                if (cp.kind == CpKind::Update) {
                    alpha = 0.0;
                    scaling = cp.strategy;
                    continue;
                }
                if (cp.kind == CpKind::Fail) {
                    alpha = 0.0;
                    break;
                }
            }

            detail::info_save_prev_iterate(info, variables, prev_vars);
            variables.add_step(step_lhs, alpha);
        }
        info.timings.ip_iterations = seconds_since(t_ip_start);

        if (alpha == 0.0 && iter > info.iterations) {
            detail::info_save_scalars(info, mu, alpha, sigma, iter);
            if (settings.verbose) print_status_line(std::cout, info);
        }
        return alpha;
    }

    void clear_warm_start() {
        has_warm_x_ = false;
        has_warm_s_ = false;
        has_warm_z_ = false;
    }

    void capture_or_clear_warm_start(bool infeasible) {
        const bool converged =
            info.status == SolverStatus::Solved || info.status == SolverStatus::AlmostSolved;
        if (!infeasible && converged && info.ktratio <= 1.0 && simd::all_finite(variables.x) &&
            simd::all_finite(variables.s) && simd::all_finite(variables.z)) {
            warm_x_.assign(variables.x.begin(), variables.x.end());
            warm_s_.assign(variables.s.begin(), variables.s.end());
            warm_z_.assign(variables.z.begin(), variables.z.end());
            has_warm_x_ = true;
            has_warm_s_ = true;
            has_warm_z_ = true;
        } else {
            clear_warm_start();
        }
    }

    std::expected<void, SolverError> set_warm_start(std::span<const double> x,
                                                    std::span<const double> s,
                                                    std::span<const double> z) {
        if (in_solve) {
            return std::unexpected(SolverError(SolverErrorCode::DataUpdateNotAllowed,
                                               "warm start cannot be modified during solve()"));
        }
        const std::size_t n_user = data.n;
        const std::size_t m_user = data.user_constraints();
        if (x.size() != n_user) {
            return std::unexpected(SolverError(SolverErrorCode::BadInputData,
                                               "incompatible dimension for warm-start x"));
        }
        if (!s.empty() && s.size() != m_user) {
            return std::unexpected(SolverError(SolverErrorCode::BadInputData,
                                               "incompatible dimension for warm-start s"));
        }
        if (!z.empty() && z.size() != m_user) {
            return std::unexpected(SolverError(SolverErrorCode::BadInputData,
                                               "incompatible dimension for warm-start z"));
        }
        if (!simd::all_finite(x) || !simd::all_finite(s) || !simd::all_finite(z)) {
            return std::unexpected(SolverError(SolverErrorCode::BadInputData,
                                               "warm-start vectors must contain finite values"));
        }
        warm_x_.assign(x.begin(), x.end());
        if (!s.empty()) {
            if (data.presolver.has_value()) {
                warm_s_ = data.presolver->reduce_vector(s);
            } else {
                warm_s_.assign(s.begin(), s.end());
            }
            has_warm_s_ = true;
        } else {
            warm_s_.resize(data.m);
            has_warm_s_ = false;
        }
        if (!z.empty()) {
            if (data.presolver.has_value()) {
                warm_z_ = data.presolver->reduce_vector(z);
            } else {
                warm_z_.assign(z.begin(), z.end());
            }
            has_warm_z_ = true;
        } else {
            warm_z_.resize(data.m);
            has_warm_z_ = false;
        }
        has_warm_x_ = true;
        return {};
    }

    // -----------------------------------------------------------------------
    // Data updating
    // -----------------------------------------------------------------------

    std::expected<void, SolverError> check_data_update_allowed() const {
        if (in_solve) {
            return std::unexpected(SolverError(SolverErrorCode::DataUpdateNotAllowed,
                                               "Data updates are not allowed during solve()"));
        }
        if (data.is_presolved()) {
            return std::unexpected(
                SolverError(SolverErrorCode::DataUpdateNotAllowed,
                            "Data updates are not allowed when presolver is active"));
        }
        if (data.is_dropped_zeros()) {
            return std::unexpected(
                SolverError(SolverErrorCode::DataUpdateNotAllowed,
                            "Data updates are not allowed if structural zeros have been dropped"));
        }
        return {};
    }

    std::expected<void, SolverError> validate_full_update(std::size_t expected_len,
                                                          std::span<const double> values,
                                                          const char* incompatible_msg,
                                                          const char* nonfinite_msg) const {
        if (values.empty()) return {};
        if (auto ok = check_data_update_allowed(); !ok) return ok;
        if (values.size() != expected_len) {
            return std::unexpected(SolverError(SolverErrorCode::BadInputData, incompatible_msg));
        }
        if (!simd::all_finite(values)) {
            return std::unexpected(SolverError(SolverErrorCode::BadInputData, nonfinite_msg));
        }
        return {};
    }

    std::expected<void, SolverError> validate_partial_update(std::size_t expected_len,
                                                             std::span<const std::size_t> indices,
                                                             std::span<const double> values,
                                                             const char* nonfinite_msg,
                                                             const char* oob_msg) const {
        if (indices.size() != values.size()) {
            return std::unexpected(SolverError(SolverErrorCode::BadInputData,
                                               "indices and values have incompatible dimensions"));
        }
        if (indices.empty()) return {};
        if (auto ok = check_data_update_allowed(); !ok) return ok;
        if (!simd::all_finite(values)) {
            return std::unexpected(SolverError(SolverErrorCode::BadInputData, nonfinite_msg));
        }
        for (const std::size_t idx : indices) {
            if (idx >= expected_len) {
                return std::unexpected(SolverError(SolverErrorCode::BadInputData, oob_msg));
            }
        }
        return {};
    }

    void apply_P_values(std::span<const double> values) {
        if (values.empty()) return;
        std::copy(values.begin(), values.end(), data.P.nzval.begin());
        data.P.lrscale(data.equilibration.d, data.equilibration.d);
        data.P.scale(data.equilibration.c);
        kktsystem->update_P(data.P);
    }

    void apply_A_values(std::span<const double> values) {
        if (values.empty()) return;
        std::copy(values.begin(), values.end(), data.A.nzval.begin());
        data.A.lrscale(data.equilibration.e, data.equilibration.d);
        kktsystem->update_A(data.A);
    }

    void apply_q_values(std::span<const double> values) {
        if (values.empty()) return;
        std::copy(values.begin(), values.end(), data.q.begin());
        simd::hadamard(data.q, data.equilibration.d);
        simd::scale(data.q, data.equilibration.c);
        data.clear_normq();
    }

    void apply_b_values(std::span<const double> values) {
        if (values.empty()) return;
        std::copy(values.begin(), values.end(), data.b.begin());
        simd::hadamard(data.b, data.equilibration.e);
        data.clear_normb();
    }

    std::expected<void, SolverError> update_P_values(std::span<const double> values) {
        if (auto ok =
                validate_full_update(data.P.nnz(), values, "incompatible dimension for P update",
                                     "P update contains non-finite values");
            !ok) {
            return ok;
        }
        apply_P_values(values);
        return {};
    }

    std::expected<void, SolverError> update_A_values(std::span<const double> values) {
        if (auto ok =
                validate_full_update(data.A.nnz(), values, "incompatible dimension for A update",
                                     "A update contains non-finite values");
            !ok) {
            return ok;
        }
        apply_A_values(values);
        return {};
    }

    std::expected<void, SolverError> update_q_values(std::span<const double> values) {
        if (auto ok =
                validate_full_update(data.q.size(), values, "incompatible dimension for q update",
                                     "q update contains non-finite values");
            !ok) {
            return ok;
        }
        apply_q_values(values);
        return {};
    }

    std::expected<void, SolverError> update_b_values(std::span<const double> values) {
        if (auto ok =
                validate_full_update(data.b.size(), values, "incompatible dimension for b update",
                                     "b update contains non-finite values");
            !ok) {
            return ok;
        }
        apply_b_values(values);
        return {};
    }

    std::expected<void, SolverError> update_data_values(std::span<const double> P,
                                                        std::span<const double> q,
                                                        std::span<const double> A,
                                                        std::span<const double> b) {
        if (auto ok = validate_full_update(data.P.nnz(), P, "incompatible dimension for P update",
                                           "P update contains non-finite values");
            !ok) {
            return ok;
        }
        if (auto ok = validate_full_update(data.q.size(), q, "incompatible dimension for q update",
                                           "q update contains non-finite values");
            !ok) {
            return ok;
        }
        if (auto ok = validate_full_update(data.A.nnz(), A, "incompatible dimension for A update",
                                           "A update contains non-finite values");
            !ok) {
            return ok;
        }
        if (auto ok = validate_full_update(data.b.size(), b, "incompatible dimension for b update",
                                           "b update contains non-finite values");
            !ok) {
            return ok;
        }
        apply_P_values(P);
        apply_q_values(q);
        apply_A_values(A);
        apply_b_values(b);
        return {};
    }

    std::expected<void, SolverError> update_P_partial(std::span<const std::size_t> indices,
                                                      std::span<const double> values) {
        if (auto ok = validate_partial_update(data.P.nnz(), indices, values,
                                              "P update contains non-finite values",
                                              "P update index out of range");
            !ok) {
            return ok;
        }
        if (indices.empty()) return {};
        const auto& eq = data.equilibration;
        for (std::size_t i = 0; i < indices.size(); ++i) {
            const std::size_t idx = indices[i];
            const auto [row, col] = data.P.index_to_coord(idx);
            data.P.nzval[idx] = eq.d[row] * eq.d[col] * eq.c * values[i];
        }
        kktsystem->update_P(data.P);
        return {};
    }

    std::expected<void, SolverError> update_A_partial(std::span<const std::size_t> indices,
                                                      std::span<const double> values) {
        if (auto ok = validate_partial_update(data.A.nnz(), indices, values,
                                              "A update contains non-finite values",
                                              "A update index out of range");
            !ok) {
            return ok;
        }
        if (indices.empty()) return {};
        const auto& eq = data.equilibration;
        for (std::size_t i = 0; i < indices.size(); ++i) {
            const std::size_t idx = indices[i];
            const auto [row, col] = data.A.index_to_coord(idx);
            data.A.nzval[idx] = eq.e[row] * eq.d[col] * values[i];
        }
        kktsystem->update_A(data.A);
        return {};
    }

    std::expected<void, SolverError> update_q_partial(std::span<const std::size_t> indices,
                                                      std::span<const double> values) {
        if (auto ok = validate_partial_update(data.q.size(), indices, values,
                                              "q update contains non-finite values",
                                              "q update index out of range");
            !ok) {
            return ok;
        }
        if (indices.empty()) return {};
        for (std::size_t i = 0; i < indices.size(); ++i) {
            const std::size_t idx = indices[i];
            data.q[idx] = values[i] * data.equilibration.d[idx] * data.equilibration.c;
        }
        data.clear_normq();
        return {};
    }

    std::expected<void, SolverError> update_b_partial(std::span<const std::size_t> indices,
                                                      std::span<const double> values) {
        if (auto ok = validate_partial_update(data.b.size(), indices, values,
                                              "b update contains non-finite values",
                                              "b update index out of range");
            !ok) {
            return ok;
        }
        if (indices.empty()) return {};
        for (std::size_t i = 0; i < indices.size(); ++i) {
            const std::size_t idx = indices[i];
            data.b[idx] = values[i] * data.equilibration.e[idx];
        }
        data.clear_normb();
        return {};
    }
};

// ---------------------------------------------------------------------------
// DefaultSolver public interface
// ---------------------------------------------------------------------------

namespace {

std::expected<void, SolverError> check_dimensions(const CscMatrix& P, std::span<const double> q,
                                                  const CscMatrix& A, std::span<const double> b,
                                                  std::span<const ConeSpec> cones) {
    const std::size_t m = b.size();
    const std::size_t n = q.size();

    if (m != A.nrows) {
        return std::unexpected(
            SolverError(SolverErrorCode::BadInputData, "A and b incompatible dimensions"));
    }
    if (n != A.ncols) {
        return std::unexpected(
            SolverError(SolverErrorCode::BadInputData, "A and q incompatible dimensions"));
    }
    if (n != P.ncols) {
        return std::unexpected(
            SolverError(SolverErrorCode::BadInputData, "P and q incompatible dimensions"));
    }
    if (!P.is_square()) {
        return std::unexpected(SolverError(SolverErrorCode::BadInputData, "P not square"));
    }
    if (!P.check_format() || !A.check_format()) {
        return std::unexpected(
            SolverError(SolverErrorCode::BadInputData, "Sparse matrix format is invalid"));
    }
    if (!simd::all_finite(P.nzval) || !simd::all_finite(q) || !simd::all_finite(A.nzval)) {
        return std::unexpected(
            SolverError(SolverErrorCode::BadInputData, "Input data contains non-finite values"));
    }
    std::size_t offset = 0;
    for (const ConeSpec& c : cones) {
        if (c.type == ConeType::Power &&
            !(c.alpha > 0.0 && c.alpha < 1.0)) {  // NOLINT(readability-simplify-boolean-expr)
            return std::unexpected(SolverError(SolverErrorCode::BadInputData,
                                               "PowerCone exponent must lie in (0, 1)"));
        }
        if (c.type == ConeType::GenPower) {
            if (c.alphas.empty() || c.dim2 == 0) {
                return std::unexpected(SolverError(SolverErrorCode::BadInputData,
                                                   "GenPowerCone requires alphas and dim2 > 0"));
            }
            double sum = 0.0;
            for (double a : c.alphas) {
                if (!(a > 0.0) || !std::isfinite(a)) {
                    return std::unexpected(SolverError(SolverErrorCode::BadInputData,
                                                       "GenPowerCone alphas must be positive"));
                }
                sum += a;
            }
            if (!std::isfinite(sum) || std::abs(1.0 - sum) > 1e-10) {
                return std::unexpected(SolverError(SolverErrorCode::BadInputData,
                                                   "GenPowerCone alphas must sum to 1"));
            }
        }
        const std::optional<std::size_t> cnum_opt = c.checked_numel();
        if (!cnum_opt.has_value()) {
            return std::unexpected(
                SolverError(SolverErrorCode::BadInputData, "Cone dimension overflow"));
        }
        const std::size_t cnum = *cnum_opt;
        if (c.type == ConeType::PsdTriangle &&
            !ConeSpec::checked_triangular_number(cnum).has_value()) {
            return std::unexpected(SolverError(SolverErrorCode::BadInputData,
                                               "PSD cone dimension exceeds memory limits"));
        }
        if (cnum > m - offset) {
            return std::unexpected(
                SolverError(SolverErrorCode::BadInputData,
                            "Constraint dimensions inconsistent with size of cones"));
        }
        for (std::size_t k = 0; k < cnum; ++k) {
            const double bv = b[offset + k];
            const bool allow_pos_inf = (c.type == ConeType::Nonnegative);
            if (std::isnan(bv) || bv == -kInf || (!allow_pos_inf && !std::isfinite(bv))) {
                return std::unexpected(
                    SolverError(SolverErrorCode::BadInputData,
                                "Input vector b contains invalid non-finite values"));
            }
        }
        offset += cnum;
    }
    if (offset != m) {
        return std::unexpected(
            SolverError(SolverErrorCode::BadInputData,
                        "Constraint dimensions inconsistent with size of cones"));
    }
    return {};
}

}  // namespace

std::expected<DefaultSolver, SolverError> DefaultSolver::create(
    const CscMatrix& P, std::span<const double> q, const CscMatrix& A, std::span<const double> b,
    std::span<const ConeSpec> cones, Settings settings) {
    auto valid_settings = settings.validate();
    if (!valid_settings) return std::unexpected(valid_settings.error());
    auto dims = check_dimensions(P, q, A, b, cones);
    if (!dims) return std::unexpected(dims.error());

    try {
        const auto t_setup0 = std::chrono::steady_clock::now();
        auto impl = std::make_unique<Impl>();
        impl->settings = settings;

        auto data_exp = ProblemData::create(P, q, A, b, cones, settings, &impl->info.timings);
        if (!data_exp) return std::unexpected(data_exp.error());
        impl->data = std::move(*data_exp);

        impl->cones = CompositeCone(impl->data.cones);
        if (impl->cones.numel() != impl->data.m) {
            return std::unexpected(
                SolverError(SolverErrorCode::BadInputData,
                            "Constraint dimensions inconsistent with size of cones"));
        }

        const std::size_t n = impl->data.n;
        const std::size_t m = impl->data.m;
        impl->variables = Variables(n, m);
        impl->step_lhs = Variables(n, m);
        impl->step_rhs = Variables(n, m);
        impl->prev_vars = Variables(n, m);
        impl->residuals = Residuals(n, m);

        {
            const auto t0 = std::chrono::steady_clock::now();
            impl->data.equilibrate(impl->cones, settings);
            impl->info.timings.equilibration += Impl::seconds_since(t0);
        }
        {
            const auto t0 = std::chrono::steady_clock::now();
            impl->kktsystem = std::make_unique<KKTSystem>(impl->data, impl->cones, settings);
            if (!impl->kktsystem->solver().is_initialized()) {
                return std::unexpected(SolverError(SolverErrorCode::BadInputData,
                                                   "KKT symbolic initialization failed"));
            }
            impl->info.timings.kkt_init += Impl::seconds_since(t0);
        }
        impl->info.linsolver = impl->kktsystem->solver().linear_solver_info();

        const std::size_t m_user = impl->data.user_constraints();
        impl->solution = Solution{};
        impl->solution.x.assign(n, 0.0);
        impl->solution.z.assign(m_user, 0.0);
        impl->solution.s.assign(m_user, 0.0);
        impl->solution.status = SolverStatus::Unsolved;
        impl->solution.obj_val = std::numeric_limits<double>::quiet_NaN();
        impl->solution.obj_val_dual = std::numeric_limits<double>::quiet_NaN();

        impl->info.timings.setup = Impl::seconds_since(t_setup0);
        return DefaultSolver(std::move(impl));
    } catch (const std::bad_alloc&) {
        return std::unexpected(SolverError(SolverErrorCode::BadInputData,
                                           "Memory allocation failed while creating solver"));
    } catch (const std::length_error&) {
        return std::unexpected(
            SolverError(SolverErrorCode::BadInputData, "Problem size exceeds container limits"));
    }
}

DefaultSolver::DefaultSolver(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
DefaultSolver::DefaultSolver(DefaultSolver&&) noexcept = default;
DefaultSolver& DefaultSolver::operator=(DefaultSolver&&) noexcept = default;
DefaultSolver::~DefaultSolver() = default;

void DefaultSolver::solve() {
    if (!impl_) return;
    impl_->solve();
}

const Solution& DefaultSolver::solution() const {
    static const Solution kEmpty{};
    return impl_ ? impl_->solution : kEmpty;
}
const Info& DefaultSolver::info() const {
    static const Info kEmpty{};
    return impl_ ? impl_->info : kEmpty;
}
const Settings& DefaultSolver::settings() const {
    static const Settings kEmpty{};
    return impl_ ? impl_->settings : kEmpty;
}

std::expected<void, SolverError> DefaultSolver::update_settings(const Settings& settings) {
    if (!impl_) {
        return std::unexpected(
            SolverError(SolverErrorCode::BadInputData, "solver has been moved from"));
    }
    if (impl_->in_solve) {
        return std::unexpected(SolverError(SolverErrorCode::DataUpdateNotAllowed,
                                           "settings cannot be modified during solve()"));
    }
    auto valid = settings.validate_as_update(impl_->settings);
    if (!valid) return valid;
    impl_->settings = settings;
    impl_->kktsystem->solver().update_settings(settings);
    return {};
}

std::expected<void, SolverError> DefaultSolver::update_P(std::span<const double> values) {
    if (!impl_) {
        return std::unexpected(
            SolverError(SolverErrorCode::BadInputData, "solver has been moved from"));
    }
    return impl_->update_P_values(values);
}
std::expected<void, SolverError> DefaultSolver::update_q(std::span<const double> values) {
    if (!impl_) {
        return std::unexpected(
            SolverError(SolverErrorCode::BadInputData, "solver has been moved from"));
    }
    return impl_->update_q_values(values);
}
std::expected<void, SolverError> DefaultSolver::update_A(std::span<const double> values) {
    if (!impl_) {
        return std::unexpected(
            SolverError(SolverErrorCode::BadInputData, "solver has been moved from"));
    }
    return impl_->update_A_values(values);
}
std::expected<void, SolverError> DefaultSolver::update_b(std::span<const double> values) {
    if (!impl_) {
        return std::unexpected(
            SolverError(SolverErrorCode::BadInputData, "solver has been moved from"));
    }
    return impl_->update_b_values(values);
}

std::expected<void, SolverError> DefaultSolver::update_data(std::span<const double> P,
                                                            std::span<const double> q,
                                                            std::span<const double> A,
                                                            std::span<const double> b) {
    if (!impl_) {
        return std::unexpected(
            SolverError(SolverErrorCode::BadInputData, "solver has been moved from"));
    }
    return impl_->update_data_values(P, q, A, b);
}

std::expected<void, SolverError> DefaultSolver::update_P(std::span<const std::size_t> indices,
                                                         std::span<const double> values) {
    if (!impl_) {
        return std::unexpected(
            SolverError(SolverErrorCode::BadInputData, "solver has been moved from"));
    }
    return impl_->update_P_partial(indices, values);
}
std::expected<void, SolverError> DefaultSolver::update_q(std::span<const std::size_t> indices,
                                                         std::span<const double> values) {
    if (!impl_) {
        return std::unexpected(
            SolverError(SolverErrorCode::BadInputData, "solver has been moved from"));
    }
    return impl_->update_q_partial(indices, values);
}
std::expected<void, SolverError> DefaultSolver::update_A(std::span<const std::size_t> indices,
                                                         std::span<const double> values) {
    if (!impl_) {
        return std::unexpected(
            SolverError(SolverErrorCode::BadInputData, "solver has been moved from"));
    }
    return impl_->update_A_partial(indices, values);
}
std::expected<void, SolverError> DefaultSolver::update_b(std::span<const std::size_t> indices,
                                                         std::span<const double> values) {
    if (!impl_) {
        return std::unexpected(
            SolverError(SolverErrorCode::BadInputData, "solver has been moved from"));
    }
    return impl_->update_b_partial(indices, values);
}

bool DefaultSolver::is_data_update_allowed() const {
    return impl_ && impl_->check_data_update_allowed().has_value();
}

void DefaultSolver::set_termination_callback(std::function<bool(const Info&)> callback) {
    if (!impl_) return;
    impl_->callback = std::move(callback);
}

std::expected<void, SolverError> DefaultSolver::set_warm_start(std::span<const double> x,
                                                               std::span<const double> s,
                                                               std::span<const double> z) {
    if (!impl_) {
        return std::unexpected(
            SolverError(SolverErrorCode::BadInputData, "solver has been moved from"));
    }
    return impl_->set_warm_start(x, s, z);
}

void DefaultSolver::clear_warm_start() {
    if (!impl_ || impl_->in_solve) return;
    impl_->clear_warm_start();
}

bool DefaultSolver::has_warm_start() const {
    return impl_ && impl_->has_warm_x_;
}

std::size_t DefaultSolver::num_variables() const {
    return impl_ ? impl_->data.n : 0;
}
std::size_t DefaultSolver::num_constraints() const {
    return impl_ ? impl_->data.user_constraints() : 0;
}

}  // namespace clarabel
