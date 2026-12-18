#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "algebra/vecops.hpp"
#include "clarabel/cone.hpp"
#include "clarabel/csc.hpp"
#include "clarabel/info.hpp"
#include "clarabel/settings.hpp"
#include "clarabel/solution.hpp"
#include "clarabel/types.hpp"
#include "core/cones.hpp"
#include "kkt/direct_ldl.hpp"

namespace clarabel {

// ---------------------------------------------------------------------------
// Equilibration
// ---------------------------------------------------------------------------

struct EquilibrationData {
    std::vector<double> d, dinv, e, einv;
    double c = 1.0;
    EquilibrationData() = default;
    EquilibrationData(std::size_t n, std::size_t m);
};

// ---------------------------------------------------------------------------
// Presolver (removes nonnegative rows with infinite bounds)
// ---------------------------------------------------------------------------

class Presolver {
public:
    Presolver() = default;
    static std::optional<Presolver> make(std::span<const double> b, std::span<const ConeSpec> cones,
                                         double infbound);
    bool is_reduced() const { return reduced_; }
    std::size_t count_reduced() const { return mfull_ - mreduced_; }
    CscMatrix reduce_A(const CscMatrix& A) const;
    std::vector<double> reduce_b(std::span<const double> b) const;
    std::vector<double> reduce_vector(std::span<const double> v) const;
    std::vector<ConeSpec> reduce_cones(std::span<const ConeSpec> cones) const;
    void reverse(std::vector<double>& x, std::vector<double>& z, std::vector<double>& s,
                 std::span<const double> x_red, std::span<const double> z_red,
                 std::span<const double> s_red) const;

    std::size_t mfull() const { return mfull_; }
    std::size_t mreduced() const { return mreduced_; }
    double infbound() const { return infbound_; }

private:
    bool reduced_ = false;
    std::size_t mfull_ = 0;
    std::size_t mreduced_ = 0;
    double infbound_ = 1e20;
    std::vector<bool> keep_logical_;
};

// ---------------------------------------------------------------------------
// Problem data
// ---------------------------------------------------------------------------

struct ProblemData {
    CscMatrix P;
    std::vector<double> q;
    CscMatrix A;
    std::vector<double> b;
    std::vector<ConeSpec> cones;
    std::size_t n = 0;
    std::size_t m = 0;
    EquilibrationData equilibration;
    std::optional<double> normq;
    std::optional<double> normb;
    std::optional<Presolver> presolver;
    std::size_t dropped_zeros = 0;
    double infbound = 1e20;

    static std::expected<ProblemData, SolverError> create(
        const CscMatrix& P, std::span<const double> q, const CscMatrix& A,
        std::span<const double> b, std::span<const ConeSpec> cone_specs, const Settings& settings,
        Timings* timings);

    void equilibrate(const CompositeCone& cone_ops, const Settings& settings);
    double get_normq();
    double get_normb();
    void clear_normq() { normq.reset(); }
    void clear_normb() { normb.reset(); }
    bool is_presolved() const { return presolver.has_value(); }
    bool is_dropped_zeros() const { return dropped_zeros != 0; }
    std::size_t user_constraints() const { return presolver.has_value() ? presolver->mfull() : m; }
};

// ---------------------------------------------------------------------------
// Variables and residuals
// ---------------------------------------------------------------------------

struct Residuals;

struct Variables {
    std::vector<double> x, s, z;
    double tau = 1.0;
    double kappa = 1.0;

    Variables() = default;
    Variables(std::size_t n, std::size_t m);

    double calc_mu(const Residuals& residuals, const CompositeCone& cones) const;
    void affine_step_rhs(const Residuals& residuals, const Variables& variables,
                         CompositeCone& cones);
    void combined_step_rhs(const Residuals& residuals, const Variables& variables,
                           CompositeCone& cones, Variables& step, double sigma, double mu,
                           double m);
    double calc_step_length(const Variables& step, CompositeCone& cones, const Settings& settings,
                            StepDirection direction);
    void add_step(const Variables& step, double alpha);
    void symmetric_initialization(CompositeCone& cones);
    void unit_initialization(CompositeCone& cones);
    void warm_initialization(const ProblemData& data, CompositeCone& cones, Residuals& residuals,
                             const Settings& settings, std::span<const double> warm_x,
                             std::span<const double> warm_s, bool has_s,
                             std::span<const double> warm_z, bool has_z);
    void copy_from(const Variables& src);
    bool scale_cones(CompositeCone& cones, double mu, ScalingStrategy strategy);
    double barrier(const Variables& step, double alpha, CompositeCone& cones);
    void unscale(const ProblemData& data, bool is_infeasible);
};

struct Residuals {
    std::vector<double> rx, rz, rx_inf, rz_inf, Px;
    double rtau = 1.0;
    double dot_qx = 0.0;
    double dot_bz = 0.0;
    double dot_sz = 0.0;
    double dot_xPx = 0.0;

    Residuals() = default;
    Residuals(std::size_t n, std::size_t m);
    void update(const Variables& variables, const ProblemData& data);
};

// ---------------------------------------------------------------------------
// KKT system
// ---------------------------------------------------------------------------

class KKTSystem {
public:
    KKTSystem(const ProblemData& data, const CompositeCone& cones, const Settings& settings);
    bool update(const ProblemData& data, const CompositeCone& cones, const Settings& settings);
    bool solve(Variables& lhs, const Variables& rhs, const ProblemData& data,
               const Variables& variables, CompositeCone& cones, StepDirection direction,
               const Settings& settings);
    bool solve_initial_point(Variables& variables, const ProblemData& data,
                             const Settings& settings);
    void update_P(const CscMatrix& P);
    void update_A(const CscMatrix& A);
    DirectLDLKKTSolver& solver() { return *kktsolver_; }
    const DirectLDLKKTSolver& solver() const { return *kktsolver_; }

private:
    bool solve_constant_rhs(const ProblemData& data, const Settings& settings);

    std::unique_ptr<DirectLDLKKTSolver> kktsolver_;
    std::vector<double> x1_, z1_, x2_, z2_;
    std::vector<double> workx_, workz_, work_conic_;
    double const_tau_den_ = 0.0;
};

// ---------------------------------------------------------------------------
// Info helpers (implemented in src/solver/info.cpp)
// ---------------------------------------------------------------------------

namespace detail {

struct ConvergenceTolerances {
    double tol_gap_abs;
    double tol_gap_rel;
    double tol_feas;
    double tol_infeas_abs;
    double tol_infeas_rel;
    double tol_ktratio;
    SolverStatus solved_status;
    SolverStatus pinf_status;
    SolverStatus dinf_status;
};

void info_reset(Info& info);
void info_update(Info& info, ProblemData& data, const Variables& variables,
                 const Residuals& residuals, double elapsed_total);
bool info_check_termination(Info& info, const Residuals& residuals, const Settings& settings,
                            std::uint32_t iter);
void info_post_process(Info& info, const Residuals& residuals, const Settings& settings);
void info_save_prev_iterate(Info& info, const Variables& variables, Variables& prev);
void info_reset_to_prev_iterate(Info& info, Variables& variables, const Variables& prev);
void info_save_scalars(Info& info, double mu, double alpha, double sigma, std::uint32_t iter);

}  // namespace detail

}  // namespace clarabel
