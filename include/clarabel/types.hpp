#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

namespace clarabel {

enum class SolverStatus : std::uint8_t {
    Unsolved = 0,
    Solved,
    PrimalInfeasible,
    DualInfeasible,
    AlmostSolved,
    AlmostPrimalInfeasible,
    AlmostDualInfeasible,
    MaxIterations,
    MaxTime,
    NumericalError,
    InsufficientProgress,
    CallbackTerminated,
};

inline constexpr bool is_infeasible(SolverStatus s) {
    return s == SolverStatus::PrimalInfeasible || s == SolverStatus::DualInfeasible ||
           s == SolverStatus::AlmostPrimalInfeasible || s == SolverStatus::AlmostDualInfeasible;
}

inline constexpr bool is_errored(SolverStatus s) {
    return s == SolverStatus::NumericalError || s == SolverStatus::InsufficientProgress;
}

inline constexpr const char* status_name(SolverStatus s) {
    switch (s) {
        case SolverStatus::Unsolved:
            return "Unsolved";
        case SolverStatus::Solved:
            return "Solved";
        case SolverStatus::PrimalInfeasible:
            return "PrimalInfeasible";
        case SolverStatus::DualInfeasible:
            return "DualInfeasible";
        case SolverStatus::AlmostSolved:
            return "AlmostSolved";
        case SolverStatus::AlmostPrimalInfeasible:
            return "AlmostPrimalInfeasible";
        case SolverStatus::AlmostDualInfeasible:
            return "AlmostDualInfeasible";
        case SolverStatus::MaxIterations:
            return "MaxIterations";
        case SolverStatus::MaxTime:
            return "MaxTime";
        case SolverStatus::NumericalError:
            return "NumericalError";
        case SolverStatus::InsufficientProgress:
            return "InsufficientProgress";
        case SolverStatus::CallbackTerminated:
            return "CallbackTerminated";
    }
    return "Unknown";
}

enum class StepDirection : std::uint8_t { Affine, Combined };
enum class ScalingStrategy : std::uint8_t { PrimalDual, Dual };
enum class PrimalOrDualCone : std::uint8_t { PrimalCone, DualCone };
enum class ConeType : std::uint8_t {
    Zero,
    Nonnegative,
    SecondOrder,
    Exponential,
    Power,
    GenPower,
    PsdTriangle,
};

enum class SolverErrorCode : std::uint8_t {
    BadInputData,
    SettingsError,
    ImmutableSetting,
    DataUpdateNotAllowed,
};

struct SolverError {
    SolverErrorCode code = SolverErrorCode::BadInputData;
    std::string message;

    SolverError() = default;
    SolverError(SolverErrorCode c, std::string msg) : code(c), message(std::move(msg)) {}
};

struct LinearSolverInfo {
    std::string name = "qdldl";
    std::size_t n = 0;
    std::size_t nnz_L = 0;
    std::size_t nnz_A = 0;
    std::size_t positive_inertia = 0;
    std::size_t regularize_count = 0;
    std::size_t amd_lnz = 0;
    std::size_t amd_n_dense = 0;
    std::size_t amd_n_cmp_a = 0;
    std::size_t amd_flops_ldl = 0;
};

}  // namespace clarabel
