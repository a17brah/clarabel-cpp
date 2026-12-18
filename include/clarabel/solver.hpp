#pragma once

#include <cstddef>
#include <expected>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "clarabel/cone.hpp"
#include "clarabel/csc.hpp"
#include "clarabel/info.hpp"
#include "clarabel/settings.hpp"
#include "clarabel/solution.hpp"

namespace clarabel {

// Default interior point conic solver for problems in the form
//
//     minimize    1/2 x' P x + q' x
//     subject to  A x + s = b,  s in K
//
// with P symmetric positive semidefinite (upper triangle supplied) and K a
// product of supported cones.
class DefaultSolver {
public:
    static std::expected<DefaultSolver, SolverError> create(
        const CscMatrix& P, std::span<const double> q, const CscMatrix& A,
        std::span<const double> b, std::span<const ConeSpec> cones, Settings settings = Settings{});

    DefaultSolver(DefaultSolver&&) noexcept;
    DefaultSolver& operator=(DefaultSolver&&) noexcept;
    DefaultSolver(const DefaultSolver&) = delete;
    DefaultSolver& operator=(const DefaultSolver&) = delete;
    ~DefaultSolver();

    // Run the interior point solver. Reentrant calls from callbacks are ignored.
    // Exceptions thrown by a user-supplied termination callback propagate to the
    // caller while leaving the solver's solution/info in a consistent state.
    void solve();

    const Solution& solution() const;
    const Info& info() const;
    const Settings& settings() const;

    // Update mutable settings between solves (throws no exceptions).
    std::expected<void, SolverError> update_settings(const Settings& settings);

    // Update problem data between solves. Values are the original (unscaled)
    // problem data; `P` expects the stored upper-triangular CSC nonzeros.
    // Empty spans are always a no-op.
    std::expected<void, SolverError> update_P(std::span<const double> values);
    std::expected<void, SolverError> update_q(std::span<const double> values);
    std::expected<void, SolverError> update_A(std::span<const double> values);
    std::expected<void, SolverError> update_b(std::span<const double> values);
    std::expected<void, SolverError> update_data(std::span<const double> P,
                                                 std::span<const double> q,
                                                 std::span<const double> A,
                                                 std::span<const double> b);

    // Partial updates: indices refer to entries of the internal CSC value
    // arrays (upper-triangular `P` and `A`) or vector entries (`q` and `b`).
    // Empty spans are a no-op; invalid indices/values leave solver state unchanged.
    std::expected<void, SolverError> update_P(std::span<const std::size_t> indices,
                                              std::span<const double> values);
    std::expected<void, SolverError> update_q(std::span<const std::size_t> indices,
                                              std::span<const double> values);
    std::expected<void, SolverError> update_A(std::span<const std::size_t> indices,
                                              std::span<const double> values);
    std::expected<void, SolverError> update_b(std::span<const std::size_t> indices,
                                              std::span<const double> values);

    bool is_data_update_allowed() const;

    // Optional termination callback, invoked once per iteration after the
    // info is updated. Returning true terminates the solve with status
    // CallbackTerminated.
    void set_termination_callback(std::function<bool(const Info&)> callback);

    // Provide an explicit warm start in original (unscaled) coordinates.
    // Used by solve() when settings().warm_start_enable is true. Empty `s`
    // derives slack from b - A * x; empty `z` initializes dual cone variables
    // strictly inside the dual cone.
    std::expected<void, SolverError> set_warm_start(std::span<const double> x,
                                                    std::span<const double> s = {},
                                                    std::span<const double> z = {});
    // Clear any stored or auto-captured warm start so the next solve starts cold.
    void clear_warm_start();
    bool has_warm_start() const;

    std::size_t num_variables() const;
    std::size_t num_constraints() const;

private:
    struct Impl;
    explicit DefaultSolver(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace clarabel
