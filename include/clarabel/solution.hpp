#pragma once

#include <cstdint>
#include <limits>
#include <vector>

#include "clarabel/types.hpp"

namespace clarabel {

struct Solution {
    std::vector<double> x;
    std::vector<double> z;
    std::vector<double> s;
    SolverStatus status = SolverStatus::Unsolved;
    double obj_val = std::numeric_limits<double>::quiet_NaN();
    double obj_val_dual = std::numeric_limits<double>::quiet_NaN();
    double solve_time = 0.0;
    std::uint32_t iterations = 0;
    double r_prim = std::numeric_limits<double>::quiet_NaN();
    double r_dual = std::numeric_limits<double>::quiet_NaN();
};

}  // namespace clarabel
