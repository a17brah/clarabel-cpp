#pragma once

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "clarabel/types.hpp"

namespace clarabel {

// Description of one constraint cone in the API. Use the static factory
// functions to construct entries; fields are plain data for ease of
// serialization.
struct ConeSpec {
    ConeType type = ConeType::Zero;
    std::size_t dim = 0;         // Zero / Nonnegative / SecondOrder / PSD matrix dimension
    double alpha = 0.0;          // PowerCone exponent
    std::vector<double> alphas;  // GenPowerCone exponents
    std::size_t dim2 = 0;        // GenPowerCone right-hand dimension

    static ConeSpec zero(std::size_t dim) {
        ConeSpec c;
        c.type = ConeType::Zero;
        c.dim = dim;
        return c;
    }
    static ConeSpec nonnegative(std::size_t dim) {
        ConeSpec c;
        c.type = ConeType::Nonnegative;
        c.dim = dim;
        return c;
    }
    static ConeSpec soc(std::size_t dim) {
        ConeSpec c;
        c.type = ConeType::SecondOrder;
        c.dim = dim;
        return c;
    }
    static ConeSpec exponential() {
        ConeSpec c;
        c.type = ConeType::Exponential;
        return c;
    }
    static ConeSpec power(double alpha) {
        ConeSpec c;
        c.type = ConeType::Power;
        c.alpha = alpha;
        return c;
    }
    static ConeSpec gen_power(std::vector<double> alphas, std::size_t dim2) {
        ConeSpec c;
        c.type = ConeType::GenPower;
        c.alphas = std::move(alphas);
        c.dim2 = dim2;
        return c;
    }
    static ConeSpec psd(std::size_t n) {
        ConeSpec c;
        c.type = ConeType::PsdTriangle;
        c.dim = n;
        return c;
    }

    static constexpr std::size_t triangular_number(std::size_t k) { return (k * (k + 1)) >> 1; }

    std::size_t numel() const {
        switch (type) {
            case ConeType::Zero:
            case ConeType::Nonnegative:
            case ConeType::SecondOrder:
                return dim;
            case ConeType::Exponential:
                return 3;
            case ConeType::Power:
                return 3;
            case ConeType::GenPower:
                return alphas.size() + dim2;
            case ConeType::PsdTriangle:
                return triangular_number(dim);
        }
        return 0;
    }

    const char* tag() const {
        switch (type) {
            case ConeType::Zero:
                return "ZeroCone";
            case ConeType::Nonnegative:
                return "NonnegativeCone";
            case ConeType::SecondOrder:
                return "SecondOrderCone";
            case ConeType::Exponential:
                return "ExponentialCone";
            case ConeType::Power:
                return "PowerCone";
            case ConeType::GenPower:
                return "GenPowerCone";
            case ConeType::PsdTriangle:
                return "PSDTriangleCone";
        }
        return "Unknown";
    }

    bool operator==(const ConeSpec& other) const = default;
};

}  // namespace clarabel
