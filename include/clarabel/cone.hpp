#pragma once

#include <cstddef>
#include <limits>
#include <optional>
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

    static constexpr std::optional<std::size_t> checked_triangular_number(std::size_t k) noexcept {
        constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
        if (k == kMax) return std::nullopt;
        const std::size_t a = (k % 2 == 0) ? (k / 2) : k;
        const std::size_t b = (k % 2 == 0) ? (k + 1) : ((k + 1) / 2);
        if (a > 0 && b > kMax / a) return std::nullopt;
        return a * b;
    }

    static constexpr std::size_t triangular_number(std::size_t k) noexcept {
        return checked_triangular_number(k).value_or(0);
    }

    std::optional<std::size_t> checked_numel() const noexcept {
        switch (type) {
            case ConeType::Zero:
            case ConeType::Nonnegative:
            case ConeType::SecondOrder:
                return dim;
            case ConeType::Exponential:
            case ConeType::Power:
                return std::size_t{3};
            case ConeType::GenPower: {
                constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
                if (dim2 > kMax - alphas.size()) return std::nullopt;
                return alphas.size() + dim2;
            }
            case ConeType::PsdTriangle:
                return checked_triangular_number(dim);
        }
        return std::size_t{0};
    }

    std::size_t numel() const noexcept { return checked_numel().value_or(0); }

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
