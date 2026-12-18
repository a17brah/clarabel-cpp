#include <algorithm>

#include "algebra/scalar.hpp"
#include "solver/internal.hpp"

namespace clarabel {

std::optional<Presolver> Presolver::make(std::span<const double> b, std::span<const ConeSpec> cones,
                                         double infbound) {
    const double bound = (1.0 - kEps * 10.0) * infbound;
    bool any_reduced = false;
    std::size_t idx = 0;
    for (const ConeSpec& cone : cones) {
        const std::size_t numel = cone.numel();
        if (cone.type == ConeType::Nonnegative) {
            for (std::size_t k = 0; k < numel && idx < b.size(); ++k, ++idx) {
                if (b[idx] > bound) {
                    any_reduced = true;
                    break;
                }
            }
            if (any_reduced) break;
        } else {
            idx += numel;
        }
    }
    if (!any_reduced) return std::nullopt;

    Presolver p;
    p.mfull_ = b.size();
    p.mreduced_ = b.size();
    p.infbound_ = infbound;
    p.keep_logical_.assign(b.size(), true);

    idx = 0;
    for (const ConeSpec& cone : cones) {
        const std::size_t numel = cone.numel();
        if (cone.type == ConeType::Nonnegative) {
            for (std::size_t k = 0; k < numel && idx < b.size(); ++k, ++idx) {
                if (b[idx] > bound) {
                    p.keep_logical_[idx] = false;
                    --p.mreduced_;
                }
            }
        } else {
            idx += numel;
        }
    }
    p.reduced_ = true;
    return p;
}

CscMatrix Presolver::reduce_A(const CscMatrix& A) const {
    return A.select_rows(keep_logical_);
}

std::vector<double> Presolver::reduce_vector(std::span<const double> v) const {
    std::vector<double> out;
    out.reserve(mreduced_);
    for (std::size_t i = 0; i < v.size() && i < keep_logical_.size(); ++i) {
        if (keep_logical_[i]) out.push_back(v[i]);
    }
    return out;
}

std::vector<double> Presolver::reduce_b(std::span<const double> b) const {
    return reduce_vector(b);
}

std::vector<ConeSpec> Presolver::reduce_cones(std::span<const ConeSpec> cones) const {
    std::vector<ConeSpec> out;
    out.reserve(cones.size());
    std::size_t idx = 0;
    for (const ConeSpec& cone : cones) {
        const std::size_t numel = cone.numel();
        if (cone.type == ConeType::Nonnegative) {
            std::size_t nkeep = 0;
            for (std::size_t k = 0; k < numel && idx + k < keep_logical_.size(); ++k) {
                if (keep_logical_[idx + k]) ++nkeep;
            }
            if (nkeep > 0) out.push_back(ConeSpec::nonnegative(nkeep));
        } else {
            out.push_back(cone);
        }
        idx += numel;
    }
    return out;
}

void Presolver::reverse(std::vector<double>& x, std::vector<double>& z, std::vector<double>& s,
                        std::span<const double> x_red, std::span<const double> z_red,
                        std::span<const double> s_red) const {
    x.assign(x_red.begin(), x_red.end());
    z.assign(mfull_, 0.0);
    s.assign(mfull_, 0.0);
    std::size_t ctr = 0;
    for (std::size_t i = 0; i < mfull_; ++i) {
        if (i < keep_logical_.size() && keep_logical_[i]) {
            s[i] = s_red[ctr];
            z[i] = z_red[ctr];
            ++ctr;
        } else {
            s[i] = infbound_;
            z[i] = 0.0;
        }
    }
}

}  // namespace clarabel
