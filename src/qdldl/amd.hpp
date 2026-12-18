#pragma once

#include <cstddef>
#include <vector>

namespace clarabel::amd {

struct Info {
    std::size_t n = 0;
    std::size_t nz = 0;
    bool symmetry = false;
    std::size_t nz_diag = 0;
    std::size_t nz_a_plus_at = 0;
    std::size_t n_dense = 0;
    std::size_t n_cmp_a = 0;
    std::size_t lnz = 0;
    std::size_t n_div = 0;
    std::size_t n_mult_subs_ldl = 0;
    std::size_t n_mult_subs_lu = 0;
    std::size_t d_max = 0;
};

struct OrderResult {
    std::vector<std::size_t> perm;   // new index -> old index
    std::vector<std::size_t> iperm;  // old index -> new index
    Info info;
};

// Approximate minimum degree ordering, ported from SuiteSparse AMD via the
// Rust `amd` crate (Copyright (c) 1996-2015 Timothy A. Davis, Patrick R.
// Amestoy and Iain S. Duff; Rust port (c) 2011-2022 Richard W. Lincoln).
OrderResult order(std::size_t n, const std::vector<std::size_t>& colptr,
                  const std::vector<std::size_t>& rowval, double dense_alpha = 10.0,
                  bool aggressive = true);

}  // namespace clarabel::amd
