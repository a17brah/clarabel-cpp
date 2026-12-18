// Shared QDLDL numeric, triangular solve, and symmetric residual kernels.
// Included twice by qdldl.cpp on Clang/GCC x86-64 (SSE2 scalar + AVX2/FMA
// contiguous-slice specialization) and once cleanly on other targets.

#if defined(__clang__)
#define CLARABEL_QDLDL_NO_VEC _Pragma("clang loop vectorize(disable)")
#else
#define CLARABEL_QDLDL_NO_VEC
#endif

static bool CLARABEL_QDLDL_ATTR factor_numeric(QdldlFactorization& f, double static_reg_eps) {
    const std::size_t n = f.n_;
    f.regularize_count_ = 0;
    if (n == 0) {
        f.positive_inertia_ = 0;
        return true;
    }

    std::size_t reg_count = 0;

    const std::uint32_t* CLARABEL_RESTRICT Ap = f.Ap_.data();
    const std::uint32_t* CLARABEL_RESTRICT Ai = f.Ai_.data();
    const double* CLARABEL_RESTRICT Ax = f.Ax_.data();
    const std::uint32_t* CLARABEL_RESTRICT offdiag_end = f.offdiag_end_.data();

    const std::uint32_t* CLARABEL_RESTRICT Lp = f.Lp_.data();
    const std::uint32_t* CLARABEL_RESTRICT Li = f.Li_.data();
    double* CLARABEL_RESTRICT Lx = f.Lx_.data();
    double* CLARABEL_RESTRICT Dinv = f.Dinv_.data();
    double* CLARABEL_RESTRICT y_vals = f.y_vals_.data();
    const double* CLARABEL_RESTRICT dsigns = f.dsigns_.data();

    const std::uint32_t* CLARABEL_RESTRICT rptr = f.row_col_ptr_.data();
    const QdldlFactorization::RowEntry* CLARABEL_RESTRICT rentries = f.row_entries_.data();

    const bool reg_en = f.regularize_enable_;
    const double reg_eps = f.regularize_eps_;
    const double reg_delta = f.regularize_delta_;

    {
        const std::uint32_t a1_0 = offdiag_end[0];
        const std::uint32_t a2_0 = Ap[1];
        const double s0 = dsigns[0];
        double d0 = (a1_0 < a2_0 ? Ax[a1_0] : 0.0) + static_reg_eps * s0;
        if (reg_en && (!std::isfinite(d0) || d0 * s0 < reg_eps)) {
            if (std::isfinite(d0)) {
                d0 = reg_delta * s0;
                ++reg_count;
            }
        }
        if (!std::isfinite(d0) || d0 == 0.0) {
            f.positive_inertia_ = 0;
            f.regularize_count_ = reg_count;
            return false;
        }
        Dinv[0] = 1.0 / d0;
    }

    const auto un = static_cast<std::uint32_t>(n);
    std::uint32_t a0 = Ap[1];
    std::uint32_t r0 = rptr[1];
    for (std::uint32_t k = 1; k < un; ++k) {
        const std::uint32_t a1 = offdiag_end[k];
        const std::uint32_t a2 = Ap[k + 1];
        CLARABEL_QDLDL_NO_VEC
        for (std::uint32_t p = a0; p < a1; ++p) {
            y_vals[Ai[p]] = Ax[p];
        }

        const double sk = dsigns[k];
        double dk = (a1 < a2 ? Ax[a1] : 0.0) + static_reg_eps * sk;

        const std::uint32_t r1 = rptr[k + 1];
        for (std::uint32_t r = r0; r < r1; ++r) {
#if CLARABEL_QDLDL_CONTIG
            if (r + 3 < r1) {
                const std::uint32_t c0 = rentries[r].cidx;
                const std::uint32_t c1 = rentries[r + 1].cidx;
                const std::uint32_t c2 = rentries[r + 2].cidx;
                const std::uint32_t c3 = rentries[r + 3].cidx;
                if (c1 == c0 + 1 && c2 == c0 + 2 && c3 == c0 + 3) {
                    const std::uint32_t t0 = rentries[r].lpos;
                    const std::uint32_t t1 = rentries[r + 1].lpos;
                    const std::uint32_t t2 = rentries[r + 2].lpos;
                    const std::uint32_t t3 = rentries[r + 3].lpos;
                    const std::uint32_t f0 = Lp[c0];
                    const std::uint32_t f1 = Lp[c1];
                    const std::uint32_t f2 = Lp[c2];
                    const std::uint32_t f3 = Lp[c3];
                    const std::uint32_t len = t0 - f0;
                    if (t0 > f0 && len >= 8 && (t1 - f1) == (len - 1) && (t2 - f2) == (len - 2) &&
                        (t3 - f3) == (len - 3) && Li[f0] == c0 + 1 && Li[t0 - 1] == c0 + len &&
                        Li[f1] == c0 + 2 && Li[t1 - 1] == c0 + len && Li[f2] == c0 + 3 &&
                        Li[t2 - 1] == c0 + len && Li[f3] == c0 + 4 && Li[t3 - 1] == c0 + len) {
                        const double* s0 = Lx + f0;
                        const double* s1 = Lx + f1;
                        const double* s2 = Lx + f2;
                        const double* s3 = Lx + f3;

                        const double yc0 = y_vals[c0];
                        y_vals[c0] = 0.0;
                        const double yc1 = y_vals[c1] - s0[0] * yc0;
                        y_vals[c1] = 0.0;
                        const double yc2 = (y_vals[c2] - s0[1] * yc0) - s1[0] * yc1;
                        y_vals[c2] = 0.0;
                        const double yc3 = ((y_vals[c3] - s0[2] * yc0) - s1[1] * yc1) - s2[0] * yc2;
                        y_vals[c3] = 0.0;

                        const double lx0 = yc0 * Dinv[c0];
                        const double lx1 = yc1 * Dinv[c1];
                        const double lx2 = yc2 * Dinv[c2];
                        const double lx3 = yc3 * Dinv[c3];
                        Lx[t0] = lx0;
                        Lx[t1] = lx1;
                        Lx[t2] = lx2;
                        Lx[t3] = lx3;
                        dk -= ((yc0 * lx0 + yc1 * lx1) + yc2 * lx2) + yc3 * lx3;

                        double* y_seg = y_vals + c0 + 4;
                        const double* p0s = s0 + 3;
                        const double* p1s = s1 + 2;
                        const double* p2s = s2 + 1;
                        const double* p3s = s3;
                        const std::uint32_t tail_len = len - 3;
                        const __m256d v0 = _mm256_set1_pd(yc0);
                        const __m256d v1 = _mm256_set1_pd(yc1);
                        const __m256d v2 = _mm256_set1_pd(yc2);
                        const __m256d v3 = _mm256_set1_pd(yc3);
                        std::uint32_t t = 0;
                        for (; t + 4 <= tail_len; t += 4) {
                            __m256d y = _mm256_loadu_pd(y_seg + t);
                            y = _mm256_fnmadd_pd(_mm256_loadu_pd(p0s + t), v0, y);
                            y = _mm256_fnmadd_pd(_mm256_loadu_pd(p1s + t), v1, y);
                            y = _mm256_fnmadd_pd(_mm256_loadu_pd(p2s + t), v2, y);
                            y = _mm256_fnmadd_pd(_mm256_loadu_pd(p3s + t), v3, y);
                            _mm256_storeu_pd(y_seg + t, y);
                        }
                        for (; t < tail_len; ++t) {
                            double y = y_seg[t];
                            y -= p0s[t] * yc0;
                            y -= p1s[t] * yc1;
                            y -= p2s[t] * yc2;
                            y -= p3s[t] * yc3;
                            y_seg[t] = y;
                        }
                        r += 3;
                        continue;
                    }
                }
            }
#endif
            const std::uint32_t cidx = rentries[r].cidx;
            const std::uint32_t tmp_idx = rentries[r].lpos;
            const double yc = y_vals[cidx];
            y_vals[cidx] = 0.0;

            const std::uint32_t fp = Lp[cidx];
            if (fp < tmp_idx) {
#if CLARABEL_QDLDL_CONTIG
                const std::uint32_t len = tmp_idx - fp;
                if (len >= 8 && (Li[tmp_idx - 1] - Li[fp]) == (len - 1)) {
                    const std::uint32_t base = Li[fp];
                    double* y_seg = y_vals + base;
                    const double* l_seg = Lx + fp;
                    const __m256d vyc = _mm256_set1_pd(yc);
                    std::uint32_t t = 0;
                    for (; t + 8 <= len; t += 8) {
                        const __m256d y0 = _mm256_loadu_pd(y_seg + t);
                        const __m256d l0 = _mm256_loadu_pd(l_seg + t);
                        const __m256d y1 = _mm256_loadu_pd(y_seg + t + 4);
                        const __m256d l1 = _mm256_loadu_pd(l_seg + t + 4);
                        _mm256_storeu_pd(y_seg + t, _mm256_fnmadd_pd(l0, vyc, y0));
                        _mm256_storeu_pd(y_seg + t + 4, _mm256_fnmadd_pd(l1, vyc, y1));
                    }
                    for (; t + 4 <= len; t += 4) {
                        const __m256d y0 = _mm256_loadu_pd(y_seg + t);
                        const __m256d l0 = _mm256_loadu_pd(l_seg + t);
                        _mm256_storeu_pd(y_seg + t, _mm256_fnmadd_pd(l0, vyc, y0));
                    }
                    for (; t < len; ++t) y_seg[t] -= l_seg[t] * yc;
                    const double lx_tmp = yc * Dinv[cidx];
                    Lx[tmp_idx] = lx_tmp;
                    dk -= yc * lx_tmp;
                    continue;
                }
                if (len >= 4) {
                    std::uint32_t p = fp;
                    const __m256d vyc = _mm256_set1_pd(yc);
                    while (p + 4 <= tmp_idx) {
                        const std::uint32_t base = Li[p];
                        if (Li[p + 3] == base + 3) {
                            const __m256d y0 = _mm256_loadu_pd(y_vals + base);
                            const __m256d l0 = _mm256_loadu_pd(Lx + p);
                            _mm256_storeu_pd(y_vals + base, _mm256_fnmadd_pd(l0, vyc, y0));
                            p += 4;
                        } else {
                            y_vals[base] -= Lx[p] * yc;
                            ++p;
                        }
                    }
                    CLARABEL_QDLDL_NO_VEC
                    for (; p < tmp_idx; ++p) y_vals[Li[p]] -= Lx[p] * yc;
                    const double lx_tmp = yc * Dinv[cidx];
                    Lx[tmp_idx] = lx_tmp;
                    dk -= yc * lx_tmp;
                    continue;
                }
#endif
                CLARABEL_QDLDL_NO_VEC
                for (std::uint32_t p = fp; p < tmp_idx; ++p) {
                    y_vals[Li[p]] -= Lx[p] * yc;
                }
            }
            const double lx_tmp = yc * Dinv[cidx];
            Lx[tmp_idx] = lx_tmp;
            dk -= yc * lx_tmp;
        }

        if (reg_en && std::isfinite(dk) && dk * sk < reg_eps) {
            dk = reg_delta * sk;
            ++reg_count;
        }
        if (!std::isfinite(dk) || dk == 0.0) {
            std::fill_n(y_vals, n, 0.0);
            f.positive_inertia_ = 0;
            f.regularize_count_ = reg_count;
            return false;
        }
        Dinv[k] = 1.0 / dk;
        a0 = a2;
        r0 = r1;
    }

    std::size_t pos_inertia = 0;
    for (std::size_t k = 0; k < n; ++k) {
        if (Dinv[k] > 0.0) ++pos_inertia;
    }
    f.positive_inertia_ = pos_inertia;
    f.regularize_count_ = reg_count;
    return true;
}

static void CLARABEL_QDLDL_ATTR solve_permuted(const QdldlFactorization& f, double* x,
                                               const double* b) {
    assert(!f.is_symbolic_);
    const std::size_t n = f.n_;
    if (n == 0) return;
    if (x != b) std::memcpy(x, b, n * sizeof(double));

    const std::uint32_t* CLARABEL_RESTRICT Lp = f.Lp_.data();
    const std::uint32_t* CLARABEL_RESTRICT Li = f.Li_.data();
    const double* CLARABEL_RESTRICT Lx = f.Lx_.data();
    const double* CLARABEL_RESTRICT Dinv = f.Dinv_.data();

    std::uint32_t p0 = Lp[0];
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t p1 = Lp[i + 1];
        if (p0 < p1) {
            const double xi = x[i];
#if CLARABEL_QDLDL_CONTIG
            const std::uint32_t len = p1 - p0;
            if (len >= 8 && (Li[p1 - 1] - Li[p0]) == (len - 1)) {
                const std::uint32_t base = Li[p0];
                double* x_seg = x + base;
                const double* l_seg = Lx + p0;
                const __m256d vxi = _mm256_set1_pd(xi);
                std::uint32_t t = 0;
                for (; t + 8 <= len; t += 8) {
                    const __m256d x0 = _mm256_loadu_pd(x_seg + t);
                    const __m256d l0 = _mm256_loadu_pd(l_seg + t);
                    const __m256d x1 = _mm256_loadu_pd(x_seg + t + 4);
                    const __m256d l1 = _mm256_loadu_pd(l_seg + t + 4);
                    _mm256_storeu_pd(x_seg + t, _mm256_fnmadd_pd(l0, vxi, x0));
                    _mm256_storeu_pd(x_seg + t + 4, _mm256_fnmadd_pd(l1, vxi, x1));
                }
                for (; t + 4 <= len; t += 4) {
                    const __m256d x0 = _mm256_loadu_pd(x_seg + t);
                    const __m256d l0 = _mm256_loadu_pd(l_seg + t);
                    _mm256_storeu_pd(x_seg + t, _mm256_fnmadd_pd(l0, vxi, x0));
                }
                for (; t < len; ++t) x_seg[t] -= l_seg[t] * xi;
                p0 = p1;
                continue;
            }
            if (len >= 4) {
                std::uint32_t p = p0;
                const __m256d vxi = _mm256_set1_pd(xi);
                while (p + 4 <= p1) {
                    const std::uint32_t base = Li[p];
                    if (Li[p + 3] == base + 3) {
                        const __m256d x0 = _mm256_loadu_pd(x + base);
                        const __m256d l0 = _mm256_loadu_pd(Lx + p);
                        _mm256_storeu_pd(x + base, _mm256_fnmadd_pd(l0, vxi, x0));
                        p += 4;
                    } else {
                        x[base] -= Lx[p] * xi;
                        ++p;
                    }
                }
                CLARABEL_QDLDL_NO_VEC
                for (; p < p1; ++p) x[Li[p]] -= Lx[p] * xi;
                p0 = p1;
                continue;
            }
#endif
            CLARABEL_QDLDL_NO_VEC
            for (std::uint32_t p = p0; p < p1; ++p) {
                x[Li[p]] -= Lx[p] * xi;
            }
        }
        p0 = p1;
    }

    std::uint32_t bp1 = Lp[n];
    for (std::size_t ii = n; ii-- > 0;) {
        const std::uint32_t bp0 = Lp[ii];
        double s = 0.0;
        if (bp0 < bp1) {
#if CLARABEL_QDLDL_CONTIG
            const std::uint32_t len = bp1 - bp0;
            if (len >= 8 && (Li[bp1 - 1] - Li[bp0]) == (len - 1)) {
                const std::uint32_t base = Li[bp0];
                const double* x_seg = x + base;
                const double* l_seg = Lx + bp0;
                __m256d acc0 = _mm256_setzero_pd();
                __m256d acc1 = _mm256_setzero_pd();
                std::uint32_t t = 0;
                for (; t + 8 <= len; t += 8) {
                    acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(l_seg + t), _mm256_loadu_pd(x_seg + t),
                                           acc0);
                    acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(l_seg + t + 4),
                                           _mm256_loadu_pd(x_seg + t + 4), acc1);
                }
                acc0 = _mm256_add_pd(acc0, acc1);
                for (; t + 4 <= len; t += 4) {
                    acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(l_seg + t), _mm256_loadu_pd(x_seg + t),
                                           acc0);
                }
                const __m128d lo = _mm256_castpd256_pd128(acc0);
                const __m128d hi = _mm256_extractf128_pd(acc0, 1);
                const __m128d s2 = _mm_add_pd(lo, hi);
                const __m128d s1 = _mm_add_sd(s2, _mm_unpackhi_pd(s2, s2));
                s = _mm_cvtsd_f64(s1);
                for (; t < len; ++t) s += l_seg[t] * x_seg[t];
                x[ii] = x[ii] * Dinv[ii] - s;
                bp1 = bp0;
                continue;
            }
            if (len >= 4) {
                __m256d acc0 = _mm256_setzero_pd();
                std::uint32_t p = bp0;
                while (p + 4 <= bp1) {
                    const std::uint32_t base = Li[p];
                    if (Li[p + 3] == base + 3) {
                        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(Lx + p), _mm256_loadu_pd(x + base),
                                               acc0);
                        p += 4;
                    } else {
                        s += Lx[p] * x[base];
                        ++p;
                    }
                }
                const __m128d lo = _mm256_castpd256_pd128(acc0);
                const __m128d hi = _mm256_extractf128_pd(acc0, 1);
                const __m128d s2 = _mm_add_pd(lo, hi);
                const __m128d s1 = _mm_add_sd(s2, _mm_unpackhi_pd(s2, s2));
                s += _mm_cvtsd_f64(s1);
                CLARABEL_QDLDL_NO_VEC
                for (; p < bp1; ++p) s += Lx[p] * x[Li[p]];
                x[ii] = x[ii] * Dinv[ii] - s;
                bp1 = bp0;
                continue;
            }
#endif
            CLARABEL_QDLDL_NO_VEC
            for (std::uint32_t p = bp0; p < bp1; ++p) {
                s += Lx[p] * x[Li[p]];
            }
        }
        x[ii] = x[ii] * Dinv[ii] - s;
        bp1 = bp0;
    }
}

static void CLARABEL_QDLDL_ATTR symv_residual_permuted(const QdldlFactorization& f,
                                                       double* CLARABEL_RESTRICT e,
                                                       const double* CLARABEL_RESTRICT b,
                                                       const double* CLARABEL_RESTRICT x) {
    const std::size_t n = f.n_;
    if (n == 0) return;
    std::memcpy(e, b, n * sizeof(double));

    const std::uint32_t* CLARABEL_RESTRICT Ap = f.Ap_.data();
    const std::uint32_t* CLARABEL_RESTRICT Ai = f.Ai_.data();
    const double* CLARABEL_RESTRICT Ax = f.Ax_.data();
    const std::uint32_t* CLARABEL_RESTRICT offdiag_end = f.offdiag_end_.data();

    std::uint32_t p0 = Ap[0];
    for (std::size_t j = 0; j < n; ++j) {
        const double xj = x[j];
        const std::uint32_t p1 = offdiag_end[j];
        const std::uint32_t p2 = Ap[j + 1];
        double sum_j = 0.0;
        if (p0 < p1) {
#if CLARABEL_QDLDL_CONTIG
            const std::uint32_t len = p1 - p0;
            if (len >= 8 && (Ai[p1 - 1] - Ai[p0]) == (len - 1)) {
                const std::uint32_t base = Ai[p0];
                double* e_seg = e + base;
                const double* x_seg = x + base;
                const double* a_seg = Ax + p0;
                const __m256d vxj = _mm256_set1_pd(xj);
                __m256d acc0 = _mm256_setzero_pd();
                __m256d acc1 = _mm256_setzero_pd();
                std::uint32_t t = 0;
                for (; t + 8 <= len; t += 8) {
                    const __m256d a0 = _mm256_loadu_pd(a_seg + t);
                    const __m256d e0 = _mm256_loadu_pd(e_seg + t);
                    const __m256d x0 = _mm256_loadu_pd(x_seg + t);
                    _mm256_storeu_pd(e_seg + t, _mm256_fnmadd_pd(a0, vxj, e0));
                    acc0 = _mm256_fmadd_pd(a0, x0, acc0);

                    const __m256d a1 = _mm256_loadu_pd(a_seg + t + 4);
                    const __m256d e1 = _mm256_loadu_pd(e_seg + t + 4);
                    const __m256d x1 = _mm256_loadu_pd(x_seg + t + 4);
                    _mm256_storeu_pd(e_seg + t + 4, _mm256_fnmadd_pd(a1, vxj, e1));
                    acc1 = _mm256_fmadd_pd(a1, x1, acc1);
                }
                acc0 = _mm256_add_pd(acc0, acc1);
                for (; t + 4 <= len; t += 4) {
                    const __m256d a0 = _mm256_loadu_pd(a_seg + t);
                    const __m256d e0 = _mm256_loadu_pd(e_seg + t);
                    const __m256d x0 = _mm256_loadu_pd(x_seg + t);
                    _mm256_storeu_pd(e_seg + t, _mm256_fnmadd_pd(a0, vxj, e0));
                    acc0 = _mm256_fmadd_pd(a0, x0, acc0);
                }
                const __m128d lo = _mm256_castpd256_pd128(acc0);
                const __m128d hi = _mm256_extractf128_pd(acc0, 1);
                const __m128d s2 = _mm_add_pd(lo, hi);
                const __m128d s1 = _mm_add_sd(s2, _mm_unpackhi_pd(s2, s2));
                sum_j = _mm_cvtsd_f64(s1);
                for (; t < len; ++t) {
                    const double aij = a_seg[t];
                    e_seg[t] -= aij * xj;
                    sum_j += aij * x_seg[t];
                }
                if (p1 < p2) sum_j += Ax[p1] * xj;
                e[j] -= sum_j;
                p0 = p2;
                continue;
            }
            if (len >= 4) {
                const __m256d vxj = _mm256_set1_pd(xj);
                __m256d acc0 = _mm256_setzero_pd();
                std::uint32_t p = p0;
                while (p + 4 <= p1) {
                    const std::uint32_t base = Ai[p];
                    if (Ai[p + 3] == base + 3) {
                        const __m256d a0 = _mm256_loadu_pd(Ax + p);
                        const __m256d e0 = _mm256_loadu_pd(e + base);
                        const __m256d x0 = _mm256_loadu_pd(x + base);
                        _mm256_storeu_pd(e + base, _mm256_fnmadd_pd(a0, vxj, e0));
                        acc0 = _mm256_fmadd_pd(a0, x0, acc0);
                        p += 4;
                    } else {
                        const double aij = Ax[p];
                        e[base] -= aij * xj;
                        sum_j += aij * x[base];
                        ++p;
                    }
                }
                const __m128d lo = _mm256_castpd256_pd128(acc0);
                const __m128d hi = _mm256_extractf128_pd(acc0, 1);
                const __m128d s2 = _mm_add_pd(lo, hi);
                const __m128d s1 = _mm_add_sd(s2, _mm_unpackhi_pd(s2, s2));
                sum_j += _mm_cvtsd_f64(s1);
                CLARABEL_QDLDL_NO_VEC
                for (; p < p1; ++p) {
                    const std::uint32_t i = Ai[p];
                    const double aij = Ax[p];
                    e[i] -= aij * xj;
                    sum_j += aij * x[i];
                }
                if (p1 < p2) sum_j += Ax[p1] * xj;
                e[j] -= sum_j;
                p0 = p2;
                continue;
            }
#endif
            CLARABEL_QDLDL_NO_VEC
            for (std::uint32_t p = p0; p < p1; ++p) {
                const std::uint32_t i = Ai[p];
                const double aij = Ax[p];
                e[i] -= aij * xj;
                sum_j += aij * x[i];
            }
        }
        if (p1 < p2) sum_j += Ax[p1] * xj;
        e[j] -= sum_j;
        p0 = p2;
    }
}

#undef CLARABEL_QDLDL_NO_VEC
