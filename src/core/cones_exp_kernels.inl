// Shared batched ExponentialCone kernels.
// Included twice in cones_nonsym.cpp on Clang/GCC x86-64 (Scalar + AVX2/FMA)
// and once on scalar/MSVC builds.

#if CLARABEL_EXP_AVX2

CLARABEL_EXP_ATTR static inline __m256d logsafe4_pd(__m256d x) {
    const __m256i ix = _mm256_castpd_si256(x);
    const __m256i lo_ok = _mm256_cmpgt_epi64(ix, _mm256_set1_epi64x(0x000FFFFFFFFFFFFFLL));
    const __m256i hi_ok = _mm256_cmpgt_epi64(_mm256_set1_epi64x(0x7FF0000000000000LL), ix);
    const __m256i ok = _mm256_and_si256(lo_ok, hi_ok);
    if (_mm256_movemask_pd(_mm256_castsi256_pd(ok)) != 0xF) {
        alignas(32) double xv[4], yv[4];
        _mm256_store_pd(xv, x);
        for (int i = 0; i < 4; ++i) yv[i] = logsafe(xv[i]);
        return _mm256_load_pd(yv);
    }

    const __m256i ix_adj = _mm256_add_epi64(ix, _mm256_set1_epi64x(0x00095F619980C433LL));
    const __m256i q = _mm256_srli_epi64(ix_adj, 52);
    const __m256d k = _mm256_sub_pd(
        _mm256_castsi256_pd(_mm256_or_si256(q, _mm256_set1_epi64x(0x4330000000000000LL))),
        _mm256_set1_pd(4503599627371519.0));
    const __m256i m_bits = _mm256_add_epi64(_mm256_sub_epi64(ix, _mm256_slli_epi64(q, 52)),
                                            _mm256_set1_epi64x(0x3FF0000000000000LL));
    const __m256d m = _mm256_castsi256_pd(m_bits);

    const __m256d vone = _mm256_set1_pd(1.0);
    const __m256d u = _mm256_div_pd(_mm256_sub_pd(m, vone), _mm256_add_pd(m, vone));
    const __m256d s = _mm256_mul_pd(u, u);
    const __m256d s2 = _mm256_mul_pd(s, s);
    const __m256d s4 = _mm256_mul_pd(s2, s2);
    const __m256d s8 = _mm256_mul_pd(s4, s4);

    const __m256d p01 = _mm256_fmadd_pd(s, _mm256_set1_pd(1.0 / 5.0), _mm256_set1_pd(1.0 / 3.0));
    const __m256d p23 = _mm256_fmadd_pd(s, _mm256_set1_pd(1.0 / 9.0), _mm256_set1_pd(1.0 / 7.0));
    const __m256d p45 = _mm256_fmadd_pd(s, _mm256_set1_pd(1.0 / 13.0), _mm256_set1_pd(1.0 / 11.0));
    const __m256d p67 = _mm256_fmadd_pd(s, _mm256_set1_pd(1.0 / 17.0), _mm256_set1_pd(1.0 / 15.0));
    const __m256d p89 = _mm256_fmadd_pd(s, _mm256_set1_pd(1.0 / 21.0), _mm256_set1_pd(1.0 / 19.0));

    const __m256d p03 = _mm256_fmadd_pd(s2, p23, p01);
    const __m256d p47 = _mm256_fmadd_pd(s2, p67, p45);
    const __m256d p07 = _mm256_fmadd_pd(s4, p47, p03);
    const __m256d poly = _mm256_fmadd_pd(s8, p89, p07);

    const __m256d u2 = _mm256_add_pd(u, u);
    const __m256d us = _mm256_mul_pd(u2, s);
    const __m256d ln_m = _mm256_fmadd_pd(poly, us, u2);

    const __m256d ln2_hi =
        _mm256_set1_pd(0x1.62e42fefa3000p-1);  // NOLINT(modernize-use-std-numbers)
    const __m256d ln2_lo = _mm256_set1_pd(2.8235290563031577e-13);
    const __m256d lo = _mm256_fmadd_pd(k, ln2_lo, ln_m);
    return _mm256_fmadd_pd(k, ln2_hi, lo);
}

CLARABEL_EXP_ATTR static inline __m256d wright_omega4_pd(__m256d z) {
    const __m256d vone = _mm256_set1_pd(1.0);
    const __m256d cutoff = _mm256_set1_pd(1.0 + std::numbers::pi);
    const __m256d big_mask = _mm256_cmp_pd(z, cutoff, _CMP_GE_OQ);
    const int m_big = _mm256_movemask_pd(big_mask);

    __m256d w = vone;
    if (m_big != 0xF) {
        const __m256d zm1 = _mm256_sub_pd(z, vone);
        __m256d ws = _mm256_set1_pd(13.0 / 61440.0);
        ws = _mm256_fmadd_pd(zm1, ws, _mm256_set1_pd(-1.0 / 3072.0));
        ws = _mm256_fmadd_pd(zm1, ws, _mm256_set1_pd(-1.0 / 192.0));
        ws = _mm256_fmadd_pd(zm1, ws, _mm256_set1_pd(1.0 / 16.0));
        ws = _mm256_fmadd_pd(zm1, ws, _mm256_set1_pd(0.5));
        w = _mm256_fmadd_pd(zm1, ws, vone);
    }
    if (m_big != 0) {
        const __m256d zsafe = _mm256_blendv_pd(vone, z, big_mask);
        const __m256d logz = logsafe4_pd(zsafe);
        const __m256d zinv = _mm256_div_pd(vone, zsafe);
        const __m256d c3 = _mm256_fmadd_pd(
            logz,
            _mm256_sub_pd(_mm256_mul_pd(logz, _mm256_set1_pd(1.0 / 3.0)), _mm256_set1_pd(1.5)),
            vone);
        const __m256d c2 = _mm256_fmsub_pd(logz, _mm256_set1_pd(0.5), vone);
        const __m256d q0 = _mm256_mul_pd(logz, zinv);
        __m256d inner = _mm256_fmadd_pd(c3, zinv, c2);
        inner = _mm256_fmadd_pd(inner, zinv, vone);
        const __m256d wb = _mm256_fmadd_pd(q0, inner, _mm256_sub_pd(z, logz));
        w = _mm256_blendv_pd(w, wb, big_mask);
    }

    // Two Halley refinement steps (residual skipped after second step).
    const __m256d vtwo3 = _mm256_set1_pd(2.0 / 3.0);
    const __m256d vhalf = _mm256_set1_pd(0.5);
    const __m256d vinv72 = _mm256_set1_pd(1.0 / 72.0);
    __m256d r = _mm256_sub_pd(_mm256_sub_pd(z, w), logsafe4_pd(w));
    {
        const __m256d wp1 = _mm256_add_pd(w, vone);
        const __m256d t = _mm256_mul_pd(wp1, _mm256_fmadd_pd(r, vtwo3, wp1));
        const __m256d num = _mm256_mul_pd(r, _mm256_fnmadd_pd(r, vhalf, t));
        const __m256d den = _mm256_mul_pd(wp1, _mm256_sub_pd(t, r));
        w = _mm256_mul_pd(w, _mm256_add_pd(vone, _mm256_div_pd(num, den)));

        const __m256d r2 = _mm256_mul_pd(r, r);
        const __m256d r4 = _mm256_mul_pd(r2, r2);
        const __m256d wp1_2 = _mm256_mul_pd(wp1, wp1);
        const __m256d wp1_6 = _mm256_mul_pd(_mm256_mul_pd(wp1_2, wp1_2), wp1_2);
        const __m256d wpoly =
            _mm256_fmsub_pd(_mm256_fmsub_pd(w, _mm256_set1_pd(2.0), _mm256_set1_pd(8.0)), w, vone);
        r = _mm256_mul_pd(_mm256_div_pd(wpoly, wp1_6), _mm256_mul_pd(r4, vinv72));
    }
    {
        const __m256d wp1 = _mm256_add_pd(w, vone);
        const __m256d t = _mm256_mul_pd(wp1, _mm256_fmadd_pd(r, vtwo3, wp1));
        const __m256d num = _mm256_mul_pd(r, _mm256_fnmadd_pd(r, vhalf, t));
        const __m256d den = _mm256_mul_pd(wp1, _mm256_sub_pd(t, r));
        w = _mm256_mul_pd(w, _mm256_add_pd(vone, _mm256_div_pd(num, den)));
    }
    return w;
}

CLARABEL_EXP_ATTR static inline void load4_3(const double* p, __m256d& v0, __m256d& v1,
                                             __m256d& v2) {
    const __m128d a01 = _mm_loadu_pd(p + 0);
    const __m128d b01 = _mm_loadu_pd(p + 3);
    const __m128d c01 = _mm_loadu_pd(p + 6);
    const __m128d d01 = _mm_loadu_pd(p + 9);
    const __m128d ab0 = _mm_unpacklo_pd(a01, b01);
    const __m128d ab1 = _mm_unpackhi_pd(a01, b01);
    const __m128d cd0 = _mm_unpacklo_pd(c01, d01);
    const __m128d cd1 = _mm_unpackhi_pd(c01, d01);
    const __m128d ab2 = _mm_loadh_pd(_mm_load_sd(p + 2), p + 5);
    const __m128d cd2 = _mm_loadh_pd(_mm_load_sd(p + 8), p + 11);
    v0 = _mm256_insertf128_pd(_mm256_castpd128_pd256(ab0), cd0, 1);
    v1 = _mm256_insertf128_pd(_mm256_castpd128_pd256(ab1), cd1, 1);
    v2 = _mm256_insertf128_pd(_mm256_castpd128_pd256(ab2), cd2, 1);
}

CLARABEL_EXP_ATTR static inline void store4_3(double* p, __m256d v0, __m256d v1, __m256d v2) {
    const __m128d ab0 = _mm256_castpd256_pd128(v0);
    const __m128d cd0 = _mm256_extractf128_pd(v0, 1);
    const __m128d ab1 = _mm256_castpd256_pd128(v1);
    const __m128d cd1 = _mm256_extractf128_pd(v1, 1);
    const __m128d ab2 = _mm256_castpd256_pd128(v2);
    const __m128d cd2 = _mm256_extractf128_pd(v2, 1);
    _mm_storeu_pd(p + 0, _mm_unpacklo_pd(ab0, ab1));
    _mm_storeu_pd(p + 3, _mm_unpackhi_pd(ab0, ab1));
    _mm_storeu_pd(p + 6, _mm_unpacklo_pd(cd0, cd1));
    _mm_storeu_pd(p + 9, _mm_unpackhi_pd(cd0, cd1));
    _mm_store_sd(p + 2, ab2);
    _mm_storeh_pd(p + 5, ab2);
    _mm_store_sd(p + 8, cd2);
    _mm_storeh_pd(p + 11, cd2);
}

CLARABEL_EXP_ATTR static inline void store4_6(double* p, __m256d d0, __m256d d1, __m256d d2,
                                              __m256d d3, __m256d d4, __m256d d5) {
    const __m128d lo0 = _mm256_castpd256_pd128(d0);
    const __m128d lo1 = _mm256_castpd256_pd128(d1);
    const __m128d lo2 = _mm256_castpd256_pd128(d2);
    const __m128d lo3 = _mm256_castpd256_pd128(d3);
    const __m128d lo4 = _mm256_castpd256_pd128(d4);
    const __m128d lo5 = _mm256_castpd256_pd128(d5);
    _mm_storeu_pd(p + 0, _mm_unpacklo_pd(lo0, lo1));
    _mm_storeu_pd(p + 2, _mm_unpacklo_pd(lo2, lo3));
    _mm_storeu_pd(p + 4, _mm_unpacklo_pd(lo4, lo5));
    _mm_storeu_pd(p + 6, _mm_unpackhi_pd(lo0, lo1));
    _mm_storeu_pd(p + 8, _mm_unpackhi_pd(lo2, lo3));
    _mm_storeu_pd(p + 10, _mm_unpackhi_pd(lo4, lo5));

    const __m128d hi0 = _mm256_extractf128_pd(d0, 1);
    const __m128d hi1 = _mm256_extractf128_pd(d1, 1);
    const __m128d hi2 = _mm256_extractf128_pd(d2, 1);
    const __m128d hi3 = _mm256_extractf128_pd(d3, 1);
    const __m128d hi4 = _mm256_extractf128_pd(d4, 1);
    const __m128d hi5 = _mm256_extractf128_pd(d5, 1);
    _mm_storeu_pd(p + 12, _mm_unpacklo_pd(hi0, hi1));
    _mm_storeu_pd(p + 14, _mm_unpacklo_pd(hi2, hi3));
    _mm_storeu_pd(p + 16, _mm_unpacklo_pd(hi4, hi5));
    _mm_storeu_pd(p + 18, _mm_unpackhi_pd(hi0, hi1));
    _mm_storeu_pd(p + 20, _mm_unpackhi_pd(hi2, hi3));
    _mm_storeu_pd(p + 22, _mm_unpackhi_pd(hi4, hi5));
}

#endif  // CLARABEL_EXP_AVX2

static void CLARABEL_EXP_ATTR exp_store_scalar(ExpConeBatch& batch, std::size_t idx,
                                               const DenseSym3& Hd, const DenseSym3& Hs,
                                               const double g[3], const double z[3], double ld) {
    for (std::size_t j = 0; j < 6; ++j) batch.field(j)[idx] = Hd.data[j];
    for (std::size_t j = 0; j < 6; ++j) batch.field(6 + j)[idx] = Hs.data[j];
    for (std::size_t j = 0; j < 3; ++j) batch.field(12 + j)[idx] = g[j];
    for (std::size_t j = 0; j < 3; ++j) batch.field(15 + j)[idx] = z[j];
    batch.field(18)[idx] = ld;
}

static void CLARABEL_EXP_ATTR exp_load_scalar(const ExpConeBatch& batch, std::size_t idx,
                                              DenseSym3& Hd, DenseSym3& Hs, double g[3],
                                              double z[3], double& ld) {
    for (std::size_t j = 0; j < 6; ++j) Hd.data[j] = batch.field(j)[idx];
    for (std::size_t j = 0; j < 6; ++j) Hs.data[j] = batch.field(6 + j)[idx];
    for (std::size_t j = 0; j < 3; ++j) g[j] = batch.field(12 + j)[idx];
    for (std::size_t j = 0; j < 3; ++j) z[j] = batch.field(15 + j)[idx];
    ld = batch.field(18)[idx];
}

static void CLARABEL_EXP_ATTR update_scaling_scalar_one(ExpConeBatch& batch, std::size_t idx,
                                                        const double* s, const double* z, double mu,
                                                        ScalingStrategy strategy) {
    const double iz0 = 1.0 / z[0];
    const double iz2 = 1.0 / z[2];
    const double l = logsafe(-z[2] * iz0);
    const double r = -z[0] * l - z[0] + z[1];
    const double ir = 1.0 / r;
    const double ir2 = ir * ir;

    double g[3] = {ir * l - iz0, -ir, (ir * z[0] - 1.0) * iz2};
    DenseSym3 Hd;
    Hd.data[0] = (r * r - z[0] * r + l * l * z[0] * z[0]) * (ir2 * iz0 * iz0);
    Hd.data[1] = -l * ir2;
    Hd.data[2] = ir2;
    Hd.data[3] = (z[1] - z[0]) * (ir2 * iz2);
    Hd.data[4] = -z[0] * (ir2 * iz2);
    Hd.data[5] = (r * r - z[0] * r + z[0] * z[0]) * (ir2 * iz2 * iz2);

    DenseSym3 Hs;
    if (strategy == ScalingStrategy::Dual) {
        Hs.scaled_from(mu, Hd);
    } else {
        auto grad_p = [](const double sv[3], double gp[3]) {
            const double is1 = 1.0 / sv[1];
            const double is2 = 1.0 / sv[2];
            const double l12 = logsafe(sv[1] * is2);
            const double z_arg = 1.0 - sv[0] * is1 - l12;
            const double omega = wright_omega(z_arg);
            const double inv_om1 = 1.0 / (omega - 1.0);
            gp[0] = is1 * inv_om1;
            gp[1] = gp[0] + gp[0] * ((z_arg - omega) + l12) - is1;
            gp[2] = -omega * is2 * inv_om1;
        };
        use_primal_dual_scaling_3d(Hd, Hs, g, s, z, grad_p);
    }

    exp_store_scalar(batch, idx, Hd, Hs, g, z, l);
}

static void CLARABEL_EXP_ATTR update_scaling_range(ExpConeBatch& batch, std::size_t b,
                                                   std::size_t e, const double* s, const double* z,
                                                   double mu, ScalingStrategy strategy) {
    std::size_t i = b;
#if CLARABEL_EXP_AVX2
    double* hd0p = batch.field(0);
    double* hd1p = batch.field(1);
    double* hd2p = batch.field(2);
    double* hd3p = batch.field(3);
    double* hd4p = batch.field(4);
    double* hd5p = batch.field(5);
    double* hs0p = batch.field(6);
    double* hs1p = batch.field(7);
    double* hs2p = batch.field(8);
    double* hs3p = batch.field(9);
    double* hs4p = batch.field(10);
    double* hs5p = batch.field(11);
    double* g0p = batch.field(12);
    double* g1p = batch.field(13);
    double* g2p = batch.field(14);
    double* z0p = batch.field(15);
    double* z1p = batch.field(16);
    double* z2p = batch.field(17);
    double* ldp = batch.field(18);

    const __m256d vone = _mm256_set1_pd(1.0);
    const __m256d vzero = _mm256_setzero_pd();
    const __m256d vinv3 = _mm256_set1_pd(1.0 / 3.0);
    const __m256d vthree = _mm256_set1_pd(3.0);
    const __m256d vtwo = _mm256_set1_pd(2.0);
    const __m256d abs_mask = _mm256_set1_pd(-0.0);
    const __m256d vsqrt_eps = _mm256_set1_pd(std::sqrt(kEps));
    const __m256d veps = _mm256_set1_pd(kEps);
    const __m256d vn2_min = _mm256_set1_pd(1e-200);
    const __m256d vinf = _mm256_set1_pd(kInf);

    for (; i + 4 <= e; i += 4) {
        __m256d vz0, vz1, vz2;
        load4_3(z + 3 * i, vz0, vz1, vz2);

        const __m256d iz0 = _mm256_div_pd(vone, vz0);
        const __m256d iz2 = _mm256_div_pd(vone, vz2);
        const __m256d neg_z2_iz0 = _mm256_sub_pd(vzero, _mm256_mul_pd(vz2, iz0));
        const __m256d l = logsafe4_pd(neg_z2_iz0);
        const __m256d r = _mm256_add_pd(_mm256_fnmadd_pd(vz0, l, _mm256_sub_pd(vz1, vz0)), vzero);
        const __m256d ir = _mm256_div_pd(vone, r);
        const __m256d ir2 = _mm256_mul_pd(ir, ir);

        const __m256d vg0 = _mm256_fmsub_pd(ir, l, iz0);
        const __m256d vg1 = _mm256_sub_pd(vzero, ir);
        const __m256d vg2 = _mm256_mul_pd(_mm256_fmsub_pd(ir, vz0, vone), iz2);

        const __m256d z0_2 = _mm256_mul_pd(vz0, vz0);
        const __m256d rr_mz0r = _mm256_fmsub_pd(r, r, _mm256_mul_pd(vz0, r));
        const __m256d l2z02 = _mm256_mul_pd(_mm256_mul_pd(l, l), z0_2);
        const __m256d ir2_iz2 = _mm256_mul_pd(ir2, iz2);

        const __m256d hd0 = _mm256_mul_pd(_mm256_add_pd(rr_mz0r, l2z02),
                                          _mm256_mul_pd(ir2, _mm256_mul_pd(iz0, iz0)));
        const __m256d hd1 = _mm256_sub_pd(vzero, _mm256_mul_pd(l, ir2));
        const __m256d hd2 = ir2;
        const __m256d hd3 = _mm256_mul_pd(_mm256_sub_pd(vz1, vz0), ir2_iz2);
        const __m256d hd4 = _mm256_sub_pd(vzero, _mm256_mul_pd(vz0, ir2_iz2));
        const __m256d hd5 =
            _mm256_mul_pd(_mm256_add_pd(rr_mz0r, z0_2), _mm256_mul_pd(ir2_iz2, iz2));

        _mm256_storeu_pd(hd0p + i, hd0);
        _mm256_storeu_pd(hd1p + i, hd1);
        _mm256_storeu_pd(hd2p + i, hd2);
        _mm256_storeu_pd(hd3p + i, hd3);
        _mm256_storeu_pd(hd4p + i, hd4);
        _mm256_storeu_pd(hd5p + i, hd5);
        _mm256_storeu_pd(g0p + i, vg0);
        _mm256_storeu_pd(g1p + i, vg1);
        _mm256_storeu_pd(g2p + i, vg2);
        _mm256_storeu_pd(z0p + i, vz0);
        _mm256_storeu_pd(z1p + i, vz1);
        _mm256_storeu_pd(z2p + i, vz2);
        _mm256_storeu_pd(ldp + i, l);

        if (strategy == ScalingStrategy::Dual) {
            const __m256d vmu = _mm256_set1_pd(mu);
            _mm256_storeu_pd(hs0p + i, _mm256_mul_pd(vmu, hd0));
            _mm256_storeu_pd(hs1p + i, _mm256_mul_pd(vmu, hd1));
            _mm256_storeu_pd(hs2p + i, _mm256_mul_pd(vmu, hd2));
            _mm256_storeu_pd(hs3p + i, _mm256_mul_pd(vmu, hd3));
            _mm256_storeu_pd(hs4p + i, _mm256_mul_pd(vmu, hd4));
            _mm256_storeu_pd(hs5p + i, _mm256_mul_pd(vmu, hd5));
            continue;
        }

        __m256d vs0, vs1, vs2;
        load4_3(s + 3 * i, vs0, vs1, vs2);
        const __m256d is1 = _mm256_div_pd(vone, vs1);
        const __m256d is2 = _mm256_div_pd(vone, vs2);
        const __m256d l12 = logsafe4_pd(_mm256_mul_pd(vs1, is2));
        const __m256d z_arg = _mm256_sub_pd(_mm256_fnmadd_pd(vs0, is1, vone), l12);
        const __m256d omega = wright_omega4_pd(z_arg);
        const __m256d inv_om1 = _mm256_div_pd(vone, _mm256_sub_pd(omega, vone));

        const __m256d zt0 = _mm256_mul_pd(is1, inv_om1);
        const __m256d term_om = _mm256_add_pd(_mm256_sub_pd(z_arg, omega), l12);
        const __m256d zt1 = _mm256_sub_pd(_mm256_fmadd_pd(zt0, term_om, zt0), is1);
        const __m256d zt2 = _mm256_sub_pd(vzero, _mm256_mul_pd(_mm256_mul_pd(omega, is2), inv_om1));

        const __m256d dot_sz =
            _mm256_fmadd_pd(vs0, vz0, _mm256_fmadd_pd(vs1, vz1, _mm256_mul_pd(vs2, vz2)));
        const __m256d mu_loc = _mm256_mul_pd(dot_sz, vinv3);
        const __m256d mu_t = _mm256_mul_pd(
            _mm256_fmadd_pd(vg0, zt0, _mm256_fmadd_pd(vg1, zt1, _mm256_mul_pd(vg2, zt2))), vinv3);

        const __m256d ds0 = _mm256_fmadd_pd(mu_loc, vg0, vs0);
        const __m256d ds1 = _mm256_fmadd_pd(mu_loc, vg1, vs1);
        const __m256d ds2 = _mm256_fmadd_pd(mu_loc, vg2, vs2);

        const __m256d dz0 = _mm256_fmadd_pd(mu_loc, zt0, vz0);
        const __m256d dz1 = _mm256_fmadd_pd(mu_loc, zt1, vz1);
        const __m256d dz2 = _mm256_fmadd_pd(mu_loc, zt2, vz2);

        const __m256d dot_dsz =
            _mm256_fmadd_pd(ds0, dz0, _mm256_fmadd_pd(ds1, dz1, _mm256_mul_pd(ds2, dz2)));
        const __m256d de1 = _mm256_fmsub_pd(mu_loc, mu_t, vone);

        const __m256d hz0 =
            _mm256_fmadd_pd(hd0, zt0, _mm256_fmadd_pd(hd1, zt1, _mm256_mul_pd(hd3, zt2)));
        const __m256d hz1 =
            _mm256_fmadd_pd(hd1, zt0, _mm256_fmadd_pd(hd2, zt1, _mm256_mul_pd(hd4, zt2)));
        const __m256d hz2 =
            _mm256_fmadd_pd(hd3, zt0, _mm256_fmadd_pd(hd4, zt1, _mm256_mul_pd(hd5, zt2)));
        const __m256d quad =
            _mm256_fmadd_pd(zt0, hz0, _mm256_fmadd_pd(zt1, hz1, _mm256_mul_pd(zt2, hz2)));
        const __m256d de2 = _mm256_fnmadd_pd(vthree, _mm256_mul_pd(mu_t, mu_t), quad);

        const __m256d ax0 = _mm256_fmsub_pd(vz1, zt2, _mm256_mul_pd(vz2, zt1));
        const __m256d ax1 = _mm256_fmsub_pd(vz2, zt0, _mm256_mul_pd(vz0, zt2));
        const __m256d ax2 = _mm256_fmsub_pd(vz0, zt1, _mm256_mul_pd(vz1, zt0));
        const __m256d n2 =
            _mm256_fmadd_pd(ax0, ax0, _mm256_fmadd_pd(ax1, ax1, _mm256_mul_pd(ax2, ax2)));

        const __m256d cond = _mm256_and_pd(
            _mm256_and_pd(_mm256_cmp_pd(_mm256_andnot_pd(abs_mask, de1), vsqrt_eps, _CMP_GT_OQ),
                          _mm256_cmp_pd(_mm256_andnot_pd(abs_mask, de2), veps, _CMP_GT_OQ)),
            _mm256_and_pd(_mm256_and_pd(_mm256_cmp_pd(dot_sz, vzero, _CMP_GT_OQ),
                                        _mm256_cmp_pd(dot_dsz, vzero, _CMP_GT_OQ)),
                          _mm256_and_pd(_mm256_cmp_pd(n2, vn2_min, _CMP_GT_OQ),
                                        _mm256_cmp_pd(n2, vinf, _CMP_LT_OQ))));

        if (_mm256_movemask_pd(cond) != 0xF) {
            for (std::size_t k = 0; k < 4; ++k) {
                update_scaling_scalar_one(batch, i + k, s + 3 * (i + k), z + 3 * (i + k), mu,
                                          strategy);
            }
            continue;
        }

        const __m256d tmp0 = _mm256_fmsub_pd(mu_t, vg0, hz0);
        const __m256d tmp1 = _mm256_fmsub_pd(mu_t, vg1, hz1);
        const __m256d tmp2 = _mm256_fmsub_pd(mu_t, vg2, hz2);
        const __m256d inv_de2 = _mm256_div_pd(vone, de2);

        const __m256d h0 = _mm256_fnmadd_pd(_mm256_mul_pd(tmp0, tmp0), inv_de2,
                                            _mm256_fnmadd_pd(_mm256_mul_pd(vg0, vg0), vinv3, hd0));
        const __m256d h1 = _mm256_fnmadd_pd(_mm256_mul_pd(tmp0, tmp1), inv_de2,
                                            _mm256_fnmadd_pd(_mm256_mul_pd(vg0, vg1), vinv3, hd1));
        const __m256d h2 = _mm256_fnmadd_pd(_mm256_mul_pd(tmp1, tmp1), inv_de2,
                                            _mm256_fnmadd_pd(_mm256_mul_pd(vg1, vg1), vinv3, hd2));
        const __m256d h3 = _mm256_fnmadd_pd(_mm256_mul_pd(tmp0, tmp2), inv_de2,
                                            _mm256_fnmadd_pd(_mm256_mul_pd(vg0, vg2), vinv3, hd3));
        const __m256d h4 = _mm256_fnmadd_pd(_mm256_mul_pd(tmp1, tmp2), inv_de2,
                                            _mm256_fnmadd_pd(_mm256_mul_pd(vg1, vg2), vinv3, hd4));
        const __m256d h5 = _mm256_fnmadd_pd(_mm256_mul_pd(tmp2, tmp2), inv_de2,
                                            _mm256_fnmadd_pd(_mm256_mul_pd(vg2, vg2), vinv3, hd5));

        const __m256d diag_sq =
            _mm256_fmadd_pd(h0, h0, _mm256_fmadd_pd(h2, h2, _mm256_mul_pd(h5, h5)));
        const __m256d off_sq =
            _mm256_fmadd_pd(h1, h1, _mm256_fmadd_pd(h3, h3, _mm256_mul_pd(h4, h4)));
        const __m256d sumsq = _mm256_fmadd_pd(vtwo, off_sq, diag_sq);
        const __m256d t = _mm256_mul_pd(mu_loc, _mm256_sqrt_pd(sumsq));

        const __m256d inv_ax = _mm256_div_pd(vone, _mm256_sqrt_pd(n2));
        const __m256d u0 = _mm256_mul_pd(ax0, inv_ax);
        const __m256d u1 = _mm256_mul_pd(ax1, inv_ax);
        const __m256d u2 = _mm256_mul_pd(ax2, inv_ax);

        const __m256d inv_sz = _mm256_div_pd(vone, dot_sz);
        const __m256d inv_dsz = _mm256_div_pd(vone, dot_dsz);
        const __m256d tu0 = _mm256_mul_pd(t, u0);
        const __m256d tu1 = _mm256_mul_pd(t, u1);
        const __m256d tu2 = _mm256_mul_pd(t, u2);
        const __m256d s0_sz = _mm256_mul_pd(vs0, inv_sz);
        const __m256d s1_sz = _mm256_mul_pd(vs1, inv_sz);
        const __m256d s2_sz = _mm256_mul_pd(vs2, inv_sz);
        const __m256d ds0_dsz = _mm256_mul_pd(ds0, inv_dsz);
        const __m256d ds1_dsz = _mm256_mul_pd(ds1, inv_dsz);
        const __m256d ds2_dsz = _mm256_mul_pd(ds2, inv_dsz);

        _mm256_storeu_pd(
            hs0p + i,
            _mm256_fmadd_pd(vs0, s0_sz, _mm256_fmadd_pd(ds0, ds0_dsz, _mm256_mul_pd(tu0, u0))));
        _mm256_storeu_pd(
            hs1p + i,
            _mm256_fmadd_pd(vs0, s1_sz, _mm256_fmadd_pd(ds0, ds1_dsz, _mm256_mul_pd(tu0, u1))));
        _mm256_storeu_pd(
            hs2p + i,
            _mm256_fmadd_pd(vs1, s1_sz, _mm256_fmadd_pd(ds1, ds1_dsz, _mm256_mul_pd(tu1, u1))));
        _mm256_storeu_pd(
            hs3p + i,
            _mm256_fmadd_pd(vs0, s2_sz, _mm256_fmadd_pd(ds0, ds2_dsz, _mm256_mul_pd(tu0, u2))));
        _mm256_storeu_pd(
            hs4p + i,
            _mm256_fmadd_pd(vs1, s2_sz, _mm256_fmadd_pd(ds1, ds2_dsz, _mm256_mul_pd(tu1, u2))));
        _mm256_storeu_pd(
            hs5p + i,
            _mm256_fmadd_pd(vs2, s2_sz, _mm256_fmadd_pd(ds2, ds2_dsz, _mm256_mul_pd(tu2, u2))));
    }
#endif
    for (; i < e; ++i) {
        update_scaling_scalar_one(batch, i, s + 3 * i, z + 3 * i, mu, strategy);
    }
}

static void CLARABEL_EXP_ATTR get_Hs_range(const ExpConeBatch& batch, std::size_t b, std::size_t e,
                                           double* Hsblock) {
    const double* hs0p = batch.field(6);
    const double* hs1p = batch.field(7);
    const double* hs2p = batch.field(8);
    const double* hs3p = batch.field(9);
    const double* hs4p = batch.field(10);
    const double* hs5p = batch.field(11);
    std::size_t i = b;
#if CLARABEL_EXP_AVX2
    for (; i + 4 <= e; i += 4) {
        store4_6(Hsblock + 6 * i, _mm256_loadu_pd(hs0p + i), _mm256_loadu_pd(hs1p + i),
                 _mm256_loadu_pd(hs2p + i), _mm256_loadu_pd(hs3p + i), _mm256_loadu_pd(hs4p + i),
                 _mm256_loadu_pd(hs5p + i));
    }
#endif
    for (; i < e; ++i) {
        double* dst = Hsblock + 6 * i;
        dst[0] = hs0p[i];
        dst[1] = hs1p[i];
        dst[2] = hs2p[i];
        dst[3] = hs3p[i];
        dst[4] = hs4p[i];
        dst[5] = hs5p[i];
    }
}

static void CLARABEL_EXP_ATTR mul_Hs_range(const ExpConeBatch& batch, std::size_t b, std::size_t e,
                                           double* y, const double* x) {
    const double* hs0p = batch.field(6);
    const double* hs1p = batch.field(7);
    const double* hs2p = batch.field(8);
    const double* hs3p = batch.field(9);
    const double* hs4p = batch.field(10);
    const double* hs5p = batch.field(11);
    std::size_t i = b;
#if CLARABEL_EXP_AVX2
    for (; i + 4 <= e; i += 4) {
        __m256d x0, x1, x2;
        load4_3(x + 3 * i, x0, x1, x2);
        const __m256d h0 = _mm256_loadu_pd(hs0p + i);
        const __m256d h1 = _mm256_loadu_pd(hs1p + i);
        const __m256d h2 = _mm256_loadu_pd(hs2p + i);
        const __m256d h3 = _mm256_loadu_pd(hs3p + i);
        const __m256d h4 = _mm256_loadu_pd(hs4p + i);
        const __m256d h5 = _mm256_loadu_pd(hs5p + i);
        const __m256d y0 = _mm256_fmadd_pd(h0, x0, _mm256_fmadd_pd(h1, x1, _mm256_mul_pd(h3, x2)));
        const __m256d y1 = _mm256_fmadd_pd(h1, x0, _mm256_fmadd_pd(h2, x1, _mm256_mul_pd(h4, x2)));
        const __m256d y2 = _mm256_fmadd_pd(h3, x0, _mm256_fmadd_pd(h4, x1, _mm256_mul_pd(h5, x2)));
        store4_3(y + 3 * i, y0, y1, y2);
    }
#endif
    for (; i < e; ++i) {
        const double x0 = x[3 * i + 0], x1 = x[3 * i + 1], x2 = x[3 * i + 2];
        y[3 * i + 0] = hs0p[i] * x0 + hs1p[i] * x1 + hs3p[i] * x2;
        y[3 * i + 1] = hs1p[i] * x0 + hs2p[i] * x1 + hs4p[i] * x2;
        y[3 * i + 2] = hs3p[i] * x0 + hs4p[i] * x1 + hs5p[i] * x2;
    }
}

static void CLARABEL_EXP_ATTR combined_shift_scalar_one(const ExpConeBatch& batch, std::size_t i,
                                                        double* shift, const double* step_z,
                                                        const double* step_s, double sigma_mu) {
    DenseSym3 Hd, Hs;
    double g[3], z[3], l_dual = 0.0;
    exp_load_scalar(batch, i, Hd, Hs, g, z, l_dual);

    const double* ds = step_s + 3 * i;
    const double* v = step_z + 3 * i;
    double u[3] = {0.0, 0.0, 0.0};
    double eta[3] = {0.0, 0.0, 0.0};
    DenseSym3 cholH;
    if (cholH.cholesky_3x3_explicit_factor(Hd)) {
        cholH.cholesky_3x3_explicit_solve(u, ds);
        const double iz0 = 1.0 / z[0];
        const double iz2 = 1.0 / z[2];
        eta[1] = 1.0;
        eta[2] = -z[0] * iz2;
        eta[0] = -l_dual;
        const double psi = z[0] * eta[0] - z[0] + z[1];
        const double ipsi = 1.0 / psi;
        const double inv_psi2 = ipsi * ipsi;
        const double dot_psi_u = u[0] * eta[0] + u[1] * eta[1] + u[2] * eta[2];
        const double dot_psi_v = v[0] * eta[0] + v[1] * eta[1] + v[2] * eta[2];
        const double u0z0_m_u2z2 = u[0] * iz0 - u[2] * iz2;
        const double v0z0_m_v2z2 = v[0] * iz0 - v[2] * iz2;
        const double coef = ((u[0] * v0z0_m_v2z2 + u[2] * (z[0] * v[2] * iz2 - v[0]) * iz2) * psi -
                             2.0 * dot_psi_u * dot_psi_v) *
                            (inv_psi2 * ipsi);
        eta[0] *= coef;
        eta[1] *= coef;
        eta[2] *= coef;
        const double iz0_2 = iz0 * iz0;
        const double iz2_2 = iz2 * iz2;
        eta[0] += (ipsi - 2.0 * iz0) * u[0] * v[0] * iz0_2 - u[2] * v[2] * iz2_2 * ipsi +
                  dot_psi_u * inv_psi2 * v0z0_m_v2z2 + dot_psi_v * inv_psi2 * u0z0_m_u2z2;
        eta[2] += 2.0 * (z[0] * ipsi - 1.0) * u[2] * v[2] * (iz2_2 * iz2) -
                  (u[2] * v[0] + u[0] * v[2]) * iz2_2 * ipsi +
                  dot_psi_u * inv_psi2 * (z[0] * v[2] * iz2_2 - v[0] * iz2) +
                  dot_psi_v * inv_psi2 * (z[0] * u[2] * iz2_2 - u[0] * iz2);
        eta[0] *= 0.5;
        eta[1] *= 0.5;
        eta[2] *= 0.5;
    }
    double* dst = shift + 3 * i;
    dst[0] = g[0] * sigma_mu - eta[0];
    dst[1] = g[1] * sigma_mu - eta[1];
    dst[2] = g[2] * sigma_mu - eta[2];
}

static void CLARABEL_EXP_ATTR combined_ds_shift_range(const ExpConeBatch& batch, std::size_t b,
                                                      std::size_t e, double* shift,
                                                      const double* step_z, const double* step_s,
                                                      double sigma_mu) {
    std::size_t i = b;
#if CLARABEL_EXP_AVX2
    const double* hd0p = batch.field(0);
    const double* hd1p = batch.field(1);
    const double* hd2p = batch.field(2);
    const double* hd3p = batch.field(3);
    const double* hd4p = batch.field(4);
    const double* hd5p = batch.field(5);
    const double* g0p = batch.field(12);
    const double* g1p = batch.field(13);
    const double* g2p = batch.field(14);
    const double* z0p = batch.field(15);
    const double* z1p = batch.field(16);
    const double* z2p = batch.field(17);
    const double* ldp = batch.field(18);

    const __m256d vone = _mm256_set1_pd(1.0);
    const __m256d vzero = _mm256_setzero_pd();
    const __m256d vtwo = _mm256_set1_pd(2.0);
    const __m256d vhalf = _mm256_set1_pd(0.5);
    const __m256d vsig = _mm256_set1_pd(sigma_mu);

    for (; i + 4 <= e; i += 4) {
        const __m256d hd0 = _mm256_loadu_pd(hd0p + i);
        const __m256d hd1 = _mm256_loadu_pd(hd1p + i);
        const __m256d hd2 = _mm256_loadu_pd(hd2p + i);
        const __m256d hd3 = _mm256_loadu_pd(hd3p + i);
        const __m256d hd4 = _mm256_loadu_pd(hd4p + i);
        const __m256d hd5 = _mm256_loadu_pd(hd5p + i);

        const __m256d t0 = hd0;
        const __m256d l00 = _mm256_sqrt_pd(t0);
        const __m256d i0 = _mm256_div_pd(vone, l00);
        const __m256d l10 = _mm256_mul_pd(hd1, i0);
        const __m256d t1 = _mm256_fnmadd_pd(l10, l10, hd2);
        const __m256d l11 = _mm256_sqrt_pd(t1);
        const __m256d i1 = _mm256_div_pd(vone, l11);
        const __m256d l20 = _mm256_mul_pd(hd3, i0);
        const __m256d l21 = _mm256_mul_pd(_mm256_fnmadd_pd(l10, l20, hd4), i1);
        const __m256d t2 = _mm256_fnmadd_pd(l21, l21, _mm256_fnmadd_pd(l20, l20, hd5));

        const __m256d ok = _mm256_and_pd(_mm256_cmp_pd(t0, vzero, _CMP_GT_OQ),
                                         _mm256_and_pd(_mm256_cmp_pd(t1, vzero, _CMP_GT_OQ),
                                                       _mm256_cmp_pd(t2, vzero, _CMP_GT_OQ)));
        if (_mm256_movemask_pd(ok) != 0xF) {
            for (std::size_t k = 0; k < 4; ++k) {
                combined_shift_scalar_one(batch, i + k, shift, step_z, step_s, sigma_mu);
            }
            continue;
        }

        const __m256d l22 = _mm256_sqrt_pd(t2);
        const __m256d i2 = _mm256_div_pd(vone, l22);

        __m256d ds0, ds1, ds2;
        load4_3(step_s + 3 * i, ds0, ds1, ds2);
        __m256d v0, v1, v2;
        load4_3(step_z + 3 * i, v0, v1, v2);

        const __m256d c0 = _mm256_mul_pd(ds0, i0);
        const __m256d c1 = _mm256_mul_pd(_mm256_fnmadd_pd(l10, c0, ds1), i1);
        const __m256d c2 =
            _mm256_mul_pd(_mm256_fnmadd_pd(l21, c1, _mm256_fnmadd_pd(l20, c0, ds2)), i2);
        const __m256d u2 = _mm256_mul_pd(c2, i2);
        const __m256d u1 = _mm256_mul_pd(_mm256_fnmadd_pd(l21, u2, c1), i1);
        const __m256d u0 =
            _mm256_mul_pd(_mm256_fnmadd_pd(l20, u2, _mm256_fnmadd_pd(l10, u1, c0)), i0);

        const __m256d vz0 = _mm256_loadu_pd(z0p + i);
        const __m256d vz1 = _mm256_loadu_pd(z1p + i);
        const __m256d vz2 = _mm256_loadu_pd(z2p + i);
        const __m256d ld = _mm256_loadu_pd(ldp + i);

        const __m256d iz0 = _mm256_div_pd(vone, vz0);
        const __m256d iz2 = _mm256_div_pd(vone, vz2);
        const __m256d e0_base = _mm256_sub_pd(vzero, ld);
        const __m256d e2_base = _mm256_sub_pd(vzero, _mm256_mul_pd(vz0, iz2));

        const __m256d psi = _mm256_add_pd(_mm256_fmsub_pd(vz0, e0_base, vz0), vz1);
        const __m256d ipsi = _mm256_div_pd(vone, psi);
        const __m256d inv_psi2 = _mm256_mul_pd(ipsi, ipsi);

        const __m256d dot_psi_u = _mm256_fmadd_pd(u0, e0_base, _mm256_fmadd_pd(u2, e2_base, u1));
        const __m256d dot_psi_v = _mm256_fmadd_pd(v0, e0_base, _mm256_fmadd_pd(v2, e2_base, v1));
        const __m256d u0z0_m_u2z2 = _mm256_fmsub_pd(u0, iz0, _mm256_mul_pd(u2, iz2));
        const __m256d v0z0_m_v2z2 = _mm256_fmsub_pd(v0, iz0, _mm256_mul_pd(v2, iz2));

        const __m256d v_term = _mm256_fmsub_pd(vz0, _mm256_mul_pd(v2, iz2), v0);
        const __m256d u_term =
            _mm256_fmadd_pd(u2, _mm256_mul_pd(v_term, iz2), _mm256_mul_pd(u0, v0z0_m_v2z2));
        const __m256d coef_num =
            _mm256_fnmadd_pd(vtwo, _mm256_mul_pd(dot_psi_u, dot_psi_v), _mm256_mul_pd(u_term, psi));
        const __m256d coef = _mm256_mul_pd(coef_num, _mm256_mul_pd(inv_psi2, ipsi));

        const __m256d iz0_2 = _mm256_mul_pd(iz0, iz0);
        const __m256d iz2_2 = _mm256_mul_pd(iz2, iz2);
        const __m256d du_psi2 = _mm256_mul_pd(dot_psi_u, inv_psi2);
        const __m256d dv_psi2 = _mm256_mul_pd(dot_psi_v, inv_psi2);

        __m256d e0 = _mm256_mul_pd(e0_base, coef);
        e0 = _mm256_fmadd_pd(_mm256_fnmadd_pd(vtwo, iz0, ipsi),
                             _mm256_mul_pd(_mm256_mul_pd(u0, v0), iz0_2), e0);
        e0 = _mm256_fnmadd_pd(_mm256_mul_pd(u2, v2), _mm256_mul_pd(iz2_2, ipsi), e0);
        e0 = _mm256_fmadd_pd(du_psi2, v0z0_m_v2z2, e0);
        e0 = _mm256_fmadd_pd(dv_psi2, u0z0_m_u2z2, e0);

        __m256d e2 = _mm256_mul_pd(e2_base, coef);
        e2 = _mm256_fmadd_pd(_mm256_mul_pd(vtwo, _mm256_fmsub_pd(vz0, ipsi, vone)),
                             _mm256_mul_pd(_mm256_mul_pd(u2, v2), _mm256_mul_pd(iz2_2, iz2)), e2);
        e2 = _mm256_fnmadd_pd(_mm256_fmadd_pd(u2, v0, _mm256_mul_pd(u0, v2)),
                              _mm256_mul_pd(iz2_2, ipsi), e2);
        e2 = _mm256_fmadd_pd(
            du_psi2, _mm256_fmsub_pd(vz0, _mm256_mul_pd(v2, iz2_2), _mm256_mul_pd(v0, iz2)), e2);
        e2 = _mm256_fmadd_pd(
            dv_psi2, _mm256_fmsub_pd(vz0, _mm256_mul_pd(u2, iz2_2), _mm256_mul_pd(u0, iz2)), e2);

        e0 = _mm256_mul_pd(e0, vhalf);
        const __m256d e1 = _mm256_mul_pd(coef, vhalf);
        e2 = _mm256_mul_pd(e2, vhalf);

        const __m256d vg0 = _mm256_loadu_pd(g0p + i);
        const __m256d vg1 = _mm256_loadu_pd(g1p + i);
        const __m256d vg2 = _mm256_loadu_pd(g2p + i);
        store4_3(shift + 3 * i, _mm256_fmsub_pd(vg0, vsig, e0), _mm256_fmsub_pd(vg1, vsig, e1),
                 _mm256_fmsub_pd(vg2, vsig, e2));
    }
#endif
    for (; i < e; ++i) {
        combined_shift_scalar_one(batch, i, shift, step_z, step_s, sigma_mu);
    }
}

static void CLARABEL_EXP_ATTR step_length_range(std::size_t b, std::size_t e, const double* dz,
                                                const double* ds, const double* z, const double* s,
                                                double step, double alpha_min, double alpha_max,
                                                double* scratch_a) {
    std::size_t i = b;
#if CLARABEL_EXP_AVX2
    const __m256d vone = _mm256_set1_pd(1.0);
    const __m256d vzero = _mm256_setzero_pd();
    const __m256d vstep = _mm256_set1_pd(step);
    const __m256d valpha_min = _mm256_set1_pd(alpha_min);
    const __m256d valpha_max = _mm256_set1_pd(alpha_max);
    const __m256d vtrue = _mm256_castsi256_pd(_mm256_set1_epi64x(-1LL));

    for (; i + 4 <= e; i += 4) {
        __m256d z0, z1, z2, dz0, dz1, dz2;
        load4_3(z + 3 * i, z0, z1, z2);
        load4_3(dz + 3 * i, dz0, dz1, dz2);

        __m256d vaz = valpha_max;
        __m256d active_z = vtrue;
        for (int k = 0; k < 512 && _mm256_movemask_pd(active_z) != 0; ++k) {
            const __m256d w0 = _mm256_fmadd_pd(vaz, dz0, z0);
            const __m256d w2 = _mm256_fmadd_pd(vaz, dz2, z2);
            const __m256d dom = _mm256_and_pd(_mm256_cmp_pd(w2, vzero, _CMP_GT_OQ),
                                              _mm256_cmp_pd(w0, vzero, _CMP_LT_OQ));
            __m256d ok = vzero;
            if (_mm256_movemask_pd(_mm256_and_pd(active_z, dom)) != 0) {
                const __m256d w1 = _mm256_fmadd_pd(vaz, dz1, z1);
                const __m256d num = _mm256_sub_pd(vzero, w2);
                const __m256d ratio = _mm256_div_pd(_mm256_blendv_pd(vone, num, dom),
                                                    _mm256_blendv_pd(vone, w0, dom));
                const __m256d l = logsafe4_pd(ratio);
                const __m256d lhs = _mm256_fnmadd_pd(w0, l, _mm256_sub_pd(w1, w0));
                ok = _mm256_and_pd(dom, _mm256_cmp_pd(lhs, vzero, _CMP_GT_OQ));
            }
            active_z = _mm256_andnot_pd(ok, active_z);
            if (_mm256_movemask_pd(active_z) == 0) break;
            const __m256d next_az = _mm256_mul_pd(vaz, vstep);
            const __m256d under = _mm256_or_pd(_mm256_cmp_pd(next_az, valpha_min, _CMP_LT_OQ),
                                               _mm256_cmp_pd(next_az, vzero, _CMP_EQ_OQ));
            vaz = _mm256_blendv_pd(vaz, _mm256_blendv_pd(next_az, vzero, under), active_z);
            active_z = _mm256_andnot_pd(under, active_z);
            if (k == 511) vaz = _mm256_blendv_pd(vaz, vzero, active_z);
        }

        __m256d s0, s1, s2, ds0, ds1, ds2;
        load4_3(s + 3 * i, s0, s1, s2);
        load4_3(ds + 3 * i, ds0, ds1, ds2);

        __m256d vas = valpha_max;
        __m256d active_s = vtrue;
        for (int k = 0; k < 512 && _mm256_movemask_pd(active_s) != 0; ++k) {
            const __m256d w1 = _mm256_fmadd_pd(vas, ds1, s1);
            const __m256d w2 = _mm256_fmadd_pd(vas, ds2, s2);
            const __m256d dom = _mm256_and_pd(_mm256_cmp_pd(w2, vzero, _CMP_GT_OQ),
                                              _mm256_cmp_pd(w1, vzero, _CMP_GT_OQ));
            __m256d ok = vzero;
            if (_mm256_movemask_pd(_mm256_and_pd(active_s, dom)) != 0) {
                const __m256d w0 = _mm256_fmadd_pd(vas, ds0, s0);
                const __m256d ratio =
                    _mm256_div_pd(_mm256_blendv_pd(vone, w2, dom), _mm256_blendv_pd(vone, w1, dom));
                const __m256d l = logsafe4_pd(ratio);
                const __m256d lhs = _mm256_fmsub_pd(w1, l, w0);
                ok = _mm256_and_pd(dom, _mm256_cmp_pd(lhs, vzero, _CMP_GT_OQ));
            }
            active_s = _mm256_andnot_pd(ok, active_s);
            if (_mm256_movemask_pd(active_s) == 0) break;
            const __m256d next_as = _mm256_mul_pd(vas, vstep);
            const __m256d under = _mm256_or_pd(_mm256_cmp_pd(next_as, valpha_min, _CMP_LT_OQ),
                                               _mm256_cmp_pd(next_as, vzero, _CMP_EQ_OQ));
            vas = _mm256_blendv_pd(vas, _mm256_blendv_pd(next_as, vzero, under), active_s);
            active_s = _mm256_andnot_pd(under, active_s);
            if (k == 511) vas = _mm256_blendv_pd(vas, vzero, active_s);
        }

        _mm256_storeu_pd(scratch_a + i, _mm256_min_pd(vaz, vas));
    }
#endif
    for (; i < e; ++i) {
        const double z0 = z[3 * i + 0], z1 = z[3 * i + 1], z2 = z[3 * i + 2];
        const double dz0 = dz[3 * i + 0], dz1 = dz[3 * i + 1], dz2 = dz[3 * i + 2];
        double az = alpha_max;
        for (int k = 0; k < 512; ++k) {
            const double w0 = z0 + az * dz0;
            const double w2 = z2 + az * dz2;
            if (w2 > 0.0 && w0 < 0.0) {
                const double w1 = z1 + az * dz1;
                if (w1 - w0 - w0 * std::log(-w2 / w0) > 0.0) break;
            }
            az *= step;
            if (!(az >= alpha_min) || az == 0.0 || k == 511) {
                az = 0.0;
                break;
            }
        }
        const double s0 = s[3 * i + 0], s1 = s[3 * i + 1], s2 = s[3 * i + 2];
        const double ds0 = ds[3 * i + 0], ds1 = ds[3 * i + 1], ds2 = ds[3 * i + 2];
        double as = alpha_max;
        for (int k = 0; k < 512; ++k) {
            const double w1 = s1 + as * ds1;
            const double w2 = s2 + as * ds2;
            if (w2 > 0.0 && w1 > 0.0) {
                const double w0 = s0 + as * ds0;
                if (w1 * std::log(w2 / w1) - w0 > 0.0) break;
            }
            as *= step;
            if (!(as >= alpha_min) || as == 0.0 || k == 511) {
                as = 0.0;
                break;
            }
        }
        scratch_a[i] = std::min(az, as);
    }
}

static void CLARABEL_EXP_ATTR compute_barrier_range(std::size_t b, std::size_t e, const double* z,
                                                    const double* s, const double* dz,
                                                    const double* ds, double alpha,
                                                    double* scratch_a) {
    std::size_t i = b;
#if CLARABEL_EXP_AVX2
    const __m256d valpha = _mm256_set1_pd(alpha);
    const __m256d vone = _mm256_set1_pd(1.0);
    const __m256d vtwo = _mm256_set1_pd(2.0);
    const __m256d vthree = _mm256_set1_pd(3.0);
    const __m256d vzero = _mm256_setzero_pd();

    for (; i + 4 <= e; i += 4) {
        __m256d z0, z1, z2, dz0, dz1, dz2, s0, s1, s2, ds0, ds1, ds2;
        load4_3(z + 3 * i, z0, z1, z2);
        load4_3(dz + 3 * i, dz0, dz1, dz2);
        load4_3(s + 3 * i, s0, s1, s2);
        load4_3(ds + 3 * i, ds0, ds1, ds2);

        const __m256d cz0 = _mm256_fmadd_pd(valpha, dz0, z0);
        const __m256d cz1 = _mm256_fmadd_pd(valpha, dz1, z1);
        const __m256d cz2 = _mm256_fmadd_pd(valpha, dz2, z2);

        const __m256d cs0 = _mm256_fmadd_pd(valpha, ds0, s0);
        const __m256d cs1 = _mm256_fmadd_pd(valpha, ds1, s1);
        const __m256d cs2 = _mm256_fmadd_pd(valpha, ds2, s2);

        const __m256d dom_z = _mm256_and_pd(_mm256_cmp_pd(cz2, vzero, _CMP_GT_OQ),
                                            _mm256_cmp_pd(cz0, vzero, _CMP_LT_OQ));
        const __m256d safe_cz0 = _mm256_blendv_pd(_mm256_set1_pd(-1.0), cz0, dom_z);
        const __m256d safe_cz2 = _mm256_blendv_pd(vone, cz2, dom_z);
        const __m256d ld = logsafe4_pd(_mm256_div_pd(_mm256_sub_pd(vzero, safe_cz2), safe_cz0));
        const __m256d z_res = _mm256_fnmadd_pd(safe_cz0, ld, _mm256_sub_pd(cz1, safe_cz0));
        const __m256d feas_z = _mm256_and_pd(dom_z, _mm256_cmp_pd(z_res, vzero, _CMP_GT_OQ));
        const __m256d bd = _mm256_sub_pd(
            _mm256_sub_pd(vzero,
                          logsafe4_pd(_mm256_sub_pd(vzero, _mm256_mul_pd(safe_cz2, safe_cz0)))),
            logsafe4_pd(z_res));

        const __m256d dom_s = _mm256_and_pd(_mm256_cmp_pd(cs2, vzero, _CMP_GT_OQ),
                                            _mm256_cmp_pd(cs1, vzero, _CMP_GT_OQ));
        const __m256d safe_cs1 = _mm256_blendv_pd(vone, cs1, dom_s);
        const __m256d safe_cs2 = _mm256_blendv_pd(vone, cs2, dom_s);
        const __m256d s_res =
            _mm256_fmsub_pd(safe_cs1, logsafe4_pd(_mm256_div_pd(safe_cs2, safe_cs1)), cs0);
        const __m256d feas_s = _mm256_and_pd(dom_s, _mm256_cmp_pd(s_res, vzero, _CMP_GT_OQ));

        const __m256d z_arg =
            _mm256_blendv_pd(vone,
                             _mm256_sub_pd(_mm256_sub_pd(vone, _mm256_div_pd(cs0, safe_cs1)),
                                           logsafe4_pd(_mm256_div_pd(safe_cs1, safe_cs2))),
                             feas_s);
        const __m256d safe_zarg = _mm256_max_pd(vzero, z_arg);
        const __m256d omega = wright_omega4_pd(safe_zarg);
        const __m256d om1 = _mm256_sub_pd(omega, vone);
        const __m256d w2 = _mm256_div_pd(_mm256_mul_pd(om1, om1), omega);
        const __m256d bp =
            _mm256_sub_pd(_mm256_sub_pd(_mm256_fnmadd_pd(logsafe4_pd(safe_cs1), vtwo,
                                                         _mm256_sub_pd(vzero, logsafe4_pd(w2))),
                                        logsafe4_pd(safe_cs2)),
                          vthree);

        const __m256d feas = _mm256_and_pd(feas_z, feas_s);
        const __m256d sum = _mm256_blendv_pd(_mm256_set1_pd(kInf), _mm256_add_pd(bd, bp), feas);
        _mm256_storeu_pd(scratch_a + i, sum);
    }
#endif
    for (; i < e; ++i) {
        const double cz0 = z[3 * i + 0] + alpha * dz[3 * i + 0];
        const double cz1 = z[3 * i + 1] + alpha * dz[3 * i + 1];
        const double cz2 = z[3 * i + 2] + alpha * dz[3 * i + 2];
        const double cs0 = s[3 * i + 0] + alpha * ds[3 * i + 0];
        const double cs1 = s[3 * i + 1] + alpha * ds[3 * i + 1];
        const double cs2 = s[3 * i + 2] + alpha * ds[3 * i + 2];

        bool ok = (cz2 > 0.0 && cz0 < 0.0 && cs2 > 0.0 && cs1 > 0.0);
        double ld = 0.0, z_res = 0.0, s_res = 0.0;
        if (ok) {
            ld = logsafe(-cz2 / cz0);
            z_res = cz1 - cz0 - cz0 * ld;
            s_res = cs1 * logsafe(cs2 / cs1) - cs0;
            ok = (z_res > 0.0 && s_res > 0.0);
        }
        if (!ok) {
            scratch_a[i] = kInf;
            continue;
        }
        const double bd = -logsafe(-cz2 * cz0) - logsafe(z_res);
        const double z_arg = std::max(0.0, 1.0 - cs0 / cs1 - logsafe(cs1 / cs2));
        const double omega = wright_omega(z_arg);
        const double w2 = (omega - 1.0) * (omega - 1.0) / omega;
        const double bp = -logsafe(w2) - logsafe(cs1) * 2.0 - logsafe(cs2) - 3.0;
        scratch_a[i] = bd + bp;
    }
}
