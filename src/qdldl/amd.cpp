// Port of the AMD ordering algorithm used by Clarabel (crate `amd` 0.2.2,
// itself a port of SuiteSparse AMD).
// Copyright (c) 1996-2015 Timothy A. Davis, Patrick R. Amestoy and Iain S.
// Duff. Copyright (c) 2011-2021 Richard Lincoln. All Rights Reserved.
// Distributed under the BSD-3 license inherited from SuiteSparse AMD.

#include "qdldl/amd.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include "algebra/scalar.hpp"

namespace clarabel::amd {

namespace {

template <class I>
inline constexpr I kEmpty = I{-1};

template <class I>
inline constexpr I flip(I i) noexcept {
    return -i - I{2};
}

enum class Status : std::uint8_t { OK, Invalid, OkButJumbled };

Status valid(std::size_t n_row, std::size_t n_col, const std::size_t* a_p, const std::size_t* a_i) {
    if (a_p[0] != 0) return Status::Invalid;
    Status status = Status::OK;
    for (std::size_t j = 0; j < n_col; ++j) {
        const std::size_t p1 = a_p[j];
        const std::size_t p2 = a_p[j + 1];
        if (p1 > p2) return Status::Invalid;
        std::int64_t ilast = -1;
        for (std::size_t p = p1; p < p2; ++p) {
            const std::size_t r = a_i[p];
            if (r >= n_row) return Status::Invalid;
            const auto i = static_cast<std::int64_t>(r);
            if (i <= ilast) status = Status::OkButJumbled;
            ilast = i;
        }
    }
    return status;
}

void preprocess(std::size_t un, const std::size_t* a_p, const std::size_t* a_i,
                std::vector<std::size_t>& r_p, std::vector<std::size_t>& r_i) {
    std::vector<std::size_t> w(un, 0);
    std::vector<std::int64_t> flag(un, -1);

    for (std::size_t j = 0; j < un; ++j) {
        const std::size_t p1 = a_p[j];
        const std::size_t p2 = a_p[j + 1];
        for (std::size_t p = p1; p < p2; ++p) {
            const std::size_t i = a_i[p];
            if (std::cmp_not_equal(flag[i], j)) {
                ++w[i];
                flag[i] = static_cast<std::int64_t>(j);
            }
        }
    }

    const std::size_t nz = a_p[un];
    r_p.assign(un + 1, 0);
    r_i.assign(std::max<std::size_t>(nz, 1), 0);
    for (std::size_t i = 0; i < un; ++i) r_p[i + 1] = r_p[i] + w[i];
    for (std::size_t i = 0; i < un; ++i) {
        w[i] = r_p[i];
        flag[i] = -1;
    }
    for (std::size_t j = 0; j < un; ++j) {
        const std::size_t p1 = a_p[j];
        const std::size_t p2 = a_p[j + 1];
        for (std::size_t p = p1; p < p2; ++p) {
            const std::size_t i = a_i[p];
            if (std::cmp_not_equal(flag[i], j)) {
                r_i[w[i]++] = j;
                flag[i] = static_cast<std::int64_t>(j);
            }
        }
    }
}

template <class U>
std::size_t aat(std::size_t un, const std::size_t* a_p, const std::size_t* a_i, Info& info,
                std::vector<U>& len) {
    len.assign(un, U{0});
    std::vector<std::size_t> t_p(un, 0);

    info = Info{};

    std::size_t nzdiag = 0;
    std::size_t nzboth = 0;
    const std::size_t nz = a_p[un];

    for (std::size_t k = 0; k < un; ++k) {
        const std::size_t p1 = a_p[k];
        const std::size_t p2 = a_p[k + 1];
        std::size_t p = p1;
        while (p < p2) {
            const std::size_t j = a_i[p];
            if (j < k) {
                ++len[j];
                ++len[k];
                ++p;
            } else if (j == k) {
                ++p;
                ++nzdiag;
                break;
            } else {
                break;
            }
            const std::size_t pj2 = a_p[j + 1];
            std::size_t pj = t_p[j];
            while (pj < pj2) {
                const std::size_t i = a_i[pj];
                if (i < k) {
                    ++len[i];
                    ++len[j];
                    ++pj;
                } else if (i == k) {
                    ++pj;
                    ++nzboth;
                    break;
                } else {
                    break;
                }
            }
            t_p[j] = pj;
        }
        t_p[k] = p;
    }
    for (std::size_t j = 0; j < un; ++j) {
        for (std::size_t pj = t_p[j]; pj < a_p[j + 1]; ++pj) {
            const std::size_t i = a_i[pj];
            ++len[i];
            ++len[j];
        }
    }

    const double sym = (nz == nzdiag)
                           ? 1.0
                           : (2.0 * static_cast<double>(nzboth)) / static_cast<double>(nz - nzdiag);
    std::size_t nzaat = 0;
    for (std::size_t k = 0; k < un; ++k) nzaat += static_cast<std::size_t>(len[k]);

    info.n = un;
    info.nz = nz;
    info.symmetry = sym != 0.0;
    info.nz_diag = nzdiag;
    info.nz_a_plus_at = nzaat;
    return nzaat;
}

template <class U>
U clear_flag(U wflg, U wbig, U* w, std::size_t n) {
    if (wflg < 2 || wflg >= wbig) {
        for (std::size_t x = 0; x < n; ++x) {
            if (w[x] != 0) w[x] = 1;
        }
        return 2;
    }
    return wflg;
}

template <class I>
std::size_t post_tree(std::size_t root, std::size_t k, I* child, const I* sibling, I* order,
                      I* stack) {
    std::ptrdiff_t head = 0;
    stack[0] = static_cast<I>(root);
    while (head >= 0) {
        const I i = stack[head];
        const auto ui = static_cast<std::size_t>(i);
        if (child[ui] != kEmpty<I>) {
            I f = child[ui];
            while (f != kEmpty<I>) {
                ++head;
                f = sibling[static_cast<std::size_t>(f)];
            }
            std::ptrdiff_t h = head;
            f = child[ui];
            while (f != kEmpty<I>) {
                stack[h] = f;
                --h;
                f = sibling[static_cast<std::size_t>(f)];
            }
            child[ui] = kEmpty<I>;
        } else {
            --head;
            order[ui] = static_cast<I>(k);
            ++k;
        }
    }
    return k;
}

template <class I>
void postorder(std::size_t nn, const I* parent, const I* nv, const I* f_size, I* order, I* work3n) {
    I* child = work3n;
    I* sibling = work3n + nn;
    I* stack = work3n + 2 * nn;
    std::fill_n(child, nn, kEmpty<I>);
    std::fill_n(sibling, nn, kEmpty<I>);

    for (std::size_t jj = nn; jj-- > 0;) {
        if (nv[jj] > 0) {
            const I p = parent[jj];
            if (p != kEmpty<I>) {
                const auto up = static_cast<std::size_t>(p);
                sibling[jj] = child[up];
                child[up] = static_cast<I>(jj);
            }
        }
    }

    for (std::size_t i = 0; i < nn; ++i) {
        if (nv[i] > 0 && child[i] != kEmpty<I>) {
            I fprev = kEmpty<I>;
            I maxfrsize = kEmpty<I>;
            I bigfprev = kEmpty<I>;
            I bigf = kEmpty<I>;
            I f = child[i];
            while (f != kEmpty<I>) {
                const I frsize = f_size[static_cast<std::size_t>(f)];
                if (frsize >= maxfrsize) {
                    maxfrsize = frsize;
                    bigfprev = fprev;
                    bigf = f;
                }
                fprev = f;
                f = sibling[static_cast<std::size_t>(f)];
            }
            const I fnext = sibling[static_cast<std::size_t>(bigf)];
            if (fnext != kEmpty<I>) {
                if (bigfprev == kEmpty<I>) {
                    child[i] = fnext;
                } else {
                    sibling[static_cast<std::size_t>(bigfprev)] = fnext;
                }
                sibling[static_cast<std::size_t>(bigf)] = kEmpty<I>;
                sibling[static_cast<std::size_t>(fprev)] = bigf;
            }
        }
    }

    std::fill_n(order, nn, kEmpty<I>);
    std::size_t k = 0;
    for (std::size_t i = 0; i < nn; ++i) {
        if (parent[i] == kEmpty<I> && nv[i] > 0) {
            k = post_tree<I>(i, k, child, sibling, order, stack);
        }
    }
}

template <class I>
void amd_2(std::size_t un, I* pe, I* iw, std::make_unsigned_t<I>* len, std::size_t iwlen,
           std::size_t pfree, double alpha, bool aggressive_flag, Info& info,
           std::vector<std::size_t>& out_perm, std::vector<std::size_t>& out_iperm) {
    using U = std::make_unsigned_t<I>;
    std::vector<I> ibuf(5 * un);
    std::vector<U> ubuf(2 * un);
    I* head = ibuf.data();
    I* nv = ibuf.data() + un;
    I* next = ibuf.data() + 2 * un;
    I* last = ibuf.data() + 3 * un;
    I* e_len = ibuf.data() + 4 * un;
    U* degree = ubuf.data();
    U* w = ubuf.data() + un;

    std::uint32_t hash = 0;

    std::size_t lnz = 0;
    std::size_t ndiv = 0;
    std::size_t nms_lu = 0;
    std::size_t nms_ldl = 0;
    std::size_t dmax = 1;
    I me = kEmpty<I>;

    std::size_t mindeg = 0;
    std::size_t ncmpa = 0;
    std::size_t nel = 0;
    std::size_t lemax = 0;

    const int aggressive = aggressive_flag ? 1 : 0;
    std::size_t dense = (alpha < 0.0)
                            ? (un > 2 ? un - 2 : 0)
                            : static_cast<std::size_t>(alpha * std::sqrt(static_cast<double>(un)));
    dense = std::max<std::size_t>(16, dense);
    dense = std::min(un, dense);

    for (std::size_t i = 0; i < un; ++i) {
        last[i] = kEmpty<I>;
        head[i] = kEmpty<I>;
        next[i] = kEmpty<I>;
        nv[i] = 1;
        w[i] = 1;
        e_len[i] = 0;
        degree[i] = len[i];
    }

    const U wbig = std::numeric_limits<U>::max() - static_cast<U>(un);
    U wflg = clear_flag<U>(0, wbig, w, un);
    I ndense = 0;

    for (std::size_t i = 0; i < un; ++i) {
        const auto deg = static_cast<std::size_t>(degree[i]);
        if (deg == 0) {
            e_len[i] = flip<I>(1);
            ++nel;
            pe[i] = kEmpty<I>;
            w[i] = 0;
        } else if (deg > dense) {
            ++ndense;
            nv[i] = 0;
            e_len[i] = kEmpty<I>;
            ++nel;
            pe[i] = kEmpty<I>;
        } else {
            const I inext = head[deg];
            if (inext != kEmpty<I>) last[static_cast<std::size_t>(inext)] = static_cast<I>(i);
            next[i] = inext;
            head[deg] = static_cast<I>(i);
        }
    }

    while (nel < un) {
        std::size_t deg = mindeg;
        while (deg < un) {
            me = head[deg];
            if (me != kEmpty<I>) break;
            ++deg;
        }
        mindeg = deg;

        const auto ume = static_cast<std::size_t>(me);
        I inext = next[ume];
        if (inext != kEmpty<I>) last[static_cast<std::size_t>(inext)] = kEmpty<I>;
        head[deg] = inext;

        const I elenme = e_len[ume];
        I nvpiv = nv[ume];
        nel += static_cast<std::size_t>(nvpiv);

        nv[ume] = -nvpiv;
        I degme = 0;

        I pme1 = 0;
        I pme2 = 0;
        if (elenme == 0) {
            pme1 = pe[ume];
            pme2 = pme1 - 1;
            const I end = pme1 + static_cast<I>(len[ume]) - 1;
            for (I p = pme1; p <= end; ++p) {
                const I i = iw[static_cast<std::size_t>(p)];
                const auto ui = static_cast<std::size_t>(i);
                const I nvi = nv[ui];
                if (nvi > 0) {
                    degme += nvi;
                    nv[ui] = -nvi;
                    ++pme2;
                    iw[static_cast<std::size_t>(pme2)] = i;
                    const I ilast = last[ui];
                    inext = next[ui];
                    if (inext != kEmpty<I>) last[static_cast<std::size_t>(inext)] = ilast;
                    if (ilast != kEmpty<I>) {
                        next[static_cast<std::size_t>(ilast)] = inext;
                    } else {
                        head[static_cast<std::size_t>(degree[ui])] = inext;
                    }
                }
            }
        } else {
            I p = pe[ume];
            pme1 = static_cast<I>(pfree);
            const std::size_t slenme =
                static_cast<std::size_t>(len[ume]) - static_cast<std::size_t>(elenme);
            for (I knt1 = 1; knt1 <= elenme + 1; ++knt1) {
                I e;
                I pj;
                std::size_t ln;
                if (knt1 > elenme) {
                    e = me;
                    pj = p;
                    ln = slenme;
                } else {
                    e = iw[static_cast<std::size_t>(p)];
                    ++p;
                    pj = pe[static_cast<std::size_t>(e)];
                    ln = static_cast<std::size_t>(len[static_cast<std::size_t>(e)]);
                }
                const auto ue = static_cast<std::size_t>(e);
                for (std::size_t knt2 = 1; knt2 <= ln; ++knt2) {
                    const I i = iw[static_cast<std::size_t>(pj)];
                    ++pj;
                    const auto ui = static_cast<std::size_t>(i);
                    const I nvi = nv[ui];
                    if (nvi > 0) {
                        if (pfree >= iwlen) {
                            pe[ume] = p;
                            len[ume] -= static_cast<U>(knt1);
                            if (len[ume] == 0) pe[ume] = kEmpty<I>;
                            pe[ue] = pj;
                            len[ue] = static_cast<U>(ln - knt2);
                            if (len[ue] == 0) pe[ue] = kEmpty<I>;
                            ++ncmpa;
                            for (std::size_t j = 0; j < un; ++j) {
                                const I pn = pe[j];
                                if (pn >= 0) {
                                    pe[j] = iw[static_cast<std::size_t>(pn)];
                                    iw[static_cast<std::size_t>(pn)] = flip<I>(static_cast<I>(j));
                                }
                            }
                            std::size_t psrc = 0;
                            std::size_t pdst = 0;
                            const std::size_t pend = static_cast<std::size_t>(pme1) - 1;
                            while (psrc <= pend) {
                                const I jj = flip<I>(iw[psrc]);
                                ++psrc;
                                if (jj >= 0) {
                                    const auto ujj = static_cast<std::size_t>(jj);
                                    iw[pdst] = pe[ujj];
                                    pe[ujj] = static_cast<I>(pdst);
                                    ++pdst;
                                    const auto lenj = static_cast<std::size_t>(len[ujj]);
                                    for (std::size_t knt3 = 0; knt3 + 1 < lenj; ++knt3) {
                                        iw[pdst] = iw[psrc];
                                        ++pdst;
                                        ++psrc;
                                    }
                                }
                            }
                            const std::size_t p1 = pdst;
                            psrc = static_cast<std::size_t>(pme1);
                            while (psrc < pfree) {
                                iw[pdst] = iw[psrc];
                                ++pdst;
                                ++psrc;
                            }
                            pme1 = static_cast<I>(p1);
                            pfree = pdst;
                            pj = pe[ue];
                            p = pe[ume];
                        }
                        degme += nvi;
                        nv[ui] = -nvi;
                        iw[pfree] = i;
                        ++pfree;

                        const I ilast = last[ui];
                        inext = next[ui];
                        if (inext != kEmpty<I>) last[static_cast<std::size_t>(inext)] = ilast;
                        if (ilast != kEmpty<I>) {
                            next[static_cast<std::size_t>(ilast)] = inext;
                        } else {
                            head[static_cast<std::size_t>(degree[ui])] = inext;
                        }
                    }
                }
                if (e != me) {
                    pe[ue] = flip<I>(me);
                    w[ue] = 0;
                }
            }
            pme2 = static_cast<I>(pfree) - 1;
        }

        degree[ume] = static_cast<U>(degme);
        pe[ume] = pme1;
        len[ume] = static_cast<U>(pme2 - pme1 + 1);
        e_len[ume] = flip<I>(nvpiv + degme);

        wflg = clear_flag<U>(wflg, wbig, w, un);

        for (I pme = pme1; pme <= pme2; ++pme) {
            const I i = iw[static_cast<std::size_t>(pme)];
            const auto ui = static_cast<std::size_t>(i);
            const I eln = e_len[ui];
            if (eln > 0) {
                const I nvi = -nv[ui];
                const U wnvi = wflg - static_cast<U>(nvi);
                for (I p = pe[ui]; p <= pe[ui] + eln - 1; ++p) {
                    const auto ue = static_cast<std::size_t>(iw[static_cast<std::size_t>(p)]);
                    U we = w[ue];
                    if (we >= wflg) {
                        we -= static_cast<U>(nvi);
                    } else if (we != 0) {
                        we = degree[ue] + wnvi;
                    }
                    w[ue] = we;
                }
            }
        }

        for (I pme = pme1; pme <= pme2; ++pme) {
            const I i = iw[static_cast<std::size_t>(pme)];
            const auto ui = static_cast<std::size_t>(i);
            const I p1 = pe[ui];
            const I p2 = p1 + e_len[ui] - 1;
            I pn = p1;
            hash = 0;
            deg = 0;
            if (aggressive != 0) {
                for (I p = p1; p <= p2; ++p) {
                    const I e = iw[static_cast<std::size_t>(p)];
                    const auto ue = static_cast<std::size_t>(e);
                    const U we = w[ue];
                    if (we != 0) {
                        const auto dext = static_cast<std::size_t>(we - wflg);
                        if (dext > 0) {
                            deg += dext;
                            iw[static_cast<std::size_t>(pn)] = e;
                            ++pn;
                            hash += static_cast<std::uint32_t>(e);
                        } else {
                            pe[ue] = flip<I>(me);
                            w[ue] = 0;
                        }
                    }
                }
            } else {
                for (I p = p1; p <= p2; ++p) {
                    const I e = iw[static_cast<std::size_t>(p)];
                    const auto ue = static_cast<std::size_t>(e);
                    const U we = w[ue];
                    if (we != 0) {
                        const auto dext = static_cast<std::size_t>(we - wflg);
                        deg += dext;
                        iw[static_cast<std::size_t>(pn)] = e;
                        ++pn;
                        hash += static_cast<std::uint32_t>(e);
                    }
                }
            }

            e_len[ui] = pn - p1 + 1;
            const I p3 = pn;
            const I p4 = p1 + static_cast<I>(len[ui]);
            for (I p = p2 + 1; p < p4; ++p) {
                const I j = iw[static_cast<std::size_t>(p)];
                const I nvj = nv[static_cast<std::size_t>(j)];
                if (nvj > 0) {
                    deg += static_cast<std::size_t>(nvj);
                    iw[static_cast<std::size_t>(pn)] = j;
                    ++pn;
                    hash += static_cast<std::uint32_t>(j);
                }
            }

            if (e_len[ui] == 1 && p3 == pn) {
                pe[ui] = flip<I>(me);
                const I nvi = -nv[ui];
                degme -= nvi;
                nvpiv += nvi;
                nel += static_cast<std::size_t>(nvi);
                nv[ui] = 0;
                e_len[ui] = kEmpty<I>;
            } else {
                degree[ui] = static_cast<U>(std::min<std::size_t>(degree[ui], deg));
                iw[static_cast<std::size_t>(pn)] = iw[static_cast<std::size_t>(p3)];
                iw[static_cast<std::size_t>(p3)] = iw[static_cast<std::size_t>(p1)];
                iw[static_cast<std::size_t>(p1)] = me;
                len[ui] = static_cast<U>(pn - p1 + 1);

                hash = static_cast<std::uint32_t>(hash % static_cast<std::uint32_t>(un));
                const I j = head[hash];
                if (j <= kEmpty<I>) {
                    next[ui] = flip<I>(j);
                    head[hash] = flip<I>(i);
                } else {
                    next[ui] = last[static_cast<std::size_t>(j)];
                    last[static_cast<std::size_t>(j)] = i;
                }
                last[ui] = static_cast<I>(hash);
            }
        }

        degree[ume] = static_cast<U>(degme);
        lemax = std::max(lemax, static_cast<std::size_t>(degme));
        wflg += static_cast<U>(lemax);
        wflg = clear_flag<U>(wflg, wbig, w, un);

        for (I pme = pme1; pme <= pme2; ++pme) {
            I i = iw[static_cast<std::size_t>(pme)];
            if (nv[static_cast<std::size_t>(i)] < 0) {
                hash = static_cast<std::uint32_t>(last[static_cast<std::size_t>(i)]);
                I j = head[hash];
                if (j == kEmpty<I>) {
                    i = kEmpty<I>;
                } else if (j < kEmpty<I>) {
                    i = flip<I>(j);
                    head[hash] = kEmpty<I>;
                } else {
                    i = last[static_cast<std::size_t>(j)];
                    last[static_cast<std::size_t>(j)] = kEmpty<I>;
                }
                while (i != kEmpty<I> && next[static_cast<std::size_t>(i)] != kEmpty<I>) {
                    const auto ui = static_cast<std::size_t>(i);
                    const auto ln = static_cast<std::size_t>(len[ui]);
                    const I eln = e_len[ui];
                    for (I p = pe[ui] + 1; p <= pe[ui] + static_cast<I>(ln) - 1; ++p) {
                        w[static_cast<std::size_t>(iw[static_cast<std::size_t>(p)])] = wflg;
                    }
                    I jlast = i;
                    j = next[ui];
                    while (j != kEmpty<I>) {
                        const auto uj = static_cast<std::size_t>(j);
                        bool ok = (static_cast<std::size_t>(len[uj]) == ln) && (e_len[uj] == eln);
                        for (I p = pe[uj] + 1; ok && p <= pe[uj] + static_cast<I>(ln) - 1; ++p) {
                            if (w[static_cast<std::size_t>(iw[static_cast<std::size_t>(p)])] !=
                                wflg) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) {
                            pe[uj] = flip<I>(i);
                            nv[ui] += nv[uj];
                            nv[uj] = 0;
                            e_len[uj] = kEmpty<I>;
                            j = next[uj];
                            next[static_cast<std::size_t>(jlast)] = j;
                        } else {
                            jlast = j;
                            j = next[uj];
                        }
                    }
                    ++wflg;
                    i = next[ui];
                }
            }
        }

        I p = pme1;
        const std::size_t nleft = un - nel;
        for (I pme = pme1; pme <= pme2; ++pme) {
            const I i = iw[static_cast<std::size_t>(pme)];
            const auto ui = static_cast<std::size_t>(i);
            const I nvi = -nv[ui];
            if (nvi > 0) {
                nv[ui] = nvi;
                deg = static_cast<std::size_t>(degree[ui]) + static_cast<std::size_t>(degme) -
                      static_cast<std::size_t>(nvi);
                deg = std::min(deg, nleft - static_cast<std::size_t>(nvi));
                inext = head[deg];
                if (inext != kEmpty<I>) last[static_cast<std::size_t>(inext)] = i;
                next[ui] = inext;
                last[ui] = kEmpty<I>;
                head[deg] = i;
                mindeg = std::min(mindeg, deg);
                degree[ui] = static_cast<U>(deg);
                iw[static_cast<std::size_t>(p)] = i;
                ++p;
            }
        }

        nv[ume] = nvpiv;
        len[ume] = static_cast<U>(p - pme1);
        if (len[ume] == 0) {
            pe[ume] = kEmpty<I>;
            w[ume] = 0;
        }
        if (elenme != 0) pfree = static_cast<std::size_t>(p);

        {
            const std::int64_t f = nvpiv;
            const std::int64_t r = degme + ndense;
            dmax = std::max(dmax, static_cast<std::size_t>(f + r));
            const std::int64_t lnzme = f * r + (f - 1) * f / 2;
            lnz += static_cast<std::size_t>(lnzme);
            ndiv += static_cast<std::size_t>(lnzme);
            const std::int64_t s = f * r * r + r * (f - 1) * f + (f - 1) * f * (2 * f - 1) / 6;
            nms_lu += static_cast<std::size_t>(s);
            nms_ldl += static_cast<std::size_t>((s + lnzme) / 2);
        }
    }

    {
        const std::int64_t f = ndense;
        dmax = std::max(dmax, static_cast<std::size_t>(ndense));
        const std::int64_t lnzme = (f - 1) * f / 2;
        lnz += static_cast<std::size_t>(lnzme);
        ndiv += static_cast<std::size_t>(lnzme);
        const std::int64_t s = (f - 1) * f * (2 * f - 1) / 6;
        nms_lu += static_cast<std::size_t>(s);
        nms_ldl += static_cast<std::size_t>((s + lnzme) / 2);
        info.lnz = lnz;
        info.n_div = ndiv;
        info.n_mult_subs_ldl = nms_ldl;
        info.n_mult_subs_lu = nms_lu;
        info.n_dense = static_cast<std::size_t>(ndense);
        info.d_max = dmax;
        info.n_cmp_a = ncmpa;
    }

    for (std::size_t i = 0; i < un; ++i) pe[i] = flip<I>(pe[i]);
    for (std::size_t i = 0; i < un; ++i) e_len[i] = flip<I>(e_len[i]);

    for (std::size_t i = 0; i < un; ++i) {
        if (nv[i] == 0) {
            I j = pe[i];
            if (j == kEmpty<I>) continue;
            while (nv[static_cast<std::size_t>(j)] == 0) {
                j = pe[static_cast<std::size_t>(j)];
            }
            const I e = j;
            j = static_cast<I>(i);
            while (nv[static_cast<std::size_t>(j)] == 0) {
                const I jnext = pe[static_cast<std::size_t>(j)];
                pe[static_cast<std::size_t>(j)] = e;
                j = jnext;
            }
        }
    }

    // Reuse degree/w/last/next? Need 4*un I space: head/last + degree/w not enough, use 4*un I
    // buffer. Actually we only need order[un] + 3*un scratch, and w (size U) + head/last/degree can
    // be reused if sizeof(U)==sizeof(I)! Using a single 4*un I vector is clean and safe.
    std::vector<I> post_buf(4 * un);
    I* order = post_buf.data();
    postorder<I>(un, pe, nv, e_len, order, post_buf.data() + un);

    std::fill_n(head, un, kEmpty<I>);
    std::fill_n(next, un, kEmpty<I>);
    for (std::size_t e = 0; e < un; ++e) {
        const I k = order[e];
        if (k != kEmpty<I>) head[static_cast<std::size_t>(k)] = static_cast<I>(e);
    }

    nel = 0;
    for (std::size_t k = 0; k < un; ++k) {
        const I e = head[k];
        if (e == kEmpty<I>) break;
        const auto ue = static_cast<std::size_t>(e);
        next[ue] = static_cast<I>(nel);
        nel += static_cast<std::size_t>(nv[ue]);
    }

    for (std::size_t i = 0; i < un; ++i) {
        if (nv[i] == 0) {
            const I e = pe[i];
            if (e != kEmpty<I>) {
                const auto ue = static_cast<std::size_t>(e);
                next[i] = next[ue];
                next[ue] += 1;
            } else {
                next[i] = static_cast<I>(nel);
                ++nel;
            }
        }
    }

    for (std::size_t i = 0; i < un; ++i) {
        last[static_cast<std::size_t>(next[i])] = static_cast<I>(i);
    }

    out_iperm.resize(un);
    out_perm.resize(un);
    for (std::size_t i = 0; i < un; ++i) {
        out_iperm[i] = static_cast<std::size_t>(next[i]);
        out_perm[i] = static_cast<std::size_t>(last[i]);
    }
}

template <class I>
OrderResult run_amd(std::size_t n, const std::size_t* c_p, const std::size_t* c_i,
                    double dense_alpha, bool aggressive) {
    using U = std::make_unsigned_t<I>;
    OrderResult out;
    std::vector<U> len;
    const std::size_t nzaat = aat<U>(n, c_p, c_i, out.info, len);
    const std::size_t iwlen = nzaat + (nzaat / 5) + n;

    std::vector<I> p_e(n);
    std::vector<std::size_t> s_p(n);
    std::vector<std::size_t> t_p(n, 0);
    std::vector<I> i_w(iwlen);

    std::size_t pfree = 0;
    for (std::size_t j = 0; j < n; ++j) {
        p_e[j] = static_cast<I>(pfree);
        s_p[j] = pfree;
        pfree += static_cast<std::size_t>(len[j]);
    }

    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t p1 = c_p[k];
        const std::size_t p2 = c_p[k + 1];
        std::size_t p = p1;
        while (p < p2) {
            const std::size_t j = c_i[p];
            if (j < k) {
                i_w[s_p[j]++] = static_cast<I>(k);
                i_w[s_p[k]++] = static_cast<I>(j);
                ++p;
            } else if (j == k) {
                ++p;
                break;
            } else {
                break;
            }
            std::size_t pj = t_p[j];
            const std::size_t pj2 = c_p[j + 1];
            while (pj < pj2) {
                const std::size_t i = c_i[pj];
                if (i < k) {
                    i_w[s_p[i]++] = static_cast<I>(j);
                    i_w[s_p[j]++] = static_cast<I>(i);
                    ++pj;
                } else if (i == k) {
                    ++pj;
                    break;
                } else {
                    break;
                }
            }
            t_p[j] = pj;
        }
        t_p[k] = p;
    }
    for (std::size_t j = 0; j < n; ++j) {
        const std::size_t p2 = c_p[j + 1];
        for (std::size_t pj = t_p[j]; pj < p2; ++pj) {
            const std::size_t i = c_i[pj];
            i_w[s_p[i]++] = static_cast<I>(j);
            i_w[s_p[j]++] = static_cast<I>(i);
        }
    }

    amd_2<I>(n, p_e.data(), i_w.data(), len.data(), iwlen, pfree, dense_alpha, aggressive, out.info,
             out.perm, out.iperm);
    return out;
}

}  // namespace

OrderResult order(std::size_t n, const std::vector<std::size_t>& colptr,
                  const std::vector<std::size_t>& rowval, double dense_alpha, bool aggressive) {
    OrderResult out;
    out.info = Info{};
    if (n == 0) return out;
    auto identity_fallback = [&](std::size_t nz_count) {
        out.info.nz = nz_count;
        out.perm.resize(n);
        out.iperm.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            out.perm[i] = i;
            out.iperm[i] = i;
        }
        return out;
    };
    if (colptr.size() < n + 1) return identity_fallback(0);
    const std::size_t nz = colptr[n];
    if (rowval.size() < nz) return identity_fallback(0);
    const Status status = valid(n, n, colptr.data(), rowval.data());
    if (status == Status::Invalid) return identity_fallback(nz);

    std::vector<std::size_t> c_p_buf;
    std::vector<std::size_t> c_i_buf;
    const std::size_t* c_p = colptr.data();
    const std::size_t* c_i = rowval.data();
    if (status == Status::OkButJumbled) {
        preprocess(n, colptr.data(), rowval.data(), c_p_buf, c_i_buf);
        c_p = c_p_buf.data();
        c_i = c_i_buf.data();
    }

    if (n <= 500'000'000 && nz <= 500'000'000) {
        return run_amd<std::int32_t>(n, c_p, c_i, dense_alpha, aggressive);
    }
    return run_amd<std::int64_t>(n, c_p, c_i, dense_alpha, aggressive);
}

}  // namespace clarabel::amd
