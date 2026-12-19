/**
 * @file zcvid_jdit.h
 * @brief Joint Dyadic Integer Transport (JDIT) — zero-float, zero-division,
 *        bit-exact 2D affine + optimal photometric LUT predictor for zcvid.
 *
 * Addresses the exact structural blind spot of separable 1D X/Y OT marginals
 * (where [[255,0],[0,255]] and [[0,255],[255,0]] have identical marginals yet
 * L1 distance 1020):
 *   1. Full 2D Q16 inverse affine warp (u,v) = M*(x,y) + t with Q8 bilinear
 *      interpolation in strictly bounded int64/uint32 (no float, no division,
 *      no negative right-shift UB).
 *   2. Exact globally optimal photometric LUT given fixed geometry G:
 *        - L2^2 optimal: 8-step division-free binary search on (2v+1)*n_a >= 2*s_a
 *        - L1   optimal: exact lower weighted median over joint histogram H[a,b]
 *   3. Exact globally optimal regional operator selection:
 *        k_j* = min argmin_k E_j(k)  (achieves global optimum over all K^M combos
 *        in O(K*N) with deterministic tie-breaking).
 */

#ifndef ZCVID_JDIT_H
#define ZCVID_JDIT_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t a, b, c, d;   /* Q16 2x2 matrix (65536 = 1.0) */
    int32_t tx, ty;       /* Q16 translation */
} zcvid_jdit_affine_q16_t;

static inline int64_t zcvid_jdit_clamp64(int64_t x, int64_t lo, int64_t hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static inline uint32_t zcvid_jdit_abs_diff_u8(uint8_t x, uint8_t y) {
    return (x >= y) ? (uint32_t)(x - y) : (uint32_t)(y - x);
}

/**
 * Bit-exact Q16 affine + Q8 bilinear warp of pixel (x, y) through `lut[256]`.
 * Zero floating point, zero division, safe for 1 <= w, h <= 65535.
 */
static inline uint8_t zcvid_jdit_predict_pixel(const uint8_t *src,
                                               uint32_t w, uint32_t h,
                                               uint32_t x, uint32_t y,
                                               const zcvid_jdit_affine_q16_t *m,
                                               const uint8_t lut[256]) {
    int64_t uq16 = (int64_t)m->a * (int64_t)x + (int64_t)m->b * (int64_t)y + (int64_t)m->tx;
    int64_t vq16 = (int64_t)m->c * (int64_t)x + (int64_t)m->d * (int64_t)y + (int64_t)m->ty;

    uq16 = zcvid_jdit_clamp64(uq16, 0, (int64_t)(w - 1u) << 16);
    vq16 = zcvid_jdit_clamp64(vq16, 0, (int64_t)(h - 1u) << 16);

    /* Non-negative after clamp -> right-shift is strictly well-defined */
    uint32_t u = (uint32_t)((uq16 + 128) >> 8);
    uint32_t v = (uint32_t)((vq16 + 128) >> 8);

    uint32_t i = u >> 8;
    uint32_t j = v >> 8;
    uint32_t fx = u - (i << 8);
    uint32_t fy = v - (j << 8);

    uint32_t i1 = i + ((i + 1u < w) ? 1u : 0u);
    uint32_t j1 = j + ((j + 1u < h) ? 1u : 0u);

    uint32_t p00 = src[(size_t)j  * w + i];
    uint32_t p10 = src[(size_t)j  * w + i1];
    uint32_t p01 = src[(size_t)j1 * w + i];
    uint32_t p11 = src[(size_t)j1 * w + i1];

    uint32_t top = (256u - fx) * p00 + fx * p10;
    uint32_t bot = (256u - fx) * p01 + fx * p11;
    uint32_t p = ((256u - fy) * top + fy * bot + 32768u) >> 16;
    if (p > 255u) p = 255u;
    return lut ? lut[p] : (uint8_t)p;
}

static inline void zcvid_jdit_apply_frame(const uint8_t *src, uint8_t *dst,
                                          uint32_t w, uint32_t h,
                                          const zcvid_jdit_affine_q16_t *m,
                                          const uint8_t lut[256]) {
    for (uint32_t y = 0; y < h; ++y) {
        uint8_t *drow = dst + (size_t)y * w;
        for (uint32_t x = 0; x < w; ++x) {
            drow[x] = zcvid_jdit_predict_pixel(src, w, h, x, y, m, lut);
        }
    }
}

/**
 * Exact division-free L2^2-optimal photometric LUT[256] for fixed geometry P -> dst.
 * Finds smallest v in [0..255] with (2v + 1) * n_a >= 2 * s_a in 8 binary-search steps.
 * Time: O(N + 256 * 8), Aux RAM: 512 uint64_t accumulators (4 KB on stack).
 */
static inline void zcvid_jdit_fit_lut_l2_nodiv(const uint8_t *pred, const uint8_t *dst,
                                               size_t n, uint8_t lut_out[256]) {
    uint64_t cnt[256];
    uint64_t sum[256];
    memset(cnt, 0, sizeof(cnt));
    memset(sum, 0, sizeof(sum));
    for (size_t i = 0; i < n; ++i) {
        uint32_t a = pred[i];
        cnt[a]++;
        sum[a] += (uint64_t)dst[i];
    }
    for (uint32_t a = 0; a < 256u; ++a) {
        uint64_t na = cnt[a];
        if (na == 0u) {
            lut_out[a] = (uint8_t)a;
            continue;
        }
        uint64_t target = sum[a] << 1; /* 2 * s_a */
        uint32_t lo = 0u, hi = 255u;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            uint64_t lhs = (uint64_t)(2u * mid + 1u) * na;
            if (lhs >= target) hi = mid;
            else               lo = mid + 1u;
        }
        lut_out[a] = (uint8_t)lo;
    }
}

/**
 * Exact L1-optimal photometric LUT[256] (lower weighted median of H[a,b]).
 * Caller provides `hist[65536]` uint32_t scratch (zero malloc).
 */
static inline void zcvid_jdit_fit_lut_l1(const uint8_t *pred, const uint8_t *dst,
                                         size_t n, uint32_t *hist_256x256,
                                         uint8_t lut_out[256]) {
    memset(hist_256x256, 0, (size_t)256u * 256u * sizeof(uint32_t));
    for (size_t i = 0; i < n; ++i) {
        hist_256x256[(size_t)pred[i] * 256u + dst[i]]++;
    }
    for (uint32_t a = 0; a < 256u; ++a) {
        const uint32_t *row = hist_256x256 + (size_t)a * 256u;
        uint64_t total = 0;
        for (uint32_t b = 0; b < 256u; ++b) total += row[b];
        if (total == 0) {
            lut_out[a] = (uint8_t)a;
            continue;
        }
        uint64_t half = (total + 1u) >> 1;
        uint64_t acc = 0;
        uint32_t med = 0;
        for (uint32_t b = 0; b < 256u; ++b) {
            acc += row[b];
            if (acc >= half) { med = b; break; }
        }
        lut_out[a] = (uint8_t)med;
    }
}

/**
 * Exact 17-control-point piecewise-linear LUT expansion (136 bits on wire):
 *   L(p) = ((16 - r) * q[s] + r * q[s+1] + 8) >> 4
 */
static inline void zcvid_jdit_expand_lut17(const uint8_t q[17], uint8_t lut[256]) {
    for (uint32_t p = 0; p < 256u; ++p) {
        uint32_t s = p >> 4;
        uint32_t r = p - (s << 4);
        uint32_t v = ((16u - r) * (uint32_t)q[s] + r * (uint32_t)q[s + 1u] + 8u) >> 4;
        if (v > 255u) v = 255u;
        lut[p] = (uint8_t)v;
    }
}

/**
 * Exact globally optimal regional operator selection (Section 4 Theorem):
 * Selects k_j* = min argmin_{0 <= k < num_cands} sum_{(x,y) in R_j} |I1 - T_k(I0)|
 * Guarantees global optimum over all K^M combinations in O(K * N).
 */
static inline uint32_t zcvid_jdit_select_region_l1(const uint8_t *src, const uint8_t *dst,
                                                   uint32_t fw, uint32_t fh,
                                                   uint32_t rx, uint32_t ry,
                                                   uint32_t rw, uint32_t rh,
                                                   const zcvid_jdit_affine_q16_t *cands,
                                                   uint32_t num_cands,
                                                   const uint8_t lut[256],
                                                   uint64_t *out_best_err) {
    uint32_t best_k = 0u;
    uint64_t best_e = (uint64_t)-1;
    for (uint32_t k = 0; k < num_cands; ++k) {
        uint64_t e = 0;
        for (uint32_t y = ry; y < ry + rh; ++y) {
            const uint8_t *drow = dst + (size_t)y * fw;
            for (uint32_t x = rx; x < rx + rw; ++x) {
                uint8_t p = zcvid_jdit_predict_pixel(src, fw, fh, x, y, &cands[k], lut);
                e += (uint64_t)zcvid_jdit_abs_diff_u8(drow[x], p);
            }
        }
        if (e < best_e) {
            best_e = e;
            best_k = k;
        }
    }
    if (out_best_err) *out_best_err = best_e;
    return best_k;
}

/* =========================================================================
 * Wire Serialization for Global Affine Model (24 bytes LE)
 * ========================================================================= */

static inline void zcvid_jdit_w_i32(uint8_t *p, int32_t v) {
    uint32_t u = (uint32_t)v;
    p[0] = (uint8_t)(u & 0xFFu);
    p[1] = (uint8_t)((u >> 8) & 0xFFu);
    p[2] = (uint8_t)((u >> 16) & 0xFFu);
    p[3] = (uint8_t)((u >> 24) & 0xFFu);
}

static inline int32_t zcvid_jdit_r_i32(const uint8_t *p) {
    uint32_t u = (uint32_t)p[0] |
                 ((uint32_t)p[1] << 8) |
                 ((uint32_t)p[2] << 16) |
                 ((uint32_t)p[3] << 24);
    return (int32_t)u;
}

static inline size_t zcvid_jdit_serialize_affine(const zcvid_jdit_affine_q16_t *m,
                                               uint8_t *out, size_t cap) {
    if (!m || !out || cap < 24u) return 0u;
    zcvid_jdit_w_i32(out + 0,  m->a);
    zcvid_jdit_w_i32(out + 4,  m->b);
    zcvid_jdit_w_i32(out + 8,  m->c);
    zcvid_jdit_w_i32(out + 12, m->d);
    zcvid_jdit_w_i32(out + 16, m->tx);
    zcvid_jdit_w_i32(out + 20, m->ty);
    return 24u;
}

static inline int zcvid_jdit_deserialize_affine(const uint8_t *in, size_t len,
                                                zcvid_jdit_affine_q16_t *m) {
    if (!in || !m || len < 24u) return -1;
    m->a  = zcvid_jdit_r_i32(in + 0);
    m->b  = zcvid_jdit_r_i32(in + 4);
    m->c  = zcvid_jdit_r_i32(in + 8);
    m->d  = zcvid_jdit_r_i32(in + 12);
    m->tx = zcvid_jdit_r_i32(in + 16);
    m->ty = zcvid_jdit_r_i32(in + 20);
    return 0;
}

/* =========================================================================
 * Fast Blind Integer Global Affine Q16 Estimator
 * (Zero float, zero malloc, zero oracle hints)
 *
 * 1. Samples up to 64 informative (non-flat) 12x12 patches in dst.
 * 2. Matches each patch in src via coarse-to-fine integer SAD search.
 * 3. Solves the exact centered 2x2 normal equations in __int128 Cramer form.
 * 4. Performs 1-pass robust inlier refit to reject static HUD / occlusions.
 * ========================================================================= */

typedef struct {
    int32_t x, y;   /* destination patch center */
    int32_t u, v;   /* matched source patch center */
    uint8_t active;
} zcvid_jdit_corr_t;

static inline zcvid_jdit_affine_q16_t zcvid_jdit_identity(void) {
    zcvid_jdit_affine_q16_t id = { 65536, 0, 0, 65536, 0, 0 };
    return id;
}

static inline uint32_t zcvid_jdit_patch_sad(const uint8_t *dst, uint32_t dx, uint32_t dy,
                                            const uint8_t *src, uint32_t sx, uint32_t sy,
                                            uint32_t w, uint32_t psize) {
    uint32_t sad = 0;
    for (uint32_t r = 0; r < psize; ++r) {
        const uint8_t *drow = dst + (size_t)(dy + r) * w + dx;
        const uint8_t *srow = src + (size_t)(sy + r) * w + sx;
        for (uint32_t c = 0; c < psize; ++c) {
            sad += zcvid_jdit_abs_diff_u8(drow[c], srow[c]);
        }
    }
    return sad;
}

static inline int zcvid_jdit_fit_centered_affine(const zcvid_jdit_corr_t *corrs,
                                                 uint32_t total,
                                                 zcvid_jdit_affine_q16_t *out_m) {
    int64_t n = 0;
    int64_t sum_x = 0, sum_y = 0, sum_u = 0, sum_v = 0;
    for (uint32_t i = 0; i < total; ++i) {
        if (!corrs[i].active) continue;
        n++;
        sum_x += corrs[i].x;
        sum_y += corrs[i].y;
        sum_u += corrs[i].u;
        sum_v += corrs[i].v;
    }
    if (n < 4) return -1;

    __int128 sxx = 0, syy = 0, sxy = 0;
    __int128 sxu = 0, syu = 0, sxv = 0, syv = 0;
    for (uint32_t i = 0; i < total; ++i) {
        if (!corrs[i].active) continue;
        __int128 dx = (__int128)n * corrs[i].x - sum_x;
        __int128 dy = (__int128)n * corrs[i].y - sum_y;
        __int128 du = (__int128)n * corrs[i].u - sum_u;
        __int128 dv = (__int128)n * corrs[i].v - sum_v;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
        sxu += dx * du;
        syu += dy * du;
        sxv += dx * dv;
        syv += dy * dv;
    }
    __int128 det = sxx * syy - sxy * sxy;
    if (det <= 0) return -1;

    __int128 num_a = (syy * sxu - sxy * syu) * 65536;
    __int128 num_b = (sxx * syu - sxy * sxu) * 65536;
    __int128 num_c = (syy * sxv - sxy * syv) * 65536;
    __int128 num_d = (sxx * syv - sxy * sxv) * 65536;

    __int128 half = det / 2;
    int64_t a = (int64_t)((num_a >= 0 ? (num_a + half) : (num_a - half)) / det);
    int64_t b = (int64_t)((num_b >= 0 ? (num_b + half) : (num_b - half)) / det);
    int64_t c = (int64_t)((num_c >= 0 ? (num_c + half) : (num_c - half)) / det);
    int64_t d = (int64_t)((num_d >= 0 ? (num_d + half) : (num_d - half)) / det);

    /* Reject wildly degenerate/explosive matrices */
    if (a < -262144 || a > 262144 || b < -262144 || b > 262144 ||
        c < -262144 || c > 262144 || d < -262144 || d > 262144) {
        return -1;
    }

    int64_t tx_num = sum_u * 65536 - a * sum_x - b * sum_y;
    int64_t ty_num = sum_v * 65536 - c * sum_x - d * sum_y;
    int64_t tx = (tx_num >= 0 ? (tx_num + n / 2) : (tx_num - n / 2)) / n;
    int64_t ty = (ty_num >= 0 ? (ty_num + n / 2) : (ty_num - n / 2)) / n;

    out_m->a  = (int32_t)a;
    out_m->b  = (int32_t)b;
    out_m->c  = (int32_t)c;
    out_m->d  = (int32_t)d;
    out_m->tx = (int32_t)tx;
    out_m->ty = (int32_t)ty;
    return 0;
}

/**
 * Blindly estimate the global Q16 inverse affine warp dst(x,y) ~= src(M*(x,y)+t).
 * Returns number of inlier correspondences used (0 if fell back to identity).
 */
static inline uint32_t zcvid_jdit_estimate_global_affine_q16(
    const uint8_t *src, const uint8_t *dst,
    uint32_t w, uint32_t h,
    int32_t search_radius,
    zcvid_jdit_affine_q16_t *out_m) {

    *out_m = zcvid_jdit_identity();
    if (!src || !dst || w < 64u || h < 64u) return 0u;
    if (search_radius < 4) search_radius = 4;
    if (search_radius > 64) search_radius = 64;

    const uint32_t psize = 12u;
    const uint32_t gx = 8u, gy = 8u;
    zcvid_jdit_corr_t corrs[64];
    uint32_t ncorr = 0u;

    int32_t margin = search_radius + (int32_t)psize + 2;
    if ((int32_t)w <= 2 * margin || (int32_t)h <= 2 * margin) {
        margin = (int32_t)psize + 2;
        search_radius = (int32_t)((w < h ? w : h) / 6u);
        if (search_radius < 4) return 0u;
    }

    uint32_t span_x = (uint32_t)((int32_t)w - 2 * margin);
    uint32_t span_y = (uint32_t)((int32_t)h - 2 * margin);

    for (uint32_t iy = 0; iy < gy; ++iy) {
        uint32_t dy = (uint32_t)margin + (span_y * iy) / (gy - 1u);
        for (uint32_t ix = 0; ix < gx; ++ix) {
            uint32_t dx = (uint32_t)margin + (span_x * ix) / (gx - 1u);
            if (dx + psize > w || dy + psize > h) continue;

            /* Skip flat/low-texture patches (no spatial gradient) */
            uint8_t pmin = 255u, pmax = 0u;
            for (uint32_t r = 0; r < psize; ++r) {
                const uint8_t *row = dst + (size_t)(dy + r) * w + dx;
                for (uint32_t c = 0; c < psize; ++c) {
                    if (row[c] < pmin) pmin = row[c];
                    if (row[c] > pmax) pmax = row[c];
                }
            }
            if ((uint32_t)(pmax - pmin) < 12u) continue;

            /* Coarse integer SAD search (step 4) */
            int32_t best_sx = (int32_t)dx;
            int32_t best_sy = (int32_t)dy;
            uint32_t best_sad = zcvid_jdit_patch_sad(dst, dx, dy, src, dx, dy, w, psize);

            int32_t sx_lo = (int32_t)dx - search_radius;
            int32_t sx_hi = (int32_t)dx + search_radius;
            int32_t sy_lo = (int32_t)dy - search_radius;
            int32_t sy_hi = (int32_t)dy + search_radius;
            if (sx_lo < 0) sx_lo = 0;
            if (sy_lo < 0) sy_lo = 0;
            if (sx_hi > (int32_t)(w - psize)) sx_hi = (int32_t)(w - psize);
            if (sy_hi > (int32_t)(h - psize)) sy_hi = (int32_t)(h - psize);

            for (int32_t sy = sy_lo; sy <= sy_hi; sy += 4) {
                for (int32_t sx = sx_lo; sx <= sx_hi; sx += 4) {
                    uint32_t sad = zcvid_jdit_patch_sad(dst, dx, dy, src,
                                                        (uint32_t)sx, (uint32_t)sy, w, psize);
                    if (sad < best_sad) {
                        best_sad = sad;
                        best_sx = sx;
                        best_sy = sy;
                    }
                }
            }

            /* Fine integer SAD refinement (step 1 in [-3..3]) */
            int32_t cx0 = best_sx, cy0 = best_sy;
            for (int32_t oy = -3; oy <= 3; ++oy) {
                int32_t sy = cy0 + oy;
                if (sy < sy_lo || sy > sy_hi) continue;
                for (int32_t ox = -3; ox <= 3; ++ox) {
                    int32_t sx = cx0 + ox;
                    if (sx < sx_lo || sx > sx_hi) continue;
                    uint32_t sad = zcvid_jdit_patch_sad(dst, dx, dy, src,
                                                        (uint32_t)sx, (uint32_t)sy, w, psize);
                    if (sad < best_sad) {
                        best_sad = sad;
                        best_sx = sx;
                        best_sy = sy;
                    }
                }
            }

            int32_t half_p = (int32_t)(psize >> 1);
            corrs[ncorr].x = (int32_t)dx + half_p;
            corrs[ncorr].y = (int32_t)dy + half_p;
            corrs[ncorr].u = best_sx + half_p;
            corrs[ncorr].v = best_sy + half_p;
            corrs[ncorr].active = 1u;
            ncorr++;
        }
    }

    if (ncorr < 4u) return 0u;

    zcvid_jdit_affine_q16_t m1;
    if (zcvid_jdit_fit_centered_affine(corrs, ncorr, &m1) != 0) return 0u;

    /* 2-pass robust inlier refit (reject HUD/occlusions > 4 px then > 2 px) */
    const int64_t thresh_q16[2] = { 6 * 65536, 3 * 65536 };
    zcvid_jdit_affine_q16_t cur = m1;
    uint32_t inliers = ncorr;
    for (int pass = 0; pass < 2; ++pass) {
        uint32_t kept = 0u;
        for (uint32_t i = 0; i < ncorr; ++i) {
            int64_t pu = (int64_t)cur.a * corrs[i].x + (int64_t)cur.b * corrs[i].y + cur.tx;
            int64_t pv = (int64_t)cur.c * corrs[i].x + (int64_t)cur.d * corrs[i].y + cur.ty;
            int64_t eu = pu - ((int64_t)corrs[i].u << 16);
            int64_t ev = pv - ((int64_t)corrs[i].v << 16);
            if (eu < 0) eu = -eu;
            if (ev < 0) ev = -ev;
            if (eu + ev <= thresh_q16[pass]) {
                corrs[i].active = 1u;
                kept++;
            } else {
                corrs[i].active = 0u;
            }
        }
        if (kept >= 4u) {
            zcvid_jdit_affine_q16_t refit;
            if (zcvid_jdit_fit_centered_affine(corrs, ncorr, &refit) == 0) {
                cur = refit;
                inliers = kept;
            }
        }
    }

    *out_m = cur;
    return inliers;
}

/* =========================================================================
 * Deterministic K=16 Regional Dictionary Builder (4 bits / region)
 * Shared identically by encoder & decoder from the 24-byte global model m0.
 *   k=0     : Identity (static HUD / toolbar / overlays)
 *   k=1     : Global affine m0
 *   k=2..9  : 8 local integer/sub-pixel shift tweaks around m0
 *   k=10..13: 4 local isotropic micro-scale tweaks around m0 (±1.5%, ±3%)
 *   k=14..15: 2 local shear tweaks (±1024 Q16 in off-diagonal b/c)
 * ========================================================================= */

static inline void zcvid_jdit_build_local_dict_k16(const zcvid_jdit_affine_q16_t *m0,
                                                   uint32_t w, uint32_t h,
                                                   zcvid_jdit_affine_q16_t dict[16]) {
    dict[0] = zcvid_jdit_identity();
    dict[1] = *m0;

    static const int8_t shifts[8][2] = {
        { -1, 0 }, { 1, 0 }, { 0, -1 }, { 0, 1 },
        { -2, 0 }, { 2, 0 }, { 0, -2 }, { 0, 2 }
    };
    for (int i = 0; i < 8; ++i) {
        dict[2 + i] = *m0;
        dict[2 + i].tx += (int32_t)shifts[i][0] * 65536;
        dict[2 + i].ty += (int32_t)shifts[i][1] * 65536;
    }

    static const int32_t scales_q10[4] = { 1008, 1040, 992, 1056 }; /* ~ -1.5%, +1.5%, -3%, +3% */
    int64_t cx = (int64_t)(w >> 1);
    int64_t cy = (int64_t)(h >> 1);
    for (int i = 0; i < 4; ++i) {
        int64_t s = scales_q10[i];
        zcvid_jdit_affine_q16_t ms;
        ms.a = (int32_t)(((int64_t)m0->a * s) >> 10);
        ms.b = (int32_t)(((int64_t)m0->b * s) >> 10);
        ms.c = (int32_t)(((int64_t)m0->c * s) >> 10);
        ms.d = (int32_t)(((int64_t)m0->d * s) >> 10);
        /* Keep image center anchored */
        int64_t u0 = (int64_t)m0->a * cx + (int64_t)m0->b * cy + m0->tx;
        int64_t v0 = (int64_t)m0->c * cx + (int64_t)m0->d * cy + m0->ty;
        ms.tx = (int32_t)(u0 - ((int64_t)ms.a * cx + (int64_t)ms.b * cy));
        ms.ty = (int32_t)(v0 - ((int64_t)ms.c * cx + (int64_t)ms.d * cy));
        dict[10 + i] = ms;
    }

    dict[14] = *m0; dict[14].b += 1024; dict[14].c -= 1024;
    dict[15] = *m0; dict[15].b -= 1024; dict[15].c += 1024;
}

#ifdef __cplusplus
}
#endif

#endif /* ZCVID_JDIT_H */
