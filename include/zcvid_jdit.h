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

#ifdef __cplusplus
}
#endif

#endif /* ZCVID_JDIT_H */
