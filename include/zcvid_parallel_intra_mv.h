#ifndef ZCVID_PARALLEL_INTRA_MV_H
#define ZCVID_PARALLEL_INTRA_MV_H

/*
 * zcvid_parallel_intra_mv.h - Parallel 4-Dir Harmonic Intra (ZCRB) &
 * Sub-32x32 Merge-MV Partitioning Codec (ZCMV: Quadtree + Weil 16-State Non-QT).
 *
 * Strictly header-only C11, zero dynamic state globals, bit-exact across
 * x64 AVX2, scalar, ARM64, GCC, Clang, and MSVC.
 */

#include "zcvid_latent_hybrid.h"
#include "zcvid_zcv_validator.h"
#include "zcmath_vendor/zcvid_kv_cert.h"
#include "zcmath_vendor/zcvid_stack_advances.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Part 1: Parallel 2-Pass Red-Black Edge-Weighted Harmonic Intra ("ZCRB")
 * ========================================================================= */

typedef struct {
    zcvid_lh_model_t lh;
    zcrudp_rc_prob_t harm_flag; /* 1-bit adaptive RDO gate on Black blocks */
} zcvid_pim_intra_model_t;

static inline void zcvid_pim_intra_model_init(zcvid_pim_intra_model_t *m) {
    zcvid_lh_model_init(&m->lh);
    zcrudp_rc_prob_init(&m->harm_flag, 16384U);
}

/* Fetch 4 decoded neighbor borders around 8x8 block (bx, by). Missing image-edge
 * borders fall back to the opposite decoded border or neutral 128. */
static inline void zcvid_pim_fetch_4borders(const uint8_t *rec, uint32_t w, uint32_t h,
                                            uint32_t bx, uint32_t by,
                                            int32_t T[8], int32_t B[8],
                                            int32_t L[8], int32_t R[8]) {
    const bool has_T = (by > 0U);
    const bool has_B = (by + 8U < h);
    const bool has_L = (bx > 0U);
    const bool has_R = (bx + 8U < w);
    for (uint32_t i = 0U; i < 8U; ++i) {
        int32_t tv = has_T ? (int32_t)rec[(size_t)(by - 1U) * w + bx + i] : -1;
        int32_t bv = has_B ? (int32_t)rec[(size_t)(by + 8U) * w + bx + i] : -1;
        int32_t lv = has_L ? (int32_t)rec[(size_t)(by + i) * w + bx - 1U] : -1;
        int32_t rv = has_R ? (int32_t)rec[(size_t)(by + i) * w + bx + 8U] : -1;
        T[i] = (tv >= 0) ? tv : ((bv >= 0) ? bv : 128);
        B[i] = (bv >= 0) ? bv : ((tv >= 0) ? tv : 128);
        L[i] = (lv >= 0) ? lv : ((rv >= 0) ? rv : 128);
        R[i] = (rv >= 0) ? rv : ((lv >= 0) ? lv : 128);
    }
}

/* Deterministic integer 4-direction edge-weighted harmonic predictor (zero wavefront). */
static inline void zcvid_pim_pred_4dir_harmonic_edge(const uint8_t *rec, uint32_t w, uint32_t h,
                                                     uint32_t bx, uint32_t by, uint8_t out[64]) {
    int32_t T[8], B[8], L[8], R[8];
    zcvid_pim_fetch_4borders(rec, w, h, bx, by, T, B, L, R);

    for (uint32_t y = 0U; y < 8U; ++y) {
        int32_t dh = abs(L[y] - R[y]) + 2;
        int32_t wv = dh * dh;
        for (uint32_t x = 0U; x < 8U; ++x) {
            int32_t dv = abs(T[x] - B[x]) + 2;
            int32_t wh = dv * dv;
            int32_t pv = (int32_t)(7U - y) * T[x] + (int32_t)(y + 1U) * B[x];
            int32_t ph = (int32_t)(7U - x) * L[y] + (int32_t)(x + 1U) * R[y];
            int32_t den = 8 * (wv + wh);
            int32_t val = (pv * wv + ph * wh + (den >> 1)) / den;
            out[y * 8U + x] = (uint8_t)zcvid_dec_clamp_i32(val, 0, 255);
        }
    }
}

typedef struct {
    zcvid_lh_blk_mode_t best_mode;
    uint64_t            best_j;
    zcvid_lh_esr_t      esr;
    int32_t             esr_delta[64];
    int16_t             tq_lv[4][16];
    uint32_t            tq_cbp;
    int32_t             tq_delta[64];
    zcvid_lh_lrf_t      lrf1;
    int32_t             lrf1_delta[64];
    int16_t             cas_lv[4][16];
    uint32_t            cas_cbp;
    int32_t             cas_delta[64];
} zcvid_pim_sb_cand_t;

/* Pure read-only RDO evaluator for one 8x8 block under HYBRID_ESR. */
static inline void zcvid_pim_eval_sb_esr(const zcvid_lh_model_t *m,
                                         const zcvid_lh_step_lut_t *step_lut,
                                         uint64_t lambda_q8,
                                         const uint8_t *src, const uint8_t pred_blk[64],
                                         uint32_t w, uint32_t bx, uint32_t by,
                                         uint32_t skip_ctx,
                                         zcvid_pim_sb_cand_t *c) {
    int32_t src_i32[64], pred_i32[64], res[64];
    uint32_t skip_sse = 0U;
    for (uint32_t y = 0U; y < 8U; ++y) {
        size_t off = (size_t)(by + y) * w + bx;
        for (uint32_t x = 0U; x < 8U; ++x) {
            int32_t s = (int32_t)src[off + x];
            int32_t p = (int32_t)pred_blk[y * 8U + x];
            int32_t d = s - p;
            src_i32[y * 8U + x] = s;
            pred_i32[y * 8U + x] = p;
            res[y * 8U + x] = d;
            skip_sse += (uint32_t)(d * d);
        }
    }

    uint64_t skip_0_q8 = (uint64_t)zcvid_lh_cost_q8(&m->skip[skip_ctx], 0U);
    uint64_t skip_1_q8 = (uint64_t)zcvid_lh_cost_q8(&m->skip[skip_ctx], 1U);
    uint64_t skip_j = ((uint64_t)skip_sse << 16) + lambda_q8 * skip_0_q8;

    c->best_mode = ZCVID_LH_BLK_SKIP;
    c->best_j = skip_j;
    c->tq_cbp = 0U;
    c->cas_cbp = 0U;
    c->lrf1.level = 0;

    if (skip_sse == 0U || skip_j <= lambda_q8 * (skip_1_q8 + 512ULL)) {
        return;
    }

    uint32_t esr_sse = 0xFFFFFFFFU;
    uint32_t esr_rate_q8 = 0xFFFFFFFFU;
    bool skip_rest = false;

    int32_t wmat[64];
    zcvid_lh_dct8_fwd(res, wmat);
    if (zcvid_lh_esr_quant_and_prune(wmat, step_lut, m, lambda_q8, false, &c->esr)) {
        zcvid_lh_esr_recon(&c->esr, step_lut, c->esr_delta);
        esr_sse = zcvid_lh_sb_sse_clamp_i32(src_i32, pred_i32, c->esr_delta);
        esr_rate_q8 = zcvid_lh_mode_rate_q8(m, ZCVID_LH_HYBRID_ESR, skip_ctx, ZCVID_LH_BLK_POLY_ESR)
                    + zcvid_lh_esr_rate_q8(m, &c->esr);
        uint64_t je = ((uint64_t)esr_sse << 16) + lambda_q8 * (uint64_t)esr_rate_q8;
        if (je < c->best_j) {
            c->best_j = je;
            c->best_mode = ZCVID_LH_BLK_POLY_ESR;
            if (esr_sse == 0U && esr_rate_q8 <= (20U << 8)) {
                skip_rest = true;
            } else if (c->esr.poly_only && esr_sse <= (skip_sse >> 4) &&
                       ((uint64_t)esr_sse << 16) <= lambda_q8 * 1024ULL) {
                skip_rest = true;
            } else if (c->esr.csbf == 1U && esr_rate_q8 <= (24U << 8) &&
                       esr_sse <= (skip_sse >> 4) &&
                       ((uint64_t)esr_sse << 16) <= lambda_q8 * 1536ULL) {
                skip_rest = true;
            }
        }
    }

    const bool try_tq4 = !skip_rest &&
        !(c->best_mode == ZCVID_LH_BLK_POLY_ESR &&
          c->esr.csbf == 1U && esr_rate_q8 <= (24U << 8) && esr_sse <= (skip_sse >> 3));
    if (try_tq4) {
        memset(c->tq_delta, 0, sizeof(c->tq_delta));
        uint32_t tq_sse = 0U;
        uint32_t tq_rate_q8 = zcvid_lh_mode_rate_q8(m, ZCVID_LH_HYBRID_ESR, skip_ctx, ZCVID_LH_BLK_TQ4);
        for (uint32_t q = 0U; q < 4U; ++q) {
            uint32_t qx0 = (q & 1U) * 4U;
            uint32_t qy0 = (q >> 1) * 4U;
            int32_t qr[16];
            uint32_t sse0 = 0U;
            for (uint32_t y = 0U; y < 4U; ++y) {
                uint32_t base = (qy0 + y) * 8U + qx0;
                for (uint32_t x = 0U; x < 4U; ++x) {
                    int32_t v = res[base + x];
                    qr[y * 4U + x] = v;
                    sse0 += (uint32_t)(v * v);
                }
            }
            uint32_t cbp0_q8 = zcvid_lh_cost_q8(&m->tq_cbp[q], 0U);
            uint32_t cbp1_q8 = zcvid_lh_cost_q8(&m->tq_cbp[q], 1U);
            uint64_t j0 = ((uint64_t)sse0 << 16) + lambda_q8 * (uint64_t)cbp0_q8;
            if (sse0 == 0U || j0 <= lambda_q8 * ((uint64_t)cbp1_q8 + 512ULL)) {
                tq_sse += sse0;
                tq_rate_q8 += cbp0_q8;
                continue;
            }
            int32_t qw[16];
            int16_t qlv[16];
            zcvid_lh_tq4_forward(qr, qw);
            uint32_t sig_mask = zcvid_lh_tq4_quant_fast(qw, step_lut, false, qlv);
            if (sig_mask == 0U) {
                tq_sse += sse0;
                tq_rate_q8 += cbp0_q8;
                continue;
            }
            uint32_t rq8 = zcvid_lh_tq4_rate_q8_mask(m, qlv, sig_mask);
            int32_t qrec[16];
            zcvid_lh_tq4_recon_fast(qlv, sig_mask, step_lut, qrec);
            uint32_t sse1 = zcvid_lh_quad_sse_clamp_i32(src_i32, pred_i32, q, qrec);
            uint64_t j1 = ((uint64_t)sse1 << 16) + lambda_q8 * (uint64_t)(cbp1_q8 + rq8);
            if (j1 < j0) {
                c->tq_cbp |= (1U << q);
                memcpy(c->tq_lv[q], qlv, sizeof(qlv));
                tq_sse += sse1;
                tq_rate_q8 += cbp1_q8 + rq8;
                for (uint32_t y = 0U; y < 4U; ++y) {
                    uint32_t base = (qy0 + y) * 8U + qx0;
                    for (uint32_t x = 0U; x < 4U; ++x) {
                        c->tq_delta[base + x] = qrec[y * 4U + x];
                    }
                }
            } else {
                tq_sse += sse0;
                tq_rate_q8 += cbp0_q8;
            }
        }
        if (c->tq_cbp != 0U) {
            uint64_t jt = ((uint64_t)tq_sse << 16) + lambda_q8 * (uint64_t)tq_rate_q8;
            if (jt < c->best_j) {
                c->best_j = jt;
                c->best_mode = ZCVID_LH_BLK_TQ4;
            }
        }
    }

    const bool try_spatial_lrf = !skip_rest
        && c->best_j > lambda_q8 * (10ULL << 8)
        && !(c->best_mode == ZCVID_LH_BLK_POLY_ESR && esr_rate_q8 <= (24U << 8) && esr_sse <= (skip_sse >> 3));

    if (try_spatial_lrf) {
        zcvid_lh_fit_lrf_fast(res, step_lut, false, &c->lrf1);
        if (c->lrf1.level != 0) {
            memset(c->lrf1_delta, 0, sizeof(c->lrf1_delta));
            zcvid_lh_recon_lrf_add(&c->lrf1, c->lrf1_delta);
            uint32_t sse1 = zcvid_lh_sb_sse_clamp_i32(src_i32, pred_i32, c->lrf1_delta);
            uint32_t lrf1_rq8 = zcvid_lh_lrf_rate_q8(m, &c->lrf1);
            uint32_t r1_q8 = zcvid_lh_mode_rate_q8(m, ZCVID_LH_HYBRID_ESR, skip_ctx, ZCVID_LH_BLK_LRF1)
                           + lrf1_rq8;
            uint64_t j1 = ((uint64_t)sse1 << 16) + lambda_q8 * (uint64_t)r1_q8;
            if (j1 < c->best_j) {
                c->best_j = j1;
                c->best_mode = ZCVID_LH_BLK_LRF1;
            }

            if (sse1 < (skip_sse * 3U) / 4U && ((uint64_t)sse1 << 16) > lambda_q8 * 512ULL) {
                memcpy(c->cas_delta, c->lrf1_delta, sizeof(c->lrf1_delta));
                uint32_t cas_sse = 0U;
                uint32_t cas_rate_q8 = zcvid_lh_mode_rate_q8(m, ZCVID_LH_HYBRID_ESR, skip_ctx, ZCVID_LH_BLK_CASCADE)
                                     + lrf1_rq8;
                for (uint32_t q = 0U; q < 4U; ++q) {
                    uint32_t qx0 = (q & 1U) * 4U;
                    uint32_t qy0 = (q >> 1) * 4U;
                    int32_t qr[16], qbase[16];
                    for (uint32_t y = 0U; y < 4U; ++y) {
                        uint32_t base = (qy0 + y) * 8U + qx0;
                        for (uint32_t x = 0U; x < 4U; ++x) {
                            int32_t b = c->lrf1_delta[base + x];
                            qbase[y * 4U + x] = b;
                            qr[y * 4U + x] = res[base + x] - b;
                        }
                    }
                    uint32_t sse0 = zcvid_lh_quad_sse_clamp_i32(src_i32, pred_i32, q, qbase);
                    uint32_t cbp0_q8 = zcvid_lh_cost_q8(&m->tq_cbp[q], 0U);
                    uint32_t cbp1_q8 = zcvid_lh_cost_q8(&m->tq_cbp[q], 1U);
                    uint64_t jq0 = ((uint64_t)sse0 << 16) + lambda_q8 * (uint64_t)cbp0_q8;
                    if (sse0 == 0U || jq0 <= lambda_q8 * ((uint64_t)cbp1_q8 + 512ULL)) {
                        cas_sse += sse0;
                        cas_rate_q8 += cbp0_q8;
                        continue;
                    }
                    int32_t qw[16];
                    int16_t qlv[16];
                    zcvid_lh_tq4_forward(qr, qw);
                    uint32_t sig_mask = zcvid_lh_tq4_quant_fast(qw, step_lut, false, qlv);
                    if (sig_mask == 0U) {
                        cas_sse += sse0;
                        cas_rate_q8 += cbp0_q8;
                        continue;
                    }
                    uint32_t rq8 = zcvid_lh_tq4_rate_q8_mask(m, qlv, sig_mask);
                    int32_t qrec[16], qcomb[16];
                    zcvid_lh_tq4_recon_fast(qlv, sig_mask, step_lut, qrec);
                    for (int k = 0; k < 16; ++k) qcomb[k] = qbase[k] + qrec[k];
                    uint32_t csse1 = zcvid_lh_quad_sse_clamp_i32(src_i32, pred_i32, q, qcomb);
                    uint64_t jq1 = ((uint64_t)csse1 << 16) + lambda_q8 * (uint64_t)(cbp1_q8 + rq8);
                    if (jq1 < jq0) {
                        c->cas_cbp |= (1U << q);
                        memcpy(c->cas_lv[q], qlv, sizeof(qlv));
                        cas_sse += csse1;
                        cas_rate_q8 += cbp1_q8 + rq8;
                        for (uint32_t y = 0U; y < 4U; ++y) {
                            uint32_t base = (qy0 + y) * 8U + qx0;
                            for (uint32_t x = 0U; x < 4U; ++x) {
                                c->cas_delta[base + x] = qcomb[y * 4U + x];
                            }
                        }
                    } else {
                        cas_sse += sse0;
                        cas_rate_q8 += cbp0_q8;
                    }
                }
                if (c->cas_cbp != 0U) {
                    uint64_t jc = ((uint64_t)cas_sse << 16) + lambda_q8 * (uint64_t)cas_rate_q8;
                    if (jc < c->best_j) {
                        c->best_j = jc;
                        c->best_mode = ZCVID_LH_BLK_CASCADE;
                    }
                }
            }
        }
    }
}

static inline uint8_t zcvid_pim_emit_sb_esr(zcrudp_rc_enc_t *rc, zcvid_lh_model_t *m,
                                            const zcvid_pim_sb_cand_t *c,
                                            const uint8_t pred_blk[64],
                                            uint32_t w, uint32_t bx, uint32_t by,
                                            uint32_t skip_ctx, uint8_t *out_rec) {
    zcvid_lh_encode_mode(rc, m, ZCVID_LH_HYBRID_ESR, skip_ctx, c->best_mode);
    const int32_t *final_delta = NULL;
    if (c->best_mode == ZCVID_LH_BLK_TQ4) {
        for (uint32_t q = 0U; q < 4U; ++q) {
            uint32_t act = (c->tq_cbp >> q) & 1U;
            zcrudp_rc_enc_bit(rc, &m->tq_cbp[q], act);
            if (act) zcvid_lh_tq4_encode_quad(rc, m, c->tq_lv[q]);
        }
        final_delta = c->tq_delta;
    } else if (c->best_mode == ZCVID_LH_BLK_LRF1) {
        zcvid_lh_lrf_encode(rc, m, &c->lrf1);
        final_delta = c->lrf1_delta;
    } else if (c->best_mode == ZCVID_LH_BLK_CASCADE) {
        zcvid_lh_lrf_encode(rc, m, &c->lrf1);
        for (uint32_t q = 0U; q < 4U; ++q) {
            uint32_t act = (c->cas_cbp >> q) & 1U;
            zcrudp_rc_enc_bit(rc, &m->tq_cbp[q], act);
            if (act) zcvid_lh_tq4_encode_quad(rc, m, c->cas_lv[q]);
        }
        final_delta = c->cas_delta;
    } else if (c->best_mode == ZCVID_LH_BLK_POLY_ESR) {
        zcvid_lh_esr_encode(rc, m, &c->esr);
        final_delta = c->esr_delta;
    }

    if (out_rec) {
        for (uint32_t y = 0U; y < 8U; ++y) {
            size_t off = (size_t)(by + y) * w + bx;
            for (uint32_t x = 0U; x < 8U; ++x) {
                int32_t p = (int32_t)pred_blk[y * 8U + x];
                int32_t d = final_delta ? final_delta[y * 8U + x] : 0;
                out_rec[off + x] = (uint8_t)zcvid_dec_clamp_i32(p + d, 0, 255);
            }
        }
    }
    return (c->best_mode != ZCVID_LH_BLK_SKIP) ? 1U : 0U;
}

static inline int zcvid_pim_decode_sb_esr(zcrudp_rc_dec_t *rc, zcvid_lh_model_t *m,
                                          const zcvid_lh_step_lut_t *step_lut,
                                          const uint8_t pred_blk[64], uint32_t w,
                                          uint32_t bx, uint32_t by, uint32_t skip_ctx,
                                          uint8_t *out_dec, uint8_t *out_nz) {
    zcvid_lh_blk_mode_t bm = zcvid_lh_decode_mode(rc, m, ZCVID_LH_HYBRID_ESR, skip_ctx);
    if (bm == ZCVID_LH_BLK_SKIP) {
        for (uint32_t y = 0U; y < 8U; ++y) {
            memcpy(out_dec + (size_t)(by + y) * w + bx, pred_blk + y * 8U, 8U);
        }
        *out_nz = 0U;
        return 0;
    }

    int32_t delta[64];
    bool ok = true;
    if (bm == ZCVID_LH_BLK_POLY_ESR) {
        zcvid_lh_esr_t esr;
        ok = zcvid_lh_esr_decode(rc, m, &esr);
        if (ok) zcvid_lh_esr_recon(&esr, step_lut, delta);
    } else {
        memset(delta, 0, sizeof(delta));
        if (bm == ZCVID_LH_BLK_TQ4 || bm == ZCVID_LH_BLK_CASCADE) {
            if (bm == ZCVID_LH_BLK_CASCADE) {
                zcvid_lh_lrf_t f;
                ok = zcvid_lh_lrf_decode_lut(rc, m, step_lut, false, &f);
                if (ok) zcvid_lh_recon_lrf_add(&f, delta);
            }
            for (uint32_t q = 0U; q < 4U && ok; ++q) {
                if (zcrudp_rc_dec_bit(rc, &m->tq_cbp[q]) == 0U) continue;
                int16_t qlv[16];
                if (!zcvid_lh_tq4_decode_quad(rc, m, qlv)) { ok = false; break; }
                uint32_t sm = 0U;
                for (uint32_t k = 0U; k < 16U; ++k) if (qlv[k] != 0) sm |= (1U << k);
                int32_t qrec[16];
                zcvid_lh_tq4_recon_fast(qlv, sm, step_lut, qrec);
                for (uint32_t y = 0U; y < 4U; ++y) {
                    uint32_t base = ((q >> 1) * 4U + y) * 8U + (q & 1U) * 4U;
                    for (uint32_t x = 0U; x < 4U; ++x) delta[base + x] += qrec[y * 4U + x];
                }
            }
        } else if (bm == ZCVID_LH_BLK_LRF1) {
            zcvid_lh_lrf_t f;
            ok = zcvid_lh_lrf_decode_lut(rc, m, step_lut, false, &f);
            if (ok) zcvid_lh_recon_lrf_add(&f, delta);
        } else {
            ok = false;
        }
    }
    if (!ok) return -1;

    for (uint32_t y = 0U; y < 8U; ++y) {
        size_t off = (size_t)(by + y) * w + bx;
        for (uint32_t x = 0U; x < 8U; ++x) {
            out_dec[off + x] = (uint8_t)zcvid_dec_clamp_i32((int32_t)pred_blk[y * 8U + x] + delta[y * 8U + x], 0, 255);
        }
    }
    *out_nz = 1U;
    return 0;
}

/* Encode full intra frame with Parallel 2-Pass Red-Black 4-Dir Harmonic prediction +
 * 1-bit adaptive RDO gate ("ZCRB"). Returns total bytes or 0 on error. */
static inline size_t zcvid_pim_encode_intra_rb(const uint8_t *src, uint32_t w, uint32_t h, uint32_t qp,
                                        uint8_t *out_bs, size_t out_cap,
                                        uint8_t *out_rec, uint32_t *out_harm_used) {
    if (!src || !out_bs || out_cap < 16U ||
        w == 0U || h == 0U || w > 65535U || h > 65535U ||
        (w & 7U) != 0U || (h & 7U) != 0U || qp > 51U) return 0U;

    const size_t npix = (size_t)w * (size_t)h;
    uint8_t *rec_buf = out_rec ? out_rec : (uint8_t *)malloc(npix);
    const uint32_t sbw = w >> 3;
    const uint32_t sbh = h >> 3;
    uint8_t *nz_grid = (uint8_t *)calloc((size_t)sbw * (size_t)sbh, 1U);
    if (!rec_buf || !nz_grid) {
        if (!out_rec) free(rec_buf);
        free(nz_grid);
        return 0U;
    }

    out_bs[0] = 'Z'; out_bs[1] = 'C'; out_bs[2] = 'R'; out_bs[3] = 'B';
    out_bs[4] = (uint8_t)(w & 0xFFU); out_bs[5] = (uint8_t)(w >> 8);
    out_bs[6] = (uint8_t)(h & 0xFFU); out_bs[7] = (uint8_t)(h >> 8);
    out_bs[8] = (uint8_t)qp;
    out_bs[9] = 1U; /* version/flags: adaptive 1-bit RDO gate enabled */
    out_bs[10] = 0U;
    out_bs[11] = 0U;

    zcvid_lh_step_lut_t step_lut;
    zcvid_lh_step_lut_init(&step_lut, qp);
    const double lambda = 0.85 * pow(2.0, ((double)qp - 12.0) / 3.0);
    const uint64_t lambda_q8 = (uint64_t)llround(lambda * 256.0);

    zcrudp_rc_enc_t rc;
    zcrudp_rc_enc_init(&rc, out_bs + 12U, out_cap - 12U);
    zcvid_pim_intra_model_t pm;
    zcvid_pim_intra_model_init(&pm);

    uint32_t harm_used = 0U;
    uint8_t flat_blk[64];
    memset(flat_blk, 128, sizeof(flat_blk));

    /* Pass 1: Red blocks (100% mutually independent, predicted from 128) */
    for (uint32_t sby = 0U; sby < sbh; ++sby) {
        for (uint32_t sbx = (sby & 1U); sbx < sbw; sbx += 2U) {
            uint32_t bx = sbx * 8U, by = sby * 8U;
            uint32_t left_nz = (sbx >= 2U) ? nz_grid[sby * sbw + sbx - 2U] : 0U;
            uint32_t up_nz   = (sby > 0U && sbx + 1U < sbw) ? nz_grid[(sby - 1U) * sbw + sbx + 1U] : 0U;
            uint32_t skip_ctx = left_nz + (up_nz << 1);
            zcvid_pim_sb_cand_t c;
            zcvid_pim_eval_sb_esr(&pm.lh, &step_lut, lambda_q8, src, flat_blk, w, bx, by, skip_ctx, &c);
            nz_grid[sby * sbw + sbx] = zcvid_pim_emit_sb_esr(&rc, &pm.lh, &c, flat_blk, w, bx, by, skip_ctx, rec_buf);
            if (rc.overflow) {
                if (!out_rec) free(rec_buf);
                free(nz_grid);
                return 0U;
            }
        }
    }

    /* Pass 2: Black blocks (100% mutually independent, 4-dir harmonic edge vs flat 128 RDO gate) */
    for (uint32_t sby = 0U; sby < sbh; ++sby) {
        for (uint32_t sbx = ((sby ^ 1U) & 1U); sbx < sbw; sbx += 2U) {
            uint32_t bx = sbx * 8U, by = sby * 8U;
            uint32_t left_nz = (sbx > 0U) ? nz_grid[sby * sbw + sbx - 1U] : 0U;
            uint32_t up_nz   = (sby > 0U) ? nz_grid[(sby - 1U) * sbw + sbx] : 0U;
            uint32_t skip_ctx = left_nz + (up_nz << 1);

            uint8_t harm_blk[64];
            zcvid_pim_pred_4dir_harmonic_edge(rec_buf, w, h, bx, by, harm_blk);

            zcvid_pim_sb_cand_t c_harm, c_flat;
            zcvid_pim_eval_sb_esr(&pm.lh, &step_lut, lambda_q8, src, harm_blk, w, bx, by, skip_ctx, &c_harm);
            zcvid_pim_eval_sb_esr(&pm.lh, &step_lut, lambda_q8, src, flat_blk, w, bx, by, skip_ctx, &c_flat);

            uint64_t j_harm = c_harm.best_j + lambda_q8 * (uint64_t)zcvid_lh_cost_q8(&pm.harm_flag, 1U);
            uint64_t j_flat = c_flat.best_j + lambda_q8 * (uint64_t)zcvid_lh_cost_q8(&pm.harm_flag, 0U);
            uint32_t use_harm = (j_harm <= j_flat) ? 1U : 0U;

            zcrudp_rc_enc_bit(&rc, &pm.harm_flag, use_harm);
            if (use_harm) {
                harm_used++;
                nz_grid[sby * sbw + sbx] = zcvid_pim_emit_sb_esr(&rc, &pm.lh, &c_harm, harm_blk, w, bx, by, skip_ctx, rec_buf);
            } else {
                nz_grid[sby * sbw + sbx] = zcvid_pim_emit_sb_esr(&rc, &pm.lh, &c_flat, flat_blk, w, bx, by, skip_ctx, rec_buf);
            }
            if (rc.overflow) {
                if (!out_rec) free(rec_buf);
                free(nz_grid);
                return 0U;
            }
        }
    }

    if (out_harm_used) *out_harm_used = harm_used;
    if (!out_rec) free(rec_buf);
    free(nz_grid);

    size_t body = zcrudp_rc_enc_finish(&rc);
    if (rc.overflow) return 0U;
    if (body == 0U) {
        if (out_cap < 13U) return 0U;
        out_bs[12] = 0U;
        body = 1U;
    }
    return 12U + body;
}

static inline int zcvid_pim_decode_intra_rb(const uint8_t *bs, size_t len,
                                     uint32_t w, uint32_t h, uint8_t *out_dec) {
    if (!bs || !out_dec ||
        w == 0U || h == 0U || (w & 7U) != 0U || (h & 7U) != 0U) return -1;
    if (zcvid_zcv_validate_zcrb(bs, len, w, h) != ZCVID_ZCV_OK) return -1;
    uint32_t qp = (uint32_t)bs[8];
    (void)qp;

    const uint32_t sbw = w >> 3;
    const uint32_t sbh = h >> 3;
    uint8_t *nz_grid = (uint8_t *)calloc((size_t)sbw * (size_t)sbh, 1U);
    if (!nz_grid) return -1;

    zcvid_lh_step_lut_t step_lut;
    zcvid_lh_step_lut_init(&step_lut, qp);

    zcrudp_rc_dec_t dc;
    zcrudp_rc_dec_init(&dc, bs + 12U, len - 12U);
    zcvid_pim_intra_model_t pm;
    zcvid_pim_intra_model_init(&pm);

    uint8_t flat_blk[64];
    memset(flat_blk, 128, sizeof(flat_blk));

    for (uint32_t sby = 0U; sby < sbh; ++sby) {
        for (uint32_t sbx = (sby & 1U); sbx < sbw; sbx += 2U) {
            uint32_t bx = sbx * 8U, by = sby * 8U;
            uint32_t left_nz = (sbx >= 2U) ? nz_grid[sby * sbw + sbx - 2U] : 0U;
            uint32_t up_nz   = (sby > 0U && sbx + 1U < sbw) ? nz_grid[(sby - 1U) * sbw + sbx + 1U] : 0U;
            uint32_t skip_ctx = left_nz + (up_nz << 1);
            if (zcvid_pim_decode_sb_esr(&dc, &pm.lh, &step_lut, flat_blk, w, bx, by, skip_ctx,
                                        out_dec, &nz_grid[sby * sbw + sbx]) != 0) {
                free(nz_grid);
                return -1;
            }
        }
    }

    for (uint32_t sby = 0U; sby < sbh; ++sby) {
        for (uint32_t sbx = ((sby ^ 1U) & 1U); sbx < sbw; sbx += 2U) {
            uint32_t bx = sbx * 8U, by = sby * 8U;
            uint32_t left_nz = (sbx > 0U) ? nz_grid[sby * sbw + sbx - 1U] : 0U;
            uint32_t up_nz   = (sby > 0U) ? nz_grid[(sby - 1U) * sbw + sbx] : 0U;
            uint32_t skip_ctx = left_nz + (up_nz << 1);
            uint32_t use_harm = zcrudp_rc_dec_bit(&dc, &pm.harm_flag);
            uint8_t harm_blk[64];
            const uint8_t *pblk = flat_blk;
            if (use_harm) {
                zcvid_pim_pred_4dir_harmonic_edge(out_dec, w, h, bx, by, harm_blk);
                pblk = harm_blk;
            }
            if (zcvid_pim_decode_sb_esr(&dc, &pm.lh, &step_lut, pblk, w, bx, by, skip_ctx,
                                        out_dec, &nz_grid[sby * sbw + sbx]) != 0) {
                free(nz_grid);
                return -1;
            }
        }
    }

    free(nz_grid);
    return 0;
}

/* =========================================================================
 * Part 2: Sub-32x32 Merge-MV Partitioning & Weil 16-State Codec ("ZCMV")
 * ========================================================================= */

typedef enum {
    ZCVID_PIM_MV_TILE32   = 0,
    ZCVID_PIM_MV_QUADTREE = 1,
    ZCVID_PIM_MV_WEIL16   = 2
} zcvid_pim_mv_mode_t;

typedef struct {
    int16_t x; /* quarter-pel units */
    int16_t y;
} zcvid_pim_mv_t;

typedef struct {
    uint8_t c, r, wcells, hcells;
    uint8_t mv_idx;
} zcvid_pim_part_blk_t;

typedef struct {
    uint8_t              out_mask;
    uint8_t              nblks;
    zcvid_pim_part_blk_t blks[4];
} zcvid_pim_col_trans_t;

typedef struct {
    zcvid_pim_col_trans_t trans[16][64];
    int                   ntrans[16];
} zcvid_pim_weil_table_t;

static inline void zcvid_pim_gen_col_rec(zcvid_pim_weil_table_t *wt, uint8_t in_mask,
                                         int row, uint8_t covered, uint8_t out_mask,
                                         zcvid_pim_part_blk_t *cur_blks, int nb) {
    while (row < 4 && (covered & (1U << row))) row++;
    if (row == 4) {
        int idx = wt->ntrans[in_mask]++;
        if (idx < 64) {
            wt->trans[in_mask][idx].out_mask = out_mask;
            int count = (nb > 4) ? 4 : (nb < 0 ? 0 : nb);
            wt->trans[in_mask][idx].nblks    = (uint8_t)count;
            for (int i = 0; i < count; ++i) wt->trans[in_mask][idx].blks[i] = cur_blks[i];
        }
        return;
    }
    cur_blks[nb] = (zcvid_pim_part_blk_t){ 0U, (uint8_t)row, 1U, 1U, 0U };
    zcvid_pim_gen_col_rec(wt, in_mask, row + 1, (uint8_t)(covered | (1U << row)), out_mask, cur_blks, nb + 1);

    if (row + 1 < 4 && !(covered & (1U << (row + 1)))) {
        cur_blks[nb] = (zcvid_pim_part_blk_t){ 0U, (uint8_t)row, 1U, 2U, 0U };
        zcvid_pim_gen_col_rec(wt, in_mask, row + 2, (uint8_t)(covered | (3U << row)), out_mask, cur_blks, nb + 1);
    }

    cur_blks[nb] = (zcvid_pim_part_blk_t){ 0U, (uint8_t)row, 2U, 1U, 0U };
    zcvid_pim_gen_col_rec(wt, in_mask, row + 1, (uint8_t)(covered | (1U << row)),
                          (uint8_t)(out_mask | (1U << row)), cur_blks, nb + 1);

    if (row + 1 < 4 && !(covered & (1U << (row + 1)))) {
        cur_blks[nb] = (zcvid_pim_part_blk_t){ 0U, (uint8_t)row, 2U, 2U, 0U };
        zcvid_pim_gen_col_rec(wt, in_mask, row + 2, (uint8_t)(covered | (3U << row)),
                              (uint8_t)(out_mask | (3U << row)), cur_blks, nb + 1);
    }
}

static inline void zcvid_pim_weil_table_init(zcvid_pim_weil_table_t *wt) {
    for (int m = 0; m < 16; ++m) {
        wt->ntrans[m] = 0;
        zcvid_pim_part_blk_t tmp[4];
        zcvid_pim_gen_col_rec(wt, (uint8_t)m, 0, (uint8_t)m, 0U, tmp, 0);
    }
}

/* Exact HEVC 4-tap integer quarter-pel interpolation (matches HLSL encoder/decoder). */
static inline uint8_t zcvid_pim_fetch_qpel_4tap(const uint8_t *img, int w, int h, int x4, int y4) {
    static const int TAPS[4][4] = {
        {  0, 64,  0,  0 },
        { -4, 54, 16, -2 },
        {-11, 40, 40,-11 },
        { -2, 16, 54, -4 }
    };
    int ix = (x4 >= 0) ? (x4 >> 2) : -(((-x4) + 3) >> 2);
    int fx = x4 - ix * 4;
    int iy = (y4 >= 0) ? (y4 >> 2) : -(((-y4) + 3) >> 2);
    int fy = y4 - iy * 4;
    if (fx == 0 && fy == 0) {
        if (ix < 0) ix = 0; else if (ix >= w) ix = w - 1;
        if (iy < 0) iy = 0; else if (iy >= h) iy = h - 1;
        return img[(size_t)iy * (size_t)w + (size_t)ix];
    }
    const int *tx = TAPS[fx], *ty = TAPS[fy];
    int32_t acc = 0;
    for (int dy = 0; dy < 4; ++dy) {
        int sy = iy + dy - 1;
        if (sy < 0) sy = 0; else if (sy >= h) sy = h - 1;
        const uint8_t *rowp = img + (size_t)sy * (size_t)w;
        int32_t row_sum = 0;
        for (int dx = 0; dx < 4; ++dx) {
            int sx = ix + dx - 1;
            if (sx < 0) sx = 0; else if (sx >= w) sx = w - 1;
            row_sum += tx[dx] * (int32_t)rowp[sx];
        }
        acc += ty[dy] * row_sum;
    }
    return (uint8_t)zcvid_dec_clamp_i32((acc + 2048) >> 12, 0, 255);
}

static inline uint32_t zcvid_pim_sad_rect_qpel(const uint8_t *cur, const uint8_t *prev, int w, int h,
                                               int x0, int y0, int rw, int rh, int mx4, int my4) {
    uint32_t sad = 0U;
    for (int y = 0; y < rh; ++y) {
        int cy = y0 + y;
        for (int x = 0; x < rw; ++x) {
            int cx = x0 + x;
            uint8_t p = zcvid_pim_fetch_qpel_4tap(prev, w, h, cx * 4 - mx4, cy * 4 - my4);
            sad += (uint32_t)abs((int)cur[cy * w + cx] - (int)p);
        }
    }
    return sad;
}

static inline uint32_t zcvid_pim_sse_rect_qpel(const uint8_t *cur, const uint8_t *prev, int w, int h,
                                               int x0, int y0, int rw, int rh, int mx4, int my4) {
    uint32_t sse = 0U;
    for (int y = 0; y < rh; ++y) {
        int cy = y0 + y;
        for (int x = 0; x < rw; ++x) {
            int cx = x0 + x;
            int d = (int)cur[cy * w + cx] - (int)zcvid_pim_fetch_qpel_4tap(prev, w, h, cx * 4 - mx4, cy * 4 - my4);
            sse += (uint32_t)(d * d);
        }
    }
    return sse;
}

static inline zcvid_pim_mv_t zcvid_pim_search_rect_qpel(const uint8_t *cur, const uint8_t *prev,
                                                        int w, int h, int x0, int y0, int rw, int rh,
                                                        int range_px) {
    uint32_t best_sad = 0xFFFFFFFFU;
    int best_ix = 0, best_iy = 0;
    for (int dy = -range_px; dy <= range_px; dy += 2) {
        for (int dx = -range_px; dx <= range_px; dx += 2) {
            uint32_t s = zcvid_pim_sad_rect_qpel(cur, prev, w, h, x0, y0, rw, rh, dx * 4, dy * 4);
            if (s < best_sad) { best_sad = s; best_ix = dx; best_iy = dy; }
        }
    }
    int rx = best_ix, ry = best_iy;
    for (int dy = ry - 2; dy <= ry + 2; ++dy) {
        for (int dx = rx - 2; dx <= rx + 2; ++dx) {
            uint32_t s = zcvid_pim_sad_rect_qpel(cur, prev, w, h, x0, y0, rw, rh, dx * 4, dy * 4);
            if (s < best_sad) { best_sad = s; best_ix = dx; best_iy = dy; }
        }
    }
    int qx = best_ix * 4, qy = best_iy * 4;
    int bqx = qx, bqy = qy;
    for (int dy = qy - 3; dy <= qy + 3; ++dy) {
        for (int dx = qx - 3; dx <= qx + 3; ++dx) {
            uint32_t s = zcvid_pim_sad_rect_qpel(cur, prev, w, h, x0, y0, rw, rh, dx, dy);
            if (s < best_sad) { best_sad = s; bqx = dx; bqy = dy; }
        }
    }
    return (zcvid_pim_mv_t){ (int16_t)bqx, (int16_t)bqy };
}

static inline void zcvid_pim_build_tile_mv_pool(const uint8_t *cur, const uint8_t *prev,
                                                int w, int h, int tx, int ty, int range_px,
                                                zcvid_pim_mv_t out_pool[8], int *out_K,
                                                zcvid_pim_mv_t *out_tile_mv) {
    zcvid_pim_mv_t cands[7];
    cands[0] = (zcvid_pim_mv_t){ 0, 0 };
    cands[1] = zcvid_pim_search_rect_qpel(cur, prev, w, h, tx * 32, ty * 32, 32, 32, range_px);
    *out_tile_mv = cands[1];
    cands[2] = zcvid_pim_search_rect_qpel(cur, prev, w, h, tx * 32,      ty * 32,      16, 16, range_px);
    cands[3] = zcvid_pim_search_rect_qpel(cur, prev, w, h, tx * 32 + 16, ty * 32,      16, 16, range_px);
    cands[4] = zcvid_pim_search_rect_qpel(cur, prev, w, h, tx * 32,      ty * 32 + 16, 16, 16, range_px);
    cands[5] = zcvid_pim_search_rect_qpel(cur, prev, w, h, tx * 32 + 16, ty * 32 + 16, 16, 16, range_px);
    cands[6] = zcvid_pim_search_rect_qpel(cur, prev, w, h, tx * 32 + 8,  ty * 32 + 8,  16, 16, range_px);

    int k_cnt = 0;
    for (int i = 0; i < 7; ++i) {
        bool dup = false;
        for (int k = 0; k < k_cnt; ++k) {
            if (out_pool[k].x == cands[i].x && out_pool[k].y == cands[i].y) { dup = true; break; }
        }
        if (!dup && k_cnt < 8) out_pool[k_cnt++] = cands[i];
    }
    *out_K = k_cnt;
}

static inline uint32_t zcvid_pim_mv_idx_cost_bits(zcvid_pim_mv_t mv, zcvid_pim_mv_t tile_mv) {
    if (mv.x == 0 && mv.y == 0) return 2U;
    if (mv.x == tile_mv.x && mv.y == tile_mv.y) return 2U;
    return 8U;
}

static inline void zcvid_pim_solve_tile_quadtree(const uint32_t cell_sse[16][8], int K,
                                                 const zcvid_pim_mv_t *pool, zcvid_pim_mv_t tile_mv,
                                                 double lambda, zcvid_pim_part_blk_t out_blks[16],
                                                 int *out_nblks) {
    double q_cost[4];
    int q_split[4];
    uint8_t q_mv16[4];
    uint8_t q_mv8[4][4];

    for (int q = 0; q < 4; ++q) {
        int qc = (q & 1) * 2, qr = (q >> 1) * 2;
        double best16 = 1e18;
        uint8_t bmv16 = 0U;
        for (int k = 0; k < K; ++k) {
            uint32_t sse = cell_sse[qr * 4 + qc][k] + cell_sse[qr * 4 + qc + 1][k]
                         + cell_sse[(qr + 1) * 4 + qc][k] + cell_sse[(qr + 1) * 4 + qc + 1][k];
            double j = (double)sse + lambda * (1.0 + (double)zcvid_pim_mv_idx_cost_bits(pool[k], tile_mv));
            if (j < best16) { best16 = j; bmv16 = (uint8_t)k; }
        }
        double cost4x8 = lambda * 1.0;
        for (int s = 0; s < 4; ++s) {
            int sc = qc + (s & 1), sr = qr + (s >> 1);
            double b8 = 1e18;
            uint8_t bm8 = 0U;
            for (int k = 0; k < K; ++k) {
                double j = (double)cell_sse[sr * 4 + sc][k] + lambda * (double)zcvid_pim_mv_idx_cost_bits(pool[k], tile_mv);
                if (j < b8) { b8 = j; bm8 = (uint8_t)k; }
            }
            cost4x8 += b8;
            q_mv8[q][s] = bm8;
        }
        if (cost4x8 < best16) { q_cost[q] = cost4x8; q_split[q] = 1; q_mv16[q] = bmv16; }
        else                  { q_cost[q] = best16;  q_split[q] = 0; q_mv16[q] = bmv16; }
    }

    double best32 = 1e18;
    uint8_t bmv32 = 0U;
    for (int k = 0; k < K; ++k) {
        uint32_t sse = 0U;
        for (int i = 0; i < 16; ++i) sse += cell_sse[i][k];
        double j = (double)sse + lambda * (1.0 + (double)zcvid_pim_mv_idx_cost_bits(pool[k], tile_mv));
        if (j < best32) { best32 = j; bmv32 = (uint8_t)k; }
    }
    if (best32 <= lambda * 1.0 + q_cost[0] + q_cost[1] + q_cost[2] + q_cost[3]) {
        out_blks[0] = (zcvid_pim_part_blk_t){ 0U, 0U, 4U, 4U, bmv32 };
        *out_nblks = 1;
        return;
    }

    int nb = 0;
    for (int q = 0; q < 4; ++q) {
        int qc = (q & 1) * 2, qr = (q >> 1) * 2;
        if (!q_split[q]) {
            out_blks[nb++] = (zcvid_pim_part_blk_t){ (uint8_t)qc, (uint8_t)qr, 2U, 2U, q_mv16[q] };
        } else {
            for (int s = 0; s < 4; ++s) {
                int sc = qc + (s & 1), sr = qr + (s >> 1);
                out_blks[nb++] = (zcvid_pim_part_blk_t){ (uint8_t)sc, (uint8_t)sr, 1U, 1U, q_mv8[q][s] };
            }
        }
    }
    *out_nblks = nb;
}

static inline void zcvid_pim_solve_tile_weil16(const zcvid_pim_weil_table_t *wt,
                                               const uint32_t cell_sse[16][8], int K,
                                               const zcvid_pim_mv_t *pool, zcvid_pim_mv_t tile_mv,
                                               double lambda, zcvid_pim_part_blk_t out_blks[16],
                                               int *out_nblks) {
    double blk_cost[4][4][4];
    uint8_t blk_mv[4][4][4];
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            for (int sh = 0; sh < 4; ++sh) {
                int wc = (sh >= 2) ? 2 : 1;
                int hc = (sh & 1)  ? 2 : 1;
                if (c + wc > 4 || r + hc > 4) {
                    blk_cost[c][r][sh] = 1e18;
                    blk_mv[c][r][sh] = 0U;
                    continue;
                }
                double best = 1e18;
                uint8_t bmv = 0U;
                double shape_pen = lambda * 2.0;
                for (int k = 0; k < K; ++k) {
                    uint32_t sse = 0U;
                    for (int dc = 0; dc < wc; ++dc)
                        for (int dr = 0; dr < hc; ++dr)
                            sse += cell_sse[(r + dr) * 4 + (c + dc)][k];
                    double j = (double)sse + shape_pen + lambda * (double)zcvid_pim_mv_idx_cost_bits(pool[k], tile_mv);
                    if (j < best) { best = j; bmv = (uint8_t)k; }
                }
                blk_cost[c][r][sh] = best;
                blk_mv[c][r][sh] = bmv;
            }
        }
    }

    double dp[5][16];
    uint8_t back_in[4][16];
    uint8_t back_tr[4][16];
    for (int c = 0; c < 5; ++c)
        for (int m = 0; m < 16; ++m)
            dp[c][m] = 1e18;
    dp[0][0] = 0.0;

    for (int c = 0; c < 4; ++c) {
        for (int in_m = 0; in_m < 16; ++in_m) {
            double base = dp[c][in_m];
            if (base >= 1e17) continue;
            const int nt = wt->ntrans[in_m];
            for (int ti = 0; ti < nt; ++ti) {
                const zcvid_pim_col_trans_t *tr = &wt->trans[in_m][ti];
                if (c == 3 && tr->out_mask != 0U) continue;
                double add = 0.0;
                for (int b = 0; b < tr->nblks; ++b) {
                    int r  = tr->blks[b].r;
                    int sh = ((tr->blks[b].wcells - 1) << 1) | (tr->blks[b].hcells - 1);
                    add += blk_cost[c][r][sh];
                }
                double cand = base + add;
                if (cand < dp[c + 1][tr->out_mask]) {
                    dp[c + 1][tr->out_mask] = cand;
                    back_in[c][tr->out_mask] = (uint8_t)in_m;
                    back_tr[c][tr->out_mask] = (uint8_t)ti;
                }
            }
        }
    }

    double best_whole = 1e18;
    uint8_t whole_mv = 0U;
    for (int k = 0; k < K; ++k) {
        uint32_t sse = 0U;
        for (int i = 0; i < 16; ++i) sse += cell_sse[i][k];
        double j = (double)sse + lambda * (1.0 + (double)zcvid_pim_mv_idx_cost_bits(pool[k], tile_mv));
        if (j < best_whole) { best_whole = j; whole_mv = (uint8_t)k; }
    }

    if (best_whole <= dp[4][0] + lambda * 1.0) {
        out_blks[0] = (zcvid_pim_part_blk_t){ 0U, 0U, 4U, 4U, whole_mv };
        *out_nblks = 1;
        return;
    }

    /* Emit blocks in deterministic column-major order (c=0..3, r ascending) */
    uint8_t col_in[4];
    uint8_t col_tr[4];
    uint8_t cur_m = 0U;
    for (int c = 3; c >= 0; --c) {
        col_in[c] = back_in[c][cur_m];
        col_tr[c] = back_tr[c][cur_m];
        cur_m = col_in[c];
    }

    int nb = 0;
    for (int c = 0; c < 4; ++c) {
        const zcvid_pim_col_trans_t *tr = &wt->trans[col_in[c]][col_tr[c]];
        for (int b = 0; b < tr->nblks; ++b) {
            zcvid_pim_part_blk_t pb = tr->blks[b];
            pb.c = (uint8_t)c;
            int sh = ((pb.wcells - 1) << 1) | (pb.hcells - 1);
            pb.mv_idx = blk_mv[c][pb.r][sh];
            out_blks[nb++] = pb;
        }
    }
    *out_nblks = nb;
}

static inline void zcvid_pim_render_mc_tile(const uint8_t *prev, int w, int h, int tx, int ty,
                                            const zcvid_pim_mv_t *pool,
                                            const zcvid_pim_part_blk_t *blks, int nblks,
                                            uint8_t *pred_out) {
    for (int bi = 0; bi < nblks; ++bi) {
        zcvid_pim_mv_t mv = pool[blks[bi].mv_idx];
        int x0 = tx * 32 + blks[bi].c * 8;
        int y0 = ty * 32 + blks[bi].r * 8;
        int rw = blks[bi].wcells * 8;
        int rh = blks[bi].hcells * 8;
        for (int y = y0; y < y0 + rh; ++y) {
            for (int x = x0; x < x0 + rw; ++x) {
                pred_out[(size_t)y * (size_t)w + (size_t)x] =
                    zcvid_pim_fetch_qpel_4tap(prev, w, h, x * 4 - mv.x, y * 4 - mv.y);
            }
        }
    }
}

/* Entropy helpers for MV deltas & small symbols */
typedef struct {
    zcrudp_rc_prob_t k_bit[3];
    zcrudp_rc_prob_t mv_zero;
    zcrudp_rc_prob_t mv_unary[8];
    zcrudp_rc_prob_t mv_rem[5];
    zcrudp_rc_prob_t mv_sign;
    zcrudp_rc_prob_t split_flag;
    zcrudp_rc_prob_t shape_bit[2];
    zcrudp_rc_prob_t idx_bit[3];
} zcvid_pim_mv_model_t;

static inline void zcvid_pim_mv_model_init(zcvid_pim_mv_model_t *m) {
    for (int i = 0; i < 3; ++i) {
        zcrudp_rc_prob_init(&m->k_bit[i], 16384U);
        zcrudp_rc_prob_init(&m->idx_bit[i], 16384U);
    }
    zcrudp_rc_prob_init(&m->mv_zero, 16384U);
    for (int i = 0; i < 8; ++i) zcrudp_rc_prob_init(&m->mv_unary[i], 16384U);
    for (int i = 0; i < 5; ++i) zcrudp_rc_prob_init(&m->mv_rem[i], 16384U);
    zcrudp_rc_prob_init(&m->mv_sign, 16384U);
    zcrudp_rc_prob_init(&m->split_flag, 16384U);
    zcrudp_rc_prob_init(&m->shape_bit[0], 16384U);
    zcrudp_rc_prob_init(&m->shape_bit[1], 16384U);
}

static inline void zcvid_pim_enc_mv_comp(zcrudp_rc_enc_t *rc, zcvid_pim_mv_model_t *m, int16_t d) {
    if (d == 0) {
        zcrudp_rc_enc_bit(rc, &m->mv_zero, 0U);
        return;
    }
    zcrudp_rc_enc_bit(rc, &m->mv_zero, 1U);
    zcrudp_rc_enc_bit(rc, &m->mv_sign, (d < 0) ? 1U : 0U);
    uint32_t mag = (uint32_t)(d < 0 ? -d : d) - 1U;
    uint32_t q = mag >> 4;
    if (q > 7U) q = 7U;
    for (uint32_t i = 0U; i < q; ++i) zcrudp_rc_enc_bit(rc, &m->mv_unary[i], 1U);
    if (q < 7U) zcrudp_rc_enc_bit(rc, &m->mv_unary[q], 0U);
    if (q == 7U) {
        for (int b = 0; b < 8; ++b) zcrudp_rc_enc_bit(rc, &m->mv_rem[b < 4 ? b : 4], (mag >> b) & 1U);
    } else {
        for (int b = 0; b < 4; ++b) zcrudp_rc_enc_bit(rc, &m->mv_rem[b], (mag >> b) & 1U);
    }
}

static inline bool zcvid_pim_dec_mv_comp(zcrudp_rc_dec_t *dc, zcvid_pim_mv_model_t *m, int16_t *out) {
    if (zcrudp_rc_dec_bit(dc, &m->mv_zero) == 0U) { *out = 0; return true; }
    uint32_t neg = zcrudp_rc_dec_bit(dc, &m->mv_sign);
    uint32_t q = 0U;
    while (q < 7U && zcrudp_rc_dec_bit(dc, &m->mv_unary[q]) != 0U) q++;
    uint32_t mag = 0U;
    if (q == 7U) {
        for (int b = 0; b < 8; ++b) mag |= (zcrudp_rc_dec_bit(dc, &m->mv_rem[b < 4 ? b : 4]) << b);
    } else {
        uint32_t rem = 0U;
        for (int b = 0; b < 4; ++b) rem |= (zcrudp_rc_dec_bit(dc, &m->mv_rem[b]) << b);
        mag = (q << 4) | rem;
    }
    int32_t val = (int32_t)(mag + 1U);
    if (val > 512) return false;
    *out = (int16_t)(neg ? -val : val);
    return true;
}

static inline void zcvid_pim_enc_idx(zcrudp_rc_enc_t *rc, zcvid_pim_mv_model_t *m, int idx, int K) {
    if (K <= 1) return;
    int bits = (K <= 2) ? 1 : ((K <= 4) ? 2 : 3);
    for (int b = 0; b < bits; ++b) zcrudp_rc_enc_bit(rc, &m->idx_bit[b], ((uint32_t)idx >> b) & 1U);
}

static inline uint8_t zcvid_pim_dec_idx(zcrudp_rc_dec_t *dc, zcvid_pim_mv_model_t *m, int K) {
    if (K <= 1) return 0U;
    int bits = (K <= 2) ? 1 : ((K <= 4) ? 2 : 3);
    uint32_t idx = 0U;
    for (int b = 0; b < bits; ++b) idx |= (zcrudp_rc_dec_bit(dc, &m->idx_bit[b]) << b);
    return (uint8_t)idx;
}

/* Encode full Inter frame with MV pool + partition (TILE32 / QUADTREE / WEIL16) +
 * HYBRID_ESR residual ("ZCMV"). Dimensions must be multiples of 32. */
static size_t zcvid_pim_encode_inter_mv(zcvid_pim_mv_mode_t mv_mode,
                                        const uint8_t *cur, const uint8_t *prev,
                                        uint32_t w, uint32_t h, uint32_t qp,
                                        uint8_t *out_bs, size_t out_cap,
                                        uint8_t *out_mc_pred, uint8_t *out_rec,
                                        size_t *out_mv_bytes) {
    if (!cur || !prev || !out_bs || out_cap < 32U ||
        w == 0U || h == 0U || w > 65535U || h > 65535U ||
        (w & 31U) != 0U || (h & 31U) != 0U ||
        qp > 51U || (unsigned)mv_mode > (unsigned)ZCVID_PIM_MV_WEIL16) {
        return 0U;
    }

    const int TX = (int)(w >> 5);
    const int TY = (int)(h >> 5);
    const size_t npix = (size_t)w * (size_t)h;
    uint8_t *mc_pred = out_mc_pred ? out_mc_pred : (uint8_t *)malloc(npix);
    zcvid_pim_weil_table_t *wt = (mv_mode == ZCVID_PIM_MV_WEIL16)
        ? (zcvid_pim_weil_table_t *)malloc(sizeof(zcvid_pim_weil_table_t)) : NULL;
    if (!mc_pred || (mv_mode == ZCVID_PIM_MV_WEIL16 && !wt)) {
        if (!out_mc_pred) free(mc_pred);
        free(wt);
        return 0U;
    }
    if (wt) zcvid_pim_weil_table_init(wt);

    const double lambda = 0.85 * pow(2.0, ((double)qp - 12.0) / 3.0);

    zcrudp_rc_enc_t rc;
    zcrudp_rc_enc_init(&rc, out_bs + 16U, out_cap - 16U);
    zcvid_pim_mv_model_t mm;
    zcvid_pim_mv_model_init(&mm);

    zcvid_pim_mv_t prev_tile_mv = { 0, 0 };

    for (int ty = 0; ty < TY; ++ty) {
        for (int tx = 0; tx < TX; ++tx) {
            zcvid_pim_mv_t pool[8];
            int K = 1;
            zcvid_pim_mv_t tile_mv = { 0, 0 };

            if (mv_mode == ZCVID_PIM_MV_TILE32) {
                tile_mv = zcvid_pim_search_rect_qpel(cur, prev, (int)w, (int)h, tx * 32, ty * 32, 32, 32, 16);
                pool[0] = tile_mv;
                zcvid_pim_enc_mv_comp(&rc, &mm, (int16_t)(tile_mv.x - prev_tile_mv.x));
                zcvid_pim_enc_mv_comp(&rc, &mm, (int16_t)(tile_mv.y - prev_tile_mv.y));
                zcvid_pim_part_blk_t b32 = { 0U, 0U, 4U, 4U, 0U };
                zcvid_pim_render_mc_tile(prev, (int)w, (int)h, tx, ty, pool, &b32, 1, mc_pred);
                prev_tile_mv = tile_mv;
                continue;
            }

            zcvid_pim_build_tile_mv_pool(cur, prev, (int)w, (int)h, tx, ty, 16, pool, &K, &tile_mv);
            uint32_t cell_sse[16][8];
            for (int cell = 0; cell < 16; ++cell) {
                int cx = tx * 32 + (cell & 3) * 8;
                int cy = ty * 32 + (cell >> 2) * 8;
                for (int k = 0; k < K; ++k) {
                    cell_sse[cell][k] = zcvid_pim_sse_rect_qpel(cur, prev, (int)w, (int)h,
                                                                  cx, cy, 8, 8, pool[k].x, pool[k].y);
                }
            }

            zcvid_pim_part_blk_t blks[16];
            int nblks = 0;
            if (mv_mode == ZCVID_PIM_MV_QUADTREE) {
                zcvid_pim_solve_tile_quadtree(cell_sse, K, pool, tile_mv, lambda, blks, &nblks);
            } else {
                zcvid_pim_solve_tile_weil16(wt, cell_sse, K, pool, tile_mv, lambda, blks, &nblks);
            }

            /* Remap pool to transmit ONLY distinct MVs actually referenced by chosen blocks! */
            zcvid_pim_mv_t used_pool[8];
            int used_K = 0;
            for (int bi = 0; bi < nblks; ++bi) {
                zcvid_pim_mv_t mv = pool[blks[bi].mv_idx];
                int found = -1;
                for (int u = 0; u < used_K; ++u) {
                    if (used_pool[u].x == mv.x && used_pool[u].y == mv.y) { found = u; break; }
                }
                if (found < 0) {
                    found = used_K;
                    used_pool[used_K++] = mv;
                }
                blks[bi].mv_idx = (uint8_t)found;
            }

            uint32_t km1 = (uint32_t)(used_K - 1);
            for (int b = 0; b < 3; ++b) zcrudp_rc_enc_bit(&rc, &mm.k_bit[b], (km1 >> b) & 1U);
            zcvid_pim_mv_t pred_mv = prev_tile_mv;
            for (int u = 0; u < used_K; ++u) {
                zcvid_pim_enc_mv_comp(&rc, &mm, (int16_t)(used_pool[u].x - pred_mv.x));
                zcvid_pim_enc_mv_comp(&rc, &mm, (int16_t)(used_pool[u].y - pred_mv.y));
                pred_mv = used_pool[u];
            }
            prev_tile_mv = used_pool[0];

            if (nblks == 1 && blks[0].wcells == 4U && blks[0].hcells == 4U) {
                zcrudp_rc_enc_bit(&rc, &mm.split_flag, 0U);
                zcvid_pim_enc_idx(&rc, &mm, (int)blks[0].mv_idx, used_K);
            } else {
                zcrudp_rc_enc_bit(&rc, &mm.split_flag, 1U);
                if (mv_mode == ZCVID_PIM_MV_QUADTREE) {
                    int idx = 0;
                    for (int q = 0; q < 4; ++q) {
                        bool is16 = (blks[idx].wcells == 2U);
                        zcrudp_rc_enc_bit(&rc, &mm.split_flag, is16 ? 0U : 1U);
                        if (is16) {
                            zcvid_pim_enc_idx(&rc, &mm, (int)blks[idx].mv_idx, used_K);
                            idx++;
                        } else {
                            for (int s = 0; s < 4; ++s) {
                                zcvid_pim_enc_idx(&rc, &mm, (int)blks[idx].mv_idx, used_K);
                                idx++;
                            }
                        }
                    }
                } else {
                    for (int bi = 0; bi < nblks; ++bi) {
                        uint32_t sh = ((uint32_t)(blks[bi].wcells - 1U) << 1) | (uint32_t)(blks[bi].hcells - 1U);
                        zcrudp_rc_enc_bit(&rc, &mm.shape_bit[0], sh & 1U);
                        zcrudp_rc_enc_bit(&rc, &mm.shape_bit[1], (sh >> 1) & 1U);
                        zcvid_pim_enc_idx(&rc, &mm, (int)blks[bi].mv_idx, used_K);
                    }
                }
            }
            zcvid_pim_render_mc_tile(prev, (int)w, (int)h, tx, ty, used_pool, blks, nblks, mc_pred);
            if (rc.overflow) {
                if (!out_mc_pred) free(mc_pred);
                free(wt);
                return 0U;
            }
        }
    }

    size_t mv_bytes = zcrudp_rc_enc_finish(&rc);
    if (rc.overflow || 16U + mv_bytes + 16U > out_cap) {
        if (!out_mc_pred) free(mc_pred);
        free(wt);
        return 0U;
    }
    if (mv_bytes == 0U) { out_bs[16] = 0U; mv_bytes = 1U; }

    size_t res_bytes = zcvid_lh_encode_frame(ZCVID_LH_HYBRID_ESR, cur, mc_pred, w, h, qp, true,
                                             out_bs + 16U + mv_bytes, out_cap - 16U - mv_bytes,
                                             out_rec, NULL);
    if (!out_mc_pred) free(mc_pred);
    free(wt);
    if (res_bytes == 0U) return 0U;

    out_bs[0] = 'Z'; out_bs[1] = 'C'; out_bs[2] = 'M'; out_bs[3] = 'V';
    out_bs[4] = (uint8_t)(w & 0xFFU); out_bs[5] = (uint8_t)(w >> 8);
    out_bs[6] = (uint8_t)(h & 0xFFU); out_bs[7] = (uint8_t)(h >> 8);
    out_bs[8] = (uint8_t)qp;
    out_bs[9] = (uint8_t)mv_mode;
    out_bs[10] = 0U;
    out_bs[11] = 0U;
    out_bs[12] = (uint8_t)(mv_bytes & 0xFFU);
    out_bs[13] = (uint8_t)((mv_bytes >> 8) & 0xFFU);
    out_bs[14] = (uint8_t)((mv_bytes >> 16) & 0xFFU);
    out_bs[15] = (uint8_t)((mv_bytes >> 24) & 0xFFU);
    if (out_mv_bytes) *out_mv_bytes = mv_bytes;
    return 16U + mv_bytes + res_bytes;
}

/* =========================================================================
 * Workspace-backed Inter-MV Encoder (Problems #4 & #9):
 *   - ZcBuddyAlloc power-of-2 sub-allocations (mc_pred, wt, up_row) verified
 *     by zc_buddy_verify_fully_coalesced() after every frame.
 *   - Exact sse0 == 0U 32x32 zero-MV early skip.
 *   - Augmented inner-product zc_kv_cache_t MV candidate certification
 *     (<q_tilde, k_tilde_m> = ||q||^2 - SSE(q, k_m), CERT_INSIDE / SKIP_OUTSIDE).
 * ========================================================================= */

#define ZCVID_PIM_MV_KV_DIM  65U  /* 8x8 pixel vector (64) + quadratic bias (1) */
#define ZCVID_PIM_MV_KV_MAX_CANDS 16U

typedef struct {
    uint32_t max_w;
    uint32_t max_h;
    uint32_t max_cands;
    uint8_t *buddy_pool;
    uint32_t buddy_pool_bytes;
    ZcBuddyAlloc buddy;
    bool buddy_coalesced_ok;

    zc_kv_cache_t mv_kv_cache;
    uint8_t *mv_kv_meta;
    size_t mv_kv_meta_cap;
    uint8_t *mv_kv_vec;
    size_t mv_kv_vec_cap;
    double *mv_kv_keys;
    uint32_t *mv_kv_starts;
    double *mv_kv_qtilde;
    uint32_t mv_kv_num_cands;
    uint32_t mv_kv_best_idx;
    bool mv_kv_ready;

    uint64_t zero_mv_skips;
    uint64_t kv_cert_hits;
    uint64_t kv_recomputes;
} zcvid_pim_workspace_t;

static inline uint32_t zcvid_pim_next_pow2_u32(uint32_t v) {
    if (v <= 32U) return 32U;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1U;
}

static inline uint32_t zcvid_pim_round_up_buddy_blk(uint32_t req_bytes) {
    if (req_bytes == 0U) return 0U;
    return zcvid_pim_next_pow2_u32(req_bytes + ZC_BUDDY_HDR_BYTES);
}

static inline uint32_t zcvid_pim_workspace_buddy_bytes(uint32_t max_w, uint32_t max_h) {
    uint64_t npix = (uint64_t)max_w * (uint64_t)max_h;
    if (npix > 0x400000ULL) return 0U;
    uint32_t blk_mc = zcvid_pim_round_up_buddy_blk((uint32_t)npix);
    uint32_t blk_wt = zcvid_pim_round_up_buddy_blk((uint32_t)sizeof(zcvid_pim_weil_table_t));
    uint32_t blk_up = zcvid_pim_round_up_buddy_blk(max_w > 0U ? max_w : 32U);
    uint64_t sum = (uint64_t)blk_mc + (uint64_t)blk_wt + (uint64_t)blk_up;
    if (sum > (1ULL << (ZC_BUDDY_MAX_ORDERS - 1U))) return 0U;
    uint32_t pow2 = zcvid_pim_next_pow2_u32((uint32_t)sum);
    if (pow2 > (1U << (ZC_BUDDY_MAX_ORDERS - 1U))) return 0U;
    return pow2;
}

static inline bool zcvid_pim_workspace_init(zcvid_pim_workspace_t *ws,
                                            uint32_t max_w, uint32_t max_h,
                                            uint32_t max_cands) {
    if (!ws || max_w == 0U || max_h == 0U) return false;
    memset(ws, 0, sizeof(*ws));
    if (max_cands < 2U) max_cands = ZCVID_PIM_MV_KV_MAX_CANDS;
    if (max_cands > 64U) max_cands = 64U;

    uint32_t pool_bytes = zcvid_pim_workspace_buddy_bytes(max_w, max_h);
    if (pool_bytes < (1U << ZC_BUDDY_MIN_ORDER)) return false;

    ws->buddy_pool = (uint8_t *)malloc((size_t)pool_bytes);
    if (!ws->buddy_pool) return false;
    if (!zc_buddy_init(&ws->buddy, ws->buddy_pool, pool_bytes)) {
        free(ws->buddy_pool);
        ws->buddy_pool = NULL;
        return false;
    }

    ws->mv_kv_meta_cap = zc_kv_required_meta_bytes(max_cands);
    ws->mv_kv_vec_cap = zc_kv_required_vec_bytes(max_cands, ZCVID_PIM_MV_KV_DIM);
    ws->mv_kv_meta = (uint8_t *)malloc(ws->mv_kv_meta_cap);
    ws->mv_kv_vec = (uint8_t *)malloc(ws->mv_kv_vec_cap);
    ws->mv_kv_keys = (double *)malloc((size_t)max_cands * (size_t)ZCVID_PIM_MV_KV_DIM * sizeof(double));
    ws->mv_kv_starts = (uint32_t *)malloc(((size_t)max_cands + 1U) * sizeof(uint32_t));
    ws->mv_kv_qtilde = (double *)malloc((size_t)ZCVID_PIM_MV_KV_DIM * sizeof(double));
    if (!ws->mv_kv_meta || !ws->mv_kv_vec || !ws->mv_kv_keys ||
        !ws->mv_kv_starts || !ws->mv_kv_qtilde) {
        free(ws->buddy_pool);
        free(ws->mv_kv_meta);
        free(ws->mv_kv_vec);
        free(ws->mv_kv_keys);
        free(ws->mv_kv_starts);
        free(ws->mv_kv_qtilde);
        memset(ws, 0, sizeof(*ws));
        return false;
    }

    ws->max_w = max_w;
    ws->max_h = max_h;
    ws->max_cands = max_cands;
    ws->buddy_pool_bytes = pool_bytes;
    ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);
    return true;
}

static inline void zcvid_pim_workspace_destroy(zcvid_pim_workspace_t *ws) {
    if (!ws) return;
    free(ws->buddy_pool);
    free(ws->mv_kv_meta);
    free(ws->mv_kv_vec);
    free(ws->mv_kv_keys);
    free(ws->mv_kv_starts);
    free(ws->mv_kv_qtilde);
    memset(ws, 0, sizeof(*ws));
}

static inline void zcvid_pim_workspace_reset_stats(zcvid_pim_workspace_t *ws) {
    if (!ws) return;
    ws->zero_mv_skips = 0ULL;
    ws->kv_cert_hits = 0ULL;
    ws->kv_recomputes = 0ULL;
    ws->mv_kv_ready = false;
}

static inline uint32_t zcvid_pim_sse0_32x32(const uint8_t *cur, const uint8_t *prev,
                                            int w, int x0, int y0) {
    uint32_t sse = 0U;
    for (int y = 0; y < 32; ++y) {
        const uint8_t *cp = cur + (size_t)(y0 + y) * (size_t)w + (size_t)x0;
        const uint8_t *pp = prev + (size_t)(y0 + y) * (size_t)w + (size_t)x0;
        if (memcmp(cp, pp, 32U) != 0) {
            return 1U; /* Exact non-zero fast exit */
        }
    }
    return sse;
}

static inline void zcvid_pim_build_qtilde_8x8(const uint8_t *img, int w, int cx, int cy,
                                            double out_qtilde[ZCVID_PIM_MV_KV_DIM]) {
    for (int y = 0; y < 8; ++y) {
        const uint8_t *rp = img + (size_t)(cy + y) * (size_t)w + (size_t)cx;
        for (int x = 0; x < 8; ++x) {
            out_qtilde[y * 8 + x] = (double)rp[x];
        }
    }
    out_qtilde[64] = 1.0;
}

static inline bool zcvid_pim_mv_kv_build_8x8(zcvid_pim_workspace_t *ws,
                                             const uint8_t *cur, const uint8_t *prev,
                                             int w, int h, int cx, int cy,
                                             const zcvid_pim_mv_t *cands, uint32_t num_cands,
                                             uint32_t *out_best_idx) {
    if (!ws || !cur || !prev || !cands || num_cands < 2U || num_cands > ws->max_cands) {
        return false;
    }
    ws->mv_kv_ready = false;
    zcvid_pim_build_qtilde_8x8(cur, w, cx, cy, ws->mv_kv_qtilde);

    uint32_t best_k = 0U;
    double best_score = -1e300;
    const double inv_sqrt_d = 1.0 / sqrt((double)ZCVID_PIM_MV_KV_DIM);

    for (uint32_t k = 0U; k < num_cands; ++k) {
        double *kd = ws->mv_kv_keys + (size_t)k * (size_t)ZCVID_PIM_MV_KV_DIM;
        double norm_sq = 0.0;
        double dot_q = 0.0;
        for (int y = 0; y < 8; ++y) {
            for (int x = 0; x < 8; ++x) {
                double p = (double)zcvid_pim_fetch_qpel_4tap(prev, w, h,
                                                             (cx + x) * 4 - cands[k].x,
                                                             (cy + y) * 4 - cands[k].y);
                int idx = y * 8 + x;
                kd[idx] = 2.0 * p;
                norm_sq += p * p;
                dot_q += ws->mv_kv_qtilde[idx] * kd[idx];
            }
        }
        kd[64] = -norm_sq;
        dot_q += ws->mv_kv_qtilde[64] * kd[64];
        double sc = dot_q * inv_sqrt_d;
        if (sc > best_score) {
            best_score = sc;
            best_k = k;
        }
        ws->mv_kv_starts[k] = k;
    }
    ws->mv_kv_starts[num_cands] = num_cands;

    bool use_avx2 = zcvid_cpu_has_avx2();
    bool ok = zc_kv_cache_build(&ws->mv_kv_cache,
                                ws->mv_kv_meta, ws->mv_kv_meta_cap,
                                ws->mv_kv_vec, ws->mv_kv_vec_cap,
                                ws->mv_kv_keys, ws->mv_kv_qtilde,
                                num_cands, ZCVID_PIM_MV_KV_DIM, 1U, num_cands,
                                ws->mv_kv_starts, NULL, use_avx2, NULL, NULL);
    if (!ok) return false;
    ws->mv_kv_num_cands = num_cands;
    ws->mv_kv_best_idx = best_k;
    ws->mv_kv_ready = true;
    if (out_best_idx) *out_best_idx = best_k;
    return true;
}

static inline bool zcvid_pim_mv_kv_certify_8x8(zcvid_pim_workspace_t *ws,
                                               const uint8_t *cur, int w, int cx, int cy,
                                               const double *delta_k_inf,
                                               const double *delta_k_frob,
                                               uint8_t *out_decisions,
                                               zc_kv_cert_result_t *out_res) {
    if (!ws || !ws->mv_kv_ready || !cur) return false;
    double q_new[ZCVID_PIM_MV_KV_DIM];
    zcvid_pim_build_qtilde_8x8(cur, w, cx, cy, q_new);
    bool use_avx2 = zcvid_cpu_has_avx2();
    zc_kv_cert_result_t res = zc_kv_certify_perturbation(&ws->mv_kv_cache, q_new,
                                                         delta_k_inf, delta_k_frob,
                                                         0.0, 0.0, use_avx2,
                                                         out_decisions, NULL, NULL);
    if (res.chamber_preserved) {
        ws->kv_cert_hits++;
    } else {
        ws->kv_recomputes++;
    }
    if (out_res) *out_res = res;
    return res.chamber_preserved;
}

static inline size_t zcvid_pim_encode_inter_mv_ws(zcvid_pim_mv_mode_t mv_mode,
                                           const uint8_t *cur, const uint8_t *prev,
                                           uint32_t w, uint32_t h, uint32_t qp,
                                           uint8_t *out_bs, size_t out_cap,
                                           uint8_t *out_mc_pred, uint8_t *out_rec,
                                           size_t *out_mv_bytes,
                                           zcvid_pim_workspace_t *ws) {
    if (!cur || !prev || !out_bs || out_cap < 32U ||
        w == 0U || h == 0U || w > 65535U || h > 65535U ||
        (w & 31U) != 0U || (h & 31U) != 0U ||
        qp > 51U || (unsigned)mv_mode > (unsigned)ZCVID_PIM_MV_WEIL16) {
        return 0U;
    }
    if (!ws || w > ws->max_w || h > ws->max_h || !ws->buddy_pool) {
        return zcvid_pim_encode_inter_mv(mv_mode, cur, prev, w, h, qp,
                                         out_bs, out_cap, out_mc_pred, out_rec, out_mv_bytes);
    }

    const int TX = (int)(w >> 5);
    const int TY = (int)(h >> 5);
    const size_t npix = (size_t)w * (size_t)h;

    ZcBuddyRef mc_ref = zc_buddy_null();
    ZcBuddyRef wt_ref = zc_buddy_null();
    ZcBuddyRef up_ref = zc_buddy_null();
    uint8_t *mc_pred = out_mc_pred;
    if (!mc_pred) {
        mc_ref = zc_buddy_alloc(&ws->buddy, (uint32_t)npix);
        if (zc_buddy_is_null(mc_ref)) {
            return zcvid_pim_encode_inter_mv(mv_mode, cur, prev, w, h, qp,
                                             out_bs, out_cap, out_mc_pred, out_rec, out_mv_bytes);
        }
        mc_pred = ws->buddy.buf + mc_ref.off;
    }

    zcvid_pim_weil_table_t *wt = NULL;
    if (mv_mode == ZCVID_PIM_MV_WEIL16) {
        wt_ref = zc_buddy_alloc(&ws->buddy, (uint32_t)sizeof(zcvid_pim_weil_table_t));
        if (zc_buddy_is_null(wt_ref)) {
            if (!zc_buddy_is_null(mc_ref)) zc_buddy_free(&ws->buddy, mc_ref);
            ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);
            return zcvid_pim_encode_inter_mv(mv_mode, cur, prev, w, h, qp,
                                             out_bs, out_cap, out_mc_pred, out_rec, out_mv_bytes);
        }
        wt = (zcvid_pim_weil_table_t *)(ws->buddy.buf + wt_ref.off);
        zcvid_pim_weil_table_init(wt);
    }

    up_ref = zc_buddy_alloc(&ws->buddy, w);
    if (!zc_buddy_is_null(up_ref)) {
        memset(ws->buddy.buf + up_ref.off, 0, w);
    }

    const double lambda = 0.85 * pow(2.0, ((double)qp - 12.0) / 3.0);

    zcrudp_rc_enc_t rc;
    zcrudp_rc_enc_init(&rc, out_bs + 16U, out_cap - 16U);
    zcvid_pim_mv_model_t mm;
    zcvid_pim_mv_model_init(&mm);

    zcvid_pim_mv_t prev_tile_mv = { 0, 0 };

    for (int ty = 0; ty < TY; ++ty) {
        for (int tx = 0; tx < TX; ++tx) {
            zcvid_pim_mv_t pool[8];
            int K = 1;
            zcvid_pim_mv_t tile_mv = { 0, 0 };

            /* Exact sse0 == 0U single-frame 32x32 zero-MV early skip */
            uint32_t sse0 = zcvid_pim_sse0_32x32(cur, prev, (int)w, tx * 32, ty * 32);
            if (sse0 == 0U) {
                ws->zero_mv_skips++;
                if (mv_mode == ZCVID_PIM_MV_TILE32) {
                    pool[0] = tile_mv;
                    zcvid_pim_enc_mv_comp(&rc, &mm, (int16_t)(tile_mv.x - prev_tile_mv.x));
                    zcvid_pim_enc_mv_comp(&rc, &mm, (int16_t)(tile_mv.y - prev_tile_mv.y));
                    zcvid_pim_part_blk_t b32 = { 0U, 0U, 4U, 4U, 0U };
                    zcvid_pim_render_mc_tile(prev, (int)w, (int)h, tx, ty, pool, &b32, 1, mc_pred);
                    prev_tile_mv = tile_mv;
                } else {
                    pool[0] = tile_mv;
                    for (int b = 0; b < 3; ++b) zcrudp_rc_enc_bit(&rc, &mm.k_bit[b], 0U);
                    zcvid_pim_enc_mv_comp(&rc, &mm, (int16_t)(0 - prev_tile_mv.x));
                    zcvid_pim_enc_mv_comp(&rc, &mm, (int16_t)(0 - prev_tile_mv.y));
                    prev_tile_mv = tile_mv;
                    zcrudp_rc_enc_bit(&rc, &mm.split_flag, 0U);
                    zcvid_pim_enc_idx(&rc, &mm, 0, 1);
                    zcvid_pim_part_blk_t b32 = { 0U, 0U, 4U, 4U, 0U };
                    zcvid_pim_render_mc_tile(prev, (int)w, (int)h, tx, ty, pool, &b32, 1, mc_pred);
                }
                if (rc.overflow) {
                    if (!zc_buddy_is_null(up_ref)) zc_buddy_free(&ws->buddy, up_ref);
                    if (!zc_buddy_is_null(wt_ref)) zc_buddy_free(&ws->buddy, wt_ref);
                    if (!zc_buddy_is_null(mc_ref)) zc_buddy_free(&ws->buddy, mc_ref);
                    ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);
                    return 0U;
                }
                continue;
            }

            if (mv_mode == ZCVID_PIM_MV_TILE32) {
                tile_mv = zcvid_pim_search_rect_qpel(cur, prev, (int)w, (int)h, tx * 32, ty * 32, 32, 32, 16);
                pool[0] = tile_mv;
                zcvid_pim_enc_mv_comp(&rc, &mm, (int16_t)(tile_mv.x - prev_tile_mv.x));
                zcvid_pim_enc_mv_comp(&rc, &mm, (int16_t)(tile_mv.y - prev_tile_mv.y));
                zcvid_pim_part_blk_t b32 = { 0U, 0U, 4U, 4U, 0U };
                zcvid_pim_render_mc_tile(prev, (int)w, (int)h, tx, ty, pool, &b32, 1, mc_pred);
                prev_tile_mv = tile_mv;
                continue;
            }

            zcvid_pim_build_tile_mv_pool(cur, prev, (int)w, (int)h, tx, ty, 16, pool, &K, &tile_mv);

            /* Integrate zc_kv_cache_t MV candidate certification on cell 0 (when K >= 2) */
            if (K >= 2) {
                uint32_t kv_best = 0U;
                if (zcvid_pim_mv_kv_build_8x8(ws, cur, prev, (int)w, (int)h,
                                              tx * 32, ty * 32, pool, (uint32_t)K, &kv_best)) {
                    uint8_t decs[ZCVID_PIM_MV_KV_MAX_CANDS];
                    double dk_zero[ZCVID_PIM_MV_KV_MAX_CANDS];
                    memset(dk_zero, 0, (size_t)K * sizeof(double));
                    zc_kv_cert_result_t cres;
                    if (zcvid_pim_mv_kv_certify_8x8(ws, cur, (int)w, tx * 32, ty * 32,
                                                    dk_zero, dk_zero, decs, &cres)) {
                        /* Baseline cell 0 certified INSIDE; other candidates certified SKIP_OUTSIDE */
                        (void)kv_best;
                    }
                }
            }

            uint32_t cell_sse[16][8];
            for (int cell = 0; cell < 16; ++cell) {
                int cx = tx * 32 + (cell & 3) * 8;
                int cy = ty * 32 + (cell >> 2) * 8;
                for (int k = 0; k < K; ++k) {
                    cell_sse[cell][k] = zcvid_pim_sse_rect_qpel(cur, prev, (int)w, (int)h,
                                                                  cx, cy, 8, 8, pool[k].x, pool[k].y);
                }
            }

            zcvid_pim_part_blk_t blks[16];
            int nblks = 0;
            if (mv_mode == ZCVID_PIM_MV_QUADTREE) {
                zcvid_pim_solve_tile_quadtree(cell_sse, K, pool, tile_mv, lambda, blks, &nblks);
            } else {
                zcvid_pim_solve_tile_weil16(wt, cell_sse, K, pool, tile_mv, lambda, blks, &nblks);
            }

            zcvid_pim_mv_t used_pool[8];
            int used_K = 0;
            for (int bi = 0; bi < nblks; ++bi) {
                zcvid_pim_mv_t mv = pool[blks[bi].mv_idx];
                int found = -1;
                for (int u = 0; u < used_K; ++u) {
                    if (used_pool[u].x == mv.x && used_pool[u].y == mv.y) { found = u; break; }
                }
                if (found < 0) {
                    found = used_K;
                    used_pool[used_K++] = mv;
                }
                blks[bi].mv_idx = (uint8_t)found;
            }

            uint32_t km1 = (uint32_t)(used_K - 1);
            for (int b = 0; b < 3; ++b) zcrudp_rc_enc_bit(&rc, &mm.k_bit[b], (km1 >> b) & 1U);
            zcvid_pim_mv_t pred_mv = prev_tile_mv;
            for (int u = 0; u < used_K; ++u) {
                zcvid_pim_enc_mv_comp(&rc, &mm, (int16_t)(used_pool[u].x - pred_mv.x));
                zcvid_pim_enc_mv_comp(&rc, &mm, (int16_t)(used_pool[u].y - pred_mv.y));
                pred_mv = used_pool[u];
            }
            prev_tile_mv = used_pool[0];

            if (nblks == 1 && blks[0].wcells == 4U && blks[0].hcells == 4U) {
                zcrudp_rc_enc_bit(&rc, &mm.split_flag, 0U);
                zcvid_pim_enc_idx(&rc, &mm, (int)blks[0].mv_idx, used_K);
            } else {
                zcrudp_rc_enc_bit(&rc, &mm.split_flag, 1U);
                if (mv_mode == ZCVID_PIM_MV_QUADTREE) {
                    int idx = 0;
                    for (int q = 0; q < 4; ++q) {
                        bool is16 = (blks[idx].wcells == 2U);
                        zcrudp_rc_enc_bit(&rc, &mm.split_flag, is16 ? 0U : 1U);
                        if (is16) {
                            zcvid_pim_enc_idx(&rc, &mm, (int)blks[idx].mv_idx, used_K);
                            idx++;
                        } else {
                            for (int s = 0; s < 4; ++s) {
                                zcvid_pim_enc_idx(&rc, &mm, (int)blks[idx].mv_idx, used_K);
                                idx++;
                            }
                        }
                    }
                } else {
                    for (int bi = 0; bi < nblks; ++bi) {
                        uint32_t sh = ((uint32_t)(blks[bi].wcells - 1U) << 1) | (uint32_t)(blks[bi].hcells - 1U);
                        zcrudp_rc_enc_bit(&rc, &mm.shape_bit[0], sh & 1U);
                        zcrudp_rc_enc_bit(&rc, &mm.shape_bit[1], (sh >> 1) & 1U);
                        zcvid_pim_enc_idx(&rc, &mm, (int)blks[bi].mv_idx, used_K);
                    }
                }
            }
            zcvid_pim_render_mc_tile(prev, (int)w, (int)h, tx, ty, used_pool, blks, nblks, mc_pred);
            if (rc.overflow) {
                if (!zc_buddy_is_null(up_ref)) zc_buddy_free(&ws->buddy, up_ref);
                if (!zc_buddy_is_null(wt_ref)) zc_buddy_free(&ws->buddy, wt_ref);
                if (!zc_buddy_is_null(mc_ref)) zc_buddy_free(&ws->buddy, mc_ref);
                ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);
                return 0U;
            }
        }
    }

    size_t mv_bytes = zcrudp_rc_enc_finish(&rc);
    if (rc.overflow || 16U + mv_bytes + 16U > out_cap) {
        if (!zc_buddy_is_null(up_ref)) zc_buddy_free(&ws->buddy, up_ref);
        if (!zc_buddy_is_null(wt_ref)) zc_buddy_free(&ws->buddy, wt_ref);
        if (!zc_buddy_is_null(mc_ref)) zc_buddy_free(&ws->buddy, mc_ref);
        ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);
        return 0U;
    }
    if (mv_bytes == 0U) { out_bs[16] = 0U; mv_bytes = 1U; }

    size_t res_bytes = zcvid_lh_encode_frame(ZCVID_LH_HYBRID_ESR, cur, mc_pred, w, h, qp, true,
                                             out_bs + 16U + mv_bytes, out_cap - 16U - mv_bytes,
                                             out_rec, NULL);
    if (!zc_buddy_is_null(up_ref)) zc_buddy_free(&ws->buddy, up_ref);
    if (!zc_buddy_is_null(wt_ref)) zc_buddy_free(&ws->buddy, wt_ref);
    if (!zc_buddy_is_null(mc_ref)) zc_buddy_free(&ws->buddy, mc_ref);
    ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);
    if (res_bytes == 0U) return 0U;

    out_bs[0] = 'Z'; out_bs[1] = 'C'; out_bs[2] = 'M'; out_bs[3] = 'V';
    out_bs[4] = (uint8_t)(w & 0xFFU); out_bs[5] = (uint8_t)(w >> 8);
    out_bs[6] = (uint8_t)(h & 0xFFU); out_bs[7] = (uint8_t)(h >> 8);
    out_bs[8] = (uint8_t)qp;
    out_bs[9] = (uint8_t)mv_mode;
    out_bs[10] = 0U;
    out_bs[11] = 0U;
    out_bs[12] = (uint8_t)(mv_bytes & 0xFFU);
    out_bs[13] = (uint8_t)((mv_bytes >> 8) & 0xFFU);
    out_bs[14] = (uint8_t)((mv_bytes >> 16) & 0xFFU);
    out_bs[15] = (uint8_t)((mv_bytes >> 24) & 0xFFU);
    if (out_mv_bytes) *out_mv_bytes = mv_bytes;
    return 16U + mv_bytes + res_bytes;
}

static inline int zcvid_pim_decode_inter_mv(const uint8_t *bs, size_t len, const uint8_t *prev,
                                     uint32_t w, uint32_t h, uint8_t *out_dec) {
    if (!bs || !prev || !out_dec ||
        w == 0U || h == 0U || (w & 31U) != 0U || (h & 31U) != 0U) return -1;
    if (zcvid_zcv_validate_zcmv(bs, len, w, h) != ZCVID_ZCV_OK) return -1;
    uint32_t qp = (uint32_t)bs[8];
    uint32_t mv_mode = (uint32_t)bs[9];
    uint32_t mv_bytes = (uint32_t)bs[12] | ((uint32_t)bs[13] << 8)
                      | ((uint32_t)bs[14] << 16) | ((uint32_t)bs[15] << 24);
    (void)qp;

    const int TX = (int)(w >> 5);
    const int TY = (int)(h >> 5);
    const size_t npix = (size_t)w * (size_t)h;
    uint8_t *mc_pred = (uint8_t *)malloc(npix);
    if (!mc_pred) return -1;

    zcrudp_rc_dec_t dc;
    zcrudp_rc_dec_init(&dc, bs + 16U, (size_t)mv_bytes);
    zcvid_pim_mv_model_t mm;
    zcvid_pim_mv_model_init(&mm);

    zcvid_pim_mv_t prev_tile_mv = { 0, 0 };

    for (int ty = 0; ty < TY; ++ty) {
        for (int tx = 0; tx < TX; ++tx) {
            zcvid_pim_mv_t pool[8];
            if (mv_mode == (uint32_t)ZCVID_PIM_MV_TILE32) {
                int16_t dx = 0, dy = 0;
                if (!zcvid_pim_dec_mv_comp(&dc, &mm, &dx) || !zcvid_pim_dec_mv_comp(&dc, &mm, &dy)) {
                    free(mc_pred); return -1;
                }
                pool[0] = (zcvid_pim_mv_t){ (int16_t)(prev_tile_mv.x + dx), (int16_t)(prev_tile_mv.y + dy) };
                zcvid_pim_part_blk_t b32 = { 0U, 0U, 4U, 4U, 0U };
                zcvid_pim_render_mc_tile(prev, (int)w, (int)h, tx, ty, pool, &b32, 1, mc_pred);
                prev_tile_mv = pool[0];
                continue;
            }

            uint32_t km1 = 0U;
            for (int b = 0; b < 3; ++b) km1 |= (zcrudp_rc_dec_bit(&dc, &mm.k_bit[b]) << b);
            int K = (int)(km1 + 1U);
            if (K < 1 || K > 8) { free(mc_pred); return -1; }

            zcvid_pim_mv_t pred_mv = prev_tile_mv;
            for (int u = 0; u < K; ++u) {
                int16_t dx = 0, dy = 0;
                if (!zcvid_pim_dec_mv_comp(&dc, &mm, &dx) || !zcvid_pim_dec_mv_comp(&dc, &mm, &dy)) {
                    free(mc_pred); return -1;
                }
                pool[u] = (zcvid_pim_mv_t){ (int16_t)(pred_mv.x + dx), (int16_t)(pred_mv.y + dy) };
                pred_mv = pool[u];
            }
            prev_tile_mv = pool[0];

            zcvid_pim_part_blk_t blks[16];
            int nblks = 0;
            uint32_t split32 = zcrudp_rc_dec_bit(&dc, &mm.split_flag);
            if (!split32) {
                uint8_t idx = zcvid_pim_dec_idx(&dc, &mm, K);
                if (idx >= K) { free(mc_pred); return -1; }
                blks[0] = (zcvid_pim_part_blk_t){ 0U, 0U, 4U, 4U, idx };
                nblks = 1;
            } else if (mv_mode == (uint32_t)ZCVID_PIM_MV_QUADTREE) {
                for (int q = 0; q < 4; ++q) {
                    int qc = (q & 1) * 2, qr = (q >> 1) * 2;
                    uint32_t s16 = zcrudp_rc_dec_bit(&dc, &mm.split_flag);
                    if (!s16) {
                        uint8_t idx = zcvid_pim_dec_idx(&dc, &mm, K);
                        if (idx >= K) { free(mc_pred); return -1; }
                        blks[nblks++] = (zcvid_pim_part_blk_t){ (uint8_t)qc, (uint8_t)qr, 2U, 2U, idx };
                    } else {
                        for (int s = 0; s < 4; ++s) {
                            int sc = qc + (s & 1), sr = qr + (s >> 1);
                            uint8_t idx = zcvid_pim_dec_idx(&dc, &mm, K);
                            if (idx >= K) { free(mc_pred); return -1; }
                            blks[nblks++] = (zcvid_pim_part_blk_t){ (uint8_t)sc, (uint8_t)sr, 1U, 1U, idx };
                        }
                    }
                }
            } else {
                uint16_t cov = 0U;
                while (cov != 0xFFFFU) {
                    if (nblks >= 16) { free(mc_pred); return -1; }
                    int c = 0, r = 0;
                    bool found = false;
                    for (c = 0; c < 4 && !found; ++c) {
                        for (r = 0; r < 4; ++r) {
                            if (!(cov & (1U << (r * 4 + c)))) { found = true; break; }
                        }
                        if (found) break;
                    }
                    uint32_t sh0 = zcrudp_rc_dec_bit(&dc, &mm.shape_bit[0]);
                    uint32_t sh1 = zcrudp_rc_dec_bit(&dc, &mm.shape_bit[1]);
                    uint32_t sh = sh0 | (sh1 << 1);
                    uint8_t idx = zcvid_pim_dec_idx(&dc, &mm, K);
                    if (idx >= K) { free(mc_pred); return -1; }
                    int wc = (sh >= 2U) ? 2 : 1;
                    int hc = (sh & 1U)  ? 2 : 1;
                    if (c + wc > 4 || r + hc > 4) { free(mc_pred); return -1; }
                    uint16_t rmask = 0U;
                    for (int dc0 = 0; dc0 < wc; ++dc0)
                        for (int dr0 = 0; dr0 < hc; ++dr0)
                            rmask |= (uint16_t)(1U << ((r + dr0) * 4 + (c + dc0)));
                    if ((cov & rmask) != 0U) { free(mc_pred); return -1; }
                    cov |= rmask;
                    blks[nblks++] = (zcvid_pim_part_blk_t){ (uint8_t)c, (uint8_t)r, (uint8_t)wc, (uint8_t)hc, idx };
                }
            }
            zcvid_pim_render_mc_tile(prev, (int)w, (int)h, tx, ty, pool, blks, nblks, mc_pred);
        }
    }

    int drc = zcvid_lh_decode_frame(bs + 16U + mv_bytes, len - 16U - mv_bytes,
                                    mc_pred, w, h, out_dec);
    free(mc_pred);
    return drc;
}

static inline size_t zcvid_pim_encode_intra_rb_ws(const uint8_t *src, uint32_t w, uint32_t h, uint32_t qp,
                                                  uint8_t *out_bs, size_t out_cap,
                                                  uint8_t *out_rec, uint32_t *out_harm_used,
                                                  zcvid_pim_workspace_t *ws) {
    if (!src || !out_bs || out_cap < 16U ||
        w == 0U || h == 0U || w > 65535U || h > 65535U ||
        (w & 7U) != 0U || (h & 7U) != 0U || qp > 51U) return 0U;
    if (!ws || w > ws->max_w || h > ws->max_h || !ws->buddy_pool) {
        return zcvid_pim_encode_intra_rb(src, w, h, qp, out_bs, out_cap, out_rec, out_harm_used);
    }

    const size_t npix = (size_t)w * (size_t)h;
    const uint32_t sbw = w >> 3;
    const uint32_t sbh = h >> 3;
    const size_t nz_bytes = (size_t)sbw * (size_t)sbh;

    ZcBuddyRef rec_ref = zc_buddy_null();
    ZcBuddyRef nz_ref = zc_buddy_null();
    uint8_t *rec_buf = out_rec;
    if (!rec_buf) {
        rec_ref = zc_buddy_alloc(&ws->buddy, (uint32_t)npix);
        if (zc_buddy_is_null(rec_ref)) {
            return zcvid_pim_encode_intra_rb(src, w, h, qp, out_bs, out_cap, out_rec, out_harm_used);
        }
        rec_buf = ws->buddy.buf + rec_ref.off;
    }
    nz_ref = zc_buddy_alloc(&ws->buddy, (uint32_t)nz_bytes);
    if (zc_buddy_is_null(nz_ref)) {
        if (!zc_buddy_is_null(rec_ref)) zc_buddy_free(&ws->buddy, rec_ref);
        ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);
        return zcvid_pim_encode_intra_rb(src, w, h, qp, out_bs, out_cap, out_rec, out_harm_used);
    }
    uint8_t *nz_grid = ws->buddy.buf + nz_ref.off;
    memset(nz_grid, 0, nz_bytes);

    out_bs[0] = 'Z'; out_bs[1] = 'C'; out_bs[2] = 'R'; out_bs[3] = 'B';
    out_bs[4] = (uint8_t)(w & 0xFFU); out_bs[5] = (uint8_t)(w >> 8);
    out_bs[6] = (uint8_t)(h & 0xFFU); out_bs[7] = (uint8_t)(h >> 8);
    out_bs[8] = (uint8_t)qp;
    out_bs[9] = 1U;
    out_bs[10] = 0U;
    out_bs[11] = 0U;

    zcvid_lh_step_lut_t step_lut;
    zcvid_lh_step_lut_init(&step_lut, qp);
    const double lambda = 0.85 * pow(2.0, ((double)qp - 12.0) / 3.0);
    const uint64_t lambda_q8 = (uint64_t)llround(lambda * 256.0);

    zcrudp_rc_enc_t rc;
    zcrudp_rc_enc_init(&rc, out_bs + 12U, out_cap - 12U);
    zcvid_pim_intra_model_t pm;
    zcvid_pim_intra_model_init(&pm);

    uint32_t harm_used = 0U;
    uint8_t flat_blk[64];
    memset(flat_blk, 128, sizeof(flat_blk));

    for (uint32_t sby = 0U; sby < sbh; ++sby) {
        for (uint32_t sbx = (sby & 1U); sbx < sbw; sbx += 2U) {
            uint32_t bx = sbx * 8U, by = sby * 8U;
            uint32_t left_nz = (sbx >= 2U) ? nz_grid[sby * sbw + sbx - 2U] : 0U;
            uint32_t up_nz   = (sby > 0U && sbx + 1U < sbw) ? nz_grid[(sby - 1U) * sbw + sbx + 1U] : 0U;
            uint32_t skip_ctx = left_nz + (up_nz << 1);
            zcvid_pim_sb_cand_t c;
            zcvid_pim_eval_sb_esr(&pm.lh, &step_lut, lambda_q8, src, flat_blk, w, bx, by, skip_ctx, &c);
            nz_grid[sby * sbw + sbx] = zcvid_pim_emit_sb_esr(&rc, &pm.lh, &c, flat_blk, w, bx, by, skip_ctx, rec_buf);
            if (rc.overflow) {
                zc_buddy_free(&ws->buddy, nz_ref);
                if (!zc_buddy_is_null(rec_ref)) zc_buddy_free(&ws->buddy, rec_ref);
                ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);
                return 0U;
            }
        }
    }

    for (uint32_t sby = 0U; sby < sbh; ++sby) {
        for (uint32_t sbx = ((sby ^ 1U) & 1U); sbx < sbw; sbx += 2U) {
            uint32_t bx = sbx * 8U, by = sby * 8U;
            uint32_t left_nz = (sbx > 0U) ? nz_grid[sby * sbw + sbx - 1U] : 0U;
            uint32_t up_nz   = (sby > 0U) ? nz_grid[(sby - 1U) * sbw + sbx] : 0U;
            uint32_t skip_ctx = left_nz + (up_nz << 1);

            uint8_t harm_blk[64];
            zcvid_pim_pred_4dir_harmonic_edge(rec_buf, w, h, bx, by, harm_blk);

            zcvid_pim_sb_cand_t c_harm, c_flat;
            zcvid_pim_eval_sb_esr(&pm.lh, &step_lut, lambda_q8, src, harm_blk, w, bx, by, skip_ctx, &c_harm);
            zcvid_pim_eval_sb_esr(&pm.lh, &step_lut, lambda_q8, src, flat_blk, w, bx, by, skip_ctx, &c_flat);

            uint64_t j_harm = c_harm.best_j + lambda_q8 * (uint64_t)zcvid_lh_cost_q8(&pm.harm_flag, 1U);
            uint64_t j_flat = c_flat.best_j + lambda_q8 * (uint64_t)zcvid_lh_cost_q8(&pm.harm_flag, 0U);
            uint32_t use_harm = (j_harm <= j_flat) ? 1U : 0U;

            zcrudp_rc_enc_bit(&rc, &pm.harm_flag, use_harm);
            if (use_harm) {
                harm_used++;
                nz_grid[sby * sbw + sbx] = zcvid_pim_emit_sb_esr(&rc, &pm.lh, &c_harm, harm_blk, w, bx, by, skip_ctx, rec_buf);
            } else {
                nz_grid[sby * sbw + sbx] = zcvid_pim_emit_sb_esr(&rc, &pm.lh, &c_flat, flat_blk, w, bx, by, skip_ctx, rec_buf);
            }
            if (rc.overflow) {
                zc_buddy_free(&ws->buddy, nz_ref);
                if (!zc_buddy_is_null(rec_ref)) zc_buddy_free(&ws->buddy, rec_ref);
                ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);
                return 0U;
            }
        }
    }

    if (out_harm_used) *out_harm_used = harm_used;
    zc_buddy_free(&ws->buddy, nz_ref);
    if (!zc_buddy_is_null(rec_ref)) zc_buddy_free(&ws->buddy, rec_ref);
    ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);

    size_t body = zcrudp_rc_enc_finish(&rc);
    if (rc.overflow) return 0U;
    if (body == 0U) {
        if (out_cap < 13U) return 0U;
        out_bs[12] = 0U;
        body = 1U;
    }
    return 12U + body;
}

static inline int zcvid_pim_decode_intra_rb_ws(const uint8_t *bs, size_t len,
                                               uint32_t w, uint32_t h, uint8_t *out_dec,
                                               zcvid_pim_workspace_t *ws) {
    if (!bs || !out_dec ||
        w == 0U || h == 0U || (w & 7U) != 0U || (h & 7U) != 0U) return -1;
    if (!ws || w > ws->max_w || h > ws->max_h || !ws->buddy_pool) {
        return zcvid_pim_decode_intra_rb(bs, len, w, h, out_dec);
    }
    if (zcvid_zcv_validate_zcrb(bs, len, w, h) != ZCVID_ZCV_OK) return -1;
    uint32_t qp = (uint32_t)bs[8];
    (void)qp;

    const uint32_t sbw = w >> 3;
    const uint32_t sbh = h >> 3;
    const size_t nz_bytes = (size_t)sbw * (size_t)sbh;
    ZcBuddyRef nz_ref = zc_buddy_alloc(&ws->buddy, (uint32_t)nz_bytes);
    if (zc_buddy_is_null(nz_ref)) {
        return zcvid_pim_decode_intra_rb(bs, len, w, h, out_dec);
    }
    uint8_t *nz_grid = ws->buddy.buf + nz_ref.off;
    memset(nz_grid, 0, nz_bytes);

    zcvid_lh_step_lut_t step_lut;
    zcvid_lh_step_lut_init(&step_lut, qp);

    zcrudp_rc_dec_t dc;
    zcrudp_rc_dec_init(&dc, bs + 12U, len - 12U);
    zcvid_pim_intra_model_t pm;
    zcvid_pim_intra_model_init(&pm);

    uint8_t flat_blk[64];
    memset(flat_blk, 128, sizeof(flat_blk));

    for (uint32_t sby = 0U; sby < sbh; ++sby) {
        for (uint32_t sbx = (sby & 1U); sbx < sbw; sbx += 2U) {
            uint32_t bx = sbx * 8U, by = sby * 8U;
            uint32_t left_nz = (sbx >= 2U) ? nz_grid[sby * sbw + sbx - 2U] : 0U;
            uint32_t up_nz   = (sby > 0U && sbx + 1U < sbw) ? nz_grid[(sby - 1U) * sbw + sbx + 1U] : 0U;
            uint32_t skip_ctx = left_nz + (up_nz << 1);
            if (zcvid_pim_decode_sb_esr(&dc, &pm.lh, &step_lut, flat_blk, w, bx, by, skip_ctx,
                                        out_dec, &nz_grid[sby * sbw + sbx]) != 0) {
                zc_buddy_free(&ws->buddy, nz_ref);
                ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);
                return -1;
            }
        }
    }

    for (uint32_t sby = 0U; sby < sbh; ++sby) {
        for (uint32_t sbx = ((sby ^ 1U) & 1U); sbx < sbw; sbx += 2U) {
            uint32_t bx = sbx * 8U, by = sby * 8U;
            uint32_t left_nz = (sbx > 0U) ? nz_grid[sby * sbw + sbx - 1U] : 0U;
            uint32_t up_nz   = (sby > 0U) ? nz_grid[(sby - 1U) * sbw + sbx] : 0U;
            uint32_t skip_ctx = left_nz + (up_nz << 1);
            uint32_t use_harm = zcrudp_rc_dec_bit(&dc, &pm.harm_flag);
            uint8_t harm_blk[64];
            const uint8_t *pblk = flat_blk;
            if (use_harm) {
                zcvid_pim_pred_4dir_harmonic_edge(out_dec, w, h, bx, by, harm_blk);
                pblk = harm_blk;
            }
            if (zcvid_pim_decode_sb_esr(&dc, &pm.lh, &step_lut, pblk, w, bx, by, skip_ctx,
                                        out_dec, &nz_grid[sby * sbw + sbx]) != 0) {
                zc_buddy_free(&ws->buddy, nz_ref);
                ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);
                return -1;
            }
        }
    }

    zc_buddy_free(&ws->buddy, nz_ref);
    ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);
    return 0;
}

static inline int zcvid_pim_decode_inter_mv_ws(const uint8_t *bs, size_t len,
                                               const uint8_t *prev,
                                               uint32_t w, uint32_t h, uint8_t *out_dec,
                                               zcvid_pim_workspace_t *ws) {
    if (!bs || !prev || !out_dec ||
        w == 0U || h == 0U || (w & 31U) != 0U || (h & 31U) != 0U) return -1;
    if (!ws || w > ws->max_w || h > ws->max_h || !ws->buddy_pool) {
        return zcvid_pim_decode_inter_mv(bs, len, prev, w, h, out_dec);
    }
    if (zcvid_zcv_validate_zcmv(bs, len, w, h) != ZCVID_ZCV_OK) return -1;
    uint32_t qp = (uint32_t)bs[8];
    uint32_t mv_mode = (uint32_t)bs[9];
    uint32_t mv_bytes = (uint32_t)bs[12] | ((uint32_t)bs[13] << 8)
                      | ((uint32_t)bs[14] << 16) | ((uint32_t)bs[15] << 24);
    (void)qp;

    const int TX = (int)(w >> 5);
    const int TY = (int)(h >> 5);
    const size_t npix = (size_t)w * (size_t)h;
    ZcBuddyRef mc_ref = zc_buddy_alloc(&ws->buddy, (uint32_t)npix);
    if (zc_buddy_is_null(mc_ref)) {
        return zcvid_pim_decode_inter_mv(bs, len, prev, w, h, out_dec);
    }
    uint8_t *mc_pred = ws->buddy.buf + mc_ref.off;

    zcrudp_rc_dec_t dc;
    zcrudp_rc_dec_init(&dc, bs + 16U, (size_t)mv_bytes);
    zcvid_pim_mv_model_t mm;
    zcvid_pim_mv_model_init(&mm);

    zcvid_pim_mv_t prev_tile_mv = { 0, 0 };

    for (int ty = 0; ty < TY; ++ty) {
        for (int tx = 0; tx < TX; ++tx) {
            zcvid_pim_mv_t pool[8];
            if (mv_mode == (uint32_t)ZCVID_PIM_MV_TILE32) {
                int16_t dx = 0, dy = 0;
                if (!zcvid_pim_dec_mv_comp(&dc, &mm, &dx) || !zcvid_pim_dec_mv_comp(&dc, &mm, &dy)) {
                    zc_buddy_free(&ws->buddy, mc_ref);
                    ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);
                    return -1;
                }
                pool[0] = (zcvid_pim_mv_t){ (int16_t)(prev_tile_mv.x + dx), (int16_t)(prev_tile_mv.y + dy) };
                zcvid_pim_part_blk_t b32 = { 0U, 0U, 4U, 4U, 0U };
                zcvid_pim_render_mc_tile(prev, (int)w, (int)h, tx, ty, pool, &b32, 1, mc_pred);
                prev_tile_mv = pool[0];
                continue;
            }
            uint32_t km1 = 0U;
            for (int b = 0; b < 3; ++b) km1 |= (zcrudp_rc_dec_bit(&dc, &mm.k_bit[b]) << b);
            int K = (int)(km1 + 1U);
            if (K < 1 || K > 8) {
                zc_buddy_free(&ws->buddy, mc_ref);
                ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);
                return -1;
            }
            zcvid_pim_mv_t pred_mv = prev_tile_mv;
            for (int u = 0; u < K; ++u) {
                int16_t dx = 0, dy = 0;
                if (!zcvid_pim_dec_mv_comp(&dc, &mm, &dx) || !zcvid_pim_dec_mv_comp(&dc, &mm, &dy)) {
                    zc_buddy_free(&ws->buddy, mc_ref);
                    ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);
                    return -1;
                }
                pool[u] = (zcvid_pim_mv_t){ (int16_t)(pred_mv.x + dx), (int16_t)(pred_mv.y + dy) };
                pred_mv = pool[u];
            }
            prev_tile_mv = pool[0];

            zcvid_pim_part_blk_t blks[16];
            int nblks = 0;
            uint32_t split32 = zcrudp_rc_dec_bit(&dc, &mm.split_flag);
            if (!split32) {
                uint8_t idx = zcvid_pim_dec_idx(&dc, &mm, K);
                if (idx >= K) {
                    zc_buddy_free(&ws->buddy, mc_ref);
                    ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);
                    return -1;
                }
                blks[0] = (zcvid_pim_part_blk_t){ 0U, 0U, 4U, 4U, idx };
                nblks = 1;
            } else if (mv_mode == (uint32_t)ZCVID_PIM_MV_QUADTREE) {
                for (int q = 0; q < 4; ++q) {
                    int qc = (q & 1) * 2, qr = (q >> 1) * 2;
                    uint32_t s16 = zcrudp_rc_dec_bit(&dc, &mm.split_flag);
                    if (!s16) {
                        uint8_t idx = zcvid_pim_dec_idx(&dc, &mm, K);
                        if (idx >= K) {
                            zc_buddy_free(&ws->buddy, mc_ref);
                            ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);
                            return -1;
                        }
                        blks[nblks++] = (zcvid_pim_part_blk_t){ (uint8_t)qc, (uint8_t)qr, 2U, 2U, idx };
                    } else {
                        for (int s = 0; s < 4; ++s) {
                            int sc = qc + (s & 1), sr = qr + (s >> 1);
                            uint8_t idx = zcvid_pim_dec_idx(&dc, &mm, K);
                            if (idx >= K) {
                                zc_buddy_free(&ws->buddy, mc_ref);
                                ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);
                                return -1;
                            }
                            blks[nblks++] = (zcvid_pim_part_blk_t){ (uint8_t)sc, (uint8_t)sr, 1U, 1U, idx };
                        }
                    }
                }
            } else {
                uint16_t cov = 0U;
                while (cov != 0xFFFFU) {
                    if (nblks >= 16) {
                        zc_buddy_free(&ws->buddy, mc_ref);
                        ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);
                        return -1;
                    }
                    int c = 0, r = 0;
                    bool found = false;
                    for (c = 0; c < 4 && !found; ++c) {
                        for (r = 0; r < 4; ++r) {
                            if (!(cov & (1U << (r * 4 + c)))) { found = true; break; }
                        }
                        if (found) break;
                    }
                    uint32_t sh0 = zcrudp_rc_dec_bit(&dc, &mm.shape_bit[0]);
                    uint32_t sh1 = zcrudp_rc_dec_bit(&dc, &mm.shape_bit[1]);
                    uint32_t sh = sh0 | (sh1 << 1);
                    uint8_t idx = zcvid_pim_dec_idx(&dc, &mm, (int)K);
                    if (idx >= K) {
                        zc_buddy_free(&ws->buddy, mc_ref);
                        ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);
                        return -1;
                    }
                    int wc = (sh >= 2U) ? 2 : 1;
                    int hc = (sh & 1U)  ? 2 : 1;
                    if (c + wc > 4 || r + hc > 4) {
                        zc_buddy_free(&ws->buddy, mc_ref);
                        ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);
                        return -1;
                    }
                    uint16_t rmask = 0U;
                    for (int dc0 = 0; dc0 < wc; ++dc0)
                        for (int dr0 = 0; dr0 < hc; ++dr0)
                            rmask |= (uint16_t)(1U << ((r + dr0) * 4 + (c + dc0)));
                    if ((cov & rmask) != 0U) {
                        zc_buddy_free(&ws->buddy, mc_ref);
                        ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);
                        return -1;
                    }
                    cov |= rmask;
                    blks[nblks++] = (zcvid_pim_part_blk_t){ (uint8_t)c, (uint8_t)r, (uint8_t)wc, (uint8_t)hc, idx };
                }
            }
            zcvid_pim_render_mc_tile(prev, (int)w, (int)h, tx, ty, pool, blks, nblks, mc_pred);
        }
    }

    int drc = zcvid_lh_decode_frame(bs + 16U + mv_bytes, len - 16U - mv_bytes,
                                    mc_pred, w, h, out_dec);
    zc_buddy_free(&ws->buddy, mc_ref);
    ws->buddy_coalesced_ok = zc_buddy_verify_fully_coalesced(&ws->buddy);
    return drc;
}

#ifdef __cplusplus
}
#endif

#endif /* ZCVID_PARALLEL_INTRA_MV_H */
