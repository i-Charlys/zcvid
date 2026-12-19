/**
 * @file zcvid_paradigm_rdo.h
 * @brief Unified zero-float, zero-malloc bit-exact RDO selector across the
 *        4 zcvid paradigms:
 *          - Mode 1: ZCVID_PRDO_CVM      (Causal Operator Bytecode VM)
 *          - Mode 2: ZCVID_PRDO_STG      (Streaming 2D+t Hierarchical Grammar)
 *          - Mode 3: ZCVID_PRDO_RIV_EC   (Rateless Interval-Shrinking EC)
 *          - Mode 4: ZCVID_PRDO_OT_CVM   (1D Integer OT Intensity Warp + CVM residual)
 *
 * For each frame transition prev -> curr, encodes candidates (within the caller's
 * scratch buffers), picks the strictly smallest bit-exact bitstream, and wraps it
 * with a 1-byte mode tag so decoding is single-dispatch, deterministic, and
 * guaranteed bit-exact (memcmp(curr, decoded) == 0).
 */

#ifndef ZCVID_PARADIGM_RDO_H
#define ZCVID_PARADIGM_RDO_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "zcvid_causal_vm.h"
#include "zcvid_ot_warp.h"
#include "zcvid_rateless_iv.h"
#include "zcvid_st_grammar.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    ZCVID_PRDO_CVM    = 1,
    ZCVID_PRDO_STG    = 2,
    ZCVID_PRDO_RIV_EC = 3,
    ZCVID_PRDO_OT_CVM = 4
} zcvid_prdo_mode_t;

typedef enum {
    ZCVID_PRDO_OK           = 0,
    ZCVID_PRDO_ERR_PARAM    = -1,
    ZCVID_PRDO_ERR_OVERFLOW = -2,
    ZCVID_PRDO_ERR_BAD_MODE = -3,
    ZCVID_PRDO_ERR_DECODE   = -4
} zcvid_prdo_status_t;

typedef struct {
    /* Caller-provided scratch buffers (zero dynamic allocation inside codec) */
    uint8_t  *state_scratch;  /* w * h bytes */
    uint8_t  *ot_warped;      /* w * h bytes */
    uint8_t  *cand_buf;       /* >= w * h * 2 + 4096 bytes */
    size_t    cand_cap;

    /* Optional scratch for Rateless IV EC intra fallback (may be NULL to skip) */
    int32_t  *riv_coeffs;     /* w * h int32_t */
    int32_t  *riv_lo;         /* w * h int32_t */
    int32_t  *riv_hi;         /* w * h int32_t */
    uint32_t *riv_order;      /* w * h uint32_t */
    int32_t  *riv_tmp;        /* max(w, h) int32_t */

    /* Grammar state & frame store */
    zcvid_stg_dict_t *stg_dict;
    uint8_t          *stg_frame_store;
    uint32_t          stg_max_frames;
} zcvid_prdo_ctx_t;

typedef struct {
    zcvid_prdo_mode_t chosen_mode;
    size_t            chosen_bytes;
    size_t            cvm_bytes;
    size_t            stg_bytes;
    size_t            ot_cvm_bytes;
    size_t            riv_bytes;
} zcvid_prdo_decision_t;

/**
 * Encode `curr` (optionally relative to `prev` if non-NULL) using the smallest
 * bit-exact paradigm. Emits [1-byte mode tag][payload] into `out[0..out_cap)`.
 */
static inline int zcvid_prdo_encode_frame(zcvid_prdo_ctx_t *ctx,
                                          const uint8_t *prev,
                                          const uint8_t *curr,
                                          uint32_t w, uint32_t h,
                                          const zcvid_cvm_hints_t *cvm_hints,
                                          int try_riv_ec,
                                          int try_ot_cvm,
                                          uint8_t *out, size_t out_cap,
                                          size_t *out_len,
                                          zcvid_prdo_decision_t *dec) {
    if (!ctx || !curr || !out || !out_len || out_cap < 2u ||
        !ctx->state_scratch || !ctx->cand_buf || ctx->cand_cap < 64u) {
        return ZCVID_PRDO_ERR_PARAM;
    }

    zcvid_prdo_decision_t d;
    memset(&d, 0, sizeof(d));
    size_t best_len = (size_t)-1;
    zcvid_prdo_mode_t best_mode = ZCVID_PRDO_CVM;

    /* Candidate 1: Causal Operator Bytecode VM (when prev is available) */
    if (prev) {
        size_t clen = 0;
        int rc = zcvid_cvm_encode(prev, curr, w, h, ctx->state_scratch, cvm_hints,
                                  ctx->cand_buf, ctx->cand_cap, &clen, NULL);
        if (rc == ZCVID_CVM_OK) {
            d.cvm_bytes = clen;
            if (clen < best_len && clen + 1u <= out_cap) {
                best_len = clen;
                best_mode = ZCVID_PRDO_CVM;
                out[0] = (uint8_t)best_mode;
                memcpy(out + 1u, ctx->cand_buf, clen);
            }
        }
    }

    /* Candidate 2: 1D Integer OT Intensity Warp + CVM residual (tone/gamma fades) */
    if (prev && try_ot_cvm && ctx->ot_warped && ctx->cand_cap > ZCVID_OT_INTENSITY_KNOTS + 16u) {
        zcvid_ot_intensity_model_t im;
        zcvid_ot_fit_intensity(prev, curr, (size_t)w * h, &im);
        zcvid_ot_apply_intensity(prev, ctx->ot_warped, (size_t)w * h, &im);
        size_t wlen = zcvid_ot_serialize_intensity(&im, ctx->cand_buf, ctx->cand_cap);
        size_t rlen = 0;
        int rc = zcvid_cvm_encode(ctx->ot_warped, curr, w, h, ctx->state_scratch, NULL,
                                  ctx->cand_buf + wlen, ctx->cand_cap - wlen, &rlen, NULL);
        if (wlen == ZCVID_OT_INTENSITY_KNOTS && rc == ZCVID_CVM_OK) {
            size_t tot = wlen + rlen;
            d.ot_cvm_bytes = tot;
            if (tot < best_len && tot + 1u <= out_cap) {
                best_len = tot;
                best_mode = ZCVID_PRDO_OT_CVM;
                out[0] = (uint8_t)best_mode;
                memcpy(out + 1u, ctx->cand_buf, tot);
            }
        }
    }

    /* Candidate 3: Streaming 2D+t Hierarchical Grammar (exact tiles / whole frames) */
    if (ctx->stg_dict && (w & 7u) == 0u && (h & 7u) == 0u) {
        size_t slen = 0;
        int rc = zcvid_stg_encode_frame(ctx->stg_dict, prev, curr,
                                        ctx->stg_frame_store, ctx->stg_max_frames,
                                        w, h, ctx->cand_buf, ctx->cand_cap, &slen, NULL);
        if (rc == ZCVID_STG_OK) {
            d.stg_bytes = slen;
            if (slen < best_len && slen + 1u <= out_cap) {
                best_len = slen;
                best_mode = ZCVID_PRDO_STG;
                out[0] = (uint8_t)best_mode;
                memcpy(out + 1u, ctx->cand_buf, slen);
            }
        }
    }

    /* Candidate 4: Rateless Interval-Shrinking EC (ideal for keyframes / crisp UI cuts) */
    if (try_riv_ec && ctx->riv_coeffs && ctx->riv_lo && ctx->riv_hi &&
        ctx->riv_order && ctx->riv_tmp) {
        size_t rlen = 0;
        int rc = zcvid_riv_encode_ec(curr, w, h, 3,
                                     ctx->riv_coeffs, ctx->riv_lo, ctx->riv_hi,
                                     ctx->riv_order, ctx->riv_tmp,
                                     ctx->cand_buf, ctx->cand_cap, &rlen, NULL);
        if (rc == ZCVID_RIV_OK) {
            d.riv_bytes = rlen;
            if (rlen < best_len && rlen + 1u <= out_cap) {
                best_len = rlen;
                best_mode = ZCVID_PRDO_RIV_EC;
                out[0] = (uint8_t)best_mode;
                memcpy(out + 1u, ctx->cand_buf, rlen);
            }
        }
    }

    if (best_len == (size_t)-1) return ZCVID_PRDO_ERR_OVERFLOW;

    d.chosen_mode = best_mode;
    d.chosen_bytes = best_len + 1u;
    *out_len = best_len + 1u;
    if (dec) *dec = d;
    return ZCVID_PRDO_OK;
}

/**
 * Decode a single mode-tagged frame from `zcvid_prdo_encode_frame`.
 * Note: to keep `stg_dict` / `stg_frame_store` synchronized across streams that
 * mix modes, the caller records `out_frame` into `stg_dict` via the decoder hook
 * whenever `mode != ZCVID_PRDO_STG`.
 */
static inline int zcvid_prdo_decode_frame(zcvid_prdo_ctx_t *ctx,
                                          const uint8_t *prev,
                                          const uint8_t *stream, size_t stream_len,
                                          uint32_t w, uint32_t h,
                                          uint8_t *out_frame,
                                          zcvid_prdo_mode_t *out_mode) {
    if (!ctx || !stream || !out_frame || stream_len < 2u) return ZCVID_PRDO_ERR_PARAM;
    zcvid_prdo_mode_t mode = (zcvid_prdo_mode_t)stream[0];
    const uint8_t *payload = stream + 1u;
    size_t plen = stream_len - 1u;
    if (out_mode) *out_mode = mode;

    switch (mode) {
        case ZCVID_PRDO_CVM:
            if (!prev) return ZCVID_PRDO_ERR_DECODE;
            return (zcvid_cvm_decode(prev, payload, plen, w, h, out_frame) == ZCVID_CVM_OK)
                   ? ZCVID_PRDO_OK : ZCVID_PRDO_ERR_DECODE;

        case ZCVID_PRDO_OT_CVM: {
            if (!prev || !ctx->ot_warped || plen < ZCVID_OT_INTENSITY_KNOTS) {
                return ZCVID_PRDO_ERR_DECODE;
            }
            zcvid_ot_intensity_model_t im;
            if (zcvid_ot_deserialize_intensity(payload, ZCVID_OT_INTENSITY_KNOTS, &im) != 0) {
                return ZCVID_PRDO_ERR_DECODE;
            }
            zcvid_ot_apply_intensity(prev, ctx->ot_warped, (size_t)w * h, &im);
            return (zcvid_cvm_decode(ctx->ot_warped,
                                     payload + ZCVID_OT_INTENSITY_KNOTS,
                                     plen - ZCVID_OT_INTENSITY_KNOTS,
                                     w, h, out_frame) == ZCVID_CVM_OK)
                   ? ZCVID_PRDO_OK : ZCVID_PRDO_ERR_DECODE;
        }

        case ZCVID_PRDO_STG:
            if (!ctx->stg_dict) return ZCVID_PRDO_ERR_DECODE;
            return (zcvid_stg_decode_frame(ctx->stg_dict, prev,
                                           ctx->stg_frame_store, ctx->stg_max_frames,
                                           payload, plen, w, h, out_frame) == ZCVID_STG_OK)
                   ? ZCVID_PRDO_OK : ZCVID_PRDO_ERR_DECODE;

        case ZCVID_PRDO_RIV_EC:
            if (!ctx->riv_coeffs || !ctx->riv_lo || !ctx->riv_hi ||
                !ctx->riv_order || !ctx->riv_tmp) {
                return ZCVID_PRDO_ERR_DECODE;
            }
            return (zcvid_riv_decode_prefix_ec(payload, plen, w, h,
                                               ctx->riv_coeffs, ctx->riv_lo, ctx->riv_hi,
                                               ctx->riv_order, ctx->riv_tmp,
                                               out_frame, NULL) == ZCVID_RIV_OK)
                   ? ZCVID_PRDO_OK : ZCVID_PRDO_ERR_DECODE;

        default:
            return ZCVID_PRDO_ERR_BAD_MODE;
    }
}

#ifdef __cplusplus
}
#endif

#endif /* ZCVID_PARADIGM_RDO_H */
