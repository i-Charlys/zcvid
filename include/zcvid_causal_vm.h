/**
 * @file zcvid_causal_vm.h
 * @brief #1 Breakthrough: Causal Operator Bytecode VM for exact video state transitions.
 *
 * Instead of treating every frame as a blind rectangular residual array, encodes
 * t-1 -> t as a compact bytecode of exact integer operators applied to the
 * previous frame state:
 *   - Global/partial scroll (exact copy of surviving viewport)
 *   - Exact rectangle copy (moved windows, sprites, duplicated regions)
 *   - Affine integer luminance/contrast copy: clamp(((s * gain_q8 + 128) >> 8) + offset, 0, 255)
 *   - Solid rectangle fill (cleared panels, flat UI backgrounds)
 *   - 2x nearest-neighbor integer upscale copy
 *   - Raw exact innovation patch (newly exposed strips)
 *   - Zero-run RLE exact modular delta patch (sparse pixel innovations)
 *
 * Also supports semantic/oracle hints (e.g. OS scroll/move events in zcstream)
 * so the sender transmits the *cause* directly in bytes instead of rediscovering
 * it from pixels.
 *
 * Properties:
 *   - Strictly portable C11, zero floating point, zero dynamic allocation.
 *   - Bit-exact closed-loop round-trip: memcmp(curr, decoded) == 0.
 *   - Bounds-checked VM interpreter (safe against malformed/truncated streams).
 */

#ifndef ZCVID_CAUSAL_VM_H
#define ZCVID_CAUSAL_VM_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Wire Opcodes & Limits
 * ========================================================================= */

#define ZCVID_CVM_MAGIC_0 'Z'
#define ZCVID_CVM_MAGIC_1 'C'
#define ZCVID_CVM_MAGIC_2 'V'
#define ZCVID_CVM_MAGIC_3 'M'
#define ZCVID_CVM_VERSION 1u

typedef enum {
    ZCVID_CVM_OP_END              = 0x00, /* terminate program */
    ZCVID_CVM_OP_SCROLL           = 0x01, /* (dx:i16, dy:i16) copy surviving full-frame region from prev */
    ZCVID_CVM_OP_COPY_RECT        = 0x02, /* (x,y,w,h:u16, sx,sy:u16) exact copy from prev */
    ZCVID_CVM_OP_COPY_AFFINE_LUMA = 0x03, /* (x,y,w,h:u16, sx,sy:u16, gain_q8:u16, off:i16) */
    ZCVID_CVM_OP_FILL_SOLID       = 0x04, /* (x,y,w,h:u16, val:u8) */
    ZCVID_CVM_OP_RAW_RECT         = 0x05, /* (x,y,w,h:u16) + w*h raw bytes */
    ZCVID_CVM_OP_DELTA_RECT       = 0x06, /* (x,y,w,h:u16) + RLE mod-256 deltas over current dst */
    ZCVID_CVM_OP_SCALE2X_RECT     = 0x07, /* (x,y,w,h:u16, sx,sy:u16) 2x NN upscale from prev */
    ZCVID_CVM_OP_COPY_PREV_FULL   = 0x08  /* copy entire prev -> curr */
} zcvid_cvm_op_t;

typedef enum {
    ZCVID_CVM_OK             = 0,
    ZCVID_CVM_ERR_PARAM      = -1,
    ZCVID_CVM_ERR_OVERFLOW   = -2,
    ZCVID_CVM_ERR_TRUNCATED  = -3,
    ZCVID_CVM_ERR_BAD_HEADER = -4,
    ZCVID_CVM_ERR_BAD_OP     = -5,
    ZCVID_CVM_ERR_BOUNDS     = -6
} zcvid_cvm_status_t;

/* Optional semantic cause hints from OS / compositor / app (zero-bit oracle). */
typedef struct {
    int32_t  has_scroll;
    int32_t  scroll_dx;
    int32_t  scroll_dy;
    uint32_t num_moves;
    const struct {
        uint16_t dst_x, dst_y, w, h;
        uint16_t src_x, src_y;
    } *moves;
    uint32_t num_fills;
    const struct {
        uint16_t x, y, w, h;
        uint8_t  val;
    } *fills;
} zcvid_cvm_hints_t;

typedef struct {
    uint32_t ops_emitted;
    uint32_t scroll_ops;
    uint32_t copy_ops;
    uint32_t affine_ops;
    uint32_t fill_ops;
    uint32_t raw_ops;
    uint32_t delta_ops;
    uint32_t tiles_skipped;
    uint32_t total_bytes;
} zcvid_cvm_stats_t;

/* =========================================================================
 * Little-Endian Safe Byte Helpers
 * ========================================================================= */

static inline int zcvid_cvm_w8(uint8_t *out, size_t cap, size_t *pos, uint8_t v) {
    if (*pos + 1 > cap) return ZCVID_CVM_ERR_OVERFLOW;
    out[(*pos)++] = v;
    return ZCVID_CVM_OK;
}

static inline int zcvid_cvm_w16(uint8_t *out, size_t cap, size_t *pos, uint16_t v) {
    if (*pos + 2 > cap) return ZCVID_CVM_ERR_OVERFLOW;
    out[(*pos)++] = (uint8_t)(v & 0xFFu);
    out[(*pos)++] = (uint8_t)((v >> 8) & 0xFFu);
    return ZCVID_CVM_OK;
}

static inline int zcvid_cvm_wi16(uint8_t *out, size_t cap, size_t *pos, int16_t v) {
    return zcvid_cvm_w16(out, cap, pos, (uint16_t)v);
}

static inline int zcvid_cvm_r8(const uint8_t *in, size_t len, size_t *pos, uint8_t *v) {
    if (*pos + 1 > len) return ZCVID_CVM_ERR_TRUNCATED;
    *v = in[(*pos)++];
    return ZCVID_CVM_OK;
}

static inline int zcvid_cvm_r16(const uint8_t *in, size_t len, size_t *pos, uint16_t *v) {
    if (*pos + 2 > len) return ZCVID_CVM_ERR_TRUNCATED;
    *v = (uint16_t)in[*pos] | ((uint16_t)in[*pos + 1] << 8);
    *pos += 2;
    return ZCVID_CVM_OK;
}

static inline int zcvid_cvm_ri16(const uint8_t *in, size_t len, size_t *pos, int16_t *v) {
    uint16_t u = 0;
    int rc = zcvid_cvm_r16(in, len, pos, &u);
    *v = (int16_t)u;
    return rc;
}

static inline uint8_t zcvid_cvm_clamp_u8(int32_t x) {
    if (x < 0) return 0u;
    if (x > 255) return 255u;
    return (uint8_t)x;
}

/* =========================================================================
 * Operator Execution Primitives (shared verbatim by encoder & decoder)
 * ========================================================================= */

static inline void zcvid_cvm_exec_scroll(uint8_t *dst, const uint8_t *prev,
                                         uint32_t w, uint32_t h,
                                         int32_t dx, int32_t dy) {
    /* dst[y, x] = prev[y - dy, x - dx] where in bounds, else retain dst/0 */
    for (uint32_t y = 0; y < h; ++y) {
        int32_t sy = (int32_t)y - dy;
        uint8_t *drow = dst + (size_t)y * w;
        if (sy < 0 || sy >= (int32_t)h) {
            memset(drow, 0, w);
            continue;
        }
        const uint8_t *srow = prev + (size_t)sy * w;
        if (dx >= (int32_t)w || dx <= -(int32_t)w) {
            memset(drow, 0, w);
            continue;
        }
        int32_t dst_x0 = (dx > 0) ? dx : 0;
        int32_t dst_x1 = (int32_t)w + ((dx < 0) ? dx : 0);
        if (dst_x0 > 0) {
            memset(drow, 0, (size_t)dst_x0);
        }
        if (dst_x1 > dst_x0) {
            size_t span = (size_t)(dst_x1 - dst_x0);
            memmove(drow + dst_x0, srow + (dst_x0 - dx), span);
        }
        if (dst_x1 < (int32_t)w) {
            memset(drow + dst_x1, 0, (size_t)((int32_t)w - dst_x1));
        }
    }
}

static inline int zcvid_cvm_exec_copy_rect(uint8_t *dst, const uint8_t *prev,
                                           uint32_t fw, uint32_t fh,
                                           uint32_t x, uint32_t y,
                                           uint32_t rw, uint32_t rh,
                                           uint32_t sx, uint32_t sy) {
    if (x + rw > fw || y + rh > fh || sx + rw > fw || sy + rh > fh) {
        return ZCVID_CVM_ERR_BOUNDS;
    }
    for (uint32_t r = 0; r < rh; ++r) {
        memmove(dst + (size_t)(y + r) * fw + x,
                prev + (size_t)(sy + r) * fw + sx,
                rw);
    }
    return ZCVID_CVM_OK;
}

static inline int zcvid_cvm_exec_affine_luma(uint8_t *dst, const uint8_t *prev,
                                             uint32_t fw, uint32_t fh,
                                             uint32_t x, uint32_t y,
                                             uint32_t rw, uint32_t rh,
                                             uint32_t sx, uint32_t sy,
                                             uint16_t gain_q8, int16_t off) {
    if (x + rw > fw || y + rh > fh || sx + rw > fw || sy + rh > fh) {
        return ZCVID_CVM_ERR_BOUNDS;
    }
    for (uint32_t r = 0; r < rh; ++r) {
        uint8_t *drow = dst + (size_t)(y + r) * fw + x;
        const uint8_t *srow = prev + (size_t)(sy + r) * fw + sx;
        for (uint32_t c = 0; c < rw; ++c) {
            int32_t v = (((int32_t)srow[c] * (int32_t)gain_q8 + 128) >> 8) + (int32_t)off;
            drow[c] = zcvid_cvm_clamp_u8(v);
        }
    }
    return ZCVID_CVM_OK;
}

static inline int zcvid_cvm_exec_fill_solid(uint8_t *dst, uint32_t fw, uint32_t fh,
                                            uint32_t x, uint32_t y,
                                            uint32_t rw, uint32_t rh,
                                            uint8_t val) {
    if (x + rw > fw || y + rh > fh) return ZCVID_CVM_ERR_BOUNDS;
    for (uint32_t r = 0; r < rh; ++r) {
        memset(dst + (size_t)(y + r) * fw + x, val, rw);
    }
    return ZCVID_CVM_OK;
}

static inline int zcvid_cvm_exec_scale2x(uint8_t *dst, const uint8_t *prev,
                                         uint32_t fw, uint32_t fh,
                                         uint32_t x, uint32_t y,
                                         uint32_t rw, uint32_t rh,
                                         uint32_t sx, uint32_t sy) {
    uint32_t sw = (rw + 1u) >> 1;
    uint32_t sh = (rh + 1u) >> 1;
    if (x + rw > fw || y + rh > fh || sx + sw > fw || sy + sh > fh) {
        return ZCVID_CVM_ERR_BOUNDS;
    }
    for (uint32_t r = 0; r < rh; ++r) {
        uint8_t *drow = dst + (size_t)(y + r) * fw + x;
        const uint8_t *srow = prev + (size_t)(sy + (r >> 1)) * fw + sx;
        for (uint32_t c = 0; c < rw; ++c) {
            drow[c] = srow[c >> 1];
        }
    }
    return ZCVID_CVM_OK;
}

/* =========================================================================
 * Zero-Run RLE Modular Delta Codec for Sparse Pixel Innovations
 * Packet format: sequence of chunks covering rw*rh pixels:
 *   ctrl byte:
 *     bit 7 == 0: skip run of (ctrl + 1) unchanged pixels (1..128)
 *     bit 7 == 1: literal run of ((ctrl & 0x7F) + 1) delta bytes (mod 256)
 * ========================================================================= */

static inline int zcvid_cvm_emit_delta_rect(uint8_t *out, size_t cap, size_t *pos,
                                            const uint8_t *curr, uint8_t *state,
                                            uint32_t fw, uint32_t x, uint32_t y,
                                            uint32_t rw, uint32_t rh) {
    int rc;
    rc = zcvid_cvm_w8(out, cap, pos, (uint8_t)ZCVID_CVM_OP_DELTA_RECT);
    if (rc != ZCVID_CVM_OK) return rc;
    rc = zcvid_cvm_w16(out, cap, pos, (uint16_t)x);
    if (rc != ZCVID_CVM_OK) return rc;
    rc = zcvid_cvm_w16(out, cap, pos, (uint16_t)y);
    if (rc != ZCVID_CVM_OK) return rc;
    rc = zcvid_cvm_w16(out, cap, pos, (uint16_t)rw);
    if (rc != ZCVID_CVM_OK) return rc;
    rc = zcvid_cvm_w16(out, cap, pos, (uint16_t)rh);
    if (rc != ZCVID_CVM_OK) return rc;

    const uint32_t total = rw * rh;
    uint32_t idx = 0;
    while (idx < total) {
        /* Count zero deltas */
        uint32_t zrun = 0;
        while (idx + zrun < total && zrun < 128u) {
            uint32_t r = (idx + zrun) / rw;
            uint32_t c = (idx + zrun) % rw;
            size_t off = (size_t)(y + r) * fw + (x + c);
            if (curr[off] != state[off]) break;
            zrun++;
        }
        if (zrun > 0) {
            rc = zcvid_cvm_w8(out, cap, pos, (uint8_t)(zrun - 1u));
            if (rc != ZCVID_CVM_OK) return rc;
            idx += zrun;
            continue;
        }
        /* Count nonzero deltas */
        uint32_t nrun = 0;
        while (idx + nrun < total && nrun < 128u) {
            uint32_t r = (idx + nrun) / rw;
            uint32_t c = (idx + nrun) % rw;
            size_t off = (size_t)(y + r) * fw + (x + c);
            if (curr[off] == state[off]) break;
            nrun++;
        }
        rc = zcvid_cvm_w8(out, cap, pos, (uint8_t)(0x80u | (nrun - 1u)));
        if (rc != ZCVID_CVM_OK) return rc;
        if (*pos + nrun > cap) return ZCVID_CVM_ERR_OVERFLOW;
        for (uint32_t k = 0; k < nrun; ++k) {
            uint32_t r = (idx + k) / rw;
            uint32_t c = (idx + k) % rw;
            size_t off = (size_t)(y + r) * fw + (x + c);
            out[(*pos)++] = (uint8_t)(curr[off] - state[off]);
            state[off] = curr[off];
        }
        idx += nrun;
    }
    return ZCVID_CVM_OK;
}

static inline int zcvid_cvm_exec_delta_rect(const uint8_t *in, size_t len, size_t *pos,
                                            uint8_t *dst, uint32_t fw, uint32_t fh,
                                            uint32_t x, uint32_t y,
                                            uint32_t rw, uint32_t rh) {
    if (x + rw > fw || y + rh > fh) return ZCVID_CVM_ERR_BOUNDS;
    const uint32_t total = rw * rh;
    uint32_t idx = 0;
    while (idx < total) {
        uint8_t ctrl = 0;
        int rc = zcvid_cvm_r8(in, len, pos, &ctrl);
        if (rc != ZCVID_CVM_OK) return rc;
        uint32_t count = (uint32_t)(ctrl & 0x7Fu) + 1u;
        if (idx + count > total) return ZCVID_CVM_ERR_BOUNDS;
        if ((ctrl & 0x80u) == 0u) {
            idx += count;
        } else {
            if (*pos + count > len) return ZCVID_CVM_ERR_TRUNCATED;
            for (uint32_t k = 0; k < count; ++k) {
                uint32_t r = (idx + k) / rw;
                uint32_t c = (idx + k) % rw;
                size_t off = (size_t)(y + r) * fw + (x + c);
                dst[off] = (uint8_t)(dst[off] + in[(*pos)++]);
            }
            idx += count;
        }
    }
    return ZCVID_CVM_OK;
}

/* =========================================================================
 * Encoder Helpers: Fast Scroll Detection & Tile Analysis
 * ========================================================================= */

static inline int zcvid_cvm_detect_scroll(const uint8_t *prev, const uint8_t *curr,
                                          uint32_t w, uint32_t h,
                                          int32_t *out_dx, int32_t *out_dy) {
    /* Compare global zero-shift vs row/col signature matching (zero float). */
    *out_dx = 0;
    *out_dy = 0;
    if (w < 32 || h < 32) return 0;

    /* Compute 1D row checksums for fast vertical scroll discovery */
    uint32_t best_dy = 0;
    uint32_t best_matches = 0;
    uint32_t sample_step = (h > 128) ? (h / 64u) : 2u;

    /* Baseline (dy=0) exact row matches */
    uint32_t zero_matches = 0;
    for (uint32_t y = 0; y < h; y += sample_step) {
        if (memcmp(prev + (size_t)y * w, curr + (size_t)y * w, w) == 0) {
            zero_matches++;
        }
    }
    best_matches = zero_matches;

    /* Probe vertical shifts [-h/2 .. h/2] on a coarse then exact pass */
    int32_t max_dy = (int32_t)(h / 2);
    if (max_dy > 256) max_dy = 256;

    /* Hash sample of middle row curr[h/2] against prev rows */
    uint32_t probe_y = h / 2;
    const uint8_t *probe_row = curr + (size_t)probe_y * w;
    for (int32_t dy = -max_dy; dy <= max_dy; ++dy) {
        if (dy == 0) continue;
        int32_t sy = (int32_t)probe_y - dy;
        if (sy < 0 || sy >= (int32_t)h) continue;
        if (memcmp(prev + (size_t)sy * w, probe_row, w) != 0) continue;
        /* Verify across sampled rows */
        uint32_t m = 0;
        for (uint32_t y = 0; y < h; y += sample_step) {
            int32_t sy2 = (int32_t)y - dy;
            if (sy2 < 0 || sy2 >= (int32_t)h) continue;
            if (memcmp(prev + (size_t)sy2 * w, curr + (size_t)y * w, w) == 0) m++;
        }
        if (m > best_matches) {
            best_matches = m;
            best_dy = (uint32_t)(dy);
        }
    }

    if (best_matches > zero_matches + 2u) {
        *out_dx = 0;
        *out_dy = (int32_t)best_dy;
        return 1;
    }
    return 0;
}

static inline int zcvid_cvm_tile_is_solid(const uint8_t *curr, uint32_t fw,
                                          uint32_t x, uint32_t y,
                                          uint32_t rw, uint32_t rh,
                                          uint8_t *out_val) {
    uint8_t v = curr[(size_t)y * fw + x];
    for (uint32_t r = 0; r < rh; ++r) {
        const uint8_t *row = curr + (size_t)(y + r) * fw + x;
        for (uint32_t c = 0; c < rw; ++c) {
            if (row[c] != v) return 0;
        }
    }
    *out_val = v;
    return 1;
}

static inline int zcvid_cvm_fit_affine_tile(const uint8_t *prev, const uint8_t *curr,
                                            uint32_t fw, uint32_t x, uint32_t y,
                                            uint32_t rw, uint32_t rh,
                                            uint16_t *out_gain_q8, int16_t *out_off) {
    /* Exact integer least-squares fit on non-saturated pixels (avoids clamp bias). */
    int64_t n = 0;
    int64_t sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (uint32_t r = 0; r < rh; ++r) {
        const uint8_t *prow = prev + (size_t)(y + r) * fw + x;
        const uint8_t *crow = curr + (size_t)(y + r) * fw + x;
        for (uint32_t c = 0; c < rw; ++c) {
            int64_t cy = crow[c];
            if (cy == 0 || cy == 255) continue;
            int64_t px = prow[c];
            n++;
            sx += px;
            sy += cy;
            sxx += px * px;
            sxy += px * cy;
        }
    }
    if (n < 16) return 0;
    int64_t denom = n * sxx - sx * sx;
    int64_t gain_q8 = 256;
    if (denom > 0) {
        int64_t num = n * sxy - sx * sy;
        if (num <= 0) return 0;
        gain_q8 = ((num * 256) + (denom >> 1)) / denom;
        if (gain_q8 < 1 || gain_q8 > 4096) return 0;
    }
    int64_t off = ((sy * 256 - gain_q8 * sx) + (n * 128)) / (n * 256);
    if (off < -255 || off > 255) return 0;

    /* Check exactness or very low residual count */
    uint32_t mism = 0;
    for (uint32_t r = 0; r < rh; ++r) {
        const uint8_t *prow = prev + (size_t)(y + r) * fw + x;
        const uint8_t *crow = curr + (size_t)(y + r) * fw + x;
        for (uint32_t c = 0; c < rw; ++c) {
            int32_t pred = (((int32_t)prow[c] * (int32_t)gain_q8 + 128) >> 8) + (int32_t)off;
            if (zcvid_cvm_clamp_u8(pred) != crow[c]) {
                mism++;
                if (mism > (rw * rh) / 8u) return 0;
            }
        }
    }
    *out_gain_q8 = (uint16_t)gain_q8;
    *out_off = (int16_t)off;
    return 1;
}

/* =========================================================================
 * Public Encode / Decode API
 * ========================================================================= */

/**
 * Encode `curr` relative to `prev` as an exact causal operator bytecode stream.
 * `state_scratch` must hold at least `w * h` bytes (zero dynamic allocation).
 * `hints` may be NULL (blind mode) or carry exact OS/compositor causes (oracle mode).
 */
static inline int zcvid_cvm_encode(const uint8_t *prev, const uint8_t *curr,
                                   uint32_t w, uint32_t h,
                                   uint8_t *state_scratch,
                                   const zcvid_cvm_hints_t *hints,
                                   uint8_t *out, size_t out_cap,
                                   size_t *out_len,
                                   zcvid_cvm_stats_t *stats) {
    if (!prev || !curr || !state_scratch || !out || !out_len || w == 0 || h == 0) {
        return ZCVID_CVM_ERR_PARAM;
    }
    if (w > 65535u || h > 65535u) return ZCVID_CVM_ERR_PARAM;

    size_t pos = 0;
    zcvid_cvm_stats_t st;
    memset(&st, 0, sizeof(st));

    int rc;
    /* 10-byte header: magic(4) + ver(1) + flags(1) + w(2) + h(2) */
    if (out_cap < 10) return ZCVID_CVM_ERR_OVERFLOW;
    out[pos++] = ZCVID_CVM_MAGIC_0;
    out[pos++] = ZCVID_CVM_MAGIC_1;
    out[pos++] = ZCVID_CVM_MAGIC_2;
    out[pos++] = ZCVID_CVM_MAGIC_3;
    out[pos++] = (uint8_t)ZCVID_CVM_VERSION;
    out[pos++] = 0u;
    rc = zcvid_cvm_w16(out, out_cap, &pos, (uint16_t)w);
    if (rc != ZCVID_CVM_OK) return rc;
    rc = zcvid_cvm_w16(out, out_cap, &pos, (uint16_t)h);
    if (rc != ZCVID_CVM_OK) return rc;

    /* Step 1: Global causal operator (oracle scroll or blind scroll detect or prev copy) */
    int32_t scroll_dx = 0, scroll_dy = 0;
    int use_scroll = 0;
    if (hints && hints->has_scroll) {
        scroll_dx = hints->scroll_dx;
        scroll_dy = hints->scroll_dy;
        use_scroll = (scroll_dx != 0 || scroll_dy != 0);
    } else {
        use_scroll = zcvid_cvm_detect_scroll(prev, curr, w, h, &scroll_dx, &scroll_dy);
    }

    if (use_scroll && scroll_dx >= -32768 && scroll_dx <= 32767 &&
        scroll_dy >= -32768 && scroll_dy <= 32767) {
        rc = zcvid_cvm_w8(out, out_cap, &pos, (uint8_t)ZCVID_CVM_OP_SCROLL);
        if (rc != ZCVID_CVM_OK) return rc;
        rc = zcvid_cvm_wi16(out, out_cap, &pos, (int16_t)scroll_dx);
        if (rc != ZCVID_CVM_OK) return rc;
        rc = zcvid_cvm_wi16(out, out_cap, &pos, (int16_t)scroll_dy);
        if (rc != ZCVID_CVM_OK) return rc;
        zcvid_cvm_exec_scroll(state_scratch, prev, w, h, scroll_dx, scroll_dy);
        st.scroll_ops++;
        st.ops_emitted++;
    } else {
        uint16_t ggain = 256;
        int16_t goff = 0;
        if (zcvid_cvm_fit_affine_tile(prev, curr, w, 0, 0, w, h, &ggain, &goff) &&
            !(ggain == 256u && goff == 0)) {
            rc = zcvid_cvm_w8(out, out_cap, &pos, (uint8_t)ZCVID_CVM_OP_COPY_AFFINE_LUMA);
            if (rc != ZCVID_CVM_OK) return rc;
            rc = zcvid_cvm_w16(out, out_cap, &pos, 0u); if (rc != ZCVID_CVM_OK) return rc;
            rc = zcvid_cvm_w16(out, out_cap, &pos, 0u); if (rc != ZCVID_CVM_OK) return rc;
            rc = zcvid_cvm_w16(out, out_cap, &pos, (uint16_t)w); if (rc != ZCVID_CVM_OK) return rc;
            rc = zcvid_cvm_w16(out, out_cap, &pos, (uint16_t)h); if (rc != ZCVID_CVM_OK) return rc;
            rc = zcvid_cvm_w16(out, out_cap, &pos, 0u); if (rc != ZCVID_CVM_OK) return rc;
            rc = zcvid_cvm_w16(out, out_cap, &pos, 0u); if (rc != ZCVID_CVM_OK) return rc;
            rc = zcvid_cvm_w16(out, out_cap, &pos, ggain); if (rc != ZCVID_CVM_OK) return rc;
            rc = zcvid_cvm_wi16(out, out_cap, &pos, goff); if (rc != ZCVID_CVM_OK) return rc;
            (void)zcvid_cvm_exec_affine_luma(state_scratch, prev, w, h,
                                             0, 0, w, h, 0, 0, ggain, goff);
            st.affine_ops++;
            st.ops_emitted++;
        } else {
            rc = zcvid_cvm_w8(out, out_cap, &pos, (uint8_t)ZCVID_CVM_OP_COPY_PREV_FULL);
            if (rc != ZCVID_CVM_OK) return rc;
            memcpy(state_scratch, prev, (size_t)w * h);
            st.copy_ops++;
            st.ops_emitted++;
        }
    }

    /* Step 2: Optional oracle move/fill hints */
    if (hints) {
        for (uint32_t i = 0; i < hints->num_moves; ++i) {
            uint16_t dx = hints->moves[i].dst_x, dy = hints->moves[i].dst_y;
            uint16_t rw = hints->moves[i].w, rh = hints->moves[i].h;
            uint16_t sx = hints->moves[i].src_x, sy = hints->moves[i].src_y;
            if ((uint32_t)dx + rw > w || (uint32_t)dy + rh > h ||
                (uint32_t)sx + rw > w || (uint32_t)sy + rh > h) continue;
            rc = zcvid_cvm_w8(out, out_cap, &pos, (uint8_t)ZCVID_CVM_OP_COPY_RECT);
            if (rc != ZCVID_CVM_OK) return rc;
            rc = zcvid_cvm_w16(out, out_cap, &pos, dx); if (rc != ZCVID_CVM_OK) return rc;
            rc = zcvid_cvm_w16(out, out_cap, &pos, dy); if (rc != ZCVID_CVM_OK) return rc;
            rc = zcvid_cvm_w16(out, out_cap, &pos, rw); if (rc != ZCVID_CVM_OK) return rc;
            rc = zcvid_cvm_w16(out, out_cap, &pos, rh); if (rc != ZCVID_CVM_OK) return rc;
            rc = zcvid_cvm_w16(out, out_cap, &pos, sx); if (rc != ZCVID_CVM_OK) return rc;
            rc = zcvid_cvm_w16(out, out_cap, &pos, sy); if (rc != ZCVID_CVM_OK) return rc;
            (void)zcvid_cvm_exec_copy_rect(state_scratch, prev, w, h, dx, dy, rw, rh, sx, sy);
            st.copy_ops++;
            st.ops_emitted++;
        }
        for (uint32_t i = 0; i < hints->num_fills; ++i) {
            uint16_t fx = hints->fills[i].x, fy = hints->fills[i].y;
            uint16_t rw = hints->fills[i].w, rh = hints->fills[i].h;
            uint8_t val = hints->fills[i].val;
            if ((uint32_t)fx + rw > w || (uint32_t)fy + rh > h) continue;
            rc = zcvid_cvm_w8(out, out_cap, &pos, (uint8_t)ZCVID_CVM_OP_FILL_SOLID);
            if (rc != ZCVID_CVM_OK) return rc;
            rc = zcvid_cvm_w16(out, out_cap, &pos, fx); if (rc != ZCVID_CVM_OK) return rc;
            rc = zcvid_cvm_w16(out, out_cap, &pos, fy); if (rc != ZCVID_CVM_OK) return rc;
            rc = zcvid_cvm_w16(out, out_cap, &pos, rw); if (rc != ZCVID_CVM_OK) return rc;
            rc = zcvid_cvm_w16(out, out_cap, &pos, rh); if (rc != ZCVID_CVM_OK) return rc;
            rc = zcvid_cvm_w8(out, out_cap, &pos, val); if (rc != ZCVID_CVM_OK) return rc;
            (void)zcvid_cvm_exec_fill_solid(state_scratch, w, h, fx, fy, rw, rh, val);
            st.fill_ops++;
            st.ops_emitted++;
        }
    }

    /* Step 3: Exact tile-level residual pass (16x16 tiles, 0 cost on exact matches) */
    const uint32_t tile = 16u;
    for (uint32_t ty = 0; ty < h; ty += tile) {
        uint32_t rh = (ty + tile <= h) ? tile : (h - ty);
        for (uint32_t tx = 0; tx < w; tx += tile) {
            uint32_t rw = (tx + tile <= w) ? tile : (w - tx);
            uint32_t mism = 0;
            for (uint32_t r = 0; r < rh; ++r) {
                const uint8_t *crow = curr + (size_t)(ty + r) * w + tx;
                const uint8_t *srow = state_scratch + (size_t)(ty + r) * w + tx;
                for (uint32_t c = 0; c < rw; ++c) {
                    if (crow[c] != srow[c]) mism++;
                }
            }
            if (mism == 0) {
                st.tiles_skipped++;
                continue;
            }
            /* Check solid fill shortcut */
            uint8_t sval = 0;
            if (zcvid_cvm_tile_is_solid(curr, w, tx, ty, rw, rh, &sval)) {
                rc = zcvid_cvm_w8(out, out_cap, &pos, (uint8_t)ZCVID_CVM_OP_FILL_SOLID);
                if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_w16(out, out_cap, &pos, (uint16_t)tx); if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_w16(out, out_cap, &pos, (uint16_t)ty); if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_w16(out, out_cap, &pos, (uint16_t)rw); if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_w16(out, out_cap, &pos, (uint16_t)rh); if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_w8(out, out_cap, &pos, sval); if (rc != ZCVID_CVM_OK) return rc;
                (void)zcvid_cvm_exec_fill_solid(state_scratch, w, h, tx, ty, rw, rh, sval);
                st.fill_ops++;
                st.ops_emitted++;
                continue;
            }
            /* Check exact/near-exact affine luminance op against prev */
            uint16_t gain_q8 = 256;
            int16_t off = 0;
            if (mism > (rw * rh) / 2u &&
                zcvid_cvm_fit_affine_tile(prev, curr, w, tx, ty, rw, rh, &gain_q8, &off) &&
                !(gain_q8 == 256u && off == 0)) {
                rc = zcvid_cvm_w8(out, out_cap, &pos, (uint8_t)ZCVID_CVM_OP_COPY_AFFINE_LUMA);
                if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_w16(out, out_cap, &pos, (uint16_t)tx); if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_w16(out, out_cap, &pos, (uint16_t)ty); if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_w16(out, out_cap, &pos, (uint16_t)rw); if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_w16(out, out_cap, &pos, (uint16_t)rh); if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_w16(out, out_cap, &pos, (uint16_t)tx); if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_w16(out, out_cap, &pos, (uint16_t)ty); if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_w16(out, out_cap, &pos, gain_q8); if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_wi16(out, out_cap, &pos, off); if (rc != ZCVID_CVM_OK) return rc;
                (void)zcvid_cvm_exec_affine_luma(state_scratch, prev, w, h,
                                                 tx, ty, rw, rh, tx, ty, gain_q8, off);
                st.affine_ops++;
                st.ops_emitted++;
                /* Recompute mismatch after affine op */
                mism = 0;
                for (uint32_t r = 0; r < rh; ++r) {
                    const uint8_t *crow = curr + (size_t)(ty + r) * w + tx;
                    const uint8_t *srow = state_scratch + (size_t)(ty + r) * w + tx;
                    for (uint32_t c = 0; c < rw; ++c) {
                        if (crow[c] != srow[c]) mism++;
                    }
                }
                if (mism == 0) continue;
            }
            /* Choose smaller of DELTA_RECT vs RAW_RECT */
            if (mism < (rw * rh) / 2u) {
                rc = zcvid_cvm_emit_delta_rect(out, out_cap, &pos, curr, state_scratch,
                                               w, tx, ty, rw, rh);
                if (rc != ZCVID_CVM_OK) return rc;
                st.delta_ops++;
                st.ops_emitted++;
            } else {
                rc = zcvid_cvm_w8(out, out_cap, &pos, (uint8_t)ZCVID_CVM_OP_RAW_RECT);
                if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_w16(out, out_cap, &pos, (uint16_t)tx); if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_w16(out, out_cap, &pos, (uint16_t)ty); if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_w16(out, out_cap, &pos, (uint16_t)rw); if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_w16(out, out_cap, &pos, (uint16_t)rh); if (rc != ZCVID_CVM_OK) return rc;
                if (pos + (size_t)rw * rh > out_cap) return ZCVID_CVM_ERR_OVERFLOW;
                for (uint32_t r = 0; r < rh; ++r) {
                    const uint8_t *crow = curr + (size_t)(ty + r) * w + tx;
                    memcpy(out + pos, crow, rw);
                    memcpy(state_scratch + (size_t)(ty + r) * w + tx, crow, rw);
                    pos += rw;
                }
                st.raw_ops++;
                st.ops_emitted++;
            }
        }
    }

    rc = zcvid_cvm_w8(out, out_cap, &pos, (uint8_t)ZCVID_CVM_OP_END);
    if (rc != ZCVID_CVM_OK) return rc;

    st.total_bytes = (uint32_t)pos;
    *out_len = pos;
    if (stats) *stats = st;
    return ZCVID_CVM_OK;
}

/**
 * Execute a causal operator bytecode stream against `prev` into `out_frame`.
 */
static inline int zcvid_cvm_decode(const uint8_t *prev,
                                   const uint8_t *stream, size_t stream_len,
                                   uint32_t expected_w, uint32_t expected_h,
                                   uint8_t *out_frame) {
    if (!prev || !stream || !out_frame || stream_len < 10) return ZCVID_CVM_ERR_BAD_HEADER;
    if (stream[0] != ZCVID_CVM_MAGIC_0 || stream[1] != ZCVID_CVM_MAGIC_1 ||
        stream[2] != ZCVID_CVM_MAGIC_2 || stream[3] != ZCVID_CVM_MAGIC_3 ||
        stream[4] != (uint8_t)ZCVID_CVM_VERSION) {
        return ZCVID_CVM_ERR_BAD_HEADER;
    }
    size_t pos = 6;
    uint16_t fw = 0, fh = 0;
    int rc;
    rc = zcvid_cvm_r16(stream, stream_len, &pos, &fw); if (rc != ZCVID_CVM_OK) return rc;
    rc = zcvid_cvm_r16(stream, stream_len, &pos, &fh); if (rc != ZCVID_CVM_OK) return rc;
    if ((uint32_t)fw != expected_w || (uint32_t)fh != expected_h) {
        return ZCVID_CVM_ERR_BAD_HEADER;
    }

    for (;;) {
        uint8_t op = 0;
        rc = zcvid_cvm_r8(stream, stream_len, &pos, &op);
        if (rc != ZCVID_CVM_OK) return rc;
        switch (op) {
            case ZCVID_CVM_OP_END:
                return ZCVID_CVM_OK;
            case ZCVID_CVM_OP_COPY_PREV_FULL:
                memcpy(out_frame, prev, (size_t)fw * fh);
                break;
            case ZCVID_CVM_OP_SCROLL: {
                int16_t dx = 0, dy = 0;
                rc = zcvid_cvm_ri16(stream, stream_len, &pos, &dx); if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_ri16(stream, stream_len, &pos, &dy); if (rc != ZCVID_CVM_OK) return rc;
                zcvid_cvm_exec_scroll(out_frame, prev, fw, fh, dx, dy);
                break;
            }
            case ZCVID_CVM_OP_COPY_RECT: {
                uint16_t x = 0, y = 0, rw = 0, rh = 0, sx = 0, sy = 0;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &x);  if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &y);  if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &rw); if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &rh); if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &sx); if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &sy); if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_exec_copy_rect(out_frame, prev, fw, fh, x, y, rw, rh, sx, sy);
                if (rc != ZCVID_CVM_OK) return rc;
                break;
            }
            case ZCVID_CVM_OP_COPY_AFFINE_LUMA: {
                uint16_t x = 0, y = 0, rw = 0, rh = 0, sx = 0, sy = 0, g = 0;
                int16_t off = 0;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &x);   if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &y);   if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &rw);  if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &rh);  if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &sx);  if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &sy);  if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &g);   if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_ri16(stream, stream_len, &pos, &off);if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_exec_affine_luma(out_frame, prev, fw, fh, x, y, rw, rh, sx, sy, g, off);
                if (rc != ZCVID_CVM_OK) return rc;
                break;
            }
            case ZCVID_CVM_OP_FILL_SOLID: {
                uint16_t x = 0, y = 0, rw = 0, rh = 0;
                uint8_t val = 0;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &x);   if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &y);   if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &rw);  if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &rh);  if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r8(stream, stream_len, &pos, &val);  if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_exec_fill_solid(out_frame, fw, fh, x, y, rw, rh, val);
                if (rc != ZCVID_CVM_OK) return rc;
                break;
            }
            case ZCVID_CVM_OP_RAW_RECT: {
                uint16_t x = 0, y = 0, rw = 0, rh = 0;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &x);   if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &y);   if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &rw);  if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &rh);  if (rc != ZCVID_CVM_OK) return rc;
                if ((uint32_t)x + rw > fw || (uint32_t)y + rh > fh) return ZCVID_CVM_ERR_BOUNDS;
                if (pos + (size_t)rw * rh > stream_len) return ZCVID_CVM_ERR_TRUNCATED;
                for (uint32_t r = 0; r < rh; ++r) {
                    memcpy(out_frame + (size_t)(y + r) * fw + x, stream + pos, rw);
                    pos += rw;
                }
                break;
            }
            case ZCVID_CVM_OP_DELTA_RECT: {
                uint16_t x = 0, y = 0, rw = 0, rh = 0;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &x);   if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &y);   if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &rw);  if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &rh);  if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_exec_delta_rect(stream, stream_len, &pos, out_frame, fw, fh, x, y, rw, rh);
                if (rc != ZCVID_CVM_OK) return rc;
                break;
            }
            case ZCVID_CVM_OP_SCALE2X_RECT: {
                uint16_t x = 0, y = 0, rw = 0, rh = 0, sx = 0, sy = 0;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &x);  if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &y);  if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &rw); if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &rh); if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &sx); if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_r16(stream, stream_len, &pos, &sy); if (rc != ZCVID_CVM_OK) return rc;
                rc = zcvid_cvm_exec_scale2x(out_frame, prev, fw, fh, x, y, rw, rh, sx, sy);
                if (rc != ZCVID_CVM_OK) return rc;
                break;
            }
            default:
                return ZCVID_CVM_ERR_BAD_OP;
        }
    }
}

#ifdef __cplusplus
}
#endif

#endif /* ZCVID_CAUSAL_VM_H */
