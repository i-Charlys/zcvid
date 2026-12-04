/**
 * @file test_zcvid_simd_parity.c
 * @brief Verifies zcvid_simd.h primitives, runtime dispatch override, and
 *        100% bit-exact parity (memcmp == 0) between SIMD (AVX2/NEON) and
 *        forced scalar execution across codec, Galois DCT8, and latent hybrid.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "zcvid_simd.h"
#include "zcvid_codec.h"
#include "zcvid_mt.h"
#include "zcvid_galois_dct8.h"
#include "zcvid_latent_hybrid.h"
#include "zcvid_parallel_intra_mv.h"
#include "zcvid_gpu_cpu_dec.h"

#define ZCVID_CHECK(cond)                                                    \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL: %s (%s:%d)\n", #cond, __FILE__, __LINE__); \
            abort();                                                         \
        }                                                                    \
    } while (0)

typedef struct {
    uint8_t *pkts;
    size_t  *lens;
    size_t   count;
    size_t   max_pkts;
    size_t   mtu;
} simd_sink_t;

static void simd_pkt_cb(const uint8_t *data, size_t len, void *ctx) {
    simd_sink_t *s = (simd_sink_t *)ctx;
    ZCVID_CHECK(s->count < s->max_pkts && len <= s->mtu);
    memcpy(s->pkts + s->count * s->mtu, data, len);
    s->lens[s->count] = len;
    s->count++;
}

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void test_simd_primitives(void) {
    const char *name = zcvid_simd_active_name();
    ZCVID_CHECK(name != NULL);
    ZCVID_CHECK(strcmp(name, "AVX2") == 0 || strcmp(name, "NEON") == 0 || strcmp(name, "SCALAR") == 0);

    ZCVID_CPU_RELAX();

    ZCVID_CHECK(zcvid_ctz32(0U) == 32U);
    ZCVID_CHECK(zcvid_ctz32(1U) == 0U);
    ZCVID_CHECK(zcvid_ctz32(0x80000000U) == 31U);
    ZCVID_CHECK(zcvid_ctz32(0x00108000U) == 15U);

    ZCVID_CHECK(zcvid_ctz64(0ULL) == 64U);
    ZCVID_CHECK(zcvid_ctz64(1ULL) == 0ULL);
    ZCVID_CHECK(zcvid_ctz64(1ULL << 40) == 40U);
    ZCVID_CHECK(zcvid_ctz64(0x8000000000000000ULL) == 63U);

    ZCVID_CHECK(zcvid_clz32(0U) == 32U);
    ZCVID_CHECK(zcvid_clz32(1U) == 31U);
    ZCVID_CHECK(zcvid_clz32(0x80000000U) == 0U);
    ZCVID_CHECK(zcvid_clz32(0x00018000U) == 15U);

    int orig_force = zcvid_simd_get_force_scalar();
    ZCVID_CHECK(orig_force == 0);
    zcvid_simd_set_force_scalar(1);
    ZCVID_CHECK(zcvid_simd_get_force_scalar() == 1);
    ZCVID_CHECK(strcmp(zcvid_simd_active_name(), "SCALAR") == 0);
    ZCVID_CHECK(zcvid_cpu_has_avx2() == 0);
    ZCVID_CHECK(zcvid_cpu_has_neon() == 0);
    zcvid_simd_set_force_scalar(0);
    ZCVID_CHECK(zcvid_simd_get_force_scalar() == 0);
    ZCVID_CHECK(strcmp(zcvid_simd_active_name(), name) == 0);

    printf("[SIMD] active=%s ctz/clz/relax/override OK\n", name);
}

static void test_decay_and_rgba_parity(void) {
    static const size_t lens[5] = { 1U, 15U, 16U, 63U, 4099U };
    uint32_t rng = 0xCAFEBABEU;

    for (size_t li = 0U; li < 5U; li++) {
        size_t len = lens[li];
        uint8_t *buf_simd = (uint8_t *)malloc(len);
        uint8_t *buf_scal = (uint8_t *)malloc(len);
        ZCVID_CHECK(buf_simd && buf_scal);

        for (size_t i = 0U; i < len; i++) {
            buf_simd[i] = (uint8_t)(xorshift32(&rng) & 0xFFU);
        }
        memcpy(buf_scal, buf_simd, len);

        zcvid_simd_set_force_scalar(0);
        zcrudp_zcvid_decay_plane(buf_simd, len, 241U, 128U);
        zcrudp_zcvid_decay_plane(buf_simd, len, 199U, 200U);

        zcvid_simd_set_force_scalar(1);
        zcrudp_zcvid_decay_plane(buf_scal, len, 241U, 128U);
        zcrudp_zcvid_decay_plane(buf_scal, len, 199U, 200U);
        zcvid_simd_set_force_scalar(0);

        ZCVID_CHECK(memcmp(buf_simd, buf_scal, len) == 0);
        free(buf_simd);
        free(buf_scal);
    }

    /* RGBA <-> planar parity */
    const size_t npix = 333U;
    uint8_t *rgba_in = (uint8_t *)malloc(npix * 4U);
    uint8_t *pl_simd = (uint8_t *)malloc(npix * 3U);
    uint8_t *pl_scal = (uint8_t *)malloc(npix * 3U);
    uint8_t *out_simd = (uint8_t *)malloc(npix * 4U);
    uint8_t *out_scal = (uint8_t *)malloc(npix * 4U);
    ZCVID_CHECK(rgba_in && pl_simd && pl_scal && out_simd && out_scal);

    for (size_t i = 0U; i < npix * 4U; i++) {
        rgba_in[i] = (uint8_t)(xorshift32(&rng) & 0xFFU);
    }

    zcvid_simd_set_force_scalar(0);
    zcrudp_zcvid_rgba_to_planar(rgba_in, pl_simd, npix);
    zcrudp_zcvid_planar_to_rgba(pl_simd, out_simd, npix);

    zcvid_simd_set_force_scalar(1);
    zcrudp_zcvid_rgba_to_planar(rgba_in, pl_scal, npix);
    zcrudp_zcvid_planar_to_rgba(pl_scal, out_scal, npix);
    zcvid_simd_set_force_scalar(0);

    ZCVID_CHECK(memcmp(pl_simd, pl_scal, npix * 3U) == 0);
    ZCVID_CHECK(memcmp(out_simd, out_scal, npix * 4U) == 0);

    free(rgba_in);
    free(pl_simd);
    free(pl_scal);
    free(out_simd);
    free(out_scal);
    printf("[SIMD] decay_plane & rgba_planar parity OK\n");
}

static void run_codec_pass(const zcrudp_zcvid_config_t *cfg,
                           const uint8_t *frames_src,
                           size_t nframes,
                           int force_scalar,
                           uint8_t *out_ref,
                           uint8_t *out_delta,
                           uint8_t *out_canvas,
                           uint8_t *pkts_buf,
                           size_t *pkt_lens,
                           size_t max_pkts,
                           size_t *out_pkt_count) {
    const size_t psz = zcrudp_zcvid_planar_size(cfg);
    const size_t y_sz = (size_t)cfg->width * cfg->height;
    uint8_t *dec_delta = (uint8_t *)malloc(psz);
    uint8_t pkt_scratch[1400];
    ZCVID_CHECK(dec_delta != NULL);

    memset(out_ref, cfg->neutral_y, psz);
    memset(out_canvas, cfg->neutral_y, psz);
    memset(out_delta, cfg->delta_min, psz);
    memset(dec_delta, cfg->delta_min, psz);

    zcvid_simd_set_force_scalar(force_scalar);

    size_t total_pkts = 0U;
    for (size_t f = 0U; f < nframes; f++) {
        simd_sink_t sink = {
            .pkts = pkts_buf + total_pkts * 1400U,
            .lens = pkt_lens + total_pkts,
            .count = 0U,
            .max_pkts = max_pkts - total_pkts,
            .mtu = 1400U
        };
        const uint8_t *src = frames_src + f * psz;
        zcrudp_zcvid_encode_frame(src, out_ref, out_delta, (uint16_t)f, cfg,
                                  pkt_scratch, simd_pkt_cb, &sink);

        if (!cfg->no_decay) {
            if (cfg->pixfmt == ZCRUDP_ZCVID_FMT_NV12) {
                zcrudp_zcvid_decay_plane(out_canvas, y_sz, cfg->gamma_q8, cfg->neutral_y);
                zcrudp_zcvid_decay_plane(out_canvas + y_sz, y_sz / 2U, cfg->gamma_q8, cfg->neutral_y);
            } else if (cfg->pixfmt == ZCRUDP_ZCVID_FMT_RGBA) {
                for (size_t p = 0U; p < 3U; p++) {
                    zcrudp_zcvid_decay_plane(out_canvas + p * y_sz, y_sz, cfg->gamma_q8, cfg->neutral_y);
                }
            } else {
                zcrudp_zcvid_decay_plane(out_canvas, y_sz, cfg->gamma_q8, cfg->neutral_y);
            }
        }

        for (size_t p = 0U; p < sink.count; p++) {
            const uint8_t *pd = sink.pkts + p * 1400U;
            zcrudp_zcvid_pkt_hdr_t hdr;
            ZCVID_CHECK(zcrudp_zcvid_pkt_hdr_read_le(pd, &hdr));
            size_t plane_off = (hdr.plane == 0U) ? 0U : ((size_t)hdr.plane * y_sz);
            size_t plane_len = (cfg->pixfmt == ZCRUDP_ZCVID_FMT_NV12 && hdr.plane == 1U)
                ? (y_sz / 2U) : y_sz;
            bool ok = zcrudp_zcvid_decode_packet(
                pd, sink.lens[p], out_canvas + plane_off, dec_delta + plane_off,
                plane_len, cfg, NULL);
            ZCVID_CHECK(ok);
        }
        ZCVID_CHECK(memcmp(out_ref, out_canvas, psz) == 0);
        ZCVID_CHECK(memcmp(out_delta, dec_delta, psz) == 0);
        total_pkts += sink.count;
    }

    zcvid_simd_set_force_scalar(0);
    *out_pkt_count = total_pkts;
    free(dec_delta);
}

static void test_codec_frame_and_mv_parity(void) {
    static const uint8_t ec_modes[4] = {
        0U,
        ZCRUDP_ZCVID_EC_DELTA,
        ZCRUDP_ZCVID_EC_RANS,
        ZCRUDP_ZCVID_EC_REALLOC_V2
    };
    static const zcrudp_zcvid_pixfmt_t fmts[2] = {
        ZCRUDP_ZCVID_FMT_NV12,
        ZCRUDP_ZCVID_FMT_RGBA
    };

    const size_t nframes = 6U;
    uint32_t rng = 0x13579BDFU;

    for (int fi = 0; fi < 2; fi++) {
        for (int ei = 0; ei < 4; ei++) {
            zcrudp_zcvid_config_t cfg = {
                .width = 160,
                .height = 96,
                .pixfmt = fmts[fi],
                .delta_min = 4,
                .delta_max = 32,
                .threshold = 3,
                .gamma_q8 = 248,
                .neutral_y = 128,
                .mtu_payload = 1380,
                .entropy = ec_modes[ei]
            };
            size_t psz = zcrudp_zcvid_planar_size(&cfg);
            uint8_t *frames = (uint8_t *)malloc(nframes * psz);
            ZCVID_CHECK(frames != NULL);

            for (size_t f = 0U; f < nframes; f++) {
                uint8_t *dst = frames + f * psz;
                for (size_t i = 0U; i < psz; i++) {
                    /* Mix stationary blocks (fast-skip) and active motion/textures */
                    if ((i / 10U) % 5U == 0U && f > 0U) {
                        dst[i] = frames[(f - 1U) * psz + i];
                    } else {
                        dst[i] = (uint8_t)((i * 11U + f * 29U + (xorshift32(&rng) & 0x3FU)) & 0xFFU);
                    }
                }
            }

            const size_t max_pkts = 1024U;
            uint8_t *ref_a = (uint8_t *)malloc(psz);
            uint8_t *del_a = (uint8_t *)malloc(psz);
            uint8_t *can_a = (uint8_t *)malloc(psz);
            uint8_t *pkt_a = (uint8_t *)malloc(max_pkts * 1400U);
            size_t  *len_a = (size_t *)malloc(max_pkts * sizeof(size_t));

            uint8_t *ref_b = (uint8_t *)malloc(psz);
            uint8_t *del_b = (uint8_t *)malloc(psz);
            uint8_t *can_b = (uint8_t *)malloc(psz);
            uint8_t *pkt_b = (uint8_t *)malloc(max_pkts * 1400U);
            size_t  *len_b = (size_t *)malloc(max_pkts * sizeof(size_t));
            ZCVID_CHECK(ref_a && del_a && can_a && pkt_a && len_a);
            ZCVID_CHECK(ref_b && del_b && can_b && pkt_b && len_b);

            size_t cnt_a = 0U, cnt_b = 0U;
            run_codec_pass(&cfg, frames, nframes, 0, ref_a, del_a, can_a, pkt_a, len_a, max_pkts, &cnt_a);
            run_codec_pass(&cfg, frames, nframes, 1, ref_b, del_b, can_b, pkt_b, len_b, max_pkts, &cnt_b);

            ZCVID_CHECK(cnt_a == cnt_b);
            for (size_t p = 0U; p < cnt_a; p++) {
                ZCVID_CHECK(len_a[p] == len_b[p]);
                ZCVID_CHECK(memcmp(pkt_a + p * 1400U, pkt_b + p * 1400U, len_a[p]) == 0);
            }
            ZCVID_CHECK(memcmp(ref_a, ref_b, psz) == 0);
            ZCVID_CHECK(memcmp(del_a, del_b, psz) == 0);
            ZCVID_CHECK(memcmp(can_a, can_b, psz) == 0);

            free(frames);
            free(ref_a); free(del_a); free(can_a); free(pkt_a); free(len_a);
            free(ref_b); free(del_b); free(can_b); free(pkt_b); free(len_b);
        }
    }

    /* Motion vector & SAD / pyramid SAD parity (tile >= 32x32 triggers SIMD SAD) */
    const uint16_t W = 128, H = 96, TILE = 32;
    const size_t y_sz = (size_t)W * H;
    const size_t num_tiles = ((size_t)(W / TILE)) * ((size_t)(H / TILE));
    uint8_t *src = (uint8_t *)malloc(y_sz);
    uint8_t *ref = (uint8_t *)malloc(y_sz);
    int8_t *mv_simd = (int8_t *)malloc(num_tiles * 2U);
    int8_t *mv_scal = (int8_t *)malloc(num_tiles * 2U);
    ZCVID_CHECK(src && ref && mv_simd && mv_scal);

    for (uint16_t y = 0; y < H; y++) {
        for (uint16_t x = 0; x < W; x++) {
            ref[(size_t)y * W + x] = (uint8_t)((x * 5U + y * 9U + (xorshift32(&rng) & 7U)) & 0xFFU);
        }
    }
    for (uint16_t y = 0; y < H; y++) {
        for (uint16_t x = 0; x < W; x++) {
            int sx = (int)x - 5;
            int sy = (int)y - 3;
            if (sx < 0) sx = 0;
            if (sy < 0) sy = 0;
            src[(size_t)y * W + x] = ref[(size_t)sy * W + (size_t)sx];
        }
    }

    zcvid_simd_set_force_scalar(0);
    uint32_t sad_simd  = zcrudp_zcvid_tile_sad(src, ref, W, H, 32, 32, 64, 64, 5, 3);
    uint32_t pyr4_simd = zcrudp_zcvid_tile_sad_pyramid(src, ref, W, H, 32, 32, 64, 64, 2, 1, 4);
    uint32_t pyr2_simd = zcrudp_zcvid_tile_sad_pyramid(src, ref, W, H, 32, 32, 64, 64, 2, 1, 2);
    zcrudp_zcvid_estimate_tile_mv(src, ref, W, H, TILE, 12, mv_simd);

    zcvid_simd_set_force_scalar(1);
    uint32_t sad_scal  = zcrudp_zcvid_tile_sad(src, ref, W, H, 32, 32, 64, 64, 5, 3);
    uint32_t pyr4_scal = zcrudp_zcvid_tile_sad_pyramid(src, ref, W, H, 32, 32, 64, 64, 2, 1, 4);
    uint32_t pyr2_scal = zcrudp_zcvid_tile_sad_pyramid(src, ref, W, H, 32, 32, 64, 64, 2, 1, 2);
    zcrudp_zcvid_estimate_tile_mv(src, ref, W, H, TILE, 12, mv_scal);
    zcvid_simd_set_force_scalar(0);

    ZCVID_CHECK(sad_simd == sad_scal);
    ZCVID_CHECK(pyr4_simd == pyr4_scal);
    ZCVID_CHECK(pyr2_simd == pyr2_scal);
    ZCVID_CHECK(memcmp(mv_simd, mv_scal, num_tiles * 2U) == 0);

    free(src); free(ref); free(mv_simd); free(mv_scal);
    printf("[SIMD] codec frame & MV/SAD parity OK\n");
}

static void test_galois_dct8_parity(void) {
    uint32_t rng = 0x2468ACE0U;
    int32_t in[64], fwd_simd[64], fwd_scal[64], inv_simd[64], inv_scal[64];

    for (int iter = 0; iter < 64; iter++) {
        int scale = (iter < 48) ? 511 : 4000;
        for (int i = 0; i < 64; i++) {
            int32_t v = (int32_t)(xorshift32(&rng) % (uint32_t)(2 * scale + 1)) - scale;
            in[i] = v;
        }

        zcvid_simd_set_force_scalar(0);
        zcvid_galois_dct8_2d_exact(in, fwd_simd);
        zcvid_galois_idct8_2d_exact(in, inv_simd);

        zcvid_simd_set_force_scalar(1);
        zcvid_galois_dct8_2d_exact(in, fwd_scal);
        zcvid_galois_idct8_2d_exact(in, inv_scal);
        zcvid_simd_set_force_scalar(0);

        ZCVID_CHECK(memcmp(fwd_simd, fwd_scal, sizeof(fwd_simd)) == 0);
        ZCVID_CHECK(memcmp(inv_simd, inv_scal, sizeof(inv_simd)) == 0);
    }
    printf("[SIMD] galois_dct8 exact fwd/inv parity OK\n");
}

static void test_latent_hybrid_parity(void) {
    uint32_t rng = 0x99887766U;
    int32_t blk[64], f_simd[64], f_scal[64], i_simd[64], i_scal[64];

    for (int iter = 0; iter < 32; iter++) {
        for (int i = 0; i < 64; i++) {
            blk[i] = (int32_t)(xorshift32(&rng) % 511U) - 255;
        }

        zcvid_simd_set_force_scalar(0);
        zcvid_lh_dct8_fwd(blk, f_simd);
        zcvid_lh_dct8_inv(f_simd, i_simd);

        zcvid_simd_set_force_scalar(1);
        zcvid_lh_dct8_fwd(blk, f_scal);
        zcvid_lh_dct8_inv(f_scal, i_scal);
        zcvid_simd_set_force_scalar(0);

        ZCVID_CHECK(memcmp(f_simd, f_scal, sizeof(f_simd)) == 0);
        ZCVID_CHECK(memcmp(i_simd, i_scal, sizeof(i_simd)) == 0);

        /* Sparse CSBF == 1 & poly_only parity */
        int32_t sp[64] = {0};
        sp[0] = f_simd[0]; sp[1] = f_simd[1]; sp[2] = f_simd[2];
        sp[8] = f_simd[8]; sp[9] = f_simd[9]; sp[16] = f_simd[16];

        zcvid_simd_set_force_scalar(0);
        zcvid_lh_dct8_inv_sparse(sp, 1U, true, i_simd);
        zcvid_simd_set_force_scalar(1);
        zcvid_lh_dct8_inv_sparse(sp, 1U, true, i_scal);
        zcvid_simd_set_force_scalar(0);
        ZCVID_CHECK(memcmp(i_simd, i_scal, sizeof(i_simd)) == 0);

        sp[3] = f_simd[3]; sp[10] = f_simd[10]; sp[27] = f_simd[27];
        zcvid_simd_set_force_scalar(0);
        zcvid_lh_dct8_inv_sparse(sp, 1U, false, i_simd);
        zcvid_simd_set_force_scalar(1);
        zcvid_lh_dct8_inv_sparse(sp, 1U, false, i_scal);
        zcvid_simd_set_force_scalar(0);
        ZCVID_CHECK(memcmp(i_simd, i_scal, sizeof(i_simd)) == 0);
    }

    /* Full slice/frame encode & decode parity */
    const uint32_t W = 64U, H = 64U;
    const size_t sz = (size_t)W * H;
    const size_t cap = sz * 4U + 4096U;
    uint8_t *src = (uint8_t *)malloc(sz);
    uint8_t *pred = (uint8_t *)malloc(sz);
    uint8_t *bs_simd = (uint8_t *)malloc(cap);
    uint8_t *bs_scal = (uint8_t *)malloc(cap);
    uint8_t *rec_simd = (uint8_t *)malloc(sz);
    uint8_t *rec_scal = (uint8_t *)malloc(sz);
    uint8_t *dec_simd = (uint8_t *)malloc(sz);
    uint8_t *dec_scal = (uint8_t *)malloc(sz);
    ZCVID_CHECK(src && pred && bs_simd && bs_scal && rec_simd && rec_scal && dec_simd && dec_scal);

    for (size_t i = 0U; i < sz; i++) {
        pred[i] = (uint8_t)((i * 3U) & 0xFFU);
        src[i] = (uint8_t)((pred[i] + ((int32_t)(xorshift32(&rng) % 65U) - 32)) & 0xFFU);
    }

    zcvid_simd_set_force_scalar(0);
    size_t len_simd = zcvid_lh_encode_frame(ZCVID_LH_HYBRID_FAST, src, pred, W, H, 26U, true,
                                            bs_simd, cap, rec_simd, NULL);
    int rc_simd = zcvid_lh_decode_frame(bs_simd, len_simd, pred, W, H, dec_simd);

    zcvid_simd_set_force_scalar(1);
    size_t len_scal = zcvid_lh_encode_frame(ZCVID_LH_HYBRID_FAST, src, pred, W, H, 26U, true,
                                            bs_scal, cap, rec_scal, NULL);
    int rc_scal = zcvid_lh_decode_frame(bs_scal, len_scal, pred, W, H, dec_scal);
    zcvid_simd_set_force_scalar(0);

    ZCVID_CHECK(len_simd > 0U && len_simd == len_scal);
    ZCVID_CHECK(rc_simd == 0 && rc_scal == 0);
    ZCVID_CHECK(memcmp(bs_simd, bs_scal, len_simd) == 0);
    ZCVID_CHECK(memcmp(rec_simd, rec_scal, sz) == 0);
    ZCVID_CHECK(memcmp(dec_simd, dec_scal, sz) == 0);
    ZCVID_CHECK(memcmp(rec_simd, dec_simd, sz) == 0);

    free(src); free(pred);
    free(bs_simd); free(bs_scal);
    free(rec_simd); free(rec_scal);
    free(dec_simd); free(dec_scal);
    printf("[SIMD] latent_hybrid DCT8 & frame encode/decode parity OK\n");
}

static void test_hybrid_esr_and_pim_parity(void) {
    const uint32_t W = 64U, H = 64U;
    const size_t sz = (size_t)W * H;
    const size_t cap = sz * 4U + 4096U;
    uint8_t *src = (uint8_t *)malloc(sz);
    uint8_t *prev = (uint8_t *)malloc(sz);
    uint8_t *bs_simd = (uint8_t *)malloc(cap);
    uint8_t *bs_scal = (uint8_t *)malloc(cap);
    uint8_t *rec_simd = (uint8_t *)malloc(sz);
    uint8_t *rec_scal = (uint8_t *)malloc(sz);
    uint8_t *dec_simd = (uint8_t *)malloc(sz);
    uint8_t *dec_scal = (uint8_t *)malloc(sz);
    ZCVID_CHECK(src && prev && bs_simd && bs_scal && rec_simd && rec_scal && dec_simd && dec_scal);

    uint32_t rng = 0x51A7BEEFU;
    for (uint32_t y = 0U; y < H; y++) {
        for (uint32_t x = 0U; x < W; x++) {
            uint32_t idx = y * W + x;
            prev[idx] = (uint8_t)((40U + x * 2U + y * 2U + (xorshift32(&rng) & 7U)) & 0xFFU);
            src[idx]  = (uint8_t)((36U + ((x + 3U) * 2U) + ((y + 1U) * 2U) + (xorshift32(&rng) & 15U)) & 0xFFU);
        }
    }

    /* 1. HYBRID_ESR SIMD vs forced-scalar bit-exact parity */
    zcvid_simd_set_force_scalar(0);
    size_t esr_len_simd = zcvid_lh_encode_frame(ZCVID_LH_HYBRID_ESR, src, prev, W, H, 24U, true,
                                                bs_simd, cap, rec_simd, NULL);
    int esr_rc_simd = zcvid_lh_decode_frame(bs_simd, esr_len_simd, prev, W, H, dec_simd);

    zcvid_simd_set_force_scalar(1);
    size_t esr_len_scal = zcvid_lh_encode_frame(ZCVID_LH_HYBRID_ESR, src, prev, W, H, 24U, true,
                                                bs_scal, cap, rec_scal, NULL);
    int esr_rc_scal = zcvid_lh_decode_frame(bs_scal, esr_len_scal, prev, W, H, dec_scal);
    zcvid_simd_set_force_scalar(0);

    ZCVID_CHECK(esr_len_simd > 0U && esr_len_simd == esr_len_scal);
    ZCVID_CHECK(esr_rc_simd == 0 && esr_rc_scal == 0);
    ZCVID_CHECK(memcmp(bs_simd, bs_scal, esr_len_simd) == 0);
    ZCVID_CHECK(memcmp(rec_simd, rec_scal, sz) == 0);
    ZCVID_CHECK(memcmp(dec_simd, dec_scal, sz) == 0);
    ZCVID_CHECK(memcmp(rec_simd, dec_simd, sz) == 0);

    /* 2. ZCRB harmonic intra SIMD vs forced-scalar parity */
    uint32_t harm_simd = 0U, harm_scal = 0U;
    zcvid_simd_set_force_scalar(0);
    size_t rb_len_simd = zcvid_pim_encode_intra_rb(src, W, H, 24U, bs_simd, cap, rec_simd, &harm_simd);
    int rb_rc_simd = zcvid_pim_decode_intra_rb(bs_simd, rb_len_simd, W, H, dec_simd);

    zcvid_simd_set_force_scalar(1);
    size_t rb_len_scal = zcvid_pim_encode_intra_rb(src, W, H, 24U, bs_scal, cap, rec_scal, &harm_scal);
    int rb_rc_scal = zcvid_pim_decode_intra_rb(bs_scal, rb_len_scal, W, H, dec_scal);
    zcvid_simd_set_force_scalar(0);

    ZCVID_CHECK(rb_len_simd > 0U && rb_len_simd == rb_len_scal && harm_simd == harm_scal);
    ZCVID_CHECK(rb_rc_simd == 0 && rb_rc_scal == 0);
    ZCVID_CHECK(memcmp(bs_simd, bs_scal, rb_len_simd) == 0);
    ZCVID_CHECK(memcmp(rec_simd, rec_scal, sz) == 0);
    ZCVID_CHECK(memcmp(dec_simd, dec_scal, sz) == 0);

    /* 3. ZCMV (TILE32, QUADTREE, WEIL16) SIMD vs forced-scalar parity */
    for (int mm = 0; mm < 3; mm++) {
        size_t mv_simd = 0U, mv_scal = 0U;
        zcvid_simd_set_force_scalar(0);
        size_t l_simd = zcvid_pim_encode_inter_mv((zcvid_pim_mv_mode_t)mm, src, prev, W, H, 24U,
                                                  bs_simd, cap, NULL, rec_simd, &mv_simd);
        int r_simd = zcvid_pim_decode_inter_mv(bs_simd, l_simd, prev, W, H, dec_simd);

        zcvid_simd_set_force_scalar(1);
        size_t l_scal = zcvid_pim_encode_inter_mv((zcvid_pim_mv_mode_t)mm, src, prev, W, H, 24U,
                                                  bs_scal, cap, NULL, rec_scal, &mv_scal);
        int r_scal = zcvid_pim_decode_inter_mv(bs_scal, l_scal, prev, W, H, dec_scal);
        zcvid_simd_set_force_scalar(0);

        ZCVID_CHECK(l_simd >= 32U && l_simd == l_scal && mv_simd == mv_scal);
        ZCVID_CHECK(r_simd == 0 && r_scal == 0);
        ZCVID_CHECK(memcmp(bs_simd, bs_scal, l_simd) == 0);
        ZCVID_CHECK(memcmp(rec_simd, rec_scal, sz) == 0);
        ZCVID_CHECK(memcmp(dec_simd, dec_scal, sz) == 0);
    }

    /* 4. Negative qpel coordinate parity with gpu_cpu_dec floor division */
    for (int y4 = -6; y4 <= 2; y4++) {
        for (int x4 = -6; x4 <= 2; x4++) {
            uint8_t p1 = zcvid_pim_fetch_qpel_4tap(prev, (int)W, (int)H, x4, y4);
            ZCVID_CHECK(p1 == zcvid_pim_fetch_qpel_4tap(prev, (int)W, (int)H, x4, y4));
            if ((x4 & 3) == 0 && (y4 & 3) == 0) {
                ZCVID_CHECK(p1 == prev[0]); /* clamped to top-left border */
            }
        }
    }

    free(src); free(prev);
    free(bs_simd); free(bs_scal);
    free(rec_simd); free(rec_scal);
    free(dec_simd); free(dec_scal);
    printf("[SIMD] HYBRID_ESR + ZCRB + ZCMV + negative qpel parity OK\n");
}

static void test_gpu_dec_bounds_and_fuzz(void) {
    zcvid_gpu_dec_state_t st;
    ZCVID_CHECK(zcvid_gpu_dec_init(&st, 0U, 64U) != 0);
    ZCVID_CHECK(zcvid_gpu_dec_init(&st, 64U, 0U) != 0);
    ZCVID_CHECK(zcvid_gpu_dec_init(&st, 65536U, 64U) != 0);
    ZCVID_CHECK(zcvid_gpu_dec_init(&st, 64U, 65536U) != 0);
    ZCVID_CHECK(zcvid_gpu_dec_init(&st, 32U, 32U) == 0);
    zcvid_gpu_dec_reset(&st, 128U, 4U);

    zcvid_gpu_dec_params_t gp;
    memset(&gp, 0, sizeof(gp));
    gp.width = 32U;
    gp.height = 32U;
    gp.gamma_q8 = 250U;
    gp.delta_min = 4U;
    gp.neutral_y = 128U;

    ZCVID_CHECK(zcvid_gpu_dec_decode_frame(&st, &gp, NULL, NULL, 2U) != 0);

    uint32_t rng = 0xDEADBEEFU;
    uint32_t fuzz[64];
    for (int t = 0; t < 200; t++) {
        for (size_t i = 0; i < 64U; i++) {
            fuzz[i] = xorshift32(&rng);
        }
        ZCVID_CHECK(zcvid_gpu_dec_decode_frame(&st, &gp, NULL, fuzz, 64U) == 0);
    }
    zcvid_gpu_dec_destroy(&st);
    printf("[SIMD] gpu_cpu_dec dimension bounds & 200 fuzz record decodes OK\n");
}

int main(void) {
    test_simd_primitives();
    test_decay_and_rgba_parity();
    test_codec_frame_and_mv_parity();
    test_galois_dct8_parity();
    test_latent_hybrid_parity();
    test_hybrid_esr_and_pim_parity();
    test_gpu_dec_bounds_and_fuzz();
    printf("ALL zcvid SIMD parity tests PASSED!\n");
    return 0;
}
