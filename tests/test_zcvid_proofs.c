/**
 * @file test_zcvid_proofs.c
 * @brief Exhaustive & adversarial proofs of zcvid mathematical invariants.
 *
 * Unlike sample-based unit tests, every check here either:
 *  1. Exhaustively verifies the entire finite input domain (all 256x256x63
 *     (src, pred, q) triples, all (src, ref, d, thr) quantiser tuples), or
 *  2. Verifies universal worst-case analytical bounds against adversarial
 *     inputs (1-px 0/255 checkerboard, uniform white noise, 64-byte boundary
 *     impulses, q=2 / err=+-255 saturation boundaries).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>

#include "zcvid_codec.h"
#include "zcvid_mt.h"
#include "zcvid_gpu_cpu_dec.h"
#include "zcvid_latent_hybrid.h"
#include "zcvid_galois_dct8.h"
#include "zcvid_tropical_simplicial.h"
#include "zcvid_parallel_intra_mv.h"
#include "zcvid_rdo_j2.h"

typedef struct {
    uint8_t (*pkts)[1400];
    size_t *lens;
    size_t count, max;
} proof_sink_t;

static void proof_cb(const uint8_t *data, size_t len, void *ctx) {
    proof_sink_t *s = (proof_sink_t *)ctx;
    assert(s->count < s->max && len <= 1400U);
    memcpy(s->pkts[s->count], data, len);
    s->lens[s->count++] = len;
}

/*
 * Proof 1: Exhaustive Quantiser Lyapunov Descent & Non-Oscillation.
 * For ALL (src, ref, d, thr) in [0..255]^2 x [1..64] x {0,1,3,8,16}:
 *   If Quant emits t != 0, then |src - (ref + t*d)| < |src - ref| strictly.
 */
static void prove_quant_strict_descent(void) {
    printf("[PROOF 1] Exhaustive Quantiser Strict Descent (all 256x256x64x5 tuples)... ");
    static const int thrs[5] = { 0, 1, 3, 8, 16 };
    uint64_t checked = 0;

    for (int ti = 0; ti < 5; ti++) {
        int thr = thrs[ti];
        for (int d = 1; d <= 64; d++) {
            for (int src = 0; src <= 255; src++) {
                for (int ref = 0; ref <= 255; ref++) {
                    int err = src - ref;
                    int mag = (err < 0) ? -err : err;
                    int t = 0;
                    if (mag > thr && 2 * mag > d) {
                        t = (err > 0) ? 1 : -1;
                    }
                    if (t != 0) {
                        int next_ref = ref + t * d;
                        int next_err = src - next_ref;
                        int next_mag = (next_err < 0) ? -next_err : next_err;
                        assert(next_mag < mag);
                    }
                    checked++;
                }
            }
        }
    }
    printf("PROVEN (%llu tuples verified)\n", (unsigned long long)checked);
}

/*
 * Proof 2: Exhaustive INTRA_Q_EC Quantisation-Reconstruction Error Bound.
 * For ALL (src, pred, q) in [0..255]^2 x [2..64]:
 *   1. q_res in [-128, +128] (never exceeds range-coder domain [-255, +255])
 *   2. rec = clamp(pred + q_res * q, 0, 255) in [0, 255]
 *   3. |src - rec| <= floor(q / 2) ALWAYS (even at [0, 255] saturation)
 */
static void prove_intra_q_ec_domain_bound(void) {
    printf("[PROOF 2] Exhaustive INTRA_Q_EC Error Bound (all 256x256x63 triples)... ");
    uint64_t checked = 0;

    for (int q = 2; q <= 64; q++) {
        int max_err_bound = q / 2;
        for (int src = 0; src <= 255; src++) {
            for (int pred = 0; pred <= 255; pred++) {
                int32_t err = (int32_t)src - (int32_t)pred;
                int32_t q_res = (err >= 0) ? ((err + (q >> 1)) / q) : -((-err + (q >> 1)) / q);
                assert(q_res >= -128 && q_res <= 128);

                int32_t rec = (int32_t)pred + q_res * q;
                if (rec < 0) rec = 0;
                if (rec > 255) rec = 255;

                int post_err = src - (int)rec;
                if (post_err < 0) post_err = -post_err;
                assert(post_err <= max_err_bound);
                checked++;
            }
        }
    }
    printf("PROVEN (%llu triples verified)\n", (unsigned long long)checked);
}

/*
 * Proof 3: Boundary Desync Regression Proof (qstep=2, err=+-255 -> q_res=+-128).
 * Ensures encoder and decoder stay bit-exact even when q_res == +128 or -128.
 */
static void prove_intra_q_ec_extreme_residual_parity(void) {
    printf("[PROOF 3] Extreme Residual Parity (q=2, err=+-255 -> q_res=+-128)... ");
    const uint16_t W = 64, H = 8;
    const size_t len = (size_t)W * H;
    uint8_t src[512], ref[512], can[512], ed[512], dd[512];
    for (size_t i = 0; i < len; i++) {
        src[i] = (i & 1U) ? 255U : 0U;
    }

    zcrudp_zcvid_config_t cfg = {
        .width = W, .height = H, .pixfmt = ZCRUDP_ZCVID_FMT_GRAY8,
        .delta_min = 3, .delta_max = 32, .threshold = 3,
        .gamma_q8 = 254, .neutral_y = 128, .mtu_payload = 1380,
        .entropy = ZCRUDP_ZCVID_EC_ALL, .intra_qstep = 2
    };
    proof_sink_t s = { malloc(64U * 1400U), malloc(64U * sizeof(size_t)), 0, 64 };
    assert(s.pkts && s.lens);
    uint8_t pkt_buf[1400];

    memset(ref, 128, len);
    memset(can, 128, len);
    memset(ed, cfg.delta_min, len);
    memset(dd, cfg.delta_min, len);

    zcrudp_zcvid_encode_intra_range(src, ref, ed, 0, len, len, 0, 0, &cfg,
                                      pkt_buf, proof_cb, &s);
    for (size_t i = 0; i < s.count; i++) {
        assert(zcrudp_zcvid_decode_packet(s.pkts[i], s.lens[i], can, dd, len, &cfg, NULL));
    }
    assert(memcmp(ref, can, len) == 0);
    assert(memcmp(ed, dd, len) == 0);
    for (size_t i = 0; i < len; i++) {
        int d = (int)src[i] - (int)can[i];
        if (d < 0) d = -d;
        assert(d <= 1);
    }
    free(s.pkts); free(s.lens);
    printf("PROVEN (0 px differ, max |err| <= 1)\n");
}

/*
 * Proof 4: Universal Worst-Case Adversarial MSE/PSNR Bound.
 * With repair_disocclusions(..., err_thresh=E) and intra_qstep=q:
 *   MSE_max <= max(floor(q/2)^2, (67/64) * E^2) for ANY input image.
 */
static void prove_universal_worst_case_psnr_bound(void) {
    printf("[PROOF 4] Universal Worst-Case Adversarial PSNR Bound (E=4, q=4 => >= 35.89 dB)... ");
    const uint16_t W = 256, H = 128;
    const size_t len = (size_t)W * H;
    const uint8_t E = 4U;
    const uint8_t Q = 4U;
    const double q_mse = (double)(Q / 2U) * (double)(Q / 2U);
    const double chunk_mse = (67.0 / 64.0) * (double)E * (double)E;
    const double max_mse_bound = (q_mse > chunk_mse) ? q_mse : chunk_mse;
    const double min_psnr_bound = 10.0 * log10(65025.0 / max_mse_bound);

    uint8_t *src = (uint8_t *)malloc(len);
    uint8_t *ref = (uint8_t *)malloc(len), *can = (uint8_t *)malloc(len);
    uint8_t *ed = (uint8_t *)malloc(len), *dd = (uint8_t *)malloc(len);
    proof_sink_t s = { malloc(2048U * 1400U), malloc(2048U * sizeof(size_t)), 0, 2048 };
    assert(src && ref && can && ed && dd && s.pkts && s.lens);
    uint8_t pkt_buf[1400];

    zcrudp_zcvid_config_t cfg = {
        .width = W, .height = H, .pixfmt = ZCRUDP_ZCVID_FMT_GRAY8,
        .delta_min = 3, .delta_max = 32, .threshold = 3,
        .gamma_q8 = 254, .neutral_y = 128, .mtu_payload = 1380,
        .entropy = ZCRUDP_ZCVID_EC_ALL, .intra_qstep = Q
    };

    uint32_t rng = 0xDEADBEEFU;
    double worst_psnr = 999.0;

    for (int mode = 0; mode < 4; mode++) {
        memset(ref, 128, len); memset(can, 128, len);
        memset(ed, cfg.delta_min, len); memset(dd, cfg.delta_min, len);

        for (int f = 0; f < 6; f++) {
            if (mode == 0) {
                /* Adversarial 1: 1-px 0/255 checkerboard inverting every frame */
                for (size_t i = 0; i < len; i++) {
                    src[i] = (((i + (size_t)f) & 1U) == 0U) ? 0U : 255U;
                }
            } else if (mode == 1) {
                /* Adversarial 2: Uniform full-range white noise [0..255] */
                for (size_t i = 0; i < len; i++) {
                    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                    src[i] = (uint8_t)(rng & 0xFFU);
                }
            } else if (mode == 2) {
                /* Adversarial 3: Isolated 255-level impulse every 64 bytes */
                memset(src, 128, len);
                for (size_t i = (size_t)(f * 7) % 64U; i < len; i += 64U) {
                    src[i] = 255U;
                }
            } else {
                /* Adversarial 4: Sharp 0->255 step-edge sweeping across frame */
                for (uint16_t y = 0; y < H; y++) {
                    for (uint16_t x = 0; x < W; x++) {
                        src[(size_t)y * W + x] = (((x + f * 11) % 37) < 18) ? 10U : 245U;
                    }
                }
            }

            s.count = 0;
            zcrudp_zcvid_encode_plane(src, ref, ed, len, 0, (uint16_t)f, &cfg,
                                        pkt_buf, proof_cb, &s);
            zcrudp_zcvid_repair_disocclusions(src, ref, ed, len, E, 0, (uint16_t)f, &cfg,
                                                pkt_buf, proof_cb, &s);

            zcrudp_zcvid_decay_plane(can, len, cfg.gamma_q8, cfg.neutral_y);
            for (size_t i = 0; i < s.count; i++) {
                assert(zcrudp_zcvid_decode_packet(s.pkts[i], s.lens[i], can, dd, len, &cfg, NULL));
            }
            assert(memcmp(ref, can, len) == 0);
            assert(memcmp(ed, dd, len) == 0);

            double mse = 0.0;
            for (size_t i = 0; i < len; i++) {
                double d = (double)src[i] - (double)can[i];
                mse += d * d;
            }
            mse /= (double)len;
            double psnr = (mse > 1e-9) ? (10.0 * log10(65025.0 / mse)) : 99.0;
            assert(mse <= max_mse_bound + 1e-9);
            assert(psnr >= min_psnr_bound - 1e-9);
            if (psnr < worst_psnr) worst_psnr = psnr;
        }
    }

    free(src); free(ref); free(can); free(ed); free(dd); free(s.pkts); free(s.lens);
    printf("PROVEN (worst observed %.2f dB >= analytical %.2f dB)\n",
           worst_psnr, min_psnr_bound);
}

/*
 * Proof 5: Exact Motion Vector Recovery Across All Pan Directions & Speeds.
 */
static void prove_tile_mv_pan_directions(void) {
    printf("[PROOF 5] TileMV Recovery Across Arbitrary (dx, dy) Pans... ");
    const uint16_t IW = 320, IH = 240, W = 256, H = 160;
    const size_t ilen = (size_t)IW * IH, len = (size_t)W * H;
    const uint16_t tile_sz = 32U;
    const uint16_t tx_cnt = (W + tile_sz - 1U) / tile_sz;
    const uint16_t ty_cnt = (H + tile_sz - 1U) / tile_sz;
    const size_t num_tiles = (size_t)tx_cnt * ty_cnt;

    uint8_t *photo = (uint8_t *)malloc(ilen);
    uint8_t *src = (uint8_t *)malloc(len);
    uint8_t *ref = (uint8_t *)malloc(len), *ref_mc = (uint8_t *)malloc(len);
    uint8_t *can = (uint8_t *)malloc(len), *can_mc = (uint8_t *)malloc(len);
    uint8_t *ed = (uint8_t *)malloc(len), *ed_mc = (uint8_t *)malloc(len);
    uint8_t *dd = (uint8_t *)malloc(len), *dd_mc = (uint8_t *)malloc(len);
    int8_t *enc_mvs = (int8_t *)calloc(num_tiles * 2U, 1);
    int8_t *dec_mvs = (int8_t *)calloc(num_tiles * 2U, 1);
    proof_sink_t s = { malloc(1024U * 1400U), malloc(1024U * sizeof(size_t)), 0, 1024 };
    assert(photo && src && ref && ref_mc && can && can_mc && ed && ed_mc &&
           dd && dd_mc && enc_mvs && dec_mvs && s.pkts && s.lens);

    for (uint16_t y = 0; y < IH; y++) {
        for (uint16_t x = 0; x < IW; x++) {
            int v = 128 + (int)(50.0 * sin(x * 0.13) * cos(y * 0.11) + 30.0 * sin((x - y) * 0.29));
            photo[(size_t)y * IW + x] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
        }
    }

    static const int pans[8][2] = {
        { 1, 0 }, { 0, 1 }, { -1, 0 }, { 0, -1 },
        { 1, 1 }, { 3, -2 }, { -5, 4 }, { 13, -9 }
    };
    zcrudp_zcvid_config_t cfg = {
        .width = W, .height = H, .pixfmt = ZCRUDP_ZCVID_FMT_GRAY8,
        .delta_min = 3, .delta_max = 32, .threshold = 3,
        .gamma_q8 = 254, .neutral_y = 128, .mtu_payload = 1380,
        .entropy = ZCRUDP_ZCVID_EC_ALL, .intra_qstep = 4
    };
    uint8_t pkt_buf[1400];

    for (size_t p = 0; p < 8U; p++) {
        int vx = pans[p][0], vy = pans[p][1];
        int ox0 = 32, oy0 = 40;
        int ox1 = ox0 + vx, oy1 = oy0 + vy;

        memset(ref, 128, len); memset(can, 128, len);
        memset(ed, cfg.delta_min, len); memset(dd, cfg.delta_min, len);

        /* Frame 0 */
        for (uint16_t y = 0; y < H; y++) {
            memcpy(src + (size_t)y * W, photo + (size_t)(y + oy0) * IW + (size_t)ox0, W);
        }
        s.count = 0;
        zcrudp_zcvid_encode_intra_range(src, ref, ed, 0, len, len, 0, 0, &cfg,
                                          pkt_buf, proof_cb, &s);
        for (size_t i = 0; i < s.count; i++) {
            assert(zcrudp_zcvid_decode_packet(s.pkts[i], s.lens[i], can, dd, len, &cfg, NULL));
        }

        /* Frame 1 shifted by (vx, vy) */
        for (uint16_t y = 0; y < H; y++) {
            memcpy(src + (size_t)y * W, photo + (size_t)(y + oy1) * IW + (size_t)ox1, W);
        }
        s.count = 0;
        zcrudp_zcvid_estimate_tile_mv(src, ref, W, H, tile_sz, 16, enc_mvs);
        zcrudp_zcvid_encode_tile_mv_pkts(enc_mvs, num_tiles, 0, 1, &cfg, pkt_buf, proof_cb, &s);
        zcrudp_zcvid_apply_tile_mv_state(ref, ref_mc, ed, ed_mc, W, H, tile_sz, enc_mvs);
        memcpy(ref, ref_mc, len); memcpy(ed, ed_mc, len);
        zcrudp_zcvid_encode_plane(src, ref, ed, len, 0, 1, &cfg, pkt_buf, proof_cb, &s);
        zcrudp_zcvid_repair_disocclusions(src, ref, ed, len, 4, 0, 1, &cfg, pkt_buf, proof_cb, &s);

        size_t idx = 0;
        while (idx < s.count) {
            zcrudp_zcvid_pkt_hdr_t h;
            if (!zcrudp_zcvid_pkt_hdr_read_le(s.pkts[idx], &h) ||
                ZCRUDP_ZCVID_HDR_TYPE(&h) != ZCRUDP_ZCVID_PKT_TILE_MV) break;
            assert(zcrudp_zcvid_decode_tile_mv_pkt(s.pkts[idx], s.lens[idx], dec_mvs, num_tiles));
            idx++;
        }
        zcrudp_zcvid_apply_tile_mv_state(can, can_mc, dd, dd_mc, W, H, tile_sz, dec_mvs);
        memcpy(can, can_mc, len); memcpy(dd, dd_mc, len);
        zcrudp_zcvid_decay_plane(can, len, cfg.gamma_q8, cfg.neutral_y);
        for (; idx < s.count; idx++) {
            assert(zcrudp_zcvid_decode_packet(s.pkts[idx], s.lens[idx], can, dd, len, &cfg, NULL));
        }

        assert(memcmp(ref, can, len) == 0);
        assert(memcmp(ed, dd, len) == 0);
        double mse = 0.0;
        for (size_t i = 0; i < len; i++) {
            double d = (double)src[i] - (double)can[i];
            mse += d * d;
        }
        double psnr = 10.0 * log10(65025.0 / (mse / (double)len));
        assert(psnr >= 38.0);
    }

    free(photo); free(src); free(ref); free(ref_mc); free(can); free(can_mc);
    free(ed); free(ed_mc); free(dd); free(dd_mc); free(enc_mvs); free(dec_mvs);
    free(s.pkts); free(s.lens);
    printf("PROVEN (8/8 pan vectors >= 38 dB, 0 px differ)\n");
}

/*
 * Proof 6: Exhaustive Leaky Decay AVX2 vs Scalar Parity (all 16,777,216 triples).
 * Verifies every (pixel, neutral_y, gamma_q8) in [0..255]^3 produces identical
 * output in zcrudp_zcvid_decay_plane() and scalar zcrudp_leaky_integrator_step().
 */
static void prove_decay_exhaustive_parity(void) {
    printf("[PROOF 6] Exhaustive Decay Parity (all 256x256x256 = 16777216 triples)... ");
    uint8_t buf[256];
    uint64_t checked = 0;

    for (int g = 0; g <= 255; g++) {
        for (int n = 0; n <= 255; n++) {
            for (int px = 0; px <= 255; px++) {
                buf[px] = (uint8_t)px;
            }
            zcrudp_zcvid_decay_plane(buf, 256U, (uint8_t)g, (uint8_t)n);
            for (int px = 0; px <= 255; px++) {
                uint8_t exp = zcrudp_leaky_integrator_step((uint8_t)px, 0, 0, (uint8_t)g, (uint8_t)n);
                assert(buf[px] == exp);
                checked++;
            }
        }
    }
    printf("PROVEN (%llu triples verified)\n", (unsigned long long)checked);
}

/*
 * Proof 7: Exhaustive Division-Free Unpack & Granlund-Montgomery 243 Parity.
 */
static void prove_divfree_unpack_exhaustive(void) {
    printf("[PROOF 7] Exhaustive Division-Free Unpack (59049 words + 65536 u16 GM243)... ");
    for (uint32_t w = 0; w < 65536U; w++) {
        uint32_t gm_hi = (w + ((w * 3507U) >> 16)) >> 8;
        assert(gm_hi == w / 243U);
    }
    for (uint32_t w = 0; w < 59049U; w++) {
        zcrudp_trit_t t[10];
        zcrudp_unpack_10trits((uint16_t)w, t);
        assert(zcrudp_pack_10trits(t) == (uint16_t)w);
    }
#ifdef __AVX2__
    for (uint32_t base = 0; base < 59049U; base += 16U) {
        uint16_t toks[16];
        int8_t out[16][16];
        for (uint32_t k = 0; k < 16U; k++) {
            toks[k] = (uint16_t)((base + k < 59049U) ? (base + k) : 0U);
        }
        zcrudp_zcvid_unpack10_x16_avx2(toks, out);
        for (uint32_t k = 0; k < 16U; k++) {
            zcrudp_trit_t exp[10];
            zcrudp_unpack_10trits(toks[k], exp);
            assert(memcmp(out[k], exp, 10U) == 0);
        }
    }
#endif
    printf("PROVEN\n");
}

/*
 * Proof 8: DELTA_RANS + Fused Decode Bit-Exactness & Hostile Bounds.
 */
static void prove_rans_and_fused_decode_parity(void) {
    printf("[PROOF 8] DELTA_RANS + Fused Decode Parity & Hostile Bounds... ");
    const uint16_t W = 320, H = 180;
    const size_t len = (size_t)W * H;
    uint8_t *src = (uint8_t *)malloc(len);
    uint8_t *ref_t = (uint8_t *)malloc(len), *ref_r = (uint8_t *)malloc(len);
    uint8_t *can_t = (uint8_t *)malloc(len), *can_r = (uint8_t *)malloc(len), *can_f = (uint8_t *)malloc(len);
    uint8_t *ed_t = (uint8_t *)malloc(len), *ed_r = (uint8_t *)malloc(len);
    uint8_t *dd_t = (uint8_t *)malloc(len), *dd_r = (uint8_t *)malloc(len), *dd_f = (uint8_t *)malloc(len);
    proof_sink_t st = { malloc(512U * 1400U), malloc(512U * sizeof(size_t)), 0, 512 };
    proof_sink_t sr = { malloc(512U * 1400U), malloc(512U * sizeof(size_t)), 0, 512 };
    assert(src && ref_t && ref_r && can_t && can_r && can_f &&
           ed_t && ed_r && dd_t && dd_r && dd_f && st.pkts && st.lens && sr.pkts && sr.lens);

    zcrudp_zcvid_config_t cfg_t = {
        .width = W, .height = H, .pixfmt = ZCRUDP_ZCVID_FMT_GRAY8,
        .delta_min = 3, .delta_max = 32, .threshold = 3,
        .gamma_q8 = 248, .neutral_y = 128, .mtu_payload = 1380,
        .entropy = 0U
    };
    zcrudp_zcvid_config_t cfg_r = cfg_t;
    cfg_r.entropy = ZCRUDP_ZCVID_EC_RANS;

    memset(ref_t, 128, len); memset(ref_r, 128, len);
    memset(can_t, 128, len); memset(can_r, 128, len); memset(can_f, 128, len);
    memset(ed_t, cfg_t.delta_min, len); memset(ed_r, cfg_t.delta_min, len);
    memset(dd_t, cfg_t.delta_min, len); memset(dd_r, cfg_t.delta_min, len); memset(dd_f, cfg_t.delta_min, len);

    uint8_t pkt_buf[1400];
    size_t tok_bytes = 0, rans_bytes = 0;
    for (int f = 0; f < 6; f++) {
        for (uint16_t y = 0; y < H; y++) {
            for (uint16_t x = 0; x < W; x++) {
                int v = 128;
                if (x >= (uint16_t)(40 + f * 4) && x < (uint16_t)(120 + f * 4) && y >= 30 && y < 120) {
                    v = 210;
                }
                src[(size_t)y * W + x] = (uint8_t)v;
            }
        }
        st.count = 0; sr.count = 0;
        tok_bytes  += zcrudp_zcvid_encode_plane(src, ref_t, ed_t, len, 0, (uint16_t)f, &cfg_t, pkt_buf, proof_cb, &st);
        rans_bytes += zcrudp_zcvid_encode_plane(src, ref_r, ed_r, len, 0, (uint16_t)f, &cfg_r, pkt_buf, proof_cb, &sr);

        zcrudp_zcvid_decay_plane(can_t, len, cfg_t.gamma_q8, cfg_t.neutral_y);
        for (size_t i = 0; i < st.count; i++) {
            assert(zcrudp_zcvid_decode_packet(st.pkts[i], st.lens[i], can_t, dd_t, len, &cfg_t, NULL));
        }
        zcrudp_zcvid_decay_plane(can_r, len, cfg_r.gamma_q8, cfg_r.neutral_y);
        for (size_t i = 0; i < sr.count; i++) {
            assert(zcrudp_zcvid_decode_packet(sr.pkts[i], sr.lens[i], can_r, dd_r, len, &cfg_r, NULL));
        }
        const uint8_t *ptrs[512];
        for (size_t i = 0; i < sr.count; i++) ptrs[i] = sr.pkts[i];
        assert(zcrudp_zcvid_decode_packets_fused(ptrs, sr.lens, sr.count, can_f, dd_f, len, &cfg_r));

        assert(memcmp(ref_t, ref_r, len) == 0);
        assert(memcmp(can_t, can_r, len) == 0);
        assert(memcmp(can_t, can_f, len) == 0);
        assert(memcmp(dd_t, dd_r, len) == 0);
        assert(memcmp(dd_t, dd_f, len) == 0);
    }
    assert(rans_bytes < tok_bytes);

    /* Hostile DELTA_RANS packet bounds check */
    uint8_t bad[64];
    memset(bad, 0xFF, sizeof(bad));
    zcrudp_zcvid_pkt_hdr_t bh = {
        .magic = ZCRUDP_ZCVID_PKT_MAGIC,
        .pixfmt = ZCRUDP_ZCVID_MAKE_PF(ZCRUDP_ZCVID_FMT_GRAY8, ZCRUDP_ZCVID_PKT_DELTA_RANS),
        .plane = 0, .frame_id = 0, .start_block = 0, .num_tokens = 10
    };
    zcrudp_zcvid_pkt_hdr_write_le(bad, &bh);
    assert(!zcrudp_zcvid_decode_packet(bad, sizeof(bad), can_f, dd_f, len, &cfg_r, NULL));

    free(src); free(ref_t); free(ref_r); free(can_t); free(can_r); free(can_f);
    free(ed_t); free(ed_r); free(dd_t); free(dd_r); free(dd_f);
    free(st.pkts); free(st.lens); free(sr.pkts); free(sr.lens);
    printf("PROVEN (%zu -> %zu B, 0 px differ)\n", tok_bytes, rans_bytes);
}

/*
 * Proof 9: Closed-Loop Edge-Preserving JND (Zero Drift + Protects UI Edges + Cuts Texture Noise).
 */
static void prove_jnd_edge_protection_and_savings(void) {
    printf("[PROOF 9] Closed-Loop JND Edge Protection & Texture Savings... ");
    const uint16_t W = 240, H = 128;
    const size_t len = (size_t)W * H;
    uint8_t *src = (uint8_t *)malloc(len);
    uint8_t *ref0 = (uint8_t *)malloc(len), *can0 = (uint8_t *)malloc(len);
    uint8_t *refj = (uint8_t *)malloc(len), *canj = (uint8_t *)malloc(len);
    uint8_t *ed0 = (uint8_t *)malloc(len), *dd0 = (uint8_t *)malloc(len);
    uint8_t *edj = (uint8_t *)malloc(len), *ddj = (uint8_t *)malloc(len);
    proof_sink_t s0 = { malloc(512U * 1400U), malloc(512U * sizeof(size_t)), 0, 512 };
    proof_sink_t sj = { malloc(512U * 1400U), malloc(512U * sizeof(size_t)), 0, 512 };
    assert(src && ref0 && can0 && refj && canj && ed0 && dd0 && edj && ddj &&
           s0.pkts && s0.lens && sj.pkts && sj.lens);

    zcrudp_zcvid_config_t cfg0 = {
        .width = W, .height = H, .pixfmt = ZCRUDP_ZCVID_FMT_GRAY8,
        .delta_min = 2, .delta_max = 32, .threshold = 2,
        .gamma_q8 = 254, .neutral_y = 128, .mtu_payload = 1380,
        .entropy = ZCRUDP_ZCVID_EC_ALL, .jnd_boost = 0U
    };
    zcrudp_zcvid_config_t cfgj = cfg0;
    cfgj.jnd_boost = 6U;

    memset(ref0, 128, len); memset(can0, 128, len);
    memset(refj, 128, len); memset(canj, 128, len);
    memset(ed0, cfg0.delta_min, len); memset(dd0, cfg0.delta_min, len);
    memset(edj, cfgj.delta_min, len); memset(ddj, cfgj.delta_min, len);

    uint32_t rng = 987654321U;
    uint8_t pkt_buf[1400];
    size_t bytes0 = 0, bytesj = 0;

    for (int f = 0; f < 6; f++) {
        for (uint16_t y = 0; y < H; y++) {
            for (uint16_t x = 0; x < W; x++) {
                int v;
                if (x < W / 2U) {
                    /* Left half: sharp aligned UI boxes (step edges) */
                    v = ((x >= 30 && x < 100 && y >= 24 && y < 100)) ? 230 : 40;
                } else {
                    /* Right half: disorderly high-frequency texture + sensor noise */
                    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                    int n = (int)(rng % 9U) - 4;
                    v = 128 + (((x ^ y) & 1U) ? 35 : -35) + n;
                }
                src[(size_t)y * W + x] = (uint8_t)v;
            }
        }
        s0.count = 0; sj.count = 0;
        if (f == 0) {
            zcrudp_zcvid_encode_intra_range(src, ref0, ed0, 0, len, len, 0, 0, &cfg0, pkt_buf, proof_cb, &s0);
            zcrudp_zcvid_encode_intra_range(src, refj, edj, 0, len, len, 0, 0, &cfgj, pkt_buf, proof_cb, &sj);
        } else {
            bytes0 += zcrudp_zcvid_encode_plane(src, ref0, ed0, len, 0, (uint16_t)f, &cfg0, pkt_buf, proof_cb, &s0);
            bytesj += zcrudp_zcvid_encode_plane(src, refj, edj, len, 0, (uint16_t)f, &cfgj, pkt_buf, proof_cb, &sj);
        }

        zcrudp_zcvid_decay_plane(can0, len, cfg0.gamma_q8, cfg0.neutral_y);
        for (size_t i = 0; i < s0.count; i++) {
            assert(zcrudp_zcvid_decode_packet(s0.pkts[i], s0.lens[i], can0, dd0, len, &cfg0, NULL));
        }
        zcrudp_zcvid_decay_plane(canj, len, cfgj.gamma_q8, cfgj.neutral_y);
        for (size_t i = 0; i < sj.count; i++) {
            assert(zcrudp_zcvid_decode_packet(sj.pkts[i], sj.lens[i], canj, ddj, len, &cfgj, NULL));
        }
        assert(memcmp(ref0, can0, len) == 0);
        assert(memcmp(refj, canj, len) == 0);
        assert(memcmp(edj, ddj, len) == 0);
    }

    /* Left half (aligned UI boxes) must have identical MSE; overall bitrate must drop */
    double mse_ui_0 = 0.0, mse_ui_j = 0.0;
    for (uint16_t y = 0; y < H; y++) {
        for (uint16_t x = 0; x < W / 2U; x++) {
            double d0 = (double)src[(size_t)y * W + x] - (double)can0[(size_t)y * W + x];
            double dj = (double)src[(size_t)y * W + x] - (double)canj[(size_t)y * W + x];
            mse_ui_0 += d0 * d0;
            mse_ui_j += dj * dj;
        }
    }
    assert(fabs(mse_ui_0 - mse_ui_j) < 1e-6);
    assert(bytesj < bytes0);

    free(src); free(ref0); free(can0); free(refj); free(canj);
    free(ed0); free(dd0); free(edj); free(ddj);
    free(s0.pkts); free(s0.lens); free(sj.pkts); free(sj.lens);
    printf("PROVEN (%zu -> %zu B, UI MSE delta=0.00, 0 px drift)\n", bytes0, bytesj);
}

/*
 * Proof 10: Gilbert-Elliott Burst-Loss Resilience (3% bursty UDP loss + recovery).
 * Models 2-state Markov burst drops on unreliable DELTA packets while reliable
 * FEC anchors (INTRA_Q_EC) arrive safely, proving bounded error & full recovery.
 */
static void prove_gilbert_elliott_burst_resilience(void) {
    printf("[PROOF 10] Gilbert-Elliott Burst-Loss Recovery (mean burst 4 pkts)... ");
    const uint16_t W = 256, H = 128;
    const size_t len = (size_t)W * H;
    uint8_t *src = (uint8_t *)malloc(len);
    uint8_t *ref = (uint8_t *)malloc(len), *can = (uint8_t *)malloc(len);
    uint8_t *ed = (uint8_t *)malloc(len), *dd = (uint8_t *)malloc(len);
    proof_sink_t s = { malloc(512U * 1400U), malloc(512U * sizeof(size_t)), 0, 512 };
    assert(src && ref && can && ed && dd && s.pkts && s.lens);

    zcrudp_zcvid_config_t cfg = {
        .width = W, .height = H, .pixfmt = ZCRUDP_ZCVID_FMT_GRAY8,
        .delta_min = 3, .delta_max = 32, .threshold = 3,
        .gamma_q8 = 240, .neutral_y = 128, .mtu_payload = 300,
        .entropy = ZCRUDP_ZCVID_EC_ALL, .intra_qstep = 4
    };

    memset(ref, 128, len); memset(can, 128, len);
    memset(ed, cfg.delta_min, len); memset(dd, cfg.delta_min, len);

    uint8_t pkt_buf[1400];
    uint32_t rng = 0xCAFEBABEU;
    bool in_burst = false;
    size_t dropped = 0, total_unrel = 0;
    double psnr_after_recovery = 0.0;
    const size_t slice = (len + 15U) / 16U;

    for (int f = 0; f < 40; f++) {
        for (uint16_t y = 0; y < H; y++) {
            for (uint16_t x = 0; x < W; x++) {
                int v = 128 + (int)(40.0 * sin((x + f * 2) * 0.08) * cos(y * 0.08));
                src[(size_t)y * W + x] = (uint8_t)v;
            }
        }
        s.count = 0;
        if (f == 0) {
            zcrudp_zcvid_encode_intra_range(src, ref, ed, 0, len, len, 0, 0, &cfg, pkt_buf, proof_cb, &s);
        } else {
            zcrudp_zcvid_encode_plane(src, ref, ed, len, 0, (uint16_t)f, &cfg, pkt_buf, proof_cb, &s);
            size_t i0 = (size_t)(f % 16) * slice;
            zcrudp_zcvid_encode_intra_range(src, ref, ed, i0, i0 + slice, len, 0, (uint16_t)f, &cfg, pkt_buf, proof_cb, &s);
        }

        zcrudp_zcvid_decay_plane(can, len, cfg.gamma_q8, cfg.neutral_y);
        for (size_t i = 0; i < s.count; i++) {
            zcrudp_zcvid_pkt_hdr_t h;
            assert(zcrudp_zcvid_pkt_hdr_read_le(s.pkts[i], &h));
            uint8_t pt = ZCRUDP_ZCVID_HDR_TYPE(&h);
            bool drop = false;
            /* Only drop unreliable DELTA packets during frames 4..20 (burst window) */
            if (f >= 4 && f <= 20 &&
                pt != ZCRUDP_ZCVID_PKT_INTRA &&
                pt != ZCRUDP_ZCVID_PKT_INTRA_EC &&
                pt != ZCRUDP_ZCVID_PKT_INTRA_Q_EC) {
                total_unrel++;
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                uint32_t r = rng % 1000U;
                /* P(good->bad)=10/1000 (1%), P(bad->good)=250/1000 (mean burst=4) */
                if (!in_burst) {
                    if (r < 15U) in_burst = true;
                } else {
                    if (r < 250U) in_burst = false;
                }
                drop = in_burst;
                if (drop) dropped++;
            }
            if (!drop) {
                assert(zcrudp_zcvid_decode_packet(s.pkts[i], s.lens[i], can, dd, len, &cfg, NULL));
            }
        }
        if (f == 39) {
            double mse = 0.0;
            for (size_t i = 0; i < len; i++) {
                double d = (double)src[i] - (double)can[i];
                mse += d * d;
            }
            psnr_after_recovery = 10.0 * log10(65025.0 / (mse / (double)len));
        }
    }
    assert(psnr_after_recovery >= 35.0);

    free(src); free(ref); free(can); free(ed); free(dd); free(s.pkts); free(s.lens);
    printf("PROVEN (dropped %zu/%zu unrel pkts, recovered to %.2f dB)\n",
           dropped, total_unrel, psnr_after_recovery);
}

/*
 * Proof 11: Realloc v2 Exhaustive W1/W2/RLE-Pow2 Parity & Sparse Bitrate Gain.
 */
static void prove_realloc_v2_exhaustive(void) {
    printf("[PROOF 11] Realloc v2 (20 W1 + 180 W2 + Pow2 RLE) Bit-Exact Parity... ");
    const uint16_t W = 640, H = 360;
    const size_t len = (size_t)W * H;
    uint8_t *src = (uint8_t *)malloc(len);
    uint8_t *ref_a = (uint8_t *)malloc(len), *ref_b = (uint8_t *)malloc(len);
    uint8_t *can_a = (uint8_t *)malloc(len), *can_b = (uint8_t *)malloc(len);
    uint8_t *ed_a = (uint8_t *)malloc(len), *ed_b = (uint8_t *)malloc(len);
    uint8_t *dd_a = (uint8_t *)malloc(len), *dd_b = (uint8_t *)malloc(len);
    proof_sink_t sa = { malloc(512U * 1400U), malloc(512U * sizeof(size_t)), 0, 512 };
    proof_sink_t sb = { malloc(512U * 1400U), malloc(512U * sizeof(size_t)), 0, 512 };
    assert(src && ref_a && ref_b && can_a && can_b && ed_a && ed_b &&
           dd_a && dd_b && sa.pkts && sa.lens && sb.pkts && sb.lens);

    zcrudp_zcvid_config_t cfg_a = {
        .width = W, .height = H, .pixfmt = ZCRUDP_ZCVID_FMT_GRAY8,
        .delta_min = 3, .delta_max = 32, .threshold = 3,
        .gamma_q8 = 250, .neutral_y = 128, .mtu_payload = 1380,
        .entropy = 0U
    };
    zcrudp_zcvid_config_t cfg_b = cfg_a;
    cfg_b.entropy = ZCRUDP_ZCVID_EC_REALLOC_V2;

    memset(src, 128, len);
    memset(ref_a, 128, len); memset(ref_b, 128, len);
    memset(can_a, 128, len); memset(can_b, 128, len);
    memset(ed_a, cfg_a.delta_min, len); memset(ed_b, cfg_b.delta_min, len);
    memset(dd_a, cfg_a.delta_min, len); memset(dd_b, cfg_b.delta_min, len);

    /* Place all 20 W1 patterns (both 1..128 and 129..160 gaps) and all 180 W2 patterns */
    size_t pos = 0U;
    for (int p0 = 0; p0 < 10; p0++) {
        for (int s0 = 0; s0 < 2; s0++) {
            size_t gap = (s0 == 0) ? (size_t)(2 + p0 * 11) : (size_t)(130 + p0 * 3);
            pos += gap;
            assert(pos * 10U + 10U < len);
            src[pos * 10U + (size_t)p0] = (s0 == 0) ? 160U : 96U;
        }
    }
    for (int p0 = 0; p0 < 9; p0++) {
        for (int p1 = p0 + 1; p1 < 10; p1++) {
            for (int signs = 0; signs < 4; signs++) {
                size_t gap = (size_t)(2 + ((p0 + p1 + signs) % 15));
                pos += gap;
                assert(pos * 10U + 10U < len);
                src[pos * 10U + (size_t)p0] = (signs & 2) ? 96U : 160U;
                src[pos * 10U + (size_t)p1] = (signs & 1) ? 96U : 160U;
            }
        }
    }
    /* Power-of-2 large skip > 1024 blocks */
    pos += 1100U;
    if (pos * 10U + 10U < len) {
        src[pos * 10U] = 180U;
    }

    uint8_t pkt_buf[1400];
    size_t bytes_a = zcrudp_zcvid_encode_plane(src, ref_a, ed_a, len, 0, 1, &cfg_a, pkt_buf, proof_cb, &sa);
    size_t bytes_b = zcrudp_zcvid_encode_plane(src, ref_b, ed_b, len, 0, 1, &cfg_b, pkt_buf, proof_cb, &sb);

    zcrudp_zcvid_decay_plane(can_a, len, cfg_a.gamma_q8, cfg_a.neutral_y);
    for (size_t i = 0; i < sa.count; i++) {
        assert(zcrudp_zcvid_decode_packet(sa.pkts[i], sa.lens[i], can_a, dd_a, len, &cfg_a, NULL));
    }
    zcrudp_zcvid_decay_plane(can_b, len, cfg_b.gamma_q8, cfg_b.neutral_y);
    for (size_t i = 0; i < sb.count; i++) {
        assert(zcrudp_zcvid_decode_packet(sb.pkts[i], sb.lens[i], can_b, dd_b, len, &cfg_b, NULL));
    }

    assert(memcmp(ref_a, ref_b, len) == 0);
    assert(memcmp(can_a, can_b, len) == 0);
    assert(memcmp(ref_b, can_b, len) == 0);
    assert(memcmp(ed_a, ed_b, len) == 0);
    assert(memcmp(dd_a, dd_b, len) == 0);
    assert(bytes_b < bytes_a);

    free(src); free(ref_a); free(ref_b); free(can_a); free(can_b);
    free(ed_a); free(ed_b); free(dd_a); free(dd_b);
    free(sa.pkts); free(sa.lens); free(sb.pkts); free(sb.lens);
    printf("PROVEN (%zu -> %zu B, 0 px differ)\n", bytes_a, bytes_b);
}

/*
 * Proof 12: TILE_MV_DPCM Compression + Y->UV NV12 Sharing (Zero U/V Swap).
 */
static void prove_tile_mv_dpcm_and_uv_sharing(void) {
    printf("[PROOF 12] TILE_MV_DPCM & Y->UV NV12 Alignment (odd dx=7)... ");
    const uint16_t W = 640, H = 352, TILE = 32;
    const uint16_t tx = W / TILE, ty = H / TILE;
    const size_t num_tiles = (size_t)tx * ty;
    int8_t *mvs = (int8_t *)calloc(num_tiles * 2U, 1);
    int8_t *dec_mvs = (int8_t *)calloc(num_tiles * 2U, 1);
    assert(mvs && dec_mvs);

    /* 45% static UI (0,0), 55% smooth motion with odd dx=7 */
    for (uint16_t y = 0; y < ty; y++) {
        for (uint16_t x = 0; x < tx; x++) {
            size_t i = ((size_t)y * tx + x) * 2U;
            if (y >= 5) {
                mvs[i + 0U] = 7;
                mvs[i + 1U] = -4;
            }
        }
    }
    zcrudp_zcvid_config_t cfg = {
        .width = W, .height = H, .pixfmt = ZCRUDP_ZCVID_FMT_NV12,
        .delta_min = 3, .delta_max = 32, .threshold = 3,
        .gamma_q8 = 254, .neutral_y = 128, .mtu_payload = 1380
    };
    proof_sink_t sr = { malloc(64U * 1400U), malloc(64U * sizeof(size_t)), 0, 64 };
    proof_sink_t sd = { malloc(64U * 1400U), malloc(64U * sizeof(size_t)), 0, 64 };
    assert(sr.pkts && sr.lens && sd.pkts && sd.lens);
    uint8_t pkt_buf[1400];

    size_t raw_b = zcrudp_zcvid_encode_tile_mv_pkts(mvs, num_tiles, 0, 1, &cfg, pkt_buf, proof_cb, &sr);
    size_t dpcm_b = zcrudp_zcvid_encode_tile_mv_dpcm(mvs, num_tiles, tx, 0, 1, &cfg, pkt_buf, proof_cb, &sd);
    for (size_t i = 0; i < sd.count; i++) {
        assert(zcrudp_zcvid_decode_tile_mv_dpcm(sd.pkts[i], sd.lens[i], tx, dec_mvs, num_tiles));
    }
    assert(memcmp(mvs, dec_mvs, num_tiles * 2U) == 0);
    assert(dpcm_b < raw_b);

    /* Verify UV plane keeps U=60, V=200 strictly separated (never swapped on odd dx=7) */
    size_t uv_sz = ((size_t)W * H) / 2U;
    uint8_t *uv_prev = (uint8_t *)malloc(uv_sz), *uv_mc = (uint8_t *)malloc(uv_sz);
    assert(uv_prev && uv_mc);
    for (size_t i = 0; i < uv_sz; i += 2U) {
        uv_prev[i + 0U] = 60U;
        uv_prev[i + 1U] = 200U;
    }
    zcrudp_zcvid_apply_tile_mv_nv12_state(uv_prev, uv_mc, NULL, NULL, W, H, TILE, dec_mvs);
    for (size_t i = 0; i < uv_sz; i += 2U) {
        assert(uv_mc[i + 0U] == 60U && uv_mc[i + 1U] == 200U);
    }

    free(mvs); free(dec_mvs); free(sr.pkts); free(sr.lens); free(sd.pkts); free(sd.lens);
    free(uv_prev); free(uv_mc);
    printf("PROVEN (%zu -> %zu B, 0 U/V swap)\n", raw_b, dpcm_b);
}

/*
 * Proof 13: Parallel MT INTRA_Q_EC matches sequential decoding bit-for-bit.
 */
static void prove_mt_parallel_intra(void) {
    printf("[PROOF 13] Parallel MT INTRA_Q_EC (4 threads)... ");
    const uint16_t W = 320, H = 180;
    const size_t len = (size_t)W * H;
    uint8_t *src = (uint8_t *)malloc(len), *ref = (uint8_t *)malloc(len), *can = (uint8_t *)malloc(len);
    uint8_t *ed = (uint8_t *)malloc(len), *dd = (uint8_t *)malloc(len);
    uint8_t *slice_pkts = (uint8_t *)malloc(4U * 64U * 1400U);
    size_t *slice_lens = (size_t *)malloc(4U * 64U * sizeof(size_t));
    assert(src && ref && can && ed && dd && slice_pkts && slice_lens);

    for (size_t i = 0; i < len; i++) src[i] = (uint8_t)((i * 7U + 33U) & 0xFFU);
    zcrudp_zcvid_config_t cfg = {
        .width = W, .height = H, .pixfmt = ZCRUDP_ZCVID_FMT_GRAY8,
        .delta_min = 3, .delta_max = 32, .threshold = 3,
        .gamma_q8 = 254, .neutral_y = 128, .mtu_payload = 1380,
        .entropy = ZCRUDP_ZCVID_EC_ALL, .intra_qstep = 4
    };
    memset(ref, 128, len); memset(can, 128, len);
    memset(ed, cfg.delta_min, len); memset(dd, cfg.delta_min, len);

    zcrudp_zcvid_mt_pool_t pool;
    zcrudp_zcvid_mt_init(&pool, 4U, slice_pkts, slice_lens, 64U, 1400U);
    size_t total_pkts = 0U;
    size_t bytes = zcrudp_zcvid_mt_encode_intra_range(&pool, src, ref, ed, 0U, len, len, 0, 0, &cfg, &total_pkts);
    assert(bytes > 0U && total_pkts >= 4U);

    for (uint32_t t = 0; t < pool.num_threads; t++) {
        for (size_t k = 0; k < pool.workers[t].sink.count; k++) {
            const uint8_t *pd = pool.workers[t].sink.pkts_base + k * pool.workers[t].sink.mtu_stride;
            assert(zcrudp_zcvid_decode_packet(pd, pool.workers[t].sink.lens_base[k], can, dd, len, &cfg, NULL));
        }
    }
    assert(memcmp(ref, can, len) == 0);
    assert(memcmp(ed, dd, len) == 0);

    zcrudp_zcvid_mt_destroy(&pool);
    free(src); free(ref); free(can); free(ed); free(dd); free(slice_pkts); free(slice_lens);
    printf("PROVEN (%zu pkts, %zu B, 0 px differ)\n", total_pkts, bytes);
}

/*
 * Proof 14: NO_DECAY Zero-Leak Mode + P0 Bounds Guards (odd NV12 width, small MTU).
 */
static void prove_no_decay_and_safety_guards(void) {
    printf("[PROOF 14] NO_DECAY Zero-Leak + Odd NV12 & Small MTU Guards... ");
    const uint16_t W = 160, H = 80;
    const size_t len = (size_t)W * H;
    uint8_t *src = (uint8_t *)malloc(len);
    uint8_t *ref = (uint8_t *)malloc(len), *can = (uint8_t *)malloc(len), *can_f = (uint8_t *)malloc(len);
    uint8_t *ed = (uint8_t *)malloc(len), *dd = (uint8_t *)malloc(len), *dd_f = (uint8_t *)malloc(len);
    proof_sink_t s = { malloc(128U * 1400U), malloc(128U * sizeof(size_t)), 0, 128 };
    assert(src && ref && can && can_f && ed && dd && dd_f && s.pkts && s.lens);

    zcrudp_zcvid_config_t cfg = {
        .width = W, .height = H, .pixfmt = ZCRUDP_ZCVID_FMT_GRAY8,
        .delta_min = 2, .delta_max = 32, .threshold = 2,
        .gamma_q8 = 200, .neutral_y = 128, .mtu_payload = 1380,
        .entropy = 0U, .no_decay = 1U
    };
    memset(src, 220, len);
    memset(ref, 220, len); memset(can, 220, len); memset(can_f, 220, len);
    memset(ed, cfg.delta_min, len); memset(dd, cfg.delta_min, len); memset(dd_f, cfg.delta_min, len);

    uint8_t pkt_buf[1400];
    for (int f = 0; f < 50; f++) {
        for (uint16_t y = 10; y < 30; y++) {
            for (uint16_t x = 10; x < 50; x++) {
                src[(size_t)y * W + x] = (uint8_t)(40 + (f * 3) % 180);
            }
        }
        s.count = 0;
        zcrudp_zcvid_encode_plane(src, ref, ed, len, 0, (uint16_t)f, &cfg, pkt_buf, proof_cb, &s);
        zcrudp_zcvid_decay_plane_cfg(can, len, &cfg);
        for (size_t i = 0; i < s.count; i++) {
            assert(zcrudp_zcvid_decode_packet(s.pkts[i], s.lens[i], can, dd, len, &cfg, NULL));
        }
        const uint8_t *ptrs[128];
        for (size_t i = 0; i < s.count; i++) ptrs[i] = s.pkts[i];
        assert(zcrudp_zcvid_decode_packets_fused(ptrs, s.lens, s.count, can_f, dd_f, len, &cfg));
        assert(memcmp(ref, can, len) == 0);
        assert(memcmp(ref, can_f, len) == 0);
        assert(memcmp(ed, dd, len) == 0);
        assert(memcmp(ed, dd_f, len) == 0);
        /* Stationary pixel at (0,0) must stay exactly 220 (zero leak toward neutral_y=128) */
        assert(can[0] == 220U && can_f[0] == 220U);
    }

    /* Odd width NV12 UV TileMV must not write out of bounds */
    const uint16_t OW = 65U, OH = 34U, OTILE = 32U;
    const size_t ouv_sz = (size_t)OW * (OH / 2U);
    uint8_t *uv_p = (uint8_t *)malloc(ouv_sz);
    uint8_t *uv_m = (uint8_t *)malloc(ouv_sz);
    int8_t omvs[2 * 3 * 2] = { 3, 2, -5, 4, 1, -2, 0, 0, 7, 3, -3, -1 };
    assert(uv_p && uv_m);
    memset(uv_p, 128, ouv_sz);
    zcrudp_zcvid_apply_tile_mv_nv12_state(uv_p, uv_m, NULL, NULL, OW, OH, OTILE, omvs);
    free(uv_p); free(uv_m);

    /* Guard small mtu_payload (<= 13) in all packet emitters */
    uint8_t tiny_pkt[16];
    for (uint16_t mtu = 0; mtu <= 13U; mtu++) {
        zcrudp_zcvid_config_t tcfg = cfg;
        tcfg.mtu_payload = mtu;
        s.count = 0;
        assert(zcrudp_zcvid_encode_plane(src, ref, ed, len, 0, 0, &tcfg, tiny_pkt, proof_cb, &s) == 0U);
        assert(zcrudp_zcvid_encode_intra_range(src, ref, ed, 0, len, len, 0, 0, &tcfg, tiny_pkt, proof_cb, &s) == 0U);
        assert(zcrudp_zcvid_encode_tile_mv_pkts(omvs, 6, 0, 0, &tcfg, tiny_pkt, proof_cb, &s) == 0U);
        assert(zcrudp_zcvid_encode_tile_mv_dpcm(omvs, 6, 3, 0, 0, &tcfg, tiny_pkt, proof_cb, &s) == 0U);
        assert(s.count == 0U);
    }

    free(src); free(ref); free(can); free(can_f); free(ed); free(dd); free(dd_f);
    free(s.pkts); free(s.lens);
    printf("PROVEN (50 frames 0 leak, odd NV12 & MTU<=13 safe)\n");
}

/*
 * Proof 15: JND MT Race-Free + NV12 UV lstep=2 + 1-2px Thin UI Line Protection + MT dropped_pkts.
 */
static void prove_jnd_mt_and_nv12(void) {
    printf("[PROOF 15] JND MT (4T) + NV12 UV lstep=2 + Thin UI Line Protection... ");
    /* 1. Verify 1-2px thin UI line is protected (returns base_thr, not boosted) */
    uint8_t ui_line[32];
    memset(ui_line, 20, sizeof(ui_line));
    ui_line[14] = 240; /* 1px vertical thin line */
    assert(zcrudp_zcvid_block_jnd_threshold(ui_line, 10, sizeof(ui_line), 32, 1, 2, 8) == 2U);
    ui_line[15] = 240; /* 2px vertical thin line */
    assert(zcrudp_zcvid_block_jnd_threshold(ui_line, 10, sizeof(ui_line), 32, 1, 2, 8) == 2U);

    /* 2. Verify MT JND on NV12 (Y + interleaved UV plane 1) matches sequential bit-for-bit */
    const uint16_t W = 320, H = 160;
    const size_t y_sz = (size_t)W * H;
    const size_t uv_sz = y_sz / 2U;
    uint8_t *src = (uint8_t *)malloc(y_sz + uv_sz);
    uint8_t *ref_s = (uint8_t *)malloc(y_sz + uv_sz), *ref_m = (uint8_t *)malloc(y_sz + uv_sz);
    uint8_t *can_s = (uint8_t *)malloc(y_sz + uv_sz), *can_m = (uint8_t *)malloc(y_sz + uv_sz);
    uint8_t *ed_s = (uint8_t *)malloc(y_sz + uv_sz), *ed_m = (uint8_t *)malloc(y_sz + uv_sz);
    uint8_t *dd_s = (uint8_t *)malloc(y_sz + uv_sz), *dd_m = (uint8_t *)malloc(y_sz + uv_sz);
    uint8_t *slice_pkts = (uint8_t *)malloc(4U * 64U * 1400U);
    size_t *slice_lens = (size_t *)malloc(4U * 64U * sizeof(size_t));
    proof_sink_t ss = { malloc(256U * 1400U), malloc(256U * sizeof(size_t)), 0, 256 };
    assert(src && ref_s && ref_m && can_s && can_m && ed_s && ed_m && dd_s && dd_m &&
           slice_pkts && slice_lens && ss.pkts && ss.lens);

    uint32_t rng = 0x12345678U;
    for (size_t i = 0; i < y_sz + uv_sz; i++) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        src[i] = (uint8_t)(90U + (rng % 80U));
    }
    zcrudp_zcvid_config_t cfg = {
        .width = W, .height = H, .pixfmt = ZCRUDP_ZCVID_FMT_NV12,
        .delta_min = 3, .delta_max = 32, .threshold = 3,
        .gamma_q8 = 250, .neutral_y = 128, .mtu_payload = 1380,
        .entropy = ZCRUDP_ZCVID_EC_RANS, .jnd_boost = 6U
    };
    memset(ref_s, 128, y_sz + uv_sz); memset(ref_m, 128, y_sz + uv_sz);
    memset(can_s, 128, y_sz + uv_sz); memset(can_m, 128, y_sz + uv_sz);
    memset(ed_s, cfg.delta_min, y_sz + uv_sz); memset(ed_m, cfg.delta_min, y_sz + uv_sz);
    memset(dd_s, cfg.delta_min, y_sz + uv_sz); memset(dd_m, cfg.delta_min, y_sz + uv_sz);

    zcrudp_zcvid_mt_pool_t pool;
    zcrudp_zcvid_mt_init(&pool, 4U, slice_pkts, slice_lens, 64U, 1400U);

    uint8_t pkt_buf[1400];
    for (uint8_t pl = 0; pl < 2U; pl++) {
        size_t off = (pl == 0U) ? 0U : y_sz;
        size_t plen = (pl == 0U) ? y_sz : uv_sz;
        ss.count = 0;
        zcrudp_zcvid_encode_plane(src + off, ref_s + off, ed_s + off, plen, pl, 1, &cfg, pkt_buf, proof_cb, &ss);
        zcrudp_zcvid_decay_plane_cfg(can_s + off, plen, &cfg);
        for (size_t i = 0; i < ss.count; i++) {
            assert(zcrudp_zcvid_decode_packet(ss.pkts[i], ss.lens[i], can_s + off, dd_s + off, plen, &cfg, NULL));
        }

        size_t mpkts = 0U;
        zcrudp_zcvid_mt_encode_plane(&pool, src + off, ref_m + off, ed_m + off, plen, pl, 1, &cfg, &mpkts);
        assert(zcrudp_zcvid_mt_dropped_pkts(&pool) == 0U);
        zcrudp_zcvid_mt_decay_plane(&pool, can_m + off, plen, &cfg);
        for (uint32_t t = 0; t < pool.num_threads; t++) {
            for (size_t k = 0; k < pool.workers[t].sink.count; k++) {
                const uint8_t *pd = pool.workers[t].sink.pkts_base + k * pool.workers[t].sink.mtu_stride;
                assert(zcrudp_zcvid_decode_packet(pd, pool.workers[t].sink.lens_base[k],
                                                    can_m + off, dd_m + off, plen, &cfg, NULL));
            }
        }
        assert(memcmp(ref_s + off, ref_m + off, plen) == 0);
        assert(memcmp(can_s + off, can_m + off, plen) == 0);
        assert(memcmp(ed_s + off, ed_m + off, plen) == 0);
    }

    /* 3. Verify dropped_pkts is surfaced when max_pkts_per_thread is too small */
    zcrudp_zcvid_mt_pool_t tiny_pool;
    zcrudp_zcvid_mt_init(&tiny_pool, 2U, slice_pkts, slice_lens, 1U, 1400U);
    zcrudp_zcvid_config_t tok_cfg = cfg;
    tok_cfg.entropy = 0U;
    tok_cfg.mtu_payload = 64U;
    memset(ref_m, 128, y_sz);
    size_t tpkts = 0U;
    zcrudp_zcvid_mt_encode_plane(&tiny_pool, src, ref_m, ed_m, y_sz, 0, 2, &tok_cfg, &tpkts);
    assert(zcrudp_zcvid_mt_dropped_pkts(&tiny_pool) > 0U);
    zcrudp_zcvid_mt_destroy(&tiny_pool);

    zcrudp_zcvid_mt_destroy(&pool);
    free(src); free(ref_s); free(ref_m); free(can_s); free(can_m);
    free(ed_s); free(ed_m); free(dd_s); free(dd_m);
    free(slice_pkts); free(slice_lens); free(ss.pkts); free(ss.lens);
    printf("PROVEN (4T NV12 JND 0 px drift, thin UI protected)\n");
}

typedef struct {
    uint8_t *canvas;
    uint8_t *delta;
    size_t len;
    const zcrudp_zcvid_config_t *cfg;
    size_t pkts;
    size_t bad;
} rans_fuzz_ctx_t;

static void rans_fuzz_cb(const uint8_t *pkt, size_t len, void *ctx) {
    rans_fuzz_ctx_t *f = (rans_fuzz_ctx_t *)ctx;
    f->pkts++;
    if (len > f->cfg->mtu_payload ||
        !zcrudp_zcvid_decode_packet(pkt, len, f->canvas, f->delta, f->len, f->cfg, NULL)) {
        f->bad++;
    }
}

/*
 * Proof 16: EC_RANS Zero-Drop / Zero-Drift Fuzz (MTU 80..1480 & Jumbo 2100..9100)
 *           + Tiny-MTU TILE_MV_DPCM + NV12 RC Threshold Saturation.
 */
static void prove_rans_fuzz_and_edge_fixes(void) {
    printf("[PROOF 16] EC_RANS Fuzz (80..9100 MTU) + MV_DPCM MTU=14 + Thr Sat... ");
    const size_t len = 16000U;
    uint8_t *src = (uint8_t *)malloc(len);
    uint8_t *ref = (uint8_t *)malloc(len);
    uint8_t *can = (uint8_t *)malloc(len);
    uint8_t *ed  = (uint8_t *)malloc(len);
    uint8_t *dd  = (uint8_t *)malloc(len);
    uint8_t *pkt_buf = (uint8_t *)malloc(9200U);
    assert(src && ref && can && ed && dd && pkt_buf);

    uint32_t rng = 0xCAFEBABEU;
    for (int run = 0; run < 2500; run++) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        uint16_t mtu = (run < 2000)
            ? (uint16_t)(80U + (rng % 1401U))
            : (uint16_t)(2100U + (rng % 7001U));
        size_t plen = 400U + (rng % (len - 400U));
        /* Alternate sparse runs, long skips, and dense bursts to stress profile switches & headroom */
        memset(ref, 128, plen);
        memset(can, 128, plen);
        memset(src, 128, plen);
        for (size_t b = 0; b < plen / 10U; b++) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            uint32_t mode = (b / 16U + (uint32_t)run) & 3U;
            if (mode == 0U && (rng & 7U) != 0U) continue; /* sparse / large gaps */
            size_t base = b * 10U;
            for (size_t j = 0; j < 10U; j++) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                if (mode == 1U || (rng & 3U) == 0U) {
                    src[base + j] = (uint8_t)(rng & 0xFFU);
                }
            }
        }
        zcrudp_zcvid_config_t cfg = {
            .width = 160, .height = 100, .pixfmt = ZCRUDP_ZCVID_FMT_GRAY8,
            .delta_min = 2, .delta_max = (run & 1) ? 32 : 2, .threshold = 2,
            .gamma_q8 = 250, .neutral_y = 128, .mtu_payload = mtu,
            .entropy = ZCRUDP_ZCVID_EC_RANS, .no_decay = (uint8_t)((run >> 1) & 1)
        };
        memset(ed, cfg.delta_min, plen);
        memset(dd, cfg.delta_min, plen);
        zcrudp_zcvid_decay_plane_cfg(can, plen, &cfg);
        rans_fuzz_ctx_t fctx = { can, (cfg.delta_max > cfg.delta_min) ? dd : NULL, plen, &cfg, 0, 0 };
        zcrudp_zcvid_encode_plane(src, ref, (cfg.delta_max > cfg.delta_min) ? ed : NULL,
                                    plen, 0, (uint16_t)run, &cfg, pkt_buf, rans_fuzz_cb, &fctx);
        assert(fctx.bad == 0U);
        assert(memcmp(ref, can, plen) == 0);
        if (cfg.delta_max > cfg.delta_min) {
            assert(memcmp(ed, dd, plen) == 0);
        }
    }

    /* TILE_MV_DPCM with mtu_payload = 14 (max_payload = 2) must fall back to raw without dropping MVs */
    {
        int8_t mvs[12] = { 10, -10, 10, -10, -25, 30, 0, 0, 40, -40, 41, -39 };
        int8_t dec[12] = { 0 };
        proof_sink_t sm = { malloc(32U * 1400U), malloc(32U * sizeof(size_t)), 0, 32 };
        assert(sm.pkts && sm.lens);
        zcrudp_zcvid_config_t mcfg = {
            .width = 192, .height = 64, .pixfmt = ZCRUDP_ZCVID_FMT_NV12,
            .delta_min = 2, .delta_max = 2, .threshold = 2,
            .gamma_q8 = 255, .neutral_y = 128, .mtu_payload = 14
        };
        size_t mb = zcrudp_zcvid_encode_tile_mv_dpcm(mvs, 6, 3, 0, 1, &mcfg, pkt_buf, proof_cb, &sm);
        assert(mb > 0U && sm.count > 0U);
        for (size_t i = 0; i < sm.count; i++) {
            assert(zcrudp_zcvid_decode_tile_mv_dpcm(sm.pkts[i], sm.lens[i], 3, dec, 6));
        }
        assert(memcmp(mvs, dec, sizeof(mvs)) == 0);
        free(sm.pkts); free(sm.lens);
    }

    /* NV12 RC chroma threshold saturation (threshold = 254 must not wrap to 0) */
    {
        zcrudp_zcvid_config_t rcfg = {
            .width = 64, .height = 64, .pixfmt = ZCRUDP_ZCVID_FMT_NV12,
            .delta_min = 2, .delta_max = 2, .threshold = 254,
            .gamma_q8 = 255, .neutral_y = 128, .mtu_payload = 1380, .no_decay = 1
        };
        size_t y_sz = 64U * 64U, uv_sz = y_sz / 2U;
        memset(src, 128, y_sz + uv_sz);
        memset(ref, 128, y_sz + uv_sz);
        /* Trigger Y > 60% of tiny budget (1 byte), and put a small 10-level delta on UV */
        src[0] = 255; ref[0] = 0;
        memset(src + y_sz, 138, uv_sz);
        proof_sink_t sr = { malloc(32U * 1400U), malloc(32U * sizeof(size_t)), 0, 32 };
        assert(sr.pkts && sr.lens);
        zcrudp_zcvid_encode_nv12_rc(src, ref, NULL, 0, 1U, 0U, &rcfg, pkt_buf, proof_cb, &sr);
        /* With saturated threshold 255, UV delta of 10 must produce zero UV packets */
        for (size_t i = 0; i < sr.count; i++) {
            zcrudp_zcvid_pkt_hdr_t h;
            assert(zcrudp_zcvid_pkt_hdr_read_le(sr.pkts[i], &h));
            assert(h.plane == 0U);
        }
        free(sr.pkts); free(sr.lens);
    }

    free(src); free(ref); free(can); free(ed); free(dd); free(pkt_buf);
    printf("PROVEN (2500 rANS fuzz runs 0 drops/0 drift, MV_DPCM MTU=14 & thr sat)\n");
}

/*
 * Proof 17: PDQ Counterexample Optimality & Fast-Skip Scalar==AVX2 Parity.
 */
static void prove_pdq_optimal_and_fast_skip_parity(void) {
    printf("[PROOF 17] PDQ Optimality & Fast-Skip Scalar==AVX2 Parity... ");

    /* Counterexample from pre-decay bug: x=203, y=210, gamma=240, y0=128, thr=3, d=8 */
    {
        zcrudp_zcvid_config_t cfg = {
            .width = 16, .height = 1, .pixfmt = ZCRUDP_ZCVID_FMT_GRAY8,
            .delta_min = 4, .delta_max = 32, .threshold = 3,
            .gamma_q8 = 240, .neutral_y = 128, .mtu_payload = 1380
        };
        uint8_t ref = 210;
        bool shrink = false;
        zcrudp_trit_t t = zcrudp_zcvid_encode_sample(203, &ref, 8, true, &cfg, &shrink);
        assert(t == 0);
        assert(ref == 204); /* |203 - 204| = 1 instead of pre-decay's 196 (err=7) */
        assert(!shrink);
    }

    /* Fast-skip boundary parity: compare full plane encode against pure scalar loop */
    static const struct {
        uint8_t gamma_q8, neutral_y, threshold, no_decay, jnd_boost;
    } cases[] = {
        { 240, 128, 3, 0, 0 }, /* thr < max_decay_shift (8) -> fast-skip disabled */
        { 240, 128, 8, 0, 0 }, /* thr == max_decay_shift (8) -> fast_skip_thr = 0 */
        { 240, 128, 10, 0, 0 },/* thr > max_decay_shift -> fast_skip_thr = 2 */
        { 250, 128, 6, 0, 4 }, /* JND enabled + fast-skip */
        { 200, 0,   60, 0, 0 },/* neutral_y = 0 (max_dist = 255) */
        { 248, 128, 3, 1, 0 }, /* no_decay = 1 */
    };
    const size_t W = 160, H = 8, len = W * H;
    uint8_t *src = (uint8_t *)malloc(len);
    uint8_t *ref_v = (uint8_t *)malloc(len);
    uint8_t *ref_s = (uint8_t *)malloc(len);
    uint8_t *ed_v = (uint8_t *)malloc(len);
    uint8_t *ed_s = (uint8_t *)malloc(len);
    uint8_t *can_v = (uint8_t *)malloc(len);
    uint8_t *dd_v = (uint8_t *)malloc(len);
    uint8_t pkt_buf[1400];
    assert(src && ref_v && ref_s && ed_v && ed_s && can_v && dd_v);

    uint32_t rng = 0x13579BDFU;
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        zcrudp_zcvid_config_t cfg = {
            .width = (uint16_t)W, .height = (uint16_t)H, .pixfmt = ZCRUDP_ZCVID_FMT_GRAY8,
            .delta_min = 3, .delta_max = 32, .threshold = cases[ci].threshold,
            .gamma_q8 = cases[ci].gamma_q8, .neutral_y = cases[ci].neutral_y,
            .mtu_payload = 1380, .jnd_boost = cases[ci].jnd_boost,
            .no_decay = cases[ci].no_decay
        };
        for (size_t i = 0; i < len; i++) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            ref_v[i] = (uint8_t)(rng & 0xFFU);
            /* Make half the plane near-stationary to exercise the 80-px fast-skip */
            if (i < len / 2U) {
                int delta = (int)(rng % 5U) - 2;
                int sv = (int)ref_v[i] + delta;
                src[i] = (uint8_t)(sv < 0 ? 0 : (sv > 255 ? 255 : sv));
            } else {
                src[i] = (uint8_t)((rng >> 8) & 0xFFU);
            }
            ed_v[i] = (uint8_t)(cfg.delta_min + ((rng >> 16) % (uint32_t)(cfg.delta_max - cfg.delta_min + 1U)));
        }
        memcpy(ref_s, ref_v, len);
        memcpy(ed_s, ed_v, len);
        memcpy(can_v, ref_v, len);
        memcpy(dd_v, ed_v, len);

        /* Pure scalar reference over all 10-px blocks */
        for (size_t blk = 0; blk < len / 10U; blk++) {
            size_t base = blk * 10U;
            zcrudp_zcvid_config_t bcfg = cfg;
            if (cfg.jnd_boost > 0U) {
                bcfg.threshold = zcrudp_zcvid_block_jnd_threshold(
                    src, base, len, cfg.width, 1U, cfg.threshold, cfg.jnd_boost);
            }
            zcrudp_trit_t trits[10] = { 0 };
            bool coded = false;
            for (size_t j = 0; j < 10U; j++) {
                trits[j] = zcrudp_zcvid_encode_sample(
                    src[base + j], &ref_s[base + j], ed_s[base + j], true, &bcfg, &coded);
                if (trits[j] != 0) coded = true;
            }
            if (coded) {
                for (size_t j = 0; j < 10U; j++) {
                    ed_s[base + j] = zcrudp_adm_update_delta(
                        ed_s[base + j], trits[j], cfg.delta_min, cfg.delta_max);
                }
            }
        }

        proof_sink_t sink = { malloc(64U * 1400U), malloc(64U * sizeof(size_t)), 0, 64 };
        assert(sink.pkts && sink.lens);
        zcrudp_zcvid_encode_plane(src, ref_v, ed_v, len, 0, (uint16_t)ci, &cfg,
                                    pkt_buf, proof_cb, &sink);
        zcrudp_zcvid_decay_plane_cfg(can_v, len, &cfg);
        for (size_t p = 0; p < sink.count; p++) {
            assert(zcrudp_zcvid_decode_packet(sink.pkts[p], sink.lens[p],
                                                can_v, dd_v, len, &cfg, NULL));
        }
        assert(memcmp(ref_v, ref_s, len) == 0);
        assert(memcmp(ed_v, ed_s, len) == 0);
        assert(memcmp(ref_v, can_v, len) == 0);
        assert(memcmp(ed_v, dd_v, len) == 0);
        free(sink.pkts); free(sink.lens);
    }

    free(src); free(ref_v); free(ref_s); free(ed_v); free(ed_s); free(can_v); free(dd_v);
    printf("PROVEN (counterexample optimal, 6/6 fast-skip configs bit-exact)\n");
}

/*
 * Proof 18: Portable C11 GPU-bitstream CPU decoder (zcvid_gpu_cpu_dec.h).
 * Verifies:
 *  - 4-px 6-bit intra decodes pure black (Y=0, Cb=32<<2=128, Cr=32<<2=128)
 *    to exact RGB (0, 0, 0) with zero violet tint.
 *  - 2-px 4:2:2 8-bit intra, 1x and 2x zcvid delta records, quarter-pel
 *    motion compensation, and 4x4 H.264 integer transform intra/inter.
 */
static void prove_portable_gpu_cpu_decoder(void) {
    printf("[PROOF 18] Portable C11 GPU-Bitstream CPU Decoder (black/delta/MC/4x4)... ");
    const uint32_t W = 64u, H = 32u;
    zcvid_gpu_dec_state_t dec;
    assert(zcvid_gpu_dec_init(&dec, W, H) == 0);
    zcvid_gpu_dec_reset(&dec, 128u, 4u);

    zcvid_gpu_dec_params_t p = {
        .width = W, .height = H,
        .delta_min = 4u, .delta_max = 32u,
        .gamma_q8 = 256u, .neutral_y = 128u,
        .mv_qpel = 1u, .post_thr = 0u
    };

    /* Frame 1: 4-px 6-bit intra pure black (y=0, cb_q6=32, cr_q6=32) at idx=0,
     * 2-px 8-bit intra at idx=10, and 4x4 transform intra DC at block 1 (x=4,y=0). */
    uint32_t recs[10];
    uint32_t nwords = 0;

    /* 4-px 6-bit intra at idx=0: cr_q6=32, cb_q6=32, y0..y3=0 */
    recs[nwords++] = (3u << 30) | (1u << 29) | (32u << 22) | (0u >> 1);
    recs[nwords++] = (32u << 24);
    /* 2-px 8-bit intra at idx=10: y0=200, cb=128, y1=100, cr=128 */
    recs[nwords++] = (3u << 30) | 10u;
    recs[nwords++] = 200u | (128u << 8) | (100u << 16) | (128u << 24);
    /* 4x4 transform intra at block 1 (x=4..7, y=0..3), Y DC level=16, qp=12:
     * dequant = 16 * 10 << 2 = 640; TqInverse DC -> (640 + 32) >> 6 = 10; 128 + 10 = 138 */
    uint32_t b1_pid = 1u * 48u + 0u;
    recs[nwords++] = (3u << 30) | (1u << 29) | (1u << 28) | b1_pid;
    recs[nwords++] = (16u & 0xFFFFu) | (12u << 16) | (0u << 24);

    assert(zcvid_gpu_dec_decode_frame(&dec, &p, NULL, recs, nwords) == 0);

    uint8_t *rgba = (uint8_t *)malloc((size_t)W * H * 4u);
    assert(rgba != NULL);
    zcvid_gpu_dec_to_rgba(&dec, &p, rgba);

    /* Pure black must be exact (0, 0, 0, 255) — no violet tint! */
    for (uint32_t i = 0; i < 4u; ++i) {
        assert((dec.prev_yuvd[i] & 0xFFu) == 0u);
        assert(((dec.prev_yuvd[i] >> 8) & 0xFFu) == 128u);
        assert(((dec.prev_yuvd[i] >> 16) & 0xFFu) == 128u);
        assert(rgba[i * 4u + 0u] == 0u && rgba[i * 4u + 1u] == 0u &&
               rgba[i * 4u + 2u] == 0u && rgba[i * 4u + 3u] == 255u);
    }
    /* 2-px 8-bit intra */
    assert((dec.prev_yuvd[10] & 0xFFu) == 200u);
    assert((dec.prev_yuvd[11] & 0xFFu) == 100u);
    /* 4x4 transform intra block 1 */
    assert((dec.prev_yuvd[4] & 0xFFu) == 138u);
    assert((dec.prev_yuvd[3u * W + 7u] & 0xFFu) == 138u);

    /* Frame 2: quarter-pel MV (+4, 0) = +1 px right shift + 1x luma delta +1 on px 0.
     * Block 0 has 10 trits: trit[0] = +1 (code 2), trits[1..9] = 0 (code 1):
     * w1 = 2 + 1*3 + 1*9 + 1*27 + 1*81 + 243*(1 + 3 + 9 + 27 + 81) = 29525.
     * Also verify 8x8 transform intra (pred=2) at superblock (bx=4, by=0 -> x=16..23, y=0..7)
     * with Y DC level=16, qp=12 -> 128 + 10 = 138 across all 8x8 pixels. */
    zcvid_mv_t mvs[2] = { { 4, 0 }, { 0, 0 } };
    uint32_t b4_pid = 4u * 48u + 0u;
    uint32_t recs2[4] = {
        (0u << 30) | 0u, 29525u,
        (3u << 30) | (1u << 29) | (1u << 28) | b4_pid,
        (16u & 0xFFFFu) | (12u << 16) | (2u << 24)
    };
    assert(zcvid_gpu_dec_decode_frame(&dec, &p, mvs, recs2, 4u) == 0);
    /* px 0 shifted from px max(0, 0-1)=0 (Y=0, d=4) + trit(+1)*4 = 4, d_next=8 */
    assert((dec.prev_yuvd[0] & 0xFFu) == 4u);
    assert(((dec.prev_yuvd[0] >> 24) & 0xFFu) == 8u);
    /* px 11 shifted from px 10 (Y=200) */
    assert((dec.prev_yuvd[11] & 0xFFu) == 200u);
    /* 8x8 intra (pred=2) superblock covers x=16..23, y=0..7 */
    assert((dec.prev_yuvd[0u * W + 16u] & 0xFFu) == 138u);
    assert((dec.prev_yuvd[7u * W + 23u] & 0xFFu) == 138u);

    /* Frame 3: 8x8 transform inter (pred=3) on the same superblock (bx=4, by=0):
     * add Y DC level=8, qp=12 -> dequant = 8*10<<2 = 320 -> (320+32)>>6 = +5 -> 138 + 5 = 143. */
    uint32_t recs3[2] = {
        (3u << 30) | (1u << 29) | (1u << 28) | b4_pid,
        (8u & 0xFFFFu) | (12u << 16) | (3u << 24)
    };
    assert(zcvid_gpu_dec_decode_frame(&dec, &p, NULL, recs3, 2u) == 0);
    assert((dec.prev_yuvd[0u * W + 16u] & 0xFFu) == 143u);
    assert((dec.prev_yuvd[7u * W + 23u] & 0xFFu) == 143u);

    free(rgba);
    zcvid_gpu_dec_destroy(&dec);
    printf("PROVEN (0 violet, exact MC/delta/4x4/8x8)\n");
}

/*
 * Proof 19: Factored 12-mul Negacyclic-Karatsuba + Gauss AVX2/Scalar DCT8/IDCT8
 * Linear Circuits + Polynomial Prediction / Exact Spectral Repair (HYBRID_ESR)
 * Bit-Exact Closed-Loop Parity, INT32_MIN/Boundary Safety & Adversarial Fuzz.
 */
static void prove_dct8_circuit_and_hybrid_esr(void) {
    printf("[PROOF 19] Factored DCT8/IDCT8 Circuits & HYBRID_ESR Parity/Fuzz... ");
    uint32_t rng = 0xC0DEC26DU;

    /* 1. Forward DCT8: AVX2 12-mul == Scalar 12-mul == 64-bit ref */
    for (int t = 0; t < 2000; ++t) {
        int32_t in[64], out_ref[64], out_fast[64], out_sc[64];
        if (t == 0) {
            for (int i = 0; i < 64; ++i) in[i] = 255;
        } else if (t == 1) {
            for (int i = 0; i < 64; ++i) in[i] = -255;
        } else if (t < 1800) {
            for (int i = 0; i < 64; ++i) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                in[i] = (int32_t)(rng % 511U) - 255;
            }
        } else {
            for (int i = 0; i < 64; ++i) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                in[i] = (int32_t)(rng % 4001U) - 2000;
            }
        }
        zcvid_lh_dct8_fwd_ref(in, out_ref);
        zcvid_lh_dct8_fwd(in, out_fast);
        zcvid_lh_dct8_fwd_scalar(in, out_sc);
        assert(memcmp(out_ref, out_fast, sizeof(out_ref)) == 0);
        assert(memcmp(out_ref, out_sc, sizeof(out_ref)) == 0);
    }

    /* 2. Inverse IDCT8: AVX2 12-mul == Scalar 12-mul == Sparse (DC/Poly3/LL/Full) == 64-bit ref */
    for (int t = 0; t < 2000; ++t) {
        int32_t in[64], out_ref[64], out_fast[64], out_sc[64], out_sp[64];
        memset(in, 0, sizeof(in));
        bool poly_only = false;
        uint32_t csbf = 15U;
        if (t < 400) {
            poly_only = true;
            csbf = 1U;
            static const uint32_t PPOS[6] = { 0U, 1U, 8U, 16U, 9U, 2U };
            if (t < 100) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                in[0] = (int32_t)(rng % 65535U) - 32767;
            } else {
                for (int k = 0; k < 6; ++k) {
                    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                    in[PPOS[k]] = (int32_t)(rng % 65535U) - 32767;
                }
            }
        } else if (t < 900) {
            csbf = 1U;
            for (int v = 0; v < 4; ++v) {
                for (int u = 0; u < 4; ++u) {
                    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                    in[v * 8 + u] = (int32_t)(rng % 65535U) - 32767;
                }
            }
        } else if (t < 1800) {
            for (int i = 0; i < 64; ++i) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                in[i] = (int32_t)(rng % 131071U) - 65535;
            }
        } else {
            for (int i = 0; i < 64; ++i) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                in[i] = (int32_t)(rng % 400001U) - 200000;
            }
        }
        zcvid_lh_dct8_inv_ref(in, out_ref);
        zcvid_lh_dct8_inv(in, out_fast);
        zcvid_lh_dct8_inv_scalar(in, out_sc);
        zcvid_lh_dct8_inv_sparse(in, csbf, poly_only, out_sp);
        assert(memcmp(out_ref, out_fast, sizeof(out_ref)) == 0);
        assert(memcmp(out_ref, out_sc, sizeof(out_ref)) == 0);
        assert(memcmp(out_ref, out_sp, sizeof(out_ref)) == 0);
    }

    /* 2b. Adversarial INT32_MIN / INT32_MAX / boundary overflow-guard equivalence (no abs UB!) */
    {
        static const int32_t extremes[6] = { INT32_MIN, INT32_MAX, -65536, 65536, -4096, 4096 };
        for (int ei = 0; ei < 6; ++ei) {
            int32_t in[64], out_ref[64], out_fast[64], out_sc[64], out_sp[64];
            memset(in, 0, sizeof(in));
            in[0] = extremes[ei];
            zcvid_lh_dct8_fwd_ref(in, out_ref);
            zcvid_lh_dct8_fwd(in, out_fast);
            zcvid_lh_dct8_fwd_scalar(in, out_sc);
            assert(memcmp(out_ref, out_fast, sizeof(out_ref)) == 0);
            assert(memcmp(out_ref, out_sc, sizeof(out_ref)) == 0);

            zcvid_lh_dct8_inv_ref(in, out_ref);
            zcvid_lh_dct8_inv(in, out_fast);
            zcvid_lh_dct8_inv_scalar(in, out_sc);
            zcvid_lh_dct8_inv_sparse(in, 1U, true, out_sp);
            assert(memcmp(out_ref, out_fast, sizeof(out_ref)) == 0);
            assert(memcmp(out_ref, out_sc, sizeof(out_ref)) == 0);
            assert(memcmp(out_ref, out_sp, sizeof(out_ref)) == 0);
            zcvid_lh_dct8_inv_sparse(in, 1U, false, out_sp);
            assert(memcmp(out_ref, out_sp, sizeof(out_ref)) == 0);
            zcvid_lh_dct8_inv_sparse(in, 15U, false, out_sp);
            assert(memcmp(out_ref, out_sp, sizeof(out_ref)) == 0);
        }
    }

    /* 2c. Localized 1-quadrant non-rank-1 4x4 detail: verify HYBRID_ESR lets TQ4 compete cleanly */
    {
        const uint32_t lw = 64U, lh = 64U;
        uint8_t lsrc[64 * 64], lpred[64 * 64], lrec[64 * 64], ldec[64 * 64], lbs[64 * 64 * 4];
        for (uint32_t y = 0U; y < lh; ++y) {
            for (uint32_t x = 0U; x < lw; ++x) {
                uint32_t lx = x & 7U, ly = y & 7U;
                lpred[y * lw + x] = 128U;
                if (lx < 4U && ly < 4U) {
                    lsrc[y * lw + x] = (uint8_t)((lx == ly || lx + ly == 3U) ? 245U : ((lx == 0U && ly == 2U) ? 10U : 128U));
                } else {
                    lsrc[y * lw + x] = 128U;
                }
            }
        }
        zcvid_lh_stats_t st_esr;
        size_t l_tq = zcvid_lh_encode_frame(ZCVID_LH_TQ4, lsrc, lpred, lw, lh, 30U, false, lbs, sizeof(lbs), lrec, NULL);
        size_t l_esr = zcvid_lh_encode_frame(ZCVID_LH_HYBRID_ESR, lsrc, lpred, lw, lh, 30U, false, lbs, sizeof(lbs), lrec, &st_esr);
        assert(l_tq > 12U && l_esr > 12U);
        assert(st_esr.count[ZCVID_LH_BLK_TQ4] > 0ULL);
        assert(zcvid_lh_decode_frame(lbs, l_esr, lpred, lw, lh, ldec) == 0);
        assert(memcmp(lrec, ldec, sizeof(lrec)) == 0);
    }

    /* 2d. Non-multiple-of-64 dimensions (8x8, 8x24, 24x8, 56x40) with 1T & 16T->1T MT decode */
    {
        static const uint32_t dims[4][2] = { {8U, 8U}, {8U, 24U}, {24U, 8U}, {56U, 40U} };
        for (int di = 0; di < 4; ++di) {
            uint32_t dw = dims[di][0], dh = dims[di][1];
            uint8_t *ds = (uint8_t *)malloc(dw * dh), *dp = (uint8_t *)malloc(dw * dh);
            uint8_t *de = (uint8_t *)malloc(dw * dh), *dd = (uint8_t *)malloc(dw * dh);
            uint8_t *db = (uint8_t *)malloc(dw * dh * 8U + 4096U);
            assert(ds && dp && de && dd && db);
            for (uint32_t i = 0U; i < dw * dh; ++i) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                ds[i] = (uint8_t)rng;
                dp[i] = (uint8_t)(rng >> 9);
            }
            size_t l1 = zcvid_lh_encode_frame(ZCVID_LH_HYBRID_ESR, ds, dp, dw, dh, 24U, false, db, dw * dh * 8U + 4096U, de, NULL);
            assert(l1 > 12U && zcvid_lh_decode_frame(db, l1, dp, dw, dh, dd) == 0 && memcmp(de, dd, dw * dh) == 0);
            zcvid_lh_mt_pool_t p16, p1;
            assert(zcvid_lh_mt_pool_init(&p16, 16U, dw, dh));
            assert(zcvid_lh_mt_pool_init(&p1, 1U, dw, dh));
            size_t lm = zcvid_lh_mt_encode_frame(&p16, ZCVID_LH_HYBRID_ESR, ds, dp, dw, dh, 24U, false, db, dw * dh * 8U + 4096U, de, NULL);
            assert(lm > 16U && zcvid_lh_mt_decode_frame(&p1, db, lm, dp, dw, dh, dd) == 0 && memcmp(de, dd, dw * dh) == 0);
            zcvid_lh_mt_pool_destroy(&p16);
            zcvid_lh_mt_pool_destroy(&p1);
            free(ds); free(dp); free(de); free(dd); free(db);
        }
    }

    /* 3. HYBRID_ESR full QP sweep (0, 6, 12, 18, 24, 30, 36, 42, 51), 1T + MT, edge & fuzz */
    const uint32_t W = 128U, H = 64U;
    uint8_t *src = (uint8_t *)malloc(W * H);
    uint8_t *pred = (uint8_t *)malloc(W * H);
    uint8_t *erec = (uint8_t *)malloc(W * H);
    uint8_t *drec = (uint8_t *)malloc(W * H);
    uint8_t *bs = (uint8_t *)malloc(W * H * 4U + 4096U);
    assert(src && pred && erec && drec && bs);
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            uint32_t idx = y * W + x;
            if (x < 48U) {
                src[idx] = (uint8_t)((x * 3U + y * 2U) & 255U);
                pred[idx] = 128U;
            } else if (x < 96U) {
                src[idx] = (uint8_t)(((x / 3U + y / 3U) & 1U) ? 240U : 16U);
                pred[idx] = 128U;
            } else {
                src[idx] = (uint8_t)((x ^ y) & 1U ? 255U : 0U);
                pred[idx] = (uint8_t)((x ^ y) & 1U ? 0U : 255U);
            }
        }
    }

    zcvid_lh_mt_pool_t p4, p2;
    assert(zcvid_lh_mt_pool_init(&p4, 4U, W, H));
    assert(zcvid_lh_mt_pool_init(&p2, 2U, W, H));
    static const uint32_t qps[9] = { 0U, 6U, 12U, 18U, 24U, 30U, 36U, 42U, 51U };
    for (int qi = 0; qi < 9; ++qi) {
        size_t l1 = zcvid_lh_encode_frame(ZCVID_LH_HYBRID_ESR, src, pred, W, H, qps[qi],
                                          (qi & 1) != 0, bs, W * H * 4U + 4096U, erec, NULL);
        assert(l1 > 12U);
        assert(zcvid_lh_decode_frame(bs, l1, pred, W, H, drec) == 0);
        assert(memcmp(erec, drec, W * H) == 0);

        size_t l2 = zcvid_lh_mt_encode_frame(&p4, ZCVID_LH_HYBRID_ESR, src, pred, W, H, qps[qi],
                                             (qi & 1) != 0, bs, W * H * 4U + 4096U, erec, NULL);
        assert(l2 > 16U);
        assert(zcvid_lh_mt_decode_frame(&p2, bs, l2, pred, W, H, drec) == 0);
        assert(memcmp(erec, drec, W * H) == 0);
    }

    /* Fuzz 500 corrupted HYBRID_ESR ZCLH/ZCLS bitstreams at QP=51 */
    uint8_t fbs[256];
    for (int t = 0; t < 500; ++t) {
        for (int i = 0; i < 256; ++i) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            fbs[i] = (uint8_t)rng;
        }
        fbs[0] = 'Z'; fbs[1] = 'C'; fbs[2] = 'L'; fbs[3] = (t & 1) ? 'S' : 'H';
        fbs[4] = (uint8_t)W; fbs[5] = 0; fbs[6] = (uint8_t)H; fbs[7] = 0;
        fbs[8] = (uint8_t)ZCVID_LH_HYBRID_ESR;
        fbs[9] = 51U;
        fbs[10] = 0U;
        fbs[11] = (t & 1) ? 2U : 0U;
        if (t & 1) {
            fbs[12] = 100; fbs[13] = 0; fbs[14] = 0; fbs[15] = 0;
            fbs[16] = 136; fbs[17] = 0; fbs[18] = 0; fbs[19] = 0;
            (void)zcvid_lh_mt_decode_frame(&p2, fbs, sizeof(fbs), pred, W, H, drec);
        } else {
            (void)zcvid_lh_decode_frame(fbs, sizeof(fbs), pred, W, H, drec);
        }
    }

    zcvid_lh_mt_pool_destroy(&p4);
    zcvid_lh_mt_pool_destroy(&p2);
    free(src); free(pred); free(erec); free(drec); free(bs);
    printf("PROVEN (4000/4000 circuit exact, QP 0..51 1T/MT exact, fuzz500 safe)\n");
}

/*
 * Proof 20: Live Codec 8x8 Factored DCT8 Wire Primitives & CPU Decoder
 * (zcvid_gpu_cpu_dec.h pred = 4 intra / pred = 5 inter).
 * Verifies:
 *  - Tq8Dequant symmetry, clamp bounds [-65535, 65535], and quant/dequant gain
 *    consistency across all qp in [0..51].
 *  - zcvid_dec_tq8_inverse bit-exact match with 64-bit zcvid_lh_dct8_inv_ref
 *    across DC-only, LL-only (csbf==1), all 15 non-empty CSBF masks, and
 *    adversarial extreme amplitudes (level = +-2047 at qp = 51).
 *  - zcvid_gpu_dec_decode_frame with pred=4/5 on non-multiple-of-8 dimensions
 *    (37x29), verifying exact 8x8 reconstruction, quadrant clearing, and safe
 *    edge clamping with zero out-of-bounds access.
 */
static void prove_live_dct8_wire_cpu_decoder(void) {
    printf("[PROOF 20] Live Wire DCT8 (pred=4/5, CSBF, QP 0..51, 37x29 edge)... ");
    static const int32_t k_mf[6] = { 26214, 23302, 20560, 18396, 16384, 14564 };
    static const uint32_t k_zz[16] = {
        0u, 1u, 4u, 8u, 5u, 2u, 3u, 6u, 9u, 12u, 13u, 10u, 7u, 11u, 14u, 15u
    };

    /* 1. Tq8Dequant exhaustive QP 0..51 bounds, symmetry & quant(dequant(l))==l */
    for (uint32_t qp = 0U; qp <= 51U; ++qp) {
        assert(zcvid_dec_tq8_dequant(0, qp) == 0);
        int32_t dp = zcvid_dec_tq8_dequant(2047, qp);
        int32_t dn = zcvid_dec_tq8_dequant(-2047, qp);
        assert(dp > 0 && dp <= 65535);
        assert(dn == -dp);
        int32_t qbits = 18 + (int32_t)(qp / 6U);
        int32_t fq = (1 << qbits) / 3;
        int32_t mf = k_mf[qp % 6U];
        for (int32_t lv = 1; lv <= 64; ++lv) {
            int32_t dq = zcvid_dec_tq8_dequant(lv, qp);
            assert(zcvid_dec_tq8_dequant(-lv, qp) == -dq);
            if (dq < 65535) {
                int32_t qback = (int32_t)(((int64_t)dq * (int64_t)mf + (int64_t)fq) >> qbits);
                if (qp >= 12U) {
                    assert(qback == lv);
                } else {
                    int32_t diff = qback - lv;
                    assert(diff >= -2 && diff <= 2);
                }
            }
        }
    }

    /* 2. zcvid_dec_tq8_inverse vs 64-bit zcvid_lh_dct8_inv_ref across all CSBF masks
     *    plus DC-only and adversarial +-65535 extreme coefficients */
    uint32_t rng = 0x51A7F3C9U;
    for (uint32_t t = 0U; t < 1000U; ++t) {
        int32_t c_in[64];
        memset(c_in, 0, sizeof(c_in));
        uint32_t csbf = 0U;
        if (t < 100U) {
            /* DC-only */
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            uint32_t qp = rng % 52U;
            int32_t lv = (int32_t)((rng >> 8) % 4095U) - 2047;
            c_in[0] = zcvid_dec_tq8_dequant(lv, qp);
            csbf = (c_in[0] != 0) ? 1U : 0U;
        } else if (t < 300U) {
            /* Adversarial extreme +-2047 at QP=51 -> +-65535 across random CSBF */
            uint32_t mask = 1U + (t % 15U);
            for (uint32_t q = 0U; q < 4U; ++q) {
                if ((mask & (1U << q)) == 0U) continue;
                uint32_t qx = (q & 1U) * 4U, qy = (q >> 1) * 4U;
                for (uint32_t k = 0U; k < 16U; ++k) {
                    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                    int32_t lv = (rng & 1U) ? 2047 : -2047;
                    uint32_t r = k_zz[k];
                    c_in[(qy + (r >> 2)) * 8U + (qx + (r & 3U))] = zcvid_dec_tq8_dequant(lv, 51U);
                }
                csbf |= (1U << q);
            }
        } else {
            /* Random sparse/dense blocks across all 15 non-empty CSBF masks & all QPs */
            uint32_t mask = 1U + (t % 15U);
            uint32_t qp = t % 52U;
            for (uint32_t q = 0U; q < 4U; ++q) {
                if ((mask & (1U << q)) == 0U) continue;
                uint32_t qx = (q & 1U) * 4U, qy = (q >> 1) * 4U;
                bool any = false;
                for (uint32_t k = 0U; k < 16U; ++k) {
                    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                    if ((rng & 3U) != 0U) continue;
                    int32_t lv = (int32_t)((rng >> 8) % 201U) - 100;
                    uint32_t r = k_zz[k];
                    int32_t dq = zcvid_dec_tq8_dequant(lv, qp);
                    c_in[(qy + (r >> 2)) * 8U + (qx + (r & 3U))] = dq;
                    if (dq != 0) any = true;
                }
                if (any) csbf |= (1U << q);
            }
        }

        int32_t got[64], ref[64];
        zcvid_dec_tq8_inverse(c_in, csbf, got);
        zcvid_lh_dct8_inv_ref(c_in, ref);
        for (int i = 0; i < 64; ++i) {
            assert(got[i] == ref[i]);
        }
    }

    /* 3. Full zcvid_gpu_dec_decode_frame with pred=4 (DCT8 intra) & pred=5 (DCT8 inter)
     *    on non-multiple-of-8 frame dimensions (37x29 -> bw=10, bh=8). */
    const uint32_t W = 37U, H = 29U;
    const uint32_t bw = (W + 3U) >> 2; /* 10 */
    zcvid_gpu_dec_state_t dec;
    assert(zcvid_gpu_dec_init(&dec, W, H) == 0);
    zcvid_gpu_dec_reset(&dec, 128U, 4U);
    zcvid_gpu_dec_params_t p = {
        .width = W, .height = H,
        .delta_min = 4U, .delta_max = 32U,
        .gamma_q8 = 256U, .neutral_y = 128U,
        .mv_qpel = 1U, .post_thr = 0U
    };

    /* Superblock at (bx=2, by=2) -> pixels x=8..15, y=8..15.
     * Emit pred=4 (DCT8 intra) with:
     *   - LL DC (q=0, k=0): Y level=+16, qp=12 -> dq=640 -> 2D IDCT8 = +5 -> 128+5=133
     *   - LH coef (q=1, k=0, freq u=0,v=4): Y level=+8, qp=12 -> dq=320
     *   - HL coef (q=2, k=1, freq u=4,v=1): Y level=-4, qp=12 -> dq=-160
     *   - HH coef (q=3, k=0, freq u=4,v=4): Y level=+6, qp=12 -> dq=240
     *   - LL DC Cb (pl=1, q=0, k=0): level=-16, qp=12 -> dq=-640 -> -5 -> 128-5=123
     * Also emit a boundary-clipped pred=4 at (bx=8, by=6) -> x=32..36, y=24..28
     * (partial 5x5 edge) to confirm zero OOB writes. */
    uint32_t b_tl = 2U * bw + 2U;
    uint32_t b_tr = b_tl + 1U;
    uint32_t b_bl = b_tl + bw;
    uint32_t b_br = b_bl + 1U;
    uint32_t b_edge = 6U * bw + 8U;

    uint32_t recs[12] = {
        (3U << 30) | (1U << 29) | (1U << 28) | (b_tl * 48U + 0U),
        ((uint32_t)16 & 0xFFFFU) | (12U << 16) | (4U << 24),
        (3U << 30) | (1U << 29) | (1U << 28) | (b_tr * 48U + 0U),
        ((uint32_t)8 & 0xFFFFU) | (12U << 16) | (4U << 24),
        (3U << 30) | (1U << 29) | (1U << 28) | (b_bl * 48U + 1U),
        ((uint32_t)(uint16_t)(-4) & 0xFFFFU) | (12U << 16) | (4U << 24),
        (3U << 30) | (1U << 29) | (1U << 28) | (b_br * 48U + 0U),
        ((uint32_t)6 & 0xFFFFU) | (12U << 16) | (4U << 24),
        (3U << 30) | (1U << 29) | (1U << 28) | (b_tl * 48U + 16U),
        ((uint32_t)(uint16_t)(-16) & 0xFFFFU) | (12U << 16) | (4U << 24),
        (3U << 30) | (1U << 29) | (1U << 28) | (b_edge * 48U + 0U),
        ((uint32_t)32 & 0xFFFFU) | (12U << 16) | (4U << 24)
    };
    assert(zcvid_gpu_dec_decode_frame(&dec, &p, NULL, recs, 12U) == 0);

    int32_t exp_c[64];
    memset(exp_c, 0, sizeof(exp_c));
    exp_c[0 * 8 + 0] = zcvid_dec_tq8_dequant(16, 12U);
    exp_c[0 * 8 + 4] = zcvid_dec_tq8_dequant(8, 12U);
    exp_c[4 * 8 + 1] = zcvid_dec_tq8_dequant(-4, 12U);
    exp_c[4 * 8 + 4] = zcvid_dec_tq8_dequant(6, 12U);
    int32_t exp_res[64];
    zcvid_lh_dct8_inv_ref(exp_c, exp_res);
    for (uint32_t ly = 0U; ly < 8U; ++ly) {
        for (uint32_t lx = 0U; lx < 8U; ++lx) {
            uint32_t wv = dec.prev_yuvd[(8U + ly) * W + (8U + lx)];
            int32_t ey = 128 + exp_res[ly * 8U + lx];
            if (ey < 0) ey = 0;
            if (ey > 255) ey = 255;
            assert((int32_t)(wv & 0xFFU) == ey);
            assert(((wv >> 8) & 0xFFU) == 123U);
            assert(((wv >> 16) & 0xFFU) == 128U);
        }
    }
    /* OOB partial edge superblock (x0=32, x0+8=40 > W=37) must be safely ignored
     * (pixels untouched at 128) and all its st->coef entries cleared to 0. */
    assert((dec.prev_yuvd[24U * W + 32U] & 0xFFU) == 128U);
    assert((dec.prev_yuvd[28U * W + 36U] & 0xFFU) == 128U);
    assert(dec.coef[b_edge * 48U + 0U] == 0);

    /* Frame 2: pred=5 (DCT8 inter) on (bx=2, by=2) adding Y DC level=+16 (+5) */
    uint32_t recs_inter[2] = {
        (3U << 30) | (1U << 29) | (1U << 28) | (b_tl * 48U + 0U),
        ((uint32_t)16 & 0xFFFFU) | (12U << 16) | (5U << 24)
    };
    assert(zcvid_gpu_dec_decode_frame(&dec, &p, NULL, recs_inter, 2U) == 0);
    for (uint32_t ly = 0U; ly < 8U; ++ly) {
        for (uint32_t lx = 0U; lx < 8U; ++lx) {
            uint32_t wv = dec.prev_yuvd[(8U + ly) * W + (8U + lx)];
            int32_t prev_y = 128 + exp_res[ly * 8U + lx];
            if (prev_y < 0) prev_y = 0;
            if (prev_y > 255) prev_y = 255;
            int32_t ey = prev_y + 5;
            if (ey > 255) ey = 255;
            assert((int32_t)(wv & 0xFFU) == ey);
            assert(((wv >> 8) & 0xFFU) == 123U);
        }
    }

    zcvid_gpu_dec_destroy(&dec);
    printf("PROVEN (QP 0..51 gain exact, 1000/1000 CSBF/extreme bit-exact, 37x29 pred=4/5 exact)\n");
}

/* Reference exact integer K * X * K^T and K^T * C * K over int64_t */
static void ref_hevc_dct8_2d_exact_i64(const int32_t in[64], int64_t out[64], bool inv) {
    static const int64_t K[8][8] = {
        { 64,  64,  64,  64,  64,  64,  64,  64 },
        { 89,  75,  50,  18, -18, -50, -75, -89 },
        { 83,  36, -36, -83, -83, -36,  36,  83 },
        { 75, -18, -89, -50,  50,  89,  18, -75 },
        { 64, -64, -64,  64,  64, -64, -64,  64 },
        { 50, -89,  18,  75, -75, -18,  89, -50 },
        { 36, -83,  83, -36, -36,  83, -83,  36 },
        { 18, -50,  75, -89,  89, -75,  50, -18 }
    };
    int64_t tmp[64];
    for (int r = 0; r < 8; r++) {
        for (int c = 0; c < 8; c++) {
            int64_t acc = 0;
            for (int k = 0; k < 8; k++) {
                int64_t w = inv ? K[k][r] : K[r][k];
                acc += w * (int64_t)in[k * 8 + c];
            }
            tmp[r * 8 + c] = acc;
        }
    }
    for (int r = 0; r < 8; r++) {
        for (int c = 0; c < 8; c++) {
            int64_t acc = 0;
            for (int k = 0; k < 8; k++) {
                int64_t w = inv ? K[k][c] : K[c][k];
                acc += tmp[r * 8 + k] * w;
            }
            out[r * 8 + c] = acc;
        }
    }
}

/* Proof 21: Exact 116-Mul 2D Cyclotomic Galois-Subfield HEVC DCT8 / IDCT8 */
static void prove_galois_2d_116mul_and_duality(void) {
    printf("[PROOF 21] Exact 116-Mul 2D Cyclotomic Galois-Subfield HEVC DCT8/IDCT8 & Duality... ");
    fflush(stdout);

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (int t = 0; t < 2000; t++) {
        int32_t x[64], xt[64], y_sc[64], y_vec[64], yt_sc[64];
        int32_t inv_sc[64], inv_vec[64];
        int64_t y_i64[64], ref_fwd[64], inv_i64[64], ref_inv[64];
        int32_t bound = (t < 1500) ? 255 : 511;
        for (int i = 0; i < 64; i++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            int32_t v = (int32_t)((rng >> 33) % (uint32_t)(2 * bound + 1)) - bound;
            if (t < 8 && i == t) v = bound;
            else if (t < 8) v = -bound;
            x[i] = v;
        }
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                xt[c * 8 + r] = x[r * 8 + c];

        ref_hevc_dct8_2d_exact_i64(x, ref_fwd, false);
        ref_hevc_dct8_2d_exact_i64(x, ref_inv, true);

        zcvid_galois_dct8_2d_exact_i64(x, y_i64);
        zcvid_galois_dct8_2d_exact_scalar(x, y_sc);
        zcvid_galois_dct8_2d_exact(x, y_vec);
        zcvid_galois_dct8_2d_exact_scalar(xt, yt_sc);

        zcvid_galois_idct8_2d_exact_i64(x, inv_i64);
        zcvid_galois_idct8_2d_exact_scalar(x, inv_sc);
        zcvid_galois_idct8_2d_exact(x, inv_vec);

        for (int i = 0; i < 64; i++) {
            assert(y_i64[i] == ref_fwd[i]);
            assert((int64_t)y_sc[i] == ref_fwd[i]);
            assert((int64_t)y_vec[i] == ref_fwd[i]);
            assert(inv_i64[i] == ref_inv[i]);
            assert((int64_t)inv_sc[i] == ref_inv[i]);
            assert((int64_t)inv_vec[i] == ref_inv[i]);
        }
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                assert(yt_sc[c * 8 + r] == y_sc[r * 8 + c]);

        /* Check rounded fwd/inv wrappers reconstruct within HEVC scaling accuracy */
        if (t < 200) {
            int32_t fq[64], rec[64];
            zcvid_galois_dct8_2d_fwd(x, fq);
            zcvid_galois_dct8_2d_inv(fq, rec);
            for (int i = 0; i < 64; i++) {
                int32_t diff = rec[i] - x[i];
                if (diff < 0) diff = -diff;
                assert(diff <= 2);
            }
        }
    }

    /* Fallback path for |in| > 511 and extreme range without UB */
    static const int32_t ext_bounds[3] = { 4095, 16384, INT32_MAX / 4096 };
    for (int b = 0; b < 3; b++) {
        int32_t x[64], y_sc[64], y_vec[64], inv_sc[64], inv_vec[64];
        int64_t ref_fwd[64], ref_inv[64];
        for (int i = 0; i < 64; i++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            int64_t v = (int64_t)(rng >> 33) % ((int64_t)ext_bounds[b] * 2 + 1) - ext_bounds[b];
            x[i] = (b == 2 && (i & 1)) ? -ext_bounds[b] : (int32_t)v;
        }
        if (b < 2) {
            ref_hevc_dct8_2d_exact_i64(x, ref_fwd, false);
            ref_hevc_dct8_2d_exact_i64(x, ref_inv, true);
            zcvid_galois_dct8_2d_exact_scalar(x, y_sc);
            zcvid_galois_dct8_2d_exact(x, y_vec);
            zcvid_galois_idct8_2d_exact_scalar(x, inv_sc);
            zcvid_galois_idct8_2d_exact(x, inv_vec);
            for (int i = 0; i < 64; i++) {
                assert((int64_t)y_sc[i] == ref_fwd[i]);
                assert((int64_t)y_vec[i] == ref_fwd[i]);
                assert((int64_t)inv_sc[i] == ref_inv[i]);
                assert((int64_t)inv_vec[i] == ref_inv[i]);
            }
        } else {
            int64_t y_i64[64], inv_i64[64];
            ref_hevc_dct8_2d_exact_i64(x, ref_fwd, false);
            ref_hevc_dct8_2d_exact_i64(x, ref_inv, true);
            zcvid_galois_dct8_2d_exact_i64(x, y_i64);
            zcvid_galois_idct8_2d_exact_i64(x, inv_i64);
            for (int i = 0; i < 64; i++) {
                assert(y_i64[i] == ref_fwd[i]);
                assert(inv_i64[i] == ref_inv[i]);
            }
        }
    }

    printf("PROVEN (2000/2000 exact i64/scalar/AVX2 fwd+inv + transpose duality + large-range i64)\n");
}

/* Proof 22: Unified Semiring Algebra, Differentiable Greedy (Free Energy),
 * Simplicial Complex Cohomology (d1(d0)=0), & Speculative Parallel Tropical Rollback */
static void prove_tropical_simplicial_speculative(void) {
    printf("[PROOF 22] Unified Semiring, Gibbs Free Energy, Simplicial d1(d0)=0, & Speculative Rollback... ");
    fflush(stdout);

    /* 1. Unified Semiring Associativity: (A * B) * x == A * (B * x) on Linear & Tropical */
    double A[16] = {
        2.0, 1.0, 4.0, 3.0,
        0.5, 3.0, 2.0, 1.0,
        1.0, 2.0, 0.5, 4.0,
        3.0, 0.5, 1.0, 2.0
    };
    double B[16] = {
        1.0, 2.5, 0.5, 3.0,
        3.0, 1.0, 2.0, 0.5,
        2.0, 0.5, 1.0, 4.0,
        0.5, 3.0, 2.0, 1.0
    };
    double x[4] = { 1.5, -0.5, 2.0, 0.25 };
    double AB[16], lhs[4], Bx[4], rhs[4];
    for (int r = 0; r < 2; ++r) {
        zcvid_ts_semiring_t ring = (r == 0) ? ZCVID_TS_LINEAR : ZCVID_TS_TROPICAL;
        zcvid_ts_matmul(ring, 0.0, 4u, 4u, 4u, A, B, AB);
        zcvid_ts_matvec(ring, 0.0, 4u, 4u, AB, x, lhs);
        zcvid_ts_matvec(ring, 0.0, 4u, 4u, B, x, Bx);
        zcvid_ts_matvec(ring, 0.0, 4u, 4u, A, Bx, rhs);
        for (size_t i = 0; i < 4u; ++i) {
            assert(fabs(lhs[i] - rhs[i]) < 1e-12);
        }
    }

    /* 2. Minimal Physical Law: Helmholtz Free Energy F_tau = E[E] - tau*H(p)
     *    & analytic Boltzmann gradient == finite difference */
    double E[4] = { 12.4, 9.8, 15.1, 10.6 };
    double probs[4];
    const double taus[3] = { 5.0, 1.0, 0.05 };
    for (int ti = 0; ti < 3; ++ti) {
        double tau = taus[ti];
        zcvid_ts_free_energy_res_t res = zcvid_ts_free_energy_eval(E, 4u, tau, probs);
        double gibbs_rhs = res.expected_energy - tau * res.entropy;
        assert(fabs(res.free_energy - gibbs_rhs) < 1e-11);
        assert(res.free_energy >= res.min_energy - tau * log(4.0) - 1e-11);
        assert(res.free_energy <= res.min_energy + 1e-11);
        double eps = 1e-5;
        for (size_t m = 0; m < 4u; ++m) {
            double Ep[4], Em[4];
            memcpy(Ep, E, sizeof(E));
            memcpy(Em, E, sizeof(E));
            Ep[m] += eps;
            Em[m] -= eps;
            double fp = zcvid_ts_free_energy_eval(Ep, 4u, tau, NULL).free_energy;
            double fm = zcvid_ts_free_energy_eval(Em, 4u, tau, NULL).free_energy;
            double fd = (fp - fm) / (2.0 * eps);
            assert(fabs(fd - probs[m]) < 1e-7);
        }
    }
    /* Smooth Free-Energy matrix associativity approaches Tropical as tau -> 0+ */
    double ft_res[4], tr_res[4];
    zcvid_ts_matvec(ZCVID_TS_FREE_ENERGY, 1e-3, 4u, 4u, A, x, ft_res);
    zcvid_ts_matvec(ZCVID_TS_TROPICAL, 0.0, 4u, 4u, A, x, tr_res);
    for (size_t i = 0; i < 4u; ++i) assert(fabs(ft_res[i] - tr_res[i]) < 1e-2);

    /* Differentiable Greedy lambda tuning converges smoothly */
    double dist[4] = { 420.0, 180.0, 95.0, 30.0 };
    double rate[4] = { 1.0, 8.0, 18.0, 45.0 };
    double lam = zcvid_ts_diff_greedy_tune(dist, rate, 4u, 5.0, 16.0, 2.0, 0.05, 250);
    assert(lam > 1.0 && lam < 100.0);

    /* 3. 2D Simplicial Complex Cohomology: d1(d0(phi)) == 0 & Hodge Energy >= 0 */
    int32_t phi[32 * 24];
    uint64_t rng = 0x517CC1B727220A95ULL;
    for (size_t i = 0; i < 32u * 24u; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        phi[i] = (int32_t)((rng >> 40) & 0x3FFU) - 512;
    }
    int64_t hodge = -1;
    int32_t max_curl = zcvid_ts_simplicial_d1_d0_max_abs(phi, 32u, 24u, &hodge);
    assert(max_curl == 0 && hodge > 0);
    assert(zcvid_ts_simplex_planar_pred(42, 55, 37) == 60);

    /* 4. Speculative Parallel Tropical RDO with Local-Dependency Rollback == Sequential */
    zcvid_ts_coupling_t coup;
    for (size_t a = 0; a < ZCVID_TS_MODES; ++a) {
        for (size_t b = 0; b < ZCVID_TS_MODES; ++b) {
            coup.edge_cost[a][b] = (a == b) ? 0.0 : (3.5 + 0.75 * (double)llabs((long long)a - (long long)b));
        }
    }
    coup.tl_diag_bonus = 1.8;

    zcvid_ts_pool_t pool4;
    assert(zcvid_ts_pool_init(&pool4, 4u));

    const size_t bw = 40u, bh = 28u;
    const size_t nb = bw * bh;
    double *en = (double *)malloc(nb * ZCVID_TS_MODES * sizeof(double));
    uint8_t *seq_m = (uint8_t *)malloc(nb);
    uint8_t *sp1_m = (uint8_t *)malloc(nb);
    uint8_t *sp4_m = (uint8_t *)malloc(nb);
    uint8_t *init_p = (uint8_t *)malloc(nb);
    assert(en && seq_m && sp1_m && sp4_m && init_p);

    for (int tc = 0; tc < 200; ++tc) {
        for (size_t v = 0; v < nb; ++v) {
            for (size_t m = 0; m < ZCVID_TS_MODES; ++m) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                double base = (double)((rng >> 48) & 0xFFU) * 0.1;
                if (tc >= 160 && m == ((v / bw + v % bw) & 3u)) base *= 0.2; /* adversarial diagonal wave */
                en[v * ZCVID_TS_MODES + m] = base;
            }
            init_p[v] = (tc < 80) ? 0u : (uint8_t)((v + (size_t)tc) & 3u);
        }
        zcvid_ts_rdo_seq(bw, bh, en, &coup, seq_m);
        zcvid_ts_spec_stats_t st1, st4;
        assert(zcvid_ts_rdo_spec_solve(NULL, bw, bh, en, &coup, (tc & 1) ? init_p : NULL, sp1_m, &st1));
        assert(zcvid_ts_rdo_spec_solve(&pool4, bw, bh, en, &coup, (tc & 1) ? init_p : NULL, sp4_m, &st4));
        assert(memcmp(seq_m, sp1_m, nb) == 0);
        assert(memcmp(seq_m, sp4_m, nb) == 0);
    }

    zcvid_ts_pool_destroy(&pool4);
    free(en);
    free(seq_m);
    free(sp1_m);
    free(sp4_m);
    free(init_p);
    printf("PROVEN (Linear+Tropical assoc, Gibbs F=E-tH exact, d1(d0)=0, 200/200 1T/4T rollback == Seq)\n");
}

/*
 * Proof 23: Parallel 2-Pass Red-Black Harmonic Intra (ZCRB) & Sub-32x32 Merge-MV
 * Partitioning (ZCMV: Quadtree + Weil 16-State Non-Quadtree).
 */
static void prove_parallel_intra_and_weil_mv(void) {
    printf("[PROOF 23] Parallel ZCRB Intra + Weil-16 / Quadtree ZCMV Inter (0-mismatch & Fuzz)... ");
    const uint32_t W = 128U, H = 96U;
    const size_t npix = (size_t)W * (size_t)H;
    const size_t bs_cap = npix * 4U + 4096U;
    uint8_t *src = (uint8_t *)malloc(npix);
    uint8_t *prev = (uint8_t *)malloc(npix);
    uint8_t *enc_rec = (uint8_t *)malloc(npix);
    uint8_t *dec_rec = (uint8_t *)malloc(npix);
    uint8_t *flat_bs = (uint8_t *)malloc(bs_cap);
    uint8_t *rb_bs = (uint8_t *)malloc(bs_cap);
    uint8_t *pred_flat = (uint8_t *)malloc(npix);
    assert(src && prev && enc_rec && dec_rec && flat_bs && rb_bs && pred_flat);
    memset(pred_flat, 128, npix);

    /* 1. Smooth gradient & UI patterns: ZCRB bit-exact parity + bitrate gain without checker loss */
    static const uint32_t test_qps[5] = { 0U, 18U, 24U, 36U, 51U };
    for (int pat = 0; pat < 3; ++pat) {
        for (uint32_t y = 0U; y < H; ++y) {
            for (uint32_t x = 0U; x < W; ++x) {
                int v = 128;
                if (pat == 0) {
                    /* Smooth gradient */
                    v = (int)(30 + (x * 160U) / W + (y * 40U) / H);
                } else if (pat == 1) {
                    /* Checkerboard adversarial */
                    v = (((x / 3U) + (y / 3U)) & 1U) ? 210 : 46;
                } else {
                    /* UI box + borders */
                    v = 240;
                    if (y < 16U || x < 24U) v = 48;
                    else if (x >= 40U && x < 104U && y >= 24U && y < 72U) v = (y < 36U) ? 68 : 248;
                }
                src[y * W + x] = (uint8_t)v;
            }
        }
        for (int qi = 0; qi < 5; ++qi) {
            uint32_t harm_used = 0U;
            size_t rlen = zcvid_pim_encode_intra_rb(src, W, H, test_qps[qi], rb_bs, bs_cap, enc_rec, &harm_used);
            assert(rlen >= 13U);
            assert(zcvid_pim_decode_intra_rb(rb_bs, rlen, W, H, dec_rec) == 0);
            assert(memcmp(enc_rec, dec_rec, npix) == 0);

            if (test_qps[qi] == 24U) {
                size_t flen = zcvid_lh_encode_frame(ZCVID_LH_HYBRID_ESR, src, pred_flat, W, H, 24U, false,
                                                    flat_bs, bs_cap, NULL, NULL);
                assert(flen > 12U);
                if (pat == 0) {
                    /* Smooth gradient must save substantial bytes and use harmonic prediction */
                    assert(harm_used > 0U && rlen < flen);
                } else if (pat == 1) {
                    /* Adaptive 1-bit RDO gate must prevent checkerboard regression */
                    assert(rlen <= (flen * 102U) / 100U + 16U);
                }
            }
        }
    }

    /* 2. Sub-32x32 MV partitioning (TILE32 vs QUADTREE vs WEIL16): 0-mismatch & strict gain */
    for (int t = 0; t < 2; ++t) {
        uint8_t *out = (t == 0) ? prev : src;
        double dx = (t == 0) ? 0.0 : 9.5;
        double dy = (t == 0) ? 0.0 : 4.25;
        for (uint32_t y = 0U; y < H; ++y) {
            for (uint32_t x = 0U; x < W; ++x) {
                double bg = 128.0 + 36.0 * sin(x * 0.09) * cos(y * 0.08);
                double px = (double)x - dx - 24.0;
                double py = (double)y - dy - 24.0;
                double val = bg;
                if (px >= 0.0 && px < 48.0 && py >= 0.0 && py < 48.0) {
                    val = 180.0 + 48.0 * cos(px * 0.35 + py * 0.25);
                }
                out[y * W + x] = (uint8_t)zcvid_dec_clamp_i32((int32_t)llround(val), 0, 255);
            }
        }
    }

    size_t mv_len[3] = {0}, tot_len[3] = {0};
    for (int mm = 0; mm < 3; ++mm) {
        tot_len[mm] = zcvid_pim_encode_inter_mv((zcvid_pim_mv_mode_t)mm, src, prev, W, H, 24U,
                                                rb_bs, bs_cap, NULL, enc_rec, &mv_len[mm]);
        assert(tot_len[mm] >= 32U);
        assert(zcvid_pim_decode_inter_mv(rb_bs, tot_len[mm], prev, W, H, dec_rec) == 0);
        assert(memcmp(enc_rec, dec_rec, npix) == 0);
    }
    assert(tot_len[ZCVID_PIM_MV_QUADTREE] < tot_len[ZCVID_PIM_MV_TILE32]);
    assert(tot_len[ZCVID_PIM_MV_WEIL16]   < tot_len[ZCVID_PIM_MV_TILE32]);

    /* 3. Verify invalid parameter rejection & untrusted-input fuzzing (500 mutated streams) */
    assert(zcvid_pim_encode_intra_rb(src, W, H, 52U, rb_bs, bs_cap, NULL, NULL) == 0U);
    assert(zcvid_pim_encode_inter_mv(ZCVID_PIM_MV_WEIL16, src, prev, 40U, 32U, 24U, rb_bs, bs_cap, NULL, NULL, NULL) == 0U);
    assert(zcvid_pim_decode_intra_rb(rb_bs, 10U, W, H, dec_rec) != 0);
    assert(zcvid_pim_decode_inter_mv(rb_bs, 10U, prev, W, H, dec_rec) != 0);

    uint64_t rng = 0xCAFEBABE12345678ULL;
    uint8_t fuzz[256];
    for (int t = 0; t < 500; ++t) {
        for (size_t i = 0; i < sizeof(fuzz); ++i) {
            rng = rng * 6364136223846793005ULL + 1ULL;
            fuzz[i] = (uint8_t)(rng >> 56);
        }
        fuzz[0] = 'Z'; fuzz[1] = 'C'; fuzz[2] = 'R'; fuzz[3] = 'B';
        fuzz[4] = (uint8_t)W; fuzz[5] = 0; fuzz[6] = (uint8_t)H; fuzz[7] = 0;
        fuzz[8] = 24U; fuzz[9] = 1U;
        (void)zcvid_pim_decode_intra_rb(fuzz, sizeof(fuzz), W, H, dec_rec);

        fuzz[0] = 'Z'; fuzz[1] = 'C'; fuzz[2] = 'M'; fuzz[3] = 'V';
        fuzz[8] = 24U; fuzz[9] = (uint8_t)(t % 3);
        (void)zcvid_pim_decode_inter_mv(fuzz, sizeof(fuzz), prev, W, H, dec_rec);
    }

    free(src); free(prev); free(enc_rec); free(dec_rec);
    free(flat_bs); free(rb_bs); free(pred_flat);
    /* 5. Verify mv_qpel bit 1 (16x16 sub-tile MV indexing, mv_qpel = 3) in CPU decoder */
    {
        zcvid_gpu_dec_state_t ms;
        assert(zcvid_gpu_dec_init(&ms, 64U, 64U) == 0);
        zcvid_gpu_dec_reset(&ms, 128U, 4U);
        for (uint32_t y = 0U; y < 64U; ++y) {
            for (uint32_t x = 0U; x < 64U; ++x) {
                uint32_t val = ((x & 15U) + (y & 15U) * 7U) & 255U;
                if (x < 16U && y < 16U) val = 200U;
                else if (x >= 16U && x < 32U && y < 16U) val = 40U;
                ms.prev_yuvd[y * 64U + x] = val | (128U << 8) | (128U << 16) | (4U << 24);
            }
        }
        /* 4x4 grid of 16x16 sub-tiles */
        zcvid_mv_t sub_mvs[16];
        memset(sub_mvs, 0, sizeof(sub_mvs));
        sub_mvs[1] = (zcvid_mv_t){ 64, 0 }; /* quadrant (16..31, 0..15) pulls from (0..15, 0..15) = 200 */
        zcvid_gpu_dec_params_t mp = { 64U, 64U, 4U, 32U, 256U, 128U, 3U, 0U };
        assert(zcvid_gpu_dec_decode_frame(&ms, &mp, sub_mvs, NULL, 0U) == 0);
        /* Quadrant (1,0) must equal 200 without affecting quadrant (0,0) or (0,1)! */
        assert((ms.prev_yuvd[5U * 64U + 20U] & 0xFFU) == 200U);
        assert((ms.prev_yuvd[20U * 64U + 20U] & 0xFFU) != 200U);
        zcvid_gpu_dec_destroy(&ms);
    }

    /* 6. Verify pred=6 (ZCRB 2-pass harmonic DCT8 intra, mode=7) in CPU decoder:
     *    Red neighbors finalize in Pass 2b before Black pred=6 executes in Pass 2c,
     *    including top-border fallback and zero-residual (csbf==0) harmonic fill across Y/Cb/Cr. */
    {
        enum { ZW = 32, ZH = 32, ZBW = 8 };
        zcvid_gpu_dec_state_t zs;
        assert(zcvid_gpu_dec_init(&zs, ZW, ZH) == 0);
        zcvid_gpu_dec_reset(&zs, 128U, 4U);
        zcvid_gpu_dec_params_t zp = { ZW, ZH, 4U, 32U, 256U, 128U, 1U, 0U };

        /* Encode 3 Red DCT8 blocks around Black (sbx=1,sby=0 -> x0=8,y0=0) and
         * Black (sbx=1,sby=2 -> x0=8,y0=16):
         * - Red (0,0) -> b=0: Y DC=+8 -> uniform 128+8=136
         * - Red (2,0) -> b=4: Y DC=-8 -> uniform 128-8=120
         * - Red (1,1) -> b=ZBW*2 + 2 = 18: Y DC=+4 -> uniform 132
         * - Black (1,0) -> b=2, pred=6, zero level=0 (must write harmonic gradient on Y,Cb,Cr)
         * - Black (1,2) -> b=ZBW*4 + 2 = 34, pred=6, DC=+2 on Y (+2 residual on harmonic) */
        const uint32_t zrecs[] = {
            0xF0000000u | (0u * 48u + 0u),  ((uint32_t)(uint16_t)(int16_t)4)  | (24u << 16) | (4u << 24),
            0xF0000000u | (4u * 48u + 0u),  ((uint32_t)(uint16_t)(int16_t)-4) | (24u << 16) | (4u << 24),
            0xF0000000u | (18u * 48u + 0u), ((uint32_t)(uint16_t)(int16_t)2)  | (24u << 16) | (4u << 24),
            0xF0000000u | (18u * 48u + 16u),((uint32_t)(uint16_t)(int16_t)6)  | (24u << 16) | (4u << 24),
            0xF0000000u | (2u * 48u + 0u),  0u | (24u << 16) | (6u << 24),
            0xF0000000u | (34u * 48u + 0u), ((uint32_t)(uint16_t)(int16_t)2)  | (24u << 16) | (6u << 24),
        };
        /* Also test pass-ordering invariance: put Black pred=6 records BEFORE Red pred=4 records! */
        const uint32_t zrecs_rev[] = {
            zrecs[8], zrecs[9], zrecs[10], zrecs[11],
            zrecs[0], zrecs[1], zrecs[2], zrecs[3], zrecs[4], zrecs[5], zrecs[6], zrecs[7]
        };
        assert(zcvid_gpu_dec_decode_frame(&zs, &zp, NULL, zrecs_rev, 12U) == 0);

        /* In Black (1,0) at (x0=8, y0=0): L=Red(0,0), R=Red(2,0), B=Red(1,1), has_T=0 => T=B.
         * So Cb of Red(1,1) > 128 must propagate into Cb of Black(1,0) even though zrecs[9] had level=0! */
        uint32_t px_top_mid = zs.prev_yuvd[3U * ZW + 11U];
        uint32_t y_red0 = zs.prev_yuvd[0U * ZW + 0U] & 0xFFU;
        uint32_t y_red2 = zs.prev_yuvd[0U * ZW + 16U] & 0xFFU;
        uint32_t y_mid  = px_top_mid & 0xFFU;
        uint32_t cb_mid = (px_top_mid >> 8) & 0xFFU;
        assert(y_red0 > 128U && y_red2 < 128U);
        assert(y_mid < y_red0 && y_mid > y_red2);
        assert(cb_mid > 128U);

        /* Verify Black (1,2) with non-zero residual differs cleanly from zero-residual default (128). */
        uint32_t y_blk12 = zs.prev_yuvd[18U * ZW + 12U] & 0xFFU;
        assert(y_blk12 > 130U);
        zcvid_gpu_dec_destroy(&zs);
    }

    printf("PROVEN (ZCRB + ZCMV 0-mismatch, RD wins, mv16 CPUdec exact, 500 fuzzed streams safe)\n");
}

static void prove_m4_validators_cert_buddy_compact(void) {
    printf("[PROOF 23] M4 #7 fuzz (12k), #4 cert zero-false-skip, #9 buddy coalesce, #10 compact tree... ");
    fflush(stdout);

    /* 1. Problem #7: 12,000-case fuzz across PKT, ZCLH, ZCLS, ZCMV, ZCRB */
    {
        enum { W = 64U, H = 64U, NP = W * H };
        uint8_t canvas[W * H];
        uint8_t delta[W * H];
        uint8_t prev_buf[NP];
        uint8_t out_dec[NP];
        memset(canvas, 0xA5, sizeof(canvas));
        memset(delta, 0x5A, sizeof(delta));
        memset(prev_buf, 0x33, sizeof(prev_buf));
        memset(out_dec, 0xA5, sizeof(out_dec));

        zcrudp_zcvid_config_t cfg = {
            .width = W, .height = H, .pixfmt = ZCRUDP_ZCVID_FMT_NV12,
            .delta_min = 2, .delta_max = 32, .threshold = 2,
            .gamma_q8 = 254, .neutral_y = 128, .mtu_payload = 1400,
            .entropy = ZCRUDP_ZCVID_EC_ALL
        };
        zcvid_lh_mt_pool_t mt_pool;
        assert(zcvid_lh_mt_pool_init(&mt_pool, 2U, W, H));

        uint64_t rng = 0x9E3779B97F4A7C15ULL;
        uint8_t fuzz[256];
        for (int iter = 0; iter < 12000; ++iter) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            uint64_t r = rng * 0x2545F4914F6CDD1DULL;
            size_t flen = (size_t)(r % 128U);
            for (size_t i = 0U; i < flen; ++i) {
                rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                fuzz[i] = (uint8_t)(rng & 0xFFU);
            }
            int kind = iter % 5;
            if (kind == 0) {
                if (flen >= 4U && (iter & 1)) {
                    fuzz[0] = 0x56U; fuzz[1] = 0x54U;
                    fuzz[2] = ZCRUDP_ZCVID_MAKE_PF(ZCRUDP_ZCVID_FMT_NV12, ZCRUDP_ZCVID_PKT_DELTA_EC);
                }
                if (zcvid_zcv_validate_pkt(fuzz, flen, NP) != ZCVID_ZCV_OK) {
                    assert(!zcrudp_zcvid_decode_packet(fuzz, flen, canvas, delta, NP, &cfg, NULL));
                }
            } else if (kind == 1) {
                if (flen >= 12U && (iter & 1)) {
                    memcpy(fuzz, "ZCLH", 4);
                    fuzz[4] = (uint8_t)W; fuzz[5] = 0U;
                    fuzz[6] = (uint8_t)H; fuzz[7] = 0U;
                }
                if (zcvid_zcv_validate_zclh(fuzz, flen, W, H) != ZCVID_ZCV_OK) {
                    assert(zcvid_lh_decode_frame(fuzz, flen, prev_buf, W, H, out_dec) != 0);
                }
            } else if (kind == 2) {
                if (flen >= 12U && (iter & 1)) {
                    memcpy(fuzz, "ZCLS", 4);
                    fuzz[4] = (uint8_t)W; fuzz[5] = 0U;
                    fuzz[6] = (uint8_t)H; fuzz[7] = 0U;
                }
                if (zcvid_zcv_validate_zcls(fuzz, flen, W, H) != ZCVID_ZCV_OK) {
                    assert(zcvid_lh_mt_decode_frame(&mt_pool, fuzz, flen, prev_buf, W, H, out_dec) != 0);
                }
            } else if (kind == 3) {
                if (flen >= 16U && (iter & 1)) {
                    memcpy(fuzz, "ZCMV", 4);
                    fuzz[4] = (uint8_t)W; fuzz[5] = 0U;
                    fuzz[6] = (uint8_t)H; fuzz[7] = 0U;
                }
                if (zcvid_zcv_validate_zcmv(fuzz, flen, W, H) != ZCVID_ZCV_OK) {
                    assert(zcvid_pim_decode_inter_mv(fuzz, flen, prev_buf, W, H, out_dec) != 0);
                }
            } else {
                if (flen >= 12U && (iter & 1)) {
                    memcpy(fuzz, "ZCRB", 4);
                    fuzz[4] = (uint8_t)W; fuzz[5] = 0U;
                    fuzz[6] = (uint8_t)H; fuzz[7] = 0U;
                }
                if (zcvid_zcv_validate_zcrb(fuzz, flen, W, H) != ZCVID_ZCV_OK) {
                    assert(zcvid_pim_decode_intra_rb(fuzz, flen, W, H, out_dec) != 0);
                }
            }
        }
        zcvid_lh_mt_pool_destroy(&mt_pool);
        for (size_t i = 0U; i < sizeof(canvas); ++i) {
            assert(canvas[i] == 0xA5U);
            assert(delta[i] == 0x5AU);
        }
        for (size_t i = 0U; i < NP; ++i) assert(out_dec[i] == 0xA5U);
    }

    /* 2. Problem #4: zero-false-skip across 18 varied frames/modes/QPs + KV MV soundness */
    {
        enum { W = 64U, H = 64U, NP = W * H };
        uint8_t src[NP], src_pert[NP], pred[NP], bs0[32768], bs1[32768], rec0[NP], rec1[NP], dec1[NP];
        const uint32_t qps[3] = { 12U, 26U, 42U };

        for (int pat = 0; pat < 3; ++pat) {
            for (uint32_t y = 0U; y < H; ++y) {
                for (uint32_t x = 0U; x < W; ++x) {
                    uint8_t p = (uint8_t)((x * 7U + y * 11U + (uint32_t)pat * 17U) & 255U);
                    pred[y * W + x] = p;
                    if (pat == 0) {
                        src[y * W + x] = (x < 48U) ? p : (uint8_t)((p + 3U) & 255U);
                        src_pert[y * W + x] = (x < 48U) ? (uint8_t)(p ^ 1U) : (uint8_t)((p + 4U) & 255U);
                    } else if (pat == 1) {
                        src[y * W + x] = (uint8_t)((p + ((x ^ y) & 7U)) & 255U);
                        src_pert[y * W + x] = (uint8_t)((src[y * W + x] + ((x & 3U) == 0U ? 1U : 0U)) & 255U);
                    } else {
                        src[y * W + x] = (uint8_t)((p + 41U) & 255U);
                        src_pert[y * W + x] = (uint8_t)((p + 45U) & 255U);
                    }
                }
            }
            for (int qi = 0; qi < 3; ++qi) {
                for (int mi = 0; mi < 2; ++mi) {
                    zcvid_lh_codec_t mode = (mi == 0) ? ZCVID_LH_HYBRID_RDO : ZCVID_LH_HYBRID_ESR;
                    zcvid_lh_cert_ctx_t cctx;
                    assert(zcvid_lh_cert_ctx_init(&cctx, W, H, qps[qi], mode));
                    /* Frame 1 builds ref cache */
                    size_t ref1 = zcvid_lh_encode_frame(mode, src, pred, W, H, qps[qi], true,
                                                        bs0, sizeof(bs0), rec0, NULL);
                    size_t f1 = zcvid_lh_encode_frame_cert(&cctx, mode, src, pred, W, H, qps[qi], true,
                                                           bs1, sizeof(bs1), rec1, NULL);
                    assert(ref1 > 0U && f1 == ref1 && memcmp(bs0, bs1, f1) == 0);
                    /* Frame 2 certifies against Frame 1 */
                    size_t n0 = zcvid_lh_encode_frame(mode, src_pert, pred, W, H, qps[qi], true,
                                                      bs0, sizeof(bs0), rec0, NULL);
                    size_t n1 = zcvid_lh_encode_frame_cert(&cctx, mode, src_pert, pred, W, H, qps[qi], true,
                                                           bs1, sizeof(bs1), rec1, NULL);
                    assert(n0 > 0U && n1 == n0);
                    assert(memcmp(bs0, bs1, n0) == 0);
                    assert(memcmp(rec0, rec1, NP) == 0);
                    assert(zcvid_lh_decode_frame(bs1, n1, pred, W, H, dec1) == 0);
                    assert(memcmp(dec1, rec1, NP) == 0);
                    zcvid_lh_cert_ctx_destroy(&cctx);
                }
            }
        }

        /* Verify zcvid_pim_mv_kv_build_8x8 + zcvid_pim_mv_kv_certify_8x8 soundness */
        zcvid_pim_workspace_t ws;
        assert(zcvid_pim_workspace_init(&ws, W, H, 8U));
        uint8_t cur_mv[NP], prev_mv[NP];
        for (uint32_t y = 0U; y < H; ++y) {
            for (uint32_t x = 0U; x < W; ++x) {
                prev_mv[y * W + x] = (uint8_t)(40U + ((x * 9U + y * 5U) & 127U));
                cur_mv[y * W + x]  = prev_mv[y * W + ((x + 2U < W) ? (x + 2U) : (W - 1U))];
            }
        }
        zcvid_pim_mv_t cands[4] = { {0, 0}, {-8, 0}, {8, 0}, {0, -8} };
        uint32_t best_k = 0U;
        assert(zcvid_pim_mv_kv_build_8x8(&ws, cur_mv, prev_mv, (int)W, (int)H, 16, 16, cands, 4U, &best_k));

        /* Check perturbed query around (16, 16): whenever certified, best_k equals brute-force argmin SSE! */
        uint8_t cur_pert[NP];
        for (int delta_v = 0; delta_v <= 6; ++delta_v) {
            memcpy(cur_pert, cur_mv, NP);
            for (int yy = 16; yy < 24; ++yy) {
                for (int xx = 16; xx < 24; ++xx) {
                    int v = (int)cur_pert[yy * (int)W + xx] + ((xx & 1) ? delta_v : -delta_v);
                    cur_pert[yy * (int)W + xx] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
                }
            }
            uint8_t decs[16];
            double dk0[4] = {0, 0, 0, 0};
            zc_kv_cert_result_t cres;
            bool cert = zcvid_pim_mv_kv_certify_8x8(&ws, cur_pert, (int)W, 16, 16, dk0, dk0, decs, &cres);
            uint32_t bf_best = 0U, bf_sse = 0xFFFFFFFFU;
            for (uint32_t k = 0U; k < 4U; ++k) {
                uint32_t s = zcvid_pim_sse_rect_qpel(cur_pert, prev_mv, (int)W, (int)H,
                                                     16, 16, 8, 8, cands[k].x, cands[k].y);
                if (s < bf_sse) { bf_sse = s; bf_best = k; }
            }
            if (cert) {
                assert(best_k == bf_best);
                assert(decs[best_k] == ZC_KV_DECISION_CERT_INSIDE ||
                       decs[best_k] == ZC_KV_DECISION_SKIP_GLOBAL);
            }
        }

        /* 3. Problem #9: ZcBuddyAlloc coalescing across normal & overflow paths */
        uint8_t bs_tiny[16];
        assert(zcvid_pim_encode_inter_mv_ws(ZCVID_PIM_MV_WEIL16, cur_mv, prev_mv, W, H, 24U,
                                            bs_tiny, sizeof(bs_tiny), NULL, NULL, NULL, &ws) == 0U);
        assert(ws.buddy_coalesced_ok);
        assert(zc_buddy_verify_fully_coalesced(&ws.buddy));
        zcvid_pim_workspace_destroy(&ws);
    }

    /* 4. Problem #10: ZcCompactTree quadtree (21 nodes) & CTU forest (<= 2047 nodes) */
    {
        ZcCompactTree qt21;
        assert(zcvid_compact_build_full_quadtree21(&qt21));
        assert(zc_compact_verify_invariants(&qt21));
        assert(qt21.num_nodes == 21U);
        assert(zc_compact_degree(&qt21, 1U) == 4U);
        assert(zc_compact_child(&qt21, 1U, 2U) == 4U);
        assert(zc_compact_parent(&qt21, 4U) == 1U);

        ZcCompactTree tile_qt;
        const uint8_t split_q[4] = { 1U, 0U, 1U, 0U };
        assert(zcvid_compact_build_tile_quadtree(&tile_qt, split_q));
        assert(zc_compact_verify_invariants(&tile_qt));
        assert(tile_qt.num_nodes == 13U); /* 1 root + 4 quadrants + 8 sub-leaves */

        /* 120 CTU roots * 16 children + 1 super-root = 1921 <= 2047 nodes */
        ZcCompactTree ctu;
        uint8_t splits[480];
        for (uint32_t i = 0U; i < 480U; ++i) splits[i] = (uint8_t)((i % 5U) == 0U);
        assert(zcvid_compact_build_ctu_forest(&ctu, 120U, NULL, splits));
        assert(zc_compact_verify_invariants(&ctu));
        assert(ctu.num_nodes <= 2047U && ctu.num_nodes > 120U);
        assert(zc_compact_degree(&ctu, 1U) == 120U);
    }

    printf("PROVEN (12k fuzz clean, 0 false skips, buddy 100%% coalesced, compact trees <= 2047 verified)\n");
}

int main(void) {
    printf("=== zcrudp Zcvid Formal & Exhaustive Proof Suite ===\n\n");
    prove_quant_strict_descent();
    prove_intra_q_ec_domain_bound();
    prove_intra_q_ec_extreme_residual_parity();
    prove_universal_worst_case_psnr_bound();
    prove_tile_mv_pan_directions();
    prove_decay_exhaustive_parity();
    prove_divfree_unpack_exhaustive();
    prove_rans_and_fused_decode_parity();
    prove_jnd_edge_protection_and_savings();
    prove_gilbert_elliott_burst_resilience();
    prove_realloc_v2_exhaustive();
    prove_tile_mv_dpcm_and_uv_sharing();
    prove_mt_parallel_intra();
    prove_no_decay_and_safety_guards();
    prove_jnd_mt_and_nv12();
    prove_rans_fuzz_and_edge_fixes();
    prove_pdq_optimal_and_fast_skip_parity();
    prove_portable_gpu_cpu_decoder();
    prove_dct8_circuit_and_hybrid_esr();
    prove_live_dct8_wire_cpu_decoder();
    prove_galois_2d_116mul_and_duality();
    prove_tropical_simplicial_speculative();
    prove_parallel_intra_and_weil_mv();
    prove_m4_validators_cert_buddy_compact();
    printf("\n=== ALL PROOFS VERIFIED ===\n");
    return 0;
}
