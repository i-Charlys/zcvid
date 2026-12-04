/**
 * @file bench_j2_codec_tune.c
 * @brief Real-frame offline Tool 4 (J_2 Tubular Resolvent) wall-crossing
 *        calibration directly on the zcvid C11 codec (zcvid_codec.h).
 *
 * Evaluates real J = MSE_luma + lambda * (total_bytes * 8) across a 6-frame
 * 640x360 NV12 textured + moving UI/edge sequence while enforcing:
 *   - 100% hard conflict-graph feasibility (theta_e^2 = 0) at every step,
 *   - zero-variance deterministic J_2 blocker/wall-crossing gradients,
 *   - 100% bit-exact closed-loop encoder/decoder parity (mismatch == 0).
 */

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "zcvid_codec.h"

#define BENCH_W      640U
#define BENCH_H      360U
#define BENCH_FRAMES 6U
#define NUM_BANDS    8U
#define BAND_ROWS    (BENCH_H / NUM_BANDS) /* 45 rows/band -> 28800 px = 2880 10-px blocks */
#define MAX_PKTS     2048U
#define PKT_STRIDE   1400U

static inline uint64_t read_ns(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

typedef struct {
    uint8_t *pkts;
    size_t  *lens;
    size_t   count;
    size_t   max_pkts;
    size_t   mtu;
    size_t   total_bytes;
} bench_sink_t;

static void bench_sink_cb(const uint8_t *data, size_t len, void *ctx) {
    bench_sink_t *s = (bench_sink_t *)ctx;
    if (s->count < s->max_pkts && len <= s->mtu) {
        memcpy(s->pkts + s->count * s->mtu, data, len);
        s->lens[s->count] = len;
        s->count++;
    }
    s->total_bytes += len;
}

/* =========================================================================
 * Self-Contained Tool 4 (J_2) 64-Vertex Blocker / Wall-Crossing Helper
 * ========================================================================= */

static void j2_sort_desc(const double *y, size_t n, uint32_t *order, uint32_t *pos) {
    for (size_t i = 0u; i < n; ++i) order[i] = (uint32_t)i;
    for (size_t i = 1u; i < n; ++i) {
        uint32_t key = order[i];
        double ky = y[key];
        size_t j = i;
        while (j > 0u) {
            uint32_t prev = order[j - 1u];
            if (y[prev] > ky || (y[prev] == ky && prev < key)) break;
            order[j] = prev;
            --j;
        }
        order[j] = key;
    }
    if (pos) {
        for (size_t i = 0u; i < n; ++i) pos[order[i]] = (uint32_t)i;
    }
}

static uint64_t j2_greedy_mis_u64(const double *y, const uint64_t *adj_mask, size_t n) {
    uint32_t order[64];
    j2_sort_desc(y, n, order, NULL);
    uint64_t chosen = 0ULL;
    uint64_t blocked = 0ULL;
    for (size_t i = 0u; i < n; ++i) {
        uint32_t v = order[i];
        uint64_t bit = 1ULL << v;
        if (!(blocked & bit)) {
            chosen |= bit;
            blocked |= adj_mask[v];
        }
    }
    return chosen;
}

static bool j2_is_feasible(uint64_t mask, const uint64_t *adj_mask, size_t n) {
    for (size_t u = 0u; u < n; ++u) {
        if ((mask & (1ULL << u)) && (mask & adj_mask[u])) return false;
    }
    return true;
}

typedef struct {
    uint32_t u_star;
    uint32_t v;
    double   d_v;
    uint64_t s_crit;
} j2_wall_t;

static size_t j2_extract_active_walls(const double *y,
                                      const uint64_t *adj_mask,
                                      size_t n,
                                      uint64_t *out_s_star,
                                      j2_wall_t *out_walls) {
    uint32_t order[64], pos[64];
    j2_sort_desc(y, n, order, pos);

    uint64_t S_star = 0ULL;
    uint64_t blocked = 0ULL;
    for (size_t i = 0u; i < n; ++i) {
        uint32_t v = order[i];
        uint64_t bit = 1ULL << v;
        if (!(blocked & bit)) {
            S_star |= bit;
            blocked |= adj_mask[v];
        }
    }
    *out_s_star = S_star;

    size_t wcnt = 0u;
    for (size_t v = 0u; v < n; ++v) {
        if (S_star & (1ULL << v)) continue;
        uint64_t blk_set = adj_mask[v] & S_star;
        if (!blk_set) continue;

        uint32_t u_star = 0u;
        uint32_t best_pos = UINT32_MAX;
        for (uint32_t w = 0u; w < (uint32_t)n; ++w) {
            if ((blk_set & (1ULL << w)) && pos[w] < best_pos) {
                best_pos = pos[w];
                u_star = w;
            }
        }
        double d_v = y[u_star] - y[v];
        if (d_v < 0.0) d_v = 0.0;

        /* Move v immediately before u_star and recompute exact cascade S_crit */
        uint32_t new_ord[64];
        size_t k = 0u;
        for (size_t i = 0u; i < n; ++i) {
            uint32_t w = order[i];
            if (w == (uint32_t)v) continue;
            if (w == u_star) new_ord[k++] = (uint32_t)v;
            new_ord[k++] = w;
        }
        uint64_t bl2 = 0ULL;
        uint64_t S_crit = 0ULL;
        for (size_t i = 0u; i < n; ++i) {
            uint32_t w = new_ord[i];
            if (!(bl2 & (1ULL << w))) {
                S_crit |= (1ULL << w);
                bl2 |= adj_mask[w];
            }
        }
        out_walls[wcnt].u_star = u_star;
        out_walls[wcnt].v = (uint32_t)v;
        out_walls[wcnt].d_v = d_v;
        out_walls[wcnt].s_crit = S_crit;
        wcnt++;
    }
    return wcnt;
}

/* =========================================================================
 * Synthetic 640x360 NV12 Textured + Moving UI/Edge Sequence
 * ========================================================================= */

typedef struct {
    uint8_t *frames[BENCH_FRAMES];
    size_t   planar_sz;
    size_t   y_sz;
    size_t   uv_sz;
    uint8_t *enc_ref;
    uint8_t *enc_delta;
    uint8_t *dec_canvas;
    uint8_t *dec_delta;
    uint8_t *pkt_store;
    size_t  *pkt_lens;
} codec_ctx_t;

static void generate_sequence(codec_ctx_t *ctx) {
    const uint32_t w = BENCH_W, h = BENCH_H;
    for (uint32_t f = 0U; f < BENCH_FRAMES; ++f) {
        uint8_t *y_pl = ctx->frames[f];
        uint8_t *uv_pl = y_pl + ctx->y_sz;

        for (uint32_t y = 0U; y < h; ++y) {
            uint32_t band = y / BAND_ROWS;
            for (uint32_t x = 0U; x < w; ++x) {
                /* Gentle slowly drifting background */
                int32_t val = 104 + (int32_t)((x / 16U + y / 16U) & 15U) * 2;
                /* High-detail textured + moving UI/edge content concentrated in odd bands {1, 3, 5} */
                if (band == 1U || band == 3U || band == 5U) {
                    uint32_t tx = x + f * 3U;
                    uint32_t ty = y + f;
                    int32_t chk = (((tx / 12U) ^ (ty / 12U)) & 1U) ? 26 : -24;
                    int32_t edge = ((tx % 24U) < 4U) ? 22 : 0;
                    val = 128 + chk + edge;
                }
                /* Moving crisp UI card inside band 3 */
                int32_t cx0 = 160 + (int32_t)f * 8;
                int32_t cy0 = (int32_t)(3U * BAND_ROWS) + 6;
                if ((int32_t)x >= cx0 && (int32_t)x < cx0 + 180 &&
                    (int32_t)y >= cy0 && (int32_t)y < cy0 + 32) {
                    int32_t lx = (int32_t)x - cx0;
                    int32_t ly = (int32_t)y - cy0;
                    if (lx < 2 || ly < 2 || lx >= 178 || ly >= 30) {
                        val = 236;
                    } else {
                        val = (((lx / 8) + (ly / 8)) & 1) ? 196 : 84;
                    }
                }
                if (val < 0) val = 0;
                if (val > 255) val = 255;
                y_pl[(size_t)y * w + x] = (uint8_t)val;
            }
        }
        for (uint32_t y = 0U; y < h / 2U; ++y) {
            for (uint32_t x = 0U; x < w; x += 2U) {
                uv_pl[(size_t)y * w + x + 0U] = (uint8_t)(120 + ((x * 16U) / w));
                uv_pl[(size_t)y * w + x + 1U] = (uint8_t)(120 + ((y * 16U) / (h / 2U)));
            }
        }
    }
}

typedef struct {
    double   mse_luma;
    double   psnr_db;
    uint64_t total_bytes;
    double   j_cost;
    uint64_t mismatch_px;
} eval_res_t;

static eval_res_t evaluate_schedule(codec_ctx_t *ctx, uint64_t band_mask, double lambda) {
    const zcrudp_zcvid_config_t cfg_base = {
        .width = BENCH_W,
        .height = BENCH_H,
        .pixfmt = ZCRUDP_ZCVID_FMT_NV12,
        .delta_min = 3,
        .delta_max = 24,
        .threshold = 6,
        .gamma_q8 = 252,
        .neutral_y = 128,
        .mtu_payload = 1380,
        .entropy = ZCRUDP_ZCVID_EC_ALL,
        .intra_qstep = 4
    };
    zcrudp_zcvid_config_t cfg_hifi = cfg_base;
    cfg_hifi.threshold = 1;
    zcrudp_zcvid_config_t cfg_eco = cfg_base;
    cfg_eco.threshold = 14;

    memset(ctx->enc_ref, cfg_base.neutral_y, ctx->planar_sz);
    memset(ctx->dec_canvas, cfg_base.neutral_y, ctx->planar_sz);
    memset(ctx->enc_delta, cfg_base.delta_min, ctx->planar_sz);
    memset(ctx->dec_delta, cfg_base.delta_min, ctx->planar_sz);

    uint8_t pkt_buf[1400];
    bench_sink_t sink = {
        .pkts = ctx->pkt_store,
        .lens = ctx->pkt_lens,
        .count = 0,
        .max_pkts = MAX_PKTS,
        .mtu = PKT_STRIDE,
        .total_bytes = 0
    };

    const size_t y_px_per_band = (size_t)BENCH_W * BAND_ROWS;
    const size_t y_blks_per_band = y_px_per_band / 10U;
    double sum_mse = 0.0;
    uint64_t sum_bytes = 0ULL;
    uint64_t total_mismatch = 0ULL;

    for (uint16_t f = 0U; f < BENCH_FRAMES; ++f) {
        const uint8_t *src = ctx->frames[f];
        sink.count = 0;
        sink.total_bytes = 0;

        if (f == 0U) {
            /* Frame 0: full-frame zcrudp_zcvid_encode_frame + keyframe disocclusion anchor */
            zcrudp_zcvid_encode_frame(src, ctx->enc_ref, ctx->enc_delta, f,
                                      &cfg_base, pkt_buf, bench_sink_cb, &sink);
            zcrudp_zcvid_repair_disocclusions(src, ctx->enc_ref, ctx->enc_delta,
                                              ctx->y_sz, 4U, 0, f, &cfg_base,
                                              pkt_buf, bench_sink_cb, &sink);
        } else {
            /* Frames 1..5: per-band threshold + HiFi selective disocclusion repair */
            for (uint32_t b = 0U; b < NUM_BANDS; ++b) {
                size_t b0 = (size_t)b * y_blks_per_band;
                size_t b1 = b0 + y_blks_per_band;
                bool hifi = ((band_mask >> b) & 1ULL) != 0ULL;
                const zcrudp_zcvid_config_t *bcfg = hifi ? &cfg_hifi : &cfg_eco;
                zcrudp_zcvid_encode_plane_range(
                    src, ctx->enc_ref, ctx->enc_delta, ctx->y_sz,
                    b0, b1, 0, f, bcfg, pkt_buf, bench_sink_cb, &sink);
                if (hifi) {
                    /* Selective intra repair for uncovered moving edges inside HiFi band */
                    size_t px0 = (size_t)b * y_px_per_band;
                    size_t px1 = px0 + y_px_per_band;
                    for (size_t off = px0; off < px1; off += 64U) {
                        size_t end = (off + 64U <= px1) ? (off + 64U) : px1;
                        uint32_t bad = 0U;
                        for (size_t i = off; i < end; ++i) {
                            int d = (int)src[i] - (int)ctx->enc_ref[i];
                            if (d < 0) d = -d;
                            if (d > 14) bad++;
                        }
                        if (bad >= 6U) {
                            zcrudp_zcvid_encode_intra_range(
                                src, ctx->enc_ref, ctx->enc_delta, off, end,
                                ctx->y_sz, 0, f, &cfg_hifi, pkt_buf, bench_sink_cb, &sink);
                        }
                    }
                }
            }
            zcrudp_zcvid_encode_plane(
                src + ctx->y_sz, ctx->enc_ref + ctx->y_sz, ctx->enc_delta + ctx->y_sz,
                ctx->uv_sz, 1, f, &cfg_base, pkt_buf, bench_sink_cb, &sink);
        }

        /* Real closed-loop decoder: decay planes then decode every packet */
        zcrudp_zcvid_decay_plane(ctx->dec_canvas, ctx->y_sz, cfg_base.gamma_q8, cfg_base.neutral_y);
        zcrudp_zcvid_decay_plane(ctx->dec_canvas + ctx->y_sz, ctx->uv_sz, cfg_base.gamma_q8, cfg_base.neutral_y);

        for (size_t p = 0; p < sink.count; ++p) {
            const uint8_t *pd = sink.pkts + p * sink.mtu;
            zcrudp_zcvid_pkt_hdr_t hdr;
            bool ok = zcrudp_zcvid_pkt_hdr_read_le(pd, &hdr);
            assert(ok);
            size_t plane_off = (hdr.plane == 0) ? 0U : ctx->y_sz;
            size_t plane_len = (hdr.plane == 0) ? ctx->y_sz : ctx->uv_sz;
            ok = zcrudp_zcvid_decode_packet(
                pd, sink.lens[p],
                ctx->dec_canvas + plane_off,
                ctx->dec_delta + plane_off,
                plane_len, &cfg_base, NULL);
            assert(ok);
        }

        /* Strict bit-exact closed-loop parity */
        for (size_t i = 0; i < ctx->planar_sz; ++i) {
            if (ctx->enc_ref[i] != ctx->dec_canvas[i]) total_mismatch++;
        }
        assert(total_mismatch == 0ULL);

        double f_mse = 0.0;
        for (size_t i = 0; i < ctx->y_sz; ++i) {
            double d = (double)src[i] - (double)ctx->dec_canvas[i];
            f_mse += d * d;
        }
        sum_mse += f_mse / (double)ctx->y_sz;
        sum_bytes += (uint64_t)sink.total_bytes;
    }

    eval_res_t res;
    res.mse_luma = sum_mse / (double)BENCH_FRAMES;
    res.psnr_db = (res.mse_luma > 1e-12) ? (10.0 * log10((255.0 * 255.0) / res.mse_luma)) : 99.0;
    res.total_bytes = sum_bytes;
    res.j_cost = res.mse_luma + lambda * (double)(sum_bytes * 8ULL);
    res.mismatch_px = total_mismatch;
    return res;
}

int main(void) {
    uint64_t t_start = read_ns();

    zcrudp_zcvid_config_t tmp_cfg = {
        .width = BENCH_W, .height = BENCH_H, .pixfmt = ZCRUDP_ZCVID_FMT_NV12
    };
    codec_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.planar_sz = zcrudp_zcvid_planar_size(&tmp_cfg);
    ctx.y_sz = (size_t)BENCH_W * BENCH_H;
    ctx.uv_sz = ctx.y_sz / 2U;
    for (uint32_t f = 0U; f < BENCH_FRAMES; ++f) {
        ctx.frames[f] = (uint8_t *)malloc(ctx.planar_sz);
        assert(ctx.frames[f] != NULL);
    }
    ctx.enc_ref    = (uint8_t *)malloc(ctx.planar_sz);
    ctx.enc_delta  = (uint8_t *)malloc(ctx.planar_sz);
    ctx.dec_canvas = (uint8_t *)malloc(ctx.planar_sz);
    ctx.dec_delta  = (uint8_t *)malloc(ctx.planar_sz);
    ctx.pkt_store  = (uint8_t *)malloc(MAX_PKTS * PKT_STRIDE);
    ctx.pkt_lens   = (size_t *)malloc(MAX_PKTS * sizeof(size_t));
    assert(ctx.enc_ref && ctx.enc_delta && ctx.dec_canvas && ctx.dec_delta &&
           ctx.pkt_store && ctx.pkt_lens);

    generate_sequence(&ctx);

    /* Adjacent-band conflict graph P_8 (adjacent bands cannot both run HiFi) */
    uint64_t adj_mask[NUM_BANDS];
    for (uint32_t b = 0U; b < NUM_BANDS; ++b) {
        uint64_t m = 0ULL;
        if (b > 0U) m |= (1ULL << (b - 1U));
        if (b + 1U < NUM_BANDS) m |= (1ULL << (b + 1U));
        adj_mask[b] = m;
    }

    /* Initial naive band priorities y[0..7] favoring even bands {0,2,4,6} */
    double y[NUM_BANDS];
    for (uint32_t b = 0U; b < NUM_BANDS; ++b) {
        y[b] = ((b & 1U) == 0U) ? (1.15 - 0.01 * (double)b) : (0.95 - 0.01 * (double)b);
    }

    const double lambda = 2.0e-5; /* J = MSE_luma + lambda * total_bits */
    uint64_t s_init = j2_greedy_mis_u64(y, adj_mask, NUM_BANDS);
    assert(j2_is_feasible(s_init, adj_mask, NUM_BANDS));
    eval_res_t r_init = evaluate_schedule(&ctx, s_init, lambda);

    /* Verify deterministic zero-variance J_2 gradient */
    double g0[NUM_BANDS], g1[NUM_BANDS];
    for (int rep = 0; rep < 2; ++rep) {
        uint64_t s_cur = 0ULL;
        j2_wall_t walls[NUM_BANDS];
        size_t nw = j2_extract_active_walls(y, adj_mask, NUM_BANDS, &s_cur, walls);
        eval_res_t r_cur = evaluate_schedule(&ctx, s_cur, lambda);
        double *g = (rep == 0) ? g0 : g1;
        memset(g, 0, sizeof(double) * NUM_BANDS);
        const double tau = 0.40;
        for (size_t wi = 0u; wi < nw; ++wi) {
            if (walls[wi].d_v > 6.0 * tau) continue;
            eval_res_t r_crit = evaluate_schedule(&ctx, walls[wi].s_crit, lambda);
            double k_val = 0.5 * exp(-walls[wi].d_v / tau) / tau;
            double jump = r_cur.j_cost - r_crit.j_cost;
            g[walls[wi].v]      += k_val * jump;
            g[walls[wi].u_star] -= k_val * jump;
        }
    }
    double grad_diff = 0.0;
    for (uint32_t b = 0U; b < NUM_BANDS; ++b) grad_diff += fabs(g0[b] - g1[b]);
    assert(grad_diff == 0.0);

    /* Run Tool 4 J_2 wall-crossing calibration */
    const int STEPS = 8;
    uint64_t s_best = s_init;
    eval_res_t r_best = r_init;
    uint32_t wall_evals = 0U;

    for (int step = 0; step < STEPS; ++step) {
        double tau = 0.45 * pow(0.12 / 0.45, (double)step / (double)(STEPS - 1));
        double lr = 0.035;
        uint64_t s_cur = 0ULL;
        j2_wall_t walls[NUM_BANDS];
        size_t nw = j2_extract_active_walls(y, adj_mask, NUM_BANDS, &s_cur, walls);
        assert(j2_is_feasible(s_cur, adj_mask, NUM_BANDS));

        eval_res_t r_cur = evaluate_schedule(&ctx, s_cur, lambda);
        if (r_cur.j_cost < r_best.j_cost) {
            r_best = r_cur;
            s_best = s_cur;
        }

        double grad_y[NUM_BANDS];
        memset(grad_y, 0, sizeof(grad_y));
        for (size_t wi = 0u; wi < nw; ++wi) {
            if (walls[wi].d_v > 6.0 * tau) continue;
            assert(j2_is_feasible(walls[wi].s_crit, adj_mask, NUM_BANDS));
            eval_res_t r_crit = evaluate_schedule(&ctx, walls[wi].s_crit, lambda);
            wall_evals++;
            if (r_crit.j_cost < r_best.j_cost) {
                r_best = r_crit;
                s_best = walls[wi].s_crit;
            }
            double k_val = 0.5 * exp(-walls[wi].d_v / tau) / tau;
            double jump = r_cur.j_cost - r_crit.j_cost;
            grad_y[walls[wi].v]      += k_val * jump;
            grad_y[walls[wi].u_star] -= k_val * jump;
        }

        for (uint32_t b = 0U; b < NUM_BANDS; ++b) {
            double delta = lr * grad_y[b];
            if (delta > 0.30) delta = 0.30;
            if (delta < -0.30) delta = -0.30;
            y[b] += delta;
        }
    }

    uint64_t s_final = j2_greedy_mis_u64(y, adj_mask, NUM_BANDS);
    assert(j2_is_feasible(s_final, adj_mask, NUM_BANDS));
    eval_res_t r_final = evaluate_schedule(&ctx, s_final, lambda);
    double elapsed_ms = (double)(read_ns() - t_start) / 1e6;

    printf("==================================================================================\n");
    printf(" zcvid Tool 4 (J_2 Tubular Resolvent) Real-Frame Codec Calibration (640x360 NV12)\n");
    printf("==================================================================================\n");
    printf("  Frames=%u | Bands=%u (P_%u conflict, theta_e^2=0) | lambda=%.1e\n",
           BENCH_FRAMES, NUM_BANDS, NUM_BANDS, lambda);
    printf("  Before (S_init=0x%02llx):  MSE=%.3f | PSNR=%.2f dB | Bytes=%llu | J=%.3f | mismatch=%llu\n",
           (unsigned long long)s_init, r_init.mse_luma, r_init.psnr_db,
           (unsigned long long)r_init.total_bytes, r_init.j_cost,
           (unsigned long long)r_init.mismatch_px);
    printf("  After  (S_final=0x%02llx): MSE=%.3f | PSNR=%.2f dB | Bytes=%llu | J=%.3f | mismatch=%llu\n",
           (unsigned long long)s_final, r_final.mse_luma, r_final.psnr_db,
           (unsigned long long)r_final.total_bytes, r_final.j_cost,
           (unsigned long long)r_final.mismatch_px);
    printf("  Best   (S_best=0x%02llx):  MSE=%.3f | PSNR=%.2f dB | Bytes=%llu | J=%.3f | mismatch=%llu\n",
           (unsigned long long)s_best, r_best.mse_luma, r_best.psnr_db,
           (unsigned long long)r_best.total_bytes, r_best.j_cost,
           (unsigned long long)r_best.mismatch_px);
    printf("  J_2 grad variance=%.1f | wall_evals=%u | J_delta=%+.3f (%.1f%%) | elapsed=%.1f ms\n",
           grad_diff, wall_evals, r_final.j_cost - r_init.j_cost,
           100.0 * (r_final.j_cost - r_init.j_cost) / r_init.j_cost, elapsed_ms);
    fflush(stdout);

    assert(r_init.mismatch_px == 0ULL);
    assert(r_final.mismatch_px == 0ULL);
    assert(r_best.mismatch_px == 0ULL);
    assert(r_final.j_cost < r_init.j_cost);

    for (uint32_t f = 0U; f < BENCH_FRAMES; ++f) free(ctx.frames[f]);
    free(ctx.enc_ref);
    free(ctx.enc_delta);
    free(ctx.dec_canvas);
    free(ctx.dec_delta);
    free(ctx.pkt_store);
    free(ctx.pkt_lens);
    return 0;
}
