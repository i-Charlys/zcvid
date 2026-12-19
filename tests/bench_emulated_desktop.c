/*
 * bench_emulated_desktop.c
 *
 * End-to-end emulated 1280x720 (720p) interactive desktop session benchmark
 * comparing raw, naive 16x16 tile diff, HYBRID_ESR (QP=0), and the unified
 * multi-paradigm zero-float RDO selector (CVM + OT+CVM + STG Grammar + RIV EC).
 *
 * 60 frames (55.3 MB raw), 5 realistic phases:
 *   - Frame  0     : Initial IDE keyframe (toolbar + sidebar + code + statusbar)
 *   - Frames 1..9  : Idle IDE + blinking cursor + status badge tick
 *   - Frames 10..21: Vertical code scroll (dy=-32 px/frame)
 *   - Frames 22..31: Global dimming / night-light exposure fade
 *   - Frames 32..49: 6-frame repeating build spinner animation (3 cycles)
 *   - Frames 50..59: Hard cut to new terminal view + cursor/scroll
 *
 * Asserts 100% bit-exact reconstruction (memcmp == 0) on every single frame.
 */

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "zcvid_paradigm_rdo.h"
#include "zcvid_latent_hybrid.h"

#define DT_W 1280u
#define DT_H 720u
#define DT_N ((size_t)DT_W * DT_H)
#define DT_FRAMES 60u

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static size_t naive_tile_diff_16(const uint8_t *prev, const uint8_t *curr, uint32_t w, uint32_t h) {
    if (!prev) return (size_t)w * h;
    size_t bytes = 10;
    for (uint32_t ty = 0; ty < h; ty += 16) {
        uint32_t rh = (ty + 16 <= h) ? 16 : (h - ty);
        for (uint32_t tx = 0; tx < w; tx += 16) {
            uint32_t rw = (tx + 16 <= w) ? 16 : (w - tx);
            int diff = 0;
            for (uint32_t r = 0; r < rh && !diff; ++r) {
                if (memcmp(prev + (size_t)(ty + r) * w + tx,
                           curr + (size_t)(ty + r) * w + tx, rw) != 0) diff = 1;
            }
            bytes += diff ? (2u + (size_t)rw * rh) : 1u;
        }
    }
    return bytes;
}

static void draw_rect(uint8_t *fb, uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint8_t v) {
    if (x >= DT_W || y >= DT_H) return;
    if (x + w > DT_W) w = DT_W - x;
    if (y + h > DT_H) h = DT_H - y;
    for (uint32_t r = 0; r < h; ++r) {
        memset(fb + (size_t)(y + r) * DT_W + x, v, w);
    }
}

static void draw_ide_frame(uint8_t *fb, uint32_t scroll_y, uint32_t cursor_on,
                           uint32_t badge_tick, int spinner_phase, int terminal_mode) {
    /* Base dark theme background */
    uint8_t bg = terminal_mode ? 14u : 28u;
    memset(fb, bg, DT_N);

    if (!terminal_mode) {
        /* Top toolbar (0..40) & left file-tree sidebar (0..220) */
        draw_rect(fb, 0, 0, DT_W, 40, 42);
        draw_rect(fb, 0, 40, 220, DT_H - 64, 34);
        draw_rect(fb, 0, DT_H - 24, DT_W, 24, 50);

        /* Sidebar file items */
        for (uint32_t i = 0; i < 18; ++i) {
            uint32_t fy = 60 + i * 28;
            draw_rect(fb, 20, fy, 90 + ((i * 37) % 80), 8, (i == 4) ? 210 : 120);
        }

        /* Code editor lines (scrollable area: x=240..1240, y=48..688) */
        for (uint32_t y = 48; y < DT_H - 32; ++y) {
            uint32_t sy = y + scroll_y;
            uint32_t line_id = sy / 20u;
            uint32_t ly = sy % 20u;
            if (ly >= 5 && ly <= 13) {
                uint32_t indent = ((line_id * 3u) % 4u) * 24u;
                uint32_t start_x = 248 + indent;
                uint32_t words = 3u + (line_id % 7u);
                uint32_t x = start_x;
                for (uint32_t wd = 0; wd < words && x + 60 < DT_W - 40; ++wd) {
                    uint32_t h = line_id * 2654435761u + wd * 40503u;
                    uint32_t wlen = 28u + ((h >> 16) % 52u);
                    uint8_t shade = (uint8_t)(160 + ((h >> 8) & 79u));
                    /* Simulated crisp glyph bars */
                    for (uint32_t gx = 0; gx < wlen; gx += 7) {
                        if (((gx + h) & 3u) != 0u) {
                            draw_rect(fb, x + gx, y, 5, 1, shade);
                        }
                    }
                    x += wlen + 12u;
                }
            }
        }

        /* Blinking cursor */
        if (cursor_on) {
            draw_rect(fb, 512, 224, 3, 16, 245);
        }
        /* Status badge tick */
        draw_rect(fb, DT_W - 140, DT_H - 18, 96, 12, (uint8_t)(120 + (badge_tick * 15) % 120));

        /* Repeating 6-frame animated spinner / toast notification */
        if (spinner_phase >= 0) {
            uint32_t tx = DT_W - 260, ty = 56;
            draw_rect(fb, tx, ty, 232, 72, 60);
            uint32_t sx = tx + 24 + (uint32_t)(spinner_phase % 6) * 28u;
            draw_rect(fb, sx, ty + 24, 24, 24, (uint8_t)(210 + (spinner_phase % 3) * 15));
        }
    } else {
        /* Distinct terminal screen (hard cut) */
        draw_rect(fb, 0, 0, DT_W, 32, 64);
        for (uint32_t y = 48; y < DT_H - 20; ++y) {
            uint32_t sy = y + scroll_y;
            uint32_t line_id = sy / 18u;
            uint32_t ly = sy % 18u;
            if (ly >= 4 && ly <= 12) {
                uint32_t x = 24;
                for (uint32_t wd = 0; wd < 5 + (line_id % 6); ++wd) {
                    uint32_t h = (line_id + 77u) * 1597334677u + wd * 3812015801u;
                    uint32_t wlen = 24u + ((h >> 12) % 64u);
                    if (x + wlen >= DT_W - 24) break;
                    for (uint32_t gx = 0; gx < wlen; gx += 6) {
                        draw_rect(fb, x + gx, y, 4, 1, (uint8_t)(180 + (h & 63)));
                    }
                    x += wlen + 10u;
                }
            }
        }
        if (cursor_on) draw_rect(fb, 24, 300, 10, 14, 250);
    }
}

int main(void) {
    printf("=== Emulated 1280x720 (720p) 60-Frame Interactive Desktop Benchmark ===\n");
    printf("Raw frame: %zu B | Total raw (60 frames): %zu B (%.2f MB)\n\n",
           DT_N, DT_N * DT_FRAMES, (double)(DT_N * DT_FRAMES) / (1024.0 * 1024.0));

    uint8_t *prev = (uint8_t *)malloc(DT_N);
    uint8_t *curr = (uint8_t *)malloc(DT_N);
    uint8_t *dec  = (uint8_t *)malloc(DT_N);
    uint8_t *base_fade = (uint8_t *)malloc(DT_N);
    uint8_t *stream = (uint8_t *)malloc(DT_N * 2 + 8192);
    uint8_t *lh_bs  = (uint8_t *)malloc(DT_N * 2 + 8192);
    uint8_t *lh_rec = (uint8_t *)malloc(DT_N);
    uint8_t *pred128 = (uint8_t *)malloc(DT_N);

    zcvid_prdo_ctx_t ectx, dctx;
    memset(&ectx, 0, sizeof(ectx));
    memset(&dctx, 0, sizeof(dctx));
    const size_t cand_cap = DT_N * 2 + 8192;
    ectx.state_scratch = (uint8_t *)malloc(DT_N);
    ectx.ot_warped     = (uint8_t *)malloc(DT_N);
    ectx.cand_buf      = (uint8_t *)malloc(cand_cap);
    ectx.cand_cap      = cand_cap;
    ectx.riv_coeffs    = (int32_t *)malloc(DT_N * sizeof(int32_t));
    ectx.riv_lo        = (int32_t *)malloc(DT_N * sizeof(int32_t));
    ectx.riv_hi        = (int32_t *)malloc(DT_N * sizeof(int32_t));
    ectx.riv_order     = (uint32_t *)malloc(DT_N * sizeof(uint32_t));
    ectx.riv_tmp       = (int32_t *)malloc(DT_W * sizeof(int32_t));
    ectx.stg_dict      = (zcvid_stg_dict_t *)malloc(sizeof(zcvid_stg_dict_t));
    ectx.stg_max_frames = 16u;
    ectx.stg_frame_store = (uint8_t *)malloc((size_t)ectx.stg_max_frames * DT_N);

    dctx.state_scratch = (uint8_t *)malloc(DT_N);
    dctx.ot_warped     = (uint8_t *)malloc(DT_N);
    dctx.cand_buf      = (uint8_t *)malloc(cand_cap);
    dctx.cand_cap      = cand_cap;
    dctx.riv_coeffs    = (int32_t *)malloc(DT_N * sizeof(int32_t));
    dctx.riv_lo        = (int32_t *)malloc(DT_N * sizeof(int32_t));
    dctx.riv_hi        = (int32_t *)malloc(DT_N * sizeof(int32_t));
    dctx.riv_order     = (uint32_t *)malloc(DT_N * sizeof(uint32_t));
    dctx.riv_tmp       = (int32_t *)malloc(DT_W * sizeof(int32_t));
    dctx.stg_dict      = (zcvid_stg_dict_t *)malloc(sizeof(zcvid_stg_dict_t));
    dctx.stg_max_frames = 16u;
    dctx.stg_frame_store = (uint8_t *)malloc((size_t)dctx.stg_max_frames * DT_N);

    /* Scratch copy of stg_dict so losing RDO candidates don't desync encoder/decoder */
    zcvid_stg_dict_t *stg_snapshot = (zcvid_stg_dict_t *)malloc(sizeof(zcvid_stg_dict_t));

    if (!prev || !curr || !dec || !base_fade || !stream || !lh_bs || !lh_rec || !pred128 ||
        !ectx.state_scratch || !ectx.ot_warped || !ectx.cand_buf || !ectx.riv_coeffs ||
        !ectx.riv_lo || !ectx.riv_hi || !ectx.riv_order || !ectx.riv_tmp ||
        !ectx.stg_dict || !ectx.stg_frame_store || !dctx.stg_dict || !dctx.stg_frame_store ||
        !stg_snapshot) {
        printf("OOM\n");
        return 1;
    }

    memset(pred128, 128, DT_N);
    zcvid_stg_init(ectx.stg_dict);
    zcvid_stg_init(dctx.stg_dict);

    size_t total_naive = 0, total_prdo = 0, total_lh_qp0 = 0, total_prdo_kf = 0;
    size_t phase_bytes[6] = {0};
    uint32_t phase_frames[6] = {0};
    uint32_t mode_counts[5] = {0};
    double total_enc_ms = 0.0, total_dec_ms = 0.0;

    for (uint32_t f = 0; f < DT_FRAMES; ++f) {
        int phase = 0;
        int try_riv = 0, try_ot = 0;
        zcvid_cvm_hints_t hints;
        memset(&hints, 0, sizeof(hints));

        if (f == 0) {
            phase = 0; try_riv = 1;
            draw_ide_frame(curr, 0, 1, 0, -1, 0);
        } else if (f <= 9) {
            phase = 1;
            draw_ide_frame(curr, 0, f & 1u, f, -1, 0);
        } else if (f <= 21) {
            phase = 2;
            uint32_t sy = (f - 9u) * 32u;
            draw_ide_frame(curr, sy, 0, f, -1, 0);
            if (f == 21) memcpy(base_fade, curr, DT_N);
        } else if (f <= 31) {
            phase = 3; try_ot = 1;
            double gamma = 0.96 - (double)(f - 22u) * 0.035;
            for (size_t i = 0; i < DT_N; ++i) {
                double x = (double)base_fade[i] / 255.0;
                double y = pow(x, gamma) * 240.0 + 8.0;
                if (y > 255.0) y = 255.0;
                curr[i] = (uint8_t)y;
            }
        } else if (f <= 49) {
            phase = 4;
            int sp = (int)((f - 32u) % 6u);
            draw_ide_frame(curr, 0, 0, 0, sp, 0);
        } else {
            phase = 5;
            if (f == 50) try_riv = 1;
            uint32_t sy = (f - 50u) * 18u;
            draw_ide_frame(curr, sy, f & 1u, 0, -1, 1);
        }

        const uint8_t *p_in = (f == 0) ? NULL : prev;
        total_naive += naive_tile_diff_16(p_in, curr, DT_W, DT_H);

        /* Snapshot grammar state before RDO trial so losing STG never mutates live state */
        *stg_snapshot = *ectx.stg_dict;
        uint32_t saved_nframes = ectx.stg_dict->num_frames;

        /* For pure grammar phase (spinner loop), don't skip STG; on non-cut frames keep riv off */
        size_t slen = 0;
        zcvid_prdo_decision_t pr;
        double t0 = now_ms();
        int rc = zcvid_prdo_encode_frame(&ectx, p_in, curr, DT_W, DT_H,
                                         NULL, try_riv, try_ot,
                                         stream, DT_N * 2 + 8192, &slen, &pr);
        double t1 = now_ms();
        if (rc != ZCVID_PRDO_OK) {
            printf("FAIL encode f=%u rc=%d\n", f, rc);
            return 1;
        }
        /* Restore encoder grammar state if STG was not the winning mode */
        if (pr.chosen_mode != ZCVID_PRDO_STG) {
            *ectx.stg_dict = *stg_snapshot;
            ectx.stg_dict->num_frames = saved_nframes;
        }

        zcvid_prdo_mode_t dmode = 0;
        double t2 = now_ms();
        rc = zcvid_prdo_decode_frame(&dctx, p_in, stream, slen, DT_W, DT_H, dec, &dmode);
        double t3 = now_ms();
        if (rc != ZCVID_PRDO_OK || dmode != pr.chosen_mode || memcmp(curr, dec, DT_N) != 0) {
            printf("FAIL decode f=%u rc=%d mode=%d/%d\n", f, rc, (int)dmode, (int)pr.chosen_mode);
            return 1;
        }

        /* Baseline HYBRID_ESR QP=0 on keyframes/cuts (intra) */
        if (f == 0 || f == 50) {
            zcvid_lh_stats_t lst;
            total_prdo_kf += slen;
            total_lh_qp0 += zcvid_lh_encode_frame(ZCVID_LH_HYBRID_ESR, curr, pred128,
                                                  DT_W, DT_H, 0, false,
                                                  lh_bs, DT_N * 2 + 8192, lh_rec, &lst);
        }

        total_prdo += slen;
        total_enc_ms += (t1 - t0);
        total_dec_ms += (t3 - t2);
        phase_bytes[phase] += slen;
        phase_frames[phase]++;
        if ((unsigned)pr.chosen_mode < 5u) mode_counts[(unsigned)pr.chosen_mode]++;

        memcpy(prev, curr, DT_N);
    }

    const char *pnames[6] = {
        "Keyfrm (IDE)     ",
        "Idle+cursor/tick ",
        "Scroll dy=-32    ",
        "Gamma fade       ",
        "Spinner loop (x3)",
        "Hard cut + term  "
    };
    printf("Phase              | Frames |  PRDO Bytes |   Avg B/f  | Ratio vs Raw\n");
    printf("-------------------+--------+-------------+------------+-------------\n");
    for (int p = 0; p < 6; ++p) {
        double raw_p = (double)phase_frames[p] * (double)DT_N;
        printf("%s | %6u | %11zu | %10.1f | %9.1fx\n",
               pnames[p], phase_frames[p], phase_bytes[p],
               (double)phase_bytes[p] / (double)phase_frames[p],
               raw_p / (double)phase_bytes[p]);
    }
    printf("-------------------+--------+-------------+------------+-------------\n");
    size_t raw_tot = DT_N * DT_FRAMES;
    printf("TOTAL (60 frames)  | %6u | %11zu | %10.1f | %9.1fx (0 mismatch!)\n",
           DT_FRAMES, total_prdo, (double)total_prdo / (double)DT_FRAMES,
           (double)raw_tot / (double)total_prdo);
    printf("Naive tile diff    | %6u | %11zu | %10.1f | %9.1fx\n",
           DT_FRAMES, total_naive, (double)total_naive / (double)DT_FRAMES,
           (double)raw_tot / (double)total_naive);
    printf("Keyframes (f0+f50) | HYBRID_ESR QP0 = %zu B (lossy) vs PRDO = %zu B (bit-exact!)\n",
           total_lh_qp0, total_prdo_kf);
    printf("Modes chosen: CVM=%u | STG_Grammar=%u | RIV_EC=%u | OT+CVM=%u\n",
           mode_counts[ZCVID_PRDO_CVM], mode_counts[ZCVID_PRDO_STG],
           mode_counts[ZCVID_PRDO_RIV_EC], mode_counts[ZCVID_PRDO_OT_CVM]);
    printf("Latency (1T C11 -O3): avg enc=%.2f ms/frame | avg dec=%.2f ms/frame\n",
           total_enc_ms / (double)DT_FRAMES, total_dec_ms / (double)DT_FRAMES);
    printf("Bitrate @ 60fps: %.2f Mbps (lossless 4:4:4 exact!)\n",
           ((double)total_prdo * 8.0) / 1e6);

    free(prev); free(curr); free(dec); free(base_fade); free(stream);
    free(lh_bs); free(lh_rec); free(pred128);
    free(ectx.state_scratch); free(ectx.ot_warped); free(ectx.cand_buf);
    free(ectx.riv_coeffs); free(ectx.riv_lo); free(ectx.riv_hi);
    free(ectx.riv_order); free(ectx.riv_tmp); free(ectx.stg_dict); free(ectx.stg_frame_store);
    free(dctx.state_scratch); free(dctx.ot_warped); free(dctx.cand_buf);
    free(dctx.riv_coeffs); free(dctx.riv_lo); free(dctx.riv_hi);
    free(dctx.riv_order); free(dctx.riv_tmp); free(dctx.stg_dict); free(dctx.stg_frame_store);
    free(stg_snapshot);
    return 0;
}
