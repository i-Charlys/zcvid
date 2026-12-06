/*
 * zcvid_j2_tubular_fast.h - Problem #6: Quasi-Linear O(|E| log n) Top-k Active
 *                           Switching-Wall Extractor for Tool 4 (J_2)
 *
 * Replaces the Theta(n(n + |E|)) full-graph competitor scan S_crit(v) in Tool 4
 * (zcvid_section_x_tools.h / zcvid_hahn_weil_avx2_largen.h) with an exact,
 * zero-variance, output-sensitive tubular-band extractor:
 *
 *   1. Stratum 1 + Forward DAG Orientation in O(n log n + |E|):
 *        - Deterministic descending merge sort by (y[v], -v).
 *        - Single pass constructs hard-feasible S* (theta_e^2 = 0), exact
 *          higher-priority MIS blocker count blk_count[w], unique earliest
 *          blocker u*(v) for all v not in S*, and forward-oriented DAG CSR
 *          (fwd_off, fwd_nbr) storing ONLY edges (w -> x) with pos[w] < pos[x].
 *   2. Exact Thresholded Radix-Bucket Top-k Tubular Filter (d(v) <= c * tau):
 *        - Maps margins d(v) = y_{u*(v)} - y_v in [0, c * tau] into 256 linear
 *          buckets in O(n), extracting either ALL tubular walls (top_k == 0) or
 *          the exact top_k smallest-margin walls in O(n + W_k log W_k).
 *   3. Exact Output-Sensitive Multi-Vertex Delta-Cascade Repair:
 *        - For each extracted tubular wall (v, u*(v)), promotes v to pos[u*]-eps
 *          and repairs ONLY vertices whose higher-priority MIS blocker count
 *          changes, popped in strictly increasing priority order via a binary
 *          min-heap keyed by pos[w] with O(1) generation-stamped reset.
 *        - Complexity per wall v: O(vol^+(C(v)) log n), where C(v) = S* ^ S_crit(v)
 *          is the exact multi-vertex cascade set! ZERO scans outside C(v).
 *        - Total complexity: O(n log n + |E| + log n * sum_{v in W} vol^+(C(v))),
 *          strictly O(|E| log n) for top-k tubular extraction and in the tau -> 0+
 *          tubular / subcritical-cascade regime.
 *   4. Exact Distributional Consistency (Green-Stokes Conservation as tau -> 0+):
 *        - Supports both raw kernels (bit-exact parity with existing Tool 4 C11/HLSL)
 *          and exact renormalized compactly-supported tubular kernels
 *            k_{tau, c}(d) = 0.5 * exp(-d/tau) / (tau * (1 - exp(-c)))  [d <= c*tau]
 *          satisfying int_0^{c*tau} k_{tau,c}(u) du = 1/2 EXACTLY for every c > 0!
 *        - Strictly zero gradient variance (100% deterministic canonical order).
 *
 * Strictly header-only C11, reusable flat workspace (zero malloc in hot loop),
 * zero mutable globals, ASan/UBSan clean.
 */

#ifndef ZCVID_J2_TUBULAR_FAST_H
#define ZCVID_J2_TUBULAR_FAST_H

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    ZC_J2_KERNEL_LAPLACE_RAW    = 0u, /* 0.5 * exp(-d/tau) / tau (matches Tool 4 C11) */
    ZC_J2_KERNEL_LAPLACE_RENORM = 1u, /* 0.5 * exp(-d/tau) / (tau * (1 - exp(-c)))    */
    ZC_J2_KERNEL_SECH2_RAW      = 2u, /* 0.5 * sech^2(d/tau) / tau (matches HLSL m=0) */
    ZC_J2_KERNEL_SECH2_RENORM   = 3u  /* 0.5 * sech^2(d/tau) / (tau * tanh(c))        */
} zc_j2_kernel_mode_t;

typedef struct {
    uint32_t v;             /* Unchosen vertex entering S_crit(v) */
    uint32_t u_star;        /* Unique highest-priority MIS blocker leaving S_crit(v) */
    double   margin;        /* Exact wall distance d(v) = y_{u*(v)} - y_v >= 0 */
    double   jump_f;        /* Exact multi-vertex cascade jump F(S_crit(v)) - F(S*) */
    double   weight;        /* k_{tau,c}(d(v)) * jump_f */
    uint32_t cascade_flips; /* Exact |S* ^ S_crit(v)| (>= 2; >= 4 for multi-cascades) */
    uint32_t heap_pops;     /* Output-sensitive work telemetry for this wall */
} zc_j2_wall_t;

typedef struct {
    size_t   mis_size;
    size_t   tubular_candidates; /* Total walls with d(v) <= c * tau */
    size_t   extracted_walls;    /* Walls processed (<= top_k if top_k > 0) */
    size_t   total_cascade_flips;/* Sum |S* ^ S_crit(v)| across extracted walls */
    size_t   total_heap_pops;    /* Total priority-queue pops across all walls */
    double   f_star;             /* Exact hard-feasible objective F(S*) */
} zc_j2_fast_res_t;

typedef struct {
    uint32_t v;
    uint32_t u_star;
    double   margin;
} zc_j2_cand_t;

typedef struct {
    uint32_t pos;
    uint32_t node;
} zc_j2_heap_item_t;

/* Reusable flat workspace eliminating all per-call mallocs in training loops. */
typedef struct {
    size_t             cap_n;
    size_t             cap_m;         /* Undirected edge capacity |E| */
    uint32_t          *order;         /* [cap_n] */
    uint32_t          *sort_tmp;      /* [cap_n] */
    uint32_t          *pos;           /* [cap_n] */
    uint32_t          *u_star;        /* [cap_n] */
    uint32_t          *blk_count;     /* [cap_n] */
    uint32_t          *fwd_off;       /* [cap_n + 1] */
    uint32_t          *fwd_cur;       /* [cap_n] */
    uint32_t          *fwd_nbr;       /* [cap_m] */
    uint32_t          *cur_blk;       /* [cap_n] */
    uint32_t          *blk_stamp;     /* [cap_n] */
    uint32_t          *heap_stamp;    /* [cap_n] */
    uint8_t           *in_mis_tmp;    /* [cap_n] */
    zc_j2_cand_t      *cands;         /* [cap_n] */
    zc_j2_cand_t      *cands_sorted;  /* [cap_n] */
    zc_j2_heap_item_t *heap;          /* [cap_n] */
    uint32_t           stamp_counter;
} zc_j2_workspace_t;

static inline void zc_j2_workspace_free(zc_j2_workspace_t *ws) {
    if (!ws) return;
    free(ws->order);        free(ws->sort_tmp);     free(ws->pos);
    free(ws->u_star);       free(ws->blk_count);    free(ws->fwd_off);
    free(ws->fwd_cur);      free(ws->fwd_nbr);      free(ws->cur_blk);
    free(ws->blk_stamp);    free(ws->heap_stamp);   free(ws->in_mis_tmp);
    free(ws->cands);        free(ws->cands_sorted); free(ws->heap);
    memset(ws, 0, sizeof(*ws));
}

static inline bool zc_j2_workspace_ensure(zc_j2_workspace_t *ws, size_t n, size_t undirected_m) {
    if (!ws) return false;
    size_t req_m = (undirected_m > 0u) ? undirected_m : 1u;
    if (ws->cap_n >= n && ws->cap_m >= req_m) return true;
    zc_j2_workspace_free(ws);

    ws->order        = (uint32_t *)malloc(n * sizeof(uint32_t));
    ws->sort_tmp     = (uint32_t *)malloc(n * sizeof(uint32_t));
    ws->pos          = (uint32_t *)malloc(n * sizeof(uint32_t));
    ws->u_star       = (uint32_t *)malloc(n * sizeof(uint32_t));
    ws->blk_count    = (uint32_t *)malloc(n * sizeof(uint32_t));
    ws->fwd_off      = (uint32_t *)malloc((n + 1u) * sizeof(uint32_t));
    ws->fwd_cur      = (uint32_t *)malloc(n * sizeof(uint32_t));
    ws->fwd_nbr      = (uint32_t *)malloc(req_m * sizeof(uint32_t));
    ws->cur_blk      = (uint32_t *)malloc(n * sizeof(uint32_t));
    ws->blk_stamp    = (uint32_t *)calloc(n, sizeof(uint32_t));
    ws->heap_stamp   = (uint32_t *)calloc(n, sizeof(uint32_t));
    ws->in_mis_tmp   = (uint8_t *)malloc(n);
    ws->cands        = (zc_j2_cand_t *)malloc(n * sizeof(zc_j2_cand_t));
    ws->cands_sorted = (zc_j2_cand_t *)malloc(n * sizeof(zc_j2_cand_t));
    ws->heap         = (zc_j2_heap_item_t *)malloc(n * sizeof(zc_j2_heap_item_t));

    if (!ws->order || !ws->sort_tmp || !ws->pos || !ws->u_star || !ws->blk_count ||
        !ws->fwd_off || !ws->fwd_cur || !ws->fwd_nbr || !ws->cur_blk || !ws->blk_stamp ||
        !ws->heap_stamp || !ws->in_mis_tmp || !ws->cands || !ws->cands_sorted || !ws->heap) {
        zc_j2_workspace_free(ws);
        return false;
    }
    ws->cap_n = n;
    ws->cap_m = req_m;
    ws->stamp_counter = 0u;
    return true;
}

/* =========================================================================
 * Internal Deterministic Sorting & Min-Heap Primitives
 * ========================================================================= */

static inline bool zc_j2_idx_before(uint32_t a, uint32_t b, const double *y) {
    return (y[a] > y[b]) || (y[a] == y[b] && a < b);
}

static inline void zc_j2_sort_desc_idx(
    uint32_t *order,
    uint32_t *tmp,
    const double *y,
    size_t n) {
    if (n <= 1u) return;
    uint32_t *src = order;
    uint32_t *dst = tmp;
    for (size_t width = 1u; width < n; width <<= 1u) {
        for (size_t left = 0u; left < n; left += 2u * width) {
            size_t mid = left + width;
            if (mid > n) mid = n;
            size_t right = left + 2u * width;
            if (right > n) right = n;
            size_t i = left, j = mid, k = left;
            while (i < mid && j < right) {
                if (zc_j2_idx_before(src[i], src[j], y)) dst[k++] = src[i++];
                else                                     dst[k++] = src[j++];
            }
            while (i < mid)   dst[k++] = src[i++];
            while (j < right) dst[k++] = src[j++];
        }
        uint32_t *sw = src;
        src = dst;
        dst = sw;
    }
    if (src != order) memcpy(order, src, n * sizeof(uint32_t));
}

static inline bool zc_j2_cand_before(const zc_j2_cand_t *a, const zc_j2_cand_t *b) {
    return (a->margin < b->margin) || (a->margin == b->margin && a->v < b->v);
}

static inline void zc_j2_sort_cands(zc_j2_cand_t *arr, zc_j2_cand_t *tmp, size_t cnt) {
    if (cnt <= 1u) return;
    if (cnt <= 24u) {
        for (size_t i = 1u; i < cnt; ++i) {
            zc_j2_cand_t key = arr[i];
            size_t j = i;
            while (j > 0u && zc_j2_cand_before(&key, &arr[j - 1u])) {
                arr[j] = arr[j - 1u];
                --j;
            }
            arr[j] = key;
        }
        return;
    }
    zc_j2_cand_t *src = arr;
    zc_j2_cand_t *dst = tmp;
    for (size_t width = 1u; width < cnt; width <<= 1u) {
        for (size_t left = 0u; left < cnt; left += 2u * width) {
            size_t mid = left + width;
            if (mid > cnt) mid = cnt;
            size_t right = left + 2u * width;
            if (right > cnt) right = cnt;
            size_t i = left, j = mid, k = left;
            while (i < mid && j < right) {
                if (zc_j2_cand_before(&src[i], &src[j])) dst[k++] = src[i++];
                else                                     dst[k++] = src[j++];
            }
            while (i < mid)   dst[k++] = src[i++];
            while (j < right) dst[k++] = src[j++];
        }
        zc_j2_cand_t *sw = src;
        src = dst;
        dst = sw;
    }
    if (src != arr) memcpy(arr, src, cnt * sizeof(zc_j2_cand_t));
}

static inline void zc_j2_heap_push(
    zc_j2_heap_item_t *heap,
    size_t *heap_sz,
    uint32_t pos_key,
    uint32_t node) {
    size_t i = (*heap_sz)++;
    while (i > 0u) {
        size_t p = (i - 1u) >> 1u;
        if (heap[p].pos <= pos_key) break;
        heap[i] = heap[p];
        i = p;
    }
    heap[i].pos  = pos_key;
    heap[i].node = node;
}

static inline zc_j2_heap_item_t zc_j2_heap_pop(
    zc_j2_heap_item_t *heap,
    size_t *heap_sz) {
    zc_j2_heap_item_t top = heap[0];
    size_t n = --(*heap_sz);
    if (n > 0u) {
        zc_j2_heap_item_t last = heap[n];
        size_t i = 0u;
        for (;;) {
            size_t l = (i << 1u) + 1u;
            if (l >= n) break;
            size_t r = l + 1u;
            size_t c = (r < n && heap[r].pos < heap[l].pos) ? r : l;
            if (last.pos <= heap[c].pos) break;
            heap[i] = heap[c];
            i = c;
        }
        heap[i] = last;
    }
    return top;
}

static inline double zc_j2_eval_kernel(
    double d_v,
    double tau,
    double c_band,
    zc_j2_kernel_mode_t mode) {
    double x = d_v / tau;
    if (mode == ZC_J2_KERNEL_LAPLACE_RAW) {
        return 0.5 * exp(-x) / tau;
    }
    if (mode == ZC_J2_KERNEL_LAPLACE_RENORM) {
        double norm = 1.0 - exp(-c_band);
        return (norm > 1e-15) ? (0.5 * exp(-x) / (tau * norm)) : 0.0;
    }
    double ex = exp(-x);
    double sech_x = (2.0 * ex) / (1.0 + ex * ex);
    double base = 0.5 * (sech_x * sech_x) / tau;
    if (mode == ZC_J2_KERNEL_SECH2_RAW) {
        return base;
    }
    double tc = tanh(c_band);
    return (tc > 1e-15) ? (base / tc) : 0.0;
}

/* =========================================================================
 * Main Quasi-Linear O(|E| log n) Tubular J_2 Active-Wall Extractor & Gradient
 * ========================================================================= */

/*
 * Computes the exact zero-variance J_2 tubular resolvent gradient on an
 * arbitrary undirected CSR graph (adj_off[n+1], adj_nbr[2*|E|]):
 *   - y[n]           : vertex priority scores
 *   - reward[n]      : linear vertex rewards F(S) = sum_{i in S} reward[i]
 *   - tau > 0        : tubular smoothing radius
 *   - c_band > 0     : tubular cutoff multiplier (keep walls with d(v) <= c_band * tau)
 *   - top_k          : 0 => process ALL walls in tubular band; > 0 => exact top-k smallest d(v)
 *   - kernel_mode    : raw or exact-renormalized Laplace / sech^2 bilateral wall kernel
 *   - ws             : reusable flat workspace (zero per-call malloc once ensured)
 *   - out_in_mis     : optional [n] hard-feasible MIS mask (theta_e^2 = 0)
 *   - out_grad_y     : [n] exact deterministic wall-crossing gradient dF/dy
 *   - out_walls      : optional [out_walls_cap] extracted active walls sorted by margin
 */
static inline zc_j2_fast_res_t zc_j2_tubular_fast_grad_ws(
    const double *y,
    const double *reward,
    const uint32_t *adj_off,
    const uint32_t *adj_nbr,
    size_t n,
    double tau,
    double c_band,
    size_t top_k,
    zc_j2_kernel_mode_t kernel_mode,
    zc_j2_workspace_t *ws,
    uint8_t *out_in_mis,
    double *out_grad_y,
    zc_j2_wall_t *out_walls,
    size_t out_walls_cap) {
    zc_j2_fast_res_t res;
    memset(&res, 0, sizeof(res));
    if (n == 0u || !y || !reward || !adj_off || !out_grad_y || !ws || !(tau > 0.0) || !(c_band > 0.0)) {
        return res;
    }

    size_t directed_total = (size_t)adj_off[n];
    size_t undirected_m = (directed_total + 1u) >> 1u;
    if (!zc_j2_workspace_ensure(ws, n, undirected_m)) return res;

    uint32_t *order     = ws->order;
    uint32_t *pos       = ws->pos;
    uint32_t *u_star    = ws->u_star;
    uint32_t *blk_count = ws->blk_count;
    uint32_t *fwd_off   = ws->fwd_off;
    uint32_t *fwd_cur   = ws->fwd_cur;
    uint32_t *fwd_nbr   = ws->fwd_nbr;
    uint8_t  *in_mis    = out_in_mis ? out_in_mis : ws->in_mis_tmp;

    /* 1. Deterministic O(n log n) descending sort by (y[v], -v) */
    for (size_t i = 0u; i < n; ++i) {
        order[i]      = (uint32_t)i;
        in_mis[i]     = 0u;
        u_star[i]     = UINT32_MAX;
        blk_count[i]  = 0u;
        fwd_cur[i]    = 0u;
        out_grad_y[i] = 0.0;
    }
    zc_j2_sort_desc_idx(order, ws->sort_tmp, y, n);
    for (size_t i = 0u; i < n; ++i) pos[order[i]] = (uint32_t)i;

    /* 2. Build forward-oriented DAG CSR (only edges w -> x with pos[w] < pos[x]) in O(n + |E|) */
    fwd_off[0] = 0u;
    for (size_t w = 0u; w < n; ++w) {
        uint32_t pw = pos[w];
        uint32_t deg_f = 0u;
        for (uint32_t e = adj_off[w]; e < adj_off[w + 1u]; ++e) {
            uint32_t x = adj_nbr[e];
            if (x < (uint32_t)n && pos[x] > pw) deg_f++;
        }
        fwd_off[w + 1u] = fwd_off[w] + deg_f;
    }
    if ((size_t)fwd_off[n] > ws->cap_m) {
        /* Guard against non-symmetric input CSR where forward edges exceed half */
        if (!zc_j2_workspace_ensure(ws, n, (size_t)fwd_off[n])) return res;
        order     = ws->order;
        pos       = ws->pos;
        u_star    = ws->u_star;
        blk_count = ws->blk_count;
        fwd_off   = ws->fwd_off;
        fwd_cur   = ws->fwd_cur;
        fwd_nbr   = ws->fwd_nbr;
        in_mis    = out_in_mis ? out_in_mis : ws->in_mis_tmp;
        for (size_t i = 0u; i < n; ++i) {
            order[i] = (uint32_t)i; in_mis[i] = 0u; u_star[i] = UINT32_MAX;
            blk_count[i] = 0u; fwd_cur[i] = 0u;
        }
        zc_j2_sort_desc_idx(order, ws->sort_tmp, y, n);
        for (size_t i = 0u; i < n; ++i) pos[order[i]] = (uint32_t)i;
        fwd_off[0] = 0u;
        for (size_t w = 0u; w < n; ++w) {
            uint32_t pw = pos[w];
            uint32_t deg_f = 0u;
            for (uint32_t e = adj_off[w]; e < adj_off[w + 1u]; ++e) {
                uint32_t x = adj_nbr[e];
                if (x < (uint32_t)n && pos[x] > pw) deg_f++;
            }
            fwd_off[w + 1u] = fwd_off[w] + deg_f;
        }
    }
    for (size_t w = 0u; w < n; ++w) {
        uint32_t pw = pos[w];
        uint32_t dst = fwd_off[w];
        for (uint32_t e = adj_off[w]; e < adj_off[w + 1u]; ++e) {
            uint32_t x = adj_nbr[e];
            if (x < (uint32_t)n && pos[x] > pw) {
                fwd_nbr[dst++] = x;
            }
        }
    }

    /* 3. Stratum 1: Hard-feasible Greedy MIS + exact blk_count & earliest blocker u*(v) */
    double F_star = 0.0;
    size_t mis_cnt = 0u;
    for (size_t i = 0u; i < n; ++i) {
        uint32_t v = order[i];
        if (blk_count[v] == 0u) {
            in_mis[v] = 1u;
            mis_cnt++;
            F_star += reward[v];
            for (uint32_t e = fwd_off[v]; e < fwd_off[v + 1u]; ++e) {
                uint32_t x = fwd_nbr[e];
                if (blk_count[x] == 0u) {
                    u_star[x] = v;
                }
                blk_count[x]++;
            }
        }
    }
    res.mis_size = mis_cnt;
    res.f_star   = F_star;

    /* 4. Exact Thresholded 256-Bucket Radix Filter on Tubular Band d(v) <= c_band * tau */
    const double cutoff = c_band * tau;
    const double inv_cut = (cutoff > 0.0) ? (256.0 / cutoff) : 0.0;
    uint32_t bkt_cnt[256];
    uint32_t bkt_off[257];
    memset(bkt_cnt, 0, sizeof(bkt_cnt));

    size_t cand_cnt = 0u;
    for (size_t v = 0u; v < n; ++v) {
        if (in_mis[v] || u_star[v] == UINT32_MAX) continue;
        uint32_t u = u_star[v];
        double d_v = y[u] - y[v];
        if (d_v < 0.0) d_v = 0.0;
        if (d_v > cutoff) continue;

        int bi = (int)(d_v * inv_cut);
        if (bi < 0) bi = 0;
        if (bi > 255) bi = 255;
        bkt_cnt[bi]++;
        ws->cands[cand_cnt].v      = (uint32_t)v;
        ws->cands[cand_cnt].u_star = u;
        ws->cands[cand_cnt].margin = d_v;
        cand_cnt++;
    }
    res.tubular_candidates = cand_cnt;
    if (cand_cnt == 0u) return res;

    /* Find cutoff bucket for top-k extraction (zero sorting of irrelevant buckets!) */
    size_t target_k = (top_k == 0u || top_k >= cand_cnt) ? cand_cnt : top_k;
    uint32_t max_bkt = 255u;
    size_t acc = 0u;
    for (uint32_t b = 0u; b < 256u; ++b) {
        acc += bkt_cnt[b];
        if (acc >= target_k) {
            max_bkt = b;
            break;
        }
    }

    bkt_off[0] = 0u;
    for (uint32_t b = 0u; b <= max_bkt; ++b) {
        bkt_off[b + 1u] = bkt_off[b] + bkt_cnt[b];
    }
    uint32_t bkt_write[256];
    for (uint32_t b = 0u; b <= max_bkt; ++b) bkt_write[b] = bkt_off[b];

    for (size_t i = 0u; i < cand_cnt; ++i) {
        int bi = (int)(ws->cands[i].margin * inv_cut);
        if (bi < 0) bi = 0;
        if (bi > 255) bi = 255;
        if ((uint32_t)bi <= max_bkt) {
            ws->cands_sorted[bkt_write[bi]++] = ws->cands[i];
        }
    }

    /* Sort each retained bucket canonically by (margin, v) */
    for (uint32_t b = 0u; b <= max_bkt; ++b) {
        uint32_t beg = bkt_off[b];
        uint32_t len = bkt_off[b + 1u] - beg;
        if (len > 1u) {
            zc_j2_sort_cands(ws->cands_sorted + beg, ws->cands, len);
        }
    }

    /* 5. Exact Output-Sensitive Multi-Vertex Delta-Cascade per Extracted Wall */
    uint32_t *cur_blk    = ws->cur_blk;
    uint32_t *blk_stamp  = ws->blk_stamp;
    uint32_t *heap_stamp = ws->heap_stamp;
    zc_j2_heap_item_t *heap = ws->heap;

    res.extracted_walls = target_k;
    for (size_t wi = 0u; wi < target_k; ++wi) {
        uint32_t v   = ws->cands_sorted[wi].v;
        uint32_t u   = ws->cands_sorted[wi].u_star;
        double   d_v = ws->cands_sorted[wi].margin;
        uint32_t p_u = pos[u];

        /* O(1) generation stamp increment (handle rare wrap safely) */
        ws->stamp_counter++;
        if (ws->stamp_counter == 0u) {
            memset(blk_stamp,  0, n * sizeof(uint32_t));
            memset(heap_stamp, 0, n * sizeof(uint32_t));
            ws->stamp_counter = 1u;
        }
        uint32_t st = ws->stamp_counter;

        /* Promoting v to p_u - eps flips v: 0 -> 1 */
        double   delta_F = reward[v];
        uint32_t flips   = 1u;
        uint32_t pops    = 0u;
        size_t   heap_sz = 0u;

        /* Seed heap with all neighbors x of v satisfying pos[x] >= p_u (includes u*!) */
        for (uint32_t e = adj_off[v]; e < adj_off[v + 1u]; ++e) {
            uint32_t x = adj_nbr[e];
            if (x >= (uint32_t)n || x == v) continue;
            uint32_t px = pos[x];
            if (px < p_u) continue;
            if (blk_stamp[x] != st) {
                blk_stamp[x] = st;
                cur_blk[x]   = blk_count[x];
            }
            cur_blk[x] += 1u;
            if (heap_stamp[x] != st) {
                heap_stamp[x] = st;
                zc_j2_heap_push(heap, &heap_sz, px, x);
            }
        }

        /* Pop affected vertices in strictly increasing priority order pos[w] */
        while (heap_sz > 0u) {
            zc_j2_heap_item_t it = zc_j2_heap_pop(heap, &heap_sz);
            uint32_t w = it.node;
            pops++;

            uint8_t new_in = (cur_blk[w] == 0u) ? 1u : 0u;
            uint8_t old_in = in_mis[w];
            if (new_in == old_in) continue; /* Cascade terminates locally at w! */

            flips++;
            int32_t delta_blk;
            if (new_in) {
                delta_F   += reward[w];
                delta_blk  = +1;
            } else {
                delta_F   -= reward[w];
                delta_blk  = -1;
            }

            /* Propagate delta ONLY along forward edges (pos[x] > pos[w]), skipping v */
            for (uint32_t e = fwd_off[w]; e < fwd_off[w + 1u]; ++e) {
                uint32_t x = fwd_nbr[e];
                if (x == v) continue;
                if (blk_stamp[x] != st) {
                    blk_stamp[x] = st;
                    cur_blk[x]   = blk_count[x];
                }
                cur_blk[x] = (uint32_t)((int32_t)cur_blk[x] + delta_blk);
                if (heap_stamp[x] != st) {
                    heap_stamp[x] = st;
                    zc_j2_heap_push(heap, &heap_sz, pos[x], x);
                }
            }
        }

        double k_val = zc_j2_eval_kernel(d_v, tau, c_band, kernel_mode);
        double w_val = k_val * delta_F;
        out_grad_y[v] += w_val;
        out_grad_y[u] -= w_val;

        res.total_cascade_flips += flips;
        res.total_heap_pops     += pops;

        if (out_walls && wi < out_walls_cap) {
            out_walls[wi].v             = v;
            out_walls[wi].u_star        = u;
            out_walls[wi].margin        = d_v;
            out_walls[wi].jump_f        = delta_F;
            out_walls[wi].weight        = w_val;
            out_walls[wi].cascade_flips = flips;
            out_walls[wi].heap_pops     = pops;
        }
    }

    return res;
}

/* Convenience one-shot wrapper when caller does not maintain a persistent workspace. */
static inline zc_j2_fast_res_t zc_j2_tubular_fast_grad(
    const double *y,
    const double *reward,
    const uint32_t *adj_off,
    const uint32_t *adj_nbr,
    size_t n,
    double tau,
    double c_band,
    size_t top_k,
    zc_j2_kernel_mode_t kernel_mode,
    uint8_t *out_in_mis,
    double *out_grad_y,
    zc_j2_wall_t *out_walls,
    size_t out_walls_cap) {
    zc_j2_workspace_t ws;
    memset(&ws, 0, sizeof(ws));
    zc_j2_fast_res_t r = zc_j2_tubular_fast_grad_ws(
        y, reward, adj_off, adj_nbr, n, tau, c_band, top_k, kernel_mode,
        &ws, out_in_mis, out_grad_y, out_walls, out_walls_cap);
    zc_j2_workspace_free(&ws);
    return r;
}

#ifdef __cplusplus
}
#endif

#endif /* ZCVID_J2_TUBULAR_FAST_H */
